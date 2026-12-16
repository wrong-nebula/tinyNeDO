# Order-independent gradient scatter and an uncapped broadphase

A design note. The study it condenses, with every measurement, the rejected designs and the
commands that reproduce them, is `conformance/DETERMINISTIC_SCATTER.md` on the branch
[`proto/deterministic-scatter`](https://github.com/wrong-nebula/tinyNeDO/blob/proto/deterministic-scatter/conformance/DETERMINISTIC_SCATTER.md)
(sections 1 to 18). Section numbers below refer to it.

## 1. The problem

On a real GPU two runs of the same scene gave different bits, in every scene. Two things
depended on thread scheduling:

- **The gradient scatter.** Every elastic, tet, rod, rigid-coupling, voxel and contact term
  was added to the per-vertex gradient with float atomics (a compare-and-swap loop on
  WebGPU and Metal, `GL_EXT_shader_atomic_float` on Vulkan), so the rounding depended on
  the order in which threads arrived.
- **The self-contact broadphase.** Elements were pushed onto hash chains with
  `atomicExchange`, and a query stopped walking a chain after 64 (VT) or 48 (EE) elements,
  so which elements it reached depended on the order of the inserts. In crowded buckets that
  changed the contact pairs, and in `cloth_two_layer` the result (study, section 5).

The simulation amplifies a one-ulp difference to centimetres within 30 frames, so a backend
could only be checked against loose late-frame aggregates, and a race could not be told
apart from rounding.

The broadphase had three more faults, found while measuring it (sections 13 and 14):

- **Pairs listed twice.** A query visited the 27 cells around its own; when two of them
  hashed to the same bucket it walked that bucket twice and listed its pairs twice, doubling
  their force.
- **Cells too small for stretched elements.** The cell size was `max(2.5 * query radius,
  6 cm)` (the floor has no recorded reason). A 27-cell query only finds an element whose
  centre lies in a neighbouring cell, which needs the cell to be at least the query radius
  plus the element's half-extent (twice that for EE). Stretched edges in the 3-layer stacks
  and in `jelly_tet` broke it, and their contacts were missed.
- **Pair buffers overflowing by schedule.** Each pair buffer held 65,536 pairs. When it
  filled, which pairs fitted depended on the schedule. In the larger workloads the buffers
  filled every step, and in a 48×48 three-layer stack the layers passed through each other
  (27,000 to 33,000 crossing pairs over a 4 s run).

## 2. The gradient scatter

Every scatter adds `round(c * 2^32)` to a 64-bit two's-complement accumulator per vertex
component, built from two `u32` atomics with an explicit carry (`grad_fix_add` in
[`shaders/physics_grad.wgsl`](../shaders/physics_grad.wgsl)):

- The low word's `atomicAdd` returns the old value, which says whether this addition
  wrapped; the high part and the carry go into the high word. The number of wraps depends
  only on the total, so the final pair of words is the exact sum for every order.
- `vertex_grad_sdf` writes the vertex's own term (f32) and clears its accumulator.
  `grad_resolve`, after every scatter of the iteration, adds the accumulator to that term:
  one f32 addition per component in a fixed order.
- Layout: 8 `u32` per vertex: `lo.x, lo.y, lo.z, flags, hi.x, hi.y, hi.z, unused`.
- Range: contributions up to 2^24 in magnitude (the largest measured sum of magnitudes
  is 69; section 1). A larger or non-finite one sets the flag word, and the resolve makes
  that vertex's gradient NaN, as a float sum would have.
- Precision: one rounding at 2^-32 per contribution, 20 to 50 times finer than the float
  atomics at the median (section 2). A single `i32`, as the neural pooling uses, would need
  units of 2^-23 to hold the range, and its rounding would reach 5 % of the gradient RMS in
  the quiet iterations of the contact scenes.

The formula is the same on every backend, so they sum identically:

| Backend | Where |
| :--- | :--- |
| WebGPU | `physics_grad.wgsl` (elastic, VT and EE contact, resolve), `tet_grad.wgsl`; the demo's `rod_grad.wgsl`, `rigid_couple.wgsl`, `voxel_sdf.wgsl` |
| Vulkan | `physics_cloth_grad.comp`, `tet_grad.comp`, `broadphase_contact.comp`, `rod_grad.comp`, `rigid_couple.comp`, `voxel_sdf.comp`; `grad_resolve.comp` |
| Metal | `tiny_nedo_v2.metal`: `cloth_elastic_grad`, `tet_elastic_grad`, `grad_resolve` (compiled with fast math, so a non-finite contribution is recognised by its exponent bits) |
| CUDA | not ported yet: one 64-bit integer `atomicAdd` per component is equivalent |

No float atomic is left in the solver step on these three backends.

## 3. The broadphase

Section 4 of [`shaders/physics_grad.wgsl`](../shaders/physics_grad.wgsl) explains it in
full; [`native/vulkan/shaders/broadphase_contact.comp`](../native/vulkan/shaders/broadphase_contact.comp)
is its port. Per pair type (faces for VT, edges for EE), each broadphase:

1. computes every element's box and the largest half-extent `H` (a GPU reduction);
2. sets the search reach to `max(1.01 * (query radius + H), 1e-4)` using the full `H`.
   Vulkan uses the full maximum on each axis separately for VT. Cell pitch equals reach
   except for Vulkan VT above 32,768 faces, where Y pitch is half the Y reach;
3. counts the elements per bucket, scans the counts into bucket starts, and scatters each
   element's box record into its bucket's contiguous segment (a counting sort);
4. for each query element, visits every cell its own box, widened by the full reach, touches (at
   most 5 per axis), and checks **every** element there: there is no cap. An element is
   taken only from its own cell (its record keeps the cell coordinates modulo 1024), so a
   bucket shared by two visited cells does not report its elements twice.

An element whose box comes within the query radius of the query's box has its centre within
`query radius + H` of that box, so it lies in a visited cell however stretched it is.
Both backends count broadphases where `H` exceeds four times the largest rest-pose
half-extent (`H_limit`). This threshold is diagnostic only.

Pairs are appended in batches of 8 with one `atomicAdd` per batch. Their order in the buffer
depends on the schedule; the set does not, and everything that reads them accumulates in an
order-independent way (the fixed-point scatter, `atomicMin` in Planar-DAT).

**Pair buffers.** Each query records how many pairs it found. When a total exceeds its
buffer, a rebuild (dispatched indirectly, so it costs nothing otherwise) scans those counts
into offsets and writes each query's pairs at its offset if all of them fit: the queries
keep their pairs in index order up to the first that does not fit, and that one and every
later one get none. The same pairs are dropped in every run. On WebGPU, the rebuild flags all four vertices
of each dropped pair so DAT holds them until the next broadphase.

- The buffers start at 16 pairs per query element (vertices for VT, edges for EE), at least
  65,536, which holds every conformance scene.
- The EE structures are made on the first step with EE enabled (`Broadphase.ensureEE`;
  `ensureEE` in the Vulkan backend), so a scene that never enables EE does not pay for them.
- `growBroadphase()` (WebGPU) and `tinynedo_vulkan_grow_broadphase()` read the statistics and
  enlarge each buffer that overflowed or passed 3/4 of its capacity to twice its largest
  total. They are explicit, for use between scenes: growing during a scene would make the
  step at which the larger buffer takes effect depend on readback timing, and with it the
  results. The interactive demo, which is not reproducible anyway, grows every 120 frames.
- `readBroadphaseStats()` / `tinynedo_vulkan_read_broadphase_stats()` report the capacities,
  the largest totals, the overflows, the largest half-extent and the diagnostic threshold.

**Memory.** On a 256×256 sheet (no self-contact at all), the broadphase took 155.85 MiB with
64 pairs per element and the EE structures made up front, 43.43 MiB with the EE structures
made on first use, and 19.43 MiB with the smaller start (`tools/bench_scatter.mjs --workload
sheet256`, WebGPU on an Apple M1).

The densest workload, the 48×48 three-layer stack, needs about 48 VT pairs per vertex and 42
EE pairs per edge, so with the default start its first scene overflows (dropping the same
pairs in every run) until `grow` is called.

## 4. Results

From the study, on the WebGPU path (sections 16 to 18); the Vulkan port gives the same pairs
and sums the same way.

- **No contact missed.** In every broadphase of every conformance scene and benchmark
  workload, the GPU's pairs equal an exact CPU reference without a grid: nothing missed,
  nothing listed twice (`tools/missed_contacts.mjs`).
- **No layer crossings** in the 48×48 stack over a 4 s run (27,000 to 33,000 crossing pairs
  before), `tools/penetration.mjs`.
- **Bit-identical runs.** All conformance scenes and variants, 6 to 10 runs on an Apple M1
  (WebGPU on Metal) and 3 runs on lavapipe with 8 threads, which also equal the 1-thread run;
  all eight benchmark workloads in 6 of 6 runs. The unmodified solver differs between any two
  runs in every scene and workload (`tools/compare_runs.mjs`).
- **Conformance.** Against the old goldens on lavapipe, frame 1 moves by at most 0.002 mm in
  the contact scenes (limit 0.03 mm) and the kernel gradient by 2.6e-7 relative (limit 1e-5).
  One late-frame check moved past its limit: `jelly_tet`'s late mean strain, 0.024 against
  0.02, a value the unmodified solver reaches on real GPUs (0.026). The goldens are
  re-recorded with this change, and against them every check passes on lavapipe (WebGPU and
  Vulkan, 588 checks, the determinism check included) and on an Apple M1 (WebGPU and native
  Metal, 506 checks), with one limit raised: `jelly_tet`'s late mean strain on lavapipe, from
  0.02 to 0.05, the value real GPUs already had. Its frame-20 checkpoint falls mid-bounce,
  where rounding alone moves mean strain by up to 0.043 with this solver and up to 0.035
  with the one before it (the cube shifted sideways by 10 to 70 µm, which changes only the
  rounding), so 0.02 was below the noise of both; the old goldens passed by chance. The
  conformance README ("Tolerances") has the numbers, and the coverage this costs.

**Cost**, GPU time per step on an Apple M1 (WebGPU, `f16_subgroups`, median of at least 5
clean runs; section 18). "Unmodified" is `d191873`; "lists" is the deterministic design
with the caps kept, which this one replaced.

| Workload | Vertices | Unmodified | Lists | This change | vs unmodified | vs lists |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sheet 33×33 | 1,089 | 12.7 ms | 13.7 ms | 12.1 ms | −5.2 % | −12.1 % |
| Sheet 64×64 | 4,096 | 22.1 ms | 23.2 ms | 19.4 ms | −12.4 % | −16.3 % |
| Sheet 128×128 | 16,384 | 61.7 ms | 70.0 ms | 56.3 ms | −8.8 % | −19.6 % |
| Sheet 256×256 | 65,536 | 256 ms | 277 ms | 254 ms | −1.1 % | −8.5 % |
| 3 layers 27×27 | 2,187 | 30.3 ms | 34.8 ms | 29.0 ms | −4.4 % | −16.8 % |
| 3 layers 48×48 | 6,912 | 53.0 ms | 59.1 ms | 71.1 ms | +34.2 % | +20.4 % |
| Tet cube 4³ (`jelly_tet`) | 125 | 10.3 ms | 11.5 ms | 9.9 ms | −4.1 % | −14.3 % |
| Tet cube 16³ | 4,913 | 31.6 ms | 37.4 ms | 31.7 ms | +0.4 % | −15.2 % |

The scatter itself changes the step by −2 % to +3.4 % (section 9). The broadphase is cheaper
than the capped walks on the sheets because the cells no longer have a 6 cm floor. The 48×48
stack costs 18 ms more: its EE query checks up to 139 edges per bucket, and the passes that
read the pairs now get all of them (up to 330,018 VT and 873,600 EE pairs) where the old
buffers kept at most 65,536 of each. That part is the price of not dropping contacts.

## 5. Not done here

- **Real-GPU determinism checks on CI.** The suite's `determinism` check runs on lavapipe;
  the GPU runs above were by hand.
- **CUDA** (`native/cuda`), in a separate change.
- **The EE query on dense stacks**: keeping each bucket's records in index order would halve
  its reads (a query only needs edges with a larger index).

## 6. Tools

In [`tools/`](tools), all on the WebGPU path (Dawn via the `webgpu` package):

| Tool | What it does |
| :--- | :--- |
| `compare_runs.mjs` | compares the result files of repeated runs bit for bit |
| `missed_contacts.mjs` | checks every broadphase's pairs against an exact CPU reference (and, after an overflow, against the kept prefix it predicts) and reports bucket occupancy |
| `penetration.mjs` | counts edge-triangle crossings and deep vertex-triangle pairs on the workloads |
| `bench_scatter.mjs` | GPU time per step and per stage (timestamps), with the broadphase statistics |
| `grad_range.mjs` | the range of the scattered contributions the accumulator must hold |
| `workloads.mjs` | the application-size workloads (sheets, layer stacks, tet cubes) |
