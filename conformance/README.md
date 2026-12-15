# tinyNeDO conformance suite

One set of scenes, run through every backend, compared against one set of goldens.
It answers two questions on every commit:

1. **Do the backends still compute the same physics as each other?**
2. **Did this change alter the solver's behaviour, and was that intended?**

It needs no GPU. The real WGSL shaders run through `engine.js` on Dawn's Node
bindings, the real GLSL shaders run through the native Vulkan backend, and both
execute on Mesa lavapipe (software Vulkan), which is what CI uses. On macOS the
same scenes also run on the native Metal backend and on WebGPU over Metal.

```bash
# Ubuntu: sudo apt-get install mesa-vulkan-drivers libvulkan-dev glslang-tools spirv-tools
git submodule update --init native/vulkan/third_party/Vulkan-Headers
conformance/run.sh                        # pack scenes, run WebGPU + Vulkan twice, compare
conformance/run.sh --no-vulkan            # WebGPU only (Node is the only requirement)
conformance/run.sh --strict-fingerprints  # also fail when output bits change (CI uses this)
conformance/run.sh --bless                # re-record goldens after an intended change
```

A full run takes about 5 minutes on a GitHub x86 runner and 14 minutes in Docker on an
Apple M1 (six scenes, six variants, everything run twice for the determinism check).

On macOS (no lavapipe; real GPUs are not bit-reproducible, so no determinism check):

```bash
node conformance/pack_scenes.mjs
make -C native/metal conformance                     # metal-scalar, metal-mma
(cd conformance && npm ci && node run_webgpu.mjs)    # WebGPU on Metal
node conformance/compare.mjs --require metal-scalar,metal-mma,webgpu-f32,webgpu-f32_w16
```

CI runs these steps on GitHub's macOS runner, an Apple M1 virtual machine whose Metal device
is "Apple Paravirtual device".

CUDA runs on a Google Colab GPU, driven from your machine with the
[Colab CLI](https://github.com/googlecolab/colab-cli) (sign in once with `colab sessions`):

```bash
conformance/run_cuda_colab.sh --runs 4   # cuda-scalar, cuda-wmma on a T4 (--gpu to change)
```

It uploads the scene packs, `native/cuda`, [`run_cuda.py`](run_cuda.py) and the FP16 weights to a
new session, builds the extension there, runs the suite, downloads the results into
`out/results/cuda-*`, stops the session and runs `compare.mjs`. With `--runs 2` or more it also
checks that every later run is bit-identical to the first: CUDA scatters gradients in fixed
point ([`grad_fixed.cuh`](../native/cuda/csrc/grad_fixed.cuh)), so the summation order does
not change the result. A run takes about a minute and a T4 costs about 1.2 Colab compute units
an hour. With a local NVIDIA GPU, PyTorch and nvcc,
run `python conformance/run_cuda.py conformance/out/packs conformance/out/results` instead.
CUDA is not on CI: GitHub's hosted runners have no NVIDIA GPU.

On Windows, install the Vulkan build prerequisites in
[`native/vulkan/README.md`](../native/vulkan/README.md) and Node.js 20+, then run from the
repository root:

```powershell
.\native\vulkan\build.ps1 conformance -Jobs 2
```

This builds the native runner, packs all six scenes, runs every supported Vulkan variant,
and compares against the committed goldens. No npm dependencies or WebGPU addon are needed.
Results and `report.json` are in `native\vulkan\build\windows\conformance`. It does not rerun
for bit-exact determinism on real GPUs.

## What is covered

| Backend variant | What runs | Weights | Activations |
| :--- | :--- | :--- | :--- |
| `webgpu-f32` | `engine.js` + `tiny_nedo_v2.wgsl` | FP32 | FP32 |
| `webgpu-f32_w16` | same shader, FP16 weights widened to FP32 | FP16 | FP32 |
| `webgpu-f16` | `engine.js` + `tiny_nedo_v2_f16.wgsl` | FP16 | FP32 |
| `webgpu-f16_subgroups` | `engine.js` + `tiny_nedo_v2_f16_subgroups.wgsl` | FP16 | FP32 |
| `vulkan-glsl450` | native Vulkan, repo GLSL 450 path | FP16 | FP16 storage |
| `vulkan-scalar_f16` | native Vulkan, scalar FP16 path | FP16 | FP16 storage |
| `vulkan-coopmat`, `vulkan-coopmat2` | run automatically when the device supports them (lavapipe does not) | FP16 | FP16 |
| `metal-scalar` (macOS) | native Metal, scalar path | FP16 | FP32 |
| `metal-mma` (macOS) | native Metal, `simdgroup_matrix` path | FP16 | FP16 inputs |
| `cuda-scalar` (Colab) | native CUDA, scalar path, built with `--use_fast_math` | FP16 | FP32 |
| `cuda-wmma` (Colab) | native CUDA, Tensor Core `wmma` path | FP16 | FP16 inputs |

Scenes ([`scenes.mjs`](scenes.mjs)), all on the v3 3-level V-cycle:

| Scene | Exercises | Self-contact |
| :--- | :--- | :--- |
| `cloth_hang` | membrane + bending energy, pins, wind drag and lift | no |
| `cloth_sphere` | analytic sphere and floor contact, Planar-DAT; VT + EE enabled | no (see "Not covered yet") |
| `jelly_tet` | Neo-Hookean tetrahedra, floor contact | yes |
| `cloth_capsule` | dynamic capsule collider moving at 0.2 m/s (`setCapsules`), friction against its velocity | yes |
| `cloth_pin_drag` | kinematic pin targets dragged at 0.5 m/s (`setPinTargets`) | no |
| `cloth_two_layer` | two cloth layers (separate `layer_id`, 3 cm apart) on a sphere; cross-layer contact | yes |

"Self-contact: yes" is measured, not assumed: with the VT/EE contact and truncation passes
removed from `engine.js`, those scenes fail a late check (`cloth_capsule`: extent 95 mm;
`cloth_two_layer`: 656 vertices through the other layer). `jelly_tet`'s mean strain moved by
0.044, which failed its limit of the time (0.02) but not today's (0.05, see Tolerances); its
trajectory still depends on self-contact.
A backend without self-contact (Metal, CUDA) may skip the trajectory of those scenes only; it
still runs their kernel tests.

## How a run works

1. [`pack_scenes.mjs`](pack_scenes.mjs) builds each scene once with `mesh.js` and writes a
   **scene pack**: mesh arrays, every step parameter, scripted motion (capsules, pin
   targets), and fixed inputs for the kernel tests. All backends read the same bytes, so
   mesh building and backend defaults cannot differ.
2. Each runner ([`run_webgpu.mjs`](run_webgpu.mjs), [`conformance_vulkan.cpp`](../native/vulkan/conformance_vulkan.cpp),
   [`conformance_metal.mm`](../native/metal/conformance_metal.mm), [`run_cuda.py`](run_cuda.py)) writes one result file per
   scene into `out/results/<backend>-<variant>/`.
3. [`compare.mjs`](compare.mjs) checks every result file against the goldens. There are two,
   one per weight file: [`goldens/f32`](goldens/f32) from `webgpu-f32` and
   [`goldens/f16`](goldens/f16) from `webgpu-f32_w16`. Each result names its weights
   (`meta.weights`), and is compared with the golden for those weights, so the check
   measures the backend and not the FP16 rounding of the weights. Both references run the
   same FP32 shader, which is what makes this a cross-backend test.

### Checks

| Check | What it compares |
| :--- | :--- |
| `forward` | one neural V-cycle from fixed "saturated" inputs, relative L-inf over xyz (w must match exactly) |
| `forward.small` | the same pass from small inputs, where LayerNorm variances are small and its epsilon matters |
| `*.log_scale` | the next log-scale from each pass, absolute |
| `gradient` | physics gradient at a perturbed state (cloth pushed into its collider), relative L-inf |
| `frame1` | vertex positions after one frame, max distance |
| `late.*` | later checkpoints: centroid, extents, mean edge strain |
| `inv.pinned` | pinned vertices are exactly at their (scripted) targets |
| `inv.floor`, `inv.sphere`, `inv.capsule` | penetration of the colliders |
| `inv.layers` | vertices of one layer that ended up on the other side of the other layer |
| `inv.max_strain` | largest edge stretch |
| `determinism` | a second run of the same variant is bit-identical (lavapipe only) |
| `fingerprint` | exact output hash vs the run recorded for this platform; fails only with `--strict-fingerprints` |

Before its scene tests, `webgpu-f16_subgroups` also runs
[`subgroup_reduction.mjs`](subgroup_reduction.mjs) against the real reduction shader.
It checks contiguous and interleaved local invocation IDs, a partial final workgroup,
and clearing the pooled and coarse accumulators.

### Tolerances

The original limits in [`tolerances.json`](tolerances.json) are multiples (about 2 to 6) of the
worst value measured across all variants and scenes, on four platforms: Mesa lavapipe
25.2.8 in Docker on Apple M1 (`LP_NUM_THREADS=1`), Mesa lavapipe 26.2.4 on the x86 GitHub
runners, an Apple M1 GPU (WebGPU on Metal and native Metal), and an NVIDIA
Tesla T4 on Google Colab (native CUDA 13.0, driver 580.82). Lookups go
default < scene < hardware < variant.

**Kernel tests.** Variants fall into two precision classes. FP32 activations:

| Check | Limit | lavapipe | Apple M1 WebGPU | Apple M1 Metal scalar | T4 `cuda-scalar` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `forward` | `3e-5` (`cuda-scalar`: `1e-4`) | `2.6e-6` | `8.1e-6` | `6.9e-6` | `2.8e-5` |
| `forward.small` | `1.5e-4` | `4.7e-6` | `4.8e-5` | `5.1e-5` | `3.2e-5` |
| `*.log_scale` | `1e-4` | `4.8e-6` | `1.6e-5` | `1.7e-5` | `1.5e-5` |
| `gradient` | `1e-5` | `0` (Docker) / `3.0e-7` (x86 CI) | `1.5e-6` | `1.5e-6` | `1.5e-6` |

`cuda-scalar` keeps FP32 activations, but `native/cuda` is built with `--use_fast_math`
(approximate `exp`, `erf` and division), so its `forward` is about four times further from the
golden than the other FP32 variants and gets its own limit. The flag is the backend's own build
setting and is left as it is.

FP16 activations (the variants in `tolerances.json` → `variants`):

| Check | Vulkan limit | Vulkan on lavapipe | `metal-mma`, `cuda-wmma` limit | `metal-mma` on M1 | `cuda-wmma` on T4 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `forward` | `2e-3` | `4.6e-4` | `1e-2` | `3.2e-3` | `3.2e-3` |
| `forward.small` | `4e-3` | `1.1e-3` | `8e-3` | `2.4e-3` | `2.4e-3` |
| `*.log_scale` | `5e-4` | `1.3e-4` | `5e-4` | `5.2e-5` | `8.3e-5` |
| `gradient` | `1e-5` | `0` (Docker) / `3.0e-7` (x86 CI) | `1e-5` | `1.5e-6` | `1.5e-6` |

The cooperative-matrix Vulkan paths round matrix inputs and intermediate activations to
FP16, beyond the scalar Vulkan path's FP16 storage. They use the existing `metal-mma`
precision-class limits (`1e-2`, `8e-3`, `5e-4`), not the FP32 defaults. Upstream had no
cooperative-matrix overrides because lavapipe cannot run these paths. Across all six scenes
on Intel Arc 140V, the observed CoopMat maxima were `5.28e-3` for `forward`, `2.98e-3`
for `forward.small`, and `1.56e-4` for log scale. No solver arithmetic, goldens, gradient
limits, or physical trajectory limits changed. CoopMat2 shares this precision class but
has not been validated on this GPU, which does not support it.

A tagged result directory (`<backend>-<variant>-<tag>`, e.g. a repeat run) gets the limits of
`<backend>-<variant>`.

**Trajectories.** Every run is reproducible across all four backends (WebGPU, Vulkan, Metal and
CUDA sum gradients in fixed point), and the differences come only from the variant, the shader
compiler and the CPU. Real GPUs round differently from lavapipe (fused multiply-adds, fast math
on Metal and CUDA), so their results spread further from the goldens; those devices get the
`hardware` limits.

| Check | lavapipe limit | lavapipe (Docker / x86 CI) | GPU limit | Apple M1 | Tesla T4 (CUDA) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `frame1`, `cloth_hang`, `cloth_pin_drag` | `0.5` mm | `0.084` / `0.085` mm | `0.5` mm | `0.179` mm | `0.175` mm |
| `frame1`, `cloth_sphere`, `cloth_capsule` | `0.03` mm | `0.0011` / `0.0016` mm | `0.5` mm | `0.239` mm | `0.107` mm (sphere) |
| `frame1`, `cloth_two_layer` | `0.3` mm | `0.0005` / `0.117` mm | `0.5` mm | `0.163` mm | skipped |
| `frame1`, `jelly_tet` | `0.005` mm | `0.00006` / `0.00006` mm | `0.05` mm | `0.011` mm | skipped |
| `late.centroid` | `40` mm | `9.9` / `24.2` mm | `40` mm | `12.8` mm | `10.4` mm |
| `late.extent` | `80` mm | `22.7` / `73.9` mm | `100` mm | `47.6` mm | `45.7` mm |
| `late.mean_strain`, cloth | `0.004` | `0.00094` / `0.0016` | `0.004` | `0.00086` | `0.0006` |
| `late.mean_strain`, `jelly_tet` | `0.05` | `0.027` / `0.045` | `0.05` | `0.045` | skipped |
| `inv.max_strain`, cloth / jelly | `1.25` / `2.0` | `1.081` / `1.401` | same | `1.078` / `1.406` | `1.08` / skipped |
| `inv.*` penetration, pinned drift, layer crossings | `2` mm, `0.001` mm, `0` | `0` | same | `0` | `0` |

CUDA, like Metal, has no self-contact, so it runs the trajectories of `cloth_hang`,
`cloth_sphere` and `cloth_pin_drag` only (the "skipped" cells; their kernel tests run).

The lavapipe goldens are recorded in Docker on arm64; the x86 CI column is the difference
from them on the GitHub runner (AMD EPYC, Mesa 26.2.4, LLVM 22). Most of it is CPU and LLVM
code generation, not the variant: on `cloth_two_layer`, whose layers start inside each
other's contact range, every variant including the reference differs by `0.117` mm at
frame 1 on x86 and by at most `0.0005` mm on arm64. The largest late values are in
`jelly_tet` and `cloth_capsule`, the two most chaotic scenes. The tightest margins are
x86's `cloth_capsule` extent (`73.9` mm of `80`, from `webgpu-f32`, the reference variant
itself) and the FP16-weight variants' `jelly_tet` strain (`0.045` of `0.05`, on x86 and the
M1 alike). Both are stable: output is bit-identical from run to run on a given CPU, and the
two runner CPUs CI has used (EPYC 7763 and 9V74) gave the same bits before this change.

**`jelly_tet`'s mean strain** is the one late check whose limit is not a comfortable multiple
of what the variants show. Its frame-20 checkpoint falls mid-bounce: the cube lands at
frame 13, squashes to a first minimum at frame 18 and a deeper one at frame 24, and mean
strain moves by 0.01 to 0.03 per frame in between. Rounding alone moves it a lot there:
shifting the cube sideways by 10 to 70 µm (which changes nothing but the rounding) moves its
frame-20 mean strain by up to `0.043` on lavapipe and `0.035` on an M1, with this solver and
the one before the order-independent scatter alike; at frame 40 by at most `0.015`. The
limit is `0.05` on every platform. The FP16-weights golden is itself an outlier of that
spread (`0.870` at frame 20, where the other lavapipe runs land between `0.827` and `0.852`), which is
why the variants that load FP16 weights show the largest values. Mean strain is a weak
self-contact check here: without the self-contact force, frame-20 strain moves by about as
much as rounding moves it.

### Why later frames are compared loosely

Per-vertex positions cannot be compared tightly across variants beyond the first frame.
The variants round differently (FP16 activations, shader compilers, the CPU that lavapipe
compiles for), and the simulation amplifies a difference of one ulp to centimetres within
30 frames. The physical behaviour is the same, so later checkpoints compare aggregates
(centroid, extents, mean strain) instead.

Within one variant, runs are bit-reproducible. The gradient is summed in fixed point, and
the self-contact broadphase finds the same pairs whatever the thread schedule
([`DETERMINISTIC_SCATTER.md`](DETERMINISTIC_SCATTER.md)). Multi-threaded lavapipe gives the
same bits as one thread, and repeated runs on an Apple M1 give the same bits too, as does
GitHub's macOS runner (a virtual M1): its 36 outputs equal those of a local M1. Before
that change, the gradient was summed with float atomics, and running the same backend twice
on multi-threaded lavapipe gave positions that differed by up to `116` mm by frame 30.

`run.sh` sets `LP_NUM_THREADS=1` anyway: the thread count is part of the fingerprint key
(below), and the fingerprints are recorded with one thread. The `determinism` check runs
each variant twice. On a real GPU it should pass as well, but CI does not run it there yet;
`run.sh --no-determinism` skips it.

### Fingerprints

A fingerprint is a hash of a result file's outputs. Exact bits depend on more than the
solver (driver and shader compiler, the CPU lavapipe JIT-compiles for, the thread count,
the shader toolchain), so [`goldens/fingerprints.json`](goldens/fingerprints.json) stores
each hash together with everything that produced it, and `compare.mjs` only compares a hash
when all of it matches:

- **platform**: CPU model (ARM ID registers on Linux), architecture, OS type, `LP_NUM_THREADS`
- **variant**: device string (driver and version) and shader toolchain (`webgpu` package, `glslangValidator`)
- **scene**: hash of the scene pack

A hash recorded for another platform is never compared, so a developer machine cannot fail
on CI's hashes or the other way round. CI runs with `--strict-fingerprints`: two runs on
different GitHub runners (attempts 1 and 2 of the same workflow run) produced byte-identical
result files, so any difference there is a real change in the output. Later runs on
three CPU models (AMD EPYC 7763, 9V45 and 9V74; Zen 3 to Zen 5) also gave the same 36
hashes. The CPU model stays in the key anyway: llvmpipe compiles for the host CPU's features,
and three AMD models do not show that every x86 CPU gives the same bits. GitHub assigns
several CPU models, so strict checking only applies on a recorded one (7763 and 9V74 so far).
A run on another model passes with a warning, and recording its report adds that model.

The EPYC 9V74 WebGPU hashes were refreshed after the self-contact safeguards in
[wrong-nebula/tinyNeDO#19](https://github.com/wrong-nebula/tinyNeDO/pull/19).
[Main run 49319956395](https://github.com/wrong-nebula/tinyNeDO/actions/runs/49319956395)
and [PR run 49476887696](https://github.com/wrong-nebula/tinyNeDO/actions/runs/49476887696)
used the exact recorded CPU, driver and toolchain and produced byte-identical result files
for all 36 variant/scene combinations, including the portable subgroup reduction.
Only the 24 WebGPU hashes changed; Vulkan and other platforms' hashes were retained.

After an intended solver change, the goldens and fingerprints need re-recording:

```bash
conformance/run.sh --bless          # goldens + this machine's fingerprints
# then, for CI's platform: download the conformance-report artifact of the PR's CI run
node conformance/compare.mjs --record-fingerprints path/to/report.json
```

`--record-fingerprints` refuses a report with failures other than fingerprints. On a
platform with no recorded hashes, a strict run passes and leaves a warning annotation.

### What the suite catches

Each row is a deliberate one-line break, run through the suite on lavapipe (Metal rows on
an Apple M1, CUDA rows on a Tesla T4) and then reverted. Every break also changes the fingerprints, so on CI each
one fails `fingerprint` as well; the second column lists what catches it beyond that.

| Break | Caught by (besides `fingerprint`) |
| :--- | :--- |
| `tiny_nedo_v2_f16.wgsl`: LayerNorm epsilon `1e-5` → `1e-3` (missed before this suite had `forward.small`) | `forward.small` (`0.019`, limit `1.5e-4`), `forward`, `forward.small.log_scale` |
| `tiny_nedo_v2_f16.wgsl`: epsilon `1e-5` → `1.01e-5` | nothing else: the forward pass moves by `1.5e-6` |
| `nedo_encode.comp` (Vulkan): epsilon `1e-5` → `1e-3` | `forward.small` (`0.019`, limit `4e-3`), `forward` on `cloth_hang` |
| `nedo_update_scalar.comp` (Vulkan): epsilon `1e-5` → `1e-3` | `forward.small.log_scale` on `jelly_tet` only (see "Not covered yet") |
| `physics_cloth_grad.comp` (Vulkan): membrane force × 1.02 | `gradient` (`7.6e-3`) |
| `physics_grad.wgsl`: capsule end point `b` replaced by `a` | `gradient` (`1.0`) |
| `physics_grad.wgsl`: capsule velocity left out of the friction term | `gradient` (`0.35`), `late.extent` (`245` mm) |
| `physics_grad.wgsl`: pin targets gated on the capsule count (`ee_params.w` → `.z`) | `inv.pinned` (`200` mm), `frame1`, `late.*` |
| `engine.js`: one solver iteration dropped per substep | `frame1` on `cloth_sphere` (`0.23` mm) and `jelly_tet` |
| `engine.js`: prolongation pass skipped | `frame1`, `late.*` |
| `engine.js`: Planar-DAT safe radius `0.45` → `0.30` | nothing else since `jelly_tet`'s strain limit is `0.05` (it moved `late.mean_strain` on `jelly_tet` by `0.040`) |
| `engine.js`: VT contact gradient dispatch removed | nothing else since `jelly_tet`'s strain limit is `0.05` (`late.mean_strain` on `jelly_tet`: `0.025`) |
| `physics_grad.wgsl`: VT broadphase records no pairs | `late.mean_strain` on `jelly_tet` (`0.052`, limit `0.05`) |
| `engine.js`: Planar-DAT truncation not applied inside the iterations | every trajectory check, `inv.layers` (`57` vertices) |
| `engine.js`: all self-contact removed (VT/EE gradients and truncation, six lines) | `inv.layers` (`656` vertices), `late.extent` on `cloth_capsule` (`95` mm) |
| `mesh.js`: default cloth density changed | `pack` (scene changed, goldens stale) |
| `tiny_nedo_v2.metal`: membrane force × 1.02 | `gradient` on `metal-scalar` and `metal-mma` |
| `tiny_nedo_v2.metal`: epsilon `1e-5` → `1e-3` | `forward.small` on both Metal variants (`0.016` to `0.026`), `forward` on `metal-scalar` |
| `conformance_metal.mm`: trajectory skipped for every scene | `trajectory skipped, but this scene does not need self-contact` |
| `tiny_nedo_cuda.cu`: v3 level skipped (`if (false && b.num_supers > 0)`) | `forward` (`0.11` to `0.27`) and `forward.small` on every scene, `frame1` on both CUDA variants |
| `tiny_nedo_cuda.cu`: gravity × 1.02 in the vertex gradient | `gradient` on four scenes (`3.0e-5` to `4.3e-3`); on `cloth_sphere` and `cloth_capsule` contact dominates the perturbed state and it stays under the limit (`9.4e-7`) |
| `run_cuda.py`: pin targets one frame late | `frame1` (`8.3` mm) and `inv.pinned` (`6.7` mm) on `cloth_pin_drag`, both CUDA variants |

Six breaks are caught by the fingerprint only: EE disabled, the in-iteration VT
truncation removed, the same-layer test in the VT broadphase made unconditional, the
`1.01e-5` epsilon above, and, since `jelly_tet`'s strain limit was raised to `0.05` (see
Tolerances), the Planar-DAT safe radius and the VT gradient dispatch. That is what
`--strict-fingerprints` on CI is for. The values in this table were measured before the
order-independent scatter, against the goldens of that time; the breaks have not been rerun
since.

## Known differences between backends

Found while building the suite. All are inside the current tolerances, and all are
candidates for the single-source shader work. Neither side is "fixed" here:

- **Broadphase cadence.** `engine.js` rebuilds the contact pairs on iteration 0 and every
  fourth iteration; the Vulkan backend rebuilds once per substep. Both use the same
  broadphase (`physics_grad.wgsl`, section 4, and its port `broadphase_contact.comp`), so a
  broadphase at the same positions finds the same pairs on both.
- **Planar-DAT safe radius.** `engine.js` uses `0.45 * query_radius`; Vulkan uses
  `0.5 * 0.85 * query_radius` (= `0.425`).
- **Activation precision.** Vulkan stores network activations as `float16_t`
  (`nedo_encode.comp`), and Metal's MMA path feeds `half` into `simdgroup_matrix`; the
  WebGPU shaders and Metal's scalar path keep them in FP32. This is why those variants have
  their own forward-pass limits.
- **Self-contact.** The native Metal backend has no VT or EE self-contact. It runs the kernel
  tests of every scene and the trajectories of the scenes that do not depend on self-contact.
- **Defaults.** Pinch radius (`0.085` vs `0.12`), wind lift (`0.35` vs caller-supplied) and the
  disabled pull vertex (`0` vs `0xFFFFFFFF`) differ. The suite passes every parameter
  explicitly, so these do not affect results here, but they do affect applications.

## Adding a backend

A backend joins the suite by reading scene packs and writing result files. Both use the
TNPK record container, described at the top of [`lib/tnpk.mjs`](lib/tnpk.mjs), with a
header-only C++ implementation in [`lib/tnpk.hpp`](lib/tnpk.hpp). The pack records are
listed at the top of [`pack_scenes.mjs`](pack_scenes.mjs).

For each `out/packs/<scene>.tnpk`, write `out/results/<backend>-<variant>/<scene>.tnpk` with:

| Record | Type | Content |
| :--- | :--- | :--- |
| `meta.backend`, `meta.variant`, `meta.device` | u8 text | provenance; the device string decides software vs hardware limits |
| `meta.weights` | u8 text | `f32` or `f16`: which weight file ran, and so which golden applies |
| `meta.pack_fnv1a64` | u32[2] | FNV-1a 64 of the pack file, low word first |
| `fwd.update`, `fwd.log_scale` | f32[N*4], f32[3] | network output for the `k.*` inputs |
| `fwd2.update`, `fwd2.log_scale` | f32[N*4], f32[3] | network output for the `k2.*` inputs |
| `grad.grad` | f32[N*4] | physics gradient with positions = candidate = inertial = `k.pos_perturbed`, scripted motion at frame 1 |
| `traj.checkpoints` | u32[K] | copy of `t.checkpoints` |
| `traj.pos` | f32[K*N*3] | xyz after each checkpoint frame, stepping `t.frames` frames from rest |
| `traj.skipped` | u8 text | instead of `traj.*`, only if `t.self_contact` is 1 and the backend has no self-contact |

Step parameters are the `p.*` records; mirror `stepOpts()` in `run_webgpu.mjs` or
`paramsFromPack()` in `conformance_vulkan.cpp`. Scripted motion (`p.capsules`, `t.pin_vel`)
must be evaluated as in `scenes.mjs`: in double precision, rounded to f32 once. Then add the
variant to `--require` in `run.sh` or the CI job that runs it.

## Not covered yet

- **Self-contact in `cloth_sphere`.** It runs with VT and EE enabled, but removing them does
  not move any check, so it does not test them; `cloth_capsule`, `cloth_two_layer` and
  `jelly_tet` do.
- **One self-contact mechanism at a time in cloth.** VT contact, EE contact and Planar-DAT
  truncation each keep the two layers apart on their own, so removing any one of them changes
  the bits but no cloth check. `inv.layers` fires only when self-contact fails as a whole.
  On a platform without recorded fingerprints these breaks would pass.
- **Self-contact in `jelly_tet`.** Its mean strain moves by about as much without the
  self-contact force as from rounding alone (see Tolerances), so only a break as large as a
  broadphase that records no pairs shows; smaller VT breaks are caught by the fingerprint
  only. A check that separates them would need a measure that the bounce's timing does not
  dominate.
- **Small changes inside FP16-activation networks.** The Vulkan update shader's LayerNorm
  epsilon at `1e-3` stays within the Vulkan forward limits on `cloth_hang`; FP16 rounding
  of the activations is about as large as the effect. Catching it by tolerance would need a
  golden computed with the same FP16 rounding.
- **Tearing and plasticity, rods, voxel SDF colliders, two-way rigid coupling.** They need
  per-frame host logic that `demo.js` and the native demos each implement separately.
- **`demo.js`'s own configuration.** It shares the uniform layouts (`uniforms.js`) and the
  step's dispatch order (`step_sequence.js`) with `engine.js`, so the unit tests check those.
  But it builds contact pairs once per substep, where `engine.js` rebuilds them every 4
  iterations, and it uses a different Planar-DAT safe radius, so no scene runs its settings.
- **Pair-buffer overflow.** No conformance scene fills its pair buffers, so the
  deterministic rebuild after an overflow is only tested by hand, on WebGPU
  (`tools/missed_contacts.mjs` with a small `--ppe` checks the kept pairs against the
  predicted prefix).
- **Determinism on real GPUs on CI.** Repeated runs on an Apple M1 are bit-identical, and
  CI's macOS runner gives the same bits as a local M1 (its fingerprints are recorded), but
  CI's Metal job has no rerun or strict fingerprint check yet.
- **CUDA on CI, and on NVIDIA GPUs other than the T4.** CUDA runs on Colab by hand
  (`run_cuda_colab.sh`), and its limits were measured on a Tesla T4 (sm_75) only. The batched
  RL engine (`tiny_nedo_batched_cuda.cu`) is not covered by the conformance suite: it is a
  cloth-folding environment with its own energy terms, grippers and rewards.
- **Unity, Godot and Unreal.**
- **The cooperative-matrix Vulkan paths** on CI (they need hardware support). Local Windows
  coverage includes GLSL450, scalar FP16, and CoopMat on Intel Arc 140V; CoopMat2 and
  discrete-GPU conformance still need hardware coverage.
