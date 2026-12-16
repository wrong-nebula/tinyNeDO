# Tiny-NeDO Native Vulkan 1.3 Compute Backend (CoopMat / CoopMat2)

Full native Vulkan 1.3 + Dear ImGui port of **Tiny-NeDO v3** (12 interactive scenes: 3-Layer Sphere, Trampoline, Curtain+Wind, Hammock 2-Way Rigid, Torus Knot SDF, Cloth Table, Cape+Capsules, Live Tearing, Soft-Body Jelly, ABD Rigid Box, PPO RL Cloth Fold, Cosserat Hair Rods, plus 128×128 Stress Test) featuring Auto selection and four live-switchable Stage-2/Stage-3 execution paths:

- **`TINYNEDO_VK_MODE_AUTO` (`-1`, demo default)**: On solver creation, checks Repo GLSL, Scalar FP16 and supported matrix paths against Scalar FP16 for update/log-scale parity. It warms up the passing candidates and selects the fastest for that mesh by median GPU forward-pass time in rotating order.
- **CoopMat (`TINYNEDO_VK_MODE_COOPMAT`, `2`)**: `VK_KHR_cooperative_matrix`, using `8×16×16` FP16→FP32 tiles with 16-lane subgroups or `16×16×16` tiles with 32-lane subgroups. `TINYNEDO_VK_MODE_COOPMAT_XMX` remains a source-compatibility alias.
- **CoopMat2 (`TINYNEDO_VK_MODE_COOPMAT2`, `3`)**: `VK_NV_cooperative_matrix2` flexible dimensions with 32-lane subgroups and wider `16×32×16` / `16×32×32` tiles. Requires the extension, feature bit, supported dimensions/types/scope, and compiled shaders; an extension name alone does not enable it.
- **`TINYNEDO_VK_MODE_SCALAR_F16` (`1`)**: Native FP16 weights + `subgroupAdd`/`subgroupMax` reductions (no CoopMat).
- **`TINYNEDO_VK_MODE_REPO_GLSL450` (`0`)**: Packed FP16 weights with `unpackHalf2x16()` and barrier-based shared-memory pooling.

## Windows: Clone, Build & Run

Install these once:

- **Git for Windows**.
- **Visual Studio 2022 or newer**, or **Visual Studio Build Tools**, with the **Desktop development with C++** workload. Include the MSVC x64 compiler, a Windows SDK, and **C++ CMake tools for Windows** (or install CMake 3.24+ separately and add it to `PATH`).
- The [LunarG Vulkan SDK](https://vulkan.lunarg.com/sdk/home#windows), including `glslangValidator` and SPIR-V Tools (`spirv-val`). Open a new terminal after installation so `VULKAN_SDK` and `PATH` are updated.
- An up-to-date GPU driver supporting Vulkan 1.3, FP16 storage/arithmetic and the device-scope Vulkan memory model. Cooperative matrices are optional.

From a normal PowerShell terminal (no Developer Command Prompt, GNU Make, WSL, Python, or manually installed GLFW required):

```powershell
git clone --recursive https://github.com/wrong-nebula/tinyNeDO.git
cd tinyNeDO\native\vulkan

# Equivalent to Linux's: make -j$(nproc) all && make test && make demo
powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 all
if ($LASTEXITCODE -eq 0) { powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 test }
if ($LASTEXITCODE -eq 0) { powershell -NoProfile -ExecutionPolicy Bypass -File .\build.ps1 demo }
```

`-ExecutionPolicy Bypass` applies only to that PowerShell process; it does not change your machine's execution policy. If script execution is already allowed, the shorter equivalent is:

```powershell
.\build.ps1 all,test,demo
```

The script discovers Visual Studio using `vswhere`, uses its bundled CMake when CMake is not on `PATH`, and builds x64 Release binaries. CMake uses an installed GLFW CMake package if available; otherwise it downloads and builds pinned GLFW 3.4 sources on the first configuration (internet access required). Dear ImGui and Vulkan headers come from the checked-in submodule revisions. For a clone made without `--recursive`, run `git submodule update --init --recursive` first.

All commands resolve paths relative to the script, so they also work when invoked from another directory. Available actions are `all` (default), `test`, `demo`, `run` (benchmark), and `clean` (remove compiled outputs, retain the configuration/dependency cache). Failed builds or tests stop the script and return a nonzero exit code.

```powershell
.\build.ps1 all -Configuration Debug -Jobs 2
.\build.ps1 demo -SmokeFrames 12       # Bounded graphical smoke test
.\build.ps1 run                       # Standalone benchmark
```

Build artifacts live in `build\windows`, with executables in `build\windows\bin\Release` and SPIR-V in `build\windows\shaders`. `test` runs the GPU parity suite, including matrix tile tails and Auto selection, through CTest. The script supplies absolute weights/shader paths when launching applications. You can also open `build\windows\tinynedo_vulkan.sln` in Visual Studio; application debug arguments are preconfigured.

CMake also embeds the configured absolute weights and shader paths as executable defaults, so you can launch the binaries directly from any working directory, without the helper. For example, from the repository root:

```powershell
.\native\vulkan\build\windows\bin\Release\bench_vulkan.exe
.\native\vulkan\build\windows\bin\Release\demo_vulkan.exe
```

Command-line weights/shader paths still override these defaults. If you move the checkout or build directory after compiling, reconfigure and rebuild to update the embedded defaults. Benchmark JSON output remains relative to your current working directory unless an output path is supplied.

VSync defaults to **off on Windows and Linux**, including direct executable launches and the build helpers. Enable it explicitly in the HUD if desired. With VSync off, the renderer prefers immediate presentation, then mailbox; FIFO is used only if the surface offers neither, with an explicit diagnostic. The live GPU MHz readout is Linux/Intel-specific and is not polled on Windows. The benchmark action is intentionally uncapped. CI builds the Windows executables and validates every shader; running tests or the demo requires a real Vulkan-capable GPU and, for the demo, a desktop session.

### CMake without the helper

With CMake on `PATH`, the standard build workflow also works from this directory. CMake discovers Visual Studio automatically on Windows:

```powershell
cmake -S . -B build\windows -A x64
cmake --build build\windows --config Release --parallel 2
ctest --test-dir build\windows -C Release --output-on-failure
cmake --build build\windows --config Release --target demo
```

Use the same generator/build directory across commands. If Vulkan tools cannot be found, verify `VULKAN_SDK` points to the SDK installation and that its `Bin` directory contains both `glslangValidator.exe` and `spirv-val.exe`.

## Linux: Prerequisites

- Vulkan 1.3 driver + loader (`libvulkan-dev`)
- GPU support for FP16 storage/arithmetic and the device-scope Vulkan memory model; matrix extensions are optional. Fixed-point gradient scatter uses integer atomics, not FP32 atomic add.
- GLFW 3 (`libglfw3-dev`)
- `glslangValidator` (`glslang-tools`) & `spirv-val` (`spirv-tools`)
- `g++` with C++17 support

Install the build dependencies before running `make` (GLFW is a system
dependency, not one of the bundled submodules):

```bash
# Ubuntu / Debian:
sudo apt-get install build-essential pkg-config libvulkan-dev libglfw3-dev glslang-tools spirv-tools

# CachyOS / Arch Linux:
sudo pacman -S --needed base-devel pkgconf vulkan-headers vulkan-icd-loader glfw glslang spirv-tools
```

`fatal error: GLFW/glfw3.h: No such file or directory` means the GLFW development
headers are missing. Install `libglfw3-dev` on Ubuntu/Debian, not just the runtime
library.

## Linux: Clone, Build & Run

```bash
git clone --recursive https://github.com/wrong-nebula/tinyNeDO.git
cd tinyNeDO/native/vulkan

# Build demo, parity test suite, and benchmark:
make -j$(nproc) all

# Run interactive Vulkan + ImGui demo (VSync off by default, live GPU MHz HUD):
make demo

# Run parity tests, including matrix tile tails and Auto selection:
make test

# Compare supported paths on 33×33 through 256×256 grids; save vulkan_benchmark.json:
make run
```

*(You can override `VK_INC=/usr/include` or `IMGUI_DIR=/path/to/imgui` if you prefer system/custom copies instead of the `third_party/` submodules.)*

GLFW compiler/linker flags are discovered with `pkg-config` when available,
with the existing `-lglfw` fallback for standard system installations. For a
custom GLFW installation, set `PKG_CONFIG_PATH` to its pkg-config directory or
override `GLFW_CFLAGS` and `GLFW_LIBS` when invoking `make`.

CoopMat2 shaders are built automatically when `glslangValidator` supports
`GL_NV_cooperative_matrix2`. Older shader compilers still build the other paths;
missing CoopMat2 shaders produce an explicit runtime diagnostic and are excluded
from Auto. Without matrix support, Auto compares Repo GLSL and Scalar FP16.

To force a backend or run a short graphical check:

```bash
./build/demo_vulkan --backend coopmat2
./build/demo_vulkan --backend auto --smoke-frames 3
# Backend names: auto, repo, scalar, coopmat, coopmat2.
```

The standalone benchmark checks parity before timing. Each full-step sample
starts from the same reset state; backend order rotates, and results use medians
of 15 GPU-timestamp samples after warm-up. Unsupported paths are reported as
unavailable, not timed through a fallback. The fourth positional benchmark
argument optionally limits the largest grid side, for example:

```bash
./build/bench_vulkan ../../weights/tiny_nedo_v3_w32.f16.bin build comparison.json 64
# Force all trajectory tests to CoopMat (2) or CoopMat2 (3); default is Auto (-1):
./build/test_parity_vulkan ../../weights/tiny_nedo_v3_w32.f16.bin build 3
```

## Device-local storage, VRAM and ReBAR

`TINYNEDO_VK_MEMORY` selects solver storage **before process startup**:

| Value | Storage policy |
| --- | --- |
| `auto` (default) | CPU-mapped device-local storage on integrated GPUs; unmapped device-local storage on other GPUs. |
| `device` | Require device-local storage, never map it, and use reusable staging buffers for uploads/readbacks. |
| `mapped` | Require device-local, host-visible, host-coherent storage. This uses UMA on integrated GPUs or a CPU-visible VRAM aperture on discrete GPUs. |

Neither storage path silently falls back to host-only memory. Unsupported memory
types, exhausted mapped apertures, and allocation failures are explicit errors;
use `device` if the GPU cannot accommodate `mapped`. Mapped VRAM does not prove
Resizable BAR is enabled: that is a BIOS/driver setting, and a small BAR can also
expose some host-visible VRAM. Windows/driver residency management still applies.
On UMA both policies use shared physical memory; forcing `device` there exercises
the staging path but cannot predict a discrete GPU's PCIe/VRAM performance.

All neural iterations and physics substeps remain GPU-resident in one cached
compute command buffer. Initialization/reset uploads are batched; pin updates
are uploaded before the next submission. Rendering reads the same GPU buffers.
Positions, gradients and inference outputs are downloaded only when explicitly
requested by a CPU API (for example mouse picking or parity checks). The position
pointer API now returns a synchronous snapshot, valid until its next call or
solver destruction, rather than a live mapped buffer. The synchronous step and
profiling APIs still wait once per complete step. The demo uses asynchronous
submission so CPU UI/command recording can overlap simulation.
Uniforms and staging remain host-visible in both policies.

From `native\vulkan`, compare the same bounded workload on a discrete GPU:

```powershell
.\build.ps1 all -Jobs 2
$weights = '..\..\weights\tiny_nedo_v3_w32.f16.bin'
$shaders = '.\build\windows\shaders'
$bench = '.\build\windows\bin\Release\bench_vulkan.exe'

$env:TINYNEDO_VK_MEMORY = 'device'
& $bench $weights $shaders device.json 64 --profile
$env:TINYNEDO_VK_MEMORY = 'mapped'
& $bench $weights $shaders mapped.json 64 --profile
Remove-Item Env:TINYNEDO_VK_MEMORY
```

Increase `64` up to `256` for larger workloads. The startup diagnostic and JSON
report device-local storage capacity and its mapped subset; `device` must report
zero mapped storage bytes. `--profile` additionally records three-sample
per-pass GPU medians for every supported backend. Instrumented totals can differ
from ordinary step timings, and medians of individual passes need not sum to the
median total. GPU timestamps exclude CPU transfers/reset/readback overhead and
are not end-to-end frame timings. Compare identical grid sizes, backends, driver
settings and thermal conditions; run GPU-heavy comparisons serially.

For a quick staged-memory regression check (also registered as CTest
`storage_device`), or a bounded demo:

```powershell
$env:TINYNEDO_VK_MEMORY = 'device'
.\build\windows\bin\Release\test_parity_vulkan.exe $weights $shaders -1 --storage-only
.\build\windows\bin\Release\demo_vulkan.exe --smoke-frames 3
Remove-Item Env:TINYNEDO_VK_MEMORY
```

On Linux use `TINYNEDO_VK_MEMORY=device ./build/demo_vulkan` or
`TINYNEDO_VK_MEMORY=mapped make test`. For synchronization validation, install the
Vulkan validation layer and set `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`
and `VK_LAYER_VALIDATE_SYNC=1`; unset them before measuring performance.

### Global neural work

For meshes with at least 1,024 vertices, a single final reduction computes the
gradient RMS instead of every encoder workgroup rescanning all partials. A
single parallel 32-output control head computes the next log-scale and step
scale, then the finish workgroups apply it to vertices. Smaller meshes retain
the original fused work to avoid extra dispatch overhead. Both ordinary and
profiled steps share this scheduling. The reduction/FMA orders and FP16/FP32
precision are preserved; Auto still selects among the supported MLP backends.

Both non-matrix paths process four independent output channels at a time,
without changing the order of each FP32 dot product. Both matrix updates
use two lanes per vertex to gather 8 (SIMD16) or 16 (SIMD32) CSR rows
concurrently. They read weights directly, and SIMD16 applies biases and
activations in registers. Rebuild shaders and binaries together when updating.

### Asynchronous submission and CUDA-inspired experiments

`tinynedo_vulkan_step_async` submits the same cached, complete solver step and
returns without waiting for completion. `tinynedo_vulkan_wait_step` waits and
retrieves its GPU time later. One submission may be in flight per solver;
subsequent steps, mutations and readbacks wait before reusing its resources.
Callers must serialize access to a shared queue and protect externally consumed
solver buffers. The demo retains its previous-frame fence, submits compute and
rendering on the same queue, and uses a compute-write-to-shader-read barrier.
It collects simulation timestamps on the following frame, not immediately after
submission. Hair ribbon generation still has a separate synchronous submission.
This overlaps CPU work with physics, not dependent solver iterations with each
other. `--sync-step` restores blocking simulation for comparisons.

Set these overrides before solver creation:

| Environment variable | Values | Purpose |
| --- | --- | --- |
| `TINYNEDO_VK_DAT_INIT` | `separate` (default), `fused` | Initialize truncation fractions in predictor/neural-finish producers instead of separate dispatches. Full VT/EE truncation and acceptance remain intact. |
| `TINYNEDO_VK_UPDATE_VERTS` | `32`, `64` | Override the number of vertices per cooperative-matrix update workgroup. |

With no override, SIMD16 CoopMat defaults to **64 vertices** when the device
meets the workgroup, subgroup and shared-memory limits. Otherwise the default
is **32**, including SIMD32 CoopMat and CoopMat2. Forcing 64 on an unsupported
matrix device fails explicitly. Auto selects the backend, not the workgroup size.

| Vertices per update workgroup | Threads | SIMD16 shared memory | SIMD32 shared memory |
| ---: | ---: | ---: | ---: |
| 32 | 64 | 8 KiB | 12 KiB |
| 64 | 128 | 16 KiB | 24 KiB |

`bench_vulkan` (per grid), `bench_scenes_vulkan` and `demo_vulkan` report
the solver's resolved matrix setting as `update_vertices` in JSON. Repo GLSL
and Scalar FP16 do not use this setting.

`bench_scenes_vulkan` benchmarks preset solver workloads without rendering or
CPU animation, using fixed colliders and pins. Each sample resets the complete
simulation, advances `--warmup` frames, then averages `--frames` complete steps.
The reported result is the median across those sample averages; JSON also
contains the individual GPU sample averages. `--snapshot` writes final
`N * vec4` FP32 positions for each sample. Fixed-point integer scatter makes
gradient sums independent of contact ordering. Compare bytes on the same
device, driver and backend, not across different precision or reduction paths.

```powershell
.\build.ps1 all -Jobs 2
$sceneBench = '.\build\windows\bin\Release\bench_scenes_vulkan.exe'
& $sceneBench --scene sphere3 --mode 2 --json sphere-default.json
& $sceneBench --scene sphere3 --mode 2 --warmup 220 --json sphere-settled.json

$env:TINYNEDO_VK_DAT_INIT = 'fused'
& $sceneBench --scene sphere3 --mode 2 --json sphere-fused.json
Remove-Item Env:TINYNEDO_VK_DAT_INIT

$env:TINYNEDO_VK_UPDATE_VERTS = '64'
& $sceneBench --scene stress --mode 2 --json stress-wide.json
Remove-Item Env:TINYNEDO_VK_UPDATE_VERTS

$demo = '.\build\windows\bin\Release\demo_vulkan.exe'
& $demo --scene sphere3 --backend coopmat --smoke-frames 72 --max-fps 60 --benchmark-json async.json
& $demo --scene sphere3 --backend coopmat --smoke-frames 72 --max-fps 60 --benchmark-json sync.json --sync-step
```

For Linux use `./build/bench_scenes_vulkan` with the same options and normal shell
environment-variable syntax. `--async` on the headless benchmark measures enqueue
cost but immediately waits afterward; it is not an end-to-end rendering speedup
test. The demo benchmark waits for each rendered frame to finish, excludes its
first 12 frames, and reports median completed-frame latency, simulation GPU time
and step-call CPU time. The optional FPS cap is excluded from that latency.
It does not measure uncapped steady-state FPS. Repeat comparisons in alternating
order, run serially, and disable validation layers for timings.

## Measured Performance

### CUDA-inspired scheduling experiments (Intel Arc 140V, Windows)

These measurements predate the SIMD16 update changes and used CoopMat,
mapped UMA storage, separate DAT initialization and 32-vertex workgroups.
Four alternating sync/async runs per scene plus a final sphere confirmation
(five sphere runs per mode), each 72 frames with the first 12 excluded and a
60 FPS thermal cap. Values below are medians of the per-run median
completed-frame latencies, not an uncapped FPS claim:

| Rendered workload | Synchronous | Asynchronous | Latency reduction |
| --- | ---: | ---: | ---: |
| `sphere3` | 7.82 ms | 7.54 ms | 3.7% |
| `cape` | 7.72 ms | 6.72 ms | 12.9% |
| `trampoline` | 7.66 ms | 7.26 ms | 5.2% |

Median step-call CPU time fell from approximately 5.9-6.4 ms to 0.13-0.15 ms.
GPU simulation time did not consistently decrease; the gain is CPU/GPU overlap.
Individual runs varied with GPU clocks, scheduling and contact trajectories.

The shader experiments were mixed. Across two runs of the fixed-preset
benchmark (12 warmup frames, three samples of 12 measured steps), DAT fusion
changed early-scene GPU time by approximately -0.3% for sphere, +2.4% for Cape,
-0.9% for Trampoline and +0.2% for Hair/Rods (negative is faster). The 64-vertex
variant versus fused 32-vertex workgroups ranged from about 1.4% faster to 1.9%
slower. A settled-sphere run favored fusion, but that did not generalize across
workloads. DAT fusion remains opt-in.
SIMD32/CoopMat2 shaders compile and pass SPIR-V validation, but their performance
was not measured on this SIMD16 Intel host.

### RTX 4090 and integrated Radeon, fixed-point scatter

`bench_vulkan` full-step GPU time in ms, before → after tiled updates and
contact-search optimizations. The baseline is `008b7d2` on NVIDIA and
`8644bee` on Radeon (same shaders, obsolete float-atomic requirement removed).
The optimized build (`d690e02`) uses the full measured contact extent, even
where the baseline capped it.

The synthetic grid uses two levels, two substeps and eight iterations per
substep. Each run takes the median of 15 samples per backend after three
warmups, rotating backend order. The baseline is one run; optimized times
average two run medians with the comparison order reversed. These are
simulation times, not rendered frame times.

| GPU / grid | Repo GLSL | Scalar FP16 | CoopMat | CoopMat2 |
| --- | ---: | ---: | ---: | ---: |
| RTX 4090 / 64×64 | 2.16 → 1.53 | 1.96 → 1.55 | 1.52 → 1.19 | 1.51 → 1.19 |
| RTX 4090 / 128×128 | 3.48 → 2.52 | 3.35 → 2.51 | 2.54 → 1.88 | 2.52 → 1.89 |
| RTX 4090 / 181×181 | 5.59 → 3.91 | 5.42 → 3.98 | 4.39 → 2.85 | 4.37 → 2.84 |
| RTX 4090 / 256×256 | 10.40 → 7.21 | 10.08 → 7.32 | 8.42 → 5.37 | 8.35 → 5.31 |
| Ryzen 9 7950X iGPU / 64×64 | 48.53 → 10.35 | 37.05 → 10.98 | — | — |
| Ryzen 9 7950X iGPU / 128×128 | 198.61 → 41.59 | 142.37 → 45.01 | — | — |
| Ryzen 9 7950X iGPU / 181×181 | 413.13 → 88.48 | 298.42 → 97.51 | — | — |
| Ryzen 9 7950X iGPU / 256×256 | 877.59 → 200.26 | 646.95 → 221.02 | — | — |

NVIDIA 580.159.03 used staged device-local storage; RADV RAPHAEL_MENDOCINO
(Mesa 25.2.8) used mapped UMA. At 256×256, `--profile` showed the RTX 4090
CoopMat2 update falling from 1.91 to 0.84 ms and broadphase from 3.62 to
1.65 ms. On Radeon scalar FP16, the update fell from 428.55 to 82.87 ms
and broadphase from 141.01 to 62.93 ms. All six
conformance scenes matched the corresponding pre-optimization result bytes
on each tested backend. Auto still measures the local GPU; the fastest
matrix tile is not universal.

### Intel Lunar Lake Xe2 (original 16-lane CoopMat measurements)

| Scene | CoopMat | Scalar FP16 | Notes |
| --- | ---: | ---: | --- |
| `sphere3` (settled, 220+ frames) | **4.33 ms** | 8.71 ms | **2.01×** faster at full boost (`2050 MHz`) |
| `sphere3` (peak impact) | **5.34 ms** | — | 3-layer cloth + self-contact |
| `trampoline` | **2.48 ms** | — | 2-way rigid + cloth |
| `jelly` (soft-body tet) | **2.21 ms** | — | Volumetric tetrahedral FEM |
| `abd_box` | **3.40 ms** | — | Affine Body Dynamics |
| `bench_vulkan` 128×128 (16 iters) | **18.74 ms** | — | 53.3 FPS; **2.18×** 1-iter NN vs Scalar |

*Parity*: CoopMat vs Repo GLSL max abs diff = `1.317e-06` (FP16 tolerance).

## Interactive Controls
- **HUD Panel**: Full v3 parity controls (12 scenes + 128×128 stress test, Fabric presets, Iterations, Wind, Gravity, Tear/Plasticity, RL Fold, VSync toggle, live GPU MHz readout, and backend benchmark)
- **Left-Drag / Scroll**: Orbit / Zoom · **`Shift` + Left-Drag**: Soft Pinch-Pull cloth
- **`B`**: Cycle **Auto** / **Repo GLSL** / **Scalar FP16** / **CoopMat** / **CoopMat2**, skipping unavailable paths. The HUD badge and window title show the active backend.
- **`Space` / `R` / `Esc`**: Pause / Reset / Quit
