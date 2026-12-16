# tinyNeDO

**60+ FPS neural physics optimizer** — a **26.8 KB** (`FP16` SRAM) **3-level multigrid V-cycle** variant (**Tiny-NeDO v3**) of [NeDO (Neural Deformable Optimizer)](https://zhoujingyu.com/nedo/) running 100% on-GPU across **WebGPU, Three.js, Vulkan 1.3 (`VK_KHR_cooperative_matrix`), Apple Metal, NVIDIA CUDA (Tensor Cores + Batched Multi-Env RL), Unity, Godot 4, Unreal Engine 5, and unified Slang**.

- **[Live 11-Scene WebGPU Demo → wrong-nebula.github.io/tinyNeDO](https://wrong-nebula.github.io/tinyNeDO/)** *(Chrome 113+, Edge, Safari 18+ · [UI-free showcase](https://wrong-nebula.github.io/tinyNeDO/?clean=1&showcase=1))*
- **[Interactive Technical Write-Up → wrong-nebula.github.io/tinyNeDO/paper.html](https://wrong-nebula.github.io/tinyNeDO/paper.html)** *(live WebGPU ablation, benchmarks & BibTeX)*
- **[Live Three.js WebGPU Demo → Cape, 7 Skinned Capsules & Wind](https://wrong-nebula.github.io/tinyNeDO/examples/three/)**

Simulates **autonomous PPO cloth folding**, **Cosserat elastic hair/rods**, multi-layer cloth (anisotropic Silk/Linen/Denim weaves + wind), volumetric Neo-Hookean soft bodies, **zero-readback two-way GPU rigid–deformable coupling**, **drop-in `.glb`/`.obj` GPU Mesh-to-SDF baking (`64³` `rgba16float`)**, **live cloth tearing & elastoplasticity**, **`1024²` PCF soft shadow maps**, and lock-free **VT + EE Planar-DAT** contact safety.

![Autonomous PPO Cloth Folding & Cosserat Elastic Hair](assets/scenes_rl_hair.png)

![Tiny-NeDO v3 Interactive Physics Scenes](assets/scenes_v3.png)

---

## Quick Start

Serve the repository with any static HTTP server (zero build step):

```bash
git clone https://github.com/wrong-nebula/tinyNeDO.git
cd tinyNeDO
python3 -m http.server 8000
# Main 11-scene sandbox: http://localhost:8000/
# Interactive write-up:  http://localhost:8000/paper.html
# Three.js WebGPU demo:  http://localhost:8000/examples/three/
```

URL flags: `?scene=rl_fold|hair_rods|hammock2way|torusknot|tear|...`, `?clean=1` (hide HUD), `?clean=1&showcase=1` (looping showcase), `?f32=1` (force FP32), `?nosubgroups=1` (disable WebGPU `subgroups`). Open **Tune / Drop ▾** in the HUD to switch **Silk / Linen / Denim**, tune live wind & stiffness, or **drag-and-drop any `.glb` / `.obj` mesh** to bake a `64³` 3D SDF collider (`shaders/mesh_to_sdf.wgsl`) or drape it as cloth on-GPU.

---

## Scenes & Three.js WebGPU Drop-In

| Scene | Solver & Coupling | Mesh (Physics → Subdiv / Ribbon) | Live FPS |
| :--- | :--- | :--- | :---: |
| [**RL Cloth Fold**](assets/scenes/scene_rl_fold.png) | Live PPO policy (`weights/ppo_fold_policy.json`) + twin robotic grippers | `625 v` → `4,608 tris` | **59.9 FPS** |
| [**Hair / Rods**](assets/scenes/scene_hair_rods.png) | Cosserat elastic rods (`rod_grad.wgsl`) · 96 tapered strands + PCF shadows | `96 × 16 v` → `5,760 tris` | **59.9 FPS** |
| [**2-Way Rigid**](assets/scenes/scene_hammock2way.png) | Zero-readback GPU 3rd-law reaction force + torque + quaternion box | `729 v` → `5,408 tris` | **59.9 FPS** |
| [**Torus-Knot SDF**](assets/scenes/scene_torusknot.png) | `64³` `rgba16float` 3D texture voxel SDF · O(1) trilinear lookup | `735 v` → `5,120 tris` | **59.9 FPS** |
| [**Tearable Silk**](assets/scenes/scene_tear.png) | Live per-face fracture + hinge severing + elastoplastic yield | `1,225 v` → `2,312 tris` | **59.9 FPS** |
| [**3-Layer Sphere**](assets/scenes/scene_sphere3.png) | 3-layer cloth · VT+EE Planar-DAT · spinning sphere | `2,187 v` → `16,224 tris` | **58–60 FPS** |
| [**Cloth + Jelly**](assets/scenes/scene_trampoline.png) | Coupled 10:1 Neo-Hookean tets + pinned silk hammock | `841 v` (`625 tets`) → `5,808 tris` | **59.9 FPS** |
| [**Soft Jelly**](assets/scenes/scene_jelly.png) | 10:1 heterogeneous Neo-Hookean jello + tilted ABD ramp | `512 v` (`1,715 tets`) → `2,352 tris` | **59.9 FPS** |
| [**ABD Box + Cloth**](assets/scenes/scene_abd_box.png) | 2-layer cloth + dynamic machined Rigid ABD box | `1,250 v` → `9,216 tris` | **60.0 FPS** |
| [**Curtain**](assets/scenes/scene_curtain.png) | Hanging catenary sheet + swinging metallic sphere | `1,089 v` → `8,192 tris` | **60.0 FPS** |
| [**Cloth Table**](assets/scenes/scene_pull.png) | Single sheet + soft Gaussian multi-vertex finger pinch | `1,369 v` → `10,368 tris` | **59.9 FPS** |
| [**Three.js Cape**](examples/three/index.html) | Bone-pinned cape · 7 dynamic capsules · wind & anisotropy | `1,015 v` (`THREE.PlaneGeometry`) | **60.0 FPS** |

![tinyNeDO Three.js WebGPU Cape & Capsules](assets/demo_threejs.png)

Attach any indexed `THREE.BufferGeometry` in ~10 lines via [`tinynedo-three`](packages/three/README.md) (uses [`mesh.js`](mesh.js) automatic tangent `Dm^-1`, hinges, CSR, and 2-level V-cycle clustering + zero-readback GPU-to-GPU blit into TSL `StorageBufferAttribute`).

---

## WebGPU self-contact

The engine, browser demo and Three.js package adapt [NeDO’s collision search](https://github.com/zhojyu/nedo/blob/14a766475742df020e00b6a6bc626a9781d5d96f/nedo/collision/counting.py) and [Divide and Truncate (DAT)](https://github.com/zhojyu/nedo/blob/14a766475742df020e00b6a6bc626a9781d5d96f/nedo/collision/dat.py). The GPU checks vertex–triangle and edge–edge motion against separating planes before accepting predictions and solver updates. Keep edge–edge contact enabled for cloth. Start from separated surfaces. DAT limits new crossings and cannot untangle an existing intersection.

- The WebGPU solver uses mesh connectivity to exclude immediate neighbors, so disconnected panels can collide even if they start close together. Set `mesh.restExclR2 = 0` before construction to exclude only pairs that share a vertex.
- Pin targets and collider corrections participate in the same checks. Fast pins may lag their targets. Increase substeps for large moves. If a contact buffer fills, vertices in omitted pairs hold their positions until the next search.
- Run `node conformance/check_self_contact.mjs` after `npm ci --prefix conformance` to exercise the WGSL collision cases on a WebGPU adapter.

## Benchmarks

### Tiny-NeDO v3 (3-Level V-Cycle) & Batched Multi-Env CUDA RL (`B = 1..1024`)

Adding a Level-2 super-cluster hierarchy (`+2,112` weights → **`26.8 KB` FP16**, [`weights/benchmark_v3_report.json`](weights/benchmark_v3_report.json)) improves unseen 5-iteration real-time convergence on **14/14** high-resolution cloth and tet benchmarks (`-5%` to `-17%` residual across `40²` → `128²`). The batched CUDA RL engine ([`native/cuda/batched_rl_benchmark.json`](native/cuda/batched_rl_benchmark.json)) executes up to **`1,024` parallel cloth-folding RL environments** (`262K`–`295K` deformable vertices simultaneously) inside **one CUDA Graph** with `2.98e-8` per-env isolation parity:

![Tiny-NeDO v3 High-Res Convergence & Batched CUDA RL Scaling](assets/benchmark_v3_rl.png)

| Batched RL Grid | Parallel Envs (`B`) | Total Deformable Verts | 1 CUDA Graph Step (T4, 6 v3 iters) | Throughput |
| :--- | :---: | :---: | :---: | :---: |
| **`16×16` Cloth Folding** (`256 v/env`) | `64` | `16,384` | `3.21 ms` | **`19,930 env-steps/s`** |
| **`16×16` Cloth Folding** (`256 v/env`) | `256` | `65,536` | `10.38 ms` | **`24,667 env-steps/s`** |
| **`16×16` Cloth Folding** (`256 v/env`) | **`1,024`** | **`262,144`** | **`40.15 ms`** | **`25,507 env-steps/s`** |
| **`24×24` Cloth Folding** (`576 v/env`) | `64` | `36,864` | `6.33 ms` | **`10,110 env-steps/s`** |
| **`24×24` Cloth Folding** (`576 v/env`) | **`512`** | **`294,912`** | **`45.68 ms`** | **`11,209 env-steps/s`** |

### Autonomous PPO Cloth Folding (`36.9 s`) & Differentiable Physics (`torch.autograd`)

Training a 2-arm PPO folding policy directly on `BatchedTinyNedoEnv` (`B = 256` parallel deformable environments on 1× Tesla T4, [`native/cuda/train_ppo_fold.py`](native/cuda/train_ppo_fold.py)) runs **675,840 deformable env-steps in 36.9 s** (**`18,323` end-to-end training steps/s** including GAE & PPO updates), reducing fold corner error from **`41.31 cm → 3.74 cm`** (`92.7%` fold completion, [`native/cuda/ppo_fold_report.json`](native/cuda/ppo_fold_report.json)) and exporting directly to the live WebGPU `RL Cloth Fold` scene.

Wrapping Tiny-NeDO v3 in an implicit-adjoint `torch.autograd.Function` ([`native/cuda/diff_tinynedo.py`](native/cuda/diff_tinynedo.py) — Jacobi-preconditioned matrix-free CG with curvature-guarded Hessian-vector products) recovers hidden fabric moduli (`κ* = 65.0 → 65.2`, `0.3%` error) and wind force (`4.8 → 4.47`) from equilibrium vertex observations down to **`0.36 mm` vertex RMSE** ([`native/cuda/diff_physics_report.json`](native/cuda/diff_physics_report.json)):

![PPO Cloth Folding & Differentiable Physics Inverse Design](assets/benchmark_ppo_diff.png)

### Native Single-Mesh GPU Backends (Apple M1 Metal vs NVIDIA Tesla T4 CUDA)

Measured end-to-end **full physics + 16 V-cycle iterations/frame** (`2 substeps × 8 iters`, anisotropic cloth + hinges + wind + sphere + capsule) from [`native/metal/metal_benchmark.json`](native/metal/metal_benchmark.json) and [`native/cuda/cuda_benchmark.json`](native/cuda/cuda_benchmark.json):

![Native Metal vs CUDA GPU Scaling Benchmark](assets/benchmark_backends.png)

| Mesh Vertices | Apple M1 Metal (`simdgroup_matrix` MMA) | NVIDIA Tesla T4 CUDA (`wmma` + Graphs) | 1-Iter MLP Speedup vs PyTorch (T4) |
| :--- | :---: | :---: | :---: |
| **`1,089`** (`33×33`) | `4.97 ms` (**201 FPS**) | **`2.01 ms`** (**498 FPS**) | **`7.3×`** (`0.32 ms` vs `2.36 ms`) |
| **`4,096`** (`64×64`) | `7.98 ms` (**125 FPS**) | **`3.21 ms`** (**312 FPS**) | **`8.0×`** (`0.26 ms` vs `2.06 ms`) |
| **`16,384`** (`128×128`) | `33.31 ms` (**30 FPS** @ 16 it) | **`8.68 ms`** (**115 FPS**) | **`4.1×`** (`0.56 ms` vs `2.30 ms`) |
| **`65,536`** (`256×256`) | `144.74 ms` (`1.20×` vs scalar) | **`39.95 ms`** (**25 FPS** @ 16 it) | **`2.6×`** (`2.46 ms` vs `6.49 ms`) |
| **`200,704`** (`448×448`) | — | **`132.82 ms`** (`400K tris`) | **`2.3×`** (`7.97 ms` vs `18.26 ms`) |

Numerical parity vs PyTorch FP32 reference (`weights/tiny_nedo_v2_w32.f32.bin`): WGSL FP32 **`1.16e-9`**, WGSL FP16 SRAM **`2.00e-6`**, Metal `simdgroup_matrix` **`4.01e-6`**, CUDA FP16 Tensor Core `wmma` **`9.10e-6`** (Vulkan `VK_KHR_cooperative_matrix` parity: **`1.32e-6`** vs Repo GLSL / **`5.45e-6`** vs Scalar FP16).

### Native Vulkan 1.3 + Cooperative Matrix (`Intel Lunar Lake Xe2` & `NVIDIA RTX 4090`)

Measured on **Intel Graphics (LNL / Xe2, `8×16×16` XMX)** at full boost clocks (`2050 MHz`), comparing the live-switchable Vulkan compute paths (`native/vulkan/`, Linux & Windows MSVC builds, adaptive CoopMat / CoopMat2 / Scalar FP16 auto-selection):

| Workload (16 solver iters) | Repo GLSL 450 | Scalar FP16 | **CoopMat XMX (`8×16×16`)** | Speedup vs Scalar / Repo |
| :--- | ---: | ---: | ---: | :---: |
| `33×33` (`1,089 v`, 16 iters) | 4.63 ms | 4.64 ms | **2.18 ms** *(459 FPS)* | **2.13×** / **2.13×** |
| `48×48` (`2,304 v`, 16 iters) | 6.37 ms | 6.63 ms | **3.13 ms** *(320 FPS)* | **2.12×** / **2.04×** |
| `64×64` (`4,096 v`, 16 iters) | 7.26 ms | 9.31 ms | **4.10 ms** *(244 FPS)* | **2.27×** / **1.77×** |
| `128×128` (`16,384 v`, 16 iters) | 29.87 ms | 35.75 ms | **16.58 ms** *(60.3 FPS)* | **2.16×** / **1.80×** |
| `181×181` (`32,761 v`, 16 iters) | 58.14 ms | 65.93 ms | **40.68 ms** *(24.6 FPS)* | **1.62×** / **1.43×** |
| **3-Layer Sphere** (`sphere3`, full v3 scene + self-contact) | 8.37 ms | 8.71 ms | **4.33 ms** *(231 FPS)* | **2.01×** / **1.93×** |

On **NVIDIA GeForce RTX 4090** (16 solver iters, median GPU timestamps), `Auto` selects `VK_NV_cooperative_matrix2` on smaller/medium meshes and `VK_KHR_cooperative_matrix` at `256×256`: **`1.325 ms`** (`33×33`, CoopMat2 vs `1.727 ms` Scalar), **`2.107 ms`** (`128×128`, CoopMat2 vs `2.874 ms` Scalar), and **`5.981 ms`** (`256×256`, CoopMat vs `6.462 ms` Scalar).

See [`native/vulkan/README.md`](native/vulkan/README.md) for Linux (`make`/`CMake`) and Windows (`build.ps1`/MSVC) build, parity test, and interactive Dear ImGui demo instructions.

### Model Footprint, WebGPU Throughput & Unseen Convergence

![Model Footprint & Live 60 FPS WebGPU Throughput](assets/benchmark_perf.png)

![Unseen Convergence Across 5 Scenes](assets/benchmark_convergence.png)

| Unseen Scene | `dt = 1/60 s` (5 / 10 / 20 it) | `dt = 1/120 s` (5 / 10 / 20 it) | `dt = 1/300 s` (5 / 10 / 20 it) |
| :--- | :---: | :---: | :---: |
| **`cloth_24x24`** (576 v) | `0.0829` / `0.0133` / **`0.0038`** | `0.0638` / `0.0092` / **`0.0007`** | `0.0260` / `0.0021` / **`0.0001`** |
| **`cloth_40x40`** (1,600 v) | `0.0854` / `0.0121` / **`0.0020`** | `0.0615` / `0.0090` / `0.0015` | `0.0388` / `0.0039` / **`0.0002`** |
| **`cloth_2layer`** (Planar-DAT) | `0.0903` / `0.0131` / `0.0034` | `0.0649` / `0.0079` / **`0.0005`** | `0.0292` / `0.0017` / **`0.0001`** |
| **`cloth_box`** (Rigid ABD Box) | `0.0759` / `0.0093` / `0.0012` | `0.0503` / `0.0065` / **`0.0002`** | `0.0221` / `0.0012` / **`0.0001`** |
| **`tet_7x7x7`** (50:1 stiff tets) | `0.1464` / `0.0248` / `0.0018` | `0.0771` / `0.0090` / **`0.0002`** | `0.0260` / `0.0088` / `0.0006` |

---

## Engines, Native Backends & Single-Source Shaders

All backends load the **same `26.8 KB` v3 (or `22.5 KB` v2) FP16 weight file** ([`weights/tiny_nedo_v3_w32.f16.bin`](weights/tiny_nedo_v3_w32.f16.bin) · [`weights/tiny_nedo_v2_w32.f16.bin`](weights/tiny_nedo_v2_w32.f16.bin)):

| Target | Path | Highlights |
| :--- | :--- | :--- |
| **WebGPU Core (v3)** | [`engine.js`](engine.js) ([types](engine.d.ts)) · [`mesh.js`](mesh.js) · [`mesh_io.js`](mesh_io.js) · [`shaders/`](shaders/) | 3-level V-cycle (`tiny_nedo_v3_super.wgsl`), VT + EE self-contact, Planar-DAT, tets, capsules, pin targets. The browser demo ([`demo.js`](demo.js)) adds GPU `.glb`/`.obj` Mesh-to-SDF (`mesh_to_sdf.wgsl`), Cosserat rods (`rod_grad.wgsl`), 2-way GPU rigid, tearing, `1024²` PCF shadows + Silk/Linen/Denim |
| **Three.js WebGPU** | [`packages/three/`](packages/three/README.md) · [`examples/three/`](examples/three/index.html) | `tinynedo-three` `0.3.0`: `TinyNedoThreeCloth.fromBufferGeometry`, TSL `StorageBufferAttribute` zero-readback blit |
| **Vulkan 1.3 (`CoopMat`)** | [`native/vulkan/`](native/vulkan/README.md) | Full v3 3-level V-cycle + adaptive `VK_KHR_cooperative_matrix` (`8×16×16` XMX & `16×16×16` subgroup32) / `CoopMat2` / Scalar FP16 + Linux & Windows MSVC + Dear ImGui desktop demo (12 scenes + 128×128 stress test) |
| **Apple Metal (`MSL`)** | [`native/metal/`](native/metal/README.md) | Full v3 3-level V-cycle + `<16 KB` `threadgroup` SRAM + `simdgroup_half8x8 -> float8x8` MMA + C API (0 warnings) |
| **NVIDIA CUDA + RL + Diff** | [`native/cuda/`](native/cuda/README.md) · [`pyproject.toml`](native/cuda/pyproject.toml) | `16×16×16` FP16 Tensor Core `wmma` + CUDA Graphs + `BatchedTinyNedoEnv` (`B = 1..1024`), `train_ppo_fold.py`, `diff_tinynedo.py` |
| **Unified Slang** | [`shaders/slang/`](shaders/slang/build_shaders.sh) | Verified `slangc` build: all 13 v3 kernels compile cleanly across **65/65 targets** (**SPIR-V, HLSL, MSL, WGSL, CUDA**) |
| **Unity (UPM)** | [`integrations/unity/`](integrations/unity/README.md) | `engine.js`'s v3 step as HLSL compute + C# (`TinyNedoSolver`, and `mesh.js` in C#); `TinyNedoCloth` component (pins, sphere/box/capsule colliders, wind, VT + EE self-contact) writes the mesh's vertex buffer on the GPU, no readback; passes the conformance suite (run by hand on an RTX 4090) |
| **Godot 4** | [`integrations/godot/`](integrations/godot/README.md) | `RenderingDevice` compute addon (`tiny_nedo_cloth.gd` + v3 Vulkan/Metal/D3D12 GLSL 450 `tiny_nedo_v3_super.glsl`) |
| **Unreal Engine 5** | [`integrations/unreal/`](integrations/unreal/README.md) | `TinyNedo.uplugin`, `UTinyNedoComponent`, `FGlobalShader` + `FRDGBuilder`, v3 USF compute (`TinyNedoV3Super.usf`) |
| **Conformance Suite** | [`conformance/`](conformance/README.md) | Same scene packs through WebGPU (`engine.js` on Dawn) and native Vulkan on software Vulkan (Mesa lavapipe), and native Metal and CUDA (Colab T4) on real GPUs: kernel parity, first-frame and aggregate trajectory checks vs goldens, run-twice determinism |
| **CI Validation** | [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | JS ESM, Python and shell syntax; unit tests (uniform layouts vs WGSL, step order, `.d.ts` files vs the JS); a `tsc` check of the `.d.ts` files ([`tests/types/`](tests/types/)); `packages/three` bundle and types up to date; weight binary/manifest parity; markdown link & PNG hygiene; Linux/Windows Vulkan and macOS Metal builds; the [conformance suite](conformance/) on lavapipe and Metal |

---

## Training

Self-supervised batched PyTorch trainer (incremental potential loss + Planar-DAT rollouts + LayerNorm folding + `f16`/`f32` export & parity check):

```bash
# Train 2-level v2 from scratch:
TINY_NEDO_STEPS=30000 python3 train/train_tiny_nedo_v2.py

# Warm-start & train 3-level v3 (26.8 KB FP16) on high-res 48²–80² cloth + tets:
TINY_NEDO_V3_STEPS=7000 python3 train/train_tiny_nedo_v3.py
```

---

## License & Attribution

Released under the **Apache License 2.0** ([LICENSE](LICENSE)) — the same license as the original [NeDO](https://github.com/zhojyu/nedo) project by Jingyu Zhou et al.
