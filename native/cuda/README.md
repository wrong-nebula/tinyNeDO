# tinyNeDO Native NVIDIA CUDA (`wmma` FP16 Tensor Cores + Batched RL)

Native CUDA + PyTorch C++ extensions with `16×16×16` FP16 Tensor Core (`nvcuda::wmma`) MLP kernels (`45.6 KB` static SM shared memory), warp-shuffle reductions, 3-level V-cycle support, and zero-overhead CUDA Graph capture:

- **Single-Mesh Solver (`bench_cuda.py`):** Up to `200K+` vertices (`400K` tris), `498 FPS` on `1.1K` verts and `115 FPS` on `16.4K` verts (`Tesla T4`).
- **Batched Multi-Env RL (`BatchedTinyNedoEnv` / `bench_batched_rl.py`):** 2D-grid `(ceil(N/64), B)` parallel cloth-folding RL environments (`B = 1..1024`) with selective GPU resets, dual-gripper pin actions `[B, 6]`, dense folding rewards `[B]`, and **25,507 env-steps/s** at `B = 1024` (`262K` verts) in one CUDA Graph.

## Build & Benchmark

```bash
cd native/cuda
pip install --no-build-isolation -e .
python3 bench_cuda.py ../../weights/tiny_nedo_v2_w32.f16.bin ../../weights/tiny_nedo_v2_w32.f32.bin cuda_benchmark.json
python3 bench_batched_rl.py ../../weights/tiny_nedo_v3_w32.f16.bin batched_rl_benchmark.json
```

### Linux toolkit and host compiler

`bench_cuda.py` builds its extension directly, so an editable package install is
not required when CUDA-enabled PyTorch, NumPy, Ninja and a CUDA toolkit are
already installed. Select a host compiler supported by that toolkit rather than
using `--allow-unsupported-compiler`. For example, on Ubuntu with GCC 15 as the
system default, the RTX 4090 path builds with CUDA 12.6 and GCC 12:

```bash
cd native/cuda
CUDA_HOME=/usr/local/cuda CC=gcc-12 CXX=g++-12 MAX_JOBS=2 \
  python3 bench_cuda.py ../../weights/tiny_nedo_v2_w32.f16.bin \
  ../../weights/tiny_nedo_v2_w32.f32.bin /tmp/cuda_benchmark.json
```

Adjust the toolkit and compiler paths for the machine. The benchmark targets
the detected GPU architecture (`sm_89` on RTX 4090) and reports FP32-reference,
scalar and WMMA differences before timing.

The single-mesh benchmark uses **v2 weights**; the batched RL path supports v3.
Its full-step results are not directly comparable with the Vulkan benchmark:
the scripts use different weights, hinge/coarse connectivity and collision
work, and CUDA advances the simulation between samples while Vulkan resets it.
For a controlled neural-inference comparison, use identical weights, fine and
coarse CSR, pins, gradients and histories; preload inputs and exclude transfers
and output cloning from both timings. Compare CUDA Graph replay with Vulkan's
recorded commands, rather than Python eager CUDA launches.
