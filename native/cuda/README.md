# tinyNeDO Native NVIDIA CUDA (`wmma` FP16 Tensor Cores + Batched RL)

Native CUDA + PyTorch C++ extensions with `16×16×16` FP16 Tensor Core (`nvcuda::wmma`) MLP kernels (`45.6 KB` static SM shared memory), warp-shuffle reductions, 3-level V-cycle support, and zero-overhead CUDA Graph capture:

- **Single-Mesh Solver (`bench_cuda.py`):** Up to `200K+` vertices (`400K` tris), `498 FPS` on `1.1K` verts and `115 FPS` on `16.4K` verts (`Tesla T4`). Runs Tiny-NeDO v2 (`11,272` weights) or v3 (`13,384`: adds the level-2 super-cluster hops when the mesh has super-cluster arrays). The full-mesh constructor (tets, super-clusters), `StepParams` + `step_params`, `eval_grad`, `set_capsules` and `set_pin_targets` are what the [conformance suite](../../conformance/README.md) drives through [`run_cuda.py`](../../conformance/run_cuda.py).
- **Batched Multi-Env RL (`BatchedTinyNedoEnv` / `bench_batched_rl.py`):** 2D-grid `(ceil(N/64), B)` parallel cloth-folding RL environments (`B = 1..1024`) with selective GPU resets, dual-gripper pin actions `[B, 6]`, dense folding rewards `[B]`, and **25,507 env-steps/s** at `B = 1024` (`262K` verts) in one CUDA Graph.

## Build & Benchmark

```bash
cd native/cuda
pip install --no-build-isolation -e .
python3 bench_cuda.py ../../weights/tiny_nedo_v2_w32.f16.bin ../../weights/tiny_nedo_v2_w32.f32.bin cuda_benchmark.json
python3 bench_batched_rl.py ../../weights/tiny_nedo_v3_w32.f16.bin batched_rl_benchmark.json
```

Conformance (the shared scene packs vs the goldens) on a Google Colab GPU, from the repo root:
`conformance/run_cuda_colab.sh --runs 4`.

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

The single-mesh solver supports both v2 and v3; the command above selects v2.
Full-step results from the standalone CUDA and Vulkan benchmarks are not directly
comparable unless their model, mesh topology, collision work and reset behavior
are matched. Use the shared conformance scene packs for equivalent solver inputs.
For a controlled neural-inference comparison, use identical weights, fine and
coarse CSR, pins, gradients and histories; preload inputs and exclude transfers
and output cloning from both timings. Compare CUDA Graph replay with Vulkan's
recorded commands, rather than Python eager CUDA launches.
