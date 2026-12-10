from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).parent

setup(
    name="tinynedo-cuda",
    version="0.2.0",
    description="FP16 Tensor Core (wmma) + CUDA Graphs Tiny-NeDO v2/v3 neural physics optimizer for PyTorch",
    packages=["tinynedo_cuda"],
    ext_modules=[
        CUDAExtension(
            name="tinynedo_cuda._C",
            sources=[
                "csrc/torch_binding.cpp",
                "csrc/tiny_nedo_cuda.cu",
            ],
            include_dirs=[str(ROOT / "include")],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": [
                    "-O3",
                    "--use_fast_math",
                    "-lineinfo",
                    "-gencode=arch=compute_75,code=sm_75",
                    "-gencode=arch=compute_80,code=sm_80",
                    "-gencode=arch=compute_86,code=sm_86",
                    "-gencode=arch=compute_89,code=sm_89",
                    "-gencode=arch=compute_90,code=sm_90",
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
