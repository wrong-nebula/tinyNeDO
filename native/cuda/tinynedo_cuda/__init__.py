"""tinyNeDO CUDA Tensor-Core + PyTorch custom op package."""
from pathlib import Path
import numpy as np
import torch

try:
    from . import _C
    TinyNedoCudaSolver = _C.TinyNedoCudaSolver
    StepParams = _C.StepParams
except ImportError:
    TinyNedoCudaSolver = None
    StepParams = None


def load_weights_f16(path: str | Path, device: str = "cuda") -> torch.Tensor:
    """FP16 weights: 11,272 (v2) or 13,384 (v3, which adds the level-2 super-cluster hops)."""
    raw = np.fromfile(path, dtype=np.float16)
    assert raw.size in (11272, 13384), f"Expected 11272 (v2) or 13384 (v3) f16 weights, got {raw.size}"
    return torch.from_numpy(raw.copy()).to(device=device, dtype=torch.float16)
