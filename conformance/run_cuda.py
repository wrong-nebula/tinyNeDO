"""CUDA conformance runner (native/cuda through its PyTorch extension).

Consumes the scene packs written by conformance/pack_scenes.mjs and writes result files in the
same record format as every other backend:

    python conformance/run_cuda.py <pack_dir> <out_root> [weights.f16.bin] [--tag name]

Output: <out_root>/cuda-<variant>[-<tag>]/<scene>.tnpk for the two network paths, `scalar` and
`wmma` (FP16 Tensor Core inputs). Needs an NVIDIA GPU, PyTorch with CUDA and nvcc; the extension
is compiled on first use (torch.utils.cpp_extension.load).

Like Metal, the CUDA backend has no self-contact (no broadphase, no VT/EE contact; Planar-DAT
bounds only by the colliders), so for scenes that depend on it (`t.self_contact` = 1) the kernel
tests still run, the trajectory is skipped, and the result file says why in `traj.skipped`.
This mirrors native/metal/conformance_metal.mm.
"""
import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.cpp_extension import load

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE / "lib"))
import tnpk  # noqa: E402

CUDA_DIR = ROOT / "native" / "cuda"
SELF_CONTACT_SKIP = "scene depends on self-contact; backend has none"


def build_extension():
    major, minor = torch.cuda.get_device_capability(0)
    sources = [CUDA_DIR / "csrc/torch_binding.cpp", CUDA_DIR / "csrc/tiny_nedo_cuda.cu"]
    # One build directory per source content: ninja rebuilds by modification time, so a source
    # restored with an older timestamp (from git or a tar file) would otherwise link a stale object.
    digest = hashlib.sha256()
    for f in sources + [CUDA_DIR / "include/tiny_nedo_cuda.h", CUDA_DIR / "csrc/grad_fixed.cuh"]:
        digest.update(f.read_bytes())
    name = f"tinynedo_cuda_conformance_{digest.hexdigest()[:16]}"
    build_dir = Path(os.environ.get("TORCH_EXTENSIONS_DIR", Path.home() / ".cache/torch_extensions")) / name
    build_dir.mkdir(parents=True, exist_ok=True)
    return load(
        name=name,
        sources=[str(f) for f in sources],
        extra_include_paths=[str(CUDA_DIR / "include")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--use_fast_math", f"-arch=sm_{major}{minor}"],
        build_directory=str(build_dir),
        verbose=False,
    )


def device_name():
    major, minor = torch.cuda.get_device_capability(0)
    return f"{torch.cuda.get_device_name(0)} (sm_{major}{minor}, CUDA {torch.version.cuda}, torch {torch.__version__})"


def cuda_tensor(arr, shape=None, dtype=None):
    a = np.ascontiguousarray(arr)
    if a.dtype == np.uint32:
        a = a.view(np.int32)  # same bits; the kernels read them as uint32
    t = torch.from_numpy(a.copy())
    if dtype is not None:
        t = t.to(dtype)
    if shape is not None:
        t = t.reshape(shape)
    return t.cuda()


def make_solver(ext, weights, pk):
    def rec(name, cols=None):
        a = pk.get(name, np.zeros(0, dtype=np.float32))
        return cuda_tensor(a, (-1, cols) if cols and a.size else None)

    return ext.TinyNedoCudaSolver(
        weights, rec("m.positions", 4), rec("m.pinned"),
        rec("m.faces", 4), rec("m.face_dm_inv", 4), rec("m.face_area"),
        rec("m.hinges", 4), rec("m.hinge_weight"),
        rec("m.csr_row_ptr"), rec("m.csr_neighbors"),
        rec("m.cluster_id"), rec("m.cluster_inv_size"),
        rec("m.coarse_row_ptr"), rec("m.coarse_neighbors"),
        rec("m.tets", 4), rec("m.tet_dm_inv", 12), rec("m.tet_mat", 4),
        rec("m.super_id"), rec("m.super_inv_size"), rec("m.super_row_ptr"), rec("m.super_neighbors"),
    )


def scalar_f(pk, name):
    return float(pk[name][0])


# Every parameter is set explicitly; this must stay in lockstep with stepOpts() in run_webgpu.mjs
# and paramsFromPack() in native/metal/conformance_metal.mm.
def params_from_pack(ext, pk, use_wmma):
    p = ext.StepParams()
    p.substeps = int(pk["p.substeps"][0])
    p.iterations = int(pk["p.iterations"][0])
    for name in ("dt", "gravity", "damping", "mu", "ka", "warp_scale", "weft_scale", "wind_drag",
                 "wind_lift", "floor_y", "contact_r", "contact_k", "sdf_k", "friction", "query_radius"):
        setattr(p, name, scalar_f(pk, f"p.{name}"))
    p.wind = [float(x) for x in pk["p.wind"][:3]]
    p.sphere_pos = [float(x) for x in pk["p.sphere"][:4]]
    p.sphere_vel = [float(x) for x in pk["p.sphere_vel"][:3]]
    p.use_wmma = 1 if use_wmma else 0
    p.use_cuda_graph = 0
    return p


def scripted(a, v, t):
    """a + v * t in double precision, rounded to f32 once: the same arithmetic as
    capsulesAtFrame() / pinTargetsAtFrame() in conformance/scenes.mjs (Python never fuses)."""
    return np.float32(float(a) + float(v) * t)


def apply_script(solver, pk, frame, n_verts):
    """Scripted colliders and pin targets for one frame (1-based)."""
    dt = float(np.float32(pk["p.dt"][0]))
    caps = pk.get("p.capsules")
    rows = np.zeros((0, 12), dtype=np.float32)
    if caps is not None and caps.size:
        t = (frame - 1) * dt
        src = caps.reshape(-1, 12)
        rows = np.zeros_like(src)
        for c, row in enumerate(src):
            for k in range(3):
                rows[c, k] = scripted(row[k], row[8 + k], t)
                rows[c, 4 + k] = scripted(row[4 + k], row[8 + k], t)
                rows[c, 8 + k] = row[8 + k]
            rows[c, 3] = row[3]
    # Always upload: capsules live in __constant__ memory shared by every solver in the process.
    solver.set_capsules(torch.from_numpy(rows))
    if "t.pin_vel" in pk:
        vel = pk["t.pin_vel"]
        rest = pk["m.rest_pos"].reshape(-1, 4)
        pinned = pk["m.pinned"]
        t = frame * dt
        targets = np.zeros((n_verts, 4), dtype=np.float32)
        for i in np.nonzero(pinned > 0.5)[0]:
            for k in range(3):
                targets[i, k] = scripted(rest[i, k], vel[k], t)
            targets[i, 3] = 1.0
        solver.set_pin_targets(torch.from_numpy(targets))


def run_scene(ext, weights, pack_path, out_root, tag, use_wmma, device):
    data = pack_path.read_bytes()
    pk = tnpk.decode(data)
    scene = pack_path.stem
    variant = "wmma" if use_wmma else "scalar"
    n = pk["m.positions"].size // 4
    if n == 0 or any(pk[k].size != n * 4 for k in ("k.grad_in", "k2.grad_in", "k.pos_perturbed")) \
            or pk.get("p.capsules", np.zeros(0)).size % 12:
        raise ValueError(f"{scene}: malformed scene pack")
    t0 = time.time()
    p = params_from_pack(ext, pk, use_wmma)

    # Kernel tests on their own solver: forward_only and eval_grad overwrite solver state.
    k = make_solver(ext, weights, pk)
    if not k.is_v3:
        raise RuntimeError(f"{scene}: the v3 level did not engage (weights and super-cluster arrays needed)")
    fwd = []
    for key in ("k", "k2"):
        upd, ls = k.forward_only(cuda_tensor(pk[f"{key}.grad_in"], (-1, 4)), cuda_tensor(pk[f"{key}.last_grad"], (-1, 4)),
                                 cuda_tensor(pk[f"{key}.last_update"], (-1, 4)), cuda_tensor(pk[f"{key}.log_scale_in"][:3]),
                                 use_wmma)
        fwd.append((upd.cpu().numpy().reshape(-1), ls.cpu().numpy()))
    apply_script(k, pk, 1, n)
    grad = k.eval_grad(p, cuda_tensor(pk["k.pos_perturbed"], (-1, 4))).cpu().numpy().reshape(-1)
    del k

    # Trajectory: full solver steps from the rest state, unless the scene needs self-contact.
    frames = int(pk["t.frames"][0])
    checkpoints = pk["t.checkpoints"]
    needs_self_contact = int(pk.get("t.self_contact", np.zeros(1, np.uint32))[0]) != 0
    traj = None
    if not needs_self_contact:
        s = make_solver(ext, weights, pk)
        traj = np.zeros((checkpoints.size, n, 3), dtype=np.float32)
        c = 0
        for frame in range(1, frames + 1):
            apply_script(s, pk, frame, n)
            s.step_params(p)
            if c < checkpoints.size and checkpoints[c] == frame:
                traj[c] = s.positions()[:, :3].cpu().numpy()
                c += 1
        torch.cuda.synchronize()
        del s

    dir_name = f"cuda-{variant}" + (f"-{tag}" if tag else "")
    out = {
        "meta.backend": "cuda",
        "meta.variant": variant,
        "meta.device": device,
        "meta.weights": "f16",  # the native backend loads the FP16 weight file
        "meta.pack_fnv1a64": tnpk.fnv1a64_words(data),
        "fwd.update": fwd[0][0].astype(np.float32),
        "fwd.log_scale": fwd[0][1].astype(np.float32),
        "fwd2.update": fwd[1][0].astype(np.float32),
        "fwd2.log_scale": fwd[1][1].astype(np.float32),
        "grad.grad": grad.astype(np.float32),
        "traj.checkpoints": checkpoints,
    }
    if needs_self_contact:
        out["traj.skipped"] = SELF_CONTACT_SKIP
    else:
        out["traj.pos"] = traj.reshape(-1)
    tnpk.write(out_root / dir_name / f"{scene}.tnpk", out)
    note = "  (kernels only: scene depends on self-contact)" if needs_self_contact else ""
    print(f"[ok] {dir_name:<20} {scene:<15} {time.time() - t0:.1f} s{note}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pack_dir", type=Path)
    ap.add_argument("out_root", type=Path)
    ap.add_argument("weights", type=Path, nargs="?", default=ROOT / "weights/tiny_nedo_v3_w32.f16.bin")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    packs = sorted(args.pack_dir.glob("*.tnpk"))
    if not packs:
        sys.exit(f"no scene packs in {args.pack_dir} (run `node conformance/pack_scenes.mjs` first)")
    if not torch.cuda.is_available():
        sys.exit("no CUDA device")
    ext = build_extension()
    device = device_name()
    print(f"CUDA device: {device}", flush=True)
    raw = np.fromfile(args.weights, dtype=np.float16)
    if raw.size != 13384:
        sys.exit(f"expected the v3 FP16 weights (13384 values), got {raw.size}")
    weights = torch.from_numpy(raw.copy()).cuda()
    for use_wmma in (False, True):
        for pack in packs:
            run_scene(ext, weights, pack, args.out_root, args.tag, use_wmma, device)


if __name__ == "__main__":
    main()
