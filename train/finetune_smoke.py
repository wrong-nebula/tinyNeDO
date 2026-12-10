#!/usr/bin/env python3
"""
Tiny-NeDO v3 — Self-Supervised Fine-Tuning for 2D & 3D Eulerian Smoke Pressure Projection
=========================================================================================
Warm-starts the exact 26.8 KB (13,384 FP16 params) 3-level V-cycle Tiny-NeDO v3 network
from pretrained Lagrangian cloth weights (`weights/tiny_nedo_v3_w32.f32.bin`) and
fine-tunes it via self-supervised Poisson energy minimization:

    E(p) = 0.5 * p^T A p - b^T p,    grad_p E(p) = A p - b

where A is the discrete 5-point (2D) or 7-point (3D) symmetric positive-definite Laplacian
with Dirichlet (p = 0) open boundaries and Neumann (dp/dn = 0) solid walls/obstacles, and
b = div(u*) is the velocity divergence of an incompressible smoke step.

Scalar pressure residuals r are embedded as [r, r, r] into Tiny-NeDO v3's 3-channel input
and updates are taken as dp = mean(update_xyz), keeping 100% weight-layout and shader
compatibility with all existing WebGPU / Vulkan / Metal / CUDA Tiny-NeDO v3 backends.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_tiny_nedo_v2 as v2
import train_tiny_nedo_v3 as v3


def pick_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Lossless V3 binary loader (inverse of export_webgpu_weights_v3)
# ---------------------------------------------------------------------------

@torch.no_grad()
def load_from_v3_f32_bin(net: v3.TinyNeDOv3, f32_path: Path):
    buf = torch.from_numpy(np.fromfile(f32_path, dtype=np.float32).copy())
    assert buf.numel() == 13384, f"Expected 13384 v3 floats, got {buf.numel()}"
    W, H = 32, 64
    enc, blk, dhead, shead = net.input_encoder, net.blocks[0], net.direction_head, net.scale_head

    enc[0].weight.copy_(buf[0:384].view(12, W)[:9, :].T)
    enc[0].bias.copy_(buf[384:416])
    enc[2].weight.copy_(buf[416:1440].view(W, W).T)
    enc[2].bias.copy_(buf[1440:1472])
    blk.norm1.weight.copy_(buf[1472:1504])
    blk.norm1.bias.copy_(buf[1504:1536])

    blk.projection.weight.copy_(buf[1536:2560].view(W, W).T)
    blk.projection.bias.copy_(buf[2560:2592])
    blk.norm2.weight.fill_(1.0)
    blk.norm2.bias.zero_()
    blk.mlp[0].weight.copy_(buf[2592:4640].view(W, H).T)
    blk.mlp[0].bias.copy_(buf[4640:4704])
    blk.mlp[2].weight.copy_(buf[4704:6752].view(H, W).T)
    blk.mlp[2].bias.copy_(buf[6752:6784])

    net.output_norm.weight.fill_(1.0)
    net.output_norm.bias.zero_()
    dhead[0].weight.copy_(buf[6784:7808].view(W, W).T)
    dhead[0].bias.copy_(buf[7808:7840])
    dhead[2].weight.copy_(buf[7840:7968].view(W, 4)[:, :3].T)
    dhead[2].bias.copy_(buf[7968:7971])

    shead[0].weight.copy_(buf[7972:8996].view(W, W).T)
    shead[0].bias.copy_(buf[8996:9028])
    shead[2].weight.copy_(buf[9028:9156].view(W, 4)[:, :3].T)
    shead[2].bias.copy_(buf[9156:9159])

    blk.c_proj1.weight.copy_(buf[9160:10184].view(W, W).T)
    blk.c_proj1.bias.copy_(buf[10184:10216])
    blk.c_proj2.weight.copy_(buf[10216:11240].view(W, W).T)
    blk.c_proj2.bias.copy_(buf[11240:11272])

    blk.s_proj1.weight.copy_(buf[11272:12296].view(W, W).T)
    blk.s_proj1.bias.copy_(buf[12296:12328])
    blk.s_proj2.weight.copy_(buf[12328:13352].view(W, W).T)
    blk.s_proj2.bias.copy_(buf[13352:13384])


def export_named_v3_weights(net: v3.TinyNeDOv3, out_dir: Path, stem: str):
    """Exports the exact 13,384-float Tiny-NeDO v3 binary layout under a custom stem."""
    orig_dev = next(net.parameters()).device
    tmp_dir = out_dir / f".tmp_{stem}"
    net.cpu()
    try:
        manifest = v3.export_webgpu_weights_v3(net, tmp_dir)
    finally:
        net.to(orig_dev)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("f32.bin", "f16.bin", "manifest.json"):
        src = tmp_dir / f"tiny_nedo_v3_w32.{ext}"
        dst = out_dir / f"{stem}.{ext}"
        src.replace(dst)
    tmp_dir.rmdir()
    return manifest


# ---------------------------------------------------------------------------
# Fast vectorized 3-level grid graphs (exact same semantics as ThreeLevelGraph)
# ---------------------------------------------------------------------------

class FastBatchedGraph:
    """Vectorized constructor for BatchedGraph on regular 2D/3D grids."""

    def __init__(self, nbr_idx: torch.Tensor, counts: torch.Tensor, num_verts: int):
        self.nbr_idx = nbr_idx.contiguous()
        self.inv_deg = (1.0 / counts.clamp_min(1).float()).view(1, num_verts, 1).contiguous()
        self.num_verts = num_verts

    def neighbor_mean(self, x: torch.Tensor) -> torch.Tensor:
        x_pad = F.pad(x, (0, 0, 0, 1))
        return x_pad[:, self.nbr_idx].sum(dim=2) * self.inv_deg


def _grid2d_graph(ny: int, nx: int, device: torch.device) -> FastBatchedGraph:
    N = ny * nx
    iy, ix = torch.meshgrid(
        torch.arange(ny, device=device), torch.arange(nx, device=device), indexing="ij"
    )
    iy, ix = iy.reshape(-1), ix.reshape(-1)
    idx = iy * nx + ix
    nbrs = [idx]
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny_ = iy + dy
        nx_ = ix + dx
        ok = (ny_ >= 0) & (ny_ < ny) & (nx_ >= 0) & (nx_ < nx)
        nbrs.append(torch.where(ok, ny_ * nx + nx_, torch.full_like(idx, N)))
    nbr_idx = torch.stack(nbrs, dim=1)
    counts = (nbr_idx < N).sum(dim=1)
    return FastBatchedGraph(nbr_idx, counts, N)


def _grid3d_graph(nz: int, ny: int, nx: int, device: torch.device) -> FastBatchedGraph:
    N = nz * ny * nx
    iz, iy, ix = torch.meshgrid(
        torch.arange(nz, device=device),
        torch.arange(ny, device=device),
        torch.arange(nx, device=device),
        indexing="ij",
    )
    iz, iy, ix = iz.reshape(-1), iy.reshape(-1), ix.reshape(-1)
    idx = (iz * ny + iy) * nx + ix
    nbrs = [idx]
    for dz, dy, dx in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)):
        nz_, ny_, nx_ = iz + dz, iy + dy, ix + dx
        ok = (nz_ >= 0) & (nz_ < nz) & (ny_ >= 0) & (ny_ < ny) & (nx_ >= 0) & (nx_ < nx)
        nbrs.append(torch.where(ok, (nz_ * ny + ny_) * nx + nx_, torch.full_like(idx, N)))
    nbr_idx = torch.stack(nbrs, dim=1)
    counts = (nbr_idx < N).sum(dim=1)
    return FastBatchedGraph(nbr_idx, counts, N)


class GridThreeLevelGraph:
    """Drop-in ThreeLevelGraph for 2D (4x4 -> 4x4) and 3D (2x2x2 -> 2x2x2) Eulerian grids."""

    def __init__(self, shape: tuple[int, ...], device: torch.device):
        self.shape = shape
        self.ndim = len(shape)
        self.device = device
        if self.ndim == 2:
            ny, nx = shape
            self.fine = _grid2d_graph(ny, nx, device)
            cny, cnx = (ny + 3) // 4, (nx + 3) // 4
            iy, ix = torch.meshgrid(
                torch.arange(ny, device=device), torch.arange(nx, device=device), indexing="ij"
            )
            self.cluster_id = ((iy // 4) * cnx + (ix // 4)).reshape(-1).long().contiguous()
            self.num_clusters = cny * cnx
            self.coarse = _grid2d_graph(cny, cnx, device)

            sny, snx = (cny + 3) // 4, (cnx + 3) // 4
            cy, cx = torch.meshgrid(
                torch.arange(cny, device=device), torch.arange(cnx, device=device), indexing="ij"
            )
            self.super_id = ((cy // 4) * snx + (cx // 4)).reshape(-1).long().contiguous()
            self.num_supers = sny * snx
            self.super_graph = _grid2d_graph(sny, snx, device)
        elif self.ndim == 3:
            nz, ny, nx = shape
            self.fine = _grid3d_graph(nz, ny, nx, device)
            cnz, cny, cnx = (nz + 1) // 2, (ny + 1) // 2, (nx + 1) // 2
            iz, iy, ix = torch.meshgrid(
                torch.arange(nz, device=device),
                torch.arange(ny, device=device),
                torch.arange(nx, device=device),
                indexing="ij",
            )
            self.cluster_id = (((iz // 2) * cny + (iy // 2)) * cnx + (ix // 2)).reshape(-1).long().contiguous()
            self.num_clusters = cnz * cny * cnx
            self.coarse = _grid3d_graph(cnz, cny, cnx, device)

            snz, sny, snx = (cnz + 1) // 2, (cny + 1) // 2, (cnx + 1) // 2
            cz, cy, cx = torch.meshgrid(
                torch.arange(cnz, device=device),
                torch.arange(cny, device=device),
                torch.arange(cnx, device=device),
                indexing="ij",
            )
            self.super_id = (((cz // 2) * sny + (cy // 2)) * snx + (cx // 2)).reshape(-1).long().contiguous()
            self.num_supers = snz * sny * snx
            self.super_graph = _grid3d_graph(snz, sny, snx, device)
        else:
            raise ValueError(f"Unsupported ndim: {self.ndim}")

        c_counts = torch.bincount(self.cluster_id, minlength=self.num_clusters).clamp_min(1).float()
        self.inv_cluster_size = (1.0 / c_counts).view(1, self.num_clusters, 1).contiguous()
        s_counts = torch.bincount(self.super_id, minlength=self.num_supers).clamp_min(1).float()
        self.inv_super_size = (1.0 / s_counts).view(1, self.num_supers, 1).contiguous()

    def restrict1(self, v: torch.Tensor) -> torch.Tensor:
        B, _, W = v.shape
        out = v.new_zeros((B, self.num_clusters, W))
        out.scatter_add_(1, self.cluster_id.view(1, -1, 1).expand(B, -1, W), v)
        return out * self.inv_cluster_size

    def prolongate1(self, c_feat: torch.Tensor) -> torch.Tensor:
        return c_feat[:, self.cluster_id]

    def restrict2(self, c_feat: torch.Tensor) -> torch.Tensor:
        B, _, W = c_feat.shape
        out = c_feat.new_zeros((B, self.num_supers, W))
        out.scatter_add_(1, self.super_id.view(1, -1, 1).expand(B, -1, W), c_feat)
        return out * self.inv_super_size

    def prolongate2(self, s_feat: torch.Tensor) -> torch.Tensor:
        return s_feat[:, self.super_id]


# ---------------------------------------------------------------------------
# Discrete 2D & 3D Poisson operator with Dirichlet open air + Neumann solids
# ---------------------------------------------------------------------------

def poisson_diag_and_apply(p: torch.Tensor, fluid: torch.Tensor, open_air: torch.Tensor):
    """
    Applies SPD discrete Laplacian A to p on 2D [B, H, W] or 3D [B, D, H, W].
      - fluid:    float mask (1 where pressure is an active unknown, 0 otherwise)
      - open_air: float mask (1 where Dirichlet p = 0; cells with fluid=0 & open_air=0 are Neumann solids)

    For each fluid cell i and face neighbor j:
      - j fluid:    adds (p_i - p_j)
      - j open_air: adds (p_i - 0) = p_i
      - j solid or outside domain: adds 0 (Neumann dp/dn = 0)
    Returns (Ap, diag) masked to fluid cells.
    """
    active = (fluid + open_air).clamp_max(1.0)
    pf = p * fluid
    ndim = p.ndim - 1

    if ndim == 2:
        diag = torch.zeros_like(p)
        nbr_sum = torch.zeros_like(p)
        # y-1, y+1
        diag[:, 1:, :] += active[:, :-1, :]
        nbr_sum[:, 1:, :] += pf[:, :-1, :]
        diag[:, :-1, :] += active[:, 1:, :]
        nbr_sum[:, :-1, :] += pf[:, 1:, :]
        # x-1, x+1
        diag[:, :, 1:] += active[:, :, :-1]
        nbr_sum[:, :, 1:] += pf[:, :, :-1]
        diag[:, :, :-1] += active[:, :, 1:]
        nbr_sum[:, :, :-1] += pf[:, :, 1:]
    elif ndim == 3:
        diag = torch.zeros_like(p)
        nbr_sum = torch.zeros_like(p)
        # z-1, z+1
        diag[:, 1:, :, :] += active[:, :-1, :, :]
        nbr_sum[:, 1:, :, :] += pf[:, :-1, :, :]
        diag[:, :-1, :, :] += active[:, 1:, :, :]
        nbr_sum[:, :-1, :, :] += pf[:, 1:, :, :]
        # y-1, y+1
        diag[:, :, 1:, :] += active[:, :, :-1, :]
        nbr_sum[:, :, 1:, :] += pf[:, :, :-1, :]
        diag[:, :, :-1, :] += active[:, :, 1:, :]
        nbr_sum[:, :, :-1, :] += pf[:, :, 1:, :]
        # x-1, x+1
        diag[:, :, :, 1:] += active[:, :, :, :-1]
        nbr_sum[:, :, :, 1:] += pf[:, :, :, :-1]
        diag[:, :, :, :-1] += active[:, :, :, 1:]
        nbr_sum[:, :, :, :-1] += pf[:, :, :, 1:]
    else:
        raise ValueError(f"Expected 2D or 3D batch tensor, got shape {p.shape}")

    ap = (diag * pf - nbr_sum) * fluid
    return ap, diag * fluid


def poisson_apply(p: torch.Tensor, fluid: torch.Tensor, open_air: torch.Tensor) -> torch.Tensor:
    ap, _ = poisson_diag_and_apply(p, fluid, open_air)
    return ap


# ---------------------------------------------------------------------------
# Classic baselines: Weighted Jacobi, Red-Black SOR, Conjugate Gradient
# ---------------------------------------------------------------------------

@torch.no_grad()
def solve_jacobi(b, fluid, open_air, iters: int, omega: float = 2.0 / 3.0, checkpoints=(4, 8, 12, 20)):
    p = torch.zeros_like(b)
    _, diag = poisson_diag_and_apply(p, fluid, open_air)
    inv_d = torch.where(diag > 0, 1.0 / diag.clamp_min(1.0), torch.zeros_like(diag))
    b_norm = b.flatten(1).norm(dim=1).clamp_min(1e-12)
    out = {}
    for k in range(1, iters + 1):
        r = poisson_apply(p, fluid, open_air) - b
        p = (p - omega * inv_d * r) * fluid
        if k in checkpoints:
            rk = (poisson_apply(p, fluid, open_air) - b).flatten(1).norm(dim=1)
            out[k] = float((rk / b_norm).mean().item())
    return p, out


@torch.no_grad()
def solve_rb_sor(b, fluid, open_air, iters: int, omega: float = 1.75, checkpoints=(4, 8, 12, 20)):
    p = torch.zeros_like(b)
    _, diag = poisson_diag_and_apply(p, fluid, open_air)
    inv_d = torch.where(diag > 0, 1.0 / diag.clamp_min(1.0), torch.zeros_like(diag))
    b_norm = b.flatten(1).norm(dim=1).clamp_min(1e-12)
    shape = b.shape[1:]
    coords = torch.meshgrid(*[torch.arange(s, device=b.device) for s in shape], indexing="ij")
    parity = sum(coords) % 2
    red = (parity == 0).float().unsqueeze(0)
    black = (parity == 1).float().unsqueeze(0)
    out = {}
    for k in range(1, iters + 1):
        r = poisson_apply(p, fluid, open_air) - b
        p = (p - omega * inv_d * r * red) * fluid
        r = poisson_apply(p, fluid, open_air) - b
        p = (p - omega * inv_d * r * black) * fluid
        if k in checkpoints:
            rk = (poisson_apply(p, fluid, open_air) - b).flatten(1).norm(dim=1)
            out[k] = float((rk / b_norm).mean().item())
    return p, out


@torch.no_grad()
def solve_cg(b, fluid, open_air, iters: int, checkpoints=(4, 8, 12, 20)):
    p = torch.zeros_like(b)
    r = b.clone() * fluid
    d = r.clone()
    rr = (r * r).flatten(1).sum(dim=1)
    b_norm = b.flatten(1).norm(dim=1).clamp_min(1e-12)
    out = {}
    view_shape = (b.shape[0],) + (1,) * (b.ndim - 1)
    for k in range(1, iters + 1):
        ad = poisson_apply(d, fluid, open_air)
        dad = (d * ad).flatten(1).sum(dim=1).clamp_min(1e-24)
        alpha = (rr / dad).view(view_shape)
        p = (p + alpha * d) * fluid
        r = (r - alpha * ad) * fluid
        rr_new = (r * r).flatten(1).sum(dim=1)
        beta = (rr_new / rr.clamp_min(1e-24)).view(view_shape)
        d = (r + beta * d) * fluid
        rr = rr_new
        if k in checkpoints:
            rk = (poisson_apply(p, fluid, open_air) - b).flatten(1).norm(dim=1)
            out[k] = float((rk / b_norm).mean().item())
    return p, out


# ---------------------------------------------------------------------------
# Realistic 2D & 3D Eulerian smoke problem generator (advected plumes + obstacles)
# ---------------------------------------------------------------------------

def _make_domain_masks(B: int, shape: tuple[int, ...], device: torch.device, rng: random.Random):
    """Creates fluid & open_air masks with open top (Dirichlet) + solid walls & random obstacles."""
    ndim = len(shape)
    fluid = torch.ones((B,) + shape, device=device)
    open_air = torch.zeros((B,) + shape, device=device)

    # Outer shell: 1-cell border (top = open-air Dirichlet p=0; sides & bottom = Neumann solid wall)
    if ndim == 2:
        H, W = shape
        fluid[:, 0, :] = 0.0
        fluid[:, -1, :] = 0.0
        fluid[:, :, 0] = 0.0
        fluid[:, :, -1] = 0.0
        open_air[:, 0, 1:-1] = 1.0  # y=0 is top open boundary
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, H, device=device),
            torch.linspace(0.0, 1.0, W, device=device),
            indexing="ij",
        )
        for b in range(B):
            mode = rng.random()
            if mode < 0.70:
                # 1 or 2 circular/box obstacles in the plume path
                n_obs = 1 if rng.random() < 0.65 else 2
                for _ in range(n_obs):
                    cy = rng.uniform(0.28, 0.72)
                    cx = rng.uniform(0.25, 0.75)
                    rad = rng.uniform(0.07, 0.14)
                    if rng.random() < 0.6:
                        obs = ((yy - cy) ** 2 + (xx - cx) ** 2) < (rad * rad)
                    else:
                        obs = ((yy - cy).abs() < rad) & ((xx - cx).abs() < rad * rng.uniform(0.7, 1.4))
                    fluid[b][obs] = 0.0
                    open_air[b][obs] = 0.0
            elif mode < 0.85:
                # Open on top + right (cross-flow tunnel)
                open_air[b, 1:-1, -1] = 1.0
    else:
        D, H, W = shape
        fluid[:, 0, :, :] = 0.0
        fluid[:, -1, :, :] = 0.0
        fluid[:, :, 0, :] = 0.0
        fluid[:, :, -1, :] = 0.0
        fluid[:, :, :, 0] = 0.0
        fluid[:, :, :, -1] = 0.0
        open_air[:, 1:-1, 0, 1:-1] = 1.0  # y=0 is top open boundary
        zz, yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, D, device=device),
            torch.linspace(0.0, 1.0, H, device=device),
            torch.linspace(0.0, 1.0, W, device=device),
            indexing="ij",
        )
        for b in range(B):
            if rng.random() < 0.75:
                cz = rng.uniform(0.32, 0.68)
                cy = rng.uniform(0.30, 0.68)
                cx = rng.uniform(0.32, 0.68)
                rad = rng.uniform(0.10, 0.17)
                if rng.random() < 0.65:
                    obs = ((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2) < (rad * rad)
                else:
                    obs = ((zz - cz).abs() < rad) & ((yy - cy).abs() < rad) & ((xx - cx).abs() < rad)
                fluid[b][obs] = 0.0
                open_air[b][obs] = 0.0
    return fluid, open_air


def _compute_divergence(vel: torch.Tensor, fluid: torch.Tensor) -> torch.Tensor:
    """Discrete divergence div(u) on collocated grid with zero flux into solid/boundary faces."""
    ndim = vel.shape[1]
    u = vel * fluid.unsqueeze(1)
    if ndim == 2:
        # vel[:, 0] = vy (along dim 1 / H), vel[:, 1] = vx (along dim 2 / W)
        vy, vx = u[:, 0], u[:, 1]
        div = torch.zeros_like(fluid)
        div[:, 1:-1, :] += 0.5 * (vy[:, 2:, :] - vy[:, :-2, :])
        div[:, :, 1:-1] += 0.5 * (vx[:, :, 2:] - vx[:, :, :-2])
        return div * fluid
    else:
        vz, vy, vx = u[:, 0], u[:, 1], u[:, 2]
        div = torch.zeros_like(fluid)
        div[:, 1:-1, :, :] += 0.5 * (vz[:, 2:, :, :] - vz[:, :-2, :, :])
        div[:, :, 1:-1, :] += 0.5 * (vy[:, :, 2:, :] - vy[:, :, :-2, :])
        div[:, :, :, 1:-1] += 0.5 * (vx[:, :, :, 2:] - vx[:, :, :, :-2])
        return div * fluid


def _subtract_grad_p(vel: torch.Tensor, p: torch.Tensor, fluid: torch.Tensor) -> torch.Tensor:
    """Projects velocity u <- u - grad(p) on fluid cells."""
    ndim = vel.shape[1]
    out = vel.clone()
    if ndim == 2:
        out[:, 0, 1:-1, :] -= 0.5 * (p[:, 2:, :] - p[:, :-2, :])
        out[:, 1, :, 1:-1] -= 0.5 * (p[:, :, 2:] - p[:, :, :-2])
    else:
        out[:, 0, 1:-1, :, :] -= 0.5 * (p[:, 2:, :, :] - p[:, :-2, :, :])
        out[:, 1, :, 1:-1, :] -= 0.5 * (p[:, :, 2:, :] - p[:, :, :-2, :])
        out[:, 2, :, :, 1:-1] -= 0.5 * (p[:, :, :, 2:] - p[:, :, :, :-2])
    return out * fluid.unsqueeze(1)


def _advect(field: torch.Tensor, vel: torch.Tensor, dt: float) -> torch.Tensor:
    """Semi-Lagrangian advection via F.grid_sample (supports 2D [B,C,H,W] and 3D [B,C,D,H,W])."""
    ndim = vel.shape[1]
    B = field.shape[0]
    if ndim == 2:
        H, W = field.shape[2], field.shape[3]
        yy, xx = torch.meshgrid(
            torch.arange(H, device=field.device, dtype=field.dtype),
            torch.arange(W, device=field.device, dtype=field.dtype),
            indexing="ij",
        )
        # Backtrace in cell units
        y_src = yy.unsqueeze(0) - dt * vel[:, 0]
        x_src = xx.unsqueeze(0) - dt * vel[:, 1]
        gx = 2.0 * x_src / max(W - 1, 1) - 1.0
        gy = 2.0 * y_src / max(H - 1, 1) - 1.0
        grid = torch.stack([gx, gy], dim=-1)
        return F.grid_sample(field, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    else:
        D, H, W = field.shape[2], field.shape[3], field.shape[4]
        zz, yy, xx = torch.meshgrid(
            torch.arange(D, device=field.device, dtype=field.dtype),
            torch.arange(H, device=field.device, dtype=field.dtype),
            torch.arange(W, device=field.device, dtype=field.dtype),
            indexing="ij",
        )
        z_src = zz.unsqueeze(0) - dt * vel[:, 0]
        y_src = yy.unsqueeze(0) - dt * vel[:, 1]
        x_src = xx.unsqueeze(0) - dt * vel[:, 2]
        gx = 2.0 * x_src / max(W - 1, 1) - 1.0
        gy = 2.0 * y_src / max(H - 1, 1) - 1.0
        gz = 2.0 * z_src / max(D - 1, 1) - 1.0
        grid = torch.stack([gx, gy, gz], dim=-1)
        if field.device.type == "mps":
            return F.grid_sample(
                field.cpu(), grid.cpu(), mode="bilinear", padding_mode="zeros", align_corners=True
            ).to(field.device)
        return F.grid_sample(field, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


@torch.no_grad()
def generate_smoke_problems(
    B: int, shape: tuple[int, ...], device: torch.device, seed: int, rollout_frames: int = 8
):
    """
    Runs a mini semi-Lagrangian buoyant smoke plume simulation for `rollout_frames` steps
    (projecting with CG at intermediate frames) and returns realistic (b, fluid, open_air)
    pressure-projection problems on the final frame (with randomized obstacles & jets).
    """
    rng = random.Random(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    fluid, open_air = _make_domain_masks(B, shape, device, rng)
    ndim = len(shape)

    vel = torch.zeros((B, ndim) + shape, device=device)
    smoke = torch.zeros((B, 1) + shape, device=device)

    # Emitter masks near bottom (high y) pushing upward (-y direction) + optional side jet
    if ndim == 2:
        H, W = shape
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, H, device=device),
            torch.linspace(0.0, 1.0, W, device=device),
            indexing="ij",
        )
        emit = torch.zeros((B, 1, H, W), device=device)
        jet_vx = torch.zeros((B, H, W), device=device)
        for b in range(B):
            cx = rng.uniform(0.30, 0.70)
            cy = rng.uniform(0.76, 0.88)
            rad = rng.uniform(0.06, 0.12)
            emit[b, 0] = torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * rad * rad))
            jet_vx[b] = rng.uniform(-0.8, 0.8) * emit[b, 0]
    else:
        D, H, W = shape
        zz, yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, D, device=device),
            torch.linspace(0.0, 1.0, H, device=device),
            torch.linspace(0.0, 1.0, W, device=device),
            indexing="ij",
        )
        emit = torch.zeros((B, 1, D, H, W), device=device)
        jet_vx = torch.zeros((B, D, H, W), device=device)
        for b in range(B):
            cz = rng.uniform(0.35, 0.65)
            cx = rng.uniform(0.35, 0.65)
            cy = rng.uniform(0.74, 0.86)
            rad = rng.uniform(0.08, 0.14)
            emit[b, 0] = torch.exp(-((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * rad * rad))
            jet_vx[b] = rng.uniform(-0.8, 0.8) * emit[b, 0]

    # Scale advection step with grid size so plumes rise visibly in `rollout_frames`
    dt = 0.65
    buoy_str = 1.6
    for f in range(rollout_frames):
        smoke = _advect(smoke, vel, dt)
        vel = _advect(vel, vel, dt)
        smoke = (smoke + 0.35 * emit).clamp_max(2.0) * fluid.unsqueeze(1)
        # Buoyancy pushes toward y=0 (-y)
        if ndim == 2:
            vel[:, 0] -= buoy_str * smoke[:, 0]
            vel[:, 1] += jet_vx
        else:
            vel[:, 1] -= buoy_str * smoke[:, 0]
            vel[:, 2] += jet_vx
        # Add small swirl perturbation
        noise = torch.randn((B, ndim) + shape, generator=gen).to(device) * 0.08
        vel = (vel + noise) * fluid.unsqueeze(1)
        b_rhs = _compute_divergence(vel, fluid)
        if f < rollout_frames - 1:
            # Project intermediate frames with fast CG so next-frame velocity is physically realistic
            p_proj, _ = solve_cg(b_rhs, fluid, open_air, iters=20, checkpoints=())
            vel = _subtract_grad_p(vel, p_proj, fluid)

    # Final frame divergence b (sign convention: solve A p = -div(u*) so u = u* - grad(p) -> div(u) = 0)
    b = (-_compute_divergence(vel, fluid)) * fluid
    # Normalize each sample to unit RMS (Tiny-NeDO is scale-invariant, keeps numbers clean)
    rms = b.flatten(1).square().mean(dim=1).sqrt().clamp_min(1e-6)
    view_shape = (B,) + (1,) * ndim
    b = b / rms.view(view_shape)
    return b, fluid, open_air


@torch.no_grad()
def sample_synthetic_multiscale_rhs(B: int, shape: tuple[int, ...], device: torch.device, rng: random.Random):
    """Fast diverse multi-frequency + localized dipole RHS generator for rapid online training."""
    fluid, open_air = _make_domain_masks(B, shape, device, rng)
    ndim = len(shape)
    raw = torch.randn((B, 1) + shape, device=device)
    # Mix white noise + 2x/4x/8x smoothed low-frequency modes so every multigrid band is excited
    if ndim == 2:
        s1 = F.avg_pool2d(raw, 3, stride=1, padding=1)
        s2 = F.interpolate(F.avg_pool2d(raw, 4), size=shape, mode="bilinear", align_corners=False)
        s3 = F.interpolate(F.avg_pool2d(raw, 8), size=shape, mode="bilinear", align_corners=False)
    else:
        raw_cpu = raw.cpu() if device.type == "mps" else raw
        s1 = F.avg_pool3d(raw_cpu, 3, stride=1, padding=1)
        s2 = F.interpolate(F.avg_pool3d(raw_cpu, 2), size=shape, mode="trilinear", align_corners=False)
        s3 = F.interpolate(F.avg_pool3d(raw_cpu, 4), size=shape, mode="trilinear", align_corners=False)
        if device.type == "mps":
            s1, s2, s3 = s1.to(device), s2.to(device), s3.to(device)

    w0 = rng.uniform(0.05, 0.35)
    w1 = rng.uniform(0.2, 0.6)
    w2 = rng.uniform(0.3, 1.0)
    w3 = rng.uniform(0.3, 1.2)
    b = (w0 * raw + w1 * s1 + w2 * s2 + w3 * s3).squeeze(1) * fluid
    rms = b.flatten(1).square().mean(dim=1).sqrt().clamp_min(1e-6)
    b = b / rms.view((B,) + (1,) * ndim)
    return b, fluid, open_air


# ---------------------------------------------------------------------------
# Running Tiny-NeDO v3 on scalar pressure (exact 3-channel embedding)
# ---------------------------------------------------------------------------

def nedo_pressure_step(
    model: v3.TinyNeDOv3,
    p: torch.Tensor,
    b: torch.Tensor,
    fluid: torch.Tensor,
    open_air: torch.Tensor,
    last_grad: torch.Tensor,
    last_update: torch.Tensor,
    log_scale: torch.Tensor,
    graph: GridThreeLevelGraph,
    use_level2: bool = True,
):
    B = p.shape[0]
    shape = p.shape[1:]
    r = poisson_apply(p, fluid, open_air) - b  # [B, *shape]
    r_flat = r.reshape(B, -1, 1)
    free_f = fluid.reshape(B, -1, 1)

    g_in = r_flat.expand(-1, -1, 3)
    upd3, raw_grad, next_ls, g_rms = model(
        g_in, last_grad, last_update, log_scale, free_f, graph, use_level2=use_level2
    )
    dp_flat = upd3.mean(dim=-1, keepdim=True) * free_f
    p_next = (p.reshape(B, -1, 1) + dp_flat).reshape((B,) + shape)
    next_lu = dp_flat.expand(-1, -1, 3)
    return p_next, r, raw_grad, next_lu, next_ls, g_rms


@torch.no_grad()
def eval_nedo_pressure(
    model: v3.TinyNeDOv3,
    b: torch.Tensor,
    fluid: torch.Tensor,
    open_air: torch.Tensor,
    graph: GridThreeLevelGraph,
    iters: int = 20,
    checkpoints=(4, 8, 12, 20),
    init_scale: float = 0.1,
):
    model.eval()
    B = b.shape[0]
    N = b[0].numel()
    p = torch.zeros_like(b)
    lg = torch.zeros((B, N, 3), device=b.device)
    lu = torch.zeros((B, N, 3), device=b.device)
    ls = torch.full((B, 1, 3), math.log(init_scale), device=b.device)
    b_norm = b.flatten(1).norm(dim=1).clamp_min(1e-12)
    out = {}
    for k in range(1, iters + 1):
        p, _, lg, lu, ls, _ = nedo_pressure_step(
            model, p, b, fluid, open_air, lg, lu, ls, graph, use_level2=True
        )
        if k in checkpoints:
            rk = (poisson_apply(p, fluid, open_air) - b).flatten(1).norm(dim=1)
            out[k] = float((rk / b_norm).mean().item())
    return p, out


# ---------------------------------------------------------------------------
# Online self-supervised Poisson fine-tuning pool
# ---------------------------------------------------------------------------

class SmokePool:
    def __init__(self, B: int, shape: tuple[int, ...], device: torch.device, seed: int, init_scale: float = 0.1):
        self.B = B
        self.shape = shape
        self.N = int(np.prod(shape))
        self.device = device
        self.rng = random.Random(seed)
        self.init_scale = init_scale
        self.graph = GridThreeLevelGraph(shape, device)
        self.iter_count = 0
        self.max_iters = 16
        self.reset()

    def reset(self):
        # Mix 50% realistic rolled-out smoke plumes + 50% fast multiscale fields
        if self.rng.random() < 0.55:
            self.b, self.fluid, self.open_air = generate_smoke_problems(
                self.B, self.shape, self.device, self.rng.randint(0, 10**8), rollout_frames=6
            )
        else:
            self.b, self.fluid, self.open_air = sample_synthetic_multiscale_rhs(
                self.B, self.shape, self.device, self.rng
            )
        self.p = torch.zeros_like(self.b)
        self.lg = torch.zeros((self.B, self.N, 3), device=self.device)
        self.lu = torch.zeros((self.B, self.N, 3), device=self.device)
        self.ls = torch.full((self.B, 1, 3), math.log(self.init_scale), device=self.device)
        self.iter_count = 0
        self.max_iters = self.rng.choice((12, 20, 28, 36))


def _pool_unroll_loss(model, pool: SmokePool, unroll: int, res_weight: float):
    if pool.iter_count >= pool.max_iters:
        pool.reset()

    p0 = pool.p.detach()
    lg = pool.lg.detach()
    lu = pool.lu.detach()
    ls = pool.ls.detach()
    b, fluid, open_air = pool.b, pool.fluid, pool.open_air

    r0 = (poisson_apply(p0, fluid, open_air) - b).detach()
    n_free = fluid.flatten(1).sum(dim=1).clamp_min(1.0)
    r0_rms_sq = (r0.flatten(1).square().sum(dim=1) / n_free).clamp_min(1e-12)
    r0_norm = r0.flatten(1).norm(dim=1).clamp_min(1e-12)
    denom = (n_free * r0_rms_sq).detach()

    p = p0
    total_loss = 0.0
    w_sum = 0.0
    for k in range(1, unroll + 1):
        p, _, lg, lu, ls, _ = nedo_pressure_step(
            model, p, b, fluid, open_air, lg, lu, ls, pool.graph, use_level2=True
        )
        dp_tot = p - p0
        # Exact self-supervised variational Poisson energy delta:
        # E(p) - E(p0) = 0.5 * dp^T A dp + dp^T r0
        adp = poisson_apply(dp_tot, fluid, open_air)
        de = (0.5 * (dp_tot * adp) + dp_tot * r0).flatten(1).sum(dim=1)
        norm_de = de / denom
        rk_norm = (poisson_apply(p, fluid, open_air) - b).flatten(1).norm(dim=1)
        rel_res = rk_norm / r0_norm
        w = float(k)
        total_loss = total_loss + w * (norm_de + res_weight * rel_res).mean()
        w_sum += w
    loss = total_loss / w_sum

    with torch.no_grad():
        ratio = float(((poisson_apply(p, fluid, open_air) - b).flatten(1).norm(dim=1) / r0_norm).mean().item())
        if torch.isfinite(p).all() and p.abs().amax().item() < 1e4:
            pool.p = p.detach()
            pool.lg = lg.detach()
            pool.lu = lu.detach()
            pool.ls = ls.detach()
            pool.iter_count += unroll
        else:
            pool.reset()
    return loss, ratio


def finetune_model(
    init_weights: Path | None,
    pool_specs: list[tuple[int, tuple[int, ...]]],
    steps: int,
    unroll: int,
    lr: float,
    device: torch.device,
    seed: int,
    label: str,
    res_weight: float = 0.35,
    joint_pair_step: bool = False,
):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    model = v3.TinyNeDOv3(initial_scale=0.1).to(device)
    if init_weights is not None:
        load_from_v3_f32_bin(model, init_weights)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    pools = [SmokePool(B, shp, device, seed + 97 * i) for i, (B, shp) in enumerate(pool_specs)]
    pools_2d = [pl for pl in pools if len(pl.shape) == 2]
    pools_3d = [pl for pl in pools if len(pl.shape) == 3]

    t0 = time.time()
    model.train()
    for step in range(1, steps + 1):
        # Cosine LR decay
        frac = (step - 1) / max(steps - 1, 1)
        cur_lr = (lr * 0.03) + 0.5 * (lr - lr * 0.03) * (1.0 + math.cos(math.pi * frac))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        if joint_pair_step and pools_2d and pools_3d:
            p2 = pools_2d[(step - 1) % len(pools_2d)]
            p3 = pools_3d[(step - 1) % len(pools_3d)]
            l2, r2 = _pool_unroll_loss(model, p2, unroll, res_weight)
            l3, r3 = _pool_unroll_loss(model, p3, unroll, res_weight)
            loss = 0.5 * (l2 + l3)
            loss.backward()
            ratio = 0.5 * (r2 + r3)
            shp_str = f"{p2.shape}+{p3.shape}"
        else:
            pool = pools[(step - 1) % len(pools)]
            loss, ratio = _pool_unroll_loss(model, pool, unroll, res_weight)
            loss.backward()
            shp_str = str(pool.shape)

        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()

        if step in (1, steps // 4, steps // 2, (3 * steps) // 4, steps):
            print(
                f"  [{label:12s}] step {step:4d}/{steps} | shp={shp_str} | "
                f"loss={loss.item():+.4f} | {unroll}-step res_ratio={ratio:.4f} | {time.time() - t0:.1f}s",
                flush=True,
            )

    elapsed = time.time() - t0
    model.eval()
    return model, elapsed


def verify_v3_roundtrip(v3_bin: Path):
    """Sanity-check that load_from_v3_f32_bin is lossless against weights/tiny_nedo_v3_w32.f32.bin."""
    net = v3.TinyNeDOv3()
    load_from_v3_f32_bin(net, v3_bin)
    orig = np.fromfile(v3_bin, dtype=np.float32)
    tmp = Path("/tmp/tinynedo_v3_roundtrip_check")
    v3.export_webgpu_weights_v3(net, tmp)
    rt = np.fromfile(tmp / "tiny_nedo_v3_w32.f32.bin", dtype=np.float32)
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    max_err = float(np.max(np.abs(orig - rt)))
    assert max_err < 1e-6, f"V3 round-trip mismatch: {max_err}"
    print(f"Verified lossless V3 binary load/export round-trip: max_err={max_err:.2e}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--v3-bin", type=Path, default=ROOT_DIR / "weights/tiny_nedo_v3_w32.f32.bin")
    ap.add_argument("--out-dir", type=Path, default=ROOT_DIR / "train/out_smoke")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--unroll", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    device = pick_device(args.device)
    print(f"Device: {device} | PyTorch {torch.__version__} | steps={args.steps}, unroll={args.unroll}, lr={args.lr}", flush=True)
    verify_v3_roundtrip(args.v3_bin)

    # 1. Zero-shot pretrained cloth v3
    zero_shot = v3.TinyNeDOv3().to(device)
    load_from_v3_f32_bin(zero_shot, args.v3_bin)
    zero_shot.eval()

    # 2. Fine-tune 2D-only, 3D-only, Joint 2D+3D (all from cloth weights), plus Joint from-scratch ablation
    print("\n=== Fine-Tuning Runs ===", flush=True)
    m_2d, t_2d = finetune_model(
        args.v3_bin,
        pool_specs=[(2, (48, 48)), (2, (64, 64))],
        steps=args.steps, unroll=args.unroll, lr=args.lr, device=device, seed=args.seed, label="ft_2d",
    )
    m_3d, t_3d = finetune_model(
        args.v3_bin,
        pool_specs=[(2, (16, 16, 16)), (1, (24, 24, 24))],
        steps=args.steps, unroll=args.unroll, lr=args.lr, device=device, seed=args.seed + 1, label="ft_3d",
    )
    m_joint, t_joint = finetune_model(
        args.v3_bin,
        pool_specs=[(2, (48, 48)), (2, (64, 64)), (2, (16, 16, 16)), (1, (24, 24, 24))],
        steps=args.steps, unroll=args.unroll, lr=args.lr, device=device, seed=args.seed + 2,
        label="ft_joint", joint_pair_step=True,
    )
    m_scratch, t_scratch = finetune_model(
        None,
        pool_specs=[(2, (48, 48)), (2, (64, 64)), (2, (16, 16, 16)), (1, (24, 24, 24))],
        steps=args.steps, unroll=args.unroll, lr=args.lr, device=device, seed=args.seed + 2,
        label="scratch_jnt", joint_pair_step=True,
    )

    # Export fine-tuned 26.8 KB weights
    args.out_dir.mkdir(parents=True, exist_ok=True)
    export_named_v3_weights(m_2d, args.out_dir, "tiny_nedo_v3_smoke2d_w32")
    export_named_v3_weights(m_3d, args.out_dir, "tiny_nedo_v3_smoke3d_w32")
    export_named_v3_weights(m_joint, args.out_dir, "tiny_nedo_v3_smoke_joint_w32")

    # 3. Unseen Rolled-Out Eulerian Smoke Benchmark (2D + 3D, including unseen higher resolutions!)
    print("\n=== Unseen Eulerian Smoke Convergence Benchmark (rel residual ||Ap - b|| / ||b||) ===", flush=True)
    test_cases = [
        ("smoke2d_64x64",   (64, 64),      4, 9001),
        ("smoke2d_128x128", (128, 128),    2, 9002),
        ("smoke3d_16x16x16", (16, 16, 16), 4, 9003),
        ("smoke3d_24x24x24", (24, 24, 24), 2, 9004),
        ("smoke3d_32x32x32", (32, 32, 32), 1, 9005),
    ]
    checkpoints = (4, 8, 12, 20)
    report = {
        "device": str(device),
        "steps": args.steps,
        "unroll": args.unroll,
        "lr": args.lr,
        "train_seconds": {
            "ft_2d": round(t_2d, 2),
            "ft_3d": round(t_3d, 2),
            "ft_joint": round(t_joint, 2),
            "scratch_joint": round(t_scratch, 2),
        },
        "benchmarks": {},
    }

    for name, shp, B_eval, eval_seed in test_cases:
        b, fluid, open_air = generate_smoke_problems(B_eval, shp, device, eval_seed, rollout_frames=10)
        graph = GridThreeLevelGraph(shp, device)
        row = {}
        _, row["jacobi_2/3"] = solve_jacobi(b, fluid, open_air, 20, omega=2.0 / 3.0, checkpoints=checkpoints)
        _, row["rb_sor_1.75"] = solve_rb_sor(b, fluid, open_air, 20, omega=1.75, checkpoints=checkpoints)
        _, row["cg"] = solve_cg(b, fluid, open_air, 20, checkpoints=checkpoints)
        _, row["cloth_zeroshot"] = eval_nedo_pressure(zero_shot, b, fluid, open_air, graph, 20, checkpoints)
        _, row["scratch_joint"] = eval_nedo_pressure(m_scratch, b, fluid, open_air, graph, 20, checkpoints)
        _, row["ft_2d"] = eval_nedo_pressure(m_2d, b, fluid, open_air, graph, 20, checkpoints)
        _, row["ft_3d"] = eval_nedo_pressure(m_3d, b, fluid, open_air, graph, 20, checkpoints)
        _, row["ft_joint"] = eval_nedo_pressure(m_joint, b, fluid, open_air, graph, 20, checkpoints)

        # Also measure how many Jacobi / CG iterations match ft_joint @ 8 iters
        target = row["ft_joint"][8]
        _, j_all = solve_jacobi(b, fluid, open_air, 200, omega=2.0 / 3.0, checkpoints=tuple(range(1, 201)))
        _, cg_all = solve_cg(b, fluid, open_air, 100, checkpoints=tuple(range(1, 101)))
        j_eq = next((k for k, v in j_all.items() if v <= target), ">200")
        cg_eq = next((k for k, v in cg_all.items() if v <= target), ">100")

        report["benchmarks"][name] = {
            "shape": list(shp),
            "cells": int(np.prod(shp)),
            "results": {m: {f"it{k}": round(val, 5) for k, val in res.items()} for m, res in row.items()},
            "equiv_iters_to_match_ft_joint_it8": {"jacobi": j_eq, "cg": cg_eq},
        }
        print(f"\n--- {name} ({int(np.prod(shp)):,} cells) ---", flush=True)
        print(f"  {'solver':<16s} {'it4':>8s} {'it8':>8s} {'it12':>8s} {'it20':>8s}", flush=True)
        for m_name, res in row.items():
            print(f"  {m_name:<16s} {res[4]:8.4f} {res[8]:8.4f} {res[12]:8.4f} {res[20]:8.4f}", flush=True)
        print(f"  -> ft_joint @ 8 iters ({target:.4f}) matches Jacobi@{j_eq} / CG@{cg_eq}", flush=True)

    rep_path = args.out_dir / "benchmark_smoke_report.json"
    rep_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved smoke benchmark report -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
