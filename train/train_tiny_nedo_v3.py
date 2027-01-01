#!/usr/bin/env python3
"""
Tiny-NeDO v3 — 3-Level Geometric Multigrid V-Cycle Trainer & High-Res Benchmark
===============================================================================
Extends Tiny-NeDO v2 (22.5 KB FP16, 2-level V-cycle) with a 3rd ultra-coarse
super-cluster level (C2 ~= N / 256, +2,112 weights -> 13,384 floats = 26.8 KB FP16):

  Fine (N) -> Level-1 Coarse (C1 ~= N/16) -> Level-2 Super-Coarse (C2 ~= N/256)
           <- Prolongate 1                <- Prolongate 2

- Lossless warm-start directly from `weights/tiny_nedo_v2_w32.f32.bin` (zero-init
  ws2 ensures step 0 matches v2 identically and monotonically improves high-res
  48x48 .. 128x128 convergence while preserving all v2 cloth/tet/DAT/box scenes).
- Exports `tiny_nedo_v3_w32.f16.bin` (26,768 B), `tiny_nedo_v3_w32.f32.bin`,
  `tiny_nedo_v3_w32.manifest.json`, and `benchmark_v3_report.json` (direct v2 vs v3
  comparison on high-res unseen meshes up to 128x128 = 16,384 vertices).
"""

import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import train_tiny_nedo_v2 as v2

DEVICE = v2.DEVICE
_DEFAULT_OUT = "/content/tiny_nedo_v3_out" if Path("/content").exists() else "./tiny_nedo_v3_out"
OUT_DIR = Path(os.environ.get("TINY_NEDO_V3_OUT", _DEFAULT_OUT))


class ThreeLevelGraph:
    """Wraps a TwoLevelGraph with a Level-2 ultra-coarse super-cluster graph (C2 ~= N/256)."""

    def __init__(self, g2: v2.TwoLevelGraph, super_id: torch.Tensor, num_supers: int):
        device = g2.cluster_id.device
        self.fine = g2.fine
        self.coarse = g2.coarse
        self.cluster_id = g2.cluster_id
        self.num_clusters = g2.num_clusters
        self.inv_cluster_size = g2.inv_cluster_size

        self.super_id = super_id.to(device=device, dtype=torch.long).contiguous()
        self.num_supers = int(num_supers)
        s_counts = torch.bincount(self.super_id, minlength=self.num_supers).clamp_min(1).float()
        self.inv_super_size = (1.0 / s_counts).view(1, self.num_supers, 1).contiguous()

        # Derive super-cluster edges directly from Level-1 coarse.nbr_idx
        C1 = self.num_clusters
        nbr = g2.coarse.nbr_idx  # [C1, max_deg], pad == C1
        valid = nbr < C1
        src_c = torch.arange(C1, device=device).unsqueeze(1).expand_as(nbr)[valid]
        dst_c = nbr[valid]
        su = self.super_id[src_c]
        sv = self.super_id[dst_c]
        sdiff = su < sv
        s_edges = torch.stack([su[sdiff], sv[sdiff]], dim=1) if sdiff.any() else torch.empty((0, 2), dtype=torch.long, device=device)
        self.super_graph = v2.BatchedGraph(s_edges, self.num_supers)

    def restrict(self, v: torch.Tensor) -> torch.Tensor:
        return self.restrict1(v)

    def prolongate(self, c_feat: torch.Tensor) -> torch.Tensor:
        return self.prolongate1(c_feat)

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


def upgrade_pool_graph_to_v3(pool: v2.BatchedSimPool, nz_or_layers: int = 1):
    """Attach a 3-level super-cluster hierarchy cleanly to any v2.BatchedSimPool."""
    g2 = pool.graph
    device = g2.cluster_id.device
    if pool.kind == "cloth":
        nx, ny = pool.nx, pool.ny
        n_layers = nz_or_layers
        cnx, cny = (nx + 3) // 4, (ny + 3) // 4
        snx, sny = (cnx + 3) // 4, (cny + 3) // 4
        sids = []
        for l in range(n_layers):
            off = l * snx * sny
            # Match make_cloth_topology: layer, x, then y (fastest).
            for ci in range(cnx):
                for cj in range(cny):
                    sids.append(off + (ci // 4) * sny + (cj // 4))
        super_id = torch.tensor(sids, dtype=torch.long, device=device)
        num_supers = snx * sny * n_layers
    else:
        nx, ny, nz = pool.nx, pool.ny, nz_or_layers
        cnx, cny, cnz = (nx + 1) // 2, (ny + 1) // 2, (nz + 1) // 2
        snx, sny, snz = (cnx + 1) // 2, (cny + 1) // 2, (cnz + 1) // 2
        sids = []
        # make_tet_topology flattens (x, y, z) with z varying fastest.
        for ci in range(cnx):
            for cj in range(cny):
                for ck in range(cnz):
                    sids.append((ci // 2) * sny * snz + (cj // 2) * snz + (ck // 2))
        super_id = torch.tensor(sids, dtype=torch.long, device=device)
        num_supers = snx * sny * snz

    pool.graph = ThreeLevelGraph(g2, super_id, num_supers)
    return pool


class V3CycleGraphBlock(nn.Module):
    """Fine 1-ring + Level-1 Coarse (N/16) + Level-2 Ultra-Coarse (N/256) V-cycle."""

    def __init__(self, width: int = 32, mlp_mult: int = 2):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.projection = nn.Linear(width, width)
        self.c_proj1 = nn.Linear(width, width)
        self.c_proj2 = nn.Linear(width, width)
        self.s_proj1 = nn.Linear(width, width)
        self.s_proj2 = nn.Linear(width, width)
        nn.init.zeros_(self.s_proj2.weight)
        nn.init.zeros_(self.s_proj2.bias)

        self.norm2 = nn.LayerNorm(width)
        hidden = width * mlp_mult
        self.mlp = nn.Sequential(
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Linear(hidden, width),
        )

    def forward(self, x: torch.Tensor, graph: ThreeLevelGraph, use_level2: bool = True) -> torch.Tensor:
        v = self.norm1(x)
        fine_mean = graph.fine.neighbor_mean(v)

        c_in = graph.restrict1(v)
        c_h = F.silu(self.c_proj1(graph.coarse.neighbor_mean(c_in)))

        if use_level2 and graph.num_supers > 0:
            s_in = graph.restrict2(c_h)
            s_h = F.silu(self.s_proj1(graph.super_graph.neighbor_mean(s_in)))
            s_out = self.s_proj2(graph.super_graph.neighbor_mean(s_h))
            c_h = c_h + graph.prolongate2(s_out)

        c_out = self.c_proj2(graph.coarse.neighbor_mean(c_h))
        x = x + self.projection(fine_mean) + graph.prolongate1(c_out)
        return x + self.mlp(self.norm2(x))


class TinyNeDOv3(nn.Module):
    """3-Level V-Cycle Tiny-NeDO (13,384 packed floats = 26.8 KB FP16)."""

    def __init__(self, width: int = 32, mlp_mult: int = 2, depth: int = 1, initial_scale: float = 1e-4):
        super().__init__()
        self.width = width
        self.mlp_mult = mlp_mult
        self.depth = depth
        self.initial_scale = initial_scale

        self.input_encoder = nn.Sequential(
            nn.Linear(9, width),
            nn.SiLU(),
            nn.Linear(width, width),
        )
        self.blocks = nn.ModuleList(V3CycleGraphBlock(width, mlp_mult) for _ in range(depth))
        self.output_norm = nn.LayerNorm(width)
        self.direction_head = nn.Sequential(
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 3),
        )
        self.scale_head = nn.Sequential(
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 3),
        )

    @torch.no_grad()
    def load_from_v2_f32_bin(self, f32_path: Path):
        buf = torch.from_numpy(np.fromfile(f32_path, dtype=np.float32).copy())
        assert buf.numel() == 11272, f"Expected 11272 v2 floats, got {buf.numel()}"
        W, H = 32, 64
        enc, blk, dhead, shead = self.input_encoder, self.blocks[0], self.direction_head, self.scale_head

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

        self.output_norm.weight.fill_(1.0)
        self.output_norm.bias.zero_()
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

        nn.init.zeros_(blk.s_proj2.weight)
        nn.init.zeros_(blk.s_proj2.bias)
        print(f"Warm-started TinyNeDOv3 losslessly from {f32_path}", flush=True)

    def forward(
        self,
        gradient: torch.Tensor,
        last_grad: torch.Tensor,
        last_update: torch.Tensor,
        log_scale: torch.Tensor,
        free_f: torch.Tensor,
        graph: ThreeLevelGraph,
        use_level2: bool = True,
    ):
        raw_grad = gradient.detach() * free_f
        g_rms = v2.batched_free_rms(raw_grad, free_f)
        tiny = torch.finfo(last_update.dtype).tiny
        prev_scale = torch.exp(log_scale).clamp_min(tiny)

        features = torch.cat([
            v2.soft_clip(raw_grad / g_rms),
            v2.soft_clip((last_grad * free_f) / g_rms),
            v2.soft_clip((last_update * free_f) / prev_scale),
        ], dim=-1)

        hidden = self.input_encoder(features)
        for blk in self.blocks:
            hidden = blk(hidden, graph, use_level2=use_level2)
        hidden = self.output_norm(hidden)

        direction = torch.tanh(self.direction_head(hidden).clamp(-15.0, 15.0))
        pooled = hidden.mean(dim=1, keepdim=True)
        scale_ctrl = 2.0 * torch.tanh((self.scale_head(pooled) * 0.5).clamp(-15.0, 15.0)) - 1.0
        next_log_scale = (log_scale + scale_ctrl).clamp(-11.5, 0.5)
        update = direction * torch.exp(next_log_scale) * free_f
        return update, raw_grad, next_log_scale, g_rms


def export_webgpu_weights_v3(net: TinyNeDOv3, out_dir: Path):
    enc, blk, dhead, shead = net.input_encoder, net.blocks[0], net.direction_head, net.scale_head
    mlp = blk.mlp
    tensors = [
        ("w1",     v2.pack_weight(enc[0], rows=12, cols=32)),
        ("b1",     v2.pack_bias(enc[0], size=32)),
        ("w2",     v2.pack_weight(enc[2], rows=32, cols=32)),
        ("b2",     v2.pack_bias(enc[2], size=32)),
        ("gamma1", blk.norm1.weight.detach().double().cpu().numpy()),
        ("beta1",  blk.norm1.bias.detach().double().cpu().numpy()),
        ("proj_w", v2.pack_weight(blk.projection, rows=32, cols=32)),
        ("proj_b", v2.pack_bias(blk.projection, size=32)),
        ("w3",     v2.pack_weight(mlp[0], rows=32, cols=64, pre_scale=blk.norm2.weight)),
        ("b3",     v2.pack_bias(mlp[0], size=64, pre_norm=blk.norm2)),
        ("w4",     v2.pack_weight(mlp[2], rows=64, cols=32)),
        ("b4",     v2.pack_bias(mlp[2], size=32)),
        ("d1_w",   v2.pack_weight(dhead[0], rows=32, cols=32, pre_scale=net.output_norm.weight)),
        ("d1_b",   v2.pack_bias(dhead[0], size=32, pre_norm=net.output_norm)),
        ("d2_w",   v2.pack_weight(dhead[2], rows=32, cols=4)),
        ("d2_b",   v2.pack_bias(dhead[2], size=4)),
        ("s1_w",   v2.pack_weight(shead[0], rows=32, cols=32, pre_scale=net.output_norm.weight)),
        ("s1_b",   v2.pack_bias(shead[0], size=32, pre_norm=net.output_norm)),
        ("s2_w",   v2.pack_weight(shead[2], rows=32, cols=4)),
        ("s2_b",   v2.pack_bias(shead[2], size=4)),
        ("wc1_w",  v2.pack_weight(blk.c_proj1, rows=32, cols=32)),
        ("wc1_b",  v2.pack_bias(blk.c_proj1, size=32)),
        ("wc2_w",  v2.pack_weight(blk.c_proj2, rows=32, cols=32)),
        ("wc2_b",  v2.pack_bias(blk.c_proj2, size=32)),
        # V3 Level-2 ultra-coarse super-cluster weights (offset 11272..13383)
        ("ws1_w",  v2.pack_weight(blk.s_proj1, rows=32, cols=32)),
        ("ws1_b",  v2.pack_bias(blk.s_proj1, size=32)),
        ("ws2_w",  v2.pack_weight(blk.s_proj2, rows=32, cols=32)),
        ("ws2_b",  v2.pack_bias(blk.s_proj2, size=32)),
    ]
    manifest = {
        "format": "tiny-nedo-v3-3level-vcycle",
        "width": net.width,
        "mlp_mult": net.mlp_mult,
        "depth": net.depth,
        "initial_scale": net.initial_scale,
        "norm_eps": float(blk.norm1.eps),
        "tensors": {},
    }
    flat, off = [], 0
    for name, arr in tensors:
        n = int(arr.size)
        manifest["tensors"][name] = {"offset": off, "length": n, "shape": list(arr.shape)}
        flat.append(arr.reshape(-1))
        off += n
    vec = np.concatenate(flat, axis=0)
    assert off == 13384, f"Expected 13384 floats, got {off}"
    manifest["total_elements"] = off
    manifest["f32_bytes"] = off * 4
    manifest["f16_bytes"] = off * 2

    out_dir.mkdir(parents=True, exist_ok=True)
    f32_path = out_dir / "tiny_nedo_v3_w32.f32.bin"
    f16_path = out_dir / "tiny_nedo_v3_w32.f16.bin"
    vec.astype(np.float32).tofile(f32_path)
    vec.astype(np.float16).tofile(f16_path)
    (out_dir / "tiny_nedo_v3_w32.manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Exported V3 weights: {f32_path.name} ({f32_path.stat().st_size:,} B), {f16_path.name} ({f16_path.stat().st_size:,} B)", flush=True)
    return manifest


def eval_v2_vs_v3(model_v3: TinyNeDOv3, model_v2: TinyNeDOv3):
    """Direct unseen generalization comparison: v2 (2-level) vs v3 (3-level) up to 128x128!"""
    model_v3.eval()
    model_v2.eval()
    cases = [
        ("cloth_40x40",   "cloth", 40, 40, 1, False),
        ("cloth_64x64",   "cloth", 64, 64, 1, False),
        ("cloth_96x96",   "cloth", 96, 96, 1, False),
        ("cloth_128x128", "cloth", 128, 128, 1, False),
        ("cloth_2layer",  "cloth", 24, 24, 2, False),
        ("cloth_box",     "cloth", 28, 28, 1, True),
        ("tet_7x7x7",     "tet",    7,  7, 7, False),
    ]
    report = {}
    for name, kind, nx, ny, nz_or_l, use_box in cases:
        report[name] = {}
        for dt_inv in (60, 120):
            dt = 1.0 / dt_inv
            torch.manual_seed(4200 + dt_inv + nx)
            random.seed(4200 + dt_inv + nx)
            pool = upgrade_pool_graph_to_v3(
                v2.BatchedSimPool(kind, 1, nx, ny, nz_or_l, use_box=use_box, device=DEVICE),
                nz_or_layers=nz_or_l,
            )
            pool.reset_slots([0], max_horizon=1, forced_dt=dt)
            x_start = pool.candidate.clone()
            g0 = pool.compute_grads(x_start)
            g0_norm = (g0 * pool.free_f).norm().item() + 1e-12

            row = {}
            for tag, m, use_l2 in [("v2", model_v2, False), ("v3", model_v3, True)]:
                x = x_start.clone()
                lg = torch.zeros_like(x)
                lu = torch.zeros_like(x)
                ls = torch.full((1, 1, 3), math.log(1e-4), device=DEVICE)
                res = {}
                with torch.no_grad():
                    for k in range(1, 21):
                        g = pool.compute_grads(x)
                        upd, rg, ls, _ = m(g, lg, lu, ls, pool.free_f, pool.graph, use_level2=use_l2)
                        x_next = pool.dat_and_sdf_project(x, x + upd)
                        lg, lu, x = rg, x_next - x, x_next
                        if k in (5, 10, 20):
                            gk = pool.compute_grads(x)
                            res[f"it{k}"] = round((gk * pool.free_f).norm().item() / g0_norm, 6)
                row[tag] = res
            report[name][f"dt_1/{dt_inv}"] = row
            print(
                f"  {name:14s} dt=1/{dt_inv:<3d} | v2(it5/10/20)={row['v2']['it5']:.4f}/{row['v2']['it10']:.4f}/{row['v2']['it20']:.4f} "
                f"-> v3={row['v3']['it5']:.4f}/{row['v3']['it10']:.4f}/{row['v3']['it20']:.4f}",
                flush=True,
            )
    return report


def main():
    v2_bin = Path(os.environ.get("TINY_NEDO_V2_BIN", str(SCRIPT_DIR.parent / "weights/tiny_nedo_v2_w32.f32.bin")))
    total_steps = int(os.environ.get("TINY_NEDO_V3_STEPS", "6000"))
    log_every = int(os.environ.get("TINY_NEDO_LOG_EVERY", "500"))

    torch.manual_seed(1337)
    random.seed(1337)
    np.random.seed(1337)

    v2_ref = TinyNeDOv3().to(DEVICE)
    v2_ref.load_from_v2_f32_bin(v2_bin)
    v2_ref.eval()

    model = TinyNeDOv3().to(DEVICE)
    model.load_from_v2_f32_bin(v2_bin)

    l2_params = list(model.blocks[0].s_proj1.parameters()) + list(model.blocks[0].s_proj2.parameters())
    l2_ids = {id(p) for p in l2_params}
    base_params = [p for p in model.parameters() if id(p) not in l2_ids]
    # Phase 1 (first 40%): freeze 150K-trained v2 base weights so Level-2 purely learns global residual!
    # Phase 2 (remaining 60%): gentle joint polish (base lr=2.5e-5) so BOTH early (it5) & late (it10/20) win!
    freeze_steps = int(total_steps * 0.40)
    opt = torch.optim.AdamW([
        {"params": l2_params, "lr": 1.2e-3, "weight_decay": 1e-5},
        {"params": base_params, "lr": 0.0, "weight_decay": 1e-5},
    ])

    # Multi-scale high-res (up to 80x80 -> 25 L2 super-clusters!) + multi-material pools
    pools = [
        upgrade_pool_graph_to_v3(v2.BatchedSimPool("cloth", 4, 48, 48, 1, use_box=False, device=DEVICE), 1),
        upgrade_pool_graph_to_v3(v2.BatchedSimPool("cloth", 2, 64, 64, 1, use_box=False, device=DEVICE), 1),
        upgrade_pool_graph_to_v3(v2.BatchedSimPool("cloth", 1, 80, 80, 1, use_box=False, device=DEVICE), 1),
        upgrade_pool_graph_to_v3(v2.BatchedSimPool("cloth", 6, 24, 24, 2, use_box=False, device=DEVICE), 2),
        upgrade_pool_graph_to_v3(v2.BatchedSimPool("cloth", 6, 28, 28, 1, use_box=True,  device=DEVICE), 1),
        upgrade_pool_graph_to_v3(v2.BatchedSimPool("tet",   6,  6,  6, 6, use_box=False, device=DEVICE), 6),
    ]
    weights = [0.24, 0.24, 0.16, 0.12, 0.12, 0.12]

    t0 = time.time()
    skipped = 0
    print(f"Training Tiny-NeDO v3 (3-Level V-Cycle, 26.8 KB FP16) for {total_steps} steps (freeze={freeze_steps}) on {DEVICE}...", flush=True)
    for step in range(1, total_steps + 1):
        # Smooth 2-phase cosine schedule
        if step <= freeze_steps:
            p = step / max(freeze_steps, 1)
            opt.param_groups[0]["lr"] = 3.5e-4 + 0.5 * (1.2e-3 - 3.5e-4) * (1.0 + math.cos(math.pi * p))
            opt.param_groups[1]["lr"] = 0.0
        else:
            p = (step - freeze_steps) / max(total_steps - freeze_steps, 1)
            cos_f = 0.5 * (1.0 + math.cos(math.pi * p))
            opt.param_groups[0]["lr"] = 1.5e-5 + (3.5e-4 - 1.5e-5) * cos_f
            opt.param_groups[1]["lr"] = 2.0e-6 + (2.5e-5 - 2.0e-6) * cos_f

        pool = random.choices(pools, weights=weights, k=1)[0]
        max_h = 16 if step < 1000 else (48 if step < 3500 else 96)

        update, raw_grad, new_ls, g_rms = model(
            pool.cached_grad, pool.last_grad, pool.last_update,
            pool.log_scale, pool.free_f, pool.graph, use_level2=True,
        )
        x_raw = pool.candidate + update
        energies = pool.energies(x_raw)
        n_free = pool.free_f.sum(dim=(1, 2)).clamp_min(1.0)
        cur_scale_mag = new_ls.exp().mean(dim=-1).squeeze(-1).detach()
        denom = (n_free * g_rms.squeeze(-1).squeeze(-1) * cur_scale_mag).clamp_min(1e-12).detach()
        norm_e = energies / denom
        finite_mask = torch.isfinite(norm_e) & (norm_e.abs() < 1e7)

        opt.zero_grad(set_to_none=True)
        if finite_mask.any():
            loss = norm_e[finite_mask].mean()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if torch.isfinite(gn):
                opt.step()
            else:
                skipped += 1
        else:
            skipped += 1

        do_log = (step % log_every == 0) or (step == 1)
        with torch.no_grad():
            g_before = (pool.cached_grad * pool.free_f).norm(dim=(1, 2)) if do_log else None
            x_app = pool.dat_and_sdf_project(pool.candidate, x_raw.detach())
            pool.last_update = (x_app - pool.candidate).detach()
            pool.candidate = x_app
            pool.last_grad = raw_grad.detach()
            pool.log_scale = new_ls.detach()

            commit_slots, reset_slots = [], []
            for b in range(pool.B):
                pool.iter_idx[b] += 1
                if pool.iter_idx[b] >= pool.iter_budget[b]:
                    pool.step_idx[b] += 1
                    if pool.step_idx[b] >= pool.horizon[b]:
                        reset_slots.append(b)
                    else:
                        commit_slots.append(b)
            if (not finite_mask.all()) or (step % 25 == 0):
                bad = (~torch.isfinite(pool.candidate).all(dim=(1, 2))) | (~finite_mask) | (pool.candidate.abs().amax(dim=(1, 2)) > 50.0)
                if bad.any():
                    for b in bad.nonzero(as_tuple=False).flatten().tolist():
                        if b not in reset_slots:
                            reset_slots.append(b)
                        if b in commit_slots:
                            commit_slots.remove(b)
            if commit_slots:
                c_idx = torch.tensor(commit_slots, dtype=torch.long, device=DEVICE)
                pool.v[c_idx] = (pool.candidate[c_idx] - pool.x[c_idx]) / pool.dt[c_idx].unsqueeze(-1)
                pool.x[c_idx] = pool.candidate[c_idx].clone()
                pool.prepare_slots(commit_slots)
            if reset_slots:
                pool.reset_slots(reset_slots, max_horizon=max_h)
            if not commit_slots and not reset_slots:
                pool.cached_grad = pool.compute_grads(pool.candidate)

        if do_log:
            g_after = (pool.cached_grad * pool.free_f).norm(dim=(1, 2))
            stay = [b for b in range(pool.B) if b not in commit_slots and b not in reset_slots]
            ratio = float((g_after[stay] / g_before[stay].clamp_min(1e-9)).median().item()) if stay else float("nan")
            print(f"[step {step:5d}/{total_steps}] pool={pool.kind}({pool.nx}x{pool.ny}) | med_step_ratio={ratio:.4f} | skip={skipped} | {(time.time()-t0)/60:.1f}m", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    export_webgpu_weights_v3(model, OUT_DIR)
    print("\n=== Unseen High-Res Benchmark: v2 (2-Level) vs v3 (3-Level) ===", flush=True)
    bench = eval_v2_vs_v3(model, v2_ref)
    (OUT_DIR / "benchmark_v3_report.json").write_text(json.dumps(bench, indent=2))
    print(f"DONE in {(time.time()-t0)/60:.1f} min -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
