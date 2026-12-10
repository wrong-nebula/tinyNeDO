// ============================================================================
// Tiny-NeDO v3 — Batched Multi-Environment CUDA Tensor-Core RL Engine
// ============================================================================
// Simulates B = 1..1024 independent deformable physics environments in parallel
// inside ONE CUDA Graph launch for robotics & RL (cloth folding, dressing, soft
// manipulation):
//   - 2D Grid dispatch (ceil(N/64), B): independent per-env physics, RMS,
//     3-Level Multigrid V-Cycle (Fine -> C1 -> C2), FP16 Tensor Core `wmma`,
//     and per-env scale controller (`log_scale[B, 2, 4]`).
//   - Per-environment dual-arm robotic gripper action tensor `actions[B, 2, 3]`
//     smoothly drives corner pin targets & computes dense cloth-folding rewards
//     purely on GPU with zero CPU-GPU synchronization.
//   - Reads 26.8 KB packed `tiny_nedo_v3_w32.f16.bin` (13,384 half).
// ============================================================================
#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include "grad_fixed.cuh"

using namespace nvcuda;

static constexpr uint32_t W = 32u;
static constexpr uint32_t HIDDEN = 64u;
static constexpr uint32_t WG_SIZE = 64u;
static constexpr float NORM_EPS = 1.0e-5f;
static constexpr float TINY_F32 = 1.17549435e-38f;
static constexpr float MIN_LOG_SCALE = -11.5f;
static constexpr float MAX_LOG_SCALE = 0.5f;
static constexpr float POOL_SCALE = 4096.0f;

static constexpr uint32_t OFF_W1     = 0u;
static constexpr uint32_t OFF_B1     = 384u;
static constexpr uint32_t OFF_W2     = 416u;
static constexpr uint32_t OFF_B2     = 1440u;
static constexpr uint32_t OFF_GAMMA1 = 1472u;
static constexpr uint32_t OFF_BETA1  = 1504u;
static constexpr uint32_t S3_BASE    = 1536u;
static constexpr uint32_t S3_COUNT   = 6436u;
static constexpr uint32_t OFF_PROJ_W = 0u;
static constexpr uint32_t OFF_PROJ_B = 1024u;
static constexpr uint32_t OFF_W3     = 1056u;
static constexpr uint32_t OFF_B3     = 3104u;
static constexpr uint32_t OFF_W4     = 3168u;
static constexpr uint32_t OFF_B4     = 5216u;
static constexpr uint32_t OFF_D1_W   = 5248u;
static constexpr uint32_t OFF_D1_B   = 6272u;
static constexpr uint32_t OFF_D2_W   = 6304u;
static constexpr uint32_t OFF_D2_B   = 6432u;
static constexpr uint32_t OFF_S1_W   = 7972u;
static constexpr uint32_t OFF_S1_B   = 8996u;
static constexpr uint32_t OFF_S2_W   = 9028u;
static constexpr uint32_t OFF_S2_B   = 9156u;
static constexpr uint32_t OFF_WC1_W  = 9160u;
static constexpr uint32_t OFF_WC2_W  = 10216u;
static constexpr uint32_t OFF_WS1_W  = 11272u;
static constexpr uint32_t OFF_WS2_W  = 12328u;

struct BatchedSimDesc {
    uint32_t B, N, F, H, C1, C2, rp;
    uint32_t substeps, iterations;
    float dt, gravity, damping, mu, bulk, stretch_slope, floor_y, safe_r;
    uint32_t grip_v0, grip_v1;     // Dual-arm robotic gripper vertex indices (top-left, top-right)
    uint32_t target_v0, target_v1; // Target fold corners (bottom-left, bottom-right)
    int use_level2;
    int use_wmma;
};

struct BatchedBuffers {
    const __half* weights;          // [13384]
    const uint4* faces;             // [F]
    const float4* face_dm;          // [F]
    const float* face_area;         // [F]
    const uint4* hinges;            // [H]
    const float* hinge_w;           // [H]
    const uint32_t* csr_row;        // [N+1]
    const uint32_t* csr_nbr;        // [nnz]
    const uint32_t* cluster_id;     // [N]
    const float* cluster_inv;       // [C1]
    const uint32_t* coarse_row;     // [C1+1]
    const uint32_t* coarse_nbr;
    const uint32_t* super_id;       // [C1]
    const float* super_inv;         // [C2]
    const uint32_t* super_row;      // [C2+1]
    const uint32_t* super_nbr;

    const float4* rest_pos;         // [N]
    const float* rest_pinned;       // [N]
    float4* pos_curr;               // [B * N]
    float4* vel_curr;               // [B * N]
    float4* inertial;               // [B * N]
    float4* candidate;              // [B * N]
    float4* pred_disp;              // [B * N]
    float4* grad;                   // [B * N]
    float4* raw_grad;               // [B * N]
    float4* last_grad;              // [B * N]
    float4* last_update;            // [B * N]
    float4* log_scale;              // [B * 2]
    float4* update_out;             // [B * N]
    float4* gripper_targets;        // [B * 2] (xyz = current gripper world pos, w = active)

    float4* reduce_stats;           // [B * rp]
    float* h0;                      // [B * N * 32]
    float* v_buf;                   // [B * N * 32]
    float4* dir;                    // [B * N]
    int32_t* pool_acc;              // [B * 32]
    int32_t* coarse_acc;            // [B * C1 * 32]
    float* coarse_h;                // [B * C1 * 32]
    float* coarse_out;              // [B * C1 * 32]
    int32_t* super_acc;             // [B * C2 * 32]
    float* super_h;                 // [B * C2 * 32]
    float* super_out;               // [B * C2 * 32]

    const float* actions;           // [B * 6] (dx0,dy0,dz0, dx1,dy1,dz1)
    float* rewards;                 // [B]
    // Last, so the fields above keep their offsets; keep in step with torch_binding_batched.cpp.
    unsigned long long* grad_acc;   // [B * N * 4] fixed-point scatter accumulator (grad_fixed.cuh)
};

__device__ __forceinline__ float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ float3 operator-(float3 a) { return make_float3(-a.x, -a.y, -a.z); }
__device__ __forceinline__ float3 operator*(float s, float3 a) { return make_float3(s * a.x, s * a.y, s * a.z); }
__device__ __forceinline__ float3 operator*(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ float3& operator+=(float3& a, float3 b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
__device__ __forceinline__ float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float len3(float3 a) { return sqrtf(dot3(a, a)); }
__device__ __forceinline__ float3 cross3(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ float safe_tanh(float x) { return tanhf(fminf(fmaxf(x, -15.0f), 15.0f)); }
__device__ __forceinline__ float soft_clip(float x) { return 10.0f * safe_tanh(x * 0.1f); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-fminf(fmaxf(x, -20.0f), 20.0f))); }
__device__ __forceinline__ float gelu_exact(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f)); }
__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float3 normal_deriv(float3 n, float len, float3 g) {
    return (g - dot3(n, g) * n) * (1.0f / len);
}

// Selective per-environment GPU reset (zero CPU sync!)
__global__ void kb_reset_envs(BatchedSimDesc d, BatchedBuffers b, const uint8_t* mask) {
    uint32_t env = blockIdx.y;
    uint32_t i = blockIdx.x * WG_SIZE + threadIdx.x;
    if (env >= d.B || !mask[env] || i >= d.N) return;
    uint32_t gi = env * d.N + i;
    float4 rp = b.rest_pos[i];
    float pin = b.rest_pinned[i];
    b.pos_curr[gi] = rp;
    b.vel_curr[gi] = make_float4(0, 0, 0, pin);
    b.inertial[gi] = rp;
    b.candidate[gi] = make_float4(rp.x, rp.y, rp.z, pin);
    b.last_grad[gi] = make_float4(0, 0, 0, 0);
    b.last_update[gi] = make_float4(0, 0, 0, 0);
    if (i == 0u) {
        float ls = logf(1.0e-4f);
        b.log_scale[env * 2u + 0u] = make_float4(ls, ls, ls, 0);
        b.log_scale[env * 2u + 1u] = make_float4(ls, ls, ls, 0);
        float4 g0 = b.rest_pos[d.grip_v0], g1 = b.rest_pos[d.grip_v1];
        b.gripper_targets[env * 2u + 0u] = make_float4(g0.x, g0.y, g0.z, 1.0f);
        b.gripper_targets[env * 2u + 1u] = make_float4(g1.x, g1.y, g1.z, 1.0f);
    }
}

// Advance dual robotic gripper targets from batched RL action tensor [B, 6]
__global__ void kb_apply_actions(BatchedSimDesc d, BatchedBuffers b) {
    uint32_t env = blockIdx.x * blockDim.x + threadIdx.x;
    if (env >= d.B) return;
    const float* a = b.actions + env * 6u;
    for (uint32_t g = 0u; g < 2u; ++g) {
        float4 cur = b.gripper_targets[env * 2u + g];
        float dx = fminf(fmaxf(a[g * 3u + 0u], -0.05f), 0.05f);
        float dy = fminf(fmaxf(a[g * 3u + 1u], -0.05f), 0.05f);
        float dz = fminf(fmaxf(a[g * 3u + 2u], -0.05f), 0.05f);
        cur.x = fminf(fmaxf(cur.x + dx, -0.8f), 0.8f);
        cur.y = fminf(fmaxf(cur.y + dy, 0.02f), 1.4f);
        cur.z = fminf(fmaxf(cur.z + dz, -0.8f), 0.8f);
        b.gripper_targets[env * 2u + g] = cur;
    }
}

__global__ void kb_prepare_step(BatchedSimDesc d, BatchedBuffers b) {
    uint32_t env = blockIdx.y;
    uint32_t i = blockIdx.x * WG_SIZE + threadIdx.x;
    if (env >= d.B || i >= d.N) return;
    uint32_t gi = env * d.N + i;
    float4 p4 = b.pos_curr[gi], v4 = b.vel_curr[gi];
    float3 p = make_float3(p4.x, p4.y, p4.z), v = make_float3(v4.x, v4.y, v4.z);
    bool pinned = v4.w > 0.5f;
    float3 y = p + (d.dt * expf(-d.damping * d.dt)) * v;

    if (pinned) {
        float3 tgt = p;
        if (i == d.grip_v0) { float4 g = b.gripper_targets[env * 2u + 0u]; tgt = make_float3(g.x, g.y, g.z); }
        else if (i == d.grip_v1) { float4 g = b.gripper_targets[env * 2u + 1u]; tgt = make_float3(g.x, g.y, g.z); }
        b.inertial[gi] = make_float4(tgt.x, tgt.y, tgt.z, p4.w);
        b.candidate[gi] = make_float4(tgt.x, tgt.y, tgt.z, v4.w);
        return;
    }
    b.inertial[gi] = make_float4(y.x, y.y, y.z, p4.w);
    float3 pred = y;
    pred.y = fmaxf(pred.y - d.gravity * d.dt * d.dt, d.floor_y);
    float3 disp = pred - p;
    float dl = len3(disp);
    if (dl > d.safe_r && d.safe_r > 0.0f) pred = p + disp * (d.safe_r / dl);
    b.candidate[gi] = make_float4(pred.x, pred.y, pred.z, v4.w);
}

__global__ void kb_vertex_grad(BatchedSimDesc d, BatchedBuffers b) {
    uint32_t env = blockIdx.y;
    uint32_t i = blockIdx.x * WG_SIZE + threadIdx.x;
    if (env >= d.B || i >= d.N) return;
    uint32_t gi = env * d.N + i;
    float4 c4 = b.candidate[gi], p4 = b.pos_curr[gi], y4 = b.inertial[gi];
    float3 x = make_float3(c4.x, c4.y, c4.z), xp = make_float3(p4.x, p4.y, p4.z), y = make_float3(y4.x, y4.y, y4.z);
    float m = p4.w;
    float3 g = (m / (d.dt * d.dt)) * (x - y);
    g.y += d.gravity * m;
    // Floor contact + Coulomb friction (well-conditioned table stiffness for dt=1/60s)
    float pen = fmaxf(0.012f - (x.y - d.floor_y), 0.0f);
    if (pen > 0.0f) {
        float load = 3.0f * 4.0e3f * pen * pen;
        g.y -= load;
        float3 u_t = make_float3(x.x - xp.x, 0.0f, x.z - xp.z);
        float s = len3(u_t);
        float eps = fmaxf(0.01f * d.dt, 1.0e-6f);
        if (s > 1.0e-8f) {
            float dpsi = s < eps ? ((2.0f * s) / eps - (s * s) / (eps * eps)) : 1.0f;
            g += (0.4f * load * dpsi / s) * u_t;
        }
    }
    b.grad[gi] = make_float4(g.x, g.y, g.z, b.vel_curr[gi].w);
    grad_fix_clear(b.grad_acc, gi);
}

__global__ void kb_elastic_grad(BatchedSimDesc d, BatchedBuffers b) {
    uint32_t env = blockIdx.y;
    uint32_t idx = blockIdx.x * WG_SIZE + threadIdx.x;
    if (env >= d.B) return;
    uint32_t voff = env * d.N;
    const float4* cand = b.candidate + voff;
    unsigned long long* acc = b.grad_acc + voff * 4u;

    if (idx < d.F) {
        float area = b.face_area[idx];
        uint4 f = b.faces[idx];
        float4 c0 = cand[f.x], c1 = cand[f.y], c2 = cand[f.z];
        float3 x0 = make_float3(c0.x, c0.y, c0.z);
        float3 ea = make_float3(c1.x, c1.y, c1.z) - x0;
        float3 eb = make_float3(c2.x, c2.y, c2.z) - x0;
        float4 dm = b.face_dm[idx];
        float3 f0 = dm.x * ea + dm.y * eb, f1 = dm.z * ea + dm.w * eb;
        float3 cr = cross3(f0, f1);
        float det = dot3(cr, cr), ratio = sqrtf(fmaxf(det, 1.0e-20f));
        float deriv = det < 1.0e-20f ? d.stretch_slope : ((d.bulk * (ratio - 1.0f) - d.mu) / (2.0f * ratio));
        float3 p0 = area * (d.mu * f0 + (2.0f * deriv) * cross3(f1, cr));
        float3 p1 = area * (d.mu * f1 + (2.0f * deriv) * cross3(cr, f0));
        float3 g1 = dm.x * p0 + dm.z * p1, g2 = dm.y * p0 + dm.w * p1;
        float3 g0 = -g1 - g2;
        grad_fix_add3(acc, f.x, g0);
        grad_fix_add3(acc, f.y, g1);
        grad_fix_add3(acc, f.z, g2);
    }
    if (idx < d.H) {
        float hw = b.hinge_w[idx];
        uint4 h = b.hinges[idx];
        float4 c0 = cand[h.x], c1 = cand[h.y], c2 = cand[h.z], c3 = cand[h.w];
        float3 x0 = make_float3(c0.x, c0.y, c0.z), x1 = make_float3(c1.x, c1.y, c1.z);
        float3 x2 = make_float3(c2.x, c2.y, c2.z), x3 = make_float3(c3.x, c3.y, c3.z);
        float3 ea = x2 - x0, eb = x3 - x0, ec = x3 - x1, ed = x2 - x1;
        float3 first = cross3(ea, eb), second = cross3(ec, ed), edge = x3 - x2;
        float al = len3(first), bl = len3(second), el = len3(edge);
        if (al >= 1.0e-6f && bl >= 1.0e-6f && el >= 1.0e-6f) {
            float3 n1 = first * (1.0f / al), n2 = second * (1.0f / bl), t = edge * (1.0f / el);
            float3 cr = cross3(n1, n2);
            float ca = dot3(n1, n2), sa = dot3(t, cr);
            float sc = hw * atan2f(sa, ca) / fmaxf(ca * ca + sa * sa, 1.0e-12f);
            float dc = -sa * sc, ds = ca * sc;
            float3 g1 = normal_deriv(n1, al, dc * n2 + ds * cross3(n2, t));
            float3 g2 = normal_deriv(n2, bl, dc * n1 + ds * cross3(t, n1));
            float3 ge = normal_deriv(t, el, ds * cr);
            float3 ga = cross3(eb, g1), gb = cross3(g1, ea), gc = cross3(ed, g2), gd = cross3(g2, ec);
            float3 gx = -ga - gb, gy = -gc - gd, gz = ga + gd - ge, gw = gb + gc + ge;
            grad_fix_add3(acc, h.x, gx);
            grad_fix_add3(acc, h.y, gy);
            grad_fix_add3(acc, h.z, gz);
            grad_fix_add3(acc, h.w, gw);
        }
    }
}

// Adds the scattered fixed-point sums to the vertex terms, after every scatter.
__global__ void kb_grad_resolve(BatchedSimDesc d, BatchedBuffers b) {
    uint32_t env = blockIdx.y;
    uint32_t i = blockIdx.x * WG_SIZE + threadIdx.x;
    if (env >= d.B || i >= d.N) return;
    uint32_t gi = env * d.N + i;
    b.grad[gi] = grad_fix_resolve(b.grad[gi], b.grad_acc, gi);
}

// ============================================================================
// BATCHED 3-LEVEL V-CYCLE TINY-NEDO V3 KERNELS (2D grid: blockIdx.y = env_id)
// ============================================================================
__global__ void kb_nedo_reduce(BatchedSimDesc d, BatchedBuffers b) {
    __shared__ float s_peak[2], s_free[2], s_sq[2];
    uint32_t env = blockIdx.y;
    uint32_t i = blockIdx.x * WG_SIZE + threadIdx.x;
    uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    if (env >= d.B) return;

    if (blockIdx.x == 0u && tid < W) b.pool_acc[env * W + tid] = 0;
    uint32_t stride = max(d.rp * WG_SIZE, WG_SIZE);
    for (uint32_t ci = i; ci < d.C1 * W; ci += stride) b.coarse_acc[env * d.C1 * W + ci] = 0;
    if (d.use_level2) {
        for (uint32_t si = i; si < d.C2 * W; si += stride) b.super_acc[env * d.C2 * W + si] = 0;
    }

    float3 g = make_float3(0, 0, 0);
    float is_free = 0.0f;
    if (i < d.N) {
        uint32_t gi = env * d.N + i;
        float4 g4 = b.grad[gi];
        if (g4.w < 0.5f) { g = make_float3(g4.x, g4.y, g4.z); is_free = 1.0f; }
        b.raw_grad[gi] = make_float4(g.x, g.y, g.z, g4.w);
    }
    float wp = warp_max(fmaxf(fabsf(g.x), fmaxf(fabsf(g.y), fabsf(g.z))));
    float wf = warp_sum(is_free);
    if (lane == 0u) { s_peak[warp] = wp; s_free[warp] = wf; }
    __syncthreads();
    float bp = fmaxf(s_peak[0], s_peak[1]);
    float inv_p = bp > 0.0f ? (1.0f / bp) : 1.0f;
    float3 gs = g * inv_p;
    float wsq = warp_sum(dot3(gs, gs));
    if (lane == 0u) s_sq[warp] = wsq;
    __syncthreads();
    if (tid == 0u) b.reduce_stats[env * d.rp + blockIdx.x] = make_float4(bp, s_sq[0] + s_sq[1], s_free[0] + s_free[1], 0);
}

__global__ void kb_nedo_encode(BatchedSimDesc d, BatchedBuffers b) {
    __shared__ __half s_w[1536];
    __shared__ float s_rms;
    uint32_t env = blockIdx.y, tid = threadIdx.x, i = blockIdx.x * WG_SIZE + tid;
    if (env >= d.B) return;
    for (uint32_t idx = tid; idx < 1536u; idx += WG_SIZE) s_w[idx] = b.weights[idx];
    if (tid == 0u) {
        const float4* rs = b.reduce_stats + env * d.rp;
        float gp = 0.0f, tf = 0.0f;
        for (uint32_t p = 0; p < d.rp; ++p) { gp = fmaxf(gp, rs[p].x); tf += rs[p].z; }
        float inv_gp = gp > 0.0f ? (1.0f / gp) : 1.0f;
        float sq = 0.0f;
        for (uint32_t p = 0; p < d.rp; ++p) { float r = rs[p].x * inv_gp; sq += rs[p].y * (r * r); }
        s_rms = fmaxf(gp * sqrtf(fmaxf(sq / fmaxf(3.0f * tf, 1.0f), TINY_F32)), TINY_F32);
    }
    __syncthreads();
    if (i >= d.N) return;

    uint32_t gi = env * d.N + i;
    float inv_rms = 1.0f / s_rms;
    float4 rg = b.raw_grad[gi];
    bool is_free = rg.w < 0.5f;
    float4 lg = is_free ? b.last_grad[gi] : make_float4(0, 0, 0, 0);
    float4 lu = is_free ? b.last_update[gi] : make_float4(0, 0, 0, 0);
    float4 ls = b.log_scale[env * 2u];
    float isx = 1.0f / fmaxf(expf(ls.x), TINY_F32), isy = 1.0f / fmaxf(expf(ls.y), TINY_F32), isz = 1.0f / fmaxf(expf(ls.z), TINY_F32);

    float f[9] = {
        soft_clip(rg.x * inv_rms), soft_clip(rg.y * inv_rms), soft_clip(rg.z * inv_rms),
        soft_clip(lg.x * inv_rms), soft_clip(lg.y * inv_rms), soft_clip(lg.z * inv_rms),
        soft_clip(lu.x * isx), soft_clip(lu.y * isy), soft_clip(lu.z * isz)
    };
    float h1[32], h0[32], mean = 0.0f;
    for (uint32_t o = 0; o < W; ++o) {
        float acc = __half2float(s_w[OFF_B1 + o]);
        #pragma unroll
        for (uint32_t k = 0; k < 9u; ++k) acc = fmaf(f[k], __half2float(s_w[OFF_W1 + k * W + o]), acc);
        h1[o] = silu(acc);
    }
    for (uint32_t o = 0; o < W; ++o) {
        float acc = __half2float(s_w[OFF_B2 + o]);
        for (uint32_t k = 0; k < W; ++k) acc = fmaf(h1[k], __half2float(s_w[OFF_W2 + k * W + o]), acc);
        h0[o] = acc; mean += acc;
    }
    mean *= (1.0f / 32.0f);
    float vs = 0.0f;
    for (uint32_t o = 0; o < W; ++o) { float diff = h0[o] - mean; vs = fmaf(diff, diff, vs); }
    float istd = rsqrtf(vs * (1.0f / 32.0f) + NORM_EPS);

    uint32_t base = gi * W;
    for (uint32_t o = 0; o < W; ++o) {
        b.h0[base + o] = h0[o];
        b.v_buf[base + o] = fmaf((h0[o] - mean) * istd, __half2float(s_w[OFF_GAMMA1 + o]), __half2float(s_w[OFF_BETA1 + o]));
    }
}

__global__ void kb_nedo_restrict1(BatchedSimDesc d, BatchedBuffers b) {
    uint32_t env = blockIdx.y, i = blockIdx.x * WG_SIZE + threadIdx.x;
    if (env >= d.B || i >= d.N) return;
    uint32_t vb = (env * d.N + i) * W, cb = (env * d.C1 + b.cluster_id[i]) * W;
    for (uint32_t o = 0; o < W; ++o) atomicAdd(&b.coarse_acc[cb + o], __float2int_rn(b.v_buf[vb + o] * POOL_SCALE));
}

__global__ void kb_nedo_coarse1(BatchedSimDesc d, BatchedBuffers b) {
    __shared__ __half s_w[1056];
    uint32_t env = blockIdx.y, c = blockIdx.x * WG_SIZE + threadIdx.x;
    if (env >= d.B) return;
    for (uint32_t idx = threadIdx.x; idx < 1056u; idx += WG_SIZE) s_w[idx] = b.weights[OFF_WC1_W + idx];
    __syncthreads();
    if (c >= d.C1) return;

    const int32_t* cacc = b.coarse_acc + env * d.C1 * W;
    uint32_t st = b.coarse_row[c], en = b.coarse_row[c + 1u];
    float inv_d = 1.0f / float(max(en - st, 1u));
    float cm[32] = {};
    for (uint32_t e = st; e < en; ++e) {
        uint32_t nb = b.coarse_nbr[e];
        float sc = b.cluster_inv[nb] / POOL_SCALE;
        for (uint32_t o = 0; o < W; ++o) cm[o] += float(cacc[nb * W + o]) * sc;
    }
    for (uint32_t o = 0; o < W; ++o) cm[o] *= inv_d;
    uint32_t ob = (env * d.C1 + c) * W;
    uint32_t sb = d.use_level2 ? ((env * d.C2 + b.super_id[c]) * W) : 0u;
    for (uint32_t o = 0; o < W; ++o) {
        float acc = __half2float(s_w[1024u + o]);
        for (uint32_t k = 0; k < W; ++k) acc = fmaf(cm[k], __half2float(s_w[k * W + o]), acc);
        float val = silu(acc);
        b.coarse_h[ob + o] = val;
        // Fused Level-2 restriction directly inside coarse1 (zero extra pass!)
        if (d.use_level2) atomicAdd(&b.super_acc[sb + o], __float2int_rn(val * POOL_SCALE));
    }
}

__global__ void kb_nedo_super1(BatchedSimDesc d, BatchedBuffers b) {
    __shared__ __half s_w[1056];
    uint32_t env = blockIdx.y, s = blockIdx.x * WG_SIZE + threadIdx.x;
    if (env >= d.B) return;
    for (uint32_t idx = threadIdx.x; idx < 1056u; idx += WG_SIZE) s_w[idx] = b.weights[OFF_WS1_W + idx];
    __syncthreads();
    if (s >= d.C2) return;

    const int32_t* sacc = b.super_acc + env * d.C2 * W;
    uint32_t st = b.super_row[s], en = b.super_row[s + 1u];
    float inv_d = 1.0f / float(max(en - st, 1u));
    float sm[32] = {};
    for (uint32_t e = st; e < en; ++e) {
        uint32_t nb = b.super_nbr[e];
        float sc = b.super_inv[nb] / POOL_SCALE;
        for (uint32_t o = 0; o < W; ++o) sm[o] += float(sacc[nb * W + o]) * sc;
    }
    for (uint32_t o = 0; o < W; ++o) sm[o] *= inv_d;
    uint32_t ob = (env * d.C2 + s) * W;
    for (uint32_t o = 0; o < W; ++o) {
        float acc = __half2float(s_w[1024u + o]);
        for (uint32_t k = 0; k < W; ++k) acc = fmaf(sm[k], __half2float(s_w[k * W + o]), acc);
        b.super_h[ob + o] = silu(acc);
    }
}

__global__ void kb_nedo_super2(BatchedSimDesc d, BatchedBuffers b) {
    __shared__ __half s_w[1056];
    uint32_t env = blockIdx.y, s = blockIdx.x * WG_SIZE + threadIdx.x;
    if (env >= d.B) return;
    for (uint32_t idx = threadIdx.x; idx < 1056u; idx += WG_SIZE) s_w[idx] = b.weights[OFF_WS2_W + idx];
    __syncthreads();
    if (s >= d.C2) return;

    const float* sh = b.super_h + env * d.C2 * W;
    uint32_t st = b.super_row[s], en = b.super_row[s + 1u];
    float inv_d = 1.0f / float(max(en - st, 1u));
    float sm[32] = {};
    for (uint32_t e = st; e < en; ++e) {
        uint32_t nbb = b.super_nbr[e] * W;
        for (uint32_t o = 0; o < W; ++o) sm[o] += sh[nbb + o];
    }
    for (uint32_t o = 0; o < W; ++o) sm[o] *= inv_d;
    uint32_t ob = (env * d.C2 + s) * W;
    for (uint32_t o = 0; o < W; ++o) {
        float acc = __half2float(s_w[1024u + o]);
        for (uint32_t k = 0; k < W; ++k) acc = fmaf(sm[k], __half2float(s_w[k * W + o]), acc);
        b.super_out[ob + o] = acc;
    }
}

__global__ void kb_nedo_coarse2(BatchedSimDesc d, BatchedBuffers b) {
    __shared__ __half s_w[1056];
    uint32_t env = blockIdx.y, c = blockIdx.x * WG_SIZE + threadIdx.x;
    if (env >= d.B) return;
    for (uint32_t idx = threadIdx.x; idx < 1056u; idx += WG_SIZE) s_w[idx] = b.weights[OFF_WC2_W + idx];
    __syncthreads();
    if (c >= d.C1) return;

    const float* ch = b.coarse_h + env * d.C1 * W;
    const float* sout = b.super_out + env * d.C2 * W;
    uint32_t st = b.coarse_row[c], en = b.coarse_row[c + 1u];
    float inv_d = 1.0f / float(max(en - st, 1u));
    float cm[32] = {};
    for (uint32_t e = st; e < en; ++e) {
        uint32_t nb = b.coarse_nbr[e];
        uint32_t nbb = nb * W;
        uint32_t sb = d.use_level2 ? (b.super_id[nb] * W) : 0u;
        for (uint32_t o = 0; o < W; ++o) {
            float v = ch[nbb + o];
            if (d.use_level2) v += sout[sb + o];
            cm[o] += v;
        }
    }
    for (uint32_t o = 0; o < W; ++o) cm[o] *= inv_d;
    uint32_t ob = (env * d.C1 + c) * W;
    for (uint32_t o = 0; o < W; ++o) {
        float acc = __half2float(s_w[1024u + o]);
        for (uint32_t k = 0; k < W; ++k) acc = fmaf(cm[k], __half2float(s_w[k * W + o]), acc);
        b.coarse_out[ob + o] = acc;
    }
}

// Stage 3: Batched FP16 Tensor Core `wmma` Update (fuses Level-1 Prolongation!)
__global__ void __launch_bounds__(128, 2) kb_nedo_update_wmma(BatchedSimDesc d, BatchedBuffers b) {
    __shared__ alignas(16) __half s_w[6440];        // 12,880 B
    __shared__ alignas(16) __half s_in[4][16 * 64]; //  8,192 B
    __shared__ alignas(16) float s_out[4][16 * 64]; // 16,384 B
    __shared__ alignas(16) float s_res[4][16 * 32]; //  8,192 B

    uint32_t env = blockIdx.y;
    if (env >= d.B) return;
    uint32_t tid = threadIdx.x;
    for (uint32_t idx = tid; idx < S3_COUNT; idx += 128u) s_w[idx] = b.weights[S3_BASE + idx];
    __syncthreads();

    uint32_t warp = tid >> 5u, lane = tid & 31u;
    uint32_t v_loc = lane >> 1u, half_ch = lane & 1u, ch0 = half_ch * 16u;
    uint32_t v_local = blockIdx.x * 64u + warp * 16u + v_loc;
    bool valid = v_local < d.N;

    const float* v_env = b.v_buf + env * d.N * W;
    const float* h0_env = b.h0 + env * d.N * W;
    const float* cout_env = b.coarse_out + env * d.C1 * W;
    float4* dir_env = b.dir + env * d.N;
    int32_t* pacc_env = b.pool_acc + env * W;

    float m16[16] = {};
    if (valid) {
        uint32_t st = b.csr_row[v_local], en = b.csr_row[v_local + 1u];
        float inv_d = 1.0f / float(max(en - st, 1u));
        for (uint32_t e = st; e < en; ++e) {
            uint32_t nb = b.csr_nbr[e] * W + ch0;
            #pragma unroll
            for (uint32_t j = 0; j < 16u; ++j) m16[j] += v_env[nb + j];
        }
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) s_in[warp][v_loc * 32u + ch0 + j] = __float2half(m16[j] * inv_d);
    } else {
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) s_in[warp][v_loc * 32u + ch0 + j] = __float2half(0.0f);
    }
    __syncwarp();

    // MMA #1: m * PROJ_W
    #pragma unroll
    for (uint32_t nb = 0; nb < 2u; ++nb) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (uint32_t kb = 0; kb < 32u; kb += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf;
            wmma::load_matrix_sync(af, &s_in[warp][kb], 32);
            wmma::load_matrix_sync(bf, &s_w[OFF_PROJ_W + kb * 32u + nb * 16u], 32);
            wmma::mma_sync(acc, af, bf, acc);
        }
        wmma::store_matrix_sync(&s_out[warp][nb * 16u], acc, 32, wmma::mem_row_major);
    }
    __syncwarp();

    // Residual r = h0 + coarse_out[cid] + proj_b + m*proj_w (fused prolong1!) + LayerNorm
    float r16[16], rsum = 0.0f;
    uint32_t vb = valid ? (v_local * W + ch0) : 0u;
    uint32_t cb = valid ? (b.cluster_id[v_local] * W + ch0) : 0u;
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
        float h0v = valid ? (h0_env[vb + j] + cout_env[cb + j]) : 0.0f;
        float val = h0v + __half2float(s_w[OFF_PROJ_B + ch0 + j]) + s_out[warp][v_loc * 32u + ch0 + j];
        r16[j] = val; s_res[warp][v_loc * 32u + ch0 + j] = val; rsum += val;
    }
    rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
    float r_mean = rsum * (1.0f / 32.0f), rvar = 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) { float diff = r16[j] - r_mean; rvar = fmaf(diff, diff, rvar); }
    rvar += __shfl_xor_sync(0xffffffffu, rvar, 1);
    float r_istd = rsqrtf(rvar * (1.0f / 32.0f) + NORM_EPS);
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) s_in[warp][v_loc * 32u + ch0 + j] = __float2half((r16[j] - r_mean) * r_istd);
    __syncwarp();

    // MMA #2: r_ln * W3
    #pragma unroll
    for (uint32_t nb = 0; nb < 4u; ++nb) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (uint32_t kb = 0; kb < 32u; kb += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf;
            wmma::load_matrix_sync(af, &s_in[warp][kb], 32);
            wmma::load_matrix_sync(bf, &s_w[OFF_W3 + kb * 64u + nb * 16u], 64);
            wmma::mma_sync(acc, af, bf, acc);
        }
        wmma::store_matrix_sync(&s_out[warp][nb * 16u], acc, 64, wmma::mem_row_major);
    }
    __syncwarp();

    uint32_t ch32 = half_ch * 32u;
    for (uint32_t j = 0; j < 32u; ++j) {
        float z = s_out[warp][v_loc * 64u + ch32 + j] + __half2float(s_w[OFF_B3 + ch32 + j]);
        s_in[warp][v_loc * 64u + ch32 + j] = __float2half(gelu_exact(z));
    }
    __syncwarp();

    // MMA #3: mid * W4
    #pragma unroll
    for (uint32_t nb = 0; nb < 2u; ++nb) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (uint32_t kb = 0; kb < 64u; kb += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf;
            wmma::load_matrix_sync(af, &s_in[warp][kb], 64);
            wmma::load_matrix_sync(bf, &s_w[OFF_W4 + kb * 32u + nb * 16u], 32);
            wmma::mma_sync(acc, af, bf, acc);
        }
        wmma::store_matrix_sync(&s_out[warp][nb * 16u], acc, 32, wmma::mem_row_major);
    }
    __syncwarp();

    float ho16[16], hsum = 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
        float val = s_res[warp][v_loc * 32u + ch0 + j] + __half2float(s_w[OFF_B4 + ch0 + j]) + s_out[warp][v_loc * 32u + ch0 + j];
        ho16[j] = val; hsum += val;
    }
    hsum += __shfl_xor_sync(0xffffffffu, hsum, 1);
    float h_mean = hsum * (1.0f / 32.0f), hvar = 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) { float diff = ho16[j] - h_mean; hvar = fmaf(diff, diff, hvar); }
    hvar += __shfl_xor_sync(0xffffffffu, hvar, 1);
    float h_istd = rsqrtf(hvar * (1.0f / 32.0f) + NORM_EPS);

    float hln16[16];
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
        float v = valid ? ((ho16[j] - h_mean) * h_istd) : 0.0f;
        hln16[j] = v; s_in[warp][v_loc * 32u + ch0 + j] = __float2half(v);
    }
    __syncwarp();

    // MMA #4: h_ln * D1_W
    #pragma unroll
    for (uint32_t nb = 0; nb < 2u; ++nb) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (uint32_t kb = 0; kb < 32u; kb += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf;
            wmma::load_matrix_sync(af, &s_in[warp][kb], 32);
            wmma::load_matrix_sync(bf, &s_w[OFF_D1_W + kb * 32u + nb * 16u], 32);
            wmma::mma_sync(acc, af, bf, acc);
        }
        wmma::store_matrix_sync(&s_out[warp][nb * 16u], acc, 32, wmma::mem_row_major);
    }
    __syncwarp();

    float3 d3 = make_float3(0, 0, 0);
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
        float dhv = silu(s_out[warp][v_loc * 32u + ch0 + j] + __half2float(s_w[OFF_D1_B + ch0 + j]));
        uint32_t row = OFF_D2_W + (ch0 + j) * 4u;
        d3.x = fmaf(dhv, __half2float(s_w[row]), d3.x);
        d3.y = fmaf(dhv, __half2float(s_w[row + 1u]), d3.y);
        d3.z = fmaf(dhv, __half2float(s_w[row + 2u]), d3.z);
    }
    d3.x += __shfl_xor_sync(0xffffffffu, d3.x, 1);
    d3.y += __shfl_xor_sync(0xffffffffu, d3.y, 1);
    d3.z += __shfl_xor_sync(0xffffffffu, d3.z, 1);
    if (half_ch == 0u && valid) {
        d3.x += __half2float(s_w[OFF_D2_B]); d3.y += __half2float(s_w[OFF_D2_B + 1u]); d3.z += __half2float(s_w[OFF_D2_B + 2u]);
        dir_env[v_local] = make_float4(safe_tanh(d3.x), safe_tanh(d3.y), safe_tanh(d3.z), 1.0f);
    }
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
        float s = hln16[j];
        s += __shfl_xor_sync(0xffffffffu, s, 2); s += __shfl_xor_sync(0xffffffffu, s, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 8); s += __shfl_xor_sync(0xffffffffu, s, 16);
        if (v_loc == 0u) atomicAdd(&pacc_env[ch0 + j], __float2int_rn(s * POOL_SCALE));
    }
}

__global__ void kb_nedo_finish_and_accept(BatchedSimDesc d, BatchedBuffers b) {
    __shared__ float3 s_next_scale;
    uint32_t env = blockIdx.y, tid = threadIdx.x, i = blockIdx.x * WG_SIZE + tid;
    if (env >= d.B) return;

    if (tid == 0u) {
        const int32_t* pacc = b.pool_acc + env * W;
        float inv_n = 1.0f / (POOL_SCALE * float(max(d.N, 1u)));
        float pooled[32], sh[32];
        for (uint32_t c = 0; c < W; ++c) pooled[c] = float(pacc[c]) * inv_n;
        for (uint32_t o = 0; o < W; ++o) {
            float acc = __half2float(b.weights[OFF_S1_B + o]);
            for (uint32_t k = 0; k < W; ++k) acc = fmaf(pooled[k], __half2float(b.weights[OFF_S1_W + k * W + o]), acc);
            sh[o] = silu(acc);
        }
        float3 z = make_float3(__half2float(b.weights[OFF_S2_B]), __half2float(b.weights[OFF_S2_B + 1]), __half2float(b.weights[OFF_S2_B + 2]));
        for (uint32_t k = 0; k < W; ++k) {
            uint32_t row = OFF_S2_W + k * 4u;
            z.x = fmaf(sh[k], __half2float(b.weights[row]), z.x);
            z.y = fmaf(sh[k], __half2float(b.weights[row + 1]), z.y);
            z.z = fmaf(sh[k], __half2float(b.weights[row + 2]), z.z);
        }
        float3 ctrl = make_float3(2.0f * safe_tanh(z.x * 0.5f) - 1.0f,
                                  2.0f * safe_tanh(z.y * 0.5f) - 1.0f,
                                  2.0f * safe_tanh(z.z * 0.5f) - 1.0f);
        float4 ls0 = b.log_scale[env * 2u];
        float3 nls = make_float3(
            fminf(fmaxf(ls0.x + ctrl.x, MIN_LOG_SCALE), MAX_LOG_SCALE),
            fminf(fmaxf(ls0.y + ctrl.y, MIN_LOG_SCALE), MAX_LOG_SCALE),
            fminf(fmaxf(ls0.z + ctrl.z, MIN_LOG_SCALE), MAX_LOG_SCALE)
        );
        if (blockIdx.x == 0u) b.log_scale[env * 2u + 1u] = make_float4(nls.x, nls.y, nls.z, 0.0f);
        s_next_scale = make_float3(expf(nls.x), expf(nls.y), expf(nls.z));
    }
    __syncthreads();
    if (i >= d.N) return;

    uint32_t gi = env * d.N + i;
    float4 rg = b.raw_grad[gi];
    bool is_free = rg.w < 0.5f;
    float4 cur4 = b.candidate[gi];
    float3 cur = make_float3(cur4.x, cur4.y, cur4.z);
    float3 prop = cur;
    if (is_free) {
        float4 dir4 = b.dir[gi];
        float3 upd = make_float3(s_next_scale.x * dir4.x, s_next_scale.y * dir4.y, s_next_scale.z * dir4.z);
        float4 p04 = b.pos_curr[gi];
        float3 p0 = make_float3(p04.x, p04.y, p04.z);
        float3 off = cur - p0, noff = off + upd;
        float nl = len3(noff);
        if (nl > d.safe_r && d.safe_r > 0.0f) upd = noff * (d.safe_r / nl) - off;
        prop = cur + upd;
        prop.y = fmaxf(prop.y, d.floor_y);
    }
    b.candidate[gi] = make_float4(prop.x, prop.y, prop.z, cur4.w);
    b.last_grad[gi] = rg;
    float3 act = prop - cur;
    b.last_update[gi] = make_float4(act.x, act.y, act.z, 0.0f);
}

__global__ void kb_commit_scale(uint32_t B, float4* log_scale) {
    uint32_t env = blockIdx.x * blockDim.x + threadIdx.x;
    if (env < B) log_scale[env * 2u] = log_scale[env * 2u + 1u];
}

__global__ void kb_finish_and_reward(BatchedSimDesc d, BatchedBuffers b) {
    uint32_t env = blockIdx.y, i = blockIdx.x * WG_SIZE + threadIdx.x;
    if (env >= d.B || i >= d.N) return;
    uint32_t gi = env * d.N + i;
    float4 p = b.pos_curr[gi], nxt = b.candidate[gi];
    float inv_dt = 1.0f / d.dt;
    b.pos_curr[gi] = make_float4(nxt.x, nxt.y, nxt.z, p.w);
    b.vel_curr[gi] = make_float4((nxt.x - p.x) * inv_dt, (nxt.y - p.y) * inv_dt, (nxt.z - p.z) * inv_dt, b.vel_curr[gi].w);

    // Dense cloth-folding RL reward: negative distance from dragged corners to target opposite corners!
    if (i == 0u) {
        float4 g0 = b.candidate[env * d.N + d.grip_v0];
        float4 g1 = b.candidate[env * d.N + d.grip_v1];
        float4 t0 = b.candidate[env * d.N + d.target_v0];
        float4 t1 = b.candidate[env * d.N + d.target_v1];
        float d0 = len3(make_float3(g0.x - t0.x, g0.y - t0.y, g0.z - t0.z));
        float d1 = len3(make_float3(g1.x - t1.x, g1.y - t1.y, g1.z - t1.z));
        b.rewards[env] = -0.5f * (d0 + d1);
    }
}

// ============================================================================
// HOST LAUNCHERS (Graph-Capturable!)
// ============================================================================
extern "C" void tinynedo_batched_reset(const BatchedSimDesc& d, const BatchedBuffers& b, const uint8_t* mask, cudaStream_t stream) {
    dim3 gV((d.N + 63u) / 64u, d.B);
    kb_reset_envs<<<gV, 64, 0, stream>>>(d, b, mask);
}

extern "C" void tinynedo_batched_step_launch(const BatchedSimDesc& d, const BatchedBuffers& b, cudaStream_t stream) {
    uint32_t wgB = (d.B + 63u) / 64u;
    dim3 gV((d.N + 63u) / 64u, d.B);
    dim3 gEl((max(d.F, d.H) + 63u) / 64u, d.B);
    dim3 gC1((d.C1 + 63u) / 64u, d.B);
    dim3 gC2((max(d.C2, 1u) + 63u) / 64u, d.B);

    kb_apply_actions<<<wgB, 64, 0, stream>>>(d, b);

    for (uint32_t sub = 0; sub < d.substeps; ++sub) {
        kb_prepare_step<<<gV, 64, 0, stream>>>(d, b);
        for (uint32_t it = 0; it < d.iterations; ++it) {
            kb_vertex_grad<<<gV, 64, 0, stream>>>(d, b);
            kb_elastic_grad<<<gEl, 64, 0, stream>>>(d, b);
            kb_grad_resolve<<<gV, 64, 0, stream>>>(d, b);

            kb_nedo_reduce<<<gV, 64, 0, stream>>>(d, b);
            kb_nedo_encode<<<gV, 64, 0, stream>>>(d, b);
            kb_nedo_restrict1<<<gV, 64, 0, stream>>>(d, b);
            kb_nedo_coarse1<<<gC1, 64, 0, stream>>>(d, b);
            if (d.use_level2 && d.C2 > 0u) {
                kb_nedo_super1<<<gC2, 64, 0, stream>>>(d, b);
                kb_nedo_super2<<<gC2, 64, 0, stream>>>(d, b);
            }
            kb_nedo_coarse2<<<gC1, 64, 0, stream>>>(d, b);
            kb_nedo_update_wmma<<<gV, 128, 0, stream>>>(d, b);
            kb_nedo_finish_and_accept<<<gV, 64, 0, stream>>>(d, b);
            kb_commit_scale<<<wgB, 64, 0, stream>>>(d.B, b.log_scale);
        }
        kb_finish_and_reward<<<gV, 64, 0, stream>>>(d, b);
    }
}
