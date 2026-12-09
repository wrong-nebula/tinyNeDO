// ============================================================================
// Tiny-NeDO v2/v3 — Native NVIDIA CUDA FP16 Tensor Core (`wmma`) + CUDA Graphs
// ============================================================================
// - v3 (13,384 weights) adds the level-2 super-cluster V-cycle between the two
//   coarse hops, as in the WGSL (`tiny_nedo_v3_super.wgsl`) and Metal backends.
// - Entire Stage-1 (3.0 KB) and Stage-3 (12.8 KB) `half` weights resident in SM
//   shared memory (`__shared__ __half`), ALL activations & accumulators in FP32.
// - `nedo_update_wmma`: 4 warps/block (128 threads) = 64 vertices/block,
//   16 vertices/warp using hardware FP16->FP32 Tensor Core `wmma::mma_sync`
//   (16x16x16 tiles — exact match for W=32, HIDDEN=64 with zero padding waste!).
// - Full physics kernels: Anisotropic Stable Neo-Hookean cloth + dihedral hinges
//   + wind/aerodynamics + 3D Stable Neo-Hookean tets + Sphere/Floor/32-Capsule
//   SDF (constant cache) + kinematic moving bone pins + Planar-DAT clamping.
// ============================================================================
#include "tiny_nedo_cuda.h"
#include "grad_fixed.cuh"

#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <mma.h>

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
static constexpr uint32_t OFF_WS1_W  = 11272u; // v3 only: level-2 hop 1 (32x32 + 32)
static constexpr uint32_t OFF_WS2_W  = 12328u; // v3 only: level-2 hop 2 (32x32 + 32)

__constant__ TinyNedoCudaCapsule c_capsules[32];
__constant__ uint32_t c_num_capsules;

void tinynedo_cuda_upload_capsules(const TinyNedoCudaCapsule* caps, uint32_t count, cudaStream_t stream) {
    uint32_t n = count > 32u ? 32u : count;
    cudaMemcpyToSymbolAsync(c_num_capsules, &n, sizeof(uint32_t), 0, cudaMemcpyHostToDevice, stream);
    if (n > 0) {
        cudaMemcpyToSymbolAsync(c_capsules, caps, n * sizeof(TinyNedoCudaCapsule), 0, cudaMemcpyHostToDevice, stream);
    }
}

__device__ __forceinline__ float3 operator+(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ float3 operator-(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ float3 operator-(float3 a) { return make_float3(-a.x, -a.y, -a.z); }
__device__ __forceinline__ float3 operator*(float s, float3 a) { return make_float3(s * a.x, s * a.y, s * a.z); }
__device__ __forceinline__ float3 operator*(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ float3& operator+=(float3& a, float3 b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
__device__ __forceinline__ float3& operator-=(float3& a, float3 b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; return a; }
__device__ __forceinline__ float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float len3(float3 a) { return sqrtf(dot3(a, a)); }
__device__ __forceinline__ float3 cross3(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

__device__ __forceinline__ float safe_tanh(float x) { return tanhf(fminf(fmaxf(x, -15.0f), 15.0f)); }
__device__ __forceinline__ float soft_clip(float x) { return 10.0f * safe_tanh(x * 0.1f); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-fminf(fmaxf(x, -20.0f), 20.0f))); }
__device__ __forceinline__ float gelu_exact(float x) { return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f)); }

// Scatters g into vertex v_idx's fixed-point accumulator (grad_fixed.cuh): the sum does not
// depend on the order in which threads arrive.
__device__ __forceinline__ void add_grad3(unsigned long long* grad_acc, uint32_t v_idx, float3 g) {
    grad_fix_add3(grad_acc, v_idx, g);
}

__device__ __forceinline__ float3 eval_contact_and_friction(
    float gap, float3 normal, float3 rel_disp,
    float radius, float stiffness, float mu_f, float eps
) {
    float pen = fmaxf(radius - gap, 0.0f);
    if (pen <= 0.0f) return make_float3(0.0f, 0.0f, 0.0f);
    float load = 3.0f * stiffness * pen * pen;
    float3 g = (-load) * normal;
    float3 u_t = rel_disp - dot3(rel_disp, normal) * normal;
    float s = len3(u_t);
    if (s > 1.0e-8f && mu_f > 0.0f) {
        float dpsi = (s < eps) ? ((2.0f * s) / eps - (s * s) / (eps * eps)) : 1.0f;
        g += (mu_f * load * dpsi / s) * u_t;
    }
    return g;
}

__device__ __forceinline__ float4 eval_capsule_sdf(float3 p, float3 a, float3 b, float r) {
    float3 ab = b - a;
    float ab2 = dot3(ab, ab);
    float t = (ab2 > 1.0e-10f) ? fminf(fmaxf(dot3(p - a, ab) / ab2, 0.0f), 1.0f) : 0.0f;
    float3 q = a + t * ab;
    float3 rel = p - q;
    float d = fmaxf(len3(rel), 1.0e-6f);
    return make_float4(rel.x / d, rel.y / d, rel.z / d, d - r);
}

struct CudaSimArgs {
    uint32_t num_verts, num_faces, num_hinges, num_tets;
    float dt, gravity, damping, mu, bulk, stretch_slope;
    float contact_r, contact_k, sdf_k, friction, query_radius, floor_y;
    float warp_scale, weft_scale, wind_drag, wind_lift;
    float3 wind, sphere_pos, sphere_vel;
    float sphere_r;
    uint32_t use_pin_targets;
};

// ============================================================================
// PHYSICS KERNELS
// ============================================================================
__global__ void k_prepare_step(
    CudaSimArgs s,
    const float4* pos_curr, const float4* vel_curr,
    float4* inertial, float4* candidate, float4* pred_disp,
    const float4* pin_targets
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.num_verts) return;
    float4 p4 = pos_curr[i];
    float4 v4 = vel_curr[i];
    float3 p = make_float3(p4.x, p4.y, p4.z);
    float3 v = make_float3(v4.x, v4.y, v4.z);
    bool pinned = v4.w > 0.5f;
    float damp = expf(-s.damping * s.dt);
    float3 y = p + (s.dt * damp) * v;

    if (pinned) {
        float3 target = p;
        if (s.use_pin_targets && pin_targets) {
            float4 pt = pin_targets[i];
            if (pt.w > 0.5f) target = make_float3(pt.x, pt.y, pt.z);
        }
        inertial[i] = make_float4(target.x, target.y, target.z, p4.w);
        candidate[i] = make_float4(p.x, p.y, p.z, v4.w);
        float3 d = target - p;
        pred_disp[i] = make_float4(d.x, d.y, d.z, 1.0f);
        return;
    }

    inertial[i] = make_float4(y.x, y.y, y.z, p4.w);
    float3 pred = y;
    pred.y -= s.gravity * s.dt * s.dt;
    pred.y = fmaxf(pred.y, s.floor_y);
    if (s.sphere_r > 0.0f) {
        float3 rel = pred - s.sphere_pos;
        float d = fmaxf(len3(rel), 1.0e-6f);
        if (d < s.sphere_r) pred = s.sphere_pos + rel * (s.sphere_r / d);
    }
    uint32_t nc = c_num_capsules;
    for (uint32_t ci = 0; ci < nc; ++ci) {
        TinyNedoCudaCapsule cap = c_capsules[ci];
        if (cap.radius > 0.0f) {
            float4 cs = eval_capsule_sdf(pred, make_float3(cap.ax, cap.ay, cap.az),
                                         make_float3(cap.bx, cap.by, cap.bz), cap.radius);
            if (cs.w < 0.0f) pred -= cs.w * make_float3(cs.x, cs.y, cs.z);
        }
    }
    candidate[i] = make_float4(p.x, p.y, p.z, v4.w);
    float3 d = pred - p;
    pred_disp[i] = make_float4(d.x, d.y, d.z, 0.0f);
}

__global__ void k_vertex_grad_sdf(
    CudaSimArgs s,
    const float4* pos_curr, const float4* vel_curr,
    const float4* inertial, const float4* candidate,
    float4* grad, unsigned long long* grad_acc
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.num_verts) return;
    float4 c4 = candidate[i];
    float4 p4 = pos_curr[i];
    float4 y4 = inertial[i];
    float pinned_f = vel_curr[i].w;
    float3 x = make_float3(c4.x, c4.y, c4.z);
    float3 xp = make_float3(p4.x, p4.y, p4.z);
    float3 y = make_float3(y4.x, y4.y, y4.z);
    float mass = p4.w;

    float3 g = (mass / (s.dt * s.dt)) * (x - y);
    g.y += s.gravity * mass;
    float eps = fmaxf(0.01f * s.dt, 1.0e-6f);

    g += eval_contact_and_friction(x.y - s.floor_y, make_float3(0, 1, 0), x - xp,
                                   s.contact_r, s.sdf_k, s.friction, eps);
    if (s.sphere_r > 0.0f) {
        float3 rel = x - s.sphere_pos;
        float d = fmaxf(len3(rel), 1.0e-6f);
        float3 n = rel * (1.0f / d);
        g += eval_contact_and_friction(d - s.sphere_r, n, (x - xp) - s.dt * s.sphere_vel,
                                       s.contact_r, s.sdf_k, s.friction, eps);
    }
    uint32_t nc = c_num_capsules;
    for (uint32_t ci = 0; ci < nc; ++ci) {
        TinyNedoCudaCapsule cap = c_capsules[ci];
        if (cap.radius > 0.0f) {
            float4 cs = eval_capsule_sdf(x, make_float3(cap.ax, cap.ay, cap.az),
                                         make_float3(cap.bx, cap.by, cap.bz), cap.radius);
            if (cs.w < s.contact_r) {
                float3 cv = make_float3(cap.vx, cap.vy, cap.vz);
                g += eval_contact_and_friction(cs.w, make_float3(cs.x, cs.y, cs.z),
                                               (x - xp) - s.dt * cv, s.contact_r, s.sdf_k, s.friction, eps);
            }
        }
    }
    grad[i] = make_float4(g.x, g.y, g.z, pinned_f);
    grad_fix_clear(grad_acc, i);
}

// Adds the scattered fixed-point sums to the vertex terms, after every scatter.
__global__ void k_grad_resolve(uint32_t num_verts, float4* grad, const unsigned long long* grad_acc) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_verts) return;
    grad[i] = grad_fix_resolve(grad[i], grad_acc, i);
}

__device__ __forceinline__ float3 normal_deriv(float3 n, float len, float3 g) {
    return (g - dot3(n, g) * n) * (1.0f / len);
}

__global__ void k_cloth_elastic_grad(
    CudaSimArgs s,
    const uint4* faces, const float4* face_dm, const float* face_area,
    const uint4* hinges, const float* hinge_w,
    const float4* vel_curr, const float4* candidate, unsigned long long* grad_acc
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < s.num_faces) {
        float area = face_area[idx];
        if (area > 0.0f) {
            uint4 f = faces[idx];
            float4 c0 = candidate[f.x], c1 = candidate[f.y], c2 = candidate[f.z];
            float3 x0 = make_float3(c0.x, c0.y, c0.z);
            float3 a = make_float3(c1.x, c1.y, c1.z) - x0;
            float3 b = make_float3(c2.x, c2.y, c2.z) - x0;
            float4 dm = face_dm[idx];

            float3 f0 = dm.x * a + dm.y * b;
            float3 f1 = dm.z * a + dm.w * b;
            float3 cr = cross3(f0, f1);
            float det = dot3(cr, cr);
            float ratio = sqrtf(fmaxf(det, 1.0e-20f));

            float ws = s.warp_scale > 0.0f ? s.warp_scale : 1.0f;
            float wf = s.weft_scale > 0.0f ? s.weft_scale : 1.0f;
            float bs = fminf(ws, wf);
            float mu_e = s.mu * bs, bulk_e = s.bulk * bs;
            float deriv = (det < 1.0e-20f) ? (s.stretch_slope * bs) : ((bulk_e * (ratio - 1.0f) - mu_e) / (2.0f * ratio));
            float3 p0 = area * (mu_e * f0 + (2.0f * deriv) * cross3(f1, cr));
            float3 p1 = area * (mu_e * f1 + (2.0f * deriv) * cross3(cr, f0));

            float ku = s.mu * fmaxf(ws - bs, 0.0f);
            float kv = s.mu * fmaxf(wf - bs, 0.0f);
            if (ku > 0.0f) { float l0 = fmaxf(len3(f0), 1.0e-6f); p0 += (area * ku * (1.0f - 1.0f / l0)) * f0; }
            if (kv > 0.0f) { float l1 = fmaxf(len3(f1), 1.0e-6f); p1 += (area * kv * (1.0f - 1.0f / l1)) * f1; }

            float3 g1 = dm.x * p0 + dm.z * p1;
            float3 g2 = dm.y * p0 + dm.w * p1;

            float3 g_aero = make_float3(0, 0, 0);
            if (s.wind_drag > 0.0f) {
                float3 nr = cross3(a, b);
                float nl = len3(nr);
                if (nl > 1.0e-7f) {
                    float3 nh = nr * (1.0f / nl);
                    float ca = 0.5f * nl;
                    float4 v0 = vel_curr[f.x], v1 = vel_curr[f.y], v2 = vel_curr[f.z];
                    float3 vf = make_float3(v0.x + v1.x + v2.x, v0.y + v1.y + v2.y, v0.z + v1.z + v2.z) * (1.0f / 3.0f);
                    float3 vr = s.wind - vf;
                    float vm = len3(vr);
                    if (vm > 25.0f) vr = vr * (25.0f / vm);
                    float vn = dot3(vr, nh);
                    float3 vt = vr - vn * nh;
                    float3 fd = (s.wind_drag * ca * fabsf(vn) * vn) * nh;
                    float3 fl = (s.wind_lift * ca * fminf(vm, 25.0f)) * vt;
                    g_aero = (-1.0f / 3.0f) * (fd + fl);
                }
            }
            add_grad3(grad_acc, f.x, -g1 - g2 + g_aero);
            add_grad3(grad_acc, f.y, g1 + g_aero);
            add_grad3(grad_acc, f.z, g2 + g_aero);
        }
    }

    if (idx < s.num_hinges) {
        float hw = hinge_w[idx];
        if (hw > 0.0f) {
            uint4 h = hinges[idx];
            float4 c0 = candidate[h.x], c1 = candidate[h.y], c2 = candidate[h.z], c3 = candidate[h.w];
            float3 x0 = make_float3(c0.x, c0.y, c0.z), x1 = make_float3(c1.x, c1.y, c1.z);
            float3 x2 = make_float3(c2.x, c2.y, c2.z), x3 = make_float3(c3.x, c3.y, c3.z);
            float3 a = x2 - x0, b = x3 - x0, c = x3 - x1, d = x2 - x1;
            float3 first = cross3(a, b), second = cross3(c, d), edge = x3 - x2;
            float al = len3(first), bl = len3(second), el = len3(edge);
            if (al >= 1.0e-6f && bl >= 1.0e-6f && el >= 1.0e-6f) {
                float3 n1 = first * (1.0f / al), n2 = second * (1.0f / bl), t = edge * (1.0f / el);
                float3 cr = cross3(n1, n2);
                float ca = dot3(n1, n2), sa = dot3(t, cr);
                float angle = atan2f(sa, ca);
                float sc = hw * angle / fmaxf(ca * ca + sa * sa, 1.0e-12f);
                float dc = -sa * sc, ds = ca * sc;
                float3 g1 = normal_deriv(n1, al, dc * n2 + ds * cross3(n2, t));
                float3 g2 = normal_deriv(n2, bl, dc * n1 + ds * cross3(t, n1));
                float3 ge = normal_deriv(t, el, ds * cr);
                float3 ga = cross3(b, g1), gb = cross3(g1, a);
                float3 gc = cross3(d, g2), gd = cross3(g2, c);
                add_grad3(grad_acc, h.x, -ga - gb);
                add_grad3(grad_acc, h.y, -gc - gd);
                add_grad3(grad_acc, h.z, ga + gd - ge);
                add_grad3(grad_acc, h.w, gb + gc + ge);
            }
        }
    }
}

__global__ void k_tet_elastic_grad(
    uint32_t num_tets, const uint4* tets, const float4* tet_dm, const float4* tet_mat,
    const float4* candidate, unsigned long long* grad_acc
) {
    uint32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
    if (ti >= num_tets) return;
    uint4 t = tets[ti];
    float4 c0 = candidate[t.x], c1 = candidate[t.y], c2 = candidate[t.z], c3 = candidate[t.w];
    float3 x0 = make_float3(c0.x, c0.y, c0.z);
    float3 d1 = make_float3(c1.x, c1.y, c1.z) - x0;
    float3 d2 = make_float3(c2.x, c2.y, c2.z) - x0;
    float3 d3 = make_float3(c3.x, c3.y, c3.z) - x0;
    float4 r0 = tet_dm[ti * 3u + 0u], r1 = tet_dm[ti * 3u + 1u], r2 = tet_dm[ti * 3u + 2u];
    float3 f0 = r0.x * d1 + r1.x * d2 + r2.x * d3;
    float3 f1 = r0.y * d1 + r1.y * d2 + r2.y * d3;
    float3 f2 = r0.z * d1 + r1.z * d2 + r2.z * d3;
    float3 k0 = cross3(f1, f2), k1 = cross3(f2, f0), k2 = cross3(f0, f1);
    float J = dot3(f0, k0);
    float4 m = tet_mat[ti];
    float sj = m.z * (J - 1.0f - m.y / fmaxf(m.z, 1.0e-6f));
    float3 p0 = m.x * (m.y * f0 + sj * k0);
    float3 p1 = m.x * (m.y * f1 + sj * k1);
    float3 p2 = m.x * (m.y * f2 + sj * k2);
    float3 g1 = r0.x * p0 + r0.y * p1 + r0.z * p2;
    float3 g2 = r1.x * p0 + r1.y * p1 + r1.z * p2;
    float3 g3 = r2.x * p0 + r2.y * p1 + r2.z * p2;
    add_grad3(grad_acc, t.x, -g1 - g2 - g3);
    add_grad3(grad_acc, t.y, g1);
    add_grad3(grad_acc, t.z, g2);
    add_grad3(grad_acc, t.w, g3);
}

// ============================================================================
// TINY-NEDO V2 NEURAL OPTIMIZER KERNELS (Warp Shuffle + FP16 Tensor Core WMMA)
// ============================================================================
__device__ __forceinline__ float warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__global__ void k_nedo_reduce(
    uint32_t N, uint32_t reduce_parts, uint32_t C,
    const float4* grad_in, float4* raw_grad, float4* reduce_stats,
    int32_t* pool_acc, int32_t* coarse_acc
) {
    __shared__ float s_peak[2], s_free[2], s_sq[2];
    uint32_t i = blockIdx.x * WG_SIZE + threadIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5u, lane = tid & 31u;

    if (blockIdx.x == 0u && tid < W) pool_acc[tid] = 0;
    uint32_t c_tot = C * W;
    uint32_t stride = max(reduce_parts * WG_SIZE, WG_SIZE);
    for (uint32_t ci = i; ci < c_tot; ci += stride) coarse_acc[ci] = 0;

    float3 g = make_float3(0, 0, 0);
    float is_free = 0.0f;
    if (i < N) {
        float4 g4 = grad_in[i];
        if (g4.w < 0.5f) { g = make_float3(g4.x, g4.y, g4.z); is_free = 1.0f; }
        raw_grad[i] = make_float4(g.x, g.y, g.z, g4.w);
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

    if (tid == 0u) {
        reduce_stats[blockIdx.x] = make_float4(bp, s_sq[0] + s_sq[1], s_free[0] + s_free[1], 0.0f);
    }
}

__global__ void k_nedo_encode(
    uint32_t N, uint32_t reduce_parts, const __half* weights,
    const float4* raw_grad, const float4* last_grad, const float4* last_update,
    const float4* log_scale, const float4* reduce_stats,
    float* h0_buf, float* v_buf
) {
    __shared__ __half s_w[1536];
    __shared__ float s_rms;
    uint32_t tid = threadIdx.x;
    uint32_t i = blockIdx.x * WG_SIZE + tid;

    for (uint32_t idx = tid; idx < 1536u; idx += WG_SIZE) s_w[idx] = weights[idx];
    if (tid == 0u) {
        float gp = 0.0f, tf = 0.0f;
        for (uint32_t p = 0; p < reduce_parts; ++p) {
            float4 st = reduce_stats[p];
            gp = fmaxf(gp, st.x); tf += st.z;
        }
        float inv_gp = gp > 0.0f ? (1.0f / gp) : 1.0f;
        float sq = 0.0f;
        for (uint32_t p = 0; p < reduce_parts; ++p) {
            float4 st = reduce_stats[p];
            float r = st.x * inv_gp;
            sq += st.y * (r * r);
        }
        float msq = sq / fmaxf(3.0f * tf, 1.0f);
        s_rms = fmaxf(gp * sqrtf(fmaxf(msq, TINY_F32)), TINY_F32);
    }
    __syncthreads();
    if (i >= N) return;

    float inv_rms = 1.0f / s_rms;
    float4 rg = raw_grad[i];
    bool is_free = rg.w < 0.5f;
    float4 lg = is_free ? last_grad[i] : make_float4(0, 0, 0, 0);
    float4 lu = is_free ? last_update[i] : make_float4(0, 0, 0, 0);
    float4 ls = log_scale[0];
    float isx = 1.0f / fmaxf(expf(ls.x), TINY_F32);
    float isy = 1.0f / fmaxf(expf(ls.y), TINY_F32);
    float isz = 1.0f / fmaxf(expf(ls.z), TINY_F32);

    float f[9] = {
        soft_clip(rg.x * inv_rms), soft_clip(rg.y * inv_rms), soft_clip(rg.z * inv_rms),
        soft_clip(lg.x * inv_rms), soft_clip(lg.y * inv_rms), soft_clip(lg.z * inv_rms),
        soft_clip(lu.x * isx), soft_clip(lu.y * isy), soft_clip(lu.z * isz)
    };

    float h1[32];
    for (uint32_t o = 0; o < W; ++o) {
        float acc = __half2float(s_w[OFF_B1 + o]);
        #pragma unroll
        for (uint32_t k = 0; k < 9u; ++k) acc = fmaf(f[k], __half2float(s_w[OFF_W1 + k * W + o]), acc);
        h1[o] = silu(acc);
    }
    float h0[32], mean = 0.0f;
    for (uint32_t o = 0; o < W; ++o) {
        float acc = __half2float(s_w[OFF_B2 + o]);
        for (uint32_t k = 0; k < W; ++k) acc = fmaf(h1[k], __half2float(s_w[OFF_W2 + k * W + o]), acc);
        h0[o] = acc; mean += acc;
    }
    mean *= (1.0f / 32.0f);
    float vs = 0.0f;
    for (uint32_t o = 0; o < W; ++o) { float d = h0[o] - mean; vs = fmaf(d, d, vs); }
    float istd = rsqrtf(vs * (1.0f / 32.0f) + NORM_EPS);

    uint32_t base = i * W;
    for (uint32_t o = 0; o < W; ++o) {
        h0_buf[base + o] = h0[o];
        v_buf[base + o] = fmaf((h0[o] - mean) * istd, __half2float(s_w[OFF_GAMMA1 + o]), __half2float(s_w[OFF_BETA1 + o]));
    }
}

__global__ void k_nedo_restrict(uint32_t N, const uint32_t* cid, const float* v_buf, int32_t* coarse_acc) {
    uint32_t i = blockIdx.x * WG_SIZE + threadIdx.x;
    if (i >= N) return;
    uint32_t vb = i * W, cb = cid[i] * W;
    for (uint32_t o = 0; o < W; ++o) {
        atomicAdd(&coarse_acc[cb + o], __float2int_rn(v_buf[vb + o] * POOL_SCALE));
    }
}

__global__ void k_nedo_coarse1(
    uint32_t C, const __half* weights, const float* cinv,
    const uint32_t* crow, const uint32_t* cnbr, const int32_t* cacc, float* ch
) {
    __shared__ __half s_w[1056];
    for (uint32_t idx = threadIdx.x; idx < 1056u; idx += WG_SIZE) s_w[idx] = weights[OFF_WC1_W + idx];
    __syncthreads();
    uint32_t c = blockIdx.x * WG_SIZE + threadIdx.x;
    if (c >= C) return;
    uint32_t st = crow[c], en = crow[c + 1u];
    float inv_d = 1.0f / float(max(en - st, 1u));
    float cm[32] = {};
    for (uint32_t e = st; e < en; ++e) {
        uint32_t nb = cnbr[e];
        float sc = cinv[nb] / POOL_SCALE;
        uint32_t nb_b = nb * W;
        for (uint32_t o = 0; o < W; ++o) cm[o] += float(cacc[nb_b + o]) * sc;
    }
    for (uint32_t o = 0; o < W; ++o) cm[o] *= inv_d;
    uint32_t ob = c * W;
    for (uint32_t o = 0; o < W; ++o) {
        float acc = __half2float(s_w[1024u + o]);
        for (uint32_t k = 0; k < W; ++k) acc = fmaf(cm[k], __half2float(s_w[k * W + o]), acc);
        ch[ob + o] = silu(acc);
    }
}

__global__ void k_nedo_coarse2(
    uint32_t C, const __half* weights,
    const uint32_t* crow, const uint32_t* cnbr, const float* ch, float* cout
) {
    __shared__ __half s_w[1056];
    for (uint32_t idx = threadIdx.x; idx < 1056u; idx += WG_SIZE) s_w[idx] = weights[OFF_WC2_W + idx];
    __syncthreads();
    uint32_t c = blockIdx.x * WG_SIZE + threadIdx.x;
    if (c >= C) return;
    uint32_t st = crow[c], en = crow[c + 1u];
    float inv_d = 1.0f / float(max(en - st, 1u));
    float cm[32] = {};
    for (uint32_t e = st; e < en; ++e) {
        uint32_t nb_b = cnbr[e] * W;
        for (uint32_t o = 0; o < W; ++o) cm[o] += ch[nb_b + o];
    }
    for (uint32_t o = 0; o < W; ++o) cm[o] *= inv_d;
    uint32_t ob = c * W;
    for (uint32_t o = 0; o < W; ++o) {
        float acc = __half2float(s_w[1024u + o]);
        for (uint32_t k = 0; k < W; ++k) acc = fmaf(cm[k], __half2float(s_w[k * W + o]), acc);
        cout[ob + o] = acc;
    }
}

__global__ void k_nedo_prolong(uint32_t N, const uint32_t* cid, float* h0_buf, const float* cout) {
    uint32_t i = blockIdx.x * WG_SIZE + threadIdx.x;
    if (i >= N) return;
    uint32_t vb = i * W, cb = cid[i] * W;
    for (uint32_t o = 0; o < W; ++o) h0_buf[vb + o] += cout[cb + o];
}

// ============================================================================
// v3 LEVEL 2: super-clusters (between coarse hop 1 and coarse hop 2)
// ============================================================================
__global__ void k_super_clear(uint32_t S, int32_t* super_acc) {
    uint32_t i = blockIdx.x * WG_SIZE + threadIdx.x;
    if (i < S * W) super_acc[i] = 0;
}

__global__ void k_super_restrict(uint32_t C, const uint32_t* super_id, const float* ch, int32_t* super_acc) {
    uint32_t c = blockIdx.x * WG_SIZE + threadIdx.x;
    if (c >= C) return;
    uint32_t cb = c * W, sb = super_id[c] * W;
    for (uint32_t o = 0; o < W; ++o) atomicAdd(&super_acc[sb + o], __float2int_rn(ch[cb + o] * POOL_SCALE));
}

__global__ void k_super_hop1(
    uint32_t S, const __half* weights, const float* sinv,
    const uint32_t* srow, const uint32_t* snbr, const int32_t* sacc, float* sh
) {
    __shared__ __half s_w[1056];
    for (uint32_t idx = threadIdx.x; idx < 1056u; idx += WG_SIZE) s_w[idx] = weights[OFF_WS1_W + idx];
    __syncthreads();
    uint32_t s = blockIdx.x * WG_SIZE + threadIdx.x;
    if (s >= S) return;
    uint32_t st = srow[s], en = srow[s + 1u];
    float inv_d = 1.0f / float(max(en - st, 1u));
    float sm[32] = {};
    for (uint32_t e = st; e < en; ++e) {
        uint32_t nb = snbr[e];
        float sc = sinv[nb] / POOL_SCALE;
        uint32_t nb_b = nb * W;
        for (uint32_t o = 0; o < W; ++o) sm[o] += float(sacc[nb_b + o]) * sc;
    }
    for (uint32_t o = 0; o < W; ++o) sm[o] *= inv_d;
    uint32_t ob = s * W;
    for (uint32_t o = 0; o < W; ++o) {
        float acc = __half2float(s_w[1024u + o]);
        for (uint32_t k = 0; k < W; ++k) acc = fmaf(sm[k], __half2float(s_w[k * W + o]), acc);
        sh[ob + o] = silu(acc);
    }
}

__global__ void k_super_hop2(
    uint32_t S, const __half* weights,
    const uint32_t* srow, const uint32_t* snbr, const float* sh, float* sout
) {
    __shared__ __half s_w[1056];
    for (uint32_t idx = threadIdx.x; idx < 1056u; idx += WG_SIZE) s_w[idx] = weights[OFF_WS2_W + idx];
    __syncthreads();
    uint32_t s = blockIdx.x * WG_SIZE + threadIdx.x;
    if (s >= S) return;
    uint32_t st = srow[s], en = srow[s + 1u];
    float inv_d = 1.0f / float(max(en - st, 1u));
    float sm[32] = {};
    for (uint32_t e = st; e < en; ++e) {
        uint32_t nb_b = snbr[e] * W;
        for (uint32_t o = 0; o < W; ++o) sm[o] += sh[nb_b + o];
    }
    for (uint32_t o = 0; o < W; ++o) sm[o] *= inv_d;
    uint32_t ob = s * W;
    for (uint32_t o = 0; o < W; ++o) {
        float acc = __half2float(s_w[1024u + o]);
        for (uint32_t k = 0; k < W; ++k) acc = fmaf(sm[k], __half2float(s_w[k * W + o]), acc);
        sout[ob + o] = acc;
    }
}

__global__ void k_super_prolong(uint32_t C, const uint32_t* super_id, float* ch, const float* sout) {
    uint32_t c = blockIdx.x * WG_SIZE + threadIdx.x;
    if (c >= C) return;
    uint32_t cb = c * W, sb = super_id[c] * W;
    for (uint32_t o = 0; o < W; ++o) ch[cb + o] += sout[sb + o];
}

// ============================================================================
// STAGE 3A: Scalar Shared-Memory SRAM Kernel (baseline for A/B speedup)
// ============================================================================
__global__ void k_nedo_update_scalar(
    uint32_t N, const __half* weights, const uint32_t* csr_row, const uint32_t* csr_nbr,
    const float* h0_buf, const float* v_buf, float4* dir_buf, int32_t* pool_acc
) {
    __shared__ __half s_w[6436];
    uint32_t tid = threadIdx.x, i = blockIdx.x * WG_SIZE + tid;
    uint32_t lane = tid & 31u;
    for (uint32_t idx = tid; idx < S3_COUNT; idx += WG_SIZE) s_w[idx] = weights[S3_BASE + idx];
    __syncthreads();

    float h_ln[32] = {};
    if (i < N) {
        uint32_t st = csr_row[i], en = csr_row[i + 1u];
        float inv_d = 1.0f / float(max(en - st, 1u));
        float m[32] = {};
        for (uint32_t e = st; e < en; ++e) {
            uint32_t nb = csr_nbr[e] * W;
            for (uint32_t c = 0; c < W; ++c) m[c] += v_buf[nb + c];
        }
        for (uint32_t c = 0; c < W; ++c) m[c] *= inv_d;

        uint32_t base = i * W;
        float r[32], rm = 0.0f;
        for (uint32_t o = 0; o < W; ++o) {
            float acc = h0_buf[base + o] + __half2float(s_w[OFF_PROJ_B + o]);
            for (uint32_t k = 0; k < W; ++k) acc = fmaf(m[k], __half2float(s_w[OFF_PROJ_W + k * W + o]), acc);
            r[o] = acc; rm += acc;
        }
        rm *= (1.0f / 32.0f);
        float rv = 0.0f;
        for (uint32_t o = 0; o < W; ++o) { float d = r[o] - rm; rv = fmaf(d, d, rv); }
        float ris = rsqrtf(rv * (1.0f / 32.0f) + NORM_EPS);
        float r_ln[32];
        for (uint32_t o = 0; o < W; ++o) r_ln[o] = (r[o] - rm) * ris;

        float mid[64];
        for (uint32_t o = 0; o < HIDDEN; ++o) {
            float acc = __half2float(s_w[OFF_B3 + o]);
            for (uint32_t k = 0; k < W; ++k) acc = fmaf(r_ln[k], __half2float(s_w[OFF_W3 + k * HIDDEN + o]), acc);
            mid[o] = gelu_exact(acc);
        }

        float ho[32], hm = 0.0f;
        for (uint32_t o = 0; o < W; ++o) {
            float acc = r[o] + __half2float(s_w[OFF_B4 + o]);
            for (uint32_t k = 0; k < HIDDEN; ++k) acc = fmaf(mid[k], __half2float(s_w[OFF_W4 + k * W + o]), acc);
            ho[o] = acc; hm += acc;
        }
        hm *= (1.0f / 32.0f);
        float hv = 0.0f;
        for (uint32_t o = 0; o < W; ++o) { float d = ho[o] - hm; hv = fmaf(d, d, hv); }
        float his = rsqrtf(hv * (1.0f / 32.0f) + NORM_EPS);
        for (uint32_t o = 0; o < W; ++o) h_ln[o] = (ho[o] - hm) * his;

        float dh[32];
        for (uint32_t o = 0; o < W; ++o) {
            float acc = __half2float(s_w[OFF_D1_B + o]);
            for (uint32_t k = 0; k < W; ++k) acc = fmaf(h_ln[k], __half2float(s_w[OFF_D1_W + k * W + o]), acc);
            dh[o] = silu(acc);
        }
        float3 d3 = make_float3(__half2float(s_w[OFF_D2_B]), __half2float(s_w[OFF_D2_B + 1]), __half2float(s_w[OFF_D2_B + 2]));
        for (uint32_t k = 0; k < W; ++k) {
            uint32_t row = OFF_D2_W + k * 4u;
            d3.x = fmaf(dh[k], __half2float(s_w[row]), d3.x);
            d3.y = fmaf(dh[k], __half2float(s_w[row + 1]), d3.y);
            d3.z = fmaf(dh[k], __half2float(s_w[row + 2]), d3.z);
        }
        dir_buf[i] = make_float4(safe_tanh(d3.x), safe_tanh(d3.y), safe_tanh(d3.z), 1.0f);
    }

    for (uint32_t c = 0; c < W; ++c) {
        float s = warp_sum(h_ln[c]);
        if (lane == 0u) atomicAdd(&pool_acc[c], __float2int_rn(s * POOL_SCALE));
    }
}

// ============================================================================
// STAGE 3B: NVIDIA FP16 Tensor Core (`nvcuda::wmma`) Kernel!
//   - 128 threads/block = 4 warps/block -> 64 vertices/block (16 vertices/warp)
//   - All 4 Stage-3 MLPs execute on Tensor Cores (`16x16x16` FP16 -> FP32 acc)
//   - 2 lanes per vertex for CSR gather, LayerNorm, GELU, SiLU (100% active!)
//   - Total static shared memory = 45,640 B (< 48 KB on sm_75+ Turing/Ampere/Ada/Hopper)
// ============================================================================
__global__ void __launch_bounds__(128, 2) k_nedo_update_wmma(
    uint32_t N, const __half* weights, const uint32_t* csr_row, const uint32_t* csr_nbr,
    const float* h0_buf, const float* v_buf, float4* dir_buf, int32_t* pool_acc
) {
    __shared__ alignas(16) __half s_w[6440];        // 12,880 B (16-byte aligned for WMMA!)
    __shared__ alignas(16) __half s_in[4][16 * 64]; //  8,192 B
    __shared__ alignas(16) float s_out[4][16 * 64]; // 16,384 B
    __shared__ alignas(16) float s_res[4][16 * 32]; //  8,192 B

    uint32_t tid = threadIdx.x;
    for (uint32_t idx = tid; idx < S3_COUNT; idx += 128u) s_w[idx] = weights[S3_BASE + idx];
    __syncthreads();

    uint32_t warp = tid >> 5u;
    uint32_t lane = tid & 31u;
    uint32_t v_loc = lane >> 1u;            // 0..15 within warp
    uint32_t half_ch = lane & 1u;           // 0 => ch 0..15, 1 => ch 16..31
    uint32_t ch0 = half_ch * 16u;
    uint32_t v_global = blockIdx.x * 64u + warp * 16u + v_loc;
    bool valid = v_global < N;

    // 1. CSR 1-ring message gather -> s_in[warp][16 x 32] (half)
    float m16[16] = {};
    if (valid) {
        uint32_t st = csr_row[v_global], en = csr_row[v_global + 1u];
        float inv_d = 1.0f / float(max(en - st, 1u));
        for (uint32_t e = st; e < en; ++e) {
            uint32_t nb = csr_nbr[e] * W + ch0;
            #pragma unroll
            for (uint32_t j = 0; j < 16u; ++j) m16[j] += v_buf[nb + j];
        }
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) s_in[warp][v_loc * 32u + ch0 + j] = __float2half(m16[j] * inv_d);
    } else {
        #pragma unroll
        for (uint32_t j = 0; j < 16u; ++j) s_in[warp][v_loc * 32u + ch0 + j] = __float2half(0.0f);
    }
    __syncwarp();

    // 2. Tensor Core MMA #1: m[16x32] * PROJ_W[32x32] -> s_out[16x32]
    #pragma unroll
    for (uint32_t nb = 0; nb < 2u; ++nb) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (uint32_t kb = 0; kb < 32u; kb += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
            wmma::load_matrix_sync(a_frag, &s_in[warp][kb], 32);
            wmma::load_matrix_sync(b_frag, &s_w[OFF_PROJ_W + kb * 32u + nb * 16u], 32);
            wmma::mma_sync(acc, a_frag, b_frag, acc);
        }
        wmma::store_matrix_sync(&s_out[warp][nb * 16u], acc, 32, wmma::mem_row_major);
    }
    __syncwarp();

    // Residual r + LayerNorm -> s_in[16x32]
    float r16[16], rsum = 0.0f;
    uint32_t vb = valid ? (v_global * W + ch0) : 0u;
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
        float h0v = valid ? h0_buf[vb + j] : 0.0f;
        float val = h0v + __half2float(s_w[OFF_PROJ_B + ch0 + j]) + s_out[warp][v_loc * 32u + ch0 + j];
        r16[j] = val;
        s_res[warp][v_loc * 32u + ch0 + j] = val;
        rsum += val;
    }
    rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
    float r_mean = rsum * (1.0f / 32.0f);
    float rvar = 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) { float d = r16[j] - r_mean; rvar = fmaf(d, d, rvar); }
    rvar += __shfl_xor_sync(0xffffffffu, rvar, 1);
    float r_istd = rsqrtf(rvar * (1.0f / 32.0f) + NORM_EPS);
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
        s_in[warp][v_loc * 32u + ch0 + j] = __float2half((r16[j] - r_mean) * r_istd);
    }
    __syncwarp();

    // 3. Tensor Core MMA #2: r_ln[16x32] * W3[32x64] -> s_out[16x64]
    #pragma unroll
    for (uint32_t nb = 0; nb < 4u; ++nb) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (uint32_t kb = 0; kb < 32u; kb += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
            wmma::load_matrix_sync(a_frag, &s_in[warp][kb], 32);
            wmma::load_matrix_sync(b_frag, &s_w[OFF_W3 + kb * 64u + nb * 16u], 64);
            wmma::mma_sync(acc, a_frag, b_frag, acc);
        }
        wmma::store_matrix_sync(&s_out[warp][nb * 16u], acc, 64, wmma::mem_row_major);
    }
    __syncwarp();

    // Bias + GELU (32 channels per lane) -> s_in[16x64]
    uint32_t ch32 = half_ch * 32u;
    for (uint32_t j = 0; j < 32u; ++j) {
        float z = s_out[warp][v_loc * 64u + ch32 + j] + __half2float(s_w[OFF_B3 + ch32 + j]);
        s_in[warp][v_loc * 64u + ch32 + j] = __float2half(gelu_exact(z));
    }
    __syncwarp();

    // 4. Tensor Core MMA #3: mid[16x64] * W4[64x32] -> s_out[16x32]
    #pragma unroll
    for (uint32_t nb = 0; nb < 2u; ++nb) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (uint32_t kb = 0; kb < 64u; kb += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
            wmma::load_matrix_sync(a_frag, &s_in[warp][kb], 64);
            wmma::load_matrix_sync(b_frag, &s_w[OFF_W4 + kb * 32u + nb * 16u], 32);
            wmma::mma_sync(acc, a_frag, b_frag, acc);
        }
        wmma::store_matrix_sync(&s_out[warp][nb * 16u], acc, 32, wmma::mem_row_major);
    }
    __syncwarp();

    // Residual h_out + LayerNorm -> hln16 & s_in[16x32]
    float ho16[16], hsum = 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
        float val = s_res[warp][v_loc * 32u + ch0 + j] + __half2float(s_w[OFF_B4 + ch0 + j]) + s_out[warp][v_loc * 32u + ch0 + j];
        ho16[j] = val; hsum += val;
    }
    hsum += __shfl_xor_sync(0xffffffffu, hsum, 1);
    float h_mean = hsum * (1.0f / 32.0f);
    float hvar = 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) { float d = ho16[j] - h_mean; hvar = fmaf(d, d, hvar); }
    hvar += __shfl_xor_sync(0xffffffffu, hvar, 1);
    float h_istd = rsqrtf(hvar * (1.0f / 32.0f) + NORM_EPS);

    float hln16[16];
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
        float v = valid ? ((ho16[j] - h_mean) * h_istd) : 0.0f;
        hln16[j] = v;
        s_in[warp][v_loc * 32u + ch0 + j] = __float2half(v);
    }
    __syncwarp();

    // 5. Tensor Core MMA #4: h_ln[16x32] * D1_W[32x32] -> s_out[16x32]
    #pragma unroll
    for (uint32_t nb = 0; nb < 2u; ++nb) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (uint32_t kb = 0; kb < 32u; kb += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frag;
            wmma::load_matrix_sync(a_frag, &s_in[warp][kb], 32);
            wmma::load_matrix_sync(b_frag, &s_w[OFF_D1_W + kb * 32u + nb * 16u], 32);
            wmma::mma_sync(acc, a_frag, b_frag, acc);
        }
        wmma::store_matrix_sync(&s_out[warp][nb * 16u], acc, 32, wmma::mem_row_major);
    }
    __syncwarp();

    // SiLU + 32->3 dot via 1 warp shuffle -> dir_buf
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
        d3.x += __half2float(s_w[OFF_D2_B]);
        d3.y += __half2float(s_w[OFF_D2_B + 1u]);
        d3.z += __half2float(s_w[OFF_D2_B + 2u]);
        dir_buf[v_global] = make_float4(safe_tanh(d3.x), safe_tanh(d3.y), safe_tanh(d3.z), 1.0f);
    }

    // Reduce hln across the 16 vertices in this warp (lanes with same half_ch differ by bits 1..4: 2,4,8,16)
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) {
        float s = hln16[j];
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        s += __shfl_xor_sync(0xffffffffu, s, 16);
        if (v_loc == 0u) atomicAdd(&pool_acc[ch0 + j], __float2int_rn(s * POOL_SCALE));
    }
}

__global__ void k_nedo_finish(
    uint32_t N, const __half* weights, const float4* raw_grad,
    float4* log_scale, float4* update_out, const float4* dir_buf, const int32_t* pool_acc
) {
    __shared__ float3 s_next_scale;
    uint32_t tid = threadIdx.x, i = blockIdx.x * WG_SIZE + tid;
    if (tid == 0u) {
        float inv_n = 1.0f / (POOL_SCALE * float(max(N, 1u)));
        float pooled[32];
        for (uint32_t c = 0; c < W; ++c) pooled[c] = float(pool_acc[c]) * inv_n;
        float sh[32];
        for (uint32_t o = 0; o < W; ++o) {
            float acc = __half2float(weights[OFF_S1_B + o]);
            for (uint32_t k = 0; k < W; ++k) acc = fmaf(pooled[k], __half2float(weights[OFF_S1_W + k * W + o]), acc);
            sh[o] = silu(acc);
        }
        float3 z = make_float3(__half2float(weights[OFF_S2_B]), __half2float(weights[OFF_S2_B + 1]), __half2float(weights[OFF_S2_B + 2]));
        for (uint32_t k = 0; k < W; ++k) {
            uint32_t row = OFF_S2_W + k * 4u;
            z.x = fmaf(sh[k], __half2float(weights[row]), z.x);
            z.y = fmaf(sh[k], __half2float(weights[row + 1]), z.y);
            z.z = fmaf(sh[k], __half2float(weights[row + 2]), z.z);
        }
        float3 ctrl = make_float3(2.0f * safe_tanh(z.x * 0.5f) - 1.0f,
                                  2.0f * safe_tanh(z.y * 0.5f) - 1.0f,
                                  2.0f * safe_tanh(z.z * 0.5f) - 1.0f);
        float4 ls0 = log_scale[0];
        float3 nls = make_float3(
            fminf(fmaxf(ls0.x + ctrl.x, MIN_LOG_SCALE), MAX_LOG_SCALE),
            fminf(fmaxf(ls0.y + ctrl.y, MIN_LOG_SCALE), MAX_LOG_SCALE),
            fminf(fmaxf(ls0.z + ctrl.z, MIN_LOG_SCALE), MAX_LOG_SCALE)
        );
        if (blockIdx.x == 0u) log_scale[1] = make_float4(nls.x, nls.y, nls.z, 0.0f);
        s_next_scale = make_float3(expf(nls.x), expf(nls.y), expf(nls.z));
    }
    __syncthreads();
    if (i < N) {
        float fm = raw_grad[i].w < 0.5f ? 1.0f : 0.0f;
        float4 d = dir_buf[i];
        update_out[i] = make_float4(s_next_scale.x * d.x * fm, s_next_scale.y * d.y * fm, s_next_scale.z * d.z * fm, fm);
    }
}

__device__ __forceinline__ float3 project_sdf_cuda(float3 p, float floor_y, float3 sp, float sr) {
    p.y = fmaxf(p.y, floor_y);
    if (sr > 0.0f) {
        float3 rel = p - sp;
        float d = fmaxf(len3(rel), 1.0e-6f);
        if (d < sr) p = sp + rel * (sr / d);
    }
    uint32_t nc = c_num_capsules;
    for (uint32_t ci = 0; ci < nc; ++ci) {
        TinyNedoCudaCapsule cap = c_capsules[ci];
        if (cap.radius > 0.0f) {
            float4 cs = eval_capsule_sdf(p, make_float3(cap.ax, cap.ay, cap.az),
                                         make_float3(cap.bx, cap.by, cap.bz), cap.radius);
            if (cs.w < 0.0f) p -= cs.w * make_float3(cs.x, cs.y, cs.z);
        }
    }
    return p;
}

__global__ void k_dat_apply_pred(
    uint32_t N, float safe_r, float floor_y, float3 sp, float sr,
    const float4* pos_curr, const float4* vel_curr, float4* candidate, const float4* pred_disp
) {
    uint32_t i = blockIdx.x * WG_SIZE + threadIdx.x;
    if (i >= N) return;
    float3 cur = make_float3(pos_curr[i].x, pos_curr[i].y, pos_curr[i].z);
    bool pinned = vel_curr[i].w > 0.5f;
    float3 d = make_float3(pred_disp[i].x, pred_disp[i].y, pred_disp[i].z);
    float3 prop = cur;
    if (pinned) {
        prop = cur + d;
    } else {
        float dl = len3(d);
        if (dl > safe_r && safe_r > 0.0f) d = d * (safe_r / dl);
        prop = project_sdf_cuda(cur + d, floor_y, sp, sr);
    }
    candidate[i] = make_float4(prop.x, prop.y, prop.z, vel_curr[i].w);
}

__global__ void k_dat_apply_and_accept(
    uint32_t N, float safe_r, float floor_y, float3 sp, float sr,
    const float4* pos_curr, const float4* vel_curr, float4* candidate,
    const float4* update_in, const float4* raw_grad, float4* last_grad, float4* last_update,
    float4* log_scale
) {
    uint32_t i = blockIdx.x * WG_SIZE + threadIdx.x;
    if (i == 0u) log_scale[0] = log_scale[1];
    if (i >= N) return;
    float3 cur = make_float3(candidate[i].x, candidate[i].y, candidate[i].z);
    float3 p0 = make_float3(pos_curr[i].x, pos_curr[i].y, pos_curr[i].z);
    bool pinned = vel_curr[i].w > 0.5f;
    float3 prop = cur;
    if (!pinned) {
        float3 d = make_float3(update_in[i].x, update_in[i].y, update_in[i].z);
        float3 off = cur - p0;
        float3 noff = off + d;
        float nl = len3(noff);
        if (nl > safe_r && safe_r > 0.0f) d = noff * (safe_r / nl) - off;
        prop = project_sdf_cuda(cur + d, floor_y, sp, sr);
    }
    candidate[i] = make_float4(prop.x, prop.y, prop.z, vel_curr[i].w);
    last_grad[i] = raw_grad[i];
    float3 act = prop - cur;
    last_update[i] = make_float4(act.x, act.y, act.z, 0.0f);
}

__global__ void k_finish_step(uint32_t N, float dt, float4* pos_curr, float4* vel_curr, const float4* candidate) {
    uint32_t i = blockIdx.x * WG_SIZE + threadIdx.x;
    if (i >= N) return;
    float4 p = pos_curr[i], nxt = candidate[i];
    float inv_dt = 1.0f / dt;
    pos_curr[i] = make_float4(nxt.x, nxt.y, nxt.z, p.w);
    vel_curr[i] = make_float4((nxt.x - p.x) * inv_dt, (nxt.y - p.y) * inv_dt, (nxt.z - p.z) * inv_dt, vel_curr[i].w);
}

// ============================================================================
// HOST LAUNCHERS
// ============================================================================
void tinynedo_cuda_forward_launch(const TinyNedoCudaBuffers& b, int use_wmma, cudaStream_t stream) {
    const auto* w = static_cast<const __half*>(b.d_weights_f16);
    uint32_t wgV = (b.num_verts + 63u) / 64u;
    uint32_t wgC = (b.num_clusters + 63u) / 64u;
    k_nedo_reduce<<<wgV, 64, 0, stream>>>(
        b.num_verts, b.reduce_parts, b.num_clusters,
        reinterpret_cast<const float4*>(b.d_grad), reinterpret_cast<float4*>(b.d_raw_grad),
        reinterpret_cast<float4*>(b.d_reduce_stats), b.d_pool_acc, b.d_coarse_acc);
    k_nedo_encode<<<wgV, 64, 0, stream>>>(
        b.num_verts, b.reduce_parts, w,
        reinterpret_cast<const float4*>(b.d_raw_grad), reinterpret_cast<const float4*>(b.d_last_grad),
        reinterpret_cast<const float4*>(b.d_last_update), reinterpret_cast<const float4*>(b.d_log_scale),
        reinterpret_cast<const float4*>(b.d_reduce_stats), b.d_h0, b.d_v);
    k_nedo_restrict<<<wgV, 64, 0, stream>>>(b.num_verts, b.d_cluster_id, b.d_v, b.d_coarse_acc);
    k_nedo_coarse1<<<wgC, 64, 0, stream>>>(
        b.num_clusters, w, b.d_cluster_inv, b.d_coarse_row, b.d_coarse_nbr, b.d_coarse_acc, b.d_coarse_h);
    if (b.num_supers > 0) {
        uint32_t wgS = (b.num_supers + 63u) / 64u;
        uint32_t wgSW = (b.num_supers * W + 63u) / 64u;
        k_super_clear<<<wgSW, 64, 0, stream>>>(b.num_supers, b.d_super_acc);
        k_super_restrict<<<wgC, 64, 0, stream>>>(b.num_clusters, b.d_super_id, b.d_coarse_h, b.d_super_acc);
        k_super_hop1<<<wgS, 64, 0, stream>>>(
            b.num_supers, w, b.d_super_inv, b.d_super_row, b.d_super_nbr, b.d_super_acc, b.d_super_h);
        k_super_hop2<<<wgS, 64, 0, stream>>>(
            b.num_supers, w, b.d_super_row, b.d_super_nbr, b.d_super_h, b.d_super_out);
        k_super_prolong<<<wgC, 64, 0, stream>>>(b.num_clusters, b.d_super_id, b.d_coarse_h, b.d_super_out);
    }
    k_nedo_coarse2<<<wgC, 64, 0, stream>>>(
        b.num_clusters, w, b.d_coarse_row, b.d_coarse_nbr, b.d_coarse_h, b.d_coarse_out);
    k_nedo_prolong<<<wgV, 64, 0, stream>>>(b.num_verts, b.d_cluster_id, b.d_h0, b.d_coarse_out);

    if (use_wmma) {
        k_nedo_update_wmma<<<wgV, 128, 0, stream>>>(
            b.num_verts, w, b.d_csr_row, b.d_csr_nbr, b.d_h0, b.d_v,
            reinterpret_cast<float4*>(b.d_dir), b.d_pool_acc);
    } else {
        k_nedo_update_scalar<<<wgV, 64, 0, stream>>>(
            b.num_verts, w, b.d_csr_row, b.d_csr_nbr, b.d_h0, b.d_v,
            reinterpret_cast<float4*>(b.d_dir), b.d_pool_acc);
    }
    k_nedo_finish<<<wgV, 64, 0, stream>>>(
        b.num_verts, w, reinterpret_cast<const float4*>(b.d_raw_grad),
        reinterpret_cast<float4*>(b.d_log_scale), reinterpret_cast<float4*>(b.d_update_out),
        reinterpret_cast<const float4*>(b.d_dir), b.d_pool_acc);
}

// Kernel arguments for one substep of length `dt`.
static CudaSimArgs make_sim_args(const TinyNedoCudaBuffers& b, const TinyNedoCudaStepParams& p, float dt) {
    float bulk = p.mu + p.ka;
    float slope = (bulk * (1.0e-10f - 1.0f) - p.mu) / 2.0e-10f;
    CudaSimArgs s{};
    s.num_verts = b.num_verts; s.num_faces = b.num_faces; s.num_hinges = b.num_hinges; s.num_tets = b.num_tets;
    s.dt = dt; s.gravity = p.gravity; s.damping = p.damping; s.mu = p.mu; s.bulk = bulk; s.stretch_slope = slope;
    s.contact_r = p.contact_r; s.contact_k = p.contact_k; s.sdf_k = p.sdf_k; s.friction = p.friction;
    s.query_radius = p.query_radius; s.floor_y = p.floor_y;
    s.warp_scale = p.warp_scale; s.weft_scale = p.weft_scale; s.wind_drag = p.wind_drag; s.wind_lift = p.wind_lift;
    s.wind = make_float3(p.wind[0], p.wind[1], p.wind[2]);
    s.sphere_pos = make_float3(p.sphere_pos[0], p.sphere_pos[1], p.sphere_pos[2]);
    s.sphere_r = p.sphere_pos[3];
    s.sphere_vel = make_float3(p.sphere_vel[0], p.sphere_vel[1], p.sphere_vel[2]);
    s.use_pin_targets = b.has_pin_targets;
    return s;
}

// The physics gradient at d_candidate: inertia + gravity + colliders, cloth elasticity, tets.
static void launch_physics_grad(const TinyNedoCudaBuffers& b, const CudaSimArgs& s, cudaStream_t stream) {
    uint32_t wgV = (b.num_verts + 63u) / 64u;
    uint32_t wgEl = ((b.num_faces > b.num_hinges ? b.num_faces : b.num_hinges) + 63u) / 64u;
    uint32_t wgT = (b.num_tets + 63u) / 64u;
    k_vertex_grad_sdf<<<wgV, 64, 0, stream>>>(
        s, reinterpret_cast<const float4*>(b.d_pos_curr), reinterpret_cast<const float4*>(b.d_vel_curr),
        reinterpret_cast<const float4*>(b.d_inertial), reinterpret_cast<const float4*>(b.d_candidate),
        reinterpret_cast<float4*>(b.d_grad), b.d_grad_acc);
    if (b.num_faces > 0 || b.num_hinges > 0) {
        k_cloth_elastic_grad<<<wgEl, 64, 0, stream>>>(
            s, reinterpret_cast<const uint4*>(b.d_faces), reinterpret_cast<const float4*>(b.d_face_dm),
            b.d_face_area, reinterpret_cast<const uint4*>(b.d_hinges), b.d_hinge_w,
            reinterpret_cast<const float4*>(b.d_vel_curr), reinterpret_cast<const float4*>(b.d_candidate),
            b.d_grad_acc);
    }
    if (b.num_tets > 0) {
        k_tet_elastic_grad<<<wgT, 64, 0, stream>>>(
            b.num_tets, reinterpret_cast<const uint4*>(b.d_tets), reinterpret_cast<const float4*>(b.d_tet_dm),
            reinterpret_cast<const float4*>(b.d_tet_mat), reinterpret_cast<const float4*>(b.d_candidate), b.d_grad_acc);
    }
    k_grad_resolve<<<wgV, 64, 0, stream>>>(b.num_verts, reinterpret_cast<float4*>(b.d_grad), b.d_grad_acc);
}

void tinynedo_cuda_eval_grad_launch(const TinyNedoCudaBuffers& b, const TinyNedoCudaStepParams& p, cudaStream_t stream) {
    uint32_t substeps = p.substeps ? p.substeps : 2u;
    launch_physics_grad(b, make_sim_args(b, p, p.dt / float(substeps)), stream);
}

void tinynedo_cuda_step_launch(const TinyNedoCudaBuffers& b, const TinyNedoCudaStepParams& p, cudaStream_t stream) {
    uint32_t substeps = p.substeps ? p.substeps : 2u;
    uint32_t iterations = p.iterations ? p.iterations : 8u;
    float dt = p.dt / float(substeps);
    float safe_r = p.query_radius * 0.45f;
    CudaSimArgs s = make_sim_args(b, p, dt);
    uint32_t wgV = (b.num_verts + 63u) / 64u;

    for (uint32_t sub = 0; sub < substeps; ++sub) {
        k_prepare_step<<<wgV, 64, 0, stream>>>(
            s, reinterpret_cast<const float4*>(b.d_pos_curr), reinterpret_cast<const float4*>(b.d_vel_curr),
            reinterpret_cast<float4*>(b.d_inertial), reinterpret_cast<float4*>(b.d_candidate),
            reinterpret_cast<float4*>(b.d_pred_disp), reinterpret_cast<const float4*>(b.d_pin_targets));
        k_dat_apply_pred<<<wgV, 64, 0, stream>>>(
            b.num_verts, safe_r, s.floor_y, s.sphere_pos, s.sphere_r,
            reinterpret_cast<const float4*>(b.d_pos_curr), reinterpret_cast<const float4*>(b.d_vel_curr),
            reinterpret_cast<float4*>(b.d_candidate), reinterpret_cast<const float4*>(b.d_pred_disp));

        for (uint32_t it = 0; it < iterations; ++it) {
            launch_physics_grad(b, s, stream);
            tinynedo_cuda_forward_launch(b, p.use_wmma, stream);
            k_dat_apply_and_accept<<<wgV, 64, 0, stream>>>(
                b.num_verts, safe_r, s.floor_y, s.sphere_pos, s.sphere_r,
                reinterpret_cast<const float4*>(b.d_pos_curr), reinterpret_cast<const float4*>(b.d_vel_curr),
                reinterpret_cast<float4*>(b.d_candidate), reinterpret_cast<const float4*>(b.d_update_out),
                reinterpret_cast<const float4*>(b.d_raw_grad), reinterpret_cast<float4*>(b.d_last_grad),
                reinterpret_cast<float4*>(b.d_last_update), reinterpret_cast<float4*>(b.d_log_scale));
        }
        k_finish_step<<<wgV, 64, 0, stream>>>(
            b.num_verts, dt, reinterpret_cast<float4*>(b.d_pos_curr),
            reinterpret_cast<float4*>(b.d_vel_curr), reinterpret_cast<const float4*>(b.d_candidate));
    }
}
