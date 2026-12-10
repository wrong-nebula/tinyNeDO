// ============================================================================
// Tiny-NeDO v2 — Native Apple Silicon Metal Shading Language (MSL) Engine
// ============================================================================
// Features:
//   - 22.5 KB `half` weights cached in Apple GPU `threadgroup` SRAM (<19 KB)
//   - BOTH scalar `simd_sum`/`simd_max` SRAM path AND hardware Apple Silicon
//     `simdgroup_half8x8` / `simdgroup_float8x8` MMA path (`nedo_update_mma`)
//   - Full Physics: Anisotropic Stable Neo-Hookean cloth + dihedral hinges +
//     wind/aero + 3D Stable Neo-Hookean tets + Sphere/Box/32-Capsule SDF +
//     kinematic bone pins + Zero-Readback VT+EE Spatial Hash & Planar-DAT
// ============================================================================
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint W = 32u;
constant uint HIDDEN = 64u;
constant uint WG_SIZE = 64u;
constant float NORM_EPS = 1.0e-5f;
constant float TINY_F32 = 1.17549435e-38f;
constant float MIN_LOG_SCALE = -11.5f;
constant float MAX_LOG_SCALE = 0.5f;
constant float POOL_SCALE = 4096.0f;
constant float SEP_EPS = 1.0e-6f;

constant uint OFF_W1     = 0u;
constant uint OFF_B1     = 384u;
constant uint OFF_W2     = 416u;
constant uint OFF_B2     = 1440u;
constant uint OFF_GAMMA1 = 1472u;
constant uint OFF_BETA1  = 1504u;
constant uint S3_BASE    = 1536u;
constant uint S3_COUNT   = 6436u;
constant uint OFF_PROJ_W = 0u;
constant uint OFF_PROJ_B = 1024u;
constant uint OFF_W3     = 1056u;
constant uint OFF_B3     = 3104u;
constant uint OFF_W4     = 3168u;
constant uint OFF_B4     = 5216u;
constant uint OFF_D1_W   = 5248u;
constant uint OFF_D1_B   = 6272u;
constant uint OFF_D2_W   = 6304u;
constant uint OFF_D2_B   = 6432u;
constant uint OFF_S1_W   = 7972u;
constant uint OFF_S1_B   = 8996u;
constant uint OFF_S2_W   = 9028u;
constant uint OFF_S2_B   = 9156u;
constant uint OFF_WC1_W  = 9160u;
constant uint OFF_WC2_W  = 10216u;
constant uint OFF_WS1_W  = 11272u;
constant uint OFF_WS2_W  = 12328u;

struct SuperParams {
    uint num_clusters;
    uint num_supers;
    uint _p0;
    uint _p1;
};

struct SimParams {
    uint num_verts;
    uint num_faces;
    uint num_hinges;
    uint num_edges;
    float dt;
    float gravity;
    float damping;
    float mu;
    float bulk;
    float stretch_slope;
    float contact_r;
    float contact_k;
    float friction;
    float friction_eps;
    float query_radius;
    float curv_thresh;
    float4 pull_target;
    uint pull_vertex;
    uint max_vt_pairs;
    float rest_excl_r2;
    uint hash_table_mask;
    float4 sphere_pos;
    float4 sphere_vel;
    float4 box_pos;
    float4 box_half;
    float4 box_rot0;
    float4 box_rot1;
    float4 box_rot2;
    uint4 ee_params;      // x=max_ee, y=enable_ee, z=num_capsules, w=use_pin_targets
    float4 wind_vec;      // xyz=wind, w=drag
    float4 aniso_params;  // x=warp, y=weft, z=lift, w=floor_y
};

struct Capsule {
    float4 p0_r;
    float4 p1_pad;
    float4 vel;
};

struct CapsuleSet {
    uint count;
    uint _p0;
    uint _p1;
    uint _p2;
    Capsule caps[32];
};

struct TetParams {
    uint num_tets;
    uint _p0;
    uint _p1;
    uint _p2;
};

struct NedoUniforms {
    uint num_verts;
    uint num_reduce_parts;
    uint num_clusters;
    uint _pad0;
};

struct DatParams {
    uint num_verts;
    uint num_faces;
    float dt;
    float gamma;
    float safe_radius;
    float sphere_r;
    float floor_y;
    uint num_capsules;
    float4 sphere_pos;
    float4 box_pos;
    float4 box_half;
    float4 box_rot0;
    float4 box_rot1;
    float4 box_rot2;
};

inline float safe_tanh(float x) { return tanh(clamp(x, -15.0f, 15.0f)); }
inline float soft_clip(float x) { return 10.0f * safe_tanh(x * 0.1f); }
inline float silu(float x) { return x / (1.0f + exp(-clamp(x, -20.0f, 20.0f))); }

inline float approx_erf(float x) {
    float s = x >= 0.0f ? 1.0f : -1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return s * (1.0f - poly * exp(-ax * ax));
}
inline float gelu(float x) { return 0.5f * x * (1.0f + approx_erf(x * 0.7071067811865476f)); }

// Order-independent gradient scatter: the same formula as grad_fix_add in
// shaders/physics_grad.wgsl, which explains it. vertex_grad_sdf writes each vertex's own term to
// grad_u32 and clears its accumulator; the elastic and tet kernels add round(c * 2^32) to a
// 64-bit two's-complement accumulator per component (grad_acc: 8 words per vertex, lo.xyz, flags,
// hi.xyz, unused) from two 32-bit atomics with an explicit carry; grad_resolve adds the exact sum
// to the vertex term. Integer addition is associative, so the gradient does not depend on thread
// scheduling. The library is compiled with fast math, so a non-finite contribution is recognised
// by its exponent bits rather than by a comparison.
constant float GRAD_FIX_LIMIT = 16777216.0f;

inline void grad_fix_add(device atomic_uint* grad_acc, uint word, float c) {
    if (c == 0.0f) return;
    float m = fabs(c);
    if ((as_type<uint>(c) & 0x7f800000u) == 0x7f800000u || !(m < GRAD_FIX_LIMIT)) {
        atomic_fetch_or_explicit(&grad_acc[(word & ~7u) + 3u], 1u, memory_order_relaxed);
        return;
    }
    float hm = floor(m);
    uint lo = uint(rint((m - hm) * 4294967296.0f));
    uint hi = uint(hm);
    if (c < 0.0f) {
        hi = ~hi + (lo == 0u ? 1u : 0u);
        lo = 0u - lo;
    }
    uint old = atomic_fetch_add_explicit(&grad_acc[word], lo, memory_order_relaxed);
    uint dh = hi + (old > ~lo ? 1u : 0u);
    if (dh != 0u) atomic_fetch_add_explicit(&grad_acc[word + 4u], dh, memory_order_relaxed);
}

inline void add_grad_vec3(device atomic_uint* grad_acc, uint v_idx, float3 g) {
    uint base = v_idx * 8u;
    grad_fix_add(grad_acc, base + 0u, g.x);
    grad_fix_add(grad_acc, base + 1u, g.y);
    grad_fix_add(grad_acc, base + 2u, g.z);
}

// The 64-bit fixed-point value (hi, lo) in units of 2^-32, as f32.
inline float grad_fix_to_f32(uint hi, uint lo) {
    bool neg = (hi & 0x80000000u) != 0u;
    uint h = hi;
    uint l = lo;
    if (neg) {
        h = ~hi + (lo == 0u ? 1u : 0u);
        l = 0u - lo;
    }
    float r = float(h) + float(l) * (1.0f / 4294967296.0f);
    return neg ? -r : r;
}

inline float3 eval_contact_and_friction(
    float gap, float3 normal, float3 rel_disp,
    float radius, float stiffness, float mu_f, float eps
) {
    float pen = max(radius - gap, 0.0f);
    if (pen <= 0.0f) return float3(0.0f);
    float load = 3.0f * stiffness * pen * pen;
    float3 g = -load * normal;
    float3 u_t = rel_disp - dot(rel_disp, normal) * normal;
    float s = length(u_t);
    if (s > 1.0e-8f && mu_f > 0.0f) {
        float dpsi = (s < eps) ? ((2.0f * s) / eps - (s * s) / (eps * eps)) : 1.0f;
        g += (mu_f * load * dpsi / s) * u_t;
    }
    return g;
}

inline float4 eval_capsule_sdf(float3 p, float3 a, float3 b, float r) {
    float3 ab = b - a;
    float ab2 = dot(ab, ab);
    float t = (ab2 > 1.0e-10f) ? clamp(dot(p - a, ab) / ab2, 0.0f, 1.0f) : 0.0f;
    float3 q = a + t * ab;
    float3 rel = p - q;
    float d = max(length(rel), 1.0e-6f);
    return float4(rel / d, d - r);
}

inline float3 normal_deriv(float3 n, float len, float3 g) {
    return (g - n * dot(n, g)) / len;
}

// ============================================================================
// PHYSICS KERNELS
// ============================================================================
kernel void prepare_step(
    constant SimParams& sim [[buffer(0)]],
    device float4* pos_curr [[buffer(1)]],
    device float4* vel_curr [[buffer(2)]],
    device float4* inertial [[buffer(3)]],
    device float4* candidate [[buffer(4)]],
    device float4* pred_disp [[buffer(5)]],
    constant CapsuleSet& cap_set [[buffer(6)]],
    device const float4* pin_targets [[buffer(7)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= sim.num_verts) return;
    float4 p = pos_curr[i];
    float4 v = vel_curr[i];
    bool pinned = v.w > 0.5f;
    float damp = exp(-sim.damping * sim.dt);
    float3 y = p.xyz + (sim.dt * damp) * v.xyz;

    if (pinned) {
        float3 target = p.xyz;
        if (sim.ee_params.w > 0u) {
            float4 pt = pin_targets[i];
            if (pt.w > 0.5f) target = pt.xyz;
        }
        inertial[i] = float4(target, p.w);
        candidate[i] = float4(p.xyz, v.w);
        pred_disp[i] = float4(target - p.xyz, 1.0f);
        return;
    }

    inertial[i] = float4(y, p.w);
    float3 pred = y;
    pred.y -= sim.gravity * sim.dt * sim.dt;
    pred.y = max(pred.y, sim.aniso_params.w);
    if (sim.sphere_pos.w > 0.0f) {
        float3 rel = pred - sim.sphere_pos.xyz;
        float dist = max(length(rel), 1.0e-6f);
        if (dist < sim.sphere_pos.w) pred = sim.sphere_pos.xyz + rel * (sim.sphere_pos.w / dist);
    }
    uint ncap = min(sim.ee_params.z, 32u);
    for (uint ci = 0u; ci < ncap; ++ci) {
        Capsule cap = cap_set.caps[ci];
        if (cap.p0_r.w > 0.0f) {
            float4 cs = eval_capsule_sdf(pred, cap.p0_r.xyz, cap.p1_pad.xyz, cap.p0_r.w);
            if (cs.w < 0.0f) pred -= cs.w * cs.xyz;
        }
    }
    candidate[i] = float4(p.xyz, v.w);
    pred_disp[i] = float4(pred - p.xyz, 0.0f);
}

kernel void vertex_grad_sdf(
    constant SimParams& sim [[buffer(0)]],
    device const float4* pos_curr [[buffer(1)]],
    device const float4* vel_curr [[buffer(2)]],
    device const float4* inertial [[buffer(3)]],
    device const float4* candidate [[buffer(4)]],
    device atomic_uint* grad_u32 [[buffer(5)]],
    constant CapsuleSet& cap_set [[buffer(6)]],
    device atomic_uint* grad_acc [[buffer(7)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= sim.num_verts) return;
    float3 x = candidate[i].xyz;
    float3 x_prev = pos_curr[i].xyz;
    float mass = pos_curr[i].w;
    float3 y = inertial[i].xyz;
    float pinned_f = vel_curr[i].w;

    float inv_dt2 = 1.0f / (sim.dt * sim.dt);
    float3 g = (mass * inv_dt2) * (x - y);
    g.y += sim.gravity * mass;

    float eps = max(sim.friction_eps * sim.dt, 1.0e-6f);
    g += eval_contact_and_friction(x.y - sim.aniso_params.w, float3(0, 1, 0), x - x_prev,
                                   sim.contact_r, sim.sphere_vel.w, sim.friction, eps);

    if (sim.sphere_pos.w > 0.0f) {
        float3 rel = x - sim.sphere_pos.xyz;
        float dist = max(length(rel), 1.0e-6f);
        float3 n = rel / dist;
        float3 rel_u = (x - x_prev) - sim.dt * sim.sphere_vel.xyz;
        g += eval_contact_and_friction(dist - sim.sphere_pos.w, n, rel_u,
                                       sim.contact_r, sim.sphere_vel.w, sim.friction, eps);
    }

    uint ncap = min(sim.ee_params.z, 32u);
    for (uint ci = 0u; ci < ncap; ++ci) {
        Capsule cap = cap_set.caps[ci];
        if (cap.p0_r.w > 0.0f) {
            float4 cs = eval_capsule_sdf(x, cap.p0_r.xyz, cap.p1_pad.xyz, cap.p0_r.w);
            if (cs.w < sim.contact_r) {
                float3 rel_u = (x - x_prev) - sim.dt * cap.vel.xyz;
                g += eval_contact_and_friction(cs.w, cs.xyz, rel_u,
                                               sim.contact_r, sim.sphere_vel.w, sim.friction, eps);
            }
        }
    }

    uint base = i * 4u;
    atomic_store_explicit(&grad_u32[base + 0u], as_type<uint>(g.x), memory_order_relaxed);
    atomic_store_explicit(&grad_u32[base + 1u], as_type<uint>(g.y), memory_order_relaxed);
    atomic_store_explicit(&grad_u32[base + 2u], as_type<uint>(g.z), memory_order_relaxed);
    atomic_store_explicit(&grad_u32[base + 3u], as_type<uint>(pinned_f), memory_order_relaxed);

    // Start this iteration's scatter sum (grad_fix_add) from zero.
    for (uint w = 0u; w < 8u; ++w) {
        atomic_store_explicit(&grad_acc[i * 8u + w], 0u, memory_order_relaxed);
    }
}

// Adds the scatter sum to each vertex's own term, after every scatter (one f32 addition per
// component in a fixed order). A non-finite or too large contribution makes the gradient NaN.
kernel void grad_resolve(
    constant SimParams& sim [[buffer(0)]],
    device atomic_uint* grad_u32 [[buffer(5)]],
    device atomic_uint* grad_acc [[buffer(7)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= sim.num_verts) return;
    uint a = i * 8u;
    uint b = i * 4u;
    uint flags = atomic_load_explicit(&grad_acc[a + 3u], memory_order_relaxed);
    for (uint c = 0u; c < 3u; ++c) {
        float s = grad_fix_to_f32(atomic_load_explicit(&grad_acc[a + 4u + c], memory_order_relaxed),
                                  atomic_load_explicit(&grad_acc[a + c], memory_order_relaxed));
        float g = as_type<float>(atomic_load_explicit(&grad_u32[b + c], memory_order_relaxed)) + s;
        atomic_store_explicit(&grad_u32[b + c], flags != 0u ? 0x7fc00000u : as_type<uint>(g), memory_order_relaxed);
    }
}

kernel void cloth_elastic_grad(
    constant SimParams& sim [[buffer(0)]],
    device const uint4* faces [[buffer(1)]],
    device const float4* face_dm_area [[buffer(2)]],
    device const float* face_area [[buffer(3)]],
    device const uint4* hinges [[buffer(4)]],
    device const float* hinge_weight [[buffer(5)]],
    device const float4* vel_curr [[buffer(6)]],
    device const float4* candidate [[buffer(7)]],
    device atomic_uint* grad_acc [[buffer(8)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx < sim.num_faces) {
        float area = face_area[idx];
        if (area > 0.0f) {
            uint4 f = faces[idx];
            float3 x0 = candidate[f.x].xyz;
            float3 a = candidate[f.y].xyz - x0;
            float3 b = candidate[f.z].xyz - x0;
            float4 dm = face_dm_area[idx];

            float3 f0 = a * dm.x + b * dm.y;
            float3 f1 = a * dm.z + b * dm.w;
            float3 cr = cross(f0, f1);
            float det = dot(cr, cr);
            float ratio = sqrt(max(det, 1.0e-20f));

            float warp_s = (sim.aniso_params.x > 0.0f) ? sim.aniso_params.x : 1.0f;
            float weft_s = (sim.aniso_params.y > 0.0f) ? sim.aniso_params.y : 1.0f;
            float base_s = min(warp_s, weft_s);
            float mu_eff = sim.mu * base_s;
            float bulk_eff = sim.bulk * base_s;
            float deriv = (det < 1.0e-20f) ? (sim.stretch_slope * base_s)
                                           : ((bulk_eff * (ratio - 1.0f) - mu_eff) / (2.0f * ratio));
            float3 p0 = area * (mu_eff * f0 + (2.0f * deriv) * cross(f1, cr));
            float3 p1 = area * (mu_eff * f1 + (2.0f * deriv) * cross(cr, f0));

            float ku = sim.mu * max(warp_s - base_s, 0.0f);
            float kv = sim.mu * max(weft_s - base_s, 0.0f);
            if (ku > 0.0f) { float l0 = max(length(f0), 1.0e-6f); p0 += (area * ku * (1.0f - 1.0f / l0)) * f0; }
            if (kv > 0.0f) { float l1 = max(length(f1), 1.0e-6f); p1 += (area * kv * (1.0f - 1.0f / l1)) * f1; }

            float3 g1 = p0 * dm.x + p1 * dm.z;
            float3 g2 = p0 * dm.y + p1 * dm.w;

            float3 g_aero = float3(0.0f);
            if (sim.wind_vec.w > 0.0f) {
                float3 n_raw = cross(a, b);
                float n_len = length(n_raw);
                if (n_len > 1.0e-7f) {
                    float3 n_hat = n_raw / n_len;
                    float cur_area = 0.5f * n_len;
                    float3 v_face = (vel_curr[f.x].xyz + vel_curr[f.y].xyz + vel_curr[f.z].xyz) * (1.0f / 3.0f);
                    float3 v_rel = sim.wind_vec.xyz - v_face;
                    float v_mag = length(v_rel);
                    if (v_mag > 25.0f) v_rel *= (25.0f / v_mag);
                    float vn = dot(v_rel, n_hat);
                    float3 v_tan = v_rel - vn * n_hat;
                    float3 f_drag = (sim.wind_vec.w * cur_area * fabs(vn) * vn) * n_hat;
                    float3 f_lift = (sim.aniso_params.z * cur_area * min(v_mag, 25.0f)) * v_tan;
                    g_aero = -(1.0f / 3.0f) * (f_drag + f_lift);
                }
            }

            add_grad_vec3(grad_acc, f.x, -g1 - g2 + g_aero);
            add_grad_vec3(grad_acc, f.y, g1 + g_aero);
            add_grad_vec3(grad_acc, f.z, g2 + g_aero);
        }
    }

    if (idx < sim.num_hinges) {
        float hw = hinge_weight[idx];
        if (hw > 0.0f) {
            uint4 h = hinges[idx];
            float3 x0 = candidate[h.x].xyz, x1 = candidate[h.y].xyz;
            float3 x2 = candidate[h.z].xyz, x3 = candidate[h.w].xyz;
            float3 a = x2 - x0, b = x3 - x0, c = x3 - x1, d = x2 - x1;
            float3 first = cross(a, b), second = cross(c, d), edge = x3 - x2;
            float al = length(first), bl = length(second), el = length(edge);
            if (al >= 1.0e-6f && bl >= 1.0e-6f && el >= 1.0e-6f) {
                float3 n1 = first / al, n2 = second / bl, t = edge / el;
                float3 cr = cross(n1, n2);
                float ca = dot(n1, n2), sa = dot(t, cr);
                float angle = atan2(sa, ca);
                float sc = hw * angle / max(ca * ca + sa * sa, 1.0e-12f);
                float dc = -sa * sc, ds = ca * sc;
                float3 g1 = normal_deriv(n1, al, dc * n2 + ds * cross(n2, t));
                float3 g2 = normal_deriv(n2, bl, dc * n1 + ds * cross(t, n1));
                float3 ge = normal_deriv(t, el, ds * cr);
                float3 ga = cross(b, g1), gb = cross(g1, a);
                float3 gc = cross(d, g2), gd = cross(g2, c);
                add_grad_vec3(grad_acc, h.x, -ga - gb);
                add_grad_vec3(grad_acc, h.y, -gc - gd);
                add_grad_vec3(grad_acc, h.z, ga + gd - ge);
                add_grad_vec3(grad_acc, h.w, gb + gc + ge);
            }
        }
    }
}

kernel void tet_elastic_grad(
    constant TetParams& tp [[buffer(0)]],
    device const uint4* tets [[buffer(1)]],
    device const float4* tet_dm_inv [[buffer(2)]],
    device const float4* tet_mat [[buffer(3)]],
    device const float4* candidate [[buffer(4)]],
    device atomic_uint* grad_acc [[buffer(5)]],
    uint ti [[thread_position_in_grid]]
) {
    if (ti >= tp.num_tets) return;
    uint4 t = tets[ti];
    float3 x0 = candidate[t.x].xyz;
    float3 d1 = candidate[t.y].xyz - x0;
    float3 d2 = candidate[t.z].xyz - x0;
    float3 d3 = candidate[t.w].xyz - x0;
    float3 r0 = tet_dm_inv[ti * 3u + 0u].xyz;
    float3 r1 = tet_dm_inv[ti * 3u + 1u].xyz;
    float3 r2 = tet_dm_inv[ti * 3u + 2u].xyz;
    float3 f0 = d1 * r0.x + d2 * r1.x + d3 * r2.x;
    float3 f1 = d1 * r0.y + d2 * r1.y + d3 * r2.y;
    float3 f2 = d1 * r0.z + d2 * r1.z + d3 * r2.z;
    float3 c0 = cross(f1, f2), c1 = cross(f2, f0), c2 = cross(f0, f1);
    float J = dot(f0, c0);
    float4 mat = tet_mat[ti];
    float vol = mat.x, mu = mat.y, lam = mat.z;
    float scale_j = lam * (J - 1.0f - mu / max(lam, 1.0e-6f));
    float3 p0 = vol * (mu * f0 + scale_j * c0);
    float3 p1 = vol * (mu * f1 + scale_j * c1);
    float3 p2 = vol * (mu * f2 + scale_j * c2);
    float3 g1 = p0 * r0.x + p1 * r0.y + p2 * r0.z;
    float3 g2 = p0 * r1.x + p1 * r1.y + p2 * r1.z;
    float3 g3 = p0 * r2.x + p1 * r2.y + p2 * r2.z;
    add_grad_vec3(grad_acc, t.x, -g1 - g2 - g3);
    add_grad_vec3(grad_acc, t.y, g1);
    add_grad_vec3(grad_acc, t.z, g2);
    add_grad_vec3(grad_acc, t.w, g3);
}

// ============================================================================
// TINY-NEDO V2 NEURAL OPTIMIZER KERNELS (Native Apple Silicon SIMD + SRAM)
// ============================================================================

// STAGE 1: nedo_reduce using hardware simd_max / simd_sum (2 barriers total!)
kernel void nedo_reduce(
    constant NedoUniforms& u [[buffer(0)]],
    device const float4* grad_in [[buffer(1)]],
    device float4* raw_grad [[buffer(2)]],
    device float4* reduce_stats [[buffer(3)]],
    device atomic_int* pool_acc [[buffer(4)]],
    device atomic_int* coarse_acc [[buffer(5)]],
    uint i [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint wid [[threadgroup_position_in_grid]],
    uint sg_lane [[thread_index_in_simdgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float tg_peak[2];
    threadgroup float tg_free[2];
    threadgroup float tg_sq[2];

    if (wid == 0u && tid < W) {
        atomic_store_explicit(&pool_acc[tid], 0, memory_order_relaxed);
    }
    uint c_total = u.num_clusters * W;
    uint stride = max(u.num_reduce_parts * WG_SIZE, WG_SIZE);
    for (uint ci = i; ci < c_total; ci += stride) {
        atomic_store_explicit(&coarse_acc[ci], 0, memory_order_relaxed);
    }

    float3 g = float3(0.0f);
    float is_free = 0.0f;
    if (i < u.num_verts) {
        float4 g4 = grad_in[i];
        if (g4.w < 0.5f) { g = g4.xyz; is_free = 1.0f; }
        raw_grad[i] = float4(g, g4.w);
    }

    float3 ag = fabs(g);
    float sp = simd_max(max(ag.x, max(ag.y, ag.z)));
    float sf = simd_sum(is_free);
    if (sg_lane == 0u) { tg_peak[sg_id] = sp; tg_free[sg_id] = sf; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float block_peak = max(tg_peak[0], tg_peak[1]);
    float inv_p = (block_peak > 0.0f) ? (1.0f / block_peak) : 1.0f;
    float3 gs = g * inv_p;
    float ssq = simd_sum(dot(gs, gs));
    if (sg_lane == 0u) { tg_sq[sg_id] = ssq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        reduce_stats[wid] = float4(block_peak, tg_sq[0] + tg_sq[1], tg_free[0] + tg_free[1], 0.0f);
    }
}

// STAGE 2: nedo_encode (3.0 KB half SRAM cache)
kernel void nedo_encode(
    constant NedoUniforms& u [[buffer(0)]],
    device const half* weights [[buffer(1)]],
    device const float4* raw_grad [[buffer(2)]],
    device const float4* last_grad [[buffer(3)]],
    device const float4* last_update [[buffer(4)]],
    device const float4* log_scale [[buffer(5)]],
    device const float4* reduce_stats [[buffer(6)]],
    device float* h0_buf [[buffer(7)]],
    device float* v_buf [[buffer(8)]],
    uint i [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup half tg_s1[1536];
    threadgroup float tg_rms;

    for (uint idx = tid; idx < 1536u; idx += WG_SIZE) {
        tg_s1[idx] = weights[idx];
    }
    if (tid == 0u) {
        float g_peak = 0.0f, total_free = 0.0f;
        for (uint p = 0u; p < u.num_reduce_parts; ++p) {
            float4 st = reduce_stats[p];
            g_peak = max(g_peak, st.x);
            total_free += st.z;
        }
        float inv_gp = (g_peak > 0.0f) ? (1.0f / g_peak) : 1.0f;
        float sq_sum = 0.0f;
        for (uint p = 0u; p < u.num_reduce_parts; ++p) {
            float4 st = reduce_stats[p];
            float r = st.x * inv_gp;
            sq_sum += st.y * (r * r);
        }
        float mean_sq = sq_sum / max(3.0f * total_free, 1.0f);
        tg_rms = max(g_peak * sqrt(max(mean_sq, TINY_F32)), TINY_F32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i >= u.num_verts) return;
    float inv_rms = 1.0f / tg_rms;
    float4 rg = raw_grad[i];
    bool is_free = rg.w < 0.5f;
    float3 lg = is_free ? last_grad[i].xyz : float3(0.0f);
    float3 lu = is_free ? last_update[i].xyz : float3(0.0f);
    float3 inv_scale = 1.0f / max(exp(log_scale[0].xyz), float3(TINY_F32));

    float f[9];
    f[0] = soft_clip(rg.x * inv_rms); f[1] = soft_clip(rg.y * inv_rms); f[2] = soft_clip(rg.z * inv_rms);
    f[3] = soft_clip(lg.x * inv_rms); f[4] = soft_clip(lg.y * inv_rms); f[5] = soft_clip(lg.z * inv_rms);
    f[6] = soft_clip(lu.x * inv_scale.x); f[7] = soft_clip(lu.y * inv_scale.y); f[8] = soft_clip(lu.z * inv_scale.z);

    float h1[32];
    for (uint o = 0u; o < W; ++o) {
        float acc = float(tg_s1[OFF_B1 + o]);
        for (uint k = 0u; k < 9u; ++k) acc = fma(f[k], float(tg_s1[OFF_W1 + k * W + o]), acc);
        h1[o] = silu(acc);
    }

    float h0[32];
    float mean = 0.0f;
    for (uint o = 0u; o < W; ++o) {
        float acc = float(tg_s1[OFF_B2 + o]);
        for (uint k = 0u; k < W; ++k) acc = fma(h1[k], float(tg_s1[OFF_W2 + k * W + o]), acc);
        h0[o] = acc;
        mean += acc;
    }
    mean *= (1.0f / 32.0f);
    float var_sum = 0.0f;
    for (uint o = 0u; o < W; ++o) { float d = h0[o] - mean; var_sum = fma(d, d, var_sum); }
    float inv_std = rsqrt(var_sum * (1.0f / 32.0f) + NORM_EPS);

    uint base = i * W;
    for (uint o = 0u; o < W; ++o) {
        float val = h0[o];
        h0_buf[base + o] = val;
        v_buf[base + o] = fma((val - mean) * inv_std, float(tg_s1[OFF_GAMMA1 + o]), float(tg_s1[OFF_BETA1 + o]));
    }
}

kernel void nedo_restrict(
    constant NedoUniforms& u [[buffer(0)]],
    device const uint* cluster_id [[buffer(1)]],
    device const float* v_buf [[buffer(2)]],
    device atomic_int* coarse_acc [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= u.num_verts) return;
    uint cid = cluster_id[i];
    uint v_base = i * W, c_base = cid * W;
    for (uint o = 0u; o < W; ++o) {
        atomic_fetch_add_explicit(&coarse_acc[c_base + o], int(rint(v_buf[v_base + o] * POOL_SCALE)), memory_order_relaxed);
    }
}

kernel void nedo_coarse1(
    constant NedoUniforms& u [[buffer(0)]],
    device const half* weights [[buffer(1)]],
    device const float* cluster_inv_size [[buffer(2)]],
    device const uint* coarse_row_ptr [[buffer(3)]],
    device const uint* coarse_neighbors [[buffer(4)]],
    device const atomic_int* coarse_acc [[buffer(5)]],
    device float* coarse_h [[buffer(6)]],
    uint c [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup half tg_wc1[1056];
    for (uint idx = tid; idx < 1056u; idx += WG_SIZE) tg_wc1[idx] = weights[OFF_WC1_W + idx];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (c >= u.num_clusters) return;
    uint start = coarse_row_ptr[c], end = coarse_row_ptr[c + 1u];
    float inv_deg = 1.0f / float(max(end - start, 1u));
    float cm[32];
    for (uint o = 0u; o < W; ++o) cm[o] = 0.0f;
    for (uint e = start; e < end; ++e) {
        uint nb = coarse_neighbors[e];
        float sc = cluster_inv_size[nb] / POOL_SCALE;
        uint nb_base = nb * W;
        for (uint o = 0u; o < W; ++o) {
            cm[o] += float(atomic_load_explicit(&coarse_acc[nb_base + o], memory_order_relaxed)) * sc;
        }
    }
    for (uint o = 0u; o < W; ++o) cm[o] *= inv_deg;
    uint out_base = c * W;
    for (uint o = 0u; o < W; ++o) {
        float acc = float(tg_wc1[1024u + o]);
        for (uint k = 0u; k < W; ++k) acc = fma(cm[k], float(tg_wc1[k * W + o]), acc);
        coarse_h[out_base + o] = silu(acc);
    }
}

kernel void nedo_coarse2(
    constant NedoUniforms& u [[buffer(0)]],
    device const half* weights [[buffer(1)]],
    device const uint* coarse_row_ptr [[buffer(2)]],
    device const uint* coarse_neighbors [[buffer(3)]],
    device const float* coarse_h [[buffer(4)]],
    device float* coarse_out [[buffer(5)]],
    uint c [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup half tg_wc2[1056];
    for (uint idx = tid; idx < 1056u; idx += WG_SIZE) tg_wc2[idx] = weights[OFF_WC2_W + idx];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (c >= u.num_clusters) return;
    uint start = coarse_row_ptr[c], end = coarse_row_ptr[c + 1u];
    float inv_deg = 1.0f / float(max(end - start, 1u));
    float cm[32];
    for (uint o = 0u; o < W; ++o) cm[o] = 0.0f;
    for (uint e = start; e < end; ++e) {
        uint nb_base = coarse_neighbors[e] * W;
        for (uint o = 0u; o < W; ++o) cm[o] += coarse_h[nb_base + o];
    }
    for (uint o = 0u; o < W; ++o) cm[o] *= inv_deg;
    uint out_base = c * W;
    for (uint o = 0u; o < W; ++o) {
        float acc = float(tg_wc2[1024u + o]);
        for (uint k = 0u; k < W; ++k) acc = fma(cm[k], float(tg_wc2[k * W + o]), acc);
        coarse_out[out_base + o] = acc;
    }
}

kernel void nedo_prolong(
    constant NedoUniforms& u [[buffer(0)]],
    device const uint* cluster_id [[buffer(1)]],
    device float* h0_buf [[buffer(2)]],
    device const float* coarse_out [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= u.num_verts) return;
    uint v_base = i * W, c_base = cluster_id[i] * W;
    for (uint o = 0u; o < W; ++o) h0_buf[v_base + o] += coarse_out[c_base + o];
}

// ============================================================================
// STAGE 3A: Scalar Threadgroup SRAM + simd_sum (12.8 KB SRAM, 0 pool barriers!)
// ============================================================================
kernel void nedo_update_scalar(
    constant NedoUniforms& u [[buffer(0)]],
    device const half* weights [[buffer(1)]],
    device const uint* csr_row_ptr [[buffer(2)]],
    device const uint* csr_neighbors [[buffer(3)]],
    device const float* h0_buf [[buffer(4)]],
    device const float* v_buf [[buffer(5)]],
    device float4* dir_buf [[buffer(6)]],
    device atomic_int* pool_acc [[buffer(7)]],
    uint i [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg_lane [[thread_index_in_simdgroup]]
) {
    threadgroup half tg_s3[6436];
    for (uint idx = tid; idx < S3_COUNT; idx += WG_SIZE) {
        tg_s3[idx] = weights[S3_BASE + idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float h_ln[32];
    for (uint c = 0u; c < W; ++c) h_ln[c] = 0.0f;

    if (i < u.num_verts) {
        uint start = csr_row_ptr[i], end = csr_row_ptr[i + 1u];
        float inv_deg = 1.0f / float(max(end - start, 1u));
        float m[32];
        for (uint c = 0u; c < W; ++c) m[c] = 0.0f;
        for (uint e = start; e < end; ++e) {
            uint nb_base = csr_neighbors[e] * W;
            for (uint c = 0u; c < W; ++c) m[c] += v_buf[nb_base + c];
        }
        for (uint c = 0u; c < W; ++c) m[c] *= inv_deg;

        uint base = i * W;
        float r[32], r_mean = 0.0f;
        for (uint o = 0u; o < W; ++o) {
            float acc = h0_buf[base + o] + float(tg_s3[OFF_PROJ_B + o]);
            for (uint k = 0u; k < W; ++k) acc = fma(m[k], float(tg_s3[OFF_PROJ_W + k * W + o]), acc);
            r[o] = acc; r_mean += acc;
        }
        r_mean *= (1.0f / 32.0f);
        float r_var = 0.0f;
        for (uint o = 0u; o < W; ++o) { float d = r[o] - r_mean; r_var = fma(d, d, r_var); }
        float r_inv_std = rsqrt(r_var * (1.0f / 32.0f) + NORM_EPS);
        float r_ln[32];
        for (uint o = 0u; o < W; ++o) r_ln[o] = (r[o] - r_mean) * r_inv_std;

        float mid[64];
        for (uint o = 0u; o < HIDDEN; ++o) {
            float acc = float(tg_s3[OFF_B3 + o]);
            for (uint k = 0u; k < W; ++k) acc = fma(r_ln[k], float(tg_s3[OFF_W3 + k * HIDDEN + o]), acc);
            mid[o] = gelu(acc);
        }

        float h_out[32], h_mean = 0.0f;
        for (uint o = 0u; o < W; ++o) {
            float acc = r[o] + float(tg_s3[OFF_B4 + o]);
            for (uint k = 0u; k < HIDDEN; ++k) acc = fma(mid[k], float(tg_s3[OFF_W4 + k * W + o]), acc);
            h_out[o] = acc; h_mean += acc;
        }
        h_mean *= (1.0f / 32.0f);
        float h_var = 0.0f;
        for (uint o = 0u; o < W; ++o) { float d = h_out[o] - h_mean; h_var = fma(d, d, h_var); }
        float h_inv_std = rsqrt(h_var * (1.0f / 32.0f) + NORM_EPS);
        for (uint o = 0u; o < W; ++o) h_ln[o] = (h_out[o] - h_mean) * h_inv_std;

        float dh[32];
        for (uint o = 0u; o < W; ++o) {
            float acc = float(tg_s3[OFF_D1_B + o]);
            for (uint k = 0u; k < W; ++k) acc = fma(h_ln[k], float(tg_s3[OFF_D1_W + k * W + o]), acc);
            dh[o] = silu(acc);
        }
        float3 d3 = float3(float(tg_s3[OFF_D2_B]), float(tg_s3[OFF_D2_B + 1u]), float(tg_s3[OFF_D2_B + 2u]));
        for (uint k = 0u; k < W; ++k) {
            float v = dh[k];
            uint row = OFF_D2_W + k * 4u;
            d3.x = fma(v, float(tg_s3[row]), d3.x);
            d3.y = fma(v, float(tg_s3[row + 1u]), d3.y);
            d3.z = fma(v, float(tg_s3[row + 2u]), d3.z);
        }
        dir_buf[i] = float4(safe_tanh(d3.x), safe_tanh(d3.y), safe_tanh(d3.z), 1.0f);
    }

    for (uint c = 0u; c < W; ++c) {
        float s = simd_sum(h_ln[c]);
        if (sg_lane == 0u) {
            atomic_fetch_add_explicit(&pool_acc[c], int(rint(s * POOL_SCALE)), memory_order_relaxed);
        }
    }
}

// ============================================================================
// STAGE 3B: Apple Silicon Hardware `simdgroup_matrix` FP16->FP32 MMA Kernel!
//   - Dispatch: ceil(N / 64) threadgroups x 32 threads (1 SIMD-group/TG)
//   - Loads Stage-3 weights ONCE per 64 vertices (same as scalar!), then loops
//     over 8 batches of 8 vertices using hardware `simdgroup_half8x8` -> `float8x8`
//   - Total threadgroup SRAM = 15,944 B (< 16 KB -> 2x M1 TG residency!)
// ============================================================================
kernel void nedo_update_mma(
    constant NedoUniforms& u [[buffer(0)]],
    device const half* weights [[buffer(1)]],
    device const uint* csr_row_ptr [[buffer(2)]],
    device const uint* csr_neighbors [[buffer(3)]],
    device const float* h0_buf [[buffer(4)]],
    device const float* v_buf [[buffer(5)]],
    device float4* dir_buf [[buffer(6)]],
    device atomic_int* pool_acc [[buffer(7)]],
    uint wid [[threadgroup_position_in_grid]],
    uint sg_lane [[thread_index_in_simdgroup]]
) {
    threadgroup half tg_s3[6436];         // 12,872 B: all Stage-3 weights loaded ONCE per 64 verts
    threadgroup half tg_in[8 * 64];       //  1,024 B: half activations for 8 verts
    threadgroup float tg_out[8 * 64];     //  2,048 B: float MMA outputs (total = 15,944 B < 16 KB!)

    for (uint idx = sg_lane; idx < S3_COUNT; idx += 32u) {
        tg_s3[idx] = weights[S3_BASE + idx];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint v_loc = sg_lane >> 2u;   // 0..7
    uint sub = sg_lane & 3u;      // 0..3 (8 channels each)
    uint ch0 = sub * 8u;
    uint ch16 = sub * 16u;

    float pool_local[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (uint batch = 0u; batch < 8u; ++batch) {
        uint v_base_batch = wid * 64u + batch * 8u;
        if (v_base_batch >= u.num_verts) break;
        uint v_global = v_base_batch + v_loc;
        bool valid = v_global < u.num_verts;

        // 1. Gather 1-ring CSR message -> tg_in[8x32]
        float m8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (valid) {
            uint start = csr_row_ptr[v_global], end = csr_row_ptr[v_global + 1u];
            float inv_deg = 1.0f / float(max(end - start, 1u));
            for (uint e = start; e < end; ++e) {
                uint nb_base = csr_neighbors[e] * W + ch0;
                for (uint j = 0u; j < 8u; ++j) m8[j] += v_buf[nb_base + j];
            }
            for (uint j = 0u; j < 8u; ++j) tg_in[v_loc * 32u + ch0 + j] = half(m8[j] * inv_deg);
        } else {
            for (uint j = 0u; j < 8u; ++j) tg_in[v_loc * 32u + ch0 + j] = half(0.0h);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 2. MMA #1: m[8x32] * PROJ_W[32x32] -> tg_out[8x32]
        for (uint nb = 0u; nb < 4u; ++nb) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kb = 0u; kb < 32u; kb += 8u) {
                simdgroup_half8x8 A, B;
                simdgroup_load(A, &tg_in[kb], 32);
                simdgroup_load(B, &tg_s3[OFF_PROJ_W + kb * 32u + nb * 8u], 32);
                simdgroup_multiply_accumulate(acc, A, B, acc);
            }
            simdgroup_store(acc, &tg_out[nb * 8u], 32);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Residual r (kept in registers!) + LayerNorm -> tg_in[8x32]
        float r8[8];
        float sum8 = 0.0f;
        uint v_base = valid ? (v_global * W + ch0) : 0u;
        for (uint j = 0u; j < 8u; ++j) {
            float h0v = valid ? h0_buf[v_base + j] : 0.0f;
            float val = h0v + float(tg_s3[OFF_PROJ_B + ch0 + j]) + tg_out[v_loc * 32u + ch0 + j];
            r8[j] = val;
            sum8 += val;
        }
        sum8 += simd_shuffle_xor(sum8, 1);
        sum8 += simd_shuffle_xor(sum8, 2);
        float r_mean = sum8 * (1.0f / 32.0f);
        float var8 = 0.0f;
        for (uint j = 0u; j < 8u; ++j) { float d = r8[j] - r_mean; var8 = fma(d, d, var8); }
        var8 += simd_shuffle_xor(var8, 1);
        var8 += simd_shuffle_xor(var8, 2);
        float r_inv_std = rsqrt(var8 * (1.0f / 32.0f) + NORM_EPS);
        for (uint j = 0u; j < 8u; ++j) {
            tg_in[v_loc * 32u + ch0 + j] = half((r8[j] - r_mean) * r_inv_std);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 3. MMA #2: r_ln[8x32] * W3[32x64] -> tg_out[8x64]
        for (uint nb = 0u; nb < 8u; ++nb) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kb = 0u; kb < 32u; kb += 8u) {
                simdgroup_half8x8 A, B;
                simdgroup_load(A, &tg_in[kb], 32);
                simdgroup_load(B, &tg_s3[OFF_W3 + kb * 64u + nb * 8u], 64);
                simdgroup_multiply_accumulate(acc, A, B, acc);
            }
            simdgroup_store(acc, &tg_out[nb * 8u], 64);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0u; j < 16u; ++j) {
            float z = tg_out[v_loc * 64u + ch16 + j] + float(tg_s3[OFF_B3 + ch16 + j]);
            tg_in[v_loc * 64u + ch16 + j] = half(gelu(z));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 4. MMA #3: mid[8x64] * W4[64x32] -> tg_out[8x32]
        for (uint nb = 0u; nb < 4u; ++nb) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kb = 0u; kb < 64u; kb += 8u) {
                simdgroup_half8x8 A, B;
                simdgroup_load(A, &tg_in[kb], 64);
                simdgroup_load(B, &tg_s3[OFF_W4 + kb * 32u + nb * 8u], 32);
                simdgroup_multiply_accumulate(acc, A, B, acc);
            }
            simdgroup_store(acc, &tg_out[nb * 8u], 32);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Residual h_out (using r8 from registers!) + LayerNorm
        float ho8[8], hsum8 = 0.0f;
        for (uint j = 0u; j < 8u; ++j) {
            float val = r8[j] + float(tg_s3[OFF_B4 + ch0 + j]) + tg_out[v_loc * 32u + ch0 + j];
            ho8[j] = val; hsum8 += val;
        }
        hsum8 += simd_shuffle_xor(hsum8, 1);
        hsum8 += simd_shuffle_xor(hsum8, 2);
        float h_mean = hsum8 * (1.0f / 32.0f);
        float hvar8 = 0.0f;
        for (uint j = 0u; j < 8u; ++j) { float d = ho8[j] - h_mean; hvar8 = fma(d, d, hvar8); }
        hvar8 += simd_shuffle_xor(hvar8, 1);
        hvar8 += simd_shuffle_xor(hvar8, 2);
        float h_inv_std = rsqrt(hvar8 * (1.0f / 32.0f) + NORM_EPS);

        for (uint j = 0u; j < 8u; ++j) {
            float v = valid ? ((ho8[j] - h_mean) * h_inv_std) : 0.0f;
            pool_local[j] += v;
            tg_in[v_loc * 32u + ch0 + j] = half(v);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 5. MMA #4: h_ln[8x32] * D1_W[32x32] -> tg_out[8x32]
        for (uint nb = 0u; nb < 4u; ++nb) {
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kb = 0u; kb < 32u; kb += 8u) {
                simdgroup_half8x8 A, B;
                simdgroup_load(A, &tg_in[kb], 32);
                simdgroup_load(B, &tg_s3[OFF_D1_W + kb * 32u + nb * 8u], 32);
                simdgroup_multiply_accumulate(acc, A, B, acc);
            }
            simdgroup_store(acc, &tg_out[nb * 8u], 32);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float3 d3 = float3(0.0f);
        for (uint j = 0u; j < 8u; ++j) {
            float dhv = silu(tg_out[v_loc * 32u + ch0 + j] + float(tg_s3[OFF_D1_B + ch0 + j]));
            uint row = OFF_D2_W + (ch0 + j) * 4u;
            d3.x = fma(dhv, float(tg_s3[row]), d3.x);
            d3.y = fma(dhv, float(tg_s3[row + 1u]), d3.y);
            d3.z = fma(dhv, float(tg_s3[row + 2u]), d3.z);
        }
        d3.x += simd_shuffle_xor(d3.x, 1); d3.x += simd_shuffle_xor(d3.x, 2);
        d3.y += simd_shuffle_xor(d3.y, 1); d3.y += simd_shuffle_xor(d3.y, 2);
        d3.z += simd_shuffle_xor(d3.z, 1); d3.z += simd_shuffle_xor(d3.z, 2);
        if (sub == 0u && valid) {
            d3 += float3(float(tg_s3[OFF_D2_B]), float(tg_s3[OFF_D2_B + 1u]), float(tg_s3[OFF_D2_B + 2u]));
            dir_buf[v_global] = float4(safe_tanh(d3.x), safe_tanh(d3.y), safe_tanh(d3.z), 1.0f);
        }
    }

    // One single global pool atomicAdd per 64 vertices!
    for (uint j = 0u; j < 8u; ++j) {
        float s = pool_local[j];
        s += simd_shuffle_xor(s, 4);
        s += simd_shuffle_xor(s, 8);
        s += simd_shuffle_xor(s, 16);
        if (v_loc == 0u) {
            atomic_fetch_add_explicit(&pool_acc[ch0 + j], int(rint(s * POOL_SCALE)), memory_order_relaxed);
        }
    }
}

// STAGE 4: nedo_finish
kernel void nedo_finish(
    constant NedoUniforms& u [[buffer(0)]],
    device const half* weights [[buffer(1)]],
    device const float4* raw_grad [[buffer(2)]],
    device float4* log_scale [[buffer(3)]],
    device float4* update_out [[buffer(4)]],
    device const float4* dir_buf [[buffer(5)]],
    device const atomic_int* pool_acc [[buffer(6)]],
    uint i [[thread_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint wid [[threadgroup_position_in_grid]]
) {
    threadgroup float3 tg_next_scale;
    if (tid == 0u) {
        float inv_n = 1.0f / (POOL_SCALE * float(max(u.num_verts, 1u)));
        float pooled[32];
        for (uint c = 0u; c < W; ++c) {
            pooled[c] = float(atomic_load_explicit(&pool_acc[c], memory_order_relaxed)) * inv_n;
        }
        float sh[32];
        for (uint o = 0u; o < W; ++o) {
            float acc = float(weights[OFF_S1_B + o]);
            for (uint k = 0u; k < W; ++k) acc = fma(pooled[k], float(weights[OFF_S1_W + k * W + o]), acc);
            sh[o] = silu(acc);
        }
        float3 z = float3(float(weights[OFF_S2_B]), float(weights[OFF_S2_B + 1u]), float(weights[OFF_S2_B + 2u]));
        for (uint k = 0u; k < W; ++k) {
            float v = sh[k];
            uint row = OFF_S2_W + k * 4u;
            z.x = fma(v, float(weights[row]), z.x);
            z.y = fma(v, float(weights[row + 1u]), z.y);
            z.z = fma(v, float(weights[row + 2u]), z.z);
        }
        float3 ctrl = float3(2.0f * safe_tanh(z.x * 0.5f) - 1.0f,
                             2.0f * safe_tanh(z.y * 0.5f) - 1.0f,
                             2.0f * safe_tanh(z.z * 0.5f) - 1.0f);
        float3 next_ls = clamp(log_scale[0].xyz + ctrl, float3(MIN_LOG_SCALE), float3(MAX_LOG_SCALE));
        if (wid == 0u) log_scale[1] = float4(next_ls, 0.0f);
        tg_next_scale = exp(next_ls);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (i < u.num_verts) {
        float free_mask = (raw_grad[i].w < 0.5f) ? 1.0f : 0.0f;
        float4 d = dir_buf[i];
        update_out[i] = float4(tg_next_scale * d.xyz * free_mask, free_mask);
    }
}

// ============================================================================
// PLANAR-DAT & STEP FINISH
// ============================================================================
inline float3 project_sdf_metal(float3 p_in, constant DatParams& dat, constant CapsuleSet& cap_set) {
    float3 prop = p_in;
    prop.y = max(prop.y, dat.floor_y);
    if (dat.sphere_r > 0.0f) {
        float3 rel = prop - dat.sphere_pos.xyz;
        float d = max(length(rel), 1.0e-6f);
        if (d < dat.sphere_r) prop = dat.sphere_pos.xyz + rel * (dat.sphere_r / d);
    }
    uint ncap = min(dat.num_capsules, 32u);
    for (uint ci = 0u; ci < ncap; ++ci) {
        Capsule cap = cap_set.caps[ci];
        float r = cap.p0_r.w;
        if (r > 0.0f) {
            float3 ab = cap.p1_pad.xyz - cap.p0_r.xyz;
            float ab2 = dot(ab, ab);
            float t = (ab2 > 1.0e-10f) ? clamp(dot(prop - cap.p0_r.xyz, ab) / ab2, 0.0f, 1.0f) : 0.0f;
            float3 q = cap.p0_r.xyz + t * ab;
            float3 rel = prop - q;
            float d = max(length(rel), 1.0e-6f);
            if (d < r) prop = q + rel * (r / d);
        }
    }
    return prop;
}

kernel void dat_init(constant DatParams& dat [[buffer(0)]], device atomic_uint* frac_u32 [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < dat.num_verts) atomic_store_explicit(&frac_u32[i], as_type<uint>(1.0f), memory_order_relaxed);
}

kernel void dat_apply_pred(
    constant DatParams& dat [[buffer(0)]],
    constant CapsuleSet& cap_set [[buffer(1)]],
    device const float4* pos_curr [[buffer(2)]],
    device const float4* vel_curr [[buffer(3)]],
    device float4* candidate [[buffer(4)]],
    device const float4* update_in [[buffer(5)]],
    device const atomic_uint* frac_u32 [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= dat.num_verts) return;
    float3 cur = pos_curr[i].xyz;
    bool pinned = vel_curr[i].w > 0.5f;
    float3 prop = cur;
    if (pinned) {
        prop = cur + update_in[i].xyz;
    } else {
        float t = as_type<float>(atomic_load_explicit(&frac_u32[i], memory_order_relaxed));
        float3 disp = update_in[i].xyz * t;
        float dlen = length(disp);
        if (dlen > dat.safe_radius && dat.safe_radius > 0.0f) disp *= (dat.safe_radius / dlen);
        prop = project_sdf_metal(cur + disp, dat, cap_set);
    }
    candidate[i] = float4(prop, vel_curr[i].w);
}

kernel void dat_apply_and_accept(
    constant DatParams& dat [[buffer(0)]],
    constant CapsuleSet& cap_set [[buffer(1)]],
    device const float4* pos_curr [[buffer(2)]],
    device const float4* vel_curr [[buffer(3)]],
    device float4* candidate [[buffer(4)]],
    device const float4* update_in [[buffer(5)]],
    device const float4* raw_grad [[buffer(6)]],
    device float4* last_grad [[buffer(7)]],
    device float4* last_update [[buffer(8)]],
    device const atomic_uint* frac_u32 [[buffer(9)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= dat.num_verts) return;
    float3 cur = candidate[i].xyz;
    bool pinned = vel_curr[i].w > 0.5f;
    float3 prop = cur;
    if (!pinned) {
        float t = as_type<float>(atomic_load_explicit(&frac_u32[i], memory_order_relaxed));
        float3 disp = update_in[i].xyz * t;
        float3 offset = cur - pos_curr[i].xyz;
        float3 next_off = offset + disp;
        float next_len = length(next_off);
        if (next_len > dat.safe_radius && dat.safe_radius > 0.0f) {
            disp = next_off * (dat.safe_radius / next_len) - offset;
        }
        prop = project_sdf_metal(cur + disp, dat, cap_set);
    }
    candidate[i] = float4(prop, vel_curr[i].w);
    last_grad[i] = raw_grad[i];
    last_update[i] = float4(prop - cur, 0.0f);
}

kernel void dat_commit_scale(device float4* log_scale [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0u) log_scale[0] = log_scale[1];
}

kernel void finish_step(
    constant DatParams& dat [[buffer(0)]],
    device float4* pos_curr [[buffer(1)]],
    device float4* vel_curr [[buffer(2)]],
    device const float4* candidate [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= dat.num_verts) return;
    float4 prev = pos_curr[i];
    float4 next = candidate[i];
    float3 v_new = (next.xyz - prev.xyz) / dat.dt;
    pos_curr[i] = float4(next.xyz, prev.w);
    vel_curr[i] = float4(v_new, vel_curr[i].w);
}

// ============================================================================
// Tiny-NeDO v3 — Level-2 Ultra-Coarse Super-Cluster V-Cycle Kernels (MSL)
// Slots cleanly between `nedo_coarse1` and `nedo_coarse2` (+4.2 KB FP16).
// ============================================================================
kernel void super_clear(
    constant SuperParams& sp [[buffer(0)]],
    device atomic_int* super_acc [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < sp.num_supers * W) {
        atomic_store_explicit(&super_acc[i], 0, memory_order_relaxed);
    }
}

kernel void super_restrict(
    constant SuperParams& sp [[buffer(0)]],
    device const uint* super_id [[buffer(1)]],
    device const float* coarse_h [[buffer(2)]],
    device atomic_int* super_acc [[buffer(3)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= sp.num_clusters) return;
    uint cb = c * W;
    uint sb = super_id[c] * W;
    for (uint o = 0u; o < W; ++o) {
        atomic_fetch_add_explicit(&super_acc[sb + o], int(rint(coarse_h[cb + o] * POOL_SCALE)), memory_order_relaxed);
    }
}

kernel void super_hop1(
    constant SuperParams& sp [[buffer(0)]],
    device const half* weights [[buffer(1)]],
    device const float* super_inv [[buffer(2)]],
    device const uint* super_row [[buffer(3)]],
    device const uint* super_nbr [[buffer(4)]],
    device const atomic_int* super_acc [[buffer(5)]],
    device float* super_h [[buffer(6)]],
    uint s [[thread_position_in_grid]]
) {
    if (s >= sp.num_supers) return;
    uint st = super_row[s], en = super_row[s + 1u];
    float inv_d = 1.0f / float(max(en - st, 1u));
    float sm[32];
    for (uint o = 0u; o < W; ++o) sm[o] = 0.0f;
    for (uint e = st; e < en; ++e) {
        uint nb = super_nbr[e];
        float sc = super_inv[nb] / POOL_SCALE;
        uint nbb = nb * W;
        for (uint o = 0u; o < W; ++o) {
            sm[o] += float(atomic_load_explicit(&super_acc[nbb + o], memory_order_relaxed)) * sc;
        }
    }
    for (uint o = 0u; o < W; ++o) sm[o] *= inv_d;
    uint ob = s * W;
    for (uint o = 0u; o < W; ++o) {
        float acc = float(weights[OFF_WS1_W + 1024u + o]);
        for (uint k = 0u; k < W; ++k) acc = fma(sm[k], float(weights[OFF_WS1_W + k * W + o]), acc);
        super_h[ob + o] = silu(acc);
    }
}

kernel void super_hop2(
    constant SuperParams& sp [[buffer(0)]],
    device const half* weights [[buffer(1)]],
    device const uint* super_row [[buffer(2)]],
    device const uint* super_nbr [[buffer(3)]],
    device const float* super_h [[buffer(4)]],
    device float* super_out [[buffer(5)]],
    uint s [[thread_position_in_grid]]
) {
    if (s >= sp.num_supers) return;
    uint st = super_row[s], en = super_row[s + 1u];
    float inv_d = 1.0f / float(max(en - st, 1u));
    float sm[32];
    for (uint o = 0u; o < W; ++o) sm[o] = 0.0f;
    for (uint e = st; e < en; ++e) {
        uint nbb = super_nbr[e] * W;
        for (uint o = 0u; o < W; ++o) sm[o] += super_h[nbb + o];
    }
    for (uint o = 0u; o < W; ++o) sm[o] *= inv_d;
    uint ob = s * W;
    for (uint o = 0u; o < W; ++o) {
        float acc = float(weights[OFF_WS2_W + 1024u + o]);
        for (uint k = 0u; k < W; ++k) acc = fma(sm[k], float(weights[OFF_WS2_W + k * W + o]), acc);
        super_out[ob + o] = acc;
    }
}

kernel void super_prolong(
    constant SuperParams& sp [[buffer(0)]],
    device const uint* super_id [[buffer(1)]],
    device float* coarse_h [[buffer(2)]],
    device const float* super_out [[buffer(3)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= sp.num_clusters) return;
    uint cb = c * W;
    uint sb = super_id[c] * W;
    for (uint o = 0u; o < W; ++o) coarse_h[cb + o] += super_out[sb + o];
}
