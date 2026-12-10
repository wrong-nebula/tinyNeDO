// ============================================================================
// Tiny-NeDO v3 — 64^3 3D Texture Voxel SDF Collider (`rgba16float`) (WGSL)
// ============================================================================
// Single hardware trilinear `textureSampleLevel(sdf_tex, sdf_samp, uvw, 0.0)`
// yields BOTH analytical unit normal (rgb) AND signed distance (a) in O(1)
// for arbitrary complex static meshes (torus knots, statues, chairs, terrain).
// Uses only 3-4 storage buffers (<= 8 guaranteed WebGPU limit).
// ============================================================================

struct VoxelSdfParams {
    bmin: vec4<f32>,      // xyz = world AABB min, w = active (>0.5)
    inv_size: vec4<f32>,  // xyz = 1 / (bmax - bmin), w = dt
    contact: vec4<f32>,   // x = contact_r, y = sdf_k, z = friction, w = num_verts (as f32)
};

@group(0) @binding(0) var<uniform> vsdf: VoxelSdfParams;
@group(0) @binding(1) var sdf_tex: texture_3d<f32>;
@group(0) @binding(2) var sdf_samp: sampler;
@group(0) @binding(3) var<storage, read> pos_curr: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> candidate: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> vel_curr: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> grad_acc: array<atomic<u32>>; // 8 u32 per vertex

// Fixed-point gradient scatter, the same as grad_fix_add in physics_grad.wgsl (which
// explains it): grad_acc holds 8 u32 per vertex (lo.xyz, flags, hi.xyz, unused), and
// grad_resolve adds the exact sum to the vertex term after every scatter of the iteration.
const GRAD_FIX_LIMIT_v: f32 = 16777216.0;

fn grad_fix_add_v(word: u32, c: f32) {
    if (c == 0.0) { return; }
    let m = abs(c);
    if (!(m < GRAD_FIX_LIMIT_v)) {
        atomicOr(&grad_acc[(word & ~7u) + 3u], 1u);
        return;
    }
    let hm = floor(m);
    var lo = u32(round((m - hm) * 4294967296.0));
    var hi = u32(hm);
    if (c < 0.0) {
        hi = ~hi + select(0u, 1u, lo == 0u);
        lo = 0u - lo;
    }
    let old = atomicAdd(&grad_acc[word], lo);
    let dh = hi + select(0u, 1u, old > ~lo);
    if (dh != 0u) { atomicAdd(&grad_acc[word + 4u], dh); }
}

@compute @workgroup_size(64)
fn voxel_sdf_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let nverts = u32(vsdf.contact.w);
    if (vsdf.bmin.w < 0.5 || i >= nverts) { return; }

    let x = candidate[i].xyz;
    let uvw = (x - vsdf.bmin.xyz) * vsdf.inv_size.xyz;
    if (any(uvw < vec3<f32>(0.01)) || any(uvw > vec3<f32>(0.99))) { return; }

    let s4 = textureSampleLevel(sdf_tex, sdf_samp, uvw, 0.0);
    let dist = s4.w;
    let pen = max(vsdf.contact.x - dist, 0.0);
    if (pen <= 0.0) { return; }

    let n_len = length(s4.xyz);
    if (n_len < 1.0e-5) { return; }
    let n = s4.xyz / n_len;

    let load = 3.0 * vsdf.contact.y * pen * pen;
    var g = -load * n;
    let rel_u = x - pos_curr[i].xyz;
    let u_t = rel_u - dot(rel_u, n) * n;
    let s = length(u_t);
    let eps = max(0.01 * vsdf.inv_size.w, 1.0e-6);
    if (s > 1.0e-8 && vsdf.contact.z > 0.0) {
        let dpsi = select(1.0, (2.0 * s) / eps - (s * s) / (eps * eps), s < eps);
        g += (vsdf.contact.z * load * dpsi / s) * u_t;
    }

    let base = i * 8u;
    grad_fix_add_v(base + 0u, g.x);
    grad_fix_add_v(base + 1u, g.y);
    grad_fix_add_v(base + 2u, g.z);
}

@compute @workgroup_size(64)
fn voxel_sdf_project(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let nverts = u32(vsdf.contact.w);
    if (vsdf.bmin.w < 0.5 || i >= nverts || vel_curr[i].w > 0.5) { return; }

    let p = candidate[i].xyz;
    let uvw = (p - vsdf.bmin.xyz) * vsdf.inv_size.xyz;
    if (any(uvw < vec3<f32>(0.01)) || any(uvw > vec3<f32>(0.99))) { return; }

    let s4 = textureSampleLevel(sdf_tex, sdf_samp, uvw, 0.0);
    if (s4.w < 0.0) {
        let n_len = length(s4.xyz);
        if (n_len > 1.0e-5) {
            candidate[i] = vec4<f32>(p - s4.w * (s4.xyz / n_len), candidate[i].w);
        }
    }
}
