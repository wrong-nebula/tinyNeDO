// ============================================================================
// Tiny-NeDO v3 — GPU Mesh-to-3D-Voxel-SDF Baker (`64^3 rgba16float`, WGSL)
// ============================================================================
// Bakes ANY uploaded .glb / .obj triangle mesh into a hardware-filterable
// `64^3` `rgba16float` 3D texture storing `(nx, ny, nz, signed_dist)` directly
// on GPU in milliseconds — ready for O(1) trilinear lookup in `voxel_sdf.wgsl`.
// ============================================================================

struct BakeParams {
    bmin: vec4<f32>,       // xyz = world AABB min, w = pad
    voxel_sz: vec4<f32>,   // xyz = (bmax - bmin) / res, w = pad
    res: u32,
    num_tris: u32,
    _p0: u32,
    batch_flags: u32, // bit 0: resume, bit 1: more triangles follow
};

@group(0) @binding(0) var<uniform> bp: BakeParams;
@group(0) @binding(1) var<storage, read> tri_verts: array<vec4<f32>>; // 3 vec4 per tri: a, b, c
@group(0) @binding(2) var sdf_out: texture_storage_3d<rgba16float, write>;

// Exact closest point on triangle (a, b, c) to query point p (Ericson RTCD)
fn closest_pt_tri(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { return a; }

    let bp_v = p - b;
    let d3 = dot(ab, bp_v);
    let d4 = dot(ac, bp_v);
    if (d3 >= 0.0 && d4 <= d3) { return b; }

    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        let v = d1 / max(d1 - d3, 1.0e-12);
        return a + v * ab;
    }

    let cp = p - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { return c; }

    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        let w = d2 / max(d2 - d6, 1.0e-12);
        return a + w * ac;
    }

    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        let w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1.0e-12);
        return b + w * (c - b);
    }

    let denom = 1.0 / max(va + vb + vc, 1.0e-12);
    let v = vb * denom;
    let w = vc * denom;
    return a + ab * v + ac * w;
}

// Solid angle of triangle (a,b,c) viewed from p for exact generalized winding number!
fn tri_solid_angle(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> f32 {
    let va = a - p;
    let vb = b - p;
    let vc = c - p;
    let la = length(va);
    let lb = length(vb);
    let lc = length(vc);
    let num = dot(va, cross(vb, vc));
    let den = la * lb * lc + dot(va, vb) * lc + dot(vb, vc) * la + dot(vc, va) * lb;
    return 2.0 * atan2(num, den);
}

struct BakeState {
    best_q: vec3<f32>, best_d2: f32,
    best_fn: vec3<f32>, solid_sum: f32,
};
@group(0) @binding(3) var<storage, read_write> partial: array<BakeState>;

fn empty_state() -> BakeState {
    return BakeState(vec3<f32>(0.0), 1.0e20, vec3<f32>(0.0, 1.0, 0.0), 0.0);
}

fn accumulate(p: vec3<f32>, previous: BakeState) -> BakeState {
    var best_d2 = previous.best_d2;
    var best_q = previous.best_q;
    var best_fn = previous.best_fn;
    var solid_sum = previous.solid_sum;

    for (var ti: u32 = 0u; ti < bp.num_tris; ti++) {
        let base = ti * 3u;
        let a = tri_verts[base + 0u].xyz;
        let b = tri_verts[base + 1u].xyz;
        let c = tri_verts[base + 2u].xyz;
        let q = closest_pt_tri(p, a, b, c);
        let diff = p - q;
        let d2 = dot(diff, diff);
        if (d2 < best_d2) {
            best_d2 = d2;
            best_q = q;
            let cr = cross(b - a, c - a);
            let cl = length(cr);
            if (cl > 1.0e-10) { best_fn = cr / cl; }
        }
        solid_sum += tri_solid_angle(p, a, b, c);
    }

    return BakeState(best_q, best_d2, best_fn, solid_sum);
}

fn store_sdf(gid: vec3<u32>, p: vec3<f32>, state: BakeState) {
    // Generalized winding number w = solid_sum / (4*pi); |w| > 0.5 => strictly inside!
    let winding = abs(state.solid_sum) * (1.0 / 12.566370614);
    let inside = winding > 0.5;
    let dist = sqrt(max(state.best_d2, 0.0));
    let signed_d = select(dist, -dist, inside);

    var n = state.best_fn;
    if (dist > 1.0e-5) {
        let dir = (p - state.best_q) / dist;
        n = select(dir, -dir, inside);
    }
    textureStore(sdf_out, vec3<i32>(gid), vec4<f32>(n, signed_d));
}

@compute @workgroup_size(4, 4, 4)
fn bake_mesh_sdf(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= bp.res || gid.y >= bp.res || gid.z >= bp.res) { return; }

    let p = bp.bmin.xyz + (vec3<f32>(gid) + vec3<f32>(0.5)) * bp.voxel_sz.xyz;
    store_sdf(gid, p, accumulate(p, empty_state()));
}

// Each invocation owns one voxel. Only the final batch writes the live texture.
@compute @workgroup_size(4, 4, 4)
fn bake_mesh_sdf_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (any(gid >= vec3<u32>(bp.res))) { return; }
    let i = gid.x + bp.res * (gid.y + bp.res * gid.z);
    let p = bp.bmin.xyz + (vec3<f32>(gid) + vec3<f32>(0.5)) * bp.voxel_sz.xyz;
    var state = empty_state();
    if ((bp.batch_flags & 1u) != 0u) { state = partial[i]; }
    state = accumulate(p, state);
    if ((bp.batch_flags & 2u) != 0u) { partial[i] = state; }
    else { store_sdf(gid, p, state); }
}
