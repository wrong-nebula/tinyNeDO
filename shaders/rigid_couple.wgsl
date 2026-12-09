// ============================================================================
// Tiny-NeDO v3 — Zero-Readback Two-Way GPU Rigid-Deformable Coupling (WGSL)
// ============================================================================
// Deformable cloth/tet vertices accumulate Newton's 3rd-law reaction forces
// (+F) and contact lever-arm torques (r x F) atomically into `rigid_acc`, and
// `rigid_integrate` advances linear velocity, angular velocity, position, and
// unit quaternion purely on GPU — with zero CPU readbacks!
// ============================================================================

const FORCE_SCALE: f32 = 1024.0;

struct RigidBody {
    pos_invm: vec4<f32>,    // xyz = center, w = inv_mass (0 = kinematic)
    vel_rad: vec4<f32>,     // xyz = linear vel, w = sphere radius (if kind == 0)
    quat: vec4<f32>,        // xyzw = unit orientation quaternion
    omega_invi: vec4<f32>,  // xyz = angular vel, w = inv_inertia
    half_kind: vec4<f32>,   // xyz = box half extents, w = kind (0=off, 1=sphere, 2=box)
};

struct RigidParams {
    num_verts: u32,
    num_bodies: u32,
    dt: f32,
    gravity: f32,
    contact_r: f32,
    sdf_k: f32,
    friction: f32,
    floor_y: f32,
    restitution: f32,
    lin_damp: f32,
    ang_damp: f32,
    impulse_gain: f32,
};

@group(0) @binding(0) var<uniform> rp: RigidParams;
@group(0) @binding(1) var<storage, read_write> bodies: array<RigidBody>;
@group(0) @binding(2) var<storage, read_write> rigid_acc: array<atomic<i32>>; // 8 i32/body: fx,fy,fz, tx,ty,tz, pad,pad
@group(0) @binding(3) var<storage, read> pos_curr: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> candidate: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> vel_curr: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> grad_acc: array<atomic<u32>>; // 8 u32 per vertex

// Fixed-point gradient scatter, the same as grad_fix_add in physics_grad.wgsl (which
// explains it): grad_acc holds 8 u32 per vertex (lo.xyz, flags, hi.xyz, unused), and
// grad_resolve adds the exact sum to the vertex term after every scatter of the iteration.
const GRAD_FIX_LIMIT_r: f32 = 16777216.0;

fn grad_fix_add_r(word: u32, c: f32) {
    if (c == 0.0) { return; }
    let m = abs(c);
    if (!(m < GRAD_FIX_LIMIT_r)) {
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

fn quat_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn quat_inv_rot(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let qc = vec4<f32>(-q.xyz, q.w);
    return quat_rot(qc, v);
}

fn eval_rigid_sdf(b: RigidBody, p: vec3<f32>) -> vec4<f32> {
    let rel = p - b.pos_invm.xyz;
    if (b.half_kind.w < 1.5) {
        // Sphere
        let d = max(length(rel), 1.0e-6);
        return vec4<f32>(rel / d, d - b.vel_rad.w);
    }
    // Oriented box from unit quaternion
    let lp = quat_inv_rot(b.quat, rel);
    let q = abs(lp) - b.half_kind.xyz;
    let sgn = vec3<f32>(
        select(-1.0, 1.0, lp.x >= 0.0),
        select(-1.0, 1.0, lp.y >= 0.0),
        select(-1.0, 1.0, lp.z >= 0.0)
    );
    let out_v = max(q, vec3<f32>(0.0));
    let out_d = length(out_v);
    var dist: f32;
    var ln: vec3<f32>;
    if (out_d > 1.0e-7) {
        dist = out_d;
        ln = sgn * (out_v / out_d);
    } else {
        if (q.x >= q.y && q.x >= q.z) { dist = q.x; ln = vec3<f32>(sgn.x, 0.0, 0.0); }
        else if (q.y >= q.z) { dist = q.y; ln = vec3<f32>(0.0, sgn.y, 0.0); }
        else { dist = q.z; ln = vec3<f32>(0.0, 0.0, sgn.z); }
    }
    return vec4<f32>(normalize(quat_rot(b.quat, ln)), dist);
}

@compute @workgroup_size(16)
fn rigid_clear_forces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < rp.num_bodies * 8u) {
        atomicStore(&rigid_acc[i], 0);
    }
}

// Evaluate contact on deformable vertices AND accumulate 3rd-law force & torque on rigid bodies!
@compute @workgroup_size(64)
fn rigid_contact_couple(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= rp.num_verts || rp.num_bodies == 0u) { return; }
    let x = candidate[i].xyz;
    let xp = pos_curr[i].xyz;
    let eps = max(0.01 * rp.dt, 1.0e-6);

    for (var bi: u32 = 0u; bi < rp.num_bodies; bi++) {
        let b = bodies[bi];
        if (b.half_kind.w < 0.5) { continue; }
        let sdf = eval_rigid_sdf(b, x);
        let pen = max(rp.contact_r - sdf.w, 0.0);
        if (pen <= 0.0) { continue; }

        let n = sdf.xyz;
        let r_arm = x - b.pos_invm.xyz;
        let surf_v = b.vel_rad.xyz + cross(b.omega_invi.xyz, r_arm);
        let rel_u = (x - xp) - rp.dt * surf_v;

        let load = 3.0 * rp.sdf_k * pen * pen;
        var g_col = -load * n;
        let u_t = rel_u - dot(rel_u, n) * n;
        let s = length(u_t);
        if (s > 1.0e-8 && rp.friction > 0.0) {
            let dpsi = select(1.0, (2.0 * s) / eps - (s * s) / (eps * eps), s < eps);
            g_col += (rp.friction * load * dpsi / s) * u_t;
        }

        // Apply gradient to deformable vertex
        let base = i * 8u;
        grad_fix_add_r(base + 0u, g_col.x);
        grad_fix_add_r(base + 1u, g_col.y);
        grad_fix_add_r(base + 2u, g_col.z);

        // Newton's 3rd Law: force on deformable = -g_col => force on rigid body = +g_col!
        if (b.pos_invm.w > 0.0) {
            let f_rb = clamp(g_col * rp.impulse_gain, vec3<f32>(-400.0), vec3<f32>(400.0));
            let tau_rb = clamp(cross(r_arm, f_rb), vec3<f32>(-200.0), vec3<f32>(200.0));
            let ab = bi * 8u;
            atomicAdd(&rigid_acc[ab + 0u], i32(round(f_rb.x * FORCE_SCALE)));
            atomicAdd(&rigid_acc[ab + 1u], i32(round(f_rb.y * FORCE_SCALE)));
            atomicAdd(&rigid_acc[ab + 2u], i32(round(f_rb.z * FORCE_SCALE)));
            atomicAdd(&rigid_acc[ab + 3u], i32(round(tau_rb.x * FORCE_SCALE)));
            atomicAdd(&rigid_acc[ab + 4u], i32(round(tau_rb.y * FORCE_SCALE)));
            atomicAdd(&rigid_acc[ab + 5u], i32(round(tau_rb.z * FORCE_SCALE)));
        }
    }
}

@compute @workgroup_size(64)
fn rigid_project_sdf(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= rp.num_verts || rp.num_bodies == 0u) { return; }
    if (vel_curr[i].w > 0.5) { return; }
    var p = candidate[i].xyz;
    for (var bi: u32 = 0u; bi < rp.num_bodies; bi++) {
        let b = bodies[bi];
        if (b.half_kind.w < 0.5) { continue; }
        let sdf = eval_rigid_sdf(b, p);
        if (sdf.w < 0.0) {
            p -= sdf.w * sdf.xyz;
        }
    }
    candidate[i] = vec4<f32>(p, candidate[i].w);
}

@compute @workgroup_size(16)
fn rigid_integrate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bi = gid.x;
    if (bi >= rp.num_bodies) { return; }
    var b = bodies[bi];
    if (b.half_kind.w < 0.5 || b.pos_invm.w <= 0.0) { return; }

    let ab = bi * 8u;
    let inv_s = 1.0 / FORCE_SCALE;
    let f_ext = vec3<f32>(
        f32(atomicLoad(&rigid_acc[ab + 0u])) * inv_s,
        f32(atomicLoad(&rigid_acc[ab + 1u])) * inv_s,
        f32(atomicLoad(&rigid_acc[ab + 2u])) * inv_s
    );
    let tau_ext = vec3<f32>(
        f32(atomicLoad(&rigid_acc[ab + 3u])) * inv_s,
        f32(atomicLoad(&rigid_acc[ab + 4u])) * inv_s,
        f32(atomicLoad(&rigid_acc[ab + 5u])) * inv_s
    );

    // Symplectic Euler linear + angular velocity integration
    let damp_l = exp(-rp.lin_damp * rp.dt);
    let damp_a = exp(-rp.ang_damp * rp.dt);
    var v = b.vel_rad.xyz * damp_l + rp.dt * (f_ext * b.pos_invm.w + vec3<f32>(0.0, -rp.gravity, 0.0));
    var w = b.omega_invi.xyz * damp_a + rp.dt * (tau_ext * b.omega_invi.w);
    v = clamp(v, vec3<f32>(-8.0), vec3<f32>(8.0));
    w = clamp(w, vec3<f32>(-10.0), vec3<f32>(10.0));

    var pos = b.pos_invm.xyz + rp.dt * v;

    // Floor contact for rigid body
    let min_y = select(b.vel_rad.w, length(b.half_kind.xyz) * 0.65, b.half_kind.w >= 1.5);
    if (pos.y < rp.floor_y + min_y) {
        pos.y = rp.floor_y + min_y;
        if (v.y < 0.0) { v.y = -v.y * rp.restitution; }
        v.x *= 0.92; v.z *= 0.92;
        w *= 0.94;
    }

    // Quaternion integration: q' = normalize(q + 0.5 * dt * (w, 0) * q)
    let q = b.quat;
    let dq = 0.5 * rp.dt * vec4<f32>(
         w.x * q.w + w.y * q.z - w.z * q.y,
        -w.x * q.z + w.y * q.w + w.z * q.x,
         w.x * q.y - w.y * q.x + w.z * q.w,
        -w.x * q.x - w.y * q.y - w.z * q.z
    );
    b.quat = normalize(q + dq);
    b.pos_invm = vec4<f32>(pos, b.pos_invm.w);
    b.vel_rad = vec4<f32>(v, b.vel_rad.w);
    b.omega_invi = vec4<f32>(w, b.omega_invi.w);
    bodies[bi] = b;
}
