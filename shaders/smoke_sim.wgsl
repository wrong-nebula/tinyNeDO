// ============================================================================
// Tiny-NeDO v3 — Unified 2D (nz=1) & 3D (nz>1) Eulerian Smoke Simulation (WGSL)
// ============================================================================
// Semi-Lagrangian advection + buoyancy + vorticity confinement + discrete
// Poisson residual (A p - b) feeding directly into the unmodified Tiny-NeDO v3
// 3-level V-cycle solver (`tiny_nedo_v2*.wgsl` + `tiny_nedo_v3_super.wgsl`).
// Every entry point uses <= 7 storage buffers.
//
// Cell flags (`cell_flags[i]`):
//   0u = Solid / Neumann wall or obstacle (dp/dn = 0, u = 0, pinned in NeDO)
//   1u = Fluid cell (active pressure unknown, free in NeDO)
//   2u = Open-air / Dirichlet boundary (p = 0, pinned in NeDO)
//
// Coordinates:
//   x in [0, nx), y in [0, ny) where y=0 is bottom and y=ny-1 is top (open),
//   z in [0, nz). Linear index i = (z * ny + y) * nx + x.
// ============================================================================

struct SmokeParams {
    nx: u32,
    ny: u32,
    nz: u32,
    num_cells: u32,

    dt: f32,
    buoyancy: f32,
    vort_eps: f32,
    dissipation: f32,

    sim_time: f32,
    wind_x: f32,
    init_log_scale: f32,
    is_3d: u32,

    // Normalized obstacle sphere/circle in [0, 1]^3 (z=0.5 in 2D)
    obs_x: f32,
    obs_y: f32,
    obs_z: f32,
    obs_r: f32,

    // Interactive pointer brush in normalized [0, 1]^3 + velocity impulse
    brush_x: f32,
    brush_y: f32,
    brush_z: f32,
    brush_active: f32,

    brush_vx: f32,
    brush_vy: f32,
    brush_vz: f32,
    brush_r: f32,
};

@group(0) @binding(0) var<uniform> sp: SmokeParams;
@group(0) @binding(1) var<storage, read_write> cell_flags: array<u32>;
@group(0) @binding(2) var<storage, read_write> vel_a: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> vel_b: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> field_a: array<vec4<f32>>; // x=density, y=temp
@group(0) @binding(5) var<storage, read_write> field_b: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> vort_buf: array<vec4<f32>>;

@group(1) @binding(0) var<storage, read_write> pressure: array<f32>;
@group(1) @binding(1) var<storage, read_write> rhs_buf: array<f32>;
@group(1) @binding(2) var<storage, read_write> grad_in: array<vec4<f32>>;
@group(1) @binding(3) var<storage, read_write> raw_grad: array<vec4<f32>>;
@group(1) @binding(4) var<storage, read_write> last_grad: array<vec4<f32>>;
@group(1) @binding(5) var<storage, read_write> last_update: array<vec4<f32>>;
@group(1) @binding(6) var<storage, read_write> update_out: array<vec4<f32>>;
@group(1) @binding(7) var<storage, read_write> log_scale: array<vec4<f32>>;

fn cell_idx(x: u32, y: u32, z: u32) -> u32 {
    return (z * sp.ny + y) * sp.nx + x;
}

fn idx_to_xyz(i: u32) -> vec3<u32> {
    let xy = sp.nx * sp.ny;
    let z = i / xy;
    let rem = i - z * xy;
    let y = rem / sp.nx;
    let x = rem - y * sp.nx;
    return vec3<u32>(x, y, z);
}

fn sample_vel_a(pos: vec3<f32>) -> vec3<f32> {
    let px = clamp(pos.x, 0.5, f32(sp.nx) - 1.5);
    let py = clamp(pos.y, 0.5, f32(sp.ny) - 1.5);
    let x0 = u32(floor(px));
    let y0 = u32(floor(py));
    let x1 = min(x0 + 1u, sp.nx - 1u);
    let y1 = min(y0 + 1u, sp.ny - 1u);
    let fx = px - f32(x0);
    let fy = py - f32(y0);

    if (sp.is_3d == 0u) {
        let v00 = vel_a[cell_idx(x0, y0, 0u)].xyz;
        let v10 = vel_a[cell_idx(x1, y0, 0u)].xyz;
        let v01 = vel_a[cell_idx(x0, y1, 0u)].xyz;
        let v11 = vel_a[cell_idx(x1, y1, 0u)].xyz;
        return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
    }

    let pz = clamp(pos.z, 0.5, f32(sp.nz) - 1.5);
    let z0 = u32(floor(pz));
    let z1 = min(z0 + 1u, sp.nz - 1u);
    let fz = pz - f32(z0);

    let c000 = vel_a[cell_idx(x0, y0, z0)].xyz;
    let c100 = vel_a[cell_idx(x1, y0, z0)].xyz;
    let c010 = vel_a[cell_idx(x0, y1, z0)].xyz;
    let c110 = vel_a[cell_idx(x1, y1, z0)].xyz;
    let c001 = vel_a[cell_idx(x0, y0, z1)].xyz;
    let c101 = vel_a[cell_idx(x1, y0, z1)].xyz;
    let c011 = vel_a[cell_idx(x0, y1, z1)].xyz;
    let c111 = vel_a[cell_idx(x1, y1, z1)].xyz;

    let c0 = mix(mix(c000, c100, fx), mix(c010, c110, fx), fy);
    let c1 = mix(mix(c001, c101, fx), mix(c011, c111, fx), fy);
    return mix(c0, c1, fz);
}

fn sample_field_a(pos: vec3<f32>) -> vec2<f32> {
    let px = clamp(pos.x, 0.5, f32(sp.nx) - 1.5);
    let py = clamp(pos.y, 0.5, f32(sp.ny) - 1.5);
    let x0 = u32(floor(px));
    let y0 = u32(floor(py));
    let x1 = min(x0 + 1u, sp.nx - 1u);
    let y1 = min(y0 + 1u, sp.ny - 1u);
    let fx = px - f32(x0);
    let fy = py - f32(y0);

    if (sp.is_3d == 0u) {
        let v00 = field_a[cell_idx(x0, y0, 0u)].xy;
        let v10 = field_a[cell_idx(x1, y0, 0u)].xy;
        let v01 = field_a[cell_idx(x0, y1, 0u)].xy;
        let v11 = field_a[cell_idx(x1, y1, 0u)].xy;
        return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
    }

    let pz = clamp(pos.z, 0.5, f32(sp.nz) - 1.5);
    let z0 = u32(floor(pz));
    let z1 = min(z0 + 1u, sp.nz - 1u);
    let fz = pz - f32(z0);

    let c000 = field_a[cell_idx(x0, y0, z0)].xy;
    let c100 = field_a[cell_idx(x1, y0, z0)].xy;
    let c010 = field_a[cell_idx(x0, y1, z0)].xy;
    let c110 = field_a[cell_idx(x1, y1, z0)].xy;
    let c001 = field_a[cell_idx(x0, y0, z1)].xy;
    let c101 = field_a[cell_idx(x1, y0, z1)].xy;
    let c011 = field_a[cell_idx(x0, y1, z1)].xy;
    let c111 = field_a[cell_idx(x1, y1, z1)].xy;

    let c0 = mix(mix(c000, c100, fx), mix(c010, c110, fx), fy);
    let c1 = mix(mix(c001, c101, fx), mix(c011, c111, fx), fy);
    return mix(c0, c1, fz);
}

// ----------------------------------------------------------------------------
// 1. Build boundary & obstacle flags (1 storage buffer)
// ----------------------------------------------------------------------------
@compute @workgroup_size(64)
fn smoke_build_masks(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= sp.num_cells) { return; }
    let c = idx_to_xyz(i);

    let on_x = (c.x == 0u) || (c.x + 1u == sp.nx);
    let on_bot = (c.y == 0u);
    let on_top = (c.y + 1u == sp.ny);
    let on_z = (sp.is_3d != 0u) && ((c.z == 0u) || (c.z + 1u == sp.nz));

    var flag = 1u;
    if (on_top && !on_x && !on_z) {
        flag = 2u; // Open top: Dirichlet p = 0
    } else if (on_x || on_bot || on_top || on_z) {
        flag = 0u; // Solid walls: Neumann dp/dn = 0
    } else if (sp.obs_r > 0.001) {
        let u = (f32(c.x) + 0.5) / f32(sp.nx);
        let v = (f32(c.y) + 0.5) / f32(sp.ny);
        let w = select(0.5, (f32(c.z) + 0.5) / f32(sp.nz), sp.is_3d != 0u);
        let d = vec3<f32>(u - sp.obs_x, v - sp.obs_y, w - sp.obs_z);
        if (dot(d, d) < sp.obs_r * sp.obs_r) {
            flag = 0u;
        }
    }
    cell_flags[i] = flag;
}

// ----------------------------------------------------------------------------
// 2. Semi-Lagrangian advection + buoyancy + continuous plume + pointer brush
//    (5 storage buffers)
// ----------------------------------------------------------------------------
@compute @workgroup_size(64)
fn smoke_advect_forces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= sp.num_cells) { return; }
    let flag = cell_flags[i];
    if (flag != 1u) {
        vel_b[i] = vec4<f32>(0.0);
        field_b[i] = vec4<f32>(0.0);
        return;
    }

    let c = idx_to_xyz(i);
    let pos = vec3<f32>(f32(c.x), f32(c.y), f32(c.z));
    // RK2 midpoint backtrace for crisp advection with low numerical diffusion
    let v0 = vel_a[i].xyz;
    let mid = pos - 0.5 * sp.dt * v0;
    let vm = sample_vel_a(mid);
    let src = pos - sp.dt * vm;

    var v = sample_vel_a(src);
    var fld = sample_field_a(src);
    fld.x *= sp.dissipation;        // smoke density decay
    fld.y *= (sp.dissipation * 0.985); // heat cools faster than smoke

    let u = (f32(c.x) + 0.5) / f32(sp.nx);
    let vy_n = (f32(c.y) + 0.5) / f32(sp.ny);
    let w = select(0.5, (f32(c.z) + 0.5) / f32(sp.nz), sp.is_3d != 0u);

    // Buoyant rising plume emitter near the bottom with gentle natural sway
    let sway_x = 0.5 + 0.055 * sin(sp.sim_time * 1.45) + 0.025 * cos(sp.sim_time * 3.1);
    let sway_z = select(0.5, 0.5 + 0.05 * cos(sp.sim_time * 1.25), sp.is_3d != 0u);
    let emit_y = select(0.11, 0.10, sp.is_3d != 0u);
    let emit_r = select(0.052, 0.064, sp.is_3d != 0u);
    let de = vec3<f32>(u - sway_x, vy_n - emit_y, w - sway_z);
    let g_emit = exp(-dot(de, de) / (2.0 * emit_r * emit_r));

    if (g_emit > 0.01) {
        let dens_add = select(0.42, 0.28, sp.is_3d != 0u);
        let temp_add = select(0.52, 0.38, sp.is_3d != 0u);
        fld.x = min(select(2.2, 1.55, sp.is_3d != 0u), fld.x + g_emit * dens_add);
        fld.y = min(select(2.0, 1.65, sp.is_3d != 0u), fld.y + g_emit * temp_add);
        let jet_scale = select(1.45, 0.92, sp.is_3d != 0u);
        v.y += g_emit * jet_scale;
        v.x += g_emit * select(0.16, 0.24, sp.is_3d != 0u) * cos(sp.sim_time * 2.7 + vy_n * 8.0);
        if (sp.is_3d != 0u) {
            v.z += g_emit * 0.22 * sin(sp.sim_time * 2.3 + u * 8.0);
        }
    }

    // Interactive pointer brush (2D or 3D)
    if (sp.brush_active > 0.5) {
        let db = vec3<f32>(u - sp.brush_x, vy_n - sp.brush_y, w - sp.brush_z);
        let br = max(sp.brush_r, 0.025);
        let gb = exp(-dot(db, db) / (2.0 * br * br));
        if (gb > 0.005) {
            fld.x = min(2.4, fld.x + gb * 0.65);
            fld.y = min(2.2, fld.y + gb * 0.75);
            v.x += gb * sp.brush_vx;
            v.y += gb * sp.brush_vy;
            if (sp.is_3d != 0u) {
                v.z += gb * sp.brush_vz;
            }
        }
    }

    // Thermal buoyancy + user Wind slider
    v.y += sp.dt * (sp.buoyancy * fld.y - 0.08 * fld.x);
    v.x += sp.dt * sp.wind_x * 0.18;
    if (sp.is_3d == 0u) { v.z = 0.0; }

    // Soft speed clamp to keep semi-Lagrangian CFL well-behaved
    let max_spd = select(3.5, 2.2, sp.is_3d != 0u);
    let spd = length(v);
    if (spd > max_spd) { v *= (max_spd / spd); }

    vel_b[i] = vec4<f32>(v, 0.0);
    field_b[i] = vec4<f32>(fld.x, fld.y, 0.0, 0.0);
}

// ----------------------------------------------------------------------------
// 3. Vorticity curl(u) (3 storage buffers)
// ----------------------------------------------------------------------------
@compute @workgroup_size(64)
fn smoke_vorticity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= sp.num_cells) { return; }
    if (cell_flags[i] != 1u) {
        vort_buf[i] = vec4<f32>(0.0);
        return;
    }
    let c = idx_to_xyz(i);
    let vl = vel_b[cell_idx(c.x - 1u, c.y, c.z)].xyz;
    let vr = vel_b[cell_idx(c.x + 1u, c.y, c.z)].xyz;
    let vd = vel_b[cell_idx(c.x, c.y - 1u, c.z)].xyz;
    let vu = vel_b[cell_idx(c.x, c.y + 1u, c.z)].xyz;

    if (sp.is_3d == 0u) {
        let wz = 0.5 * ((vr.y - vl.y) - (vu.x - vd.x));
        vort_buf[i] = vec4<f32>(0.0, 0.0, wz, abs(wz));
        return;
    }

    let vb = vel_b[cell_idx(c.x, c.y, c.z - 1u)].xyz;
    let vf = vel_b[cell_idx(c.x, c.y, c.z + 1u)].xyz;
    let wx = 0.5 * ((vu.z - vd.z) - (vf.y - vb.y));
    let wy = 0.5 * ((vf.x - vb.x) - (vr.z - vl.z));
    let wz = 0.5 * ((vr.y - vl.y) - (vu.x - vd.x));
    let w = vec3<f32>(wx, wy, wz);
    vort_buf[i] = vec4<f32>(w, length(w));
}

// ----------------------------------------------------------------------------
// 4. Vorticity confinement: vel_b + eps * (N x w) -> vel_a (4 storage buffers)
// ----------------------------------------------------------------------------
@compute @workgroup_size(64)
fn smoke_confine(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= sp.num_cells) { return; }
    if (cell_flags[i] != 1u) {
        vel_a[i] = vec4<f32>(0.0);
        return;
    }
    let c = idx_to_xyz(i);
    let w = vort_buf[i].xyz;
    let gx = 0.5 * (vort_buf[cell_idx(c.x + 1u, c.y, c.z)].w - vort_buf[cell_idx(c.x - 1u, c.y, c.z)].w);
    let gy = 0.5 * (vort_buf[cell_idx(c.x, c.y + 1u, c.z)].w - vort_buf[cell_idx(c.x, c.y - 1u, c.z)].w);
    var gz = 0.0;
    if (sp.is_3d != 0u) {
        gz = 0.5 * (vort_buf[cell_idx(c.x, c.y, c.z + 1u)].w - vort_buf[cell_idx(c.x, c.y, c.z - 1u)].w);
    }
    let g = vec3<f32>(gx, gy, gz);
    let gl = length(g);
    var v = vel_b[i].xyz;
    if (gl > 1.0e-5) {
        let n = g / gl;
        let f = sp.vort_eps * cross(n, w);
        v += sp.dt * f;
        if (sp.is_3d == 0u) { v.z = 0.0; }
    }
    vel_a[i] = vec4<f32>(v, 0.0);
}

// ----------------------------------------------------------------------------
// 5. Divergence RHS b = -div(u*) + reset Tiny-NeDO pressure optimizer state
//    (7 storage buffers)
// ----------------------------------------------------------------------------
@compute @workgroup_size(64)
fn smoke_divergence(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= sp.num_cells) { return; }

    pressure[i] = 0.0;
    last_grad[i] = vec4<f32>(0.0);
    last_update[i] = vec4<f32>(0.0);
    if (i == 0u) {
        let ls = sp.init_log_scale;
        log_scale[0] = vec4<f32>(ls, ls, ls, 0.0);
        log_scale[1] = vec4<f32>(ls, ls, ls, 0.0);
    }

    if (cell_flags[i] != 1u) {
        rhs_buf[i] = 0.0;
        return;
    }

    let c = idx_to_xyz(i);
    let vl = vel_a[cell_idx(c.x - 1u, c.y, c.z)].x;
    let vr = vel_a[cell_idx(c.x + 1u, c.y, c.z)].x;
    let vd = vel_a[cell_idx(c.x, c.y - 1u, c.z)].y;
    let vu = vel_a[cell_idx(c.x, c.y + 1u, c.z)].y;
    var div = 0.5 * ((vr - vl) + (vu - vd));
    if (sp.is_3d != 0u) {
        let vb = vel_a[cell_idx(c.x, c.y, c.z - 1u)].z;
        let vf = vel_a[cell_idx(c.x, c.y, c.z + 1u)].z;
        div += 0.5 * (vf - vb);
    }
    rhs_buf[i] = -div;
}

// ----------------------------------------------------------------------------
// 6. Poisson energy gradient: r = (A p - b), embedded as [r, r, r, pinned]
//    for the unmodified Tiny-NeDO v3 V-cycle (4 storage buffers)
// ----------------------------------------------------------------------------
@compute @workgroup_size(64)
fn smoke_poisson_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= sp.num_cells) { return; }
    if (cell_flags[i] != 1u) {
        grad_in[i] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        return;
    }

    let c = idx_to_xyz(i);
    let pi = pressure[i];
    var diag = 0.0;
    var nsum = 0.0;

    // -x, +x, -y, +y
    let il = cell_idx(c.x - 1u, c.y, c.z);
    let ir = cell_idx(c.x + 1u, c.y, c.z);
    let id = cell_idx(c.x, c.y - 1u, c.z);
    let iu = cell_idx(c.x, c.y + 1u, c.z);

    let fl = cell_flags[il]; if (fl != 0u) { diag += 1.0; if (fl == 1u) { nsum += pressure[il]; } }
    let fr = cell_flags[ir]; if (fr != 0u) { diag += 1.0; if (fr == 1u) { nsum += pressure[ir]; } }
    let fd = cell_flags[id]; if (fd != 0u) { diag += 1.0; if (fd == 1u) { nsum += pressure[id]; } }
    let fu = cell_flags[iu]; if (fu != 0u) { diag += 1.0; if (fu == 1u) { nsum += pressure[iu]; } }

    if (sp.is_3d != 0u) {
        let ib = cell_idx(c.x, c.y, c.z - 1u);
        let iff = cell_idx(c.x, c.y, c.z + 1u);
        let fb = cell_flags[ib]; if (fb != 0u) { diag += 1.0; if (fb == 1u) { nsum += pressure[ib]; } }
        let ff = cell_flags[iff]; if (ff != 0u) { diag += 1.0; if (ff == 1u) { nsum += pressure[iff]; } }
    }

    let r = (diag * pi - nsum) - rhs_buf[i];
    grad_in[i] = vec4<f32>(r, r, r, 0.0);
}

// ----------------------------------------------------------------------------
// 7. Apply Tiny-NeDO v3 scalar pressure update + commit optimizer state
//    (7 storage buffers)
// ----------------------------------------------------------------------------
@compute @workgroup_size(64)
fn smoke_apply_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= sp.num_cells) { return; }

    if (i == 0u) {
        log_scale[0] = log_scale[1];
    }

    if (cell_flags[i] != 1u) {
        pressure[i] = 0.0;
        last_grad[i] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        last_update[i] = vec4<f32>(0.0);
        return;
    }

    let u = update_out[i].xyz;
    let dp = (u.x + u.y + u.z) * (1.0 / 3.0);
    pressure[i] = clamp(pressure[i] + dp, -200.0, 200.0);
    last_grad[i] = raw_grad[i];
    last_update[i] = vec4<f32>(dp, dp, dp, 0.0);
}

// ----------------------------------------------------------------------------
// 8. Project velocity: vel_b = vel_a - grad(p) (4 storage buffers)
// ----------------------------------------------------------------------------
@compute @workgroup_size(64)
fn smoke_project(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= sp.num_cells) { return; }
    if (cell_flags[i] != 1u) {
        vel_b[i] = vec4<f32>(0.0);
        return;
    }

    let c = idx_to_xyz(i);
    let pc = pressure[i];

    let il = cell_idx(c.x - 1u, c.y, c.z);
    let ir = cell_idx(c.x + 1u, c.y, c.z);
    let id = cell_idx(c.x, c.y - 1u, c.z);
    let iu = cell_idx(c.x, c.y + 1u, c.z);

    // Neumann solid neighbors mirror pc (zero pressure gradient into solid); open-air has p=0
    let pl = select(select(0.0, pressure[il], cell_flags[il] == 1u), pc, cell_flags[il] == 0u);
    let pr = select(select(0.0, pressure[ir], cell_flags[ir] == 1u), pc, cell_flags[ir] == 0u);
    let pd = select(select(0.0, pressure[id], cell_flags[id] == 1u), pc, cell_flags[id] == 0u);
    let pu = select(select(0.0, pressure[iu], cell_flags[iu] == 1u), pc, cell_flags[iu] == 0u);

    var v = vel_a[i].xyz;
    v.x -= 0.5 * (pr - pl);
    v.y -= 0.5 * (pu - pd);
    if (sp.is_3d != 0u) {
        let ib = cell_idx(c.x, c.y, c.z - 1u);
        let iff = cell_idx(c.x, c.y, c.z + 1u);
        let pb = select(select(0.0, pressure[ib], cell_flags[ib] == 1u), pc, cell_flags[ib] == 0u);
        let pf = select(select(0.0, pressure[iff], cell_flags[iff] == 1u), pc, cell_flags[iff] == 0u);
        v.z -= 0.5 * (pf - pb);
    } else {
        v.z = 0.0;
    }
    vel_b[i] = vec4<f32>(v, 0.0);
}
