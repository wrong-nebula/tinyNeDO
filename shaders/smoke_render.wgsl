// ============================================================================
// Tiny-NeDO v3 — 2D Fluid Display & 3D Volumetric Smoke Raymarcher (WGSL)
// ============================================================================
// Renders both:
//   - `fs_smoke_2d`: bilinear 2D plume + incandescent core + lit circular obstacle
//   - `fs_smoke_3d`: 64-step jittered volumetric raymarch through 32^3 storage
//     grid with 6-step directional Beer-Lambert self-shadowing, forward-scatter
//     phase boost, blackbody core emission, studio floor grid, and lit 3D sphere.
// ============================================================================

struct SmokeRenderUniforms {
    eye: vec4<f32>,      // xyz = camera eye, w = aspect
    right: vec4<f32>,    // xyz = camera right, w = tan(fov/2)
    up: vec4<f32>,       // xyz = camera up, w = sim_time
    fwd: vec4<f32>,      // xyz = camera forward, w = wireframe_flag
    obs: vec4<f32>,      // xyz = obstacle center in [0,1]^3, w = obstacle radius in [0,1]
    grid: vec4<u32>,     // x = nx, y = ny, z = nz, w = is_3d
};

@group(0) @binding(0) var<uniform> ru: SmokeRenderUniforms;
@group(0) @binding(1) var<storage, read> field_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> vel_buf: array<vec4<f32>>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn cell_idx_r(x: u32, y: u32, z: u32) -> u32 {
    return (z * ru.grid.y + y) * ru.grid.x + x;
}

fn sample_field_2d(uv: vec2<f32>) -> vec2<f32> {
    let fx_c = clamp(uv.x * f32(ru.grid.x) - 0.5, 0.0, f32(ru.grid.x) - 1.001);
    let fy_c = clamp(uv.y * f32(ru.grid.y) - 0.5, 0.0, f32(ru.grid.y) - 1.001);
    let x0 = u32(floor(fx_c));
    let y0 = u32(floor(fy_c));
    let x1 = min(x0 + 1u, ru.grid.x - 1u);
    let y1 = min(y0 + 1u, ru.grid.y - 1u);
    let tx = fx_c - f32(x0);
    let ty = fy_c - f32(y0);
    let c00 = field_buf[cell_idx_r(x0, y0, 0u)].xy;
    let c10 = field_buf[cell_idx_r(x1, y0, 0u)].xy;
    let c01 = field_buf[cell_idx_r(x0, y1, 0u)].xy;
    let c11 = field_buf[cell_idx_r(x1, y1, 0u)].xy;
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

fn sample_vel_2d(uv: vec2<f32>) -> vec2<f32> {
    let fx_c = clamp(uv.x * f32(ru.grid.x) - 0.5, 0.0, f32(ru.grid.x) - 1.001);
    let fy_c = clamp(uv.y * f32(ru.grid.y) - 0.5, 0.0, f32(ru.grid.y) - 1.001);
    let x0 = u32(floor(fx_c));
    let y0 = u32(floor(fy_c));
    let x1 = min(x0 + 1u, ru.grid.x - 1u);
    let y1 = min(y0 + 1u, ru.grid.y - 1u);
    let tx = fx_c - f32(x0);
    let ty = fy_c - f32(y0);
    let c00 = vel_buf[cell_idx_r(x0, y0, 0u)].xy;
    let c10 = vel_buf[cell_idx_r(x1, y0, 0u)].xy;
    let c01 = vel_buf[cell_idx_r(x0, y1, 0u)].xy;
    let c11 = vel_buf[cell_idx_r(x1, y1, 0u)].xy;
    return mix(mix(c00, c10, tx), mix(c01, c11, tx), ty);
}

fn sample_field_3d(uvw: vec3<f32>) -> vec2<f32> {
    let fx_c = clamp(uvw.x * f32(ru.grid.x) - 0.5, 0.0, f32(ru.grid.x) - 1.001);
    let fy_c = clamp(uvw.y * f32(ru.grid.y) - 0.5, 0.0, f32(ru.grid.y) - 1.001);
    let fz_c = clamp(uvw.z * f32(ru.grid.z) - 0.5, 0.0, f32(ru.grid.z) - 1.001);
    let x0 = u32(floor(fx_c));
    let y0 = u32(floor(fy_c));
    let z0 = u32(floor(fz_c));
    let x1 = min(x0 + 1u, ru.grid.x - 1u);
    let y1 = min(y0 + 1u, ru.grid.y - 1u);
    let z1 = min(z0 + 1u, ru.grid.z - 1u);
    let tx = fx_c - f32(x0);
    let ty = fy_c - f32(y0);
    let tz = fz_c - f32(z0);

    let c000 = field_buf[cell_idx_r(x0, y0, z0)].xy;
    let c100 = field_buf[cell_idx_r(x1, y0, z0)].xy;
    let c010 = field_buf[cell_idx_r(x0, y1, z0)].xy;
    let c110 = field_buf[cell_idx_r(x1, y1, z0)].xy;
    let c001 = field_buf[cell_idx_r(x0, y0, z1)].xy;
    let c101 = field_buf[cell_idx_r(x1, y0, z1)].xy;
    let c011 = field_buf[cell_idx_r(x0, y1, z1)].xy;
    let c111 = field_buf[cell_idx_r(x1, y1, z1)].xy;

    let c0 = mix(mix(c000, c100, tx), mix(c010, c110, tx), ty);
    let c1 = mix(mix(c001, c101, tx), mix(c011, c111, tx), ty);
    return mix(c0, c1, tz);
}

// ============================================================================
// 2D SMOKE FRAGMENT SHADER
// ============================================================================
@fragment
fn fs_smoke_2d(in: VsOut) -> @location(0) vec4<f32> {
    let aspect = ru.eye.w;
    // Center a square [0,1]^2 fluid chamber on screen with comfortable padding
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let half_extent = 0.88;
    let dom = vec2<f32>(ndc.x * aspect / half_extent, ndc.y / half_extent) * 0.5 + 0.5;

    // Subtle dark studio backdrop outside the chamber
    var bg = mix(vec3<f32>(0.032, 0.038, 0.052), vec3<f32>(0.016, 0.019, 0.026), length(ndc) * 0.55);

    let out_dist = max(max(-dom.x, dom.x - 1.0), max(-dom.y, dom.y - 1.0));
    if (out_dist > 0.004) {
        return vec4<f32>(pow(aces_tonemap(bg), vec3<f32>(1.0 / 2.2)), 1.0);
    }
    if (out_dist > 0.0) {
        // Hairline chamber frame
        return vec4<f32>(vec3<f32>(0.24, 0.30, 0.40), 1.0);
    }

    let fld = sample_field_2d(dom);
    let dens = max(fld.x, 0.0);
    let temp = max(fld.y, 0.0);
    let vel = sample_vel_2d(dom);

    // Pseudo-normal from density gradient for crisp directional smoke lighting
    let eps = 1.0 / f32(ru.grid.x);
    let dx = sample_field_2d(dom + vec2<f32>(eps, 0.0)).x - sample_field_2d(dom - vec2<f32>(eps, 0.0)).x;
    let dy = sample_field_2d(dom + vec2<f32>(0.0, eps)).x - sample_field_2d(dom - vec2<f32>(0.0, eps)).x;
    let n2 = normalize(vec3<f32>(-dx * 2.8, -dy * 2.8, 0.42));
    let ldir = normalize(vec3<f32>(0.45, 0.75, 0.55));
    let ndl = clamp(dot(n2, ldir) * 0.5 + 0.5, 0.0, 1.0);

    // Rich plume palette: cool silver-cyan smoke wisps + warm ember core
    let smoke_dark = vec3<f32>(0.08, 0.13, 0.22);
    let smoke_lit  = vec3<f32>(0.76, 0.87, 0.98);
    let plume_col = mix(smoke_dark, smoke_lit, pow(ndl, 1.15)) + vec3<f32>(0.06, 0.10, 0.16) * min(length(vel) * 0.25, 0.4);

    let ember = vec3<f32>(1.45, 0.48, 0.12) * pow(clamp(temp * 0.85, 0.0, 1.4), 1.65)
              + vec3<f32>(1.80, 1.25, 0.65) * pow(clamp(temp * 0.65, 0.0, 1.2), 3.2);

    let alpha = 1.0 - exp(-dens * 2.1);
    var col = mix(bg * 1.15, plume_col, alpha) + ember * (0.55 + 0.45 * alpha);

    // Subtle background grid inside chamber when wireframe toggle is on
    if (ru.fwd.w > 0.5) {
        let g = abs(fract(dom * 16.0 - 0.5) - 0.5) / 0.025;
        let line = 1.0 - min(min(g.x, g.y), 1.0);
        col += vec3<f32>(0.08, 0.14, 0.22) * line * 0.35;
    }

    // Crisp lit 2D circular obstacle
    if (ru.obs.w > 0.001) {
        let d2 = dom - ru.obs.xy;
        let r = ru.obs.w;
        let dist = length(d2);
        if (dist < r) {
            let p = d2 / r;
            let nz = sqrt(max(1.0 - dot(p, p), 0.0));
            let no = vec3<f32>(p.x, p.y, nz);
            let diff = max(dot(no, ldir), 0.0);
            let h = normalize(ldir + vec3<f32>(0.0, 0.0, 1.0));
            let spec = pow(max(dot(no, h), 0.0), 36.0);
            let rim = pow(1.0 - nz, 2.5);
            col = vec3<f32>(0.11, 0.14, 0.19) * (0.45 + 0.85 * diff)
                + vec3<f32>(0.55, 0.72, 0.95) * (0.28 * rim + 0.45 * spec);
        } else if (dist < r + 0.005) {
            col = mix(col, vec3<f32>(0.42, 0.58, 0.82), 0.7);
        }
    }

    return vec4<f32>(pow(aces_tonemap(col), vec3<f32>(1.0 / 2.2)), 1.0);
}

// ============================================================================
// 3D VOLUMETRIC SMOKE RAYMARCHER
// ============================================================================
fn intersect_box(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let inv = 1.0 / select(rd, vec3<f32>(1.0e-6), abs(rd) < vec3<f32>(1.0e-6));
    let t0 = (bmin - ro) * inv;
    let t1 = (bmax - ro) * inv;
    let tmin = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
    let tmax = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
    return vec2<f32>(tmin, tmax);
}

fn intersect_sphere(ro: vec3<f32>, rd: vec3<f32>, cen: vec3<f32>, r: f32) -> f32 {
    let oc = ro - cen;
    let b = dot(oc, rd);
    let c = dot(oc, oc) - r * r;
    let h = b * b - c;
    if (h < 0.0) { return -1.0; }
    let t = -b - sqrt(h);
    return select(-1.0, t, t > 0.001);
}

fn hash12(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453123);
}

@fragment
fn fs_smoke_3d(in: VsOut) -> @location(0) vec4<f32> {
    let aspect = ru.eye.w;
    let tan_hf = ru.right.w;
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let ro = ru.eye.xyz;
    let rd = normalize(ru.fwd.xyz + ru.right.xyz * (ndc.x * aspect * tan_hf) + ru.up.xyz * (ndc.y * tan_hf));

    // Studio sky gradient
    var bg = mix(vec3<f32>(0.022, 0.027, 0.038), vec3<f32>(0.055, 0.072, 0.105), clamp(rd.y * 0.5 + 0.5, 0.0, 1.0));

    // Studio floor at y = 0.0 (smoke chamber sits on y in [0, 1], x/z in [-0.5, 0.5])
    var t_bg = 1.0e6;
    if (rd.y < -0.0005) {
        let tf = (0.0 - ro.y) / rd.y;
        if (tf > 0.0) {
            t_bg = tf;
            let fp = ro + rd * tf;
            let r2 = dot(fp.xz, fp.xz);
            let fade = exp(-r2 * 0.28);
            let gx = abs(fract(fp.x * 4.0 - 0.5) - 0.5) / 0.035;
            let gz = abs(fract(fp.z * 4.0 - 0.5) - 0.5) / 0.035;
            let grid_line = 1.0 - min(min(gx, gz), 1.0);
            let floor_col = vec3<f32>(0.042, 0.050, 0.066) + vec3<f32>(0.06, 0.085, 0.12) * grid_line * 0.5;
            // Subtle warm floor bounce under the emitter
            let glow = exp(-r2 * 6.5) * vec3<f32>(0.24, 0.11, 0.04);
            bg = mix(bg, floor_col + glow, fade);
        }
    }

    // Smoke chamber AABB: x,z in [-0.5, 0.5], y in [0.0, 1.0]
    let bmin = vec3<f32>(-0.5, 0.0, -0.5);
    let bmax = vec3<f32>(0.5, 1.0, 0.5);

    // Solid obstacle sphere inside the chamber
    let ldir = normalize(vec3<f32>(0.62, 0.84, 0.44));
    let obs_world = vec3<f32>(ru.obs.x - 0.5, ru.obs.y, ru.obs.z - 0.5);
    var t_stop = t_bg;
    var surf_col = bg;
    if (ru.obs.w > 0.001) {
        let t_obs = intersect_sphere(ro, rd, obs_world, ru.obs.w);
        if (t_obs > 0.0 && t_obs < t_stop) {
            t_stop = t_obs;
            let hp = ro + rd * t_obs;
            let n = normalize(hp - obs_world);
            let diff = max(dot(n, ldir), 0.0);
            let h = normalize(ldir - rd);
            let spec = pow(max(dot(n, h), 0.0), 40.0);
            let fres = pow(1.0 - max(dot(n, -rd), 0.0), 3.0);
            // Warm up-bounce from the hot plume below
            let under_glow = max(-n.y, 0.0) * vec3<f32>(0.36, 0.16, 0.06);
            surf_col = vec3<f32>(0.11, 0.14, 0.19) * (0.35 + 0.85 * diff)
                     + vec3<f32>(0.52, 0.68, 0.92) * (0.28 * fres + 0.42 * spec)
                     + under_glow;
        }
    }

    let hit = intersect_box(ro, rd, bmin, bmax);
    let t_enter = max(hit.x, 0.0);
    let t_exit = min(hit.y, t_stop);

    var accum = vec3<f32>(0.0);
    var trans = 1.0;

    if (t_exit > t_enter) {
        let steps = 44u;
        let span = t_exit - t_enter;
        let ds = span / f32(steps);
        let jitter = hash12(in.pos.xy + vec2<f32>(ru.up.w * 17.3, ru.up.w * 7.1));
        let cos_th = dot(rd, ldir);
        let phase = 0.65 + 0.50 * pow(clamp(cos_th * 0.5 + 0.5, 0.0, 1.0), 2.5);

        let sigma_t = 5.4;
        let sun_col = vec3<f32>(1.35, 1.24, 1.12) * phase;
        let sky_col = vec3<f32>(0.10, 0.16, 0.28);

        for (var s: u32 = 0u; s < steps; s++) {
            if (trans < 0.02) { break; }
            let t = t_enter + (f32(s) + jitter) * ds;
            let wp = ro + rd * t;
            let uvw = vec3<f32>(wp.x + 0.5, wp.y, wp.z + 0.5);
            let fld = sample_field_3d(uvw);
            let dens = max(fld.x - 0.04, 0.0);
            let temp = max(fld.y - 0.18, 0.0);

            if (dens > 0.015 || temp > 0.04) {
                // 3-step directional shadow march toward key light for sculpted depth
                var sh_tau = 0.0;
                let sh_ds = 0.095;
                for (var ls: u32 = 1u; ls <= 3u; ls++) {
                    let sp_uvw = uvw + ldir * (f32(ls) * sh_ds);
                    if (any(sp_uvw < vec3<f32>(0.0)) || any(sp_uvw > vec3<f32>(1.0))) { break; }
                    sh_tau += max(sample_field_3d(sp_uvw).x - 0.04, 0.0) * sh_ds;
                }
                let light_t = exp(-sh_tau * sigma_t * 1.9);
                let step_alpha = 1.0 - exp(-dens * sigma_t * ds);

                let scatter = (sun_col * light_t + sky_col * (0.35 + 0.65 * uvw.y)) * vec3<f32>(0.84, 0.90, 0.98);
                let emit = vec3<f32>(2.8, 0.72, 0.12) * pow(clamp(temp * 0.85, 0.0, 1.5), 2.1)
                         + vec3<f32>(3.0, 1.95, 0.85) * pow(clamp(temp * 0.60, 0.0, 1.2), 3.6);

                accum += trans * (scatter * step_alpha + emit * ds * 2.1);
                trans *= (1.0 - step_alpha);
            }
        }
    }

    var col = accum + trans * surf_col;

    // Subtle bounding-box edge cues (always faint, stronger if Wireframe toggle is ON)
    if (hit.y > max(hit.x, 0.0)) {
        let edge_alpha = select(0.14, 0.48, ru.fwd.w > 0.5);
        for (var k: u32 = 0u; k < 2u; k++) {
            let tk = select(hit.x, hit.y, k == 1u);
            if (tk > 0.0 && tk < t_stop) {
                let bp = ro + rd * tk;
                let uvw = vec3<f32>(bp.x + 0.5, bp.y, bp.z + 0.5);
                let d = min(uvw, vec3<f32>(1.0) - uvw);
                // Distance to nearest box edge = second-smallest component of d
                let m0 = min(d.x, min(d.y, d.z));
                let m2 = max(d.x, max(d.y, d.z));
                let edge_d = (d.x + d.y + d.z) - m0 - m2;
                if (edge_d < 0.008) {
                    col = mix(col, vec3<f32>(0.42, 0.58, 0.84), edge_alpha * (1.0 - edge_d / 0.008));
                }
            }
        }
    }

    return vec4<f32>(pow(aces_tonemap(col), vec3<f32>(1.0 / 2.2)), 1.0);
}
