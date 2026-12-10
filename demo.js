/**
 * Tiny-NeDO v2 60 FPS Live WebGPU Interactive Physics Sandbox
 * ============================================================
 * - 2-Level Geometric Multigrid V-Cycle Tiny-NeDO v2 (11.2K params)
 * - Automatic `shader-f16` (22.5 KB) with Stage 1 + Stage 3 on-chip workgroup SRAM caching
 *   and full `f32` accumulation (zero quality loss, automatic `f32` fallback)
 * - Zero-readback GPU VT + EE self-contact & Planar-DAT truncation
 * - Unified Cloth Membranes + Volumetric Heterogeneous Neo-Hookean Tetrahedra + Oriented Rigid ABD Box
 * - Soft Gaussian finger pinch + interactive 3D Collider grab & throw!
 */

import {
  buildCoarseGraph,
  buildClothFromIndexedMesh,
  buildTorusKnotVoxelSdf,
  buildTorusKnotRenderMesh,
} from "./mesh.js";
import { loadMeshFile, normalizeMesh, packObstacleMeshBuffers } from "./mesh_io.js";
import { SIM_PARAMS, DAT_PARAMS, packUniforms } from "./uniforms.js";
import { HASH_TABLE_SIZE, MAX_VT_PAIRS, MAX_EE_PAIRS, encodeSubsteps } from "./step_sequence.js";
import { SmokeSolver } from "./smoke.js";

const EXPECTED_V3_WEIGHTS = 13384;
const EXPECTED_V2_WEIGHTS = 11272;
const EXPECTED_V1_WEIGHTS = 9160;

// --- Minimal 3D Linear Algebra (Column-Major Mat4 for WGSL) ---
function vec3Sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function vec3Add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function vec3Scale(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
function vec3Dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function vec3Cross(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function vec3Len(a) { return Math.hypot(a[0], a[1], a[2]); }
function vec3Norm(a) { const l = vec3Len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }

function eulerBasis(pitch, yaw, roll) {
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cr = Math.cos(roll), sr = Math.sin(roll);
  // R = Ry * Rx * Rz -> columns are local X, Y, Z axes in world space
  const r0 = [cy * cr + sy * sp * sr, cp * sr, -sy * cr + cy * sp * sr];
  const r1 = [-cy * sr + sy * sp * cr, cp * cr, sy * sr + cy * sp * cr];
  const r2 = [sy * cp, -sp, cy * cp];
  return [vec3Norm(r0), vec3Norm(r1), vec3Norm(r2)];
}

function mat4Perspective(fovy, aspect, near, far) {
  const f = 1.0 / Math.tan(fovy * 0.5);
  const nf = 1.0 / (near - far);
  return new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, far * nf, -1,
    0, 0, far * near * nf, 0,
  ]);
}

function mat4Ortho(l, r, b, t, near, far) {
  const rl = 1.0 / (r - l), tb = 1.0 / (t - b), nf = 1.0 / (near - far);
  return new Float32Array([
    2 * rl, 0, 0, 0,
    0, 2 * tb, 0, 0,
    0, 0, nf, 0,
    -(r + l) * rl, -(t + b) * tb, near * nf, 1,
  ]);
}

function evalPolicyMlp(policy, obs) {
  if (!policy || !policy.layers) return null;
  let x = obs;
  for (let li = 0; li < policy.layers.length; li++) {
    const { in: nIn, out: nOut, w, b } = policy.layers[li];
    const y = new Float32Array(nOut);
    const isLast = li === policy.layers.length - 1;
    for (let o = 0; o < nOut; o++) {
      let acc = b[o];
      const row = w[o];
      for (let k = 0; k < nIn; k++) acc += row[k] * x[k];
      y[o] = isLast ? Math.tanh(acc) * (policy.action_scale ?? 0.045) : Math.tanh(acc);
    }
    x = y;
  }
  return x;
}

function mat4LookAt(eye, target, up) {
  const z = vec3Norm(vec3Sub(eye, target));
  const x = vec3Norm(vec3Cross(up, z));
  const y = vec3Cross(z, x);
  return new Float32Array([
    x[0], y[0], z[0], 0,
    x[1], y[1], z[1], 0,
    x[2], y[2], z[2], 0,
    -vec3Dot(x, eye), -vec3Dot(y, eye), -vec3Dot(z, eye), 1,
  ]);
}

function mat4Mul(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

// --- Static Render Meshes (Unit Sphere + Unit Box with normals) ---
function buildUnitSphere(stacks = 28, slices = 44) {
  const verts = [];
  for (let i = 0; i < stacks; i++) {
    const phi0 = (i / stacks) * Math.PI;
    const phi1 = ((i + 1) / stacks) * Math.PI;
    for (let j = 0; j < slices; j++) {
      const th0 = (j / slices) * Math.PI * 2;
      const th1 = ((j + 1) / slices) * Math.PI * 2;
      const pt = (p, t) => [Math.sin(p) * Math.cos(t), Math.cos(p), Math.sin(p) * Math.sin(t)];
      const a = pt(phi0, th0), b = pt(phi1, th0), c = pt(phi1, th1), d = pt(phi0, th1);
      verts.push(...a, ...b, ...c, ...a, ...c, ...d);
    }
  }
  return new Float32Array(verts);
}

function buildUnitBox() {
  const faces = [
    { n: [1, 0, 0], c: [[1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, 1]] },
    { n: [-1, 0, 0], c: [[-1, -1, 1], [-1, 1, 1], [-1, 1, -1], [-1, -1, -1]] },
    { n: [0, 1, 0], c: [[-1, 1, -1], [-1, 1, 1], [1, 1, 1], [1, 1, -1]] },
    { n: [0, -1, 0], c: [[-1, -1, 1], [-1, -1, -1], [1, -1, -1], [1, -1, 1]] },
    { n: [0, 0, 1], c: [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]] },
    { n: [0, 0, -1], c: [[1, -1, -1], [-1, -1, -1], [-1, 1, -1], [1, 1, -1]] },
  ];
  const out = [];
  for (const f of faces) {
    const [a, b, c, d] = f.c;
    for (const v of [a, b, c, a, c, d]) out.push(...v, ...f.n);
  }
  return new Float32Array(out);
}

// --- Unified Scene Builder (Cloth + Volumetric Neo-Hookean Tets + 2-Level V-Cycle Graph) ---
const LAYER_PALETTE = [
  [0.82, 0.36, 0.28], // Warm terracotta
  [0.32, 0.56, 0.80], // Studio cobalt
  [0.88, 0.84, 0.74], // Warm linen ivory
];

function buildScene(preset, customData = null) {
  const posArr = [];      // [N * 4]: x, y, z, mass
  const restArr = [];     // [N * 4]: rx, ry, rz, layer_id
  const pinArr = [];      // [N]
  const metaArr = [];     // [N * 4]: r, g, b, mat_type (0.22=hair, 0.5=cloth, 0.9=jelly)
  const clusterIdArr = [];// [N]
  const faceList = [];    // { a, b, c, isCloth }
  const tetList = [];     // { v: [4], E, nu }
  const graphEdges = [];  // all fine edges (cloth + interior tet + rod) for Tiny-NeDO CSR
  const surfEdgeMap = new Map();
  let rods = null;
  let rlFold = null;
  let defaultWind = [0, 0, 0];
  let defaultWindDrag = 0.0;

  let layerCounter = 0;
  let clusterOffset = 0;
  let mu = 24.0, ka = 40.0, kb = 1.6e-3, friction = 0.65, damping = 0.55;
  let contactK = 3200.0, sdfK = 5000.0, contactR = 0.0085, queryRadius = 0.020;
  let maxEdgeStep = 0.036;

  // Dynamic colliders (both interactive & draggable!)
  let sphere = { x: 0, y: 0.23, z: 0, r: 0.0, vx: 0, vy: 0, vz: 0, spin: false, swing: false, dropThrough: false };
  let box = {
    active: false, x: 0, y: 0.20, z: 0, hx: 0.20, hy: 0.14, hz: 0.20,
    pitch: 0, yaw: 0, roll: 0, vx: 0, vy: 0, vz: 0, dynamic: false,
  };
  let gpuRigid = null;
  let useVoxelSdf = false;
  let forceNoUpsample = false;
  let tearConfig = {
    enableTear: false, enablePlastic: false,
    yieldThresh: 1.22, yieldRate: 0.14, tearThresh: 1.50, minDmScale: 1.5,
  };

  function addClothGrid({
    nx, ny, sizeX, sizeY, y0, vertical = false, color, pinFn = () => false,
    density = 0.22, yaw = 0, scale = 1.0,
  }) {
    const vOff = posArr.length / 4;
    const layerId = layerCounter++;
    const patch = 4;
    const cx = Math.ceil(nx / patch), cy = Math.ceil(ny / patch);
    const cosY = Math.cos(yaw), sinY = Math.sin(yaw);
    maxEdgeStep = Math.max(maxEdgeStep, (sizeX * scale) / (nx - 1), (sizeY * scale) / (ny - 1));

    for (let ix = 0; ix < nx; ix++) {
      for (let iz = 0; iz < ny; iz++) {
        const u = ix / (nx - 1) - 0.5;
        const w = iz / (ny - 1) - 0.5;
        let px, py, pz;
        if (!vertical) {
          const rx = u * sizeX * scale;
          const rz = w * sizeY * scale;
          px = cosY * rx - sinY * rz;
          py = y0;
          pz = sinY * rx + cosY * rz;
        } else {
          px = u * sizeX * scale;
          py = y0 - (iz / (ny - 1)) * sizeY * scale;
          pz = 0.02 * Math.sin(u * 6.0);
        }
        posArr.push(px, py, pz, 0);
        restArr.push(px, py, pz, layerId);
        pinArr.push(pinFn(ix, iz, nx, ny) ? 1.0 : 0.0);
        metaArr.push(color[0], color[1], color[2], 0.5);
        clusterIdArr.push(clusterOffset + Math.floor(ix / patch) * cy + Math.floor(iz / patch));
      }
    }
    clusterOffset += cx * cy;

    const localFaces = [];
    for (let ix = 0; ix < nx - 1; ix++) {
      for (let iz = 0; iz < ny - 1; iz++) {
        const i00 = vOff + ix * ny + iz;
        const i10 = vOff + (ix + 1) * ny + iz;
        const i01 = vOff + ix * ny + (iz + 1);
        const i11 = vOff + (ix + 1) * ny + (iz + 1);
        if ((ix + iz) % 2 === 0) {
          localFaces.push([i00, i10, i11], [i00, i11, i01]);
        } else {
          localFaces.push([i00, i10, i01], [i10, i11, i01]);
        }
      }
    }
    // Accumulate vertex mass from triangle areas
    const getP = (i) => [posArr[i * 4], posArr[i * 4 + 1], posArr[i * 4 + 2]];
    for (const [a, b, c] of localFaces) {
      faceList.push({ a, b, c, isCloth: true });
      const area = Math.max(0.5 * vec3Len(vec3Cross(vec3Sub(getP(b), getP(a)), vec3Sub(getP(c), getP(a)))), 1e-8);
      posArr[a * 4 + 3] += (area / 3) * density;
      posArr[b * 4 + 3] += (area / 3) * density;
      posArr[c * 4 + 3] += (area / 3) * density;
    }
    for (let i = vOff; i < posArr.length / 4; i++) {
      posArr[i * 4 + 3] = Math.max(posArr[i * 4 + 3], 1e-5);
    }
  }

  function addTetCube({
    nx, ny, nz, sizeX, sizeY, sizeZ, center, density = 600.0,
    E_outer = 16000.0, E_core = 240000.0, nu = 0.37,
    outerColor = [0.22, 0.78, 0.64], coreColor = [0.95, 0.52, 0.25],
    tilt = [0.18, 0.35, -0.14],
  }) {
    const vOff = posArr.length / 4;
    const layerId = layerCounter++;
    const patch = 2;
    const cy = Math.ceil(ny / patch), cz = Math.ceil(nz / patch);
    const [ax, ay, az] = eulerBasis(tilt[0], tilt[1], tilt[2]);
    maxEdgeStep = Math.max(maxEdgeStep, sizeX / (nx - 1), sizeY / (ny - 1), sizeZ / (nz - 1));

    const idx = (i, j, k) => vOff + i * (ny * nz) + j * nz + k;
    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < ny; j++) {
        for (let k = 0; k < nz; k++) {
          const lx = (i / (nx - 1) - 0.5) * sizeX;
          const ly = (j / (ny - 1) - 0.5) * sizeY;
          const lz = (k / (nz - 1) - 0.5) * sizeZ;
          const px = center[0] + lx * ax[0] + ly * ay[0] + lz * az[0];
          const py = center[1] + lx * ax[1] + ly * ay[1] + lz * az[1];
          const pz = center[2] + lx * ax[2] + ly * ay[2] + lz * az[2];
          posArr.push(px, py, pz, 0);
          restArr.push(px, py, pz, layerId);
          pinArr.push(0.0);
          // Visual gradient showing softer outer shell vs stiffer inner core feel
          const radial = Math.hypot(i / (nx - 1) - 0.5, j / (ny - 1) - 0.5, k / (nz - 1) - 0.5);
          const blend = Math.max(0, Math.min(1, (radial - 0.22) * 2.5));
          const col = [
            coreColor[0] * (1 - blend) + outerColor[0] * blend,
            coreColor[1] * (1 - blend) + outerColor[1] * blend,
            coreColor[2] * (1 - blend) + outerColor[2] * blend,
          ];
          metaArr.push(col[0], col[1], col[2], 0.92); // mat_type >= 0.75 => glossy jelly PBR
          clusterIdArr.push(clusterOffset + Math.floor(i / patch) * (cy * cz) + Math.floor(j / patch) * cz + Math.floor(k / patch));
        }
      }
    }
    clusterOffset += Math.ceil(nx / patch) * cy * cz;

    const getP = (i) => [posArr[i * 4], posArr[i * 4 + 1], posArr[i * 4 + 2]];
    const bFaceMap = new Map();
    const regTet = (raw) => {
      let [v0, v1, v2, v3] = raw;
      const p0 = getP(v0), p1 = getP(v1), p2 = getP(v2), p3 = getP(v3);
      let det = vec3Dot(vec3Sub(p1, p0), vec3Cross(vec3Sub(p2, p0), vec3Sub(p3, p0)));
      if (det < 0) { const tmp = v1; v1 = v2; v2 = tmp; det = -det; }
      const vol = Math.max(det / 6.0, 1e-8);
      // Heterogeneous stiffness: inner 35% core is E_core (up to 15:1 contrast!)
      const cxT = (p0[0] + p1[0] + p2[0] + p3[0]) * 0.25 - center[0];
      const cyT = (p0[1] + p1[1] + p2[1] + p3[1]) * 0.25 - center[1];
      const czT = (p0[2] + p1[2] + p2[2] + p3[2]) * 0.25 - center[2];
      const rNorm = Math.hypot(cxT / (sizeX * 0.5), cyT / (sizeY * 0.5), czT / (sizeZ * 0.5));
      const E = rNorm < 0.52 ? E_core : E_outer;
      tetList.push({ v: [v0, v1, v2, v3], E, nu });

      const mShare = (vol * density) / 4.0;
      posArr[v0 * 4 + 3] += mShare; posArr[v1 * 4 + 3] += mShare;
      posArr[v2 * 4 + 3] += mShare; posArr[v3 * 4 + 3] += mShare;

      // Register all 6 tet edges in fine GNN graph
      const vs = [v0, v1, v2, v3];
      for (let a = 0; a < 4; a++) {
        for (let b = a + 1; b < 4; b++) graphEdges.push([vs[a], vs[b]]);
      }
      // Track exterior boundary faces (appear in exactly 1 tet)
      const tetFaces = [[v0, v1, v2, v3], [v0, v3, v1, v2], [v0, v2, v3, v1], [v1, v3, v2, v0]];
      for (const [a, b, c, opp] of tetFaces) {
        const key = [a, b, c].sort((x, y) => x - y).join("_");
        if (bFaceMap.has(key)) bFaceMap.get(key).count++;
        else bFaceMap.set(key, { a, b, c, opp, count: 1 });
      }
    };

    for (let i = 0; i < nx - 1; i++) {
      for (let j = 0; j < ny - 1; j++) {
        for (let k = 0; k < nz - 1; k++) {
          const v000 = idx(i, j, k), v100 = idx(i + 1, j, k);
          const v010 = idx(i, j + 1, k), v110 = idx(i + 1, j + 1, k);
          const v001 = idx(i, j, k + 1), v101 = idx(i + 1, j, k + 1);
          const v011 = idx(i, j + 1, k + 1), v111 = idx(i + 1, j + 1, k + 1);
          if ((i + j + k) % 2 === 0) {
            regTet([v000, v100, v110, v101]); regTet([v000, v110, v010, v011]);
            regTet([v000, v001, v101, v011]); regTet([v111, v110, v101, v011]);
            regTet([v000, v110, v101, v011]);
          } else {
            regTet([v100, v110, v010, v111]); regTet([v000, v100, v010, v001]);
            regTet([v100, v101, v111, v001]); regTet([v010, v011, v111, v001]);
            regTet([v100, v010, v111, v001]);
          }
        }
      }
    }
    for (let i = vOff; i < posArr.length / 4; i++) {
      posArr[i * 4 + 3] = Math.max(posArr[i * 4 + 3], 1e-4);
    }
    // Orient boundary triangles outward & register as visual/contact faces (isCloth = false!)
    for (const bf of bFaceMap.values()) {
      if (bf.count !== 1) continue;
      let { a, b, c, opp } = bf;
      const pa = getP(a), pb = getP(b), pc = getP(c), po = getP(opp);
      const n = vec3Cross(vec3Sub(pb, pa), vec3Sub(pc, pa));
      if (vec3Dot(n, vec3Sub(pa, po)) < 0) { const tmp = b; b = c; c = tmp; }
      faceList.push({ a, b, c, isCloth: false });
    }
  }

  // --- Scene Presets ---
  if (preset === "sphere3") {
    sphere = { x: 0, y: 0.23, z: 0, r: 0.21, vx: 0, vy: 0, vz: 0, spin: true, swing: false };
    mu = 24.0; ka = 40.0; kb = 1.8e-3; friction = 0.72;
    for (let l = 0; l < 3; l++) {
      addClothGrid({
        nx: 27, ny: 27, sizeX: 1.02, sizeY: 1.02, y0: 0.46 + l * 0.015,
        color: LAYER_PALETTE[l], yaw: l * 0.26, scale: 1.0 - l * 0.08,
      });
    }
  } else if (preset === "trampoline") {
    // Coupled Volumetric Neo-Hookean Jelly Cube dropping onto a taut Silk Trampoline!
    mu = 52.0; ka = 85.0; kb = 2.4e-3; friction = 0.60; damping = 0.55;
    contactK = 6500.0; sdfK = 8000.0; contactR = 0.010; queryRadius = 0.024;
    addClothGrid({
      nx: 25, ny: 25, sizeX: 1.12, sizeY: 1.12, y0: 0.34,
      color: [0.34, 0.56, 0.82], density: 0.32,
      pinFn: (ix, iz, nx, ny) =>
        (ix <= 1 || ix >= nx - 2) && (iz <= 1 || iz >= ny - 2),
    });
    addTetCube({
      nx: 6, ny: 6, nz: 6, sizeX: 0.28, sizeY: 0.28, sizeZ: 0.28,
      center: [0.0, 0.64, 0.0], density: 42.0,
      E_outer: 5200.0, E_core: 52000.0, nu: 0.36,
      outerColor: [0.92, 0.42, 0.32], coreColor: [1.0, 0.78, 0.32],
      tilt: [0.22, 0.45, -0.18],
    });
  } else if (preset === "jelly") {
    // 8x8x8 Heterogeneous 10:1 Volumetric Neo-Hookean Jello bouncing & tumbling off a tilted ABD ramp!
    friction = 0.25; damping = 0.22; contactK = 8000.0; sdfK = 28000.0; contactR = 0.009;
    box = {
      active: true, x: 0.05, y: 0.14, z: 0.0, hx: 0.26, hy: 0.07, hz: 0.26,
      pitch: 0.12, yaw: 0.35, roll: -0.34, vx: 0, vy: 0, vz: 0, dynamic: false,
    };
    addTetCube({
      nx: 8, ny: 8, nz: 8, sizeX: 0.34, sizeY: 0.34, sizeZ: 0.34,
      center: [-0.04, 0.72, 0.0], density: 520.0,
      E_outer: 4800.0, E_core: 48000.0, nu: 0.37,
      outerColor: [0.20, 0.80, 0.64], coreColor: [0.95, 0.68, 0.25],
      tilt: [0.24, 0.55, -0.18],
    });
  } else if (preset === "abd_box") {
    // Hybrid Oriented Rigid ABD Box + 2-Layer Cloth (box tilts/rocks & can be dragged/flung!)
    mu = 24.0; ka = 42.0; kb = 1.6e-3; friction = 0.68;
    box = {
      active: true, x: 0.0, y: 0.20, z: 0.0, hx: 0.22, hy: 0.16, hz: 0.22,
      pitch: 0.18, yaw: 0.42, roll: 0.10, vx: 0, vy: 0, vz: 0, dynamic: true,
    };
    for (let l = 0; l < 2; l++) {
      addClothGrid({
        nx: 25, ny: 25, sizeX: 1.04, sizeY: 1.04, y0: 0.44 + l * 0.016,
        color: LAYER_PALETTE[l + 1], yaw: l * 0.32, scale: 1.0 - l * 0.08,
      });
    }
  } else if (preset === "pull") {
    sphere = { x: 0, y: 0.08, z: 0, r: 0.14, vx: 0, vy: 0, vz: 0, spin: false, swing: false, dropThrough: false };
    mu = 20.0; ka = 32.0; kb = 1.2e-3; friction = 0.55;
    addClothGrid({ nx: 37, ny: 37, sizeX: 1.10, sizeY: 1.10, y0: 0.28, color: LAYER_PALETTE[0] });
  } else if (preset === "hammock2way") {
    // Zero-Readback Two-Way GPU Rigid-Deformable Coupling:
    // Heavy rigid box drops off-center onto a taut woven cloth hammock, sags it, rebounds & spins on GPU!
    mu = 64.0; ka = 96.0; kb = 2.0e-3; friction = 0.62; damping = 0.36;
    contactK = 5500.0; sdfK = 8500.0; contactR = 0.011; queryRadius = 0.022;
    addClothGrid({
      nx: 27, ny: 27, sizeX: 1.16, sizeY: 0.90, y0: 0.36,
      color: [0.30, 0.54, 0.82], density: 0.28,
      pinFn: (ix, iz, nx, ny) =>
        (ix === 0 || ix === nx - 1) && (iz <= 3 || iz >= ny - 4 || Math.abs(iz - (ny - 1) * 0.5) <= 2),
    });
    const qRaw = [0.16, 0.24, -0.14, 0.946];
    const qLen = Math.hypot(qRaw[0], qRaw[1], qRaw[2], qRaw[3]);
    gpuRigid = [{
      pos: [0.07, 0.72, -0.04],
      invMass: 0.78,
      vel: [0.0, -0.45, 0.0],
      rad: 0.14,
      quat: qRaw.map((v) => v / qLen),
      omega: [0.45, 0.85, -0.55],
      invInertia: 22.0,
      half: [0.145, 0.105, 0.145],
      kind: 2.0,
      impulseGain: 1.15,
    }];
  } else if (preset === "torusknot") {
    // 64^3 rgba16float 3D Texture Voxel SDF: silk ribbon draping over a sculpted (2,3) Torus Knot!
    useVoxelSdf = true;
    mu = 22.0; ka = 36.0; kb = 1.3e-3; friction = 0.48; damping = 0.46;
    contactK = 3600.0; sdfK = 7500.0; contactR = 0.011; queryRadius = 0.022;
    addClothGrid({
      nx: 35, ny: 21, sizeX: 0.80, sizeY: 0.44, y0: 0.45, yaw: 0.52,
      color: [0.88, 0.38, 0.28], density: 0.22,
    });
  } else if (preset === "tear") {
    // Live Cloth Tearing + Elastoplastic Yield: heavy steel sphere tears through a 4-corner crimson silk canopy!
    forceNoUpsample = true;
    tearConfig = {
      enableTear: true, enablePlastic: true,
      yieldThresh: 1.09, yieldRate: 0.22, tearThresh: 1.24, minDmScale: 1.5,
    };
    sphere = { x: 0.0, y: 0.78, z: 0.0, r: 0.16, vx: 0, vy: -1.15, vz: 0, spin: false, swing: false, dropThrough: true };
    mu = 32.0; ka = 50.0; kb = 1.0e-3; friction = 0.28; damping = 0.34;
    contactK = 3400.0; sdfK = 10500.0; contactR = 0.011; queryRadius = 0.022;
    addClothGrid({
      nx: 35, ny: 35, sizeX: 1.06, sizeY: 1.06, y0: 0.48,
      color: [0.64, 0.13, 0.17], density: 0.22,
      pinFn: (ix, iz, nx, ny) =>
        (ix <= 2 || ix >= nx - 3) && (iz <= 2 || iz >= ny - 3),
    });
  } else if (preset === "rl_fold") {
    // Autonomous PPO Cloth-Folding RL Policy live in WebGPU (dual robotic gripper pins)!
    mu = 30.0; ka = 36.0; kb = 1.2e-3; friction = 0.52; damping = 0.46;
    contactK = 4200.0; sdfK = 6000.0; contactR = 0.009; queryRadius = 0.020;
    addClothGrid({
      nx: 16, ny: 16, sizeX: 0.60, sizeY: 0.60, y0: 0.03,
      color: [0.22, 0.76, 0.62], density: 0.28,
      pinFn: (ix, iz, nx) => iz === 0 && (ix === 0 || ix === nx - 1),
    });
    rlFold = {
      gripV0: 0,
      gripV1: 15 * 16,
      targetV0: 15,
      targetV1: 15 * 16 + 15,
      midV: 8 * 16 + 8,
      g0: [-0.30, 0.03, -0.30],
      g1: [0.30, 0.03, -0.30],
      step: 0,
      epSteps: 48,
      holdSteps: 42,
    };
  } else if (preset === "hair_rods") {
    // Cosserat / Discrete Elastic Rods (64 flowing hair strands x 20 nodes = 1,280 nodes) on Tiny-NeDO v3!
    forceNoUpsample = true;
    sphere = { x: 0, y: 0.56, z: 0, r: 0.21, vx: 0, vy: 0, vz: 0, spin: true, swing: false, dropThrough: false };
    mu = 24.0; ka = 36.0; kb = 1.2e-3; friction = 0.22; damping = 0.34;
    sdfK = 7000.0; contactR = 0.011; queryRadius = 0.022;
    defaultWind = [3.6, 0.35, 1.2];
    defaultWindDrag = 0.22;

    const numStrands = 96;
    const nodesPerStrand = 20;
    const segLen = 0.027;
    const rootInfo = [];
    const rodSegs = [];
    const rodSegMeta = [];
    const rodBends = [];
    const rodBendMeta = [];
    const ribbonDraw = [];
    const ribbonMeta = [];
    const goldenAngle = Math.PI * (3 - Math.sqrt(5));

    for (let s = 0; s < numStrands; s++) {
      const f = (s + 0.5) / numStrands;
      // Anchor across top dome (polar theta from 0.12 to 1.15 rad)
      const phi = 0.12 + 1.03 * Math.sqrt(f);
      const theta = s * goldenAngle;
      const nx0 = Math.sin(phi) * Math.cos(theta);
      const ny0 = Math.cos(phi);
      const nz0 = Math.sin(phi) * Math.sin(theta);
      const rad = sphere.r + 0.008;
      const rx = sphere.x + nx0 * rad;
      const ry = sphere.y + ny0 * rad;
      const rz = sphere.z + nz0 * rad;
      rootInfo.push({ lx: nx0 * rad, ly: ny0 * rad, lz: nz0 * rad, baseV: s * nodesPerStrand });

      // Rich natural espresso / auburn / warm-copper hair strands
      const tone = (s * 0.6180339) % 1.0;
      const baseCol = [
        0.24 + 0.34 * tone,
        0.11 + 0.18 * tone,
        0.05 + 0.08 * tone,
      ];

      const vBase = posArr.length / 4;
      for (let k = 0; k < nodesPerStrand; k++) {
        const t = k / (nodesPerStrand - 1);
        const px = rx + nx0 * (k * segLen * 0.42);
        const py = ry + ny0 * (k * segLen * 0.18) - k * segLen * 0.88;
        const pz = rz + nz0 * (k * segLen * 0.42);
        const m = 0.0018 * (1.0 - 0.35 * t);
        posArr.push(px, py, pz, m);
        restArr.push(px, py, pz, 0);
        pinArr.push(k === 0 ? 1.0 : 0.0);
        const colK = [
          baseCol[0] * (0.72 + 0.42 * t),
          baseCol[1] * (0.68 + 0.44 * t),
          baseCol[2] * (0.62 + 0.46 * t),
        ];
        metaArr.push(colK[0], colK[1], colK[2], 0.22); // mat_type < 0.35 => hair sheen!
        clusterIdArr.push(clusterOffset + Math.floor(k / 4));

        // 2 ribbon vertices per physics rod node
        ribbonMeta.push(colK[0], colK[1], colK[2], 0.22);
        ribbonMeta.push(colK[0] * 0.92, colK[1] * 0.92, colK[2] * 0.92, 0.22);

        if (k > 0) {
          const u = vBase + k - 1, v = vBase + k;
          rodSegs.push(u, v);
          rodSegMeta.push(segLen, 42.0, 0, 0);
          graphEdges.push([u, v]);
          const r00 = u * 2, r01 = u * 2 + 1, r10 = v * 2, r11 = v * 2 + 1;
          ribbonDraw.push(r00, r10, r11, r00, r11, r01);
        }
        if (k >= 2) {
          rodBends.push(vBase + k - 2, vBase + k - 1, vBase + k, 0);
          rodBendMeta.push(0.018 * (1.0 - 0.45 * t), segLen, segLen, 0);
          graphEdges.push([vBase + k - 2, vBase + k]);
        }
      }
      clusterOffset += Math.ceil(nodesPerStrand / 4);
    }
    rods = {
      numStrands,
      nodesPerStrand,
      numSegs: rodSegs.length / 2,
      numBends: rodBends.length / 4,
      segs: new Uint32Array(rodSegs),
      segMeta: new Float32Array(rodSegMeta),
      bends: new Uint32Array(rodBends),
      bendMeta: new Float32Array(rodBendMeta),
      ribbonDrawIds: new Uint32Array(ribbonDraw),
      ribbonMeta: new Float32Array(ribbonMeta),
      ribbonN: numStrands * nodesPerStrand * 2,
      ribbonVertCount: ribbonDraw.length,
      rootInfo,
    };
  } else if (preset === "custom_cloth" && customData) {
    // User drag-and-dropped .glb / .obj simulated directly as 3-level Tiny-NeDO v3 cloth!
    const cm = buildClothFromIndexedMesh(customData.positions, customData.indices, { density: 0.25, kb: 1.4e-3 });
    const cN = cm.positions.length / 4;
    const cF = cm.faces.length / 4;
    for (let i = 0; i < cN; i++) {
      posArr.push(cm.positions[i * 4], cm.positions[i * 4 + 1], cm.positions[i * 4 + 2], cm.positions[i * 4 + 3]);
      restArr.push(cm.restPos[i * 4], cm.restPos[i * 4 + 1], cm.restPos[i * 4 + 2], 0);
      pinArr.push(cm.pinned[i]);
      metaArr.push(0.32, 0.62, 0.84, 0.5);
      clusterIdArr.push(cm.clusterId[i]);
    }
    clusterOffset = cm.clusterInvSize.length;
    for (let fi = 0; fi < cF; fi++) {
      faceList.push({ a: cm.faces[fi * 4], b: cm.faces[fi * 4 + 1], c: cm.faces[fi * 4 + 2], isCloth: true });
    }
    mu = 24.0; ka = 38.0; kb = 1.4e-3; friction = 0.50;
  } else if (preset === "custom_sdf") {
    // User drag-and-dropped .glb / .obj baked into 64^3 3D SDF on GPU + fresh coral silk drape!
    useVoxelSdf = true;
    mu = 22.0; ka = 36.0; kb = 1.3e-3; friction = 0.48; damping = 0.46;
    contactK = 3600.0; sdfK = 7500.0; contactR = 0.011; queryRadius = 0.022;
    const topY = customData?.topY ?? 0.68;
    addClothGrid({
      nx: 33, ny: 33, sizeX: 0.96, sizeY: 0.96, y0: topY + 0.08,
      color: [0.88, 0.40, 0.30], density: 0.22,
    });
  } else {
    // "curtain"
    sphere = { x: 0, y: 0.48, z: -0.22, r: 0.17, vx: 0, vy: 0, vz: 0, spin: false, swing: true, dropThrough: false };
    mu = 26.0; ka = 42.0; kb = 1.4e-3; friction = 0.45;
    addClothGrid({
      nx: 33, ny: 33, sizeX: 1.05, sizeY: 0.95, y0: 1.08, vertical: true,
      color: LAYER_PALETTE[0],
      pinFn: (ix, iz, nx) => iz === 0 && (ix === 0 || ix === nx - 1 || ix === Math.floor(nx / 2)),
    });
  }

  const N = posArr.length / 4;
  const F = faceList.length;
  const T = tetList.length;
  const positions = new Float32Array(posArr);
  const restPos = new Float32Array(restArr);
  const pinned = new Float32Array(pinArr);
  const meta = new Float32Array(metaArr);
  const clusterId = new Uint32Array(clusterIdArr);
  const C = Math.max(1, clusterOffset);
  const restExclR2 = (maxEdgeStep * 2.25) ** 2;

  const faces = new Uint32Array(Math.max(F, 1) * 4);
  const faceDmInv = new Float32Array(Math.max(F, 1) * 4);
  const faceArea = new Float32Array(Math.max(F, 1));
  const getP = (i) => [positions[i * 4], positions[i * 4 + 1], positions[i * 4 + 2]];

  for (let fi = 0; fi < F; fi++) {
    const { a, b, c, isCloth } = faceList[fi];
    faces[fi * 4 + 0] = a; faces[fi * 4 + 1] = b; faces[fi * 4 + 2] = c; faces[fi * 4 + 3] = 0;

    const p0 = getP(a), p1 = getP(b), p2 = getP(c);
    const e1 = vec3Sub(p1, p0), e2 = vec3Sub(p2, p0);
    const cr = vec3Cross(e1, e2);
    const area = Math.max(0.5 * vec3Len(cr), 1e-8);
    faceArea[fi] = isCloth ? area : 0.0; // 0 => skip in cloth_elastic_grad!

    if (isCloth) {
      const uAx = vec3Norm(e1);
      const nAx = vec3Norm(cr);
      const vAx = vec3Cross(nAx, uAx);
      const dm00 = vec3Dot(e1, uAx), dm01 = vec3Dot(e2, uAx);
      const dm10 = vec3Dot(e1, vAx), dm11 = vec3Dot(e2, vAx);
      const invDet = 1.0 / (dm00 * dm11 - dm01 * dm10);
      faceDmInv[fi * 4 + 0] = dm11 * invDet;
      faceDmInv[fi * 4 + 1] = -dm10 * invDet;
      faceDmInv[fi * 4 + 2] = -dm01 * invDet;
      faceDmInv[fi * 4 + 3] = dm00 * invDet;
    }

    for (const [u, v, opp] of [[a, b, c], [b, c, a], [c, a, b]]) {
      const k = u < v ? `${u}_${v}` : `${v}_${u}`;
      if (!surfEdgeMap.has(k)) surfEdgeMap.set(k, { u: Math.min(u, v), v: Math.max(u, v), opps: [], norms: [], isCloth });
      const rec = surfEdgeMap.get(k);
      rec.opps.push(opp);
      rec.norms.push(vec3Norm(cr));
      rec.isCloth = rec.isCloth && isCloth;
    }
  }

  // Build Tetrahedral GPU arrays (tets, tetDmInv rows, tetMat = [vol, mu, lam, 0])
  const tets = new Uint32Array(Math.max(T, 1) * 4);
  const tetDmInv = new Float32Array(Math.max(T, 1) * 12); // 3 vec4/tet
  const tetMat = new Float32Array(Math.max(T, 1) * 4);
  for (let ti = 0; ti < T; ti++) {
    const { v: [v0, v1, v2, v3], E, nu } = tetList[ti];
    tets[ti * 4 + 0] = v0; tets[ti * 4 + 1] = v1; tets[ti * 4 + 2] = v2; tets[ti * 4 + 3] = v3;
    const p0 = getP(v0), d1 = vec3Sub(getP(v1), p0), d2 = vec3Sub(getP(v2), p0), d3 = vec3Sub(getP(v3), p0);
    const c0 = vec3Cross(d2, d3), c1 = vec3Cross(d3, d1), c2 = vec3Cross(d1, d2);
    const det = Math.max(vec3Dot(d1, c0), 1e-10);
    const invDet = 1.0 / det;
    tetDmInv[ti * 12 + 0] = c0[0] * invDet; tetDmInv[ti * 12 + 1] = c0[1] * invDet; tetDmInv[ti * 12 + 2] = c0[2] * invDet;
    tetDmInv[ti * 12 + 4] = c1[0] * invDet; tetDmInv[ti * 12 + 5] = c1[1] * invDet; tetDmInv[ti * 12 + 6] = c1[2] * invDet;
    tetDmInv[ti * 12 + 8] = c2[0] * invDet; tetDmInv[ti * 12 + 9] = c2[1] * invDet; tetDmInv[ti * 12 + 10] = c2[2] * invDet;
    const vol = det / 6.0;
    const tMu = E / (2.0 * (1.0 + nu));
    const tLam = (E * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
    tetMat[ti * 4 + 0] = vol; tetMat[ti * 4 + 1] = tMu; tetMat[ti * 4 + 2] = tLam;
  }

  // Surface edges (for EE contact) + dihedral cloth hinges + full fine CSR graph + 2-level coarse CSR
  const edgesArr = [];
  const hingesArr = [];
  const hingeWArr = [];
  const adjSets = Array.from({ length: N }, (_, i) => new Set([i]));

  for (const e of surfEdgeMap.values()) {
    edgesArr.push(e.u, e.v);
    adjSets[e.u].add(e.v);
    adjSets[e.v].add(e.u);
    if (e.isCloth && e.opps.length === 2) {
      hingesArr.push(e.opps[0], e.opps[1], e.u, e.v);
      hingeWArr.push(kb * vec3Len(vec3Sub(getP(e.v), getP(e.u))));
    }
  }
  for (const [u, v] of graphEdges) {
    adjSets[u].add(v);
    adjSets[v].add(u);
  }

  const csrRowPtr = new Uint32Array(N + 1);
  let totalNbr = 0;
  for (let i = 0; i < N; i++) { csrRowPtr[i] = totalNbr; totalNbr += adjSets[i].size; }
  csrRowPtr[N] = totalNbr;
  const csrNeighbors = new Uint32Array(totalNbr);
  let ptr = 0;
  for (let i = 0; i < N; i++) for (const nb of adjSets[i]) csrNeighbors[ptr++] = nb;

  // Coarse 2-level V-cycle cluster graph (matching train_tiny_nedo_v2.py!)
  const cCounts = new Float32Array(C);
  const cAdjSets = Array.from({ length: C }, (_, c) => new Set([c]));
  for (let i = 0; i < N; i++) {
    const cu = clusterId[i];
    cCounts[cu] += 1;
    for (const nb of adjSets[i]) {
      const cv = clusterId[nb];
      if (cu !== cv) cAdjSets[cu].add(cv);
    }
  }
  const clusterInvSize = new Float32Array(C);
  for (let c = 0; c < C; c++) clusterInvSize[c] = 1.0 / Math.max(cCounts[c], 1.0);
  const coarseRowPtr = new Uint32Array(C + 1);
  let cTotalNbr = 0;
  for (let c = 0; c < C; c++) { coarseRowPtr[c] = cTotalNbr; cTotalNbr += cAdjSets[c].size; }
  coarseRowPtr[C] = cTotalNbr;
  const coarseNeighbors = new Uint32Array(Math.max(cTotalNbr, 1));
  let cPtr = 0;
  for (let c = 0; c < C; c++) for (const nb of cAdjSets[c]) coarseNeighbors[cPtr++] = nb;

  // Level-2 Ultra-Coarse Super-Cluster Graph for Tiny-NeDO v3 (3-Level V-Cycle)
  const superG = buildCoarseGraph(C, coarseRowPtr, coarseNeighbors, 16);
  const S2 = superG.numClusters;

  // 4x Loop GPU Subdivision Cage Bindings over all visual faces (cloth + tet surface!)
  const edgeMidIdx = new Map();
  const fineBindings = [];
  for (let i = 0; i < N; i++) {
    fineBindings.push({
      idx: [i, i, i, i], w: [1, 0, 0, 0],
      meta: [meta[i * 4], meta[i * 4 + 1], meta[i * 4 + 2], meta[i * 4 + 3]],
    });
  }
  for (const [k, e] of surfEdgeMap.entries()) {
    const mid = fineBindings.length;
    edgeMidIdx.set(k, mid);
    const m = [meta[e.u * 4], meta[e.u * 4 + 1], meta[e.u * 4 + 2], meta[e.u * 4 + 3]];
    // Crease-preserving Loop stencil: sharp edges (e.g. 90 deg cube creases) use linear midpoint (zero sawtooth!)
    const isSmoothInterior = e.opps.length === 2 && vec3Dot(e.norms[0], e.norms[1]) > 0.72;
    if (isSmoothInterior) {
      fineBindings.push({ idx: [e.u, e.v, e.opps[0], e.opps[1]], w: [0.375, 0.375, 0.125, 0.125], meta: m });
    } else {
      fineBindings.push({ idx: [e.u, e.v, e.u, e.v], w: [0.5, 0.5, 0.0, 0.0], meta: m });
    }
  }
  const fineFacesArr = [];
  const getMid = (u, v) => edgeMidIdx.get(u < v ? `${u}_${v}` : `${v}_${u}`);
  for (let fi = 0; fi < F; fi++) {
    const { a, b, c } = faceList[fi];
    const mab = getMid(a, b), mbc = getMid(b, c), mca = getMid(c, a);
    fineFacesArr.push(a, mab, mca, 0, mab, b, mbc, 0, mca, mbc, c, 0, mab, mbc, mca, 0);
  }
  const fineN = fineBindings.length;
  const fineF = F * 4;
  const cageBuf = new ArrayBuffer(fineN * 48);
  const cageU32 = new Uint32Array(cageBuf), cageF32 = new Float32Array(cageBuf);
  const fineMeta = new Float32Array(fineN * 4);
  for (let i = 0; i < fineN; i++) {
    const b = fineBindings[i];
    const base = i * 12;
    cageU32[base + 0] = b.idx[0]; cageU32[base + 1] = b.idx[1];
    cageU32[base + 2] = b.idx[2]; cageU32[base + 3] = b.idx[3];
    cageF32[base + 4] = b.w[0]; cageF32[base + 5] = b.w[1];
    cageF32[base + 6] = b.w[2]; cageF32[base + 7] = b.w[3];
    fineMeta[i * 4 + 0] = b.meta[0]; fineMeta[i * 4 + 1] = b.meta[1];
    fineMeta[i * 4 + 2] = b.meta[2]; fineMeta[i * 4 + 3] = b.meta[3];
  }

  const coarseDrawIds = new Uint32Array(F * 3);
  for (let fi = 0; fi < F; fi++) {
    coarseDrawIds[fi * 3 + 0] = faces[fi * 4 + 0];
    coarseDrawIds[fi * 3 + 1] = faces[fi * 4 + 1];
    coarseDrawIds[fi * 3 + 2] = faces[fi * 4 + 2];
  }
  const fineFaces = new Uint32Array(fineFacesArr);
  const fineDrawIds = new Uint32Array(fineF * 3);
  for (let fi = 0; fi < fineF; fi++) {
    fineDrawIds[fi * 3 + 0] = fineFaces[fi * 4 + 0];
    fineDrawIds[fi * 3 + 1] = fineFaces[fi * 4 + 1];
    fineDrawIds[fi * 3 + 2] = fineFaces[fi * 4 + 2];
  }

  return {
    preset, N, F, H: hingeWArr.length, E: edgesArr.length / 2, T, C, S2,
    positions, restPos, restExclR2, pinned, meta, faces, faceDmInv, faceArea,
    tets, tetDmInv, tetMat,
    hinges: new Uint32Array(Math.max(hingesArr.length, 4)),
    hingeWeight: new Float32Array(Math.max(hingeWArr.length, 4)),
    edges: new Uint32Array(Math.max(edgesArr.length, 4)),
    csrRowPtr, csrNeighbors, clusterId, clusterInvSize, coarseRowPtr, coarseNeighbors,
    superId: superG.clusterId, superInvSize: superG.clusterInvSize,
    superRowPtr: superG.coarseRowPtr, superNeighbors: superG.coarseNeighbors,
    coarseDrawIds: coarseDrawIds.length ? coarseDrawIds : new Uint32Array(3),
    fineN, fineF,
    fineFaces: fineFaces.length ? fineFaces : new Uint32Array(4),
    fineMeta,
    fineDrawIds: fineDrawIds.length ? fineDrawIds : new Uint32Array(3),
    cageBuf,
    sphere, box, gpuRigid, useVoxelSdf, forceNoUpsample, tearConfig, rods, rlFold,
    defaultWind, defaultWindDrag,
    mu, ka, friction, damping, contactK, sdfK, contactR, queryRadius,
  };
}

// --- WebGPU Engine + Renderer ---
class TinyNedoDemo {
  constructor(device, context, format, shaders, weightBytes, hasF16, isV3 = false, ppoPolicy = null, smokeWeightBytes = null) {
    this.device = device;
    this.context = context;
    this.format = format;
    this.shaders = shaders;
    this.weightBytes = weightBytes;
    this.smokeWeightBytes = smokeWeightBytes;
    this.hasF16 = hasF16;
    this.isV3 = isV3;
    this.ppoPolicy = ppoPolicy;
    this.smokeActive = false;
    this.smoke = null;
    this._smokeLastDom = null;

    this.state = {
      preset: "sphere3",
      paused: false,
      substeps: 2,
      iterations: 6,
      enableEE: true,
      upsample: true,
      wireframe: false,
      wireAlphaOverride: null,
      fabricMode: 0,       // 0=Silk, 1=Linen, 2=Denim
      windSpeed: 0.0,      // User HUD slider extra wind (+X)
      stiffScale: 1.0,     // User HUD slider stiffness multiplier
      mode: "orbit", // "orbit" | "pull" | "collider"
      simTime: 0,
      sphereYaw: 0,
      pullActive: false,
      pullVertex: 0,
      pullTarget: [0, 0.5, 0],
      pullPlaneDist: 1.5,
      colDragActive: false,
      colDragKind: "none", // "sphere" | "box"
      colDragPlaneDist: 1.5,
      colLastPos: [0, 0.25, 0],
      colThrowVel: [0, 0, 0],
    };

    this.camera = { yaw: 0.65, pitch: 0.44, dist: 1.82, target: [0, 0.30, 0] };
    this._initSharedPipelines();
    this.loadScene("sphere3");
  }

  _mkBuf(data, usage) {
    const bytes = data.byteLength ?? data;
    const size = Math.max(16, Math.ceil(bytes / 16) * 16);
    if (typeof data === "number") return this.device.createBuffer({ size, usage });
    const buf = this.device.createBuffer({ size, usage, mappedAtCreation: true });
    const src = data instanceof ArrayBuffer
      ? new Uint8Array(data)
      : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    new Uint8Array(buf.getMappedRange()).set(src);
    buf.unmap();
    return buf;
  }

  _initSharedPipelines() {
    const dev = this.device;
    const VR = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    const ro = (b) => ({ binding: b, visibility: VR, buffer: { type: "read-only-storage" } });
    const un = (b) => ({ binding: b, visibility: VR, buffer: { type: "uniform" } });

    const mPhys = dev.createShaderModule({ label: "physics_grad", code: this.shaders.physics });
    const mTet = dev.createShaderModule({ label: "tet_grad", code: this.shaders.tet });
    const mNedo = dev.createShaderModule({ label: this.hasF16 ? "tiny_nedo_v2_f16" : "tiny_nedo_v2", code: this.shaders.nedo });
    const mSuper = dev.createShaderModule({ label: "tiny_nedo_v3_super", code: this.shaders.superV3 });
    const mRigid = dev.createShaderModule({ label: "rigid_couple", code: this.shaders.rigid });
    const mVoxel = dev.createShaderModule({ label: "voxel_sdf", code: this.shaders.voxel });
    const mBake = dev.createShaderModule({ label: "mesh_to_sdf", code: this.shaders.bakeSdf });
    const mTear = dev.createShaderModule({ label: "tear_plastic", code: this.shaders.tear });
    const mRod = dev.createShaderModule({ label: "rod_grad", code: this.shaders.rod });
    const mDat = dev.createShaderModule({ label: "planar_dat", code: this.shaders.dat });
    const mUp = dev.createShaderModule({ label: "upsample_cage", code: this.shaders.upsample });
    const mNorm = dev.createShaderModule({ label: "normals", code: this.shaders.normals });
    const mRend = dev.createShaderModule({ label: "render", code: this.shaders.render });

    // Dedicated tiny shader builds indirect dispatch args for BOTH VT (offset 0) & EE (offset 16)
    const mInd = dev.createShaderModule({
      label: "build_indirect",
      code: `
        struct IndParams { max_vt: u32, max_ee: u32, _p0: u32, _p1: u32 };
        @group(0) @binding(0) var<uniform> ip: IndParams;
        @group(0) @binding(1) var<storage, read_write> pair_counts: array<atomic<u32>>;
        @group(0) @binding(2) var<storage, read_write> indirect_args: array<u32>;
        @compute @workgroup_size(1)
        fn build_indirect_args() {
          let vt_n = min(atomicLoad(&pair_counts[0]), ip.max_vt);
          atomicStore(&pair_counts[0], vt_n);
          indirect_args[0] = (vt_n + 63u) / 64u;
          indirect_args[1] = 1u;
          indirect_args[2] = 1u;
          indirect_args[3] = 0u;
          let ee_n = min(atomicLoad(&pair_counts[1]), ip.max_ee);
          atomicStore(&pair_counts[1], ee_n);
          indirect_args[4] = (ee_n + 63u) / 64u;
          indirect_args[5] = 1u;
          indirect_args[6] = 1u;
          indirect_args[7] = 0u;
        }
      `,
    });

    this._shaderModules = [
      ["physics_grad.wgsl", mPhys],
      ["tet_grad.wgsl", mTet],
      [this.hasF16 ? "tiny_nedo_v2_f16.wgsl" : "tiny_nedo_v2.wgsl", mNedo],
      ["tiny_nedo_v3_super.wgsl", mSuper],
      ["rigid_couple.wgsl", mRigid],
      ["voxel_sdf.wgsl", mVoxel],
      ["mesh_to_sdf.wgsl", mBake],
      ["tear_plastic.wgsl", mTear],
      ["rod_grad.wgsl", mRod],
      ["planar_dat.wgsl", mDat],
      ["upsample_cage.wgsl", mUp],
      ["normals.wgsl", mNorm],
      ["render.wgsl", mRend],
      ["build_indirect.wgsl", mInd],
    ];

    const cp = (module, entryPoint) =>
      dev.createComputePipeline({ label: entryPoint, layout: "auto", compute: { module, entryPoint } });

    this.pPrepare = cp(mPhys, "prepare_step");
    this.pVertexGrad = cp(mPhys, "vertex_grad_sdf");
    this.pElasticGrad = cp(mPhys, "cloth_elastic_grad");
    this.pTetElastic = cp(mTet, "tet_elastic_grad");
    this.pHashClear = cp(mPhys, "hash_clear");
    this.pHashClearEE = cp(mPhys, "hash_clear_ee");
    this.pHashInsert = cp(mPhys, "hash_insert_faces");
    this.pHashQuery = cp(mPhys, "hash_query_vt");
    this.pHashInsertEE = cp(mPhys, "hash_insert_edges");
    this.pHashQueryEE = cp(mPhys, "hash_query_ee");
    this.pBuildIndirect = cp(mInd, "build_indirect_args");
    this.pVtContactGrad = cp(mPhys, "cloth_vt_contact_grad");
    this.pEeContactGrad = cp(mPhys, "cloth_ee_contact_grad");

    this.pNedoReduce = cp(mNedo, "nedo_reduce");
    this.pNedoEncode = cp(mNedo, "nedo_encode");
    this.pNedoRestrict = cp(mNedo, "nedo_restrict");
    this.pNedoCoarse1 = cp(mNedo, "nedo_coarse1");
    this.pNedoCoarse2 = cp(mNedo, "nedo_coarse2");
    this.pNedoProlong = cp(mNedo, "nedo_prolong");
    this.pNedoUpdate = cp(mNedo, "nedo_update");
    this.pNedoFinish = cp(mNedo, "nedo_finish");

    // Tiny-NeDO v3 Level-2 super-cluster + 2-way GPU rigid + 64^3 3D SDF + tearing pipelines
    this.pSuperClear = cp(mSuper, "super_clear");
    this.pSuperRestrict = cp(mSuper, "super_restrict");
    this.pSuperHop1 = cp(mSuper, "super_hop1");
    this.pSuperHop2 = cp(mSuper, "super_hop2");
    this.pSuperProlong = cp(mSuper, "super_prolong");
    this.pRigidClear = cp(mRigid, "rigid_clear_forces");
    this.pRigidCouple = cp(mRigid, "rigid_contact_couple");
    this.pRigidProject = cp(mRigid, "rigid_project_sdf");
    this.pRigidIntegrate = cp(mRigid, "rigid_integrate");
    this.pVoxelSdfGrad = cp(mVoxel, "voxel_sdf_grad");
    this.pVoxelSdfProject = cp(mVoxel, "voxel_sdf_project");
    this.pBakeSdf = cp(mBake, "bake_mesh_sdf");
    this.pTearPlastic = cp(mTear, "cloth_plastic_and_tear");
    this.pTearHinges = cp(mTear, "cloth_tear_hinges");
    this.pRodGrad = cp(mRod, "rod_stretch_bend_grad");
    this.pRodRibbons = cp(mRod, "build_rod_ribbons");

    this.pDatInit = cp(mDat, "dat_init");
    this.pDatVtTrunc = cp(mDat, "dat_vt_truncate");
    this.pDatEeTrunc = cp(mDat, "dat_ee_truncate");
    this.pDatApplyPred = cp(mDat, "dat_apply_pred");
    this.pDatApply = cp(mDat, "dat_apply_and_accept");
    this.pDatCommitScale = cp(mDat, "dat_commit_scale");
    this.pFinishStep = cp(mDat, "finish_step");

    this.pUpsample = cp(mUp, "upsample_render_mesh");
    this.pClearNorm = cp(mNorm, "clear_normals");
    this.pAccumNorm = cp(mNorm, "accum_normals");
    this.pFinalNorm = cp(mNorm, "finalize_normals");

    // 2D & 3D Eulerian Smoke Solver (reuses the exact Tiny-NeDO v3 V-cycle pipelines above)
    if (this.smokeWeightBytes && this.shaders.smokeSim && this.shaders.smokeRender) {
      this.smoke = new SmokeSolver(
        dev,
        this.format,
        {
          pNedoReduce: this.pNedoReduce,
          pNedoEncode: this.pNedoEncode,
          pNedoRestrict: this.pNedoRestrict,
          pNedoCoarse1: this.pNedoCoarse1,
          pSuperClear: this.pSuperClear,
          pSuperRestrict: this.pSuperRestrict,
          pSuperHop1: this.pSuperHop1,
          pSuperHop2: this.pSuperHop2,
          pSuperProlong: this.pSuperProlong,
          pNedoCoarse2: this.pNedoCoarse2,
          pNedoProlong: this.pNedoProlong,
          pNedoUpdate: this.pNedoUpdate,
          pNedoFinish: this.pNedoFinish,
        },
        this.smokeWeightBytes,
        this.hasF16,
        this.shaders.smokeSim,
        this.shaders.smokeRender,
      );
      this._shaderModules.push(...this.smoke._shaderModules);
    }

    // Render pipelines: Group 0 (scene/geometry) + Group 1 (1024x1024 PCF shadow map)
    this.bglRend = dev.createBindGroupLayout({ entries: [un(0), ro(1), ro(2), ro(3), ro(4), ro(5)] });
    this.bglShadow = dev.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "depth" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "comparison" } },
      ],
    });
    const plRend = dev.createPipelineLayout({ bindGroupLayouts: [this.bglRend, this.bglShadow] });
    const plShadow = dev.createPipelineLayout({ bindGroupLayouts: [this.bglRend] });
    const depthStencil = { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" };
    const shadowDS = {
      format: "depth32float", depthWriteEnabled: true, depthCompare: "less",
      depthBias: 2, depthBiasSlopeScale: 1.5,
    };

    this.shadowTex = dev.createTexture({
      size: [1024, 1024],
      format: "depth32float",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.shadowView = this.shadowTex.createView();
    this.shadowSamp = dev.createSampler({
      compare: "less", magFilter: "linear", minFilter: "linear",
      addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge",
    });
    this.bgShadow = dev.createBindGroup({
      layout: this.bglShadow,
      entries: [
        { binding: 0, resource: this.shadowView },
        { binding: 1, resource: this.shadowSamp },
      ],
    });

    this.rpShadowCloth = dev.createRenderPipeline({
      label: "shadow_cloth", layout: plShadow,
      vertex: {
        module: mRend, entryPoint: "vs_shadow_cloth",
        buffers: [{ arrayStride: 4, attributes: [{ shaderLocation: 0, offset: 0, format: "uint32" }] }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" }, depthStencil: shadowDS,
    });
    this.rpShadowSphere = dev.createRenderPipeline({
      label: "shadow_sphere", layout: plShadow,
      vertex: {
        module: mRend, entryPoint: "vs_shadow_sphere",
        buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" }, depthStencil: shadowDS,
    });
    this.rpShadowBox = dev.createRenderPipeline({
      label: "shadow_box", layout: plShadow,
      vertex: {
        module: mRend, entryPoint: "vs_shadow_box",
        buffers: [{
          arrayStride: 24,
          attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x3" },
          ],
        }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" }, depthStencil: shadowDS,
    });
    this.rpShadowSdf = dev.createRenderPipeline({
      label: "shadow_sdf", layout: plShadow,
      vertex: {
        module: mRend, entryPoint: "vs_shadow_sdf",
        buffers: [{
          arrayStride: 24,
          attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x3" },
          ],
        }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" }, depthStencil: shadowDS,
    });

    this.rpFloor = dev.createRenderPipeline({
      label: "floor", layout: plRend,
      vertex: { module: mRend, entryPoint: "vs_floor" },
      fragment: { module: mRend, entryPoint: "fs_floor", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" }, depthStencil,
    });
    this.rpSphere = dev.createRenderPipeline({
      label: "sphere", layout: plRend,
      vertex: {
        module: mRend, entryPoint: "vs_sphere",
        buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }],
      },
      fragment: { module: mRend, entryPoint: "fs_sphere", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" }, depthStencil,
    });
    this.rpGripper = dev.createRenderPipeline({
      label: "rl_gripper", layout: plRend,
      vertex: {
        module: mRend, entryPoint: "vs_gripper",
        buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }],
      },
      fragment: { module: mRend, entryPoint: "fs_sphere", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" }, depthStencil,
    });
    this.rpBox = dev.createRenderPipeline({
      label: "abd_box", layout: plRend,
      vertex: {
        module: mRend, entryPoint: "vs_box",
        buffers: [{
          arrayStride: 24,
          attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x3" },
          ],
        }],
      },
      fragment: { module: mRend, entryPoint: "fs_box", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" }, depthStencil,
    });
    this.rpCloth = dev.createRenderPipeline({
      label: "cloth", layout: plRend,
      vertex: {
        module: mRend, entryPoint: "vs_cloth",
        buffers: [{ arrayStride: 4, attributes: [{ shaderLocation: 0, offset: 0, format: "uint32" }] }],
      },
      fragment: { module: mRend, entryPoint: "fs_cloth", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" }, depthStencil,
    });
    this.rpSdfMesh = dev.createRenderPipeline({
      label: "sdf_mesh", layout: plRend,
      vertex: {
        module: mRend, entryPoint: "vs_sdf_mesh",
        buffers: [{
          arrayStride: 24,
          attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x3" },
          ],
        }],
      },
      fragment: { module: mRend, entryPoint: "fs_sdf_mesh", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" }, depthStencil,
    });

    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    this.weightsBuf = this._mkBuf(this.weightBytes, S);
    const sphereVerts = buildUnitSphere(28, 44);
    this.sphereVertCount = sphereVerts.length / 3;
    this.sphereVertBuf = this._mkBuf(sphereVerts, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    const boxVerts = buildUnitBox();
    this.boxVertCount = boxVerts.length / 6;
    this.boxVertBuf = this._mkBuf(boxVerts, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);

    // Pre-bake 64^3 rgba16float 3D Texture Voxel SDF (+ STORAGE_BINDING for GPU .glb/.obj baking!)
    this.torusSdfData = buildTorusKnotVoxelSdf({ res: 64 });
    this.activeSdfBounds = { bmin: this.torusSdfData.bmin, bmax: this.torusSdfData.bmax };
    const res = this.torusSdfData.res;
    this.voxelSdfTex = dev.createTexture({
      size: [res, res, res],
      dimension: "3d",
      format: "rgba16float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST,
    });
    dev.queue.writeTexture(
      { texture: this.voxelSdfTex },
      this.torusSdfData.data,
      { bytesPerRow: res * 8, rowsPerImage: res },
      { width: res, height: res, depthOrArrayLayers: res },
    );
    this.voxelSdfView = this.voxelSdfTex.createView({ dimension: "3d" });
    this.voxelSdfSampler = dev.createSampler({
      magFilter: "linear", minFilter: "linear",
      addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge", addressModeW: "clamp-to-edge",
    });
    const knotVerts = buildTorusKnotRenderMesh({ segs: 128, rings: 20 });
    this.torusMeshVertCount = knotVerts.length / 6;
    this.torusMeshVertBuf = this._mkBuf(knotVerts, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    this.sdfMeshVertCount = this.torusMeshVertCount;
    this.sdfMeshVertBuf = this.torusMeshVertBuf;

    this.simUniformBuf = this._mkBuf(256, U);
    this.datUniformBuf = this._mkBuf(128, U);
    this.rigidUniformBuf = this._mkBuf(64, U);
    this.voxelUniformBuf = this._mkBuf(64, U);
    this.tearUniformBuf = this._mkBuf(32, U);
    this.rodUniformBuf = this._mkBuf(32, U);
    this.ribbonUniformBuf = this._mkBuf(32, U);
    this.bakeUniformBuf = this._mkBuf(48, U);
    this.capSetBuf = this._mkBuf(1552, U);
    this.camUniformBuf = this._mkBuf(320, U);
    this.hashHeadBuf = this._mkBuf(HASH_TABLE_SIZE * 4, S);
    this.vtPairsBuf = this._mkBuf(MAX_VT_PAIRS * 8, S);
    this.eePairsBuf = this._mkBuf(MAX_EE_PAIRS * 8, S);
    this.pairCountsBuf = this._mkBuf(16, S);
    this.indirectBuf = this._mkBuf(32, S | GPUBufferUsage.INDIRECT);
    this.indUniformBuf = this._mkBuf(new Uint32Array([MAX_VT_PAIRS, MAX_EE_PAIRS, 0, 0]), U);
    this.bgInd = dev.createBindGroup({
      layout: this.pBuildIndirect.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.indUniformBuf } },
        { binding: 1, resource: { buffer: this.pairCountsBuf } },
        { binding: 2, resource: { buffer: this.indirectBuf } },
      ],
    });
    this.poolAccBuf = this._mkBuf(32 * 4, S);
  }

  loadScene(preset, customData = null) {
    if ((preset === "smoke2d" || preset === "smoke3d") && this.smoke) {
      this.smokeActive = true;
      this.state.preset = preset;
      this.state.simTime = 0;
      this.state.pullActive = false;
      this.state.colDragActive = false;
      this.smoke.loadMode(preset);
      if (preset === "smoke3d") {
        this.camera.target = [0, 0.48, 0];
        this.camera.dist = 1.92;
        this.camera.yaw = 0.52;
        this.camera.pitch = 0.26;
      }
      return;
    }
    this.smokeActive = false;
    const mesh = buildScene(preset, customData);
    this.mesh = mesh;
    this.state.preset = preset;
    this.state.simTime = 0;
    this.state.sphereYaw = 0;
    this.state.pullActive = false;
    this.state.colDragActive = false;
    this.dynSphere = { ...mesh.sphere };
    this.dynBox = { ...mesh.box };
    this.rlState = mesh.rlFold ? {
      ...mesh.rlFold,
      g0: [...mesh.rlFold.g0],
      g1: [...mesh.rlFold.g1],
    } : null;

    // Restore Torus Knot SDF mesh unless loading custom dropped SDF obstacle
    if (preset === "torusknot" && this.sdfMeshVertBuf !== this.torusMeshVertBuf) {
      this.activeSdfBounds = { bmin: this.torusSdfData.bmin, bmax: this.torusSdfData.bmax };
      const res = this.torusSdfData.res;
      this.device.queue.writeTexture(
        { texture: this.voxelSdfTex },
        this.torusSdfData.data,
        { bytesPerRow: res * 8, rowsPerImage: res },
        { width: res, height: res, depthOrArrayLayers: res },
      );
      this.sdfMeshVertBuf = this.torusMeshVertBuf;
      this.sdfMeshVertCount = this.torusMeshVertCount;
    }

    if (mesh.forceNoUpsample) {
      this.state.upsample = false;
    } else if (this._prevForceNoUpsample) {
      this.state.upsample = true;
    }
    this._prevForceNoUpsample = Boolean(mesh.forceNoUpsample);

    if (preset === "curtain") { this.camera.target = [0, 0.56, 0]; this.camera.dist = 1.98; }
    else if (preset === "jelly") { this.camera.target = [0, 0.28, 0]; this.camera.dist = 1.45; }
    else if (preset === "trampoline") { this.camera.target = [0, 0.36, 0]; this.camera.dist = 1.78; }
    else if (preset === "hammock2way") { this.camera.target = [0, 0.36, 0]; this.camera.dist = 1.72; }
    else if (preset === "torusknot" || preset === "custom_sdf") { this.camera.target = [0, 0.28, 0]; this.camera.dist = 1.56; }
    else if (preset === "tear") { this.camera.target = [0, 0.38, 0]; this.camera.dist = 1.72; }
    else if (preset === "rl_fold") { this.camera.target = [0, 0.10, 0.04]; this.camera.dist = 1.44; this.camera.pitch = 0.54; this.camera.yaw = 0.58; }
    else if (preset === "hair_rods") { this.camera.target = [0.06, 0.44, 0]; this.camera.dist = 1.48; this.camera.pitch = 0.26; }
    else { this.camera.target = [0, 0.28, 0]; this.camera.dist = 1.82; }

    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    const reduceParts = Math.ceil(mesh.N / 64);
    this.reduceParts = reduceParts;

    const velInit = new Float32Array(mesh.N * 4);
    for (let i = 0; i < mesh.N; i++) velInit[i * 4 + 3] = mesh.pinned[i];
    const initLogS = Math.log(1e-4);

    this.nedoUniformBuf = this._mkBuf(new Uint32Array([mesh.N, reduceParts, mesh.C, 0]), U);
    this.tetUniformBuf = this._mkBuf(new Uint32Array([mesh.T, 0, 0, 0]), U);
    this.pinTargetsBuf = this._mkBuf(mesh.N * 16, S);

    this.posCurrBuf = this._mkBuf(mesh.positions, S);
    this.velCurrBuf = this._mkBuf(velInit, S);
    this.inertialBuf = this._mkBuf(mesh.N * 16, S);
    this.candidateBuf = this._mkBuf(mesh.positions, S);
    this.gradBuf = this._mkBuf(mesh.N * 16, S);
    this.rawGradBuf = this._mkBuf(mesh.N * 16, S);
    this.lastGradBuf = this._mkBuf(mesh.N * 16, S);
    this.lastUpdateBuf = this._mkBuf(mesh.N * 16, S);
    this.logScaleBuf = this._mkBuf(new Float32Array([initLogS, initLogS, initLogS, 0, initLogS, initLogS, initLogS, 0]), S);
    this.updateOutBuf = this._mkBuf(mesh.N * 16, S);

    this.facesBuf = this._mkBuf(mesh.faces, S);
    this.restPosBuf = this._mkBuf(mesh.restPos, S);
    this.dmBuf = this._mkBuf(mesh.faceDmInv, S);
    this.areaBuf = this._mkBuf(mesh.faceArea, S);
    this.hingesBuf = this._mkBuf(mesh.hinges, S);
    this.hingeWBuf = this._mkBuf(mesh.hingeWeight, S);
    this.edgesBuf = this._mkBuf(mesh.edges, S);
    this.tetsBuf = this._mkBuf(mesh.tets, S);
    this.tetDmBuf = this._mkBuf(mesh.tetDmInv, S);
    this.tetMatBuf = this._mkBuf(mesh.tetMat, S);

    this.csrRowBuf = this._mkBuf(mesh.csrRowPtr, S);
    this.csrNbrBuf = this._mkBuf(mesh.csrNeighbors, S);
    this.clusterIdBuf = this._mkBuf(mesh.clusterId, S);
    this.clusterInvBuf = this._mkBuf(mesh.clusterInvSize, S);
    this.coarseRowBuf = this._mkBuf(mesh.coarseRowPtr, S);
    this.coarseNbrBuf = this._mkBuf(mesh.coarseNeighbors, S);

    this.reduceStatsBuf = this._mkBuf(reduceParts * 16, S);
    this.h0Buf = this._mkBuf(mesh.N * 32 * 4, S);
    this.vBuf = this._mkBuf(mesh.N * 32 * 4, S);
    this.dirBuf = this._mkBuf(mesh.N * 16, S);
    this.coarseAccBuf = this._mkBuf(mesh.C * 32 * 4, S);
    this.coarseHBuf = this._mkBuf(mesh.C * 32 * 4, S);
    this.coarseOutBuf = this._mkBuf(mesh.C * 32 * 4, S);

    // Tiny-NeDO v3 Level-2 Super-Cluster buffers
    this.superUniformBuf = this._mkBuf(new Uint32Array([mesh.C, mesh.S2, this.hasF16 ? 1 : 0, 0]), U);
    this.superIdBuf = this._mkBuf(mesh.superId, S);
    this.superInvBuf = this._mkBuf(mesh.superInvSize, S);
    this.superRowBuf = this._mkBuf(mesh.superRowPtr, S);
    this.superNbrBuf = this._mkBuf(mesh.superNeighbors, S);
    this.superAccBuf = this._mkBuf(Math.max(mesh.S2, 1) * 32 * 4, S);
    this.superHBuf = this._mkBuf(Math.max(mesh.S2, 1) * 32 * 4, S);
    this.superOutBuf = this._mkBuf(Math.max(mesh.S2, 1) * 32 * 4, S);

    // Zero-Readback 2-Way GPU Rigid Body state buffer (80 B / body)
    const numBodies = mesh.gpuRigid ? mesh.gpuRigid.length : 1;
    const rbInit = new Float32Array(numBodies * 20);
    if (mesh.gpuRigid) {
      mesh.gpuRigid.forEach((rb, bi) => {
        const b = bi * 20;
        rbInit.set([rb.pos[0], rb.pos[1], rb.pos[2], rb.invMass], b + 0);
        rbInit.set([rb.vel[0], rb.vel[1], rb.vel[2], rb.rad], b + 4);
        rbInit.set([rb.quat[0], rb.quat[1], rb.quat[2], rb.quat[3]], b + 8);
        rbInit.set([rb.omega[0], rb.omega[1], rb.omega[2], rb.invInertia], b + 12);
        rbInit.set([rb.half[0], rb.half[1], rb.half[2], rb.kind], b + 16);
      });
    }
    this.rigidBodiesBuf = this._mkBuf(rbInit, S);
    this.rigidAccBuf = this._mkBuf(numBodies * 32, S);

    // Cosserat / Discrete Elastic Rods buffers
    const rd = mesh.rods;
    this.rodSegsBuf = this._mkBuf(rd ? rd.segs : new Uint32Array(4), S);
    this.rodSegMetaBuf = this._mkBuf(rd ? rd.segMeta : new Float32Array(4), S);
    this.rodBendsBuf = this._mkBuf(rd ? rd.bends : new Uint32Array(4), S);
    this.rodBendMetaBuf = this._mkBuf(rd ? rd.bendMeta : new Float32Array(4), S);
    this.ribbonPosBuf = this._mkBuf(rd ? rd.ribbonN * 16 : 64, S);
    this.ribbonNormBuf = this._mkBuf(rd ? rd.ribbonN * 16 : 64, S);
    this.ribbonMetaBuf = this._mkBuf(rd ? rd.ribbonMeta : new Float32Array(16), S);
    this.ribbonDrawBuf = this._mkBuf(rd ? rd.ribbonDrawIds : new Uint32Array(3), GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    this.pinTargetsCpu = new Float32Array(mesh.N * 4);

    this.primNextBuf = this._mkBuf(Math.max(mesh.F, mesh.E, 1) * 4, S);
    this.fracU32Buf = this._mkBuf(mesh.N * 4, S);
    this.stagingPosBuf = this.device.createBuffer({
      size: mesh.N * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    this.coarseMetaBuf = this._mkBuf(mesh.meta, S);
    this.coarseNormAccBuf = this._mkBuf(mesh.N * 16, S);
    this.coarseNormBuf = this._mkBuf(mesh.N * 16, S);
    this.coarseDrawBuf = this._mkBuf(mesh.coarseDrawIds, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    this.coarseNormUniformBuf = this._mkBuf(new Uint32Array([mesh.N, mesh.F, 0, 0]), U);

    this.upUniformBuf = this._mkBuf(new Uint32Array([mesh.fineN, 0, 0, 0]), U);
    this.cageBindingsBuf = this._mkBuf(mesh.cageBuf, S);
    this.finePosBuf = this._mkBuf(mesh.fineN * 16, S);
    this.fineNormTmpBuf = this._mkBuf(mesh.fineN * 16, S);
    this.fineFacesBuf = this._mkBuf(mesh.fineFaces, S);
    this.fineMetaBuf = this._mkBuf(mesh.fineMeta, S);
    this.fineNormAccBuf = this._mkBuf(mesh.fineN * 16, S);
    this.fineNormBuf = this._mkBuf(mesh.fineN * 16, S);
    this.fineDrawBuf = this._mkBuf(mesh.fineDrawIds, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    this.fineNormUniformBuf = this._mkBuf(new Uint32Array([mesh.fineN, mesh.fineF, 0, 0]), U);

    const bgAuto = (pipe, group, pairs) => this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(group),
      entries: pairs.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
    });
    const bgExplicit = (layout, bufs) => this.device.createBindGroup({
      layout, entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });

    this.bgs = {
      prepare: [
        bgAuto(this.pPrepare, 0, [[0, this.simUniformBuf]]),
        bgAuto(this.pPrepare, 1, [[0, this.posCurrBuf], [1, this.velCurrBuf], [2, this.inertialBuf], [3, this.candidateBuf], [5, this.updateOutBuf]]),
        bgAuto(this.pPrepare, 2, []),
        bgAuto(this.pPrepare, 3, [[0, this.capSetBuf], [1, this.pinTargetsBuf]]),
      ],
      hashClear: [
        bgAuto(this.pHashClear, 0, [[0, this.simUniformBuf]]),
        bgAuto(this.pHashClear, 1, []),
        bgAuto(this.pHashClear, 2, [[0, this.hashHeadBuf], [3, this.pairCountsBuf]]),
      ],
      hashClearEE: [
        bgAuto(this.pHashClearEE, 0, [[0, this.simUniformBuf]]),
        bgAuto(this.pHashClearEE, 1, []),
        bgAuto(this.pHashClearEE, 2, [[0, this.hashHeadBuf], [3, this.pairCountsBuf]]),
      ],
      hashInsert: [
        bgAuto(this.pHashInsert, 0, [[0, this.simUniformBuf], [1, this.facesBuf]]),
        bgAuto(this.pHashInsert, 1, [[3, this.candidateBuf]]),
        bgAuto(this.pHashInsert, 2, [[0, this.hashHeadBuf], [1, this.primNextBuf]]),
      ],
      hashQuery: [
        bgAuto(this.pHashQuery, 0, [[0, this.simUniformBuf], [1, this.facesBuf], [7, this.restPosBuf]]),
        bgAuto(this.pHashQuery, 1, [[3, this.candidateBuf]]),
        bgAuto(this.pHashQuery, 2, [[0, this.hashHeadBuf], [1, this.primNextBuf], [2, this.vtPairsBuf], [3, this.pairCountsBuf]]),
      ],
      hashInsertEE: [
        bgAuto(this.pHashInsertEE, 0, [[0, this.simUniformBuf], [6, this.edgesBuf]]),
        bgAuto(this.pHashInsertEE, 1, [[3, this.candidateBuf]]),
        bgAuto(this.pHashInsertEE, 2, [[0, this.hashHeadBuf], [1, this.primNextBuf]]),
      ],
      hashQueryEE: [
        bgAuto(this.pHashQueryEE, 0, [[0, this.simUniformBuf], [6, this.edgesBuf], [7, this.restPosBuf]]),
        bgAuto(this.pHashQueryEE, 1, [[3, this.candidateBuf]]),
        bgAuto(this.pHashQueryEE, 2, [[0, this.hashHeadBuf], [1, this.primNextBuf], [3, this.pairCountsBuf], [4, this.eePairsBuf]]),
      ],
      vertexGrad: [
        bgAuto(this.pVertexGrad, 0, [[0, this.simUniformBuf], [7, this.restPosBuf]]),
        bgAuto(this.pVertexGrad, 1, [[0, this.posCurrBuf], [1, this.velCurrBuf], [2, this.inertialBuf], [3, this.candidateBuf], [4, this.gradBuf]]),
        bgAuto(this.pVertexGrad, 2, []),
        bgAuto(this.pVertexGrad, 3, [[0, this.capSetBuf]]),
      ],
      elasticGrad: [
        bgAuto(this.pElasticGrad, 0, [[0, this.simUniformBuf], [1, this.facesBuf], [2, this.dmBuf], [3, this.areaBuf], [4, this.hingesBuf], [5, this.hingeWBuf]]),
        bgAuto(this.pElasticGrad, 1, [[1, this.velCurrBuf], [3, this.candidateBuf], [4, this.gradBuf]]),
      ],
      tetElastic: [
        bgAuto(this.pTetElastic, 0, [[0, this.tetUniformBuf], [1, this.tetsBuf], [2, this.tetDmBuf], [3, this.tetMatBuf], [4, this.candidateBuf], [5, this.gradBuf]]),
      ],
      vtContactGrad: [
        bgAuto(this.pVtContactGrad, 0, [[0, this.simUniformBuf], [1, this.facesBuf]]),
        bgAuto(this.pVtContactGrad, 1, [[0, this.posCurrBuf], [3, this.candidateBuf], [4, this.gradBuf]]),
        bgAuto(this.pVtContactGrad, 2, [[2, this.vtPairsBuf], [3, this.pairCountsBuf]]),
      ],
      eeContactGrad: [
        bgAuto(this.pEeContactGrad, 0, [[0, this.simUniformBuf], [6, this.edgesBuf]]),
        bgAuto(this.pEeContactGrad, 1, [[0, this.posCurrBuf], [3, this.candidateBuf], [4, this.gradBuf]]),
        bgAuto(this.pEeContactGrad, 2, [[3, this.pairCountsBuf], [4, this.eePairsBuf]]),
      ],
      nedoReduce: [
        bgAuto(this.pNedoReduce, 0, [[0, this.nedoUniformBuf]]),
        bgAuto(this.pNedoReduce, 1, [[0, this.gradBuf], [1, this.rawGradBuf]]),
        bgAuto(this.pNedoReduce, 2, [[0, this.reduceStatsBuf], [4, this.poolAccBuf], [5, this.coarseAccBuf]]),
      ],
      nedoEncode: [
        bgAuto(this.pNedoEncode, 0, [[0, this.nedoUniformBuf], [1, this.weightsBuf]]),
        bgAuto(this.pNedoEncode, 1, [[1, this.rawGradBuf], [2, this.lastGradBuf], [3, this.lastUpdateBuf], [4, this.logScaleBuf]]),
        bgAuto(this.pNedoEncode, 2, [[0, this.reduceStatsBuf], [1, this.h0Buf], [2, this.vBuf]]),
      ],
      nedoRestrict: [
        bgAuto(this.pNedoRestrict, 0, [[0, this.nedoUniformBuf], [4, this.clusterIdBuf]]),
        bgAuto(this.pNedoRestrict, 1, []),
        bgAuto(this.pNedoRestrict, 2, [[2, this.vBuf], [5, this.coarseAccBuf]]),
      ],
      nedoCoarse1: [
        bgAuto(this.pNedoCoarse1, 0, [[0, this.nedoUniformBuf], [1, this.weightsBuf], [5, this.clusterInvBuf], [6, this.coarseRowBuf], [7, this.coarseNbrBuf]]),
        bgAuto(this.pNedoCoarse1, 1, []),
        bgAuto(this.pNedoCoarse1, 2, [[5, this.coarseAccBuf], [6, this.coarseHBuf]]),
      ],
      nedoCoarse2: [
        bgAuto(this.pNedoCoarse2, 0, [[0, this.nedoUniformBuf], [1, this.weightsBuf], [6, this.coarseRowBuf], [7, this.coarseNbrBuf]]),
        bgAuto(this.pNedoCoarse2, 1, []),
        bgAuto(this.pNedoCoarse2, 2, [[6, this.coarseHBuf], [7, this.coarseOutBuf]]),
      ],
      nedoProlong: [
        bgAuto(this.pNedoProlong, 0, [[0, this.nedoUniformBuf], [4, this.clusterIdBuf]]),
        bgAuto(this.pNedoProlong, 1, []),
        bgAuto(this.pNedoProlong, 2, [[1, this.h0Buf], [7, this.coarseOutBuf]]),
      ],
      nedoUpdate: [
        bgAuto(this.pNedoUpdate, 0, [[0, this.nedoUniformBuf], [1, this.weightsBuf], [2, this.csrRowBuf], [3, this.csrNbrBuf]]),
        bgAuto(this.pNedoUpdate, 1, []),
        bgAuto(this.pNedoUpdate, 2, [[1, this.h0Buf], [2, this.vBuf], [3, this.dirBuf], [4, this.poolAccBuf]]),
      ],
      nedoFinish: [
        bgAuto(this.pNedoFinish, 0, [[0, this.nedoUniformBuf], [1, this.weightsBuf]]),
        bgAuto(this.pNedoFinish, 1, [[1, this.rawGradBuf], [4, this.logScaleBuf], [5, this.updateOutBuf]]),
        bgAuto(this.pNedoFinish, 2, [[3, this.dirBuf], [4, this.poolAccBuf]]),
      ],
      datInit: [
        bgAuto(this.pDatInit, 0, [[0, this.datUniformBuf]]),
        bgAuto(this.pDatInit, 1, [[8, this.fracU32Buf]]),
      ],
      datVtTrunc: [
        bgAuto(this.pDatVtTrunc, 0, [[0, this.datUniformBuf], [1, this.facesBuf], [2, this.vtPairsBuf], [3, this.pairCountsBuf]]),
        bgAuto(this.pDatVtTrunc, 1, [[2, this.candidateBuf], [3, this.updateOutBuf], [8, this.fracU32Buf]]),
      ],
      datEeTrunc: [
        bgAuto(this.pDatEeTrunc, 0, [[0, this.datUniformBuf], [3, this.pairCountsBuf], [4, this.edgesBuf], [5, this.eePairsBuf]]),
        bgAuto(this.pDatEeTrunc, 1, [[2, this.candidateBuf], [3, this.updateOutBuf], [8, this.fracU32Buf]]),
      ],
      datApplyPred: [
        bgAuto(this.pDatApplyPred, 0, [[0, this.datUniformBuf], [6, this.capSetBuf]]),
        bgAuto(this.pDatApplyPred, 1, [[0, this.posCurrBuf], [1, this.velCurrBuf], [2, this.candidateBuf], [3, this.updateOutBuf], [8, this.fracU32Buf]]),
      ],
      datApply: [
        bgAuto(this.pDatApply, 0, [[0, this.datUniformBuf], [6, this.capSetBuf]]),
        bgAuto(this.pDatApply, 1, [[0, this.posCurrBuf], [1, this.velCurrBuf], [2, this.candidateBuf], [3, this.updateOutBuf], [4, this.rawGradBuf], [5, this.lastGradBuf], [6, this.lastUpdateBuf], [8, this.fracU32Buf]]),
      ],
      datCommitScale: [
        bgAuto(this.pDatCommitScale, 0, []),
        bgAuto(this.pDatCommitScale, 1, [[7, this.logScaleBuf]]),
      ],
      finishStep: [
        bgAuto(this.pFinishStep, 0, [[0, this.datUniformBuf]]),
        bgAuto(this.pFinishStep, 1, [[0, this.posCurrBuf], [1, this.velCurrBuf], [2, this.candidateBuf]]),
      ],
      upsample: [
        bgAuto(this.pUpsample, 0, [[0, this.upUniformBuf], [1, this.posCurrBuf], [2, this.cageBindingsBuf], [3, this.finePosBuf], [4, this.fineNormTmpBuf]]),
      ],
      clearNormCoarse: [bgAuto(this.pClearNorm, 0, [[0, this.coarseNormUniformBuf], [3, this.coarseNormAccBuf]])],
      accumNormCoarse: [bgAuto(this.pAccumNorm, 0, [[0, this.coarseNormUniformBuf], [1, this.posCurrBuf], [2, this.facesBuf], [3, this.coarseNormAccBuf]])],
      finalNormCoarse: [bgAuto(this.pFinalNorm, 0, [[0, this.coarseNormUniformBuf], [3, this.coarseNormAccBuf], [4, this.coarseNormBuf]])],
      clearNormFine: [bgAuto(this.pClearNorm, 0, [[0, this.fineNormUniformBuf], [3, this.fineNormAccBuf]])],
      accumNormFine: [bgAuto(this.pAccumNorm, 0, [[0, this.fineNormUniformBuf], [1, this.finePosBuf], [2, this.fineFacesBuf], [3, this.fineNormAccBuf]])],
      finalNormFine: [bgAuto(this.pFinalNorm, 0, [[0, this.fineNormUniformBuf], [3, this.fineNormAccBuf], [4, this.fineNormBuf]])],

      // Tiny-NeDO v3 Level-2 Super-Cluster bind groups
      superClear: [
        bgAuto(this.pSuperClear, 0, [[0, this.superUniformBuf]]),
        bgAuto(this.pSuperClear, 1, [[1, this.superAccBuf]]),
      ],
      superRestrict: [
        bgAuto(this.pSuperRestrict, 0, [[0, this.superUniformBuf], [2, this.superIdBuf]]),
        bgAuto(this.pSuperRestrict, 1, [[0, this.coarseHBuf], [1, this.superAccBuf]]),
      ],
      superHop1: [
        bgAuto(this.pSuperHop1, 0, [[0, this.superUniformBuf], [1, this.weightsBuf], [3, this.superInvBuf], [4, this.superRowBuf], [5, this.superNbrBuf]]),
        bgAuto(this.pSuperHop1, 1, [[1, this.superAccBuf], [2, this.superHBuf]]),
      ],
      superHop2: [
        bgAuto(this.pSuperHop2, 0, [[0, this.superUniformBuf], [1, this.weightsBuf], [4, this.superRowBuf], [5, this.superNbrBuf]]),
        bgAuto(this.pSuperHop2, 1, [[2, this.superHBuf], [3, this.superOutBuf]]),
      ],
      superProlong: [
        bgAuto(this.pSuperProlong, 0, [[0, this.superUniformBuf], [2, this.superIdBuf]]),
        bgAuto(this.pSuperProlong, 1, [[0, this.coarseHBuf], [3, this.superOutBuf]]),
      ],

      // 2-Way GPU Rigid-Deformable Coupling bind groups
      rigidClear: [bgAuto(this.pRigidClear, 0, [[0, this.rigidUniformBuf], [2, this.rigidAccBuf]])],
      rigidCouple: [bgAuto(this.pRigidCouple, 0, [[0, this.rigidUniformBuf], [1, this.rigidBodiesBuf], [2, this.rigidAccBuf], [3, this.posCurrBuf], [4, this.candidateBuf], [6, this.gradBuf]])],
      rigidProject: [bgAuto(this.pRigidProject, 0, [[0, this.rigidUniformBuf], [1, this.rigidBodiesBuf], [4, this.candidateBuf], [5, this.velCurrBuf]])],
      rigidIntegrate: [bgAuto(this.pRigidIntegrate, 0, [[0, this.rigidUniformBuf], [1, this.rigidBodiesBuf], [2, this.rigidAccBuf]])],

      // 64^3 3D Texture Voxel SDF bind groups
      voxelGrad: [this.device.createBindGroup({
        layout: this.pVoxelSdfGrad.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.voxelUniformBuf } },
          { binding: 1, resource: this.voxelSdfView },
          { binding: 2, resource: this.voxelSdfSampler },
          { binding: 3, resource: { buffer: this.posCurrBuf } },
          { binding: 4, resource: { buffer: this.candidateBuf } },
          { binding: 6, resource: { buffer: this.gradBuf } },
        ],
      })],
      voxelProject: [this.device.createBindGroup({
        layout: this.pVoxelSdfProject.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.voxelUniformBuf } },
          { binding: 1, resource: this.voxelSdfView },
          { binding: 2, resource: this.voxelSdfSampler },
          { binding: 4, resource: { buffer: this.candidateBuf } },
          { binding: 5, resource: { buffer: this.velCurrBuf } },
        ],
      })],

      // Live Cloth Tearing + Elastoplastic Yield bind groups
      tearPlastic: [bgAuto(this.pTearPlastic, 0, [[0, this.tearUniformBuf], [1, this.posCurrBuf], [2, this.facesBuf], [3, this.dmBuf], [4, this.areaBuf]])],
      tearHinges: [bgAuto(this.pTearHinges, 0, [[0, this.tearUniformBuf], [1, this.posCurrBuf], [5, this.hingesBuf], [6, this.hingeWBuf]])],

      // Cosserat Elastic Rods + Tapered Ribbon Extruder bind groups
      rodGrad: [bgAuto(this.pRodGrad, 0, [
        [0, this.rodUniformBuf], [1, this.rodSegsBuf], [2, this.rodSegMetaBuf],
        [3, this.rodBendsBuf], [4, this.rodBendMetaBuf], [5, this.candidateBuf],
        [6, this.velCurrBuf], [7, this.gradBuf],
      ])],
      rodRibbons: [
        null,
        bgAuto(this.pRodRibbons, 1, [[0, this.ribbonUniformBuf], [1, this.posCurrBuf], [2, this.ribbonPosBuf], [3, this.ribbonNormBuf]]),
      ],
    };

    this.bgRendCoarse = bgExplicit(this.bglRend, [this.camUniformBuf, this.posCurrBuf, this.coarseNormBuf, this.coarseMetaBuf, this.areaBuf, this.rigidBodiesBuf]);
    this.bgRendFine = bgExplicit(this.bglRend, [this.camUniformBuf, this.finePosBuf, this.fineNormBuf, this.fineMetaBuf, this.areaBuf, this.rigidBodiesBuf]);
    this.bgRendRods = bgExplicit(this.bglRend, [this.camUniformBuf, this.ribbonPosBuf, this.ribbonNormBuf, this.ribbonMetaBuf, this.areaBuf, this.rigidBodiesBuf]);
  }

  /**
   * GPU Mesh-to-3D-Voxel-SDF Baker (<5 ms on WebGPU!) for any dropped .glb / .obj obstacle.
   */
  bakeCustomObstacle(rawPositions, rawIndices) {
    const { positions, bmin, bmax } = normalizeMesh(rawPositions, 0.62, 0.06);
    const { renderVerts, renderVertCount, bakeTris, numBakeTris } = packObstacleMeshBuffers(positions, rawIndices, 1536);
    const res = 64;
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const triBuf = this._mkBuf(bakeTris, S);

    const bpArr = new ArrayBuffer(48);
    const bf = new Float32Array(bpArr), bu = new Uint32Array(bpArr);
    bf.set([bmin[0], bmin[1], bmin[2], 0], 0);
    bf.set([(bmax[0] - bmin[0]) / res, (bmax[1] - bmin[1]) / res, (bmax[2] - bmin[2]) / res, 0], 4);
    bu[8] = res; bu[9] = numBakeTris; bu[10] = 0; bu[11] = 0;
    this.device.queue.writeBuffer(this.bakeUniformBuf, 0, bpArr);

    const bgBake = this.device.createBindGroup({
      layout: this.pBakeSdf.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.bakeUniformBuf } },
        { binding: 1, resource: { buffer: triBuf } },
        { binding: 2, resource: this.voxelSdfView },
      ],
    });
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pBakeSdf);
    pass.setBindGroup(0, bgBake);
    pass.dispatchWorkgroups(res / 4, res / 4, res / 4);
    pass.end();
    this.device.queue.submit([enc.finish()]);

    this.activeSdfBounds = { bmin, bmax };
    this.sdfMeshVertBuf = this._mkBuf(renderVerts, GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
    this.sdfMeshVertCount = renderVertCount;
    this.loadScene("custom_sdf", { topY: bmax[1] - 0.10 });
  }

  loadCustomCloth(rawPositions, rawIndices) {
    const { positions } = normalizeMesh(rawPositions, 0.85, 0.36);
    this.loadScene("custom_cloth", { positions, indices: rawIndices });
  }

  getCameraMatrices(aspect) {
    const { yaw, pitch, dist, target } = this.camera;
    const cp = Math.cos(pitch);
    const eye = [
      target[0] + dist * cp * Math.sin(yaw),
      target[1] + dist * Math.sin(pitch),
      target[2] + dist * cp * Math.cos(yaw),
    ];
    const proj = mat4Perspective(42 * Math.PI / 180, aspect, 0.05, 40.0);
    const view = mat4LookAt(eye, target, [0, 1, 0]);
    return { eye, viewProj: mat4Mul(proj, view), view, proj };
  }

  screenRay(ndcX, ndcY, aspect) {
    const { eye } = this.getCameraMatrices(aspect);
    const fwd = vec3Norm(vec3Sub(this.camera.target, eye));
    const right = vec3Norm(vec3Cross(fwd, [0, 1, 0]));
    const up = vec3Cross(right, fwd);
    const tanHalf = Math.tan(21 * Math.PI / 180);
    const dir = vec3Norm(vec3Add(
      vec3Add(fwd, vec3Scale(right, ndcX * aspect * tanHalf)),
      vec3Scale(up, ndcY * tanHalf),
    ));
    return { origin: eye, dir };
  }

  // Interactive 3D Collider grab & throw (Sphere or Rigid ABD Box)
  beginColliderDrag(ndcX, ndcY, aspect) {
    const ray = this.screenRay(ndcX, ndcY, aspect);
    const testHit = (pos, rad) => {
      const toC = vec3Sub(pos, ray.origin);
      const t = vec3Dot(toC, ray.dir);
      if (t <= 0.1) return -1;
      const proj = vec3Add(ray.origin, vec3Scale(ray.dir, t));
      return vec3Len(vec3Sub(pos, proj)) <= rad * 1.45 ? t : -1;
    };
    if (this.dynBox.active) {
      const r = Math.hypot(this.dynBox.hx, this.dynBox.hy, this.dynBox.hz);
      const t = testHit([this.dynBox.x, this.dynBox.y, this.dynBox.z], r);
      if (t > 0) {
        this.state.colDragActive = true;
        this.state.colDragKind = "box";
        this.state.colDragPlaneDist = t;
        this.state.colLastPos = [this.dynBox.x, this.dynBox.y, this.dynBox.z];
        this.state.colThrowVel = [0, 0, 0];
        this.dynBox.vx = this.dynBox.vy = this.dynBox.vz = 0;
        return true;
      }
    }
    if (this.dynSphere.r > 0) {
      const t = testHit([this.dynSphere.x, this.dynSphere.y, this.dynSphere.z], this.dynSphere.r);
      if (t > 0) {
        this.state.colDragActive = true;
        this.state.colDragKind = "sphere";
        this.state.colDragPlaneDist = t;
        this.state.colLastPos = [this.dynSphere.x, this.dynSphere.y, this.dynSphere.z];
        this.state.colThrowVel = [0, 0, 0];
        this.dynSphere.spin = false;
        this.dynSphere.swing = false;
        return true;
      }
    }
    return false;
  }

  moveColliderDrag(ndcX, ndcY, aspect) {
    if (!this.state.colDragActive) return;
    const ray = this.screenRay(ndcX, ndcY, aspect);
    const pt = vec3Add(ray.origin, vec3Scale(ray.dir, this.state.colDragPlaneDist));
    const minY = this.state.colDragKind === "box" ? this.dynBox.hy : this.dynSphere.r;
    pt[1] = Math.max(pt[1], minY);
    const vel = vec3Scale(vec3Sub(pt, this.state.colLastPos), 42.0);
    this.state.colThrowVel = [
      Math.max(-3.5, Math.min(3.5, vel[0])),
      Math.max(-3.5, Math.min(3.5, vel[1])),
      Math.max(-3.5, Math.min(3.5, vel[2])),
    ];
    this.state.colLastPos = pt;
    if (this.state.colDragKind === "box") {
      this.dynBox.x = pt[0]; this.dynBox.y = pt[1]; this.dynBox.z = pt[2];
      this.dynBox.vx = this.state.colThrowVel[0]; this.dynBox.vy = this.state.colThrowVel[1]; this.dynBox.vz = this.state.colThrowVel[2];
    } else {
      this.dynSphere.x = pt[0]; this.dynSphere.y = pt[1]; this.dynSphere.z = pt[2];
      this.dynSphere.vx = this.state.colThrowVel[0]; this.dynSphere.vy = this.state.colThrowVel[1]; this.dynSphere.vz = this.state.colThrowVel[2];
    }
  }

  endColliderDrag() {
    if (!this.state.colDragActive) return;
    this.state.colDragActive = false;
    if (this.state.colDragKind === "box") {
      this.dynBox.dynamic = true;
    } else if (this.state.colDragKind === "sphere") {
      this.dynSphere.thrown = true;
    }
  }

  // Runs ONCE on pointerdown to pick nearest deformable vertex (cloth or soft jelly)
  async beginPull(ndcX, ndcY, aspect) {
    if (this._picking) return;
    this._picking = true;
    try {
      const enc = this.device.createCommandEncoder();
      enc.copyBufferToBuffer(this.posCurrBuf, 0, this.stagingPosBuf, 0, this.mesh.N * 16);
      this.device.queue.submit([enc.finish()]);
      await this.stagingPosBuf.mapAsync(GPUMapMode.READ);
      const arr = new Float32Array(this.stagingPosBuf.getMappedRange());
      const ray = this.screenRay(ndcX, ndcY, aspect);
      let bestIdx = -1, bestDist = 0.12, bestT = 1.5;
      for (let i = 0; i < this.mesh.N; i++) {
        const p = [arr[i * 4], arr[i * 4 + 1], arr[i * 4 + 2]];
        const toP = vec3Sub(p, ray.origin);
        const t = vec3Dot(toP, ray.dir);
        if (t <= 0.1) continue;
        const proj = vec3Add(ray.origin, vec3Scale(ray.dir, t));
        const d = vec3Len(vec3Sub(p, proj));
        if (d < bestDist) {
          bestDist = d; bestIdx = i; bestT = t;
          this.state.pullTarget = p;
        }
      }
      this.stagingPosBuf.unmap();
      if (bestIdx >= 0) {
        this.state.pullVertex = bestIdx;
        this.state.pullPlaneDist = bestT;
        this.state.pullActive = true;
      }
    } finally {
      this._picking = false;
    }
  }

  movePull(ndcX, ndcY, aspect) {
    if (!this.state.pullActive) return;
    const ray = this.screenRay(ndcX, ndcY, aspect);
    const pt = vec3Add(ray.origin, vec3Scale(ray.dir, this.state.pullPlaneDist));
    pt[1] = Math.max(pt[1], 0.03);
    this.state.pullTarget = pt;
  }

  endPull() { this.state.pullActive = false; }

  ensureDepth(width, height) {
    if (this.depthTex && this.depthW === width && this.depthH === height) return;
    if (this.depthTex) this.depthTex.destroy();
    this.depthW = width; this.depthH = height;
    this.depthTex = this.device.createTexture({
      size: [width, height], format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
  }

  /** Pipeline and bind groups for each stage of step_sequence.js (bind groups change with the scene). */
  stepStages() {
    const b = this.bgs;
    return {
      prepare: [this.pPrepare, b.prepare],
      hashClear: [this.pHashClear, b.hashClear],
      hashInsert: [this.pHashInsert, b.hashInsert],
      hashQuery: [this.pHashQuery, b.hashQuery],
      hashClearEE: [this.pHashClearEE, b.hashClearEE],
      hashInsertEE: [this.pHashInsertEE, b.hashInsertEE],
      hashQueryEE: [this.pHashQueryEE, b.hashQueryEE],
      buildIndirect: [this.pBuildIndirect, [this.bgInd]],
      datInit: [this.pDatInit, b.datInit],
      datVtPred: [this.pDatVtTrunc, b.datVtTrunc],
      datEePred: [this.pDatEeTrunc, b.datEeTrunc],
      datApplyPred: [this.pDatApplyPred, b.datApplyPred],
      vertexGrad: [this.pVertexGrad, b.vertexGrad],
      elasticGrad: [this.pElasticGrad, b.elasticGrad],
      tetElastic: [this.pTetElastic, b.tetElastic],
      vtContactGrad: [this.pVtContactGrad, b.vtContactGrad],
      eeContactGrad: [this.pEeContactGrad, b.eeContactGrad],
      nedoReduce: [this.pNedoReduce, b.nedoReduce],
      nedoEncode: [this.pNedoEncode, b.nedoEncode],
      nedoRestrict: [this.pNedoRestrict, b.nedoRestrict],
      nedoCoarse1: [this.pNedoCoarse1, b.nedoCoarse1],
      superClear: [this.pSuperClear, b.superClear],
      superRestrict: [this.pSuperRestrict, b.superRestrict],
      superHop1: [this.pSuperHop1, b.superHop1],
      superHop2: [this.pSuperHop2, b.superHop2],
      superProlong: [this.pSuperProlong, b.superProlong],
      nedoCoarse2: [this.pNedoCoarse2, b.nedoCoarse2],
      nedoProlong: [this.pNedoProlong, b.nedoProlong],
      nedoUpdate: [this.pNedoUpdate, b.nedoUpdate],
      nedoFinish: [this.pNedoFinish, b.nedoFinish],
      datVt: [this.pDatVtTrunc, b.datVtTrunc],
      datEe: [this.pDatEeTrunc, b.datEeTrunc],
      datApply: [this.pDatApply, b.datApply],
      datCommitScale: [this.pDatCommitScale, b.datCommitScale],
      finishStep: [this.pFinishStep, b.finishStep],
    };
  }

  smokePointerToDomain(ndcX, ndcY, aspect) {
    if (!this.smoke) return null;
    if (this.smoke.mode === "smoke2d") {
      const halfExtent = 0.88;
      const u = (ndcX * aspect / halfExtent) * 0.5 + 0.5;
      const v = (ndcY / halfExtent) * 0.5 + 0.5;
      if (u < 0 || u > 1 || v < 0 || v > 1) return null;
      return [u, v, 0.5];
    }
    const ray = this.screenRay(ndcX, ndcY, aspect);
    const center = [0, 0.5, 0];
    const planeN = vec3Norm(vec3Sub(ray.origin, center));
    const denom = vec3Dot(ray.dir, planeN);
    if (Math.abs(denom) < 1e-4) return null;
    const t = vec3Dot(vec3Sub(center, ray.origin), planeN) / denom;
    if (t <= 0.05) return null;
    const hp = vec3Add(ray.origin, vec3Scale(ray.dir, t));
    const u = Math.max(0.06, Math.min(0.94, hp[0] + 0.5));
    const v = Math.max(0.06, Math.min(0.94, hp[1]));
    const w = Math.max(0.06, Math.min(0.94, hp[2] + 0.5));
    return [u, v, w];
  }

  beginSmokeDrag(ndcX, ndcY, aspect, shiftKey) {
    if (!this.smoke) return "orbit";
    const dom = this.smokePointerToDomain(ndcX, ndcY, aspect);
    if (this.smoke.mode === "smoke2d") {
      if (!dom) return "orbit";
      const dObs = Math.hypot(dom[0] - this.smoke.obs.x, dom[1] - this.smoke.obs.y);
      if (this.state.mode === "collider" || dObs < this.smoke.obs.r * 1.25) {
        this._smokeLastDom = dom;
        return "smoke_obs";
      }
      this._smokeLastDom = dom;
      this.smoke.brush.active = true;
      this.smoke.brush.x = dom[0];
      this.smoke.brush.y = dom[1];
      this.smoke.brush.z = 0.5;
      this.smoke.brush.vx = 0;
      this.smoke.brush.vy = 0.8;
      this.smoke.brush.vz = 0;
      return "smoke_brush";
    }
    // 3D smoke: orbit by default; Drag Collider moves obstacle sphere; Pinch / Shift+drag injects 3D smoke
    if (this.state.mode === "collider" && dom) {
      const ray = this.screenRay(ndcX, ndcY, aspect);
      const obsW = [this.smoke.obs.x - 0.5, this.smoke.obs.y, this.smoke.obs.z - 0.5];
      const toC = vec3Sub(obsW, ray.origin);
      const t = vec3Dot(toC, ray.dir);
      const proj = vec3Add(ray.origin, vec3Scale(ray.dir, t));
      if (t > 0.1 && vec3Len(vec3Sub(obsW, proj)) <= this.smoke.obs.r * 1.6) {
        this._smokeLastDom = dom;
        return "smoke_obs";
      }
    }
    if ((this.state.mode === "pull" || shiftKey) && dom) {
      this._smokeLastDom = dom;
      this.smoke.brush.active = true;
      this.smoke.brush.x = dom[0];
      this.smoke.brush.y = dom[1];
      this.smoke.brush.z = dom[2];
      this.smoke.brush.vx = 0;
      this.smoke.brush.vy = 0.6;
      this.smoke.brush.vz = 0;
      return "smoke_brush";
    }
    return "orbit";
  }

  moveSmokeDrag(ndcX, ndcY, aspect, dragKind) {
    if (!this.smoke) return;
    const dom = this.smokePointerToDomain(ndcX, ndcY, aspect);
    if (!dom) return;
    const prev = this._smokeLastDom || dom;
    const dx = dom[0] - prev[0];
    const dy = dom[1] - prev[1];
    const dz = dom[2] - prev[2];
    this._smokeLastDom = dom;
    if (dragKind === "smoke_obs") {
      const m = this.smoke.obs.r + 0.04;
      this.smoke.obs.x = Math.max(m, Math.min(1 - m, dom[0]));
      this.smoke.obs.y = Math.max(m, Math.min(1 - m, dom[1]));
      if (this.smoke.mode === "smoke3d") {
        this.smoke.obs.z = Math.max(m, Math.min(1 - m, dom[2]));
      }
    } else if (dragKind === "smoke_brush") {
      const scale = this.smoke.mode === "smoke3d" ? 28.0 : 55.0;
      this.smoke.brush.active = true;
      this.smoke.brush.x = dom[0];
      this.smoke.brush.y = dom[1];
      this.smoke.brush.z = dom[2];
      this.smoke.brush.vx = Math.max(-3.0, Math.min(3.0, dx * scale));
      this.smoke.brush.vy = Math.max(-3.0, Math.min(3.0, dy * scale + 0.25));
      this.smoke.brush.vz = Math.max(-3.0, Math.min(3.0, dz * scale));
    }
  }

  endSmokeDrag() {
    if (this.smoke) this.smoke.brush.active = false;
    this._smokeLastDom = null;
  }

  frame(width, height, forceStep = false) {
    if (this.smokeActive && this.smoke) {
      const st = this.state;
      const doSim = !st.paused || forceStep;
      const aspect = width / Math.max(height, 1);
      const { eye } = this.getCameraMatrices(aspect);
      const fwd = vec3Norm(vec3Sub(this.camera.target, eye));
      const right = vec3Norm(vec3Cross(fwd, [0, 1, 0]));
      const up = vec3Cross(right, fwd);
      const camBasis = { eye, fwd, right, up, tanHalfFov: Math.tan(21 * Math.PI / 180) };

      const enc = this.device.createCommandEncoder();
      if (doSim) {
        this.smoke.step(enc, st.iterations, st.windSpeed);
        st.simTime += 1.0 / 60.0;
      }
      this.smoke.render(enc, this.context.getCurrentTexture().createView(), width, height, camBasis, st.wireframe);
      this.device.queue.submit([enc.finish()]);
      return;
    }

    this.ensureDepth(width, height);
    const mesh = this.mesh;
    const st = this.state;
    const doSim = !st.paused || forceStep;
    const frameDt = 1.0 / 60.0;
    const substeps = st.substeps;
    const dt = frameDt / substeps;
    const iterations = st.iterations;
    const queryRadius = mesh.queryRadius;
    const gamma = 0.85;

    // Update dynamic colliders (Sphere + Oriented Rigid ABD Box)
    let spinMode = 0.0;
    const sp = this.dynSphere;
    const bx = this.dynBox;

    if (doSim) {
      const t = st.simTime;
      if (sp.spin && !st.colDragActive) {
        const omega = (t > 1.0 && t < 5.2) ? 1.65 : 0.0;
        st.sphereYaw += omega * frameDt;
        sp.vx = 0; sp.vy = omega; sp.vz = 0;
        spinMode = 1.0;
      } else if (sp.swing && !st.colDragActive) {
        sp.z = Math.sin(t * 1.45) * 0.28;
        sp.vx = 0; sp.vy = 0; sp.vz = Math.cos(t * 1.45) * 0.28 * 1.45;
      } else if (sp.dropThrough && !st.colDragActive) {
        // Heavy ball plunges through suspended silk sheet, bounces cleanly on floor, then settles
        sp.vy -= 4.8 * frameDt;
        sp.y += sp.vy * frameDt;
        if (sp.y < sp.r) {
          sp.y = sp.r;
          sp.vy = -sp.vy * 0.32;
          if (Math.abs(sp.vy) < 0.08) sp.vy = 0;
        }
      } else if (sp.thrown && !st.colDragActive) {
        sp.vy -= 9.81 * frameDt;
        sp.x += sp.vx * frameDt; sp.y += sp.vy * frameDt; sp.z += sp.vz * frameDt;
        sp.vx *= 0.985; sp.vz *= 0.985;
        if (sp.y < sp.r) { sp.y = sp.r; sp.vy = -sp.vy * 0.45; sp.vx *= 0.82; sp.vz *= 0.82; }
      } else if (!st.colDragActive) {
        sp.vx *= 0.8; sp.vy *= 0.8; sp.vz *= 0.8;
      }

      if (bx.active && bx.dynamic && !st.colDragActive) {
        // Gentle rocking + floor bounce for Hybrid ABD Rigid Box
        if (Math.hypot(bx.vx, bx.vy, bx.vz) > 0.01 || bx.y > bx.hy + 0.02) {
          bx.vy -= 9.81 * frameDt;
          bx.x += bx.vx * frameDt; bx.y += bx.vy * frameDt; bx.z += bx.vz * frameDt;
          bx.vx *= 0.98; bx.vz *= 0.98;
          if (bx.y < bx.hy + 0.01) { bx.y = bx.hy + 0.01; bx.vy = -bx.vy * 0.35; bx.vx *= 0.8; bx.vz *= 0.8; }
        }
        bx.yaw = 0.42 + 0.55 * Math.sin(t * 0.9);
        bx.pitch = 0.18 * Math.cos(t * 1.25);
        bx.roll = 0.14 * Math.sin(t * 1.1);
      }
      st.simTime += frameDt;
    }

    const [bxR0, bxR1, bxR2] = eulerBasis(bx.pitch, bx.yaw, bx.roll);

    const hasGpuRigid = Boolean(mesh.gpuRigid && mesh.gpuRigid.length > 0);
    const hasVoxelSdf = Boolean(mesh.useVoxelSdf);
    const hasTearPlastic = Boolean(mesh.tearConfig && (mesh.tearConfig.enableTear || mesh.tearConfig.enablePlastic));
    const hasRods = Boolean(mesh.rods);
    const hasRlFold = Boolean(this.rlState);
    const hasPinTargets = hasRods || hasRlFold;

    // Step autonomous PPO cloth-folding RL policy OR rotating hair-root crown pins!
    if (doSim && hasRlFold) {
      const rl = this.rlState;
      const tot = (rl.epSteps + rl.holdSteps) * 2;
      const cyc = rl.step % tot;
      if (cyc === 0 && rl.step > 0) {
        this.loadScene("rl_fold");
        return;
      }
      if (cyc < rl.epSteps * 2 && (cyc % 2 === 0)) {
        const s = Math.floor(cyc / 2) / rl.epSteps;
        const t0 = [-0.30, 0.045, 0.30];
        const t1 = [0.30, 0.045, 0.30];
        const d0 = [t0[0] - rl.g0[0], t0[1] - rl.g0[1], t0[2] - rl.g0[2]];
        const d1 = [t1[0] - rl.g1[0], t1[1] - rl.g1[1], t1[2] - rl.g1[2]];
        const cm = [0.0, 0.03 + 0.04 * Math.sin(Math.PI * s), 0.0];
        const err = 0.5 * (Math.hypot(...d0) + Math.hypot(...d1));
        const obs = new Float32Array([
          rl.g0[0], rl.g0[1], rl.g0[2], d0[0], d0[1], d0[2],
          rl.g1[0], rl.g1[1], rl.g1[2], d1[0], d1[1], d1[2],
          cm[0], cm[1], cm[2], 0.05, s, err,
        ]);
        const act = evalPolicyMlp(this.ppoPolicy, obs);
        if (act) {
          rl.g0[0] = Math.max(-0.55, Math.min(0.55, rl.g0[0] + act[0] * 0.72));
          rl.g0[1] = Math.max(0.045, Math.min(0.45, rl.g0[1] + act[1] * 0.85));
          rl.g0[2] = Math.max(-0.55, Math.min(0.55, rl.g0[2] + act[2] * 0.72));
          rl.g1[0] = Math.max(-0.55, Math.min(0.55, rl.g1[0] + act[3] * 0.72));
          rl.g1[1] = Math.max(0.045, Math.min(0.45, rl.g1[1] + act[4] * 0.85));
          rl.g1[2] = Math.max(-0.55, Math.min(0.55, rl.g1[2] + act[5] * 0.72));
        } else {
          const z = -0.30 + 0.58 * s;
          const y = 0.045 + 0.16 * Math.sin(Math.PI * s);
          rl.g0 = [-0.30, y, z];
          rl.g1 = [0.30, y, z];
        }
      }
      rl.step++;
      this.pinTargetsCpu.fill(0);
      this.pinTargetsCpu.set([rl.g0[0], rl.g0[1], rl.g0[2], 1.0], rl.gripV0 * 4);
      this.pinTargetsCpu.set([rl.g1[0], rl.g1[1], rl.g1[2], 1.0], rl.gripV1 * 4);
      this.device.queue.writeBuffer(this.pinTargetsBuf, 0, this.pinTargetsCpu);
    } else if (hasRods) {
      // Smoothly rotate sphere crown + hair strand roots together
      const yaw = st.sphereYaw;
      const c = Math.cos(yaw), s = Math.sin(yaw);
      this.pinTargetsCpu.fill(0);
      for (const r of mesh.rods.rootInfo) {
        const wx = sp.x + c * r.lx + s * r.lz;
        const wy = sp.y + r.ly;
        const wz = sp.z - s * r.lx + c * r.lz;
        this.pinTargetsCpu.set([wx, wy, wz, 1.0], r.baseV * 4);
      }
      this.device.queue.writeBuffer(this.pinTargetsBuf, 0, this.pinTargetsCpu);
    }

    // Upload SimParams (256 B), DatParams (128 B), CamUniforms (320 B)
    const mu = mesh.mu * st.stiffScale;
    const bulk = mu + mesh.ka * st.stiffScale;
    const slope = (bulk * (1e-10 - 1.0) - mu) / 2e-10;
    const enableEE = st.enableEE && mesh.E > 0 && !hasRods;

    const gust = 1.0 + 0.35 * Math.sin(st.simTime * 2.4);
    const windX = (mesh.defaultWind?.[0] ?? 0) * gust + st.windSpeed * gust;
    const windY = (mesh.defaultWind?.[1] ?? 0);
    const windZ = (mesh.defaultWind?.[2] ?? 0) * gust + st.windSpeed * 0.25 * Math.cos(st.simTime * 1.7);
    const windDrag = Math.max(mesh.defaultWindDrag ?? 0, st.windSpeed > 0.05 ? 0.16 : 0.0);

    const simArr = packUniforms(SIM_PARAMS, {
      num_verts: mesh.N, num_faces: mesh.F, num_hinges: mesh.H, num_edges: mesh.E,
      dt, gravity: 9.81, damping: mesh.damping, mu,
      bulk, stretch_slope: slope, contact_r: mesh.contactR, contact_k: mesh.contactK,
      friction: mesh.friction, friction_eps: 0.01, query_radius: queryRadius, curv_thresh: spinMode,
      pull_target: [st.pullTarget[0], st.pullTarget[1], st.pullTarget[2], st.pullActive ? 55.0 : 0.0],
      pull_vertex: st.pullVertex, max_vt_pairs: MAX_VT_PAIRS, rest_excl_r2: mesh.restExclR2, hash_table_mask: HASH_TABLE_SIZE - 1,
      sphere_pos: [sp.x, sp.y, sp.z, sp.r],
      sphere_vel: [sp.vx, sp.vy, sp.vz, mesh.sdfK],
      box_pos: [bx.x, bx.y, bx.z, bx.active ? 1.0 : 0.0],
      box_half: [bx.hx, bx.hy, bx.hz, 0.085],
      box_rot0: [bxR0[0], bxR0[1], bxR0[2], bx.vx],
      box_rot1: [bxR1[0], bxR1[1], bxR1[2], bx.vy],
      box_rot2: [bxR2[0], bxR2[1], bxR2[2], bx.vz],
      ee_params: [MAX_EE_PAIRS, enableEE ? 1 : 0, 0, hasPinTargets ? 1 : 0],
      wind_vec: [windX, windY, windZ, windDrag],
      aniso_params: [1.0, 1.0, 0.35, 0.0],
    });
    this.device.queue.writeBuffer(this.simUniformBuf, 0, simArr);

    const datArr = packUniforms(DAT_PARAMS, {
      num_verts: mesh.N, num_faces: mesh.F, dt, gamma,
      safe_radius: 0.5 * gamma * queryRadius, sphere_r: sp.r, floor_y: 0.0, num_capsules: 0,
      sphere_pos: [sp.x, sp.y, sp.z, 0],
      box_pos: [bx.x, bx.y, bx.z, bx.active ? 1.0 : 0.0],
      box_half: [bx.hx, bx.hy, bx.hz, 0],
      box_rot0: [bxR0[0], bxR0[1], bxR0[2], 0],
      box_rot1: [bxR1[0], bxR1[1], bxR1[2], 0],
      box_rot2: [bxR2[0], bxR2[1], bxR2[2], 0],
    });
    this.device.queue.writeBuffer(this.datUniformBuf, 0, datArr);

    if (hasGpuRigid) {
      const rbArr = new ArrayBuffer(64);
      const ru = new Uint32Array(rbArr), rf = new Float32Array(rbArr);
      ru[0] = mesh.N; ru[1] = mesh.gpuRigid.length;
      rf[2] = dt; rf[3] = 9.81; rf[4] = mesh.contactR; rf[5] = mesh.sdfK;
      rf[6] = mesh.friction; rf[7] = 0.0; rf[8] = 0.45; rf[9] = 0.18; rf[10] = 0.25;
      rf[11] = mesh.gpuRigid[0].impulseGain ?? 1.0;
      this.device.queue.writeBuffer(this.rigidUniformBuf, 0, rbArr);
    }
    if (hasVoxelSdf) {
      const { bmin, bmax } = this.activeSdfBounds;
      const vxArr = new Float32Array(16);
      vxArr.set([bmin[0], bmin[1], bmin[2], 1.0], 0);
      vxArr.set([1.0 / (bmax[0] - bmin[0]), 1.0 / (bmax[1] - bmin[1]), 1.0 / (bmax[2] - bmin[2]), dt], 4);
      vxArr.set([mesh.contactR, mesh.sdfK, mesh.friction, mesh.N], 8);
      this.device.queue.writeBuffer(this.voxelUniformBuf, 0, vxArr);
    }
    if (hasTearPlastic) {
      const tc = mesh.tearConfig;
      const trArr = new ArrayBuffer(32);
      const tu = new Uint32Array(trArr), tf = new Float32Array(trArr);
      tu[0] = mesh.F; tu[1] = mesh.H;
      tu[2] = tc.enableTear ? 1 : 0; tu[3] = tc.enablePlastic ? 1 : 0;
      tf[4] = tc.yieldThresh; tf[5] = tc.yieldRate; tf[6] = tc.tearThresh; tf[7] = tc.minDmScale;
      this.device.queue.writeBuffer(this.tearUniformBuf, 0, trArr);
    }
    const { eye, viewProj } = this.getCameraMatrices(width / Math.max(height, 1));
    if (hasRods) {
      const rd = mesh.rods;
      const rArr = new ArrayBuffer(32);
      const ru = new Uint32Array(rArr), rf = new Float32Array(rArr);
      ru[0] = rd.numSegs; ru[1] = rd.numBends; ru[2] = 0; ru[3] = 0;
      rf[4] = windX; rf[5] = windY; rf[6] = windZ; rf[7] = windDrag;
      this.device.queue.writeBuffer(this.rodUniformBuf, 0, rArr);

      const rbArr = new ArrayBuffer(32);
      const rbu = new Uint32Array(rbArr), rbf = new Float32Array(rbArr);
      rbu[0] = rd.numStrands; rbu[1] = rd.nodesPerStrand; rbu[2] = 0; rbu[3] = 0;
      rbf[4] = eye[0]; rbf[5] = eye[1]; rbf[6] = eye[2]; rbf[7] = 0.0085;
      this.device.queue.writeBuffer(this.ribbonUniformBuf, 0, rbArr);
    }

    // Directional shadow map Light View-Projection (matches key light l1 = (0.55, 0.88, 0.42))
    const lightView = mat4LookAt([1.35, 2.25, 1.05], [0, 0.25, 0], [0, 1, 0]);
    const lightProj = mat4Ortho(-1.35, 1.35, -1.35, 1.35, 0.25, 5.5);
    const lightVp = mat4Mul(lightProj, lightView);

    const camArr = new Float32Array(80);
    camArr.set(viewProj, 0);
    camArr.set(lightVp, 16);
    camArr.set([eye[0], eye[1], eye[2], 1], 32);
    camArr.set([sp.x, sp.y, sp.z, sp.r], 36);
    const wireAlpha = st.wireAlphaOverride !== null ? st.wireAlphaOverride : (st.wireframe ? 0.55 : 0.0);
    const cullTorn = (hasTearPlastic && !st.upsample) ? 1.0 : 0.0;
    camArr.set([st.sphereYaw, wireAlpha, st.simTime, cullTorn], 40);
    camArr.set([st.pullTarget[0], st.pullTarget[1], st.pullTarget[2], st.pullActive ? 1 : 0], 44);
    camArr.set([bx.x, bx.y, bx.z, (bx.active || hasGpuRigid) ? 1.0 : 0.0], 48);
    camArr.set([bx.hx, bx.hy, bx.hz, hasGpuRigid ? 1.0 : 0.0], 52);
    camArr.set([bxR0[0], bxR0[1], bxR0[2], 0], 56);
    camArr.set([bxR1[0], bxR1[1], bxR1[2], 0], 60);
    camArr.set([bxR2[0], bxR2[1], bxR2[2], 0], 64);
    camArr.set([st.fabricMode, 0.92, hasRlFold ? 1.0 : 0.0, 0.0], 68);
    if (hasRlFold) {
      camArr.set([this.rlState.g0[0], this.rlState.g0[1], this.rlState.g0[2], 0.028], 72);
      camArr.set([this.rlState.g1[0], this.rlState.g1[1], this.rlState.g1[2], 0.028], 76);
    }
    this.device.queue.writeBuffer(this.camUniformBuf, 0, camArr);

    const wgV = Math.ceil(mesh.N / 64);
    const wgF = Math.ceil(mesh.F / 64);

    // ONE GPUCommandEncoder: VT+EE Broadphase + K x [Cloth/Tet Grad -> V-Cycle Tiny-NeDO -> VT+EE Planar-DAT] + Render!
    const enc = this.device.createCommandEncoder();
    const cpass = enc.beginComputePass();

    const run = (pipe, bgs, wg) => {
      if (wg <= 0) return;
      cpass.setPipeline(pipe);
      for (let g = 0; g < bgs.length; g++) if (bgs[g]) cpass.setBindGroup(g, bgs[g]);
      cpass.dispatchWorkgroups(wg);
    };

    if (doSim) {
      // The solver step is shared with engine.js (step_sequence.js); the demo-only stages
      // (GPU rigid bodies, voxel SDF obstacles, rods, tearing) go in through its hooks.
      encodeSubsteps(cpass, this.stepStages(), {
        verts: mesh.N, faces: mesh.F, hinges: mesh.H, edges: mesh.E, tets: mesh.T, clusters: mesh.C,
        supers: this.isV3 ? mesh.S2 : 0, substeps, iterations,
        broadphaseEvery: 0, enableEE, indirect: this.indirectBuf,
      }, {
        afterPredict: (run) => {
          if (hasGpuRigid) run(this.pRigidProject, this.bgs.rigidProject, wgV);
          if (hasVoxelSdf) run(this.pVoxelSdfProject, this.bgs.voxelProject, wgV);
        },
        afterElastic: (run) => {
          if (hasRods) run(this.pRodGrad, this.bgs.rodGrad, Math.ceil(Math.max(mesh.rods.numSegs, mesh.rods.numBends) / 64));
        },
        afterContact: (run) => {
          if (hasGpuRigid) {
            run(this.pRigidClear, this.bgs.rigidClear, 1);
            run(this.pRigidCouple, this.bgs.rigidCouple, wgV);
          }
          if (hasVoxelSdf) run(this.pVoxelSdfGrad, this.bgs.voxelGrad, wgV);
        },
        afterApply: (run) => {
          if (hasGpuRigid) run(this.pRigidProject, this.bgs.rigidProject, wgV);
          if (hasVoxelSdf) run(this.pVoxelSdfProject, this.bgs.voxelProject, wgV);
        },
        afterSubstep: (run) => {
          if (hasGpuRigid) run(this.pRigidIntegrate, this.bgs.rigidIntegrate, 1);
          if (hasTearPlastic) {
            run(this.pTearPlastic, this.bgs.tearPlastic, wgF);
            if (mesh.H > 0) run(this.pTearHinges, this.bgs.tearHinges, Math.ceil(mesh.H / 64));
          }
        },
      });
    }

    if (hasRods) {
      run(this.pRodRibbons, this.bgs.rodRibbons, Math.ceil(mesh.N / 64));
    } else if (st.upsample && mesh.F > 0) {
      run(this.pUpsample, this.bgs.upsample, Math.ceil(mesh.fineN / 64));
      run(this.pClearNorm, this.bgs.clearNormFine, Math.ceil(mesh.fineN / 64));
      run(this.pAccumNorm, this.bgs.accumNormFine, Math.ceil(mesh.fineF / 64));
      run(this.pFinalNorm, this.bgs.finalNormFine, Math.ceil(mesh.fineN / 64));
    } else if (mesh.F > 0) {
      run(this.pClearNorm, this.bgs.clearNormCoarse, wgV);
      run(this.pAccumNorm, this.bgs.accumNormCoarse, wgF);
      run(this.pFinalNorm, this.bgs.finalNormCoarse, wgV);
    }
    cpass.end();

    const activeRenderBG = hasRods ? this.bgRendRods : (st.upsample ? this.bgRendFine : this.bgRendCoarse);
    const activeDrawBuf = hasRods ? this.ribbonDrawBuf : (st.upsample ? this.fineDrawBuf : this.coarseDrawBuf);
    const activeDrawCount = hasRods ? mesh.rods.ribbonVertCount : (st.upsample ? mesh.fineF * 3 : mesh.F * 3);

    // 1. 1024x1024 Real GPU Shadow Map Pass
    const spass = enc.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: {
        view: this.shadowView,
        depthClearValue: 1.0, depthLoadOp: "clear", depthStoreOp: "store",
      },
    });
    spass.setBindGroup(0, activeRenderBG);
    if (sp.r > 0) {
      spass.setPipeline(this.rpShadowSphere);
      spass.setVertexBuffer(0, this.sphereVertBuf);
      spass.draw(this.sphereVertCount);
    }
    if (bx.active || hasGpuRigid) {
      spass.setPipeline(this.rpShadowBox);
      spass.setVertexBuffer(0, this.boxVertBuf);
      spass.draw(this.boxVertCount);
    }
    if (hasVoxelSdf) {
      spass.setPipeline(this.rpShadowSdf);
      spass.setVertexBuffer(0, this.sdfMeshVertBuf);
      spass.draw(this.sdfMeshVertCount);
    }
    if (activeDrawCount > 0) {
      spass.setPipeline(this.rpShadowCloth);
      spass.setVertexBuffer(0, activeDrawBuf);
      spass.draw(activeDrawCount);
    }
    spass.end();

    // 2. Main Studio PBR Render Pass (with PCF Shadow Map in Group 1)
    const rpass = enc.beginRenderPass({
      colorAttachments: [{
        view: this.context.getCurrentTexture().createView(),
        clearValue: { r: 0.075, g: 0.082, b: 0.098, a: 1.0 },
        loadOp: "clear", storeOp: "store",
      }],
      depthStencilAttachment: {
        view: this.depthTex.createView(),
        depthClearValue: 1.0, depthLoadOp: "clear", depthStoreOp: "store",
      },
    });

    rpass.setBindGroup(0, activeRenderBG);
    rpass.setBindGroup(1, this.bgShadow);

    rpass.setPipeline(this.rpFloor);
    rpass.draw(6);

    if (sp.r > 0) {
      rpass.setPipeline(this.rpSphere);
      rpass.setVertexBuffer(0, this.sphereVertBuf);
      rpass.draw(this.sphereVertCount);
    }
    if (hasRlFold) {
      rpass.setPipeline(this.rpGripper);
      rpass.setVertexBuffer(0, this.sphereVertBuf);
      rpass.draw(this.sphereVertCount, 2);
    }
    if (bx.active || hasGpuRigid) {
      rpass.setPipeline(this.rpBox);
      rpass.setVertexBuffer(0, this.boxVertBuf);
      rpass.draw(this.boxVertCount);
    }
    if (hasVoxelSdf) {
      rpass.setPipeline(this.rpSdfMesh);
      rpass.setVertexBuffer(0, this.sdfMeshVertBuf);
      rpass.draw(this.sdfMeshVertCount);
    }
    if (activeDrawCount > 0) {
      rpass.setPipeline(this.rpCloth);
      rpass.setVertexBuffer(0, activeDrawBuf);
      rpass.draw(activeDrawCount);
    }
    rpass.end();
    this.device.queue.submit([enc.finish()]);
  }
}

// --- Bootstrap & UI Wiring ---
async function boot() {
  const errBox = document.getElementById("error-banner");
  const seenErrs = [];
  const showErr = (msg) => {
    if (seenErrs.length < 8 && !seenErrs.includes(msg)) seenErrs.push(msg);
    errBox.textContent = seenErrs.join("  |  ");
    errBox.style.display = "block";
    console.error("[Tiny-NeDO WebGPU]", msg);
  };

  if (!navigator.gpu) {
    showErr("WebGPU is not enabled in this browser. Try Chrome 113+, Edge, or Safari 18+.");
    return;
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) { showErr("No WebGPU adapter found."); return; }

  const params = new URLSearchParams(window.location.search);
  const forceF32 = params.get("f32") === "1";
  const noSubgroups = params.get("nosubgroups") === "1";
  const hasF16 = !forceF32 && adapter.features.has("shader-f16");
  const hasSubgroups = hasF16 && !noSubgroups && adapter.features.has("subgroups");
  const requiredFeatures = [];
  if (hasF16) requiredFeatures.push("shader-f16");
  if (hasSubgroups) requiredFeatures.push("subgroups");
  const device = await adapter.requestDevice(requiredFeatures.length ? { requiredFeatures } : undefined);
  device.addEventListener("uncapturederror", (e) => showErr(`WebGPU error: ${e.error.message}`));

  const canvas = document.getElementById("viewport");
  const context = canvas.getContext("webgpu");
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: "opaque" });

  const noCache = { cache: "no-store" };
  const ext = hasF16 ? "f16" : "f32";
  const nedoShaderUrl = hasSubgroups
    ? "./shaders/tiny_nedo_v2_f16_subgroups.wgsl"
    : hasF16
      ? "./shaders/tiny_nedo_v2_f16.wgsl"
      : "./shaders/tiny_nedo_v2.wgsl";

  // Prefer Tiny-NeDO v3 (3-Level V-Cycle, 26.8 KB f16); fall back cleanly to v2 (22.5 KB f16)
  let wModelTag = "v3 3-Level";
  let isV3 = false;
  let weightBytes = null;
  const elemBytes = hasF16 ? 2 : 4;
  const v3Res = await fetch(`./weights/tiny_nedo_v3_w32.${ext}.bin`, noCache);
  if (v3Res.ok) {
    const buf = await v3Res.arrayBuffer();
    if (buf.byteLength === EXPECTED_V3_WEIGHTS * elemBytes) {
      weightBytes = buf;
      isV3 = true;
    }
  }
  if (!weightBytes) {
    wModelTag = "v2 2-Level";
    const v2Res = await fetch(`./weights/tiny_nedo_v2_w32.${ext}.bin`, noCache);
    if (v2Res.ok) {
      weightBytes = await v2Res.arrayBuffer();
    } else {
      wModelTag = "v1 (V-Cycle standby)";
      const v1Res = await fetch(`./weights/tiny_nedo_w32.${ext}.bin`, noCache);
      if (!v1Res.ok) throw new Error(`Failed to load weights/tiny_nedo_w32.${ext}.bin`);
      const v1Buf = await v1Res.arrayBuffer();
      const padded = new Uint8Array(EXPECTED_V2_WEIGHTS * elemBytes);
      padded.set(new Uint8Array(v1Buf));
      weightBytes = padded.buffer;
    }
  }

  const expectedBytes = (isV3 ? EXPECTED_V3_WEIGHTS : EXPECTED_V2_WEIGHTS) * elemBytes;
  if (weightBytes.byteLength !== expectedBytes) {
    showErr(`Weight byte mismatch: expected ${expectedBytes} B (${ext}), got ${weightBytes.byteLength} B`);
    return;
  }

  const [
    physics, tet, nedo, superV3, rigid, voxel, bakeSdf, tear, rod, dat, upsample, normals, render,
    smokeSim, smokeRender, ppoPolicy, smokeWeightBytes,
  ] = await Promise.all([
    fetch("./shaders/physics_grad.wgsl", noCache).then((r) => r.text()),
    fetch("./shaders/tet_grad.wgsl", noCache).then((r) => r.text()),
    fetch(nedoShaderUrl, noCache).then((r) => r.text()),
    fetch("./shaders/tiny_nedo_v3_super.wgsl", noCache).then((r) => r.text()),
    fetch("./shaders/rigid_couple.wgsl", noCache).then((r) => r.text()),
    fetch("./shaders/voxel_sdf.wgsl", noCache).then((r) => r.text()),
    fetch("./shaders/mesh_to_sdf.wgsl", noCache).then((r) => r.text()),
    fetch("./shaders/tear_plastic.wgsl", noCache).then((r) => r.text()),
    fetch("./shaders/rod_grad.wgsl", noCache).then((r) => r.text()),
    fetch("./shaders/planar_dat.wgsl", noCache).then((r) => r.text()),
    fetch("./shaders/upsample_cage.wgsl", noCache).then((r) => r.text()),
    fetch("./shaders/normals.wgsl", noCache).then((r) => r.text()),
    fetch("./shaders/render.wgsl", noCache).then((r) => r.text()),
    fetch("./shaders/smoke_sim.wgsl", noCache).then((r) => (r.ok ? r.text() : null)).catch(() => null),
    fetch("./shaders/smoke_render.wgsl", noCache).then((r) => (r.ok ? r.text() : null)).catch(() => null),
    fetch("./weights/ppo_fold_policy.json", noCache).then((r) => (r.ok ? r.json() : null)).catch(() => null),
    fetch(`./weights/tiny_nedo_v3_smoke_joint_w32.${ext}.bin`, noCache)
      .then((r) => (r.ok ? r.arrayBuffer() : null))
      .catch(() => null),
  ]);

  const demo = new TinyNedoDemo(
    device, context, format,
    { physics, tet, nedo, superV3, rigid, voxel, bakeSdf, tear, rod, dat, upsample, normals, render, smokeSim, smokeRender },
    weightBytes, hasF16, isV3, ppoPolicy, smokeWeightBytes,
  );
  window.__tinyNedoDemo = demo;

  // Report exact WGSL diagnostics immediately if any module fails to compile
  for (const [name, mod] of demo._shaderModules) {
    const info = await mod.getCompilationInfo();
    for (const m of info.messages) {
      if (m.type === "error") showErr(`WGSL ${name}:${m.lineNum}:${m.linePos}: ${m.message}`);
    }
  }

  const precBadge = document.getElementById("stat-precision");
  const archEl = document.getElementById("stat-arch");
  const kbStr = (weightBytes.byteLength / 1024).toFixed(1);
  if (precBadge) precBadge.textContent = hasSubgroups ? "FP16 SRAM + SG" : (hasF16 ? "FP16 SRAM" : "FP32");
  if (archEl) archEl.textContent = `${wModelTag} · ${kbStr} KB ${ext} · 2-Way Rigid + 3D SDF + Tearing`;

  const cleanMode = params.get("clean") === "1";
  const showcaseMode = params.get("showcase") === "1";
  const fixedW = Number(params.get("w")) || 0;
  const fixedH = Number(params.get("h")) || 0;

  if (cleanMode) document.body.classList.add("clean");

  const resize = () => {
    if (fixedW > 0 && fixedH > 0) {
      if (canvas.width !== fixedW || canvas.height !== fixedH) { canvas.width = fixedW; canvas.height = fixedH; }
      return;
    }
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  };
  resize();
  window.addEventListener("resize", resize);

  // Orbit, Soft Gaussian Pinch & Collider Grab/Throw pointer controls
  let dragging = false, dragMode = "orbit", lastX = 0, lastY = 0;
  const toNdc = (e) => {
    const rect = canvas.getBoundingClientRect();
    return [((e.clientX - rect.left) / rect.width) * 2 - 1, -(((e.clientY - rect.top) / rect.height) * 2 - 1)];
  };

  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    dragging = true; lastX = e.clientX; lastY = e.clientY;
    const aspect = canvas.width / Math.max(canvas.height, 1);
    const [nx, ny] = toNdc(e);
    if (demo.smokeActive) {
      dragMode = e.button === 0 ? demo.beginSmokeDrag(nx, ny, aspect, e.shiftKey) : "orbit";
      return;
    }
    if (e.button === 0 && demo.state.mode === "collider") {
      dragMode = demo.beginColliderDrag(nx, ny, aspect) ? "collider" : "orbit";
    } else if (e.button === 0 && (demo.state.mode === "pull" || e.shiftKey)) {
      dragMode = "pull";
      demo.beginPull(nx, ny, aspect);
    } else {
      dragMode = "orbit";
    }
  });
  canvas.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const aspect = canvas.width / Math.max(canvas.height, 1);
    if (dragMode === "smoke_obs" || dragMode === "smoke_brush") {
      const [nx, ny] = toNdc(e);
      demo.moveSmokeDrag(nx, ny, aspect, dragMode);
    } else if (dragMode === "collider") {
      const [nx, ny] = toNdc(e);
      demo.moveColliderDrag(nx, ny, aspect);
    } else if (dragMode === "pull") {
      const [nx, ny] = toNdc(e);
      demo.movePull(nx, ny, aspect);
    } else {
      const dx = e.clientX - lastX, dy = e.clientY - lastY;
      lastX = e.clientX; lastY = e.clientY;
      demo.camera.yaw -= dx * 0.006;
      demo.camera.pitch = Math.max(0.06, Math.min(1.45, demo.camera.pitch + dy * 0.006));
    }
  });
  const endDrag = () => { dragging = false; demo.endPull(); demo.endColliderDrag(); demo.endSmokeDrag(); };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    demo.camera.dist = Math.max(0.7, Math.min(4.5, demo.camera.dist * (1 + e.deltaY * 0.001)));
  }, { passive: false });

  // HUD bindings
  const statFps = document.getElementById("stat-fps");
  const statMs = document.getElementById("stat-ms");
  const statSim = document.getElementById("stat-sim");
  const statMesh = document.getElementById("stat-mesh");
  const statTime = document.getElementById("stat-time");

  const btnUpsample = document.getElementById("btn-upsample");
  const syncUpsampleBtn = () => {
    btnUpsample.classList.toggle("active", demo.state.upsample);
    btnUpsample.textContent = demo.state.upsample ? "4× Subdiv: ON" : "4× Subdiv: OFF";
  };

  const updateMeshBadge = () => {
    if (demo.smokeActive && demo.smoke?.grid) {
      const g = demo.smoke.grid;
      const kind = g.is3d ? `${g.nx}³ 3D Volumetric` : `${g.nx}×${g.ny} 2D Eulerian`;
      statMesh.textContent = `${g.N.toLocaleString()} cells (${g.C}/${g.S2} cl) · ${kind}`;
      syncUpsampleBtn();
      return;
    }
    const m = demo.mesh;
    const rendTris = m.rods ? Math.floor(m.rods.ribbonVertCount / 3) : (demo.state.upsample ? m.fineF : m.F);
    const extraStr = m.T > 0 ? ` · ${m.T.toLocaleString()} tets` : (m.rods ? ` · ${m.rods.numStrands} strands` : "");
    const supStr = demo.isV3 ? `/${m.S2}` : "";
    statMesh.textContent = `${m.N.toLocaleString()} verts (${m.C}${supStr} cl${extraStr}) → ${rendTris.toLocaleString()} tris`;
    syncUpsampleBtn();
  };

  const wireGroup = (selector, onSelect) => {
    const btns = Array.from(document.querySelectorAll(selector));
    btns.forEach((btn) => btn.addEventListener("click", () => {
      btns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      onSelect(btn.dataset.val);
    }));
  };
  wireGroup("[data-scene]", (v) => { demo.loadScene(v); updateMeshBadge(); });
  wireGroup("[data-substeps]", (v) => { demo.state.substeps = Number(v); });
  wireGroup("[data-iters]", (v) => { demo.state.iterations = Number(v); });
  wireGroup("[data-mode]", (v) => { demo.state.mode = v; });
  wireGroup("[data-fabric]", (v) => { demo.state.fabricMode = Number(v); });

  const btnTune = document.getElementById("btn-tune");
  const tunePanel = document.getElementById("tune-panel");
  if (btnTune && tunePanel) {
    btnTune.addEventListener("click", () => {
      const open = tunePanel.classList.toggle("open");
      btnTune.classList.toggle("active", open);
      btnTune.textContent = open ? "Tune / Drop ▴" : "Tune / Drop ▾";
    });
  }
  const slWind = document.getElementById("sl-wind");
  const valWind = document.getElementById("val-wind");
  if (slWind && valWind) {
    slWind.addEventListener("input", () => {
      demo.state.windSpeed = Number(slWind.value);
      valWind.textContent = `${demo.state.windSpeed.toFixed(1)} m/s`;
    });
  }
  const slStiff = document.getElementById("sl-stiff");
  const valStiff = document.getElementById("val-stiff");
  if (slStiff && valStiff) {
    slStiff.addEventListener("input", () => {
      demo.state.stiffScale = Number(slStiff.value);
      valStiff.textContent = `${demo.state.stiffScale.toFixed(1)}×`;
    });
  }

  // Drag-and-drop & file-picker .glb / .obj loader (GPU 3D SDF Obstacle OR Live Cloth!)
  let dropTargetMode = "sdf";
  const fileInput = document.getElementById("file-mesh");
  const dropOverlay = document.getElementById("drop-overlay");
  const handleMeshFile = async (file, mode) => {
    try {
      const { positions, indices } = await loadMeshFile(file);
      if (mode === "cloth") demo.loadCustomCloth(positions, indices);
      else demo.bakeCustomObstacle(positions, indices);
      updateMeshBadge();
    } catch (e) {
      showErr(String(e));
    }
  };
  document.getElementById("btn-drop-sdf")?.addEventListener("click", () => { dropTargetMode = "sdf"; fileInput?.click(); });
  document.getElementById("btn-drop-cloth")?.addEventListener("click", () => { dropTargetMode = "cloth"; fileInput?.click(); });
  fileInput?.addEventListener("change", () => {
    if (fileInput.files?.[0]) handleMeshFile(fileInput.files[0], dropTargetMode);
    fileInput.value = "";
  });
  window.addEventListener("dragover", (e) => { e.preventDefault(); dropOverlay?.classList.add("show"); });
  window.addEventListener("dragleave", (e) => { if (e.relatedTarget === null) dropOverlay?.classList.remove("show"); });
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    dropOverlay?.classList.remove("show");
    const file = e.dataTransfer?.files?.[0];
    if (file) handleMeshFile(file, "sdf");
  });

  const initScene = params.get("scene");
  if (initScene) {
    demo.loadScene(initScene);
    document.querySelectorAll("[data-scene]").forEach((b) => {
      b.classList.toggle("active", b.dataset.val === initScene);
    });
  }
  updateMeshBadge();

  const btnEE = document.getElementById("btn-ee");
  btnEE.addEventListener("click", () => {
    demo.state.enableEE = !demo.state.enableEE;
    btnEE.classList.toggle("active", demo.state.enableEE);
    btnEE.textContent = demo.state.enableEE ? "EE Contact: ON" : "EE Contact: OFF";
  });

  btnUpsample.addEventListener("click", () => {
    demo.state.upsample = !demo.state.upsample;
    updateMeshBadge();
  });

  const btnWire = document.getElementById("btn-wire");
  btnWire.addEventListener("click", () => {
    demo.state.wireframe = !demo.state.wireframe;
    btnWire.classList.toggle("active", demo.state.wireframe);
  });

  const btnPause = document.getElementById("btn-pause");
  btnPause.addEventListener("click", () => {
    demo.state.paused = !demo.state.paused;
    btnPause.textContent = demo.state.paused ? "Resume" : "Pause";
  });

  document.getElementById("btn-step").addEventListener("click", () => {
    demo.state.paused = true;
    btnPause.textContent = "Resume";
    demo.frame(canvas.width, canvas.height, true);
  });
  document.getElementById("btn-reset").addEventListener("click", () => {
    demo.loadScene(demo.state.preset);
    updateMeshBadge();
  });

  // Choreographed 4-Act 18s Showcase (3-Layer Sphere -> Cloth+Jelly -> Soft Jelly+ABD -> ABD Box+Cloth)
  let showcaseAct = -1, showcaseFrames = 0;
  const smoothstep = (e0, e1, x) => {
    const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0)));
    return t * t * (3 - 2 * t);
  };
  function updateShowcase(frameIdx) {
    const t = frameIdx / 60.0;
    if (t < 4.8) {
      if (showcaseAct !== 0) { showcaseAct = 0; demo.loadScene("sphere3"); demo.state.iterations = 6; }
      demo.camera.target = [0, 0.25, 0];
      demo.camera.yaw = 0.55 + t * 0.38;
      demo.camera.pitch = 0.42 + 0.06 * Math.sin(t * 0.8);
      demo.camera.dist = 1.44;
      demo.state.wireAlphaOverride = 0.48 * smoothstep(3.0, 3.3, t) * (1 - smoothstep(3.8, 4.1, t));
    } else if (t < 9.4) {
      const tl = t - 4.8;
      if (showcaseAct !== 1) { showcaseAct = 1; demo.loadScene("trampoline"); demo.state.iterations = 8; }
      demo.camera.target = [0, 0.34, 0];
      demo.camera.yaw = 0.65 + tl * 0.32;
      demo.camera.pitch = 0.34 + 0.05 * Math.sin(tl * 1.1);
      demo.camera.dist = 1.62;
      demo.state.wireAlphaOverride = 0.0;
    } else if (t < 13.8) {
      const tl = t - 9.4;
      if (showcaseAct !== 2) { showcaseAct = 2; demo.loadScene("jelly"); demo.state.iterations = 8; }
      demo.camera.target = [0, 0.26, 0];
      demo.camera.yaw = 0.50 + tl * 0.36;
      demo.camera.pitch = 0.32;
      demo.camera.dist = 1.38;
      demo.state.wireAlphaOverride = 0.0;
    } else {
      const tl = t - 13.8;
      if (showcaseAct !== 3) { showcaseAct = 3; demo.loadScene("abd_box"); demo.state.iterations = 6; }
      demo.camera.target = [0, 0.28, 0];
      demo.camera.yaw = 0.62 + tl * 0.34;
      demo.camera.pitch = 0.40;
      demo.camera.dist = 1.56;
      demo.state.wireAlphaOverride = 0.0;
    }
  }

  let lastTs = performance.now(), emaDt = 16.67, frames = 0;
  function tick(now) {
    resize();
    const dtMs = Math.max(0.1, now - lastTs);
    lastTs = now;
    if (frames > 2) emaDt = emaDt * 0.9 + dtMs * 0.1;

    if (showcaseMode) {
      updateShowcase(showcaseFrames);
      showcaseFrames = (showcaseFrames + 1) % (18 * 60);
    }

    const t0 = performance.now();
    demo.frame(canvas.width, canvas.height, false);
    const encodeMs = performance.now() - t0;

    frames++;
    if (!cleanMode && frames % 8 === 0) {
      const fps = 1000 / emaDt;
      statFps.textContent = `${fps.toFixed(1)} FPS`;
      statMs.textContent = `${emaDt.toFixed(1)} ms (${encodeMs.toFixed(2)} ms JS)`;
      if (demo.smokeActive) {
        const nIt = Math.max(4, Math.min(demo.state.iterations, 20));
        statSim.textContent = `1×60Hz · ${nIt} iters · Tiny-NeDO v3 Poisson (26.8 KB)`;
      } else {
        const eeTag = demo.state.enableEE ? "VT+EE" : "VT";
        statSim.textContent = `${demo.state.substeps}×1/${demo.state.substeps * 60}s · ${demo.state.iterations} iters · ${eeTag}`;
      }
      statTime.textContent = `t = ${demo.state.simTime.toFixed(2)} s`;
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

boot().catch((err) => {
  const box = document.getElementById("error-banner");
  if (box) { box.textContent = String(err); box.style.display = "block"; }
  console.error(err);
});
