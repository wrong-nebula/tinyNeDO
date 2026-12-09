/**
 * Application-size workloads for the scatter study (DETERMINISTIC_SCATTER.md, sections 9 and 13),
 * shared by bench_scatter.mjs and missed_contacts.mjs. Each has a mesh builder, step options
 * and default warm-up and measured frame counts. Descriptions are in bench_scatter.mjs.
 */
import { buildClothGrid, buildTetMesh } from "../../mesh.js";
import { mergeClothLayers } from "../scenes.mjs";

export const BASE_OPTS = {
  substeps: 2, iterations: 8, dt: 1 / 60, gravity: 9.81, damping: 0.3, mu: 30.0, ka: 30.0,
  warpScale: 1.0, weftScale: 1.0, wind: [0, 0, 0], windDrag: 0.0, windLift: 0.0, floorY: 0.0,
  contactRadius: 0.012, contactStiffness: 1.8e4, friction: 0.35, queryRadius: 0.036,
  spherePos: [0, -10, 0, 0], sphereVel: [0, 0, 0, 5.0e4], enableEE: false, usePinTargets: false,
  boxPos: [0, -10, 0, 0], boxHalf: [0.1, 0.1, 0.1], boxRot0: [1, 0, 0], boxRot1: [0, 1, 0], boxRot2: [0, 0, 1],
  boxVel: [0, 0, 0], pullTarget: [0, 0, 0], pullStiffness: 0.0, pullVertex: 0xffffffff, pinchRadius: 0.12,
};

export function tetCube(n, side, center) {
  const pos = [];
  for (let k = 0; k <= n; k++) for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) {
    pos.push(center[0] + (i / n - 0.5) * side, center[1] + (j / n - 0.5) * side, center[2] + (k / n - 0.5) * side);
  }
  const id = (i, j, k) => (k * (n + 1) + j) * (n + 1) + i;
  const tets = [];
  for (let k = 0; k < n; k++) for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const c = [id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k),
      id(i, j, k + 1), id(i + 1, j, k + 1), id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1)];
    for (const [a, b] of [[1, 2], [2, 3], [3, 7], [7, 4], [4, 5], [5, 1]]) tets.push(c[0], c[a], c[b], c[6]);
  }
  return { pos: new Float32Array(pos), tets: new Uint32Array(tets) };
}

const sheet = (n) => ({
  warmup: 10, frames: n >= 256 ? 20 : 40,
  build: () => buildClothGrid(n, n, 1.0, 1.0, { origin: [0, 1.2, 0], plane: "xy", pinMask: (x, y) => y > 1.2 - 1e-5 }),
  opts: {
    ...BASE_OPTS, wind: [1.5, 0.0, -3.0], windDrag: 0.24, windLift: 0.12,
    contactRadius: 0.012 * 32 / (n - 1), queryRadius: 0.036 * 32 / (n - 1),
  },
});
const stack = (n) => ({
  warmup: 40, frames: 40,
  build: () => mergeClothLayers([0, 1, 2].map((l) => buildClothGrid(n, n, 1.02 * (1 - 0.08 * l), 1.02 * (1 - 0.08 * l), {
    origin: [0.011 * l, 0.46 + 0.015 * l, 0.008 * l], plane: "xz", layerId: l,
  }))),
  opts: { ...BASE_OPTS, mu: 24.0, ka: 40.0, friction: 0.72, spherePos: [0, 0.23, 0, 0.21], enableEE: true },
});
const tet = (n, side, cy) => ({
  warmup: 25, frames: 40,
  build: () => { const { pos, tets } = tetCube(n, side, [0, cy, 0]); return buildTetMesh(pos, tets, { youngModulus: 5000.0, poisson: 0.36 }); },
  opts: { ...BASE_OPTS },
});
export const WORKLOADS = {
  sheet33: sheet(33), sheet64: sheet(64), sheet128: sheet(128), sheet256: sheet(256),
  stack27: stack(27), stack48: stack(48),
  tet4: tet(4, 0.24, 0.34), tet16: tet(16, 0.40, 0.45),
};
