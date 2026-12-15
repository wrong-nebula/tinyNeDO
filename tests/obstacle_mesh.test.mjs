import { test } from "node:test";
import assert from "node:assert/strict";
import { packObstacleMeshBuffers } from "../mesh_io.js";

// Splitting a closed cube into more faces must not change its winding at the center.
function cube(n) {
  const positions = [], indices = [];
  for (let axis = 0; axis < 3; axis++) {
    for (const sign of [-1, 1]) {
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          const a = positions.length / 3;
          for (const [u, v] of [[0, 0], [1, 0], [1, 1], [0, 1]]) {
            const p = [sign, 2 * (i + u) / n - 1, 2 * (j + v) / n - 1];
            positions.push(...p.slice(axis), ...p.slice(0, axis));
          }
          if (sign > 0) indices.push(a, a+1, a+2, a, a+2, a+3);
          else indices.push(a, a+2, a+1, a, a+3, a+2);
        }
      }
    }
  }
  return packObstacleMeshBuffers(positions, indices);
}

function windingAtOrigin(tris) {
  const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
  const cross = ([x,y,z], [u,v,w]) => [y*w-z*v, z*u-x*w, x*v-y*u];
  let sum = 0;
  for (let i = 0; i < tris.length; i += 12) {
    const [a,b,c] = [0,4,8].map(k => tris.subarray(i+k, i+k+3));
    const [la,lb,lc] = [a,b,c].map(p => Math.hypot(...p));
    const den = la*lb*lc + dot(a,b)*lc + dot(b,c)*la + dot(c,a)*lb;
    sum += 2 * Math.atan2(dot(a, cross(b,c)), den);
  }
  return Math.abs(sum) / (4 * Math.PI);
}

test("SDF triangle soup preserves closed surfaces across full and partial batches", () => {
  for (const n of [1, 16, 24]) {
    const { bakeTris, numBakeTris, renderVertCount } = cube(n);
    assert.equal(numBakeTris, 12 * n * n);
    assert.equal(renderVertCount, numBakeTris * 3);
    assert.ok(Math.abs(windingAtOrigin(bakeTris) - 1) < 1e-6);
  }
});
