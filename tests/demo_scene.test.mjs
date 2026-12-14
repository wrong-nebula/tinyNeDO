// Checks the demo scene builder (demo.js): buildScene() must return the hinge,
// hinge-weight and edge arrays it collected, not zero-filled arrays of the same length.
// Run with `node --test "tests/*.test.mjs"`.
import { test } from "node:test";
import assert from "node:assert/strict";
import { buildScene } from "../demo.js";

test("buildScene('curtain') returns in-range, non-degenerate edges and positive hinge weights", () => {
  const scene = buildScene("curtain");
  assert.ok(scene.H > 0, "curtain scene has no hinges");
  assert.ok(scene.E > 0, "curtain scene has no edges");
  assert.equal(scene.hinges.length, scene.H * 4);
  assert.equal(scene.hingeWeight.length, scene.H);
  assert.equal(scene.edges.length, scene.E * 2);

  for (const index of scene.hinges) {
    assert.ok(index < scene.N, `hinge index ${index} out of range (N=${scene.N})`);
  }
  assert.ok(scene.hinges.some((index) => index > 0), "hinge indices are all zero");
  for (const weight of scene.hingeWeight) {
    assert.ok(weight > 0, `hinge weight ${weight} is not positive`);
  }
  for (let e = 0; e < scene.E; e++) {
    const u = scene.edges[e * 2];
    const v = scene.edges[e * 2 + 1];
    assert.ok(u < scene.N && v < scene.N, `edge ${e} (${u}, ${v}) out of range (N=${scene.N})`);
    assert.notEqual(u, v, `edge ${e} is degenerate (${u}, ${v})`);
  }
});
