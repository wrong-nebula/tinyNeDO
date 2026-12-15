import { test } from "node:test";
import assert from "node:assert/strict";
import { parseGlb, packObstacleMeshBuffers } from "../mesh_io.js";

// A unit square and an optional index stream, embedded in a GLB without fixtures.
function glb(primitives, indices = []) {
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0]);
  const bin = Buffer.concat([Buffer.from(positions.buffer), Buffer.from(indices)]);
  const doc = {
    asset: { version: "2.0" },
    buffers: [{ byteLength: bin.length }],
    bufferViews: [{ buffer: 0, byteLength: positions.byteLength }],
    accessors: [{ bufferView: 0, componentType: 5126, count: 4, type: "VEC3",
      min: [0, 0, 0], max: [1, 1, 0] }],
    meshes: [{ primitives: primitives.map(p => ({ attributes: { POSITION: 0 }, ...p })) }],
  };
  if (indices.length) {
    doc.bufferViews.push({ buffer: 0, byteOffset: positions.byteLength, byteLength: indices.length });
    doc.accessors.push({ bufferView: 1, componentType: 5121, count: indices.length, type: "SCALAR" });
  }
  const json = Buffer.from(JSON.stringify(doc));
  const chunk = (type, data, pad) => {
    const bytes = Buffer.alloc(8 + Math.ceil(data.length / 4) * 4, pad);
    bytes.writeUInt32LE(bytes.length - 8);
    bytes.writeUInt32LE(type, 4);
    data.copy(bytes, 8);
    return bytes;
  };
  const file = Buffer.concat([Buffer.alloc(12), chunk(0x4e4f534a, json, 32), chunk(0x004e4942, bin, 0)]);
  file.write("glTF");
  file.writeUInt32LE(2, 4);
  file.writeUInt32LE(file.length, 8);
  return file.buffer.slice(file.byteOffset, file.byteOffset + file.length);
}

test("non-indexed GLB strip bakes both triangles with consistent winding", () => {
  const { positions, indices } = parseGlb(glb([{ mode: 5 }]));
  const obstacle = packObstacleMeshBuffers(positions, indices);
  assert.equal(obstacle.numBakeTris, 2);
  assert.equal(obstacle.renderVerts[5], 1);
  assert.equal(obstacle.renderVerts[23], 1);
});

test("indexed fans restart at each primitive and ignore line geometry", () => {
  const mesh = parseGlb(glb([{ mode: 1 }, { mode: 6, indices: 1 }, { mode: 6, indices: 1 }], [0, 1, 3, 2]));
  assert.equal(mesh.positions.length, 24);
  assert.deepEqual([...mesh.indices], [0, 1, 3, 0, 3, 2, 4, 5, 7, 4, 7, 6]);
});

test("strip connectors do not create degenerate faces or reset winding", () => {
  const mesh = parseGlb(glb([{ mode: 5, indices: 1 }], [0, 1, 2, 2, 1, 3]));
  assert.deepEqual([...mesh.indices], [0, 1, 2, 1, 2, 3]);
});

test("omitted mode still means independent triangles", () => {
  const mesh = parseGlb(glb([{ indices: 1 }], [0, 1, 2, 2, 1, 3]));
  assert.deepEqual([...mesh.indices], [0, 1, 2, 2, 1, 3]);
});

test("point-only GLB cannot supply a triangle mesh", () => {
  assert.throws(() => parseGlb(glb([{ mode: 0 }])), /no triangles/i);
});

test("incomplete triangle lists cannot borrow vertices from the next primitive", () => {
  assert.throws(() => parseGlb(glb([{ mode: 4 }, { mode: 5 }])), /incomplete face/i);
});
