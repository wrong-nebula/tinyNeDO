import { test } from "node:test";
import assert from "node:assert/strict";
import { parseObj } from "../mesh_io.js";

const vertices = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n";

test("numeric OBJ comments do not add triangles or consume the next face", () => {
  const mesh = parseObj(vertices + "f 1 2 3 # group 4\r\nf 2 4 3 # 1 -2\r\n");
  assert.deepEqual([...mesh.indices], [0, 1, 2, 1, 3, 2]);
});

test("OBJ comments leave relative quad triangulation intact", () => {
  const mesh = parseObj(vertices + "f -4 -3 -1 -2 # 1/2/3");
  assert.deepEqual([...mesh.indices], [0, 1, 3, 0, 3, 2]);
});
