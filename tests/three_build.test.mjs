import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const repo = resolve(dirname(fileURLToPath(import.meta.url)), "..");

test("Three.js bundles are identical for LF and CRLF source checkouts", () => {
  const root = mkdtempSync(join(tmpdir(), "tinynedo-three-build-"));
  try {
    for (const file of [
      "mesh.js", "uniforms.js", "step_sequence.js", "engine.js",
      "engine.d.ts", "step_sequence.d.ts", "LICENSE",
      "packages/three/build.mjs", "packages/three/package.json",
      "packages/three/src/index.js", "packages/three/src/index.d.ts",
      "weights/tiny_nedo_v3_w32.f16.bin", "shaders",
    ]) {
      cpSync(join(repo, file), join(root, file), { recursive: true });
    }
    const sources = [
      "mesh.js", "uniforms.js", "step_sequence.js", "engine.js",
      "engine.d.ts", "step_sequence.d.ts", "packages/three/src/index.js",
      "packages/three/src/index.d.ts",
      ...[
        "physics_grad", "tet_grad", "planar_dat", "normals", "tiny_nedo_v3_super",
        "tiny_nedo_v2", "tiny_nedo_v2_f16", "tiny_nedo_v2_f16_subgroups",
      ].map((name) => `shaders/${name}.wgsl`),
    ];
    const outputs = ["dist/index.js", "dist/index.d.ts", "src/embedded_assets.js"];
    let expected;
    for (const eol of ["\n", "\r\n"]) {
      for (const file of sources) {
        const path = join(root, file);
        writeFileSync(path, readFileSync(path, "utf8").replace(/\r?\n/g, eol));
      }
      execFileSync(process.execPath, [join(root, "packages/three/build.mjs")]);
      const actual = outputs.map((file) => readFileSync(join(root, "packages/three", file)));
      if (expected) assert.deepEqual(actual, expected);
      else expected = actual;
    }
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
