#!/usr/bin/env node
/**
 * Compare two or more runs of the same backend bit for bit.
 *
 *   node tools/compare_runs.mjs <results-dir> <results-dir> [...]
 *
 * Each directory is a results root as run_webgpu.mjs --out writes it
 * (<dir>/<backend>-<variant>/<scene>.tnpk). Every run is compared with the first:
 * for each variant and scene it prints how many output floats differ and, for the
 * trajectory, the largest vertex distance at each checkpoint frame. A run that is
 * bit-reproducible prints 0 everywhere.
 *
 * compare.mjs --rerun does the bit check for one pair of runs; this tool takes any
 * number of runs and says how large the differences are, which is what tells
 * schedule-dependent rounding (tiny at frame 1, growing) from a real defect.
 */
import { readFileSync, readdirSync, existsSync, statSync } from "node:fs";
import { join } from "node:path";
import { decodeTnpk } from "../lib/tnpk.mjs";

const KEYS = ["fwd.update", "fwd.log_scale", "fwd2.update", "fwd2.log_scale", "grad.grad", "traj.pos"];
const roots = process.argv.slice(2);
if (roots.length < 2) {
  console.error("usage: node tools/compare_runs.mjs <results-dir> <results-dir> [...]");
  process.exit(2);
}
const dirs = (root) => readdirSync(root).filter((d) => statSync(join(root, d)).isDirectory()).sort();
const scenes = (dir) => readdirSync(dir).filter((f) => f.endsWith(".tnpk")).map((f) => f.slice(0, -5)).sort();

function diffBits(a, b) {
  if (!a || !b || a.length !== b.length) return Infinity;
  const x = new Uint32Array(a.buffer, a.byteOffset, a.length), y = new Uint32Array(b.buffer, b.byteOffset, b.length);
  let n = 0;
  for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) n++;
  return n;
}

function maxDistPerCheckpoint(a, b, K) {
  const N = a.length / 3 / K;
  const out = [];
  for (let k = 0; k < K; k++) {
    let d2 = 0;
    for (let i = 0; i < N; i++) {
      const o = (k * N + i) * 3;
      const dx = a[o] - b[o], dy = a[o + 1] - b[o + 1], dz = a[o + 2] - b[o + 2];
      d2 = Math.max(d2, dx * dx + dy * dy + dz * dz);
    }
    out.push(Math.sqrt(d2) * 1000);
  }
  return out;
}

const fmt = (mm) => (mm === 0 ? "0" : mm < 0.001 ? mm.toExponential(1) : mm.toFixed(3));
let allSame = true;
console.log(`reference: ${roots[0]}`);
for (const variant of dirs(roots[0])) {
  for (const scene of scenes(join(roots[0], variant))) {
    const ref = decodeTnpk(readFileSync(join(roots[0], variant, `${scene}.tnpk`)));
    const checkpoints = ref.get("traj.checkpoints");
    for (const root of roots.slice(1)) {
      const path = join(root, variant, `${scene}.tnpk`);
      if (!existsSync(path)) { console.log(`${variant.padEnd(22)} ${scene.padEnd(16)} missing in ${root}`); allSame = false; continue; }
      const run = decodeTnpk(readFileSync(path));
      const diffs = KEYS.filter((k) => ref.has(k)).map((k) => [k, diffBits(ref.get(k), run.get(k))]);
      const total = diffs.reduce((n, [, d]) => n + d, 0);
      if (total !== 0) allSame = false;
      let traj = "";
      if (ref.has("traj.pos") && run.has("traj.pos") && diffs.find(([k]) => k === "traj.pos")[1] !== 0) {
        const mm = maxDistPerCheckpoint(ref.get("traj.pos"), run.get("traj.pos"), checkpoints.length);
        traj = "  max mm at frames " + [...checkpoints].map((f, i) => `${f}: ${fmt(mm[i])}`).join(", ");
      }
      const detail = diffs.filter(([, d]) => d !== 0).map(([k, d]) => `${k} ${d}`).join(", ");
      console.log(`${variant.padEnd(22)} ${scene.padEnd(16)} ${total === 0 ? "identical" : `differs (${detail})${traj}`}  [${root}]`);
    }
  }
}
console.log(allSame ? "\nALL RUNS BIT-IDENTICAL" : "\nRUNS DIFFER");
process.exit(allSame ? 0 : 1);
