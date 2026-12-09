#!/usr/bin/env node
/**
 * Penetration and layer crossings of the workloads (DETERMINISTIC_SCATTER.md, section 14).
 *
 *   node tools/penetration.mjs [--workloads stack27,stack48,tet16] [--frames 240] [--every 10]
 *                              [--variant f32|f16_subgroups] [--contact-k k] [--ppe n] [--out file.json]
 *
 * Runs each workload of workloads.mjs through engine.js (whichever tree this file is in; it
 * uses only the solver's public API) and, every k-th frame, reads the positions back and
 * counts on the CPU:
 *
 *   crossings  (edge, triangle) pairs that share no vertex where the edge passes through the
 *              triangle: orientation tests in double precision on the f32 positions (a touching
 *              or coplanar case does not count). Split three ways:
 *                between layers  edge and triangle in different layers (rest_pos.w): the layer
 *                                crossings of the stacks
 *                within a layer  same layer, and at least one contact pair that could push them
 *                                apart is outside the rest exclusion: a VT pair of either edge
 *                                end and the triangle, or an EE pair of the edge and one of the
 *                                triangle's edges (the solver's tests, on the rest positions)
 *                excluded        same layer, every one of those five pairs inside the rest
 *                                exclusion: no contact force can act on it, whatever the
 *                                broadphase finds (tight folds of one sheet, a tet surface
 *                                folding onto its neighbours)
 *   deep       (vertex, triangle) pairs the broadphase would consider (vertex not in the
 *              triangle, not excluded as rest-pose neighbours of one layer) that are closer than
 *              half the contact radius, and the smallest such distance.
 *
 * --contact-k overrides the contact stiffness (0 lets the layers pass through each other, which
 * checks that the counts see it).
 *
 * Output: one line per sampled frame and a summary per workload on stdout; with --out, JSON.
 * Measurement only.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { create, globals } from "webgpu";
import { TinyNedoWebGPUSolver } from "../../engine.js";
import { WORKLOADS } from "./workloads.mjs";

Object.assign(globalThis, globals);
const here = dirname(fileURLToPath(import.meta.url));
const repo = join(here, "..", "..");

const args = { workloads: ["stack27", "stack48", "tet16"], frames: 240, every: 10, variant: "f32", contactK: null, ppe: undefined, out: null };
for (let i = 2; i < process.argv.length; i++) {
  const a = process.argv[i];
  if (a === "--workloads") args.workloads = process.argv[++i].split(",");
  else if (a === "--frames") args.frames = Number(process.argv[++i]);
  else if (a === "--every") args.every = Number(process.argv[++i]);
  else if (a === "--variant") args.variant = process.argv[++i];
  else if (a === "--contact-k") args.contactK = Number(process.argv[++i]);
  else if (a === "--ppe") args.ppe = Number(process.argv[++i]);
  else if (a === "--out") args.out = process.argv[++i];
  else throw new Error(`unknown argument ${a}`);
}
const VARIANTS = {
  f32: { nedo: "tiny_nedo_v2.wgsl", weights: "tiny_nedo_v3_w32.f32.bin", hasF16: false, hasSubgroups: false },
  f16_subgroups: { nedo: "tiny_nedo_v2_f16_subgroups.wgsl", weights: "tiny_nedo_v3_w32.f16.bin", hasF16: true, hasSubgroups: true },
};
const text = (p) => readFileSync(join(repo, p), "utf8");

function pointTriDist2(p, a, b, c) {
  const sub = (x, y) => [x[0] - y[0], x[1] - y[1], x[2] - y[2]];
  const dot = (x, y) => x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
  const ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
  const d1 = dot(ab, ap), d2 = dot(ac, ap);
  const at = (u, v, w) => { const q = [0, 1, 2].map((k) => u * a[k] + v * b[k] + w * c[k]); const d = sub(p, q); return dot(d, d); };
  if (d1 <= 0 && d2 <= 0) return dot(ap, ap);
  const bp = sub(p, b), d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return dot(bp, bp);
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) { const t = d1 / (d1 - d3); return at(1 - t, t, 0); }
  const cp = sub(p, c), d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return dot(cp, cp);
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) { const t = d2 / (d2 - d6); return at(1 - t, 0, t); }
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { const t = (d4 - d3) / ((d4 - d3) + (d5 - d6)); return at(0, 1 - t, t); }
  const den = 1 / (va + vb + vc);
  const v = vb * den, w = vc * den;
  return at(1 - v - w, v, w);
}

/** Sign of the volume of (a, b, c, d). */
function orient(a, b, c, d) {
  const ax = a[0] - d[0], ay = a[1] - d[1], az = a[2] - d[2];
  const bx = b[0] - d[0], by = b[1] - d[1], bz = b[2] - d[2];
  const cx = c[0] - d[0], cy = c[1] - d[1], cz = c[2] - d[2];
  const v = ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx);
  return v > 0 ? 1 : v < 0 ? -1 : 0;
}

function segCrossesTri(p, q, a, b, c) {
  const s1 = orient(a, b, c, p), s2 = orient(a, b, c, q);
  if (s1 === 0 || s2 === 0 || s1 === s2) return false;
  const t1 = orient(p, q, a, b), t2 = orient(p, q, b, c), t3 = orient(p, q, c, a);
  return t1 !== 0 && t1 === t2 && t2 === t3;
}

function measure(pos, mesh, ctx) {
  const { faces, edges, restPos } = mesh;
  const F = faces.length / 4, E = edges.length / 2, N = pos.length / 4;
  const P = (v) => [pos[4 * v], pos[4 * v + 1], pos[4 * v + 2]];
  // Uniform grid over the triangles' boxes; cell = the mean triangle box size.
  let ext = 0;
  const box = new Float64Array(F * 6);
  for (let f = 0; f < F; f++) {
    for (let k = 0; k < 3; k++) {
      const xs = [0, 1, 2].map((c) => pos[4 * faces[4 * f + c] + k]);
      box[6 * f + k] = Math.min(...xs); box[6 * f + 3 + k] = Math.max(...xs);
      ext += box[6 * f + 3 + k] - box[6 * f + k];
    }
  }
  const cell = Math.max(ctx.halfContact, ext / (3 * Math.max(F, 1)));
  const OFF = 65536;
  const key = (x, y, z) => ((x + OFF) * 131072 + (y + OFF)) * 131072 + (z + OFF);
  const grid = new Map();
  for (let f = 0; f < F; f++) {
    const c0 = [0, 1, 2].map((k) => Math.floor(box[6 * f + k] / cell)), c1 = [0, 1, 2].map((k) => Math.floor(box[6 * f + 3 + k] / cell));
    for (let z = c0[2]; z <= c1[2]; z++) for (let y = c0[1]; y <= c1[1]; y++) for (let x = c0[0]; x <= c1[0]; x++) {
      const kk = key(x, y, z);
      let l = grid.get(kk);
      if (!l) grid.set(kk, (l = []));
      l.push(f);
    }
  }
  const near = (lo, hi, seen) => {
    const out = [];
    const c0 = lo.map((x) => Math.floor(x / cell)), c1 = hi.map((x) => Math.floor(x / cell));
    for (let z = c0[2]; z <= c1[2]; z++) for (let y = c0[1]; y <= c1[1]; y++) for (let x = c0[0]; x <= c1[0]; x++) {
      const l = grid.get(key(x, y, z));
      if (l) for (const f of l) if (!seen.has(f)) { seen.add(f); out.push(f); }
    }
    return out;
  };
  const layerOf = (v) => restPos[4 * v + 3];

  const R = (v, k) => restPos[4 * v + k];
  const rd2 = (x, y) => (x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2 + (x[2] - y[2]) ** 2;
  const rp = (v) => [R(v, 0), R(v, 1), R(v, 2)];
  const mid = (u, w) => [0, 1, 2].map((k) => 0.5 * (R(u, k) + R(w, k)));
  /** Every VT and EE pair between edge (u, w) and triangle (a, b, c) is inside the rest exclusion. */
  const excluded = (u, w, a, b, c) => {
    const rc = [0, 1, 2].map((k) => (R(a, k) + R(b, k) + R(c, k)) / 3);
    if (rd2(rp(u), rc) >= ctx.restExclR2 || rd2(rp(w), rc) >= ctx.restExclR2) return false;
    const m = mid(u, w);
    return [[a, b], [b, c], [c, a]].every(([x, y]) => rd2(m, mid(x, y)) < ctx.restExclR2);
  };

  let crossInter = 0, crossIntra = 0, crossExcl = 0;
  const crossVerts = new Set();
  for (let e = 0; e < E; e++) {
    const u = edges[2 * e], w = edges[2 * e + 1];
    const p = P(u), q = P(w);
    const lo = [0, 1, 2].map((k) => Math.min(p[k], q[k])), hi = [0, 1, 2].map((k) => Math.max(p[k], q[k]));
    for (const f of near(lo, hi, new Set())) {
      const a = faces[4 * f], b = faces[4 * f + 1], c = faces[4 * f + 2];
      if (u === a || u === b || u === c || w === a || w === b || w === c) continue;
      if (lo[0] > box[6 * f + 3] || hi[0] < box[6 * f] || lo[1] > box[6 * f + 4] || hi[1] < box[6 * f + 1]
        || lo[2] > box[6 * f + 5] || hi[2] < box[6 * f + 2]) continue;
      if (!segCrossesTri(p, q, P(a), P(b), P(c))) continue;
      if (Math.abs(layerOf(u) - layerOf(a)) >= 0.5) crossInter++;
      else if (excluded(u, w, a, b, c)) { crossExcl++; continue; }
      else crossIntra++;
      crossVerts.add(u); crossVerts.add(w);
    }
  }

  let deep = 0, minDist = Infinity;
  const h = ctx.halfContact, h2 = h * h;
  for (let v = 0; v < N; v++) {
    const p = P(v);
    for (const f of near(p.map((x) => x - h), p.map((x) => x + h), new Set())) {
      const a = faces[4 * f], b = faces[4 * f + 1], c = faces[4 * f + 2];
      if (v === a || v === b || v === c) continue;
      if (Math.abs(layerOf(v) - layerOf(a)) < 0.5) {
        let d2 = 0;
        for (let k = 0; k < 3; k++) {
          const rc = (restPos[4 * a + k] + restPos[4 * b + k] + restPos[4 * c + k]) / 3;
          d2 += (restPos[4 * v + k] - rc) ** 2;
        }
        if (d2 < ctx.restExclR2) continue;
      }
      const d = pointTriDist2(p, P(a), P(b), P(c));
      if (d < h2) { deep++; minDist = Math.min(minDist, Math.sqrt(d)); }
    }
  }
  return { crossInter, crossIntra, crossExcl, crossVerts: crossVerts.size, deep, minDist: Number.isFinite(minDist) ? minDist : null };
}

async function runOne(gpu, id) {
  const w = WORKLOADS[id];
  if (!w) throw new Error(`unknown workload ${id}`);
  const variant = VARIANTS[args.variant];
  const adapter = await gpu.requestAdapter();
  const device = await adapter.requestDevice({
    requiredFeatures: variant.hasF16 ? ["shader-f16", "subgroups"].filter((f) => adapter.features.has(f)) : [],
  });
  const errors = [];
  device.addEventListener("uncapturederror", (e) => errors.push(e.error?.message ?? String(e)));
  const mesh = w.build();
  const wbuf = readFileSync(join(repo, "weights", variant.weights));
  const weights = wbuf.buffer.slice(wbuf.byteOffset, wbuf.byteOffset + wbuf.byteLength);
  const shaders = {
    physics: text("shaders/physics_grad.wgsl"), tet: text("shaders/tet_grad.wgsl"), nedo: text(`shaders/${variant.nedo}`),
    superV3: text("shaders/tiny_nedo_v3_super.wgsl"), dat: text("shaders/planar_dat.wgsl"),
  };
  const s = new TinyNedoWebGPUSolver(device, mesh, weights, shaders, { hasF16: variant.hasF16, hasSubgroups: variant.hasSubgroups, pairsPerElement: args.ppe });
  const opts = args.contactK === null ? w.opts : { ...w.opts, contactStiffness: args.contactK };
  const ctx = { halfContact: 0.5 * opts.contactRadius, restExclR2: s.restExclR2 };
  const restPos = mesh.restPos ?? mesh.positions;
  const m = { faces: mesh.faces, edges: mesh.edges, restPos };
  const staging = device.createBuffer({ size: s.numVerts * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const samples = [];
  const t0 = performance.now();
  for (let frame = 1; frame <= args.frames; frame++) {
    const enc = device.createCommandEncoder();
    s.encodeStep(enc, opts);
    if (frame % args.every === 0) enc.copyBufferToBuffer(s.posCurrBuf, 0, staging, 0, s.numVerts * 16);
    device.queue.submit([enc.finish()]);
    if (frame % args.every !== 0) continue;
    await staging.mapAsync(GPUMapMode.READ);
    const pos = new Float32Array(staging.getMappedRange().slice(0));
    staging.unmap();
    let finite = true;
    for (let i = 0; i < pos.length; i++) if (!Number.isFinite(pos[i])) { finite = false; break; }
    const r = finite ? measure(pos, m, ctx) : { nonFinite: true };
    samples.push({ frame, ...r });
    console.log(`  ${id} frame ${String(frame).padStart(4)}: ` + (finite
      ? `crossings ${r.crossInter} between layers, ${r.crossIntra} within (${r.crossVerts} vertices), ${r.crossExcl} excluded; deep ${r.deep}, min ${r.minDist === null ? "-" : (r.minDist * 1000).toFixed(2) + " mm"}`
      : "NON-FINITE positions"));
  }
  await device.queue.onSubmittedWorkDone();
  const stats = s.readBroadphaseStats ? await s.readBroadphaseStats() : null;
  if (errors.length) throw new Error(`${id}: GPU errors:\n${errors.join("\n")}`);
  device.destroy();
  const ok = samples.filter((x) => !x.nonFinite);
  const sum = (k) => ok.reduce((n, x) => n + x[k], 0);
  const max = (k) => ok.reduce((n, x) => Math.max(n, x[k]), 0);
  const last = samples[samples.length - 1];
  const summary = {
    workload: id, variant: args.variant, frames: args.frames, every: args.every, seconds: (performance.now() - t0) / 1000,
    samples: samples.length, nonFinite: samples.length - ok.length,
    crossInterSum: sum("crossInter"), crossInterMax: max("crossInter"), crossInterLast: last.crossInter ?? null,
    crossIntraSum: sum("crossIntra"), crossIntraMax: max("crossIntra"), crossIntraLast: last.crossIntra ?? null,
    crossExclSum: sum("crossExcl"), crossExclMax: max("crossExcl"),
    samplesWithCrossings: ok.filter((x) => x.crossInter + x.crossIntra > 0).length, // excluded ones not counted
    deepSum: sum("deep"), deepMax: max("deep"),
    minDist: ok.reduce((n, x) => (x.minDist === null ? n : Math.min(n, x.minDist)), Infinity),
    broadphase: stats,
  };
  console.log(`${id}: crossings between layers sum ${summary.crossInterSum} max ${summary.crossInterMax} last ${summary.crossInterLast};`
    + ` within sum ${summary.crossIntraSum} max ${summary.crossIntraMax}; excluded sum ${summary.crossExclSum} max ${summary.crossExclMax}; samples with crossings ${summary.samplesWithCrossings}/${ok.length};`
    + ` deep sum ${summary.deepSum} max ${summary.deepMax}; min ${(summary.minDist * 1000).toFixed(2)} mm; ${summary.seconds.toFixed(1)} s`);
  return { summary, samples };
}

const gpu = create([]);
const results = [];
for (const id of args.workloads) results.push(await runOne(gpu, id));
if (args.out) writeFileSync(args.out, JSON.stringify(results, null, 1) + "\n");
