#!/usr/bin/env node
/**
 * GPU cost of one solver step, in total and per stage, for the order-independent scatter
 * study (DETERMINISTIC_SCATTER.md, section 4).
 *
 *   node tools/bench_scatter.mjs --workload sheet128 [--variant f16_subgroups] [--label name]
 *                                [--warmup n] [--frames n] [--profile-frames n] [--ppe n] [--out file.json]
 *
 * --ppe: the solver's pairsPerElement (initial pair buffer capacity per element). The dense
 * workloads need about 48; with the default of 16 their buffers overflow and drop pairs.
 *
 * Workloads (sizes in vertices):
 *   sheet33, sheet64, sheet128, sheet256   one 1 m sheet pinned along its top edge, gravity and
 *                                          wind, no colliders, EE off (1,089 to 65,536). Contact
 *                                          and query radius scale with the grid spacing (12 and
 *                                          36 mm at 33x33), so the query never reaches past the
 *                                          rest exclusion and the sheet has no contact pairs.
 *   stack27, stack48                       three stacked sheets (1.02 m and smaller, 15 mm apart)
 *                                          dropped onto a sphere and the floor, VT and EE on,
 *                                          like the demo's sphere3 scene (2,187 and 6,912)
 *   tet4, tet16                            Neo-Hookean tet cubes dropped onto the floor: tet4 is
 *                                          jelly_tet (125 v, 384 tets), tet16 has 4,913 v and
 *                                          24,576 tets
 *
 * Every step is 2 substeps x 8 iterations. Times are GPU timestamps (Dawn, with timestamp
 * quantization disabled), never wall time:
 *   step    the step as engine.js encodes it, one compute pass, timestamps at its start and
 *           end. Frames are submitted back to back so that the GPU never idles between them.
 *   stages  the same step with every dispatch in its own timestamped pass (encodeStep is run
 *           against a recording pass, then replayed), summed per stage name. Pass boundaries
 *           add a little time, so the stage sum is somewhat larger than `step`.
 * Stage names come from the solver's stepStages(), so this runs unchanged on trees with and
 * without the gradResolve stage. The last broadphase's VT and EE dispatch sizes (pairs / 64,
 * rounded up) are recorded per frame as a measure of the contact load.
 *
 * posHash is a hash (FNV-1a) of the vertex positions after the last frame. Every run of a
 * workload on one tree steps the same frames, so its runs agree on the hash exactly when the
 * solver is bit-reproducible on that workload.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { loadavg, cpus } from "node:os";
import { create, globals } from "webgpu";
import { TinyNedoWebGPUSolver } from "../../engine.js";
import { WORKLOADS } from "./workloads.mjs";

Object.assign(globalThis, globals);
const here = dirname(fileURLToPath(import.meta.url));
const repo = join(here, "..", "..");

function parseArgs(argv) {
  const a = { workload: null, variant: "f16_subgroups", label: "", warmup: null, frames: null, profileFrames: 3, out: null };
  for (let i = 2; i < argv.length; i++) {
    const k = argv[i];
    if (k === "--workload") a.workload = argv[++i];
    else if (k === "--variant") a.variant = argv[++i];
    else if (k === "--label") a.label = argv[++i];
    else if (k === "--warmup") a.warmup = Number(argv[++i]);
    else if (k === "--frames") a.frames = Number(argv[++i]);
    else if (k === "--ppe") a.ppe = Number(argv[++i]);
    else if (k === "--profile-frames") a.profileFrames = Number(argv[++i]);
    else if (k === "--out") a.out = argv[++i];
    else throw new Error(`unknown argument ${k}`);
  }
  if (!a.workload) throw new Error("--workload is required");
  return a;
}

const VARIANTS = {
  f32: { needs: [], hasF16: false, hasSubgroups: false, nedo: "tiny_nedo_v2.wgsl", weights: "tiny_nedo_v3_w32.f32.bin" },
  f16: { needs: ["shader-f16"], hasF16: true, hasSubgroups: false, nedo: "tiny_nedo_v2_f16.wgsl", weights: "tiny_nedo_v3_w32.f16.bin" },
  f16_subgroups: {
    needs: ["shader-f16", "subgroups"], hasF16: true, hasSubgroups: true,
    nedo: "tiny_nedo_v2_f16_subgroups.wgsl", weights: "tiny_nedo_v3_w32.f16.bin",
  },
};

const text = (p) => readFileSync(join(repo, p), "utf8");

/** A command encoder stand-in whose compute pass records dispatches instead of encoding them. */
function recorder() {
  const ops = [];
  const bound = [];
  let pipeline = null;
  const pass = {
    setPipeline(p) { pipeline = p; },
    setBindGroup(g, bg) { bound[g] = bg; },
    dispatchWorkgroups(x) { ops.push({ pipeline, groups: bound.slice(), x }); },
    dispatchWorkgroupsIndirect(buf, off) { ops.push({ pipeline, groups: bound.slice(), indirect: [buf, off] }); },
    end() {},
  };
  return { ops, encoder: { beginComputePass: () => pass } };
}

async function readBack(device, src, bytes) {
  const rb = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(src, 0, rb, 0, bytes);
  device.queue.submit([enc.finish()]);
  await rb.mapAsync(GPUMapMode.READ);
  const out = rb.getMappedRange().slice(0);
  rb.destroy();
  return out;
}

const median = (xs) => { const s = [...xs].sort((a, b) => a - b); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

async function main() {
  const args = parseArgs(process.argv);
  const w = WORKLOADS[args.workload];
  if (!w) throw new Error(`unknown workload ${args.workload} (one of ${Object.keys(WORKLOADS).join(", ")})`);
  const variant = VARIANTS[args.variant];
  if (!variant) throw new Error(`unknown variant ${args.variant}`);
  const warmup = args.warmup ?? w.warmup, frames = args.frames ?? w.frames;
  const load0 = loadavg();

  const gpu = create(["disable-dawn-features=timestamp_quantization"]);
  const adapter = await gpu.requestAdapter();
  const device = await adapter.requestDevice({ requiredFeatures: [...variant.needs, "timestamp-query"] });
  const errors = [];
  device.addEventListener("uncapturederror", (e) => errors.push(e.error?.message ?? String(e)));

  const tBuild = performance.now();
  const mesh = w.build();
  const buildMs = performance.now() - tBuild;
  const wbuf = readFileSync(join(repo, "weights", variant.weights));
  const weights = wbuf.buffer.slice(wbuf.byteOffset, wbuf.byteOffset + wbuf.byteLength);
  const shaders = {
    physics: text("shaders/physics_grad.wgsl"), tet: text("shaders/tet_grad.wgsl"),
    nedo: text(`shaders/${variant.nedo}`), superV3: text("shaders/tiny_nedo_v3_super.wgsl"),
    dat: text("shaders/planar_dat.wgsl"),
  };
  const s = new TinyNedoWebGPUSolver(device, mesh, weights, shaders, { hasF16: variant.hasF16, hasSubgroups: variant.hasSubgroups, pairsPerElement: args.ppe });
  const opts = w.opts;

  const step = (enc) => s.encodeStep(enc, opts);
  for (let f = 0; f < warmup; f++) {
    const enc = device.createCommandEncoder();
    step(enc);
    device.queue.submit([enc.finish()]);
  }
  await device.queue.onSubmittedWorkDone();

  // Stage name of every pipeline the step uses (after the warm-up, which made the EE stages);
  // a pipeline that several stages share (the broadphase's prefix sums) is told apart by its
  // first bind group.
  const stagesOf = new Map();
  for (const [name, [p, bgs]] of Object.entries(s.stepStages())) {
    if (!stagesOf.has(p)) stagesOf.set(p, []);
    stagesOf.get(p).push([bgs?.[0], name]);
  }
  const stageName = (op) => {
    const c = stagesOf.get(op.pipeline);
    if (!c) return "hook";
    if (c.length === 1) return c[0][1];
    return (c.find(([bg]) => bg === op.groups[0]) ?? [null, c.map(([, n]) => n).join("|")])[1];
  };

  // Step mode: back-to-back frames, two timestamps and the indirect args per frame.
  const qs = device.createQuerySet({ type: "timestamp", count: 2 * frames });
  const qBuf = device.createBuffer({ size: 16 * frames, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const indBuf = device.createBuffer({ size: 32 * frames, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
  for (let f = 0; f < frames; f++) {
    const enc = device.createCommandEncoder();
    const timed = {
      beginComputePass: (desc = {}) => enc.beginComputePass({
        ...desc, timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2 * f, endOfPassWriteIndex: 2 * f + 1 },
      }),
    };
    step(timed);
    enc.copyBufferToBuffer(s.indirectBuf, 0, indBuf, 32 * f, 32);
    device.queue.submit([enc.finish()]);
  }
  {
    const enc = device.createCommandEncoder();
    enc.resolveQuerySet(qs, 0, 2 * frames, qBuf, 0);
    device.queue.submit([enc.finish()]);
  }
  const ts = new BigUint64Array(await readBack(device, qBuf, 16 * frames));
  const ind = new Uint32Array(await readBack(device, indBuf, 32 * frames));
  const stepMs = [], vtWg = [], eeWg = [];
  for (let f = 0; f < frames; f++) {
    stepMs.push(Number(ts[2 * f + 1] - ts[2 * f]) / 1e6);
    vtWg.push(ind[f * 8 + 0]);
    eeWg.push(ind[f * 8 + 4]);
  }

  // Stage mode: record the step, replay every dispatch in its own timestamped pass.
  const stageMs = {};
  let opsPerStep = 0;
  for (let f = 0; f < args.profileFrames; f++) {
    const rec = recorder();
    step(rec.encoder); // also writes this frame's uniforms, as encodeStep does
    const ops = rec.ops;
    opsPerStep = ops.length;
    if (2 * ops.length > 4096) throw new Error(`${ops.length} dispatches per step: more than one query set needed`);
    const pq = device.createQuerySet({ type: "timestamp", count: 2 * ops.length });
    const pBuf = device.createBuffer({ size: 16 * ops.length, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const enc = device.createCommandEncoder();
    ops.forEach((op, i) => {
      const pass = enc.beginComputePass({ timestampWrites: { querySet: pq, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } });
      pass.setPipeline(op.pipeline);
      op.groups.forEach((bg, g) => { if (bg) pass.setBindGroup(g, bg); });
      if (op.indirect) pass.dispatchWorkgroupsIndirect(op.indirect[0], op.indirect[1]);
      else pass.dispatchWorkgroups(op.x);
      pass.end();
    });
    enc.resolveQuerySet(pq, 0, 2 * ops.length, pBuf, 0);
    device.queue.submit([enc.finish()]);
    const t = new BigUint64Array(await readBack(device, pBuf, 16 * ops.length));
    const sums = {};
    ops.forEach((op, i) => {
      const name = stageName(op);
      sums[name] = (sums[name] ?? 0) + Number(t[2 * i + 1] - t[2 * i]) / 1e6;
    });
    for (const [k, v] of Object.entries(sums)) (stageMs[k] ??= []).push(v);
    pq.destroy(); pBuf.destroy();
  }
  await device.queue.onSubmittedWorkDone();
  const pos = new Uint8Array(await readBack(device, s.posCurrBuf, s.numVerts * 16));
  let h = 0x811c9dc5;
  for (let i = 0; i < pos.length; i++) h = Math.imul(h ^ pos[i], 0x01000193);
  const posHash = (h >>> 0).toString(16).padStart(8, "0");
  // Pair totals, overflows and buffer sizes, where the solver reports them (broadphase.js).
  const bpStats = s.readBroadphaseStats ? await s.readBroadphaseStats() : null;

  const result = {
    workload: args.workload, label: args.label, variant: args.variant,
    device: `${adapter.info.vendor} ${adapter.info.description || adapter.info.device}`.trim(),
    verts: s.numVerts, faces: s.numFaces, hinges: s.numHinges, edges: s.numEdges, tets: s.numTets,
    warmup, frames, profileFrames: args.profileFrames, opsPerStep, meshBuildMs: Math.round(buildMs),
    stepMs, vtWg, eeWg, stageMs, posHash, bpStats,
    loadavg: { start: load0, end: loadavg() }, cpus: cpus().length,
    gpuErrors: errors,
  };
  const line = `${args.label.padEnd(6)} ${args.workload.padEnd(9)} N=${s.numVerts} step median ${median(stepMs).toFixed(3)} ms`
    + `  scatter ${["elasticGrad", "tetElastic", "vtContactGrad", "eeContactGrad"].map((k) => stageMs[k] ? median(stageMs[k]).toFixed(3) : "-").join("/")}`
    + `  resolve ${stageMs.gradResolve ? median(stageMs.gradResolve).toFixed(3) : "-"}`
    + `  vt/ee wg ${median(vtWg)}/${median(eeWg)}  pos ${posHash}  load ${load0[0].toFixed(0)}`
    + (errors.length ? `  GPU-ERROR ${errors[0].split("\n")[0]}` : "");
  console.log(line);
  if (args.out) writeFileSync(args.out, JSON.stringify(result));
  device.destroy();
  process.exit(errors.length ? 1 : 0);
}

main().catch((e) => { console.error(e); process.exit(1); });
