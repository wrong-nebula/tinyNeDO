#!/usr/bin/env node
/**
 * Gradient-range probe: how large are the per-vertex gradient terms the solver scatters?
 *
 *   node tools/grad_range.mjs [--scenes a,b] [--out dir]
 *
 * Runs every conformance scene through engine.js with instrumented copies of
 * physics_grad.wgsl and tet_grad.wgsl. Every scatter (elastic faces and hinges, tets,
 * VT and EE contact) also records into a probe buffer:
 *
 *   - the sum of |contribution| per vertex component (bounds every partial sum, in any order)
 *   - the largest single |contribution| per vertex component
 *   - the number of contributions per vertex
 *   - a histogram of the binary exponent of every non-zero contribution component
 *
 * and vertex_grad_sdf records its own per-vertex term. Right before the network reads the
 * gradient in every solver iteration, a snapshot kernel copies the finished gradient and the
 * probe values into a per-iteration slot, so every iteration of every frame is measured, not
 * just checkpoints.
 *
 * It answers: what range must a fixed-point accumulator hold, and what absolute precision
 * does it need relative to the gradient RMS the network normalises by (nedo_encode)?
 *
 * Output: a table on stdout and <out>/<scene>.json (default out/grad_range).
 * Measurement only: the probe changes no solver output.
 */
import { readFileSync, readdirSync, existsSync, mkdirSync, writeFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { create, globals } from "webgpu";
import { TinyNedoWebGPUSolver } from "../../engine.js";
import { encodeSubsteps } from "../../step_sequence.js";
import { decodeTnpk } from "../lib/tnpk.mjs";
import { capsulesAtFrame, pinTargetsAtFrame } from "../scenes.mjs";

Object.assign(globalThis, globals);

const here = dirname(fileURLToPath(import.meta.url));
const conf = join(here, "..");
const repo = join(conf, "..");
const packDir = join(conf, "out", "packs");

const args = { scenes: null, out: join(conf, "out", "grad_range") };
for (let i = 2; i < process.argv.length; i++) {
  const a = process.argv[i];
  if (a === "--scenes") args.scenes = process.argv[++i].split(",");
  else if (a === "--out") args.out = process.argv[++i];
  else throw new Error(`unknown argument ${a}`);
}

// ---- instrumentation -----------------------------------------------------------------------

/* Probe buffer layout (u32 words), N = vertex count:
 *   [0, 4N)        sum |contribution| per component, f32 bits (xyz; w unused)
 *   [4N, 8N)       max |contribution| per component, f32 bits
 *   [8N, 9N)       contribution count per vertex
 *   [9N, 13N)      vertex_grad_sdf's own term, f32 bits (xyz; w unused)
 *   [13N, 13N+16)  unused
 *   [13N+16, +256) histogram of the f32 exponent field of every non-zero |component|
 */
const probeWords = (N) => 13 * N + 16 + 256;

function probeFns(nExpr) {
  return `
fn probe_absadd(idx: u32, delta: f32) {
    var old_bits = atomicLoad(&gstat[idx]);
    loop {
        let new_bits = bitcast<u32>(bitcast<f32>(old_bits) + delta);
        let res = atomicCompareExchangeWeak(&gstat[idx], old_bits, new_bits);
        if (res.exchanged) { break; }
        old_bits = res.old_value;
    }
}
fn probe_contrib(v: u32, g: vec3<f32>) {
    let n = ${nExpr};
    let ag = abs(g);
    for (var c: u32 = 0u; c < 3u; c++) {
        if (ag[c] > 0.0) {
            probe_absadd(v * 4u + c, ag[c]);
            atomicMax(&gstat[4u * n + v * 4u + c], bitcast<u32>(ag[c]));
            atomicAdd(&gstat[13u * n + 16u + ((bitcast<u32>(ag[c]) >> 23u) & 0xffu)], 1u);
        }
    }
    atomicAdd(&gstat[8u * n + v], 1u);
}
`;
}

function instrumentPhysics(src) {
  const swap = (from, to) => {
    if (!src.includes(from)) throw new Error(`grad_range: physics_grad.wgsl changed, cannot find:\n${from}`);
    src = src.replace(from, to);
  };
  swap("fn add_grad_vec3(v_idx: u32, g: vec3<f32>) {",
    `@group(3) @binding(2) var<storage, read_write> gstat: array<atomic<u32>>;
${probeFns("sim.num_verts")}
fn probe_vertex(v: u32, g: vec3<f32>) {
    let n = sim.num_verts;
    for (var c: u32 = 0u; c < 4u; c++) {
        atomicStore(&gstat[v * 4u + c], 0u);
        atomicStore(&gstat[4u * n + v * 4u + c], 0u);
    }
    atomicStore(&gstat[8u * n + v], 0u);
    atomicStore(&gstat[9u * n + v * 4u + 0u], bitcast<u32>(g.x));
    atomicStore(&gstat[9u * n + v * 4u + 1u], bitcast<u32>(g.y));
    atomicStore(&gstat[9u * n + v * 4u + 2u], bitcast<u32>(g.z));
}
fn add_grad_vec3(v_idx: u32, g: vec3<f32>) {
    probe_contrib(v_idx, g);`);
  swap("    let base = i * 4u;\n    atomicStore(&grad_u32[base + 0u], bitcast<u32>(g.x));",
    "    probe_vertex(i, g);\n    let base = i * 4u;\n    atomicStore(&grad_u32[base + 0u], bitcast<u32>(g.x));");
  return { src };
}

function instrumentTet(src) {
  const from = "fn add_tet_grad(v_idx: u32, g: vec3<f32>) {";
  if (!src.includes(from)) throw new Error("grad_range: tet_grad.wgsl changed");
  return src.replace(from, `@group(1) @binding(0) var<storage, read_write> gstat: array<atomic<u32>>;
${probeFns("tp._p0")}
${from}
    probe_contrib(v_idx, g);`);
}

const SNAPSHOT_WGSL = `
struct P { n: u32, _a: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> grad: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> gstat: array<u32>;
@group(0) @binding(3) var<storage, read_write> snap: array<vec4<u32>>;
@compute @workgroup_size(64)
fn snapshot(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) { return; }
    let n = p.n;
    snap[i * 4u + 0u] = grad[i];
    snap[i * 4u + 1u] = vec4<u32>(gstat[i * 4u], gstat[i * 4u + 1u], gstat[i * 4u + 2u], gstat[8u * n + i]);
    snap[i * 4u + 2u] = vec4<u32>(gstat[4u * n + i * 4u], gstat[4u * n + i * 4u + 1u], gstat[4u * n + i * 4u + 2u], 0u);
    snap[i * 4u + 3u] = vec4<u32>(gstat[9u * n + i * 4u], gstat[9u * n + i * 4u + 1u], gstat[9u * n + i * 4u + 2u], 0u);
}`;

// ---- scene plumbing (mirrors run_webgpu.mjs) -----------------------------------------------

function meshFromPack(pack) {
  const g = (k) => pack.get(k);
  const mesh = {
    positions: g("m.positions"), restPos: g("m.rest_pos"), restExclR2: g("m.rest_excl_r2")[0],
    pinned: g("m.pinned"), faces: g("m.faces"), faceDmInv: g("m.face_dm_inv"), faceArea: g("m.face_area"),
    hinges: g("m.hinges"), hingeWeight: g("m.hinge_weight"), edges: g("m.edges"),
    csrRowPtr: g("m.csr_row_ptr"), csrNeighbors: g("m.csr_neighbors"),
    clusterId: g("m.cluster_id"), clusterInvSize: g("m.cluster_inv_size"),
    coarseRowPtr: g("m.coarse_row_ptr"), coarseNeighbors: g("m.coarse_neighbors"),
    superId: g("m.super_id"), superInvSize: g("m.super_inv_size"),
    superRowPtr: g("m.super_row_ptr"), superNeighbors: g("m.super_neighbors"),
  };
  mesh.numSupers = mesh.superInvSize.length;
  if (pack.has("m.tets")) { mesh.tets = g("m.tets"); mesh.tetDmInv = g("m.tet_dm_inv"); mesh.tetMat = g("m.tet_mat"); }
  return mesh;
}

function stepOpts(pack) {
  const f = (k) => pack.get(`p.${k}`);
  return {
    substeps: f("substeps")[0], iterations: f("iterations")[0], dt: f("dt")[0],
    gravity: f("gravity")[0], damping: f("damping")[0], mu: f("mu")[0], ka: f("ka")[0],
    warpScale: f("warp_scale")[0], weftScale: f("weft_scale")[0],
    wind: [...f("wind")], windDrag: f("wind_drag")[0], windLift: f("wind_lift")[0],
    floorY: f("floor_y")[0], contactRadius: f("contact_r")[0], contactStiffness: f("contact_k")[0],
    friction: f("friction")[0], queryRadius: f("query_radius")[0],
    spherePos: [...f("sphere")], sphereVel: [...f("sphere_vel"), f("sdf_k")[0]],
    enableEE: f("ee_enabled")[0] !== 0, usePinTargets: pack.has("t.pin_vel"),
    boxPos: [0, -10, 0, 0], boxHalf: [0.1, 0.1, 0.1], boxRot0: [1, 0, 0], boxRot1: [0, 1, 0], boxRot2: [0, 0, 1],
    boxVel: [0, 0, 0], pullTarget: [0, 0, 0], pullStiffness: 0.0, pullVertex: 0xffffffff, pinchRadius: 0.12,
  };
}

function applyScript(s, pack, frame) {
  const dt = pack.get("p.dt")[0];
  if (pack.has("p.capsules")) {
    const rows = capsulesAtFrame(pack.get("p.capsules"), frame, dt);
    const caps = [];
    for (let c = 0; c < rows.length; c += 12) {
      caps.push({ a: rows.subarray(c, c + 3), radius: rows[c + 3], b: rows.subarray(c + 4, c + 7), vel: rows.subarray(c + 8, c + 11) });
    }
    s.setCapsules(caps);
  }
  if (pack.has("t.pin_vel")) {
    s.setPinTargets(pinTargetsAtFrame(pack.get("m.rest_pos"), pack.get("m.pinned"), pack.get("t.pin_vel"), frame, dt));
  }
}

async function readU32(device, src, offset, bytes) {
  const dst = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(src, offset, dst, 0, bytes);
  device.queue.submit([enc.finish()]);
  await dst.mapAsync(GPUMapMode.READ);
  const out = new Uint32Array(dst.getMappedRange().slice(0));
  dst.unmap();
  dst.destroy();
  return out;
}

// ---- statistics ----------------------------------------------------------------------------

const f32 = new Float32Array(1), u32v = new Uint32Array(f32.buffer);
const bitsToF = (b) => { u32v[0] = b; return f32[0]; };

/** One snapshot (one solver iteration): per-vertex final gradient and probe values. */
function iterStats(snap, base, N, pinned) {
  let sq = 0, nFree = 0, peak = 0, l1Max = 0, contribMax = 0, countMax = 0, vtermMax = 0, scatterMax = 0;
  let l1MaxFree = 0;
  for (let i = 0; i < N; i++) {
    const o = base + i * 16;
    const free = pinned[i] <= 0.5;
    const cnt = snap[o + 7];
    countMax = Math.max(countMax, cnt);
    for (let c = 0; c < 3; c++) {
      const g = bitsToF(snap[o + c]);
      const l1 = bitsToF(snap[o + 4 + c]);
      const cm = bitsToF(snap[o + 8 + c]);
      const vt = bitsToF(snap[o + 12 + c]);
      l1Max = Math.max(l1Max, l1);
      contribMax = Math.max(contribMax, cm);
      vtermMax = Math.max(vtermMax, Math.abs(vt));
      if (free) {
        sq += g * g; nFree++;
        peak = Math.max(peak, Math.abs(g));
        l1MaxFree = Math.max(l1MaxFree, l1);
        scatterMax = Math.max(scatterMax, Math.abs(g - vt));
      }
    }
  }
  return { rms: Math.sqrt(sq / Math.max(nFree, 1)), peak, l1Max, l1MaxFree, contribMax, countMax, vtermMax, scatterMax };
}

function quantile(sorted, q) {
  if (!sorted.length) return NaN;
  return sorted[Math.min(sorted.length - 1, Math.floor(q * (sorted.length - 1)))];
}

// ---- main ----------------------------------------------------------------------------------

async function main() {
  if (!existsSync(packDir)) throw new Error("no scene packs: run `node pack_scenes.mjs` first");
  let ids = readdirSync(packDir).filter((f) => f.endsWith(".tnpk")).map((f) => f.slice(0, -5)).sort();
  if (args.scenes) ids = ids.filter((id) => args.scenes.includes(id));
  mkdirSync(args.out, { recursive: true });

  const gpu = create([]);
  const text = (p) => readFileSync(join(repo, p), "utf8");
  const phys = instrumentPhysics(text("shaders/physics_grad.wgsl"));
  const shaders = {
    physics: phys.src,
    tet: instrumentTet(text("shaders/tet_grad.wgsl")),
    nedo: text("shaders/tiny_nedo_v2.wgsl"),
    superV3: text("shaders/tiny_nedo_v3_super.wgsl"),
    dat: text("shaders/planar_dat.wgsl"),
  };
  const wbuf = readFileSync(join(repo, "weights", "tiny_nedo_v3_w32.f32.bin"));
  const weights = wbuf.buffer.slice(wbuf.byteOffset, wbuf.byteOffset + wbuf.byteLength);

  const summary = [];
  for (const id of ids) {
    const adapter = await gpu.requestAdapter();
    // The instrumented elastic kernel binds 9 storage buffers (the default limit is 8).
    const device = await adapter.requestDevice({
      requiredLimits: { maxStorageBuffersPerShaderStage: Math.min(adapter.limits.maxStorageBuffersPerShaderStage, 16) },
    });
    const errors = [];
    device.addEventListener("uncapturederror", (e) => errors.push(e.error?.message ?? String(e)));

    const pack = decodeTnpk(readFileSync(join(packDir, `${id}.tnpk`)));
    const mesh = meshFromPack(pack);
    const opts = stepOpts(pack);
    const N = mesh.positions.length / 4;
    const pinned = mesh.pinned;
    const iters = opts.substeps * opts.iterations;

    // The constructor's group-3 bind group for vertex_grad_sdf lacks the probe binding
    // (it is replaced below); that one validation error is expected, any other is not.
    device.pushErrorScope("validation");
    const s = new TinyNedoWebGPUSolver(device, mesh, weights, shaders, {});
    const ctorError = await device.popErrorScope();
    if (ctorError && !/did not match the expected number of entries/.test(ctorError.message)) throw new Error(ctorError.message);
    // This tool records the step itself (not through encodeStep), so it makes the EE structures.
    if (s.eeEnabled(opts)) { s.broadphase.ensureEE(); s.bindPairPasses(); }
    // tet_grad's uniform: (num_tets, N, 0, 0); the probe reads N from the second word.
    device.queue.writeBuffer(s.tetUniformBuf, 0, new Uint32Array([s.numTets, N, 0, 0]));

    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const gstat = device.createBuffer({ size: probeWords(N) * 4, usage: S });
    const slotBytes = Math.ceil((N * 64) / 256) * 256;
    const snapBuf = device.createBuffer({ size: slotBytes * iters, usage: S });
    const nBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(nBuf, 0, new Uint32Array([N, 0, 0, 0]));

    const bg = (pipe, group, entries) => device.createBindGroup({
      layout: pipe.getBindGroupLayout(group),
      entries: entries.map(([binding, buffer, offset, size]) => ({ binding, resource: { buffer, offset: offset ?? 0, size } })),
    });
    const b = s.bgs;
    b.vertexGrad[3] = bg(s.pVertexGrad, 3, [[0, s.capSetBuf], [2, gstat]]);
    b.elasticGrad[2] = bg(s.pElasticGrad, 2, []);
    b.elasticGrad[3] = bg(s.pElasticGrad, 3, [[2, gstat]]);
    b.tetElastic[1] = bg(s.pTetElastic, 1, [[0, gstat]]);
    b.vtContactGrad[3] = bg(s.pVtContactGrad, 3, [[2, gstat]]);
    if (b.eeContactGrad) b.eeContactGrad[3] = bg(s.pEeContactGrad, 3, [[2, gstat]]);

    const mSnap = device.createShaderModule({ code: SNAPSHOT_WGSL });
    const pSnap = device.createComputePipeline({ layout: "auto", compute: { module: mSnap, entryPoint: "snapshot" } });
    const snapBgs = [];
    for (let k = 0; k < iters; k++) {
      snapBgs.push([bg(pSnap, 0, [[0, nBuf], [1, s.gradBuf], [2, gstat], [3, snapBuf, k * slotBytes, N * 64]])]);
    }

    const per = [];
    const frames = pack.get("t.frames")[0];
    const t0 = performance.now();
    for (let frame = 1; frame <= frames; frame++) {
      applyScript(s, pack, frame);
      const { sim, dat } = s.packStepUniforms(opts);
      device.queue.writeBuffer(s.simUniformBuf, 0, sim);
      device.queue.writeBuffer(s.datUniformBuf, 0, dat);
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      // Snapshot right before the network reads the gradient (nedo_reduce): after every
      // scatter and, with the fixed-point accumulator, after grad_resolve.
      let slot = 0;
      const probePass = new Proxy(pass, {
        get(target, key) {
          if (key === "setPipeline") {
            return (p) => {
              if (p === s.pNedoReduce) {
                target.setPipeline(pSnap);
                target.setBindGroup(0, snapBgs[slot++][0]);
                target.dispatchWorkgroups(Math.ceil(N / 64));
              }
              target.setPipeline(p);
            };
          }
          const v = target[key];
          return typeof v === "function" ? v.bind(target) : v;
        },
      });
      encodeSubsteps(probePass, s.stepStages(), {
        verts: N, faces: s.numFaces, hinges: s.numHinges, edges: s.numEdges,
        tets: s.numTets, clusters: s.numClusters, supers: s.isV3 ? s.numSupers : 0,
        substeps: opts.substeps, iterations: opts.iterations,
        broadphaseEvery: 4, enableEE: s.eeEnabled(opts), indirect: s.indirectBuf,
        buckets: s.broadphase.tableSize, rebuildArgs: s.broadphase.rebuildArgs,
      });
      pass.end();
      device.queue.submit([enc.finish()]);
      const snap = await readU32(device, snapBuf, 0, slotBytes * iters);
      for (let k = 0; k < iters; k++) {
        per.push({ frame, substep: Math.floor(k / opts.iterations), iter: k % opts.iterations, ...iterStats(snap, (k * slotBytes) / 4, N, pinned) });
      }
    }
    const tail = await readU32(device, gstat, 13 * N * 4, (16 + 256) * 4);
    const hist = Array.from(tail.subarray(16));
    if (errors.length) throw new Error(`${id}: GPU errors:\n${errors.join("\n")}`);
    device.destroy();

    // Summaries. "free" = not pinned (the network only sees free vertices).
    const max = (k) => Math.max(...per.map((p) => p[k]));
    const rmsSorted = per.map((p) => p.rms).sort((a, b) => a - b);
    const minRms = per.reduce((m, p) => (p.rms < m.rms ? p : m), per[0]);
    const maxL1 = per.reduce((m, p) => (p.l1Max > m.l1Max ? p : m), per[0]);
    const nz = hist.map((n, e) => [e, n]).filter(([, n]) => n > 0);
    const expToV = (e) => 2 ** (e - 127);
    const total = hist.reduce((a, n) => a + n, 0);
    let cum = 0;
    const histQ = {};
    for (const [e, n] of nz) {
      cum += n;
      for (const q of [0.001, 0.01, 0.5, 0.99, 0.999]) if (histQ[q] === undefined && cum >= q * total) histQ[q] = expToV(e);
    }
    const r = {
      scene: id, verts: N, frames, iterationsMeasured: per.length, seconds: (performance.now() - t0) / 1000,
      maxAbsGrad: max("peak"), maxVertexTerm: max("vtermMax"), maxScatterSum: max("scatterMax"),
      maxL1: maxL1.l1Max, maxL1At: { frame: maxL1.frame, substep: maxL1.substep, iter: maxL1.iter },
      maxL1Free: max("l1MaxFree"), maxContrib: max("contribMax"), maxCount: max("countMax"),
      rms: { min: minRms.rms, minAt: { frame: minRms.frame, substep: minRms.substep, iter: minRms.iter },
        p01: quantile(rmsSorted, 0.01), median: quantile(rmsSorted, 0.5), max: rmsSorted[rmsSorted.length - 1] },
      contribExponent: { smallest: nz.length ? expToV(nz[0][0]) : 0, largest: nz.length ? expToV(nz[nz.length - 1][0]) : 0,
        p0_1: histQ[0.001], p1: histQ[0.01], median: histQ[0.5], p99: histQ[0.99], p99_9: histQ[0.999], total },
      perIteration: per,
    };
    writeFileSync(join(args.out, `${id}.json`), JSON.stringify(r, null, 1) + "\n");
    summary.push(r);
    console.log(`${id.padEnd(16)} N=${String(N).padStart(4)} max|g|=${r.maxAbsGrad.toExponential(2)} maxL1=${r.maxL1.toExponential(2)} ` +
      `(frame ${r.maxL1At.frame}) max|c|=${r.maxContrib.toExponential(2)} cnt<=${r.maxCount} rms[min ${r.rms.min.toExponential(2)} ` +
      `med ${r.rms.median.toExponential(2)} max ${r.rms.max.toExponential(2)}] ${r.seconds.toFixed(1)} s`);
  }
  writeFileSync(join(args.out, "summary.json"), JSON.stringify(summary.map(({ perIteration, ...rest }) => rest), null, 1) + "\n");
}

main().catch((e) => { console.error(e); process.exit(1); });
