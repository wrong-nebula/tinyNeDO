#!/usr/bin/env node
/**
 * WebGPU conformance runner.
 *
 * Drives the real `engine.js` and the real WGSL shaders through Dawn's Node
 * bindings. On a machine without a GPU this runs on Mesa lavapipe (software
 * Vulkan), which is what CI uses.
 *
 *   node run_webgpu.mjs [--variants f32,f32_w16,f16,f16_subgroups] [--scenes a,b] [--out dir] [--tag name]
 *
 * Output: <out>/webgpu-<variant>[-<tag>]/<scene>.tnpk (default <out> is out/results)
 *
 * `f32` and `f32_w16` are the two reference variants the goldens are recorded from.
 * Both run the FP32 shader; `f32_w16` feeds it the FP16 weight file widened to FP32,
 * so that variants which load FP16 weights are compared against a reference that
 * computed with the same weight values (see "Two goldens" in README.md).
 *
 * The two kernel tests reach into the solver's pipelines and bind groups (there
 * is no public forward-only / gradient-only entry point in engine.js yet). If
 * those member names change, this file is the only place to update.
 */
import { readFileSync, readdirSync, existsSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { create, globals } from "webgpu";
import { TinyNedoWebGPUSolver } from "../engine.js";
import { decodeTnpk, writeTnpk, textRecord, fnv1a64Words } from "./lib/tnpk.mjs";
import { capsulesAtFrame, pinTargetsAtFrame } from "./scenes.mjs";
import { checkSubgroupReduction } from "./subgroup_reduction.mjs";

Object.assign(globalThis, globals);

const here = dirname(fileURLToPath(import.meta.url));
const repo = join(here, "..");
const packDir = join(here, "out", "packs");

function parseArgs(argv) {
  const args = { variants: ["f32", "f32_w16", "f16", "f16_subgroups"], scenes: null, tag: "", out: join(here, "out", "results") };
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === "--variants") args.variants = argv[++i].split(",");
    else if (argv[i] === "--scenes") args.scenes = argv[++i].split(",");
    else if (argv[i] === "--tag") args.tag = argv[++i];
    else if (argv[i] === "--out") args.out = argv[++i];
    else throw new Error(`unknown argument ${argv[i]}`);
  }
  return args;
}

const VARIANTS = {
  // `precision` is the precision of the weight values the variant computes with; it selects the golden.
  f32: { needs: [], hasF16: false, hasSubgroups: false, nedo: "tiny_nedo_v2.wgsl", weights: "tiny_nedo_v3_w32.f32.bin", precision: "f32" },
  f32_w16: {
    needs: [], hasF16: false, hasSubgroups: false, nedo: "tiny_nedo_v2.wgsl",
    weights: "tiny_nedo_v3_w32.f16.bin", widen: true, precision: "f16",
  },
  f16: {
    needs: ["shader-f16"], hasF16: true, hasSubgroups: false, nedo: "tiny_nedo_v2_f16.wgsl",
    weights: "tiny_nedo_v3_w32.f16.bin", precision: "f16",
  },
  f16_subgroups: {
    needs: ["shader-f16", "subgroups"], hasF16: true, hasSubgroups: true,
    nedo: "tiny_nedo_v2_f16_subgroups.wgsl", weights: "tiny_nedo_v3_w32.f16.bin", precision: "f16",
  },
};

/** IEEE 754 binary16 -> number (exact). */
function halfToFloat(h) {
  const sign = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return sign * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : sign * Infinity;
  return sign * 2 ** (e - 15) * (1 + f / 1024);
}

function loadWeights(variant) {
  const wbuf = readFileSync(join(repo, "weights", variant.weights));
  const bytes = wbuf.buffer.slice(wbuf.byteOffset, wbuf.byteOffset + wbuf.byteLength);
  if (!variant.widen) return bytes;
  const half = new Uint16Array(bytes);
  const wide = new Float32Array(half.length);
  for (let i = 0; i < half.length; i++) wide[i] = halfToFloat(half[i]);
  return wide.buffer;
}

const text = (p) => readFileSync(join(repo, p), "utf8");
function loadShaders(variant) {
  return {
    physics: text("shaders/physics_grad.wgsl"),
    tet: text("shaders/tet_grad.wgsl"),
    nedo: text(`shaders/${variant.nedo}`),
    superV3: text("shaders/tiny_nedo_v3_super.wgsl"),
    dat: text("shaders/planar_dat.wgsl"),
  };
}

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
  if (pack.has("m.tets")) {
    mesh.tets = g("m.tets"); mesh.tetDmInv = g("m.tet_dm_inv"); mesh.tetMat = g("m.tet_mat");
  }
  return mesh;
}

/** Every step parameter is passed explicitly: engine.js defaults must not matter here. */
function stepOpts(pack) {
  const f = (k) => pack.get(`p.${k}`);
  const sdfK = f("sdf_k")[0];
  return {
    substeps: f("substeps")[0], iterations: f("iterations")[0], dt: f("dt")[0],
    gravity: f("gravity")[0], damping: f("damping")[0], mu: f("mu")[0], ka: f("ka")[0],
    warpScale: f("warp_scale")[0], weftScale: f("weft_scale")[0],
    wind: [...f("wind")], windDrag: f("wind_drag")[0], windLift: f("wind_lift")[0],
    floorY: f("floor_y")[0], contactRadius: f("contact_r")[0], contactStiffness: f("contact_k")[0],
    friction: f("friction")[0], queryRadius: f("query_radius")[0],
    spherePos: [...f("sphere")], sphereVel: [...f("sphere_vel"), sdfK],
    enableEE: f("ee_enabled")[0] !== 0, usePinTargets: pack.has("t.pin_vel"),
    boxPos: [0, -10, 0, 0], boxHalf: [0.1, 0.1, 0.1], boxRot0: [1, 0, 0], boxRot1: [0, 1, 0], boxRot2: [0, 0, 1],
    boxVel: [0, 0, 0], pullTarget: [0, 0, 0], pullStiffness: 0.0, pullVertex: 0xffffffff, pinchRadius: 0.12,
  };
}

async function readBuffer(device, src, floatCount) {
  const size = floatCount * 4;
  const dst = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(src, 0, dst, 0, size);
  device.queue.submit([enc.finish()]);
  await dst.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(dst.getMappedRange().slice(0));
  dst.unmap();
  dst.destroy();
  return out;
}

const write = (device, buf, arr) => device.queue.writeBuffer(buf, 0, arr.buffer, arr.byteOffset, arr.byteLength);

/** Scripted colliders and pin targets for one frame (1-based); see scenes.mjs for the motion rules. */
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

function computePass(device, body) {
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  const run = (pipe, bgs, n) => {
    pass.setPipeline(pipe);
    for (let g = 0; g < bgs.length; g++) pass.setBindGroup(g, bgs[g]);
    pass.dispatchWorkgroups(n);
  };
  body(run);
  pass.end();
  device.queue.submit([enc.finish()]);
}

/** One neural V-cycle forward pass from fixed inputs (mirrors encodeStep's network section). */
async function kernelForward(device, s, pack, set) {
  const N = s.numVerts;
  const ls = pack.get(`${set}.log_scale_in`);
  write(device, s.gradBuf, pack.get(`${set}.grad_in`));
  write(device, s.lastGradBuf, pack.get(`${set}.last_grad`));
  write(device, s.lastUpdateBuf, pack.get(`${set}.last_update`));
  write(device, s.logScaleBuf, new Float32Array([ls[0], ls[1], ls[2], 0, 0, 0, 0, 0]));
  const wgV = Math.ceil(N / 64), wgC = Math.ceil(s.numClusters / 64);
  computePass(device, (run) => {
    run(s.pNedoReduce, s.bgs.nedoReduce, wgV);
    run(s.pNedoEncode, s.bgs.nedoEncode, wgV);
    run(s.pNedoRestrict, s.bgs.nedoRestrict, wgV);
    run(s.pNedoCoarse1, s.bgs.nedoCoarse1, wgC);
    if (s.isV3 && s.numSupers > 0) {
      run(s.pSuperClear, s.bgs.superClear, Math.ceil((s.numSupers * 32) / 64));
      run(s.pSuperRestrict, s.bgs.superRestrict, wgC);
      run(s.pSuperHop1, s.bgs.superHop1, Math.ceil(s.numSupers / 64));
      run(s.pSuperHop2, s.bgs.superHop2, Math.ceil(s.numSupers / 64));
      run(s.pSuperProlong, s.bgs.superProlong, wgC);
    }
    run(s.pNedoCoarse2, s.bgs.nedoCoarse2, wgC);
    run(s.pNedoProlong, s.bgs.nedoProlong, wgV);
    run(s.pNedoUpdate, s.bgs.nedoUpdate, wgV);
    run(s.pNedoFinish, s.bgs.nedoFinish, wgV);
  });
  const update = await readBuffer(device, s.updateOutBuf, N * 4);
  const logScale = (await readBuffer(device, s.logScaleBuf, 8)).slice(4, 7);
  return { update, logScale };
}

/** Physics gradient at a perturbed state with candidate = inertial = positions (no inertia term). */
async function kernelGrad(device, s, pack, opts) {
  const N = s.numVerts;
  applyScript(s, pack, 1);
  // encodeStep uploads the uniforms as a side effect; the encoder itself is discarded.
  s.encodeStep(device.createCommandEncoder(), opts);
  const pos = pack.get("k.pos_perturbed");
  write(device, s.posCurrBuf, pos);
  write(device, s.candidateBuf, pos);
  write(device, s.inertialBuf, pos);
  computePass(device, (run) => {
    run(s.pVertexGrad, s.bgs.vertexGrad, Math.ceil(N / 64));
    if (s.numFaces > 0 || s.numHinges > 0) {
      run(s.pElasticGrad, s.bgs.elasticGrad, Math.ceil(Math.max(s.numFaces, s.numHinges, 1) / 64));
    }
    if (s.numTets > 0) run(s.pTetElastic, s.bgs.tetElastic, Math.ceil(s.numTets / 64));
    run(s.pGradResolve, s.bgs.gradResolve, Math.ceil(N / 64));
  });
  return readBuffer(device, s.gradBuf, N * 4);
}

async function trajectory(device, s, pack, opts) {
  const N = s.numVerts;
  const frames = pack.get("t.frames")[0];
  const checkpoints = pack.get("t.checkpoints");
  const out = new Float32Array(checkpoints.length * N * 3);
  let c = 0;
  for (let frame = 1; frame <= frames; frame++) {
    applyScript(s, pack, frame);
    const enc = device.createCommandEncoder();
    s.encodeStep(enc, opts);
    device.queue.submit([enc.finish()]);
    if (c < checkpoints.length && checkpoints[c] === frame) {
      const p = await readBuffer(device, s.posCurrBuf, N * 4);
      for (let i = 0; i < N; i++) {
        out[(c * N + i) * 3 + 0] = p[i * 4 + 0];
        out[(c * N + i) * 3 + 1] = p[i * 4 + 1];
        out[(c * N + i) * 3 + 2] = p[i * 4 + 2];
      }
      c++;
    } else if (frame % 8 === 0) {
      await device.queue.onSubmittedWorkDone();
    }
  }
  return out;
}

async function main() {
  const args = parseArgs(process.argv);
  if (!existsSync(packDir)) throw new Error("no scene packs: run `node pack_scenes.mjs` first");
  let sceneIds = readdirSync(packDir).filter((f) => f.endsWith(".tnpk")).map((f) => f.slice(0, -5)).sort();
  if (args.scenes) sceneIds = sceneIds.filter((id) => args.scenes.includes(id));

  const gpu = create([]);
  let failed = false;
  let announced = false;
  for (const vName of args.variants) {
    const variant = VARIANTS[vName];
    if (!variant) throw new Error(`unknown variant ${vName}`);
    // Dawn adapters are single-use: request a fresh one for every device.
    const adapter = await gpu.requestAdapter();
    if (!adapter) throw new Error("no WebGPU adapter (on Linux CI install mesa-vulkan-drivers for lavapipe)");
    const deviceName = `${adapter.info.vendor} ${adapter.info.description || adapter.info.device}`.trim();
    if (!announced) { console.log(`WebGPU adapter: ${deviceName}`); announced = true; }
    const missing = variant.needs.filter((f) => !adapter.features.has(f));
    if (missing.length) {
      console.log(`[SKIP] webgpu-${vName}: adapter lacks ${missing.join(", ")}`);
      continue;
    }
    const device = await adapter.requestDevice({ requiredFeatures: variant.needs });
    const gpuErrors = [];
    device.addEventListener("uncapturederror", (e) => gpuErrors.push(e.error?.message ?? String(e)));

    const shaders = loadShaders(variant);
    const weights = loadWeights(variant);
    const solverOpts = { hasF16: variant.hasF16, hasSubgroups: variant.hasSubgroups };
    const outDir = join(args.out, `webgpu-${vName}${args.tag ? "-" + args.tag : ""}`);

    if (variant.hasSubgroups) {
      await checkSubgroupReduction(device, shaders.nedo);
      console.log(`[ok] webgpu-${vName}: subgroup reduction with contiguous and interleaved local IDs`);
    }

    for (const id of sceneIds) {
      const t0 = performance.now();
      const packBytes = readFileSync(join(packDir, `${id}.tnpk`));
      const pack = decodeTnpk(packBytes);
      const mesh = meshFromPack(pack);
      const opts = stepOpts(pack);

      const k = new TinyNedoWebGPUSolver(device, mesh, weights, shaders, solverOpts);
      if (!k.isV3) throw new Error("expected the v3 3-level path to be active");
      const fwd = await kernelForward(device, k, pack, "k");
      const fwd2 = await kernelForward(device, k, pack, "k2");
      const grad = await kernelGrad(device, k, pack, opts);

      const s = new TinyNedoWebGPUSolver(device, mesh, weights, shaders, solverOpts);
      const traj = await trajectory(device, s, pack, opts);
      await device.queue.onSubmittedWorkDone();

      writeTnpk(join(outDir, `${id}.tnpk`), new Map([
        ["meta.backend", textRecord("webgpu")],
        ["meta.variant", textRecord(vName)],
        ["meta.device", textRecord(deviceName)],
        ["meta.weights", textRecord(variant.precision)],
        ["meta.pack_fnv1a64", fnv1a64Words(packBytes)],
        ["fwd.update", fwd.update],
        ["fwd.log_scale", fwd.logScale],
        ["fwd2.update", fwd2.update],
        ["fwd2.log_scale", fwd2.logScale],
        ["grad.grad", grad],
        ["traj.checkpoints", pack.get("t.checkpoints")],
        ["traj.pos", traj],
      ]));
      const status = gpuErrors.length ? "GPU-ERROR" : "ok";
      console.log(`[${status}] webgpu-${vName.padEnd(13)} ${id.padEnd(15)} ${((performance.now() - t0) / 1000).toFixed(1)} s`);
      if (gpuErrors.length) {
        failed = true;
        for (const m of gpuErrors.splice(0)) console.error(`    ${m.split("\n")[0]}`);
      }
    }
    device.destroy();
  }
  process.exit(failed ? 1 : 0);
}

main().catch((e) => { console.error(e); process.exit(1); });
