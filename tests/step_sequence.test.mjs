// Checks the shared step sequence (step_sequence.js): dispatch order, guards, hook points,
// plan validation, and that every solver maps exactly the stages the sequence uses.
// Run with `node --test "tests/*.test.mjs"`.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { encodeSubsteps, STEP_STAGES, STEP_HOOKS } from "../step_sequence.js";
import { TinyNedoWebGPUSolver } from "../engine.js";
import { BROADPHASE_STAGES, Broadphase, DEFAULT_PAIRS_PER_ELEMENT } from "../broadphase.js";

const repo = join(dirname(fileURLToPath(import.meta.url)), "..");

/** Every stage as [pipeline, bind groups] tagged with its name. */
const allStages = () => Object.fromEntries(STEP_STAGES.map((n) => [n, [{ stage: n }, [{ bg: n }]]]));

/** Run encodeSubsteps against a recording pass; returns one entry per dispatch. */
function record(plan, { stages = allStages(), hooks = {} } = {}) {
  const out = [];
  let current = null;
  const pass = {
    setPipeline: (p) => { current = p.stage ?? p.hookStage; },
    setBindGroup: () => {},
    dispatchWorkgroups: (n) => out.push({ stage: current, n }),
    dispatchWorkgroupsIndirect: (buf, offset) => out.push({ stage: current, indirect: offset, buf }),
  };
  encodeSubsteps(pass, stages, plan, hooks);
  return out;
}

const PLAN = {
  verts: 100, faces: 150, hinges: 200, edges: 250, tets: 50, clusters: 10, supers: 3,
  substeps: 1, iterations: 1, broadphaseEvery: 4, buckets: 4096, enableEE: true, indirect: { buffer: "indirect" },
  rebuildArgs: { buffer: "rebuild" },
};

const VT_BUILD = ["bpExtent", "bpCount", "bpScan", "bpScanAdd", "bpScatter", "bpQuery"];
const EE_BUILD = ["bpClearEE", ...VT_BUILD.map((s) => s + "EE")];
const VT_REBUILD = ["bpRebuildScan", "bpRebuildScanAdd", "bpRebuild"];
const EE_REBUILD = VT_REBUILD.map((s) => s + "EE");

test("one substep with everything on runs every stage once, in order", () => {
  const names = record(PLAN).map((d) => d.stage);
  const broadphase = ["bpClear", ...VT_BUILD, ...EE_BUILD, "bpCheck", ...VT_REBUILD, ...EE_REBUILD, "buildIndirect"];
  assert.deepEqual(broadphase, [...BROADPHASE_STAGES]);
  assert.deepEqual(names, [
    "prepare", ...broadphase, "datInit", "datVtPred", "datEePred", "datApplyPred",
    ...broadphase, "vertexGrad", "elasticGrad", "tetElastic", "vtContactGrad", "eeContactGrad", "gradResolve",
    "nedoReduce", "nedoEncode", "nedoRestrict", "nedoCoarse1",
    "superClear", "superRestrict", "superHop1", "superHop2", "superProlong",
    "nedoCoarse2", "nedoProlong", "nedoUpdate", "nedoFinish",
    "datInit", "datVt", "datEe", "datApply", "datCommitScale", "finishStep",
  ]);
  assert.deepEqual(new Set(names), new Set(STEP_STAGES), "a stage in STEP_STAGES is never dispatched");
});

test("workgroup counts and indirect offsets", () => {
  const d = record({ ...PLAN, verts: 65 });
  const n = (stage) => d.find((x) => x.stage === stage);
  assert.equal(n("prepare").n, 2);
  assert.equal(n("bpClear").n, 4096 / 64);
  assert.equal(n("bpClearEE").n, 4096 / 64);
  for (const s of ["bpExtent", "bpCount", "bpScatter"]) assert.equal(n(s).n, Math.ceil(150 / 64), s);
  for (const s of ["bpExtentEE", "bpCountEE", "bpScatterEE", "bpQueryEE"]) assert.equal(n(s).n, Math.ceil(250 / 64), s);
  for (const s of ["bpScan", "bpScanAdd", "bpScanEE", "bpScanAddEE"]) assert.equal(n(s).n, 4096 / 1024, s);
  assert.equal(n("bpQuery").n, 2);
  assert.equal(n("bpCheck").n, 1);
  [...VT_REBUILD, ...EE_REBUILD].forEach((s, i) => {
    assert.equal(n(s).indirect, 16 * i, s);
    assert.equal(n(s).buf, PLAN.rebuildArgs, s);
  });
  assert.equal(n("elasticGrad").n, Math.ceil(200 / 64));
  assert.equal(n("tetElastic").n, 1);
  assert.equal(n("nedoCoarse1").n, 1);
  assert.equal(n("superClear").n, Math.ceil((3 * 32) / 64));
  assert.equal(n("superHop1").n, 1);
  assert.equal(n("buildIndirect").n, 1);
  assert.equal(n("datCommitScale").n, 1);
  for (const s of ["datVtPred", "vtContactGrad", "datVt"]) assert.equal(n(s).indirect, 0, s);
  for (const s of ["datEePred", "eeContactGrad", "datEe"]) assert.equal(n(s).indirect, 16, s);
  assert.equal(n("datVt").buf, PLAN.indirect);
});

test("guards: no faces, no edges, no tets, no hinges, no super level", () => {
  const stages = allStages();
  for (const s of ["superClear", "superRestrict", "superHop1", "superHop2", "superProlong"]) delete stages[s];
  const names = new Set(record({ ...PLAN, faces: 0, hinges: 0, tets: 0, supers: 0, enableEE: false }, { stages }).map((d) => d.stage));
  for (const s of [...VT_BUILD, ...VT_REBUILD, "vtContactGrad", "elasticGrad", "tetElastic",
    ...EE_BUILD, ...EE_REBUILD, "datEePred", "eeContactGrad", "datEe"]) {
    assert.ok(!names.has(s), `${s} should not run`);
  }
  // bpClear zeroes the pair counts; prediction and DAT still run their VT pass (indirect count 0).
  for (const s of ["bpClear", "bpCheck", "buildIndirect", "datVtPred", "datVt"]) assert.ok(names.has(s), `${s} should run`);
  // Hinges alone still need the elastic pass.
  assert.ok(record({ ...PLAN, faces: 0, hinges: 5 }).some((d) => d.stage === "elasticGrad"));
  // Zero workgroups record nothing.
  assert.ok(!record({ ...PLAN, clusters: 0 }).some((d) => d.stage === "nedoCoarse1"));
});

test("broadphaseEvery: before every k-th iteration, or once per substep with 0", () => {
  const clears = (plan) => record(plan).filter((d) => d.stage === "bpClear").length;
  assert.equal(clears({ ...PLAN, substeps: 2, iterations: 8, broadphaseEvery: 4 }), 2 * (1 + 2));
  assert.equal(clears({ ...PLAN, substeps: 2, iterations: 9, broadphaseEvery: 4 }), 2 * (1 + 3));
  assert.equal(clears({ ...PLAN, substeps: 3, iterations: 8, broadphaseEvery: 0 }), 3);
  assert.equal(clears({ ...PLAN, substeps: 1, iterations: 5, broadphaseEvery: 1 }), 1 + 5);
});

test("hooks run at their points, once per substep or per iteration", () => {
  const hooks = Object.fromEntries(STEP_HOOKS.map((h) => [h, (dispatch) => dispatch({ hookStage: h }, [], 1)]));
  const names = record({ ...PLAN, substeps: 2, iterations: 3 }, { hooks }).map((d) => d.stage);
  const count = (h) => names.filter((n) => n === h).length;
  assert.equal(count("afterPredict"), 2);
  assert.equal(count("afterSubstep"), 2);
  for (const h of ["afterElastic", "afterContact", "afterApply"]) assert.equal(count(h), 6, h);
  const after = (h) => names[names.indexOf(h) - 1];
  const before = (h) => names[names.indexOf(h) + 1];
  assert.equal(after("afterPredict"), "datApplyPred");
  assert.equal(after("afterElastic"), "tetElastic");
  assert.equal(before("afterElastic"), "vtContactGrad");
  assert.equal(after("afterContact"), "eeContactGrad");
  assert.equal(before("afterContact"), "gradResolve");
  assert.equal(after("afterApply"), "datApply");
  assert.equal(before("afterApply"), "datCommitScale");
  assert.equal(after("afterSubstep"), "finishStep");
  // The dispatch a hook gets also records nothing for zero workgroups.
  const none = record(PLAN, { hooks: { afterApply: (dispatch) => dispatch({ hookStage: "x" }, [], 0) } });
  assert.ok(!none.some((d) => d.stage === "x"));
});

test("rejects bad plans, unknown hooks and missing stages", () => {
  assert.throws(() => record({ ...PLAN, substep: 2 }), /unknown plan field "substep"/);
  assert.throws(() => record({ ...PLAN, iterations: 2.5 }), /plan.iterations must be a non-negative integer/);
  assert.throws(() => record({ ...PLAN, faces: undefined }), /plan.faces must be a non-negative integer/);
  assert.throws(() => record({ ...PLAN, enableEE: 1 }), /plan.enableEE must be a boolean/);
  assert.throws(() => record({ ...PLAN, indirect: null }), /plan.indirect/);
  assert.throws(() => record({ ...PLAN, rebuildArgs: null }), /plan.rebuildArgs/);
  assert.throws(() => record({ ...PLAN, buckets: undefined }), /plan.buckets must be a non-negative integer/);
  assert.throws(() => record(PLAN, { hooks: { afterPrediction: () => {} } }), /unknown hook "afterPrediction"/);
  const stages = allStages();
  delete stages.superHop2;
  assert.throws(() => record(PLAN, { stages }), /stage "superHop2"/);
});

/** Keys of the object literal returned by `stepStages()` in a source file. */
function stageKeysInSource(file) {
  const src = readFileSync(join(repo, file), "utf8");
  const m = src.match(/\n {2}stepStages\(\)[^{]*\{[\s\S]*?return \{([\s\S]*?)\n {4}\};/);
  assert.ok(m, `stepStages() not found in ${file}`);
  // `...this.broadphase.stages` stands for the stages Broadphase.bind provides.
  return [...m[1].matchAll(/^\s+(?:(\w+): \[|(\.\.\.this\.broadphase\.stages),)/gm)].flatMap((k) => (k[1] ? [k[1]] : [...BROADPHASE_STAGES]));
}

test("engine.js and demo.js map exactly the stages of the sequence", () => {
  for (const file of ["engine.js", "demo.js"]) {
    assert.deepEqual(stageKeysInSource(file), [...STEP_STAGES], file);
  }
  // engine.js's map, evaluated: every non-super stage has a pipeline and bind groups.
  // A stand-in solver whose pipelines and bind groups are named after the field that holds them.
  const broadphase = { stages: Object.fromEntries(BROADPHASE_STAGES.map((s) => [s, [{ pipeline: s }, [{ bg: s }]]])) };
  const solver = new Proxy({ bgs: new Proxy({}, { get: (_, b) => [{ bg: b }] }), broadphase }, {
    get: (t, k) => (k in t ? t[k] : { pipeline: k }),
  });
  const stages = TinyNedoWebGPUSolver.prototype.stepStages.call(solver);
  assert.deepEqual(Object.keys(stages), [...STEP_STAGES]);
  assert.equal(stages.buildIndirect[1][0].bg, "buildIndirect");
  assert.equal(stages.datVtPred[0].pipeline, "pDatVtTrunc");
  assert.equal(stages.datVtPred[1][0].bg, "datVtPred");
});

/** A stand-in GPU device: buffers, pipelines and bind groups are plain records. */
function fakeDevice() {
  globalThis.GPUBufferUsage ??= { STORAGE: 128, COPY_DST: 8, COPY_SRC: 4, UNIFORM: 64, INDIRECT: 256, MAP_READ: 1 };
  return {
    limits: { maxStorageBufferBindingSize: 128 << 20, maxBufferSize: 256 << 20 },
    queue: { writeBuffer() {} },
    createBuffer: (d) => ({ size: d.size, usage: d.usage, destroy() {} }),
    createShaderModule: (d) => ({ code: d.code }),
    createComputePipeline: (d) => ({ entryPoint: d.compute.entryPoint, getBindGroupLayout: (g) => ({ g }) }),
    createBindGroup: (d) => ({ group: d.layout.g, bindings: d.entries.map((e) => e.binding) }),
  };
}

test("broadphase sizes follow the mesh, and bind provides the broadphase stages in order", async () => {
  const { createBroadphasePipelines } = await import("../broadphase.js");
  const device = fakeDevice();
  const pipelines = createBroadphasePipelines(device, { code: "physics" });
  const mesh = (verts, faces, edges) => ({
    verts, faces, edges, faceIdx: new Uint32Array(faces * 4), edgeIdx: new Uint32Array(edges * 2),
    restPos: new Float32Array(verts * 4),
  });
  const small = new Broadphase(device, pipelines, mesh(100, 150, 250));
  assert.equal(small.tableSize, 1024);
  assert.equal(small.vtCapacity, 65536);
  // The EE structures are made on the first step with EE enabled.
  assert.equal(small.eeCapacity, 0);
  assert.equal(small.eePairs, null);
  const before = small.bytes;
  assert.equal(small.ensureEE(), true);
  assert.equal(small.ensureEE(), false);
  assert.equal(small.eeCapacity, 65536);
  assert.ok(small.bytes > before + 65536 * 8);
  const big = new Broadphase(device, pipelines, mesh(6912, 13254, 20163));
  assert.equal(big.tableSize, 32768);
  assert.equal(big.vtCapacity, DEFAULT_PAIRS_PER_ELEMENT * 6912);
  big.ensureEE();
  assert.equal(big.eeCapacity, DEFAULT_PAIRS_PER_ELEMENT * 20163);
  // An explicit budget has no floor (the conformance tools use a small one to force overflows).
  const tight = new Broadphase(device, pipelines, mesh(100, 150, 250), { pairsPerElement: 2 });
  tight.ensureEE();
  assert.equal(tight.vtCapacity, 200);
  assert.equal(tight.eeCapacity, 500);
  assert.equal(tight.bytes, [...tight.buffers].reduce((n, b) => n + b.size, 0));
  const b = { sim: "sim", faces: "faces", edges: "edges", restPos: "restPos", candidate: "candidate" };
  const vtOnly = new Broadphase(device, pipelines, mesh(100, 150, 250));
  assert.deepEqual(Object.keys(vtOnly.bind(b)), BROADPHASE_STAGES.filter((s) => !s.endsWith("EE")));
  vtOnly.ensureEE(); // rebinds: the EE stages appear, in order
  assert.deepEqual(Object.keys(vtOnly.stages), [...BROADPHASE_STAGES]);
  assert.deepEqual(Object.keys(big.bind(b)), [...BROADPHASE_STAGES]);
  const order = STEP_STAGES.filter((s) => BROADPHASE_STAGES.includes(s));
  assert.deepEqual(order, [...BROADPHASE_STAGES], "the broadphase stages are in STEP_STAGES, in this order");
  // grow(): a buffer that overflowed or passed 3/4 of its capacity doubles its largest total.
  const stat = (capacity, maxTotal, overflows) => ({ capacity, maxTotal, overflows });
  big.readStats = async () => ({ vt: stat(big.vtCapacity, 100000, 0), ee: stat(big.eeCapacity, 10, 0) });
  const v = big.version, eeCap = big.eeCapacity;
  assert.equal((await big.grow()).grew, true);
  assert.equal(big.vtCapacity, 200000);
  assert.equal(big.eeCapacity, eeCap);
  assert.equal(big.version, v + 1);
  big.readStats = async () => ({ vt: stat(big.vtCapacity, 1000, 0), ee: stat(big.eeCapacity, 10, 0) });
  assert.equal((await big.grow()).grew, false);
  assert.equal(big.version, v + 1);
  // The query binds every buffer it reads (8 storage buffers, the per-stage limit).
  const q = big.stages.bpQuery[1];
  assert.deepEqual(q.map((bg) => bg.bindings), [[0, 1, 7], [3], [0, 1, 2, 3, 7]]);
});

test("encodeStep exposes contact gradients and projections without changing the default sequence", () => {
  const out = [];
  let current;
  const pass = {
    setPipeline: p => { current = p.stage; },
    setBindGroup() {},
    dispatchWorkgroups: () => out.push(current),
    dispatchWorkgroupsIndirect: () => out.push(current),
    end: () => out.push("end"),
  };
  const solver = {
    device: { queue: { writeBuffer() {} } },
    packStepUniforms: () => ({ sim: new ArrayBuffer(256), dat: new ArrayBuffer(128) }),
    stepStages: allStages, eeEnabled: () => true,
    numVerts: PLAN.verts, numFaces: PLAN.faces, numHinges: PLAN.hinges, numEdges: PLAN.edges,
    numTets: PLAN.tets, numClusters: PLAN.clusters, numSupers: PLAN.supers, isV3: true,
    indirectBuf: PLAN.indirect, bpVersion: 1,
    broadphase: { version: 1, tableSize: PLAN.buckets, rebuildArgs: PLAN.rebuildArgs, ensureEE() {} },
  };
  const encode = contactPasses => {
    out.length = 0;
    TinyNedoWebGPUSolver.prototype.encodeStep.call(solver, { beginComputePass: () => pass },
      { substeps: 1, iterations: 2, contactPasses });
    return [...out];
  };
  const dispatch = name => p => { p.setPipeline({ stage: name }); p.dispatchWorkgroups(1); };
  const ordinary = encode(undefined);
  assert.deepEqual(encode([]), ordinary);
  const custom = encode([
    { gradient: dispatch("gradient1"), project: dispatch("project1") },
    { gradient: dispatch("gradient2"), project: dispatch("project2") },
  ]);
  assert.deepEqual(custom.filter(name => !/^(gradient|project)/.test(name)), ordinary);
  for (const name of ["gradient1", "gradient2"]) assert.equal(custom.filter(n => n === name).length, 2);
  for (const name of ["project1", "project2"]) assert.equal(custom.filter(n => n === name).length, 3);
  for (const [stage, first, second] of [["afterPredict", "project1", "project2"], ["afterContact", "gradient1", "gradient2"], ["afterApply", "project1", "project2"]]) {
    const predecessor = { afterPredict: "datApplyPred", afterContact: "eeContactGrad", afterApply: "datApply" }[stage];
    const index = custom.indexOf(predecessor);
    assert.deepEqual(custom.slice(index + 1, index + 3), [first, second]);
    if (stage === "afterContact") assert.equal(custom[index + 3], "gradResolve");
  }
});


test("transformed voxel contacts use the same deterministic accumulator as static contacts", () => {
  const original = readFileSync(join(repo, "shaders/voxel_sdf.wgsl"), "utf8");
  const transformed = readFileSync(join(repo, "shaders/voxel_sdf_transformed.wgsl"), "utf8");
  const scatter = source => {
    const normalized = source.replaceAll("\r", "");
    const start = normalized.indexOf("const GRAD_FIX_LIMIT_v:");
    assert.ok(start >= 0);
    return normalized.slice(start, normalized.indexOf("\n}", start) + 2);
  };
  assert.equal(scatter(transformed), scatter(original));
  assert.match(transformed, /var<storage, read_write> grad_acc: array<atomic<u32>>/);
  assert.match(transformed, /let base = i \* 8u;/);
  assert.doesNotMatch(transformed, /atomicCompareExchangeWeak/);
});
