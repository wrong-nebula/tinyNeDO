// Checks the shared step sequence (step_sequence.js): dispatch order, guards, hook points,
// plan validation, and that every solver maps exactly the stages the sequence uses.
// Run with `node --test "tests/*.test.mjs"`.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { encodeSubsteps, STEP_STAGES, STEP_HOOKS, HASH_TABLE_SIZE } from "../step_sequence.js";
import { TinyNedoWebGPUSolver } from "../engine.js";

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
  substeps: 1, iterations: 1, broadphaseEvery: 4, enableEE: true, indirect: { buffer: "indirect" },
};

test("one substep with everything on runs every stage once, in order", () => {
  const names = record(PLAN).map((d) => d.stage);
  const broadphase = ["hashClear", "hashInsert", "hashQuery", "hashClearEE", "hashInsertEE", "hashQueryEE", "buildIndirect"];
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
  assert.equal(n("hashClear").n, HASH_TABLE_SIZE / 64);
  assert.equal(n("hashInsert").n, Math.ceil(150 / 64));
  assert.equal(n("hashInsertEE").n, Math.ceil(250 / 64));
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
  for (const s of ["hashInsert", "hashQuery", "vtContactGrad", "elasticGrad", "tetElastic",
    "hashClearEE", "hashInsertEE", "hashQueryEE", "datEePred", "eeContactGrad", "datEe"]) {
    assert.ok(!names.has(s), `${s} should not run`);
  }
  // Prediction and DAT still run their VT pass: its indirect count is 0 then.
  for (const s of ["hashClear", "buildIndirect", "datVtPred", "datVt"]) assert.ok(names.has(s), `${s} should run`);
  // Hinges alone still need the elastic pass.
  assert.ok(record({ ...PLAN, faces: 0, hinges: 5 }).some((d) => d.stage === "elasticGrad"));
  // Zero workgroups record nothing.
  assert.ok(!record({ ...PLAN, clusters: 0 }).some((d) => d.stage === "nedoCoarse1"));
});

test("broadphaseEvery: before every k-th iteration, or once per substep with 0", () => {
  const clears = (plan) => record(plan).filter((d) => d.stage === "hashClear").length;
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
  return [...m[1].matchAll(/^\s+(\w+): \[/gm)].map((k) => k[1]);
}

test("engine.js and demo.js map exactly the stages of the sequence", () => {
  for (const file of ["engine.js", "demo.js"]) {
    assert.deepEqual(stageKeysInSource(file), [...STEP_STAGES], file);
  }
  // engine.js's map, evaluated: every non-super stage has a pipeline and bind groups.
  // A stand-in solver whose pipelines and bind groups are named after the field that holds them.
  const solver = new Proxy({ bgs: new Proxy({}, { get: (_, b) => [{ bg: b }] }) }, {
    get: (t, k) => (k in t ? t[k] : { pipeline: k }),
  });
  const stages = TinyNedoWebGPUSolver.prototype.stepStages.call(solver);
  assert.deepEqual(Object.keys(stages), [...STEP_STAGES]);
  assert.equal(stages.buildIndirect[1][0].bg, "ind");
  assert.equal(stages.datVtPred[0].pipeline, "pDatVtTrunc");
  assert.equal(stages.datVtPred[1][0].bg, "datVtPred");
});
