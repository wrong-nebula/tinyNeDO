/**
 * The compute dispatch order of one solver step, shared by engine.js and demo.js.
 *
 * Headless: encodeSubsteps records dispatches into a compute pass it is given and owns no GPU
 * objects. The caller supplies a pipeline and bind groups per stage, the sizes and switches
 * (the plan), and optional hooks that add dispatches at fixed points. demo.js uses the hooks
 * for its extra stages (GPU rigid bodies, voxel SDF obstacles, rods, tearing).
 *
 * One substep:
 *
 *   prepare → broadphase → DAT on the predicted step → [afterPredict]
 *   (broadphase, per primitive kind: element boxes and the cell size → bucket counts → bucket
 *    starts → bucket lists → query; then, only after a pair buffer overflowed, a deterministic
 *    rebuild of the pairs (broadphase.js, physics_grad.wgsl section 4))
 *   iterations × (
 *     [broadphase every `broadphaseEvery` iterations]
 *     vertex, elastic and tet gradients → [afterElastic] → VT and EE contact → [afterContact]
 *     → resolve (adds the fixed-point scatter sum to the vertex term)
 *     Tiny-NeDO V-cycle (super level when supers > 0)
 *     DAT on the update → [afterApply] → commit step scale )
 *   finish → [afterSubstep]
 */

/** Byte offsets of the VT and EE dispatch arguments that buildIndirect writes. */
const VT_ARGS = 0;
const EE_ARGS = 16;
/** Byte offsets of the rebuild's dispatch arguments that bpCheck writes: scan, scan add, rebuild. */
const VT_REBUILD_ARGS = [0, 16, 32];
const EE_REBUILD_ARGS = [48, 64, 80];
/** Entries per workgroup of the prefix sum (broadphase.js). */
const BP_SCAN_BLOCK = 1024;

/** Every stage encodeSubsteps can dispatch. The super* stages are needed only when plan.supers > 0. */
export const STEP_STAGES = Object.freeze([
  "prepare",
  "bpClear", "bpExtent", "bpCount", "bpScan", "bpScanAdd", "bpScatter", "bpQuery",
  "bpClearEE", "bpExtentEE", "bpCountEE", "bpScanEE", "bpScanAddEE", "bpScatterEE", "bpQueryEE",
  "bpCheck", "bpRebuildScan", "bpRebuildScanAdd", "bpRebuild", "bpRebuildScanEE", "bpRebuildScanAddEE", "bpRebuildEE",
  "buildIndirect",
  "datInit", "datVtPred", "datEePred", "datApplyPred",
  "vertexGrad", "elasticGrad", "tetElastic", "vtContactGrad", "eeContactGrad", "gradResolve",
  "nedoReduce", "nedoEncode", "nedoRestrict", "nedoCoarse1",
  "superClear", "superRestrict", "superHop1", "superHop2", "superProlong",
  "nedoCoarse2", "nedoProlong", "nedoUpdate", "nedoFinish",
  "datVt", "datEe", "datApply", "datCommitScale", "finishStep",
]);

export const STEP_HOOKS = Object.freeze(["afterPredict", "afterElastic", "afterContact", "afterApply", "afterSubstep"]);

const COUNTS = ["verts", "faces", "hinges", "edges", "tets", "clusters", "supers", "substeps", "iterations", "broadphaseEvery", "buckets"];
const PLAN_KEYS = [...COUNTS, "enableEE", "indirect", "rebuildArgs"];

function checkPlan(plan) {
  for (const k of Object.keys(plan)) if (!PLAN_KEYS.includes(k)) throw new Error(`encodeSubsteps: unknown plan field "${k}"`);
  for (const k of COUNTS) {
    if (!Number.isInteger(plan[k]) || plan[k] < 0) throw new Error(`encodeSubsteps: plan.${k} must be a non-negative integer, got ${plan[k]}`);
  }
  if (typeof plan.enableEE !== "boolean") throw new Error("encodeSubsteps: plan.enableEE must be a boolean");
  if (!plan.indirect) throw new Error("encodeSubsteps: plan.indirect (the indirect-dispatch buffer) is missing");
  if (!plan.rebuildArgs) throw new Error("encodeSubsteps: plan.rebuildArgs (the rebuild's indirect-dispatch buffer) is missing");
}

/**
 * Record `plan.substeps` solver substeps into `pass`.
 *
 * @param {GPUComputePassEncoder} pass
 * @param {Record<string, [GPUComputePipeline, (GPUBindGroup | null | undefined)[]]>} stages
 *   Pipeline and bind groups (by group index) for each name in STEP_STAGES.
 * @param {{ verts: number, faces: number, hinges: number, edges: number, tets: number,
 *           clusters: number, supers: number, substeps: number, iterations: number,
 *           broadphaseEvery: number, buckets: number, enableEE: boolean, indirect: GPUBuffer,
 *           rebuildArgs: GPUBuffer }} plan
 *   `supers` 0 skips the super level. `broadphaseEvery` k > 0 rebuilds the contact pairs before
 *   every k-th iteration, starting with the first; 0 builds them once per substep only.
 *   `buckets` is the broadphase's hash table size, `rebuildArgs` the buffer bpCheck writes the
 *   rebuild's dispatch arguments to (Broadphase in broadphase.js has both).
 * @param {Partial<Record<string, (dispatch: (pipeline: GPUComputePipeline,
 *           bindGroups: (GPUBindGroup | null | undefined)[], workgroups: number) => void) => void>>} [hooks]
 *   Called at the points named in STEP_HOOKS with a dispatch function.
 */
export function encodeSubsteps(pass, stages, plan, hooks = {}) {
  checkPlan(plan);
  for (const k of Object.keys(hooks)) if (!STEP_HOOKS.includes(k)) throw new Error(`encodeSubsteps: unknown hook "${k}"`);

  // Bind groups left empty keep what an earlier dispatch bound; zero workgroups record nothing.
  const bind = (pipeline, bindGroups) => {
    pass.setPipeline(pipeline);
    for (let g = 0; g < bindGroups.length; g++) if (bindGroups[g]) pass.setBindGroup(g, bindGroups[g]);
  };
  const dispatch = (pipeline, bindGroups, workgroups) => {
    if (!(workgroups > 0)) return;
    bind(pipeline, bindGroups);
    pass.dispatchWorkgroups(workgroups);
  };
  const stage = (name) => {
    const s = stages[name];
    if (!s || !s[0] || !s[1]) throw new Error(`encodeSubsteps: stage "${name}" has no pipeline or bind groups`);
    return s;
  };
  const run = (name, workgroups) => { const [p, bgs] = stage(name); dispatch(p, bgs, workgroups); };
  const runIndirect = (name, offset, buffer = plan.indirect) => {
    const [p, bgs] = stage(name);
    bind(p, bgs);
    pass.dispatchWorkgroupsIndirect(buffer, offset);
  };
  const hook = (name) => { if (hooks[name]) hooks[name](dispatch); };

  const { faces, hinges, tets, supers, enableEE, broadphaseEvery } = plan;
  const wg = (n) => Math.ceil(n / 64);
  const wgV = wg(plan.verts);
  const wgC = wg(plan.clusters);
  const wgB = wg(plan.buckets);
  const scanB = Math.ceil(plan.buckets / BP_SCAN_BLOCK);

  // bpClear zeroes both pair counts. Without faces the VT pair count stays 0, so the VT passes
  // and the VT contact gradient would do nothing; they are skipped.
  const build = (sfx, n, queries) => {
    run("bpExtent" + sfx, wg(n));
    run("bpCount" + sfx, wg(n));
    run("bpScan" + sfx, scanB);
    run("bpScanAdd" + sfx, scanB);
    run("bpScatter" + sfx, wg(n));
    run("bpQuery" + sfx, wg(queries));
  };
  const rebuild = (sfx, [scan, add, write]) => {
    runIndirect("bpRebuildScan" + sfx, scan, plan.rebuildArgs);
    runIndirect("bpRebuildScanAdd" + sfx, add, plan.rebuildArgs);
    runIndirect("bpRebuild" + sfx, write, plan.rebuildArgs);
  };
  const broadphase = () => {
    run("bpClear", wgB);
    if (faces > 0) build("", faces, plan.verts);
    if (enableEE) {
      run("bpClearEE", wgB);
      build("EE", plan.edges, plan.edges);
    }
    run("bpCheck", 1);
    if (faces > 0) rebuild("", VT_REBUILD_ARGS);
    if (enableEE) rebuild("EE", EE_REBUILD_ARGS);
    run("buildIndirect", 1);
  };

  for (let s = 0; s < plan.substeps; s++) {
    run("prepare", wgV);
    broadphase();
    run("datInit", wgV);
    runIndirect("datVtPred", VT_ARGS);
    if (enableEE) runIndirect("datEePred", EE_ARGS);
    run("datApplyPred", wgV);
    hook("afterPredict");

    for (let it = 0; it < plan.iterations; it++) {
      if (broadphaseEvery > 0 && it % broadphaseEvery === 0) broadphase();
      run("vertexGrad", wgV);
      if (faces > 0 || hinges > 0) run("elasticGrad", wg(Math.max(faces, hinges)));
      if (tets > 0) run("tetElastic", wg(tets));
      hook("afterElastic");
      if (faces > 0) runIndirect("vtContactGrad", VT_ARGS);
      if (enableEE) runIndirect("eeContactGrad", EE_ARGS);
      hook("afterContact");
      // Elastic, tet and contact gradients go into an order-independent fixed-point
      // accumulator (physics_grad.wgsl); this adds it to the vertex term. A hook before this
      // point may add to the accumulator too.
      run("gradResolve", wgV);

      run("nedoReduce", wgV);
      run("nedoEncode", wgV);
      run("nedoRestrict", wgV);
      run("nedoCoarse1", wgC);
      if (supers > 0) {
        run("superClear", wg(supers * 32));
        run("superRestrict", wgC);
        run("superHop1", wg(supers));
        run("superHop2", wg(supers));
        run("superProlong", wgC);
      }
      run("nedoCoarse2", wgC);
      run("nedoProlong", wgV);
      run("nedoUpdate", wgV);
      run("nedoFinish", wgV);

      run("datInit", wgV);
      runIndirect("datVt", VT_ARGS);
      if (enableEE) runIndirect("datEe", EE_ARGS);
      run("datApply", wgV);
      hook("afterApply");
      run("datCommitScale", 1);
    }
    run("finishStep", wgV);
    hook("afterSubstep");
  }
}
