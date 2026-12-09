/** Types for step_sequence.js (the solver step's dispatch order, shared by engine.js and demo.js). */
export declare const HASH_TABLE_SIZE: number;
export declare const MAX_VT_PAIRS: number;
export declare const MAX_EE_PAIRS: number;

export type StepStageName =
  | "prepare"
  | "hashClear" | "hashInsert" | "hashQuery" | "hashClearEE" | "hashInsertEE" | "hashQueryEE" | "buildIndirect"
  | "datInit" | "datVtPred" | "datEePred" | "datApplyPred"
  | "vertexGrad" | "elasticGrad" | "tetElastic" | "vtContactGrad" | "eeContactGrad" | "gradResolve"
  | "nedoReduce" | "nedoEncode" | "nedoRestrict" | "nedoCoarse1"
  | "superClear" | "superRestrict" | "superHop1" | "superHop2" | "superProlong"
  | "nedoCoarse2" | "nedoProlong" | "nedoUpdate" | "nedoFinish"
  | "datVt" | "datEe" | "datApply" | "datCommitScale" | "finishStep";
export type StepHookName = "afterPredict" | "afterElastic" | "afterContact" | "afterApply" | "afterSubstep";

export declare const STEP_STAGES: readonly StepStageName[];
export declare const STEP_HOOKS: readonly StepHookName[];

export type BindGroupList = readonly (GPUBindGroup | null | undefined)[];
/** Pipeline and bind groups (by group index) per stage. A stage that is used must have both. */
export type StepStages = { readonly [K in StepStageName]?: readonly [GPUComputePipeline | undefined, BindGroupList | undefined] };

export interface StepPlan {
  verts: number; faces: number; hinges: number; edges: number; tets: number; clusters: number;
  /** Super-clusters of the v3 level; 0 skips that level. */
  supers: number;
  substeps: number; iterations: number;
  /** k > 0 rebuilds contact pairs before every k-th iteration (from the first); 0 only once per substep. */
  broadphaseEvery: number;
  enableEE: boolean;
  /** Buffer the buildIndirect stage writes the VT (offset 0) and EE (offset 16) dispatch arguments to. */
  indirect: GPUBuffer;
}

export type StepDispatch = (pipeline: GPUComputePipeline, bindGroups: BindGroupList, workgroups: number) => void;
export type StepHooks = { readonly [K in StepHookName]?: (dispatch: StepDispatch) => void };

export declare function encodeSubsteps(pass: GPUComputePassEncoder, stages: StepStages, plan: StepPlan, hooks?: StepHooks): void;
