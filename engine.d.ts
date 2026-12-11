/**
 * Types for engine.js, the WebGPU Tiny-NeDO solver.
 *
 * engine.js is the only implementation (a zero-build ES module); this file only declares its
 * types. tests/engine_types.test.mjs fails when the two disagree on the class's members, the
 * mesh fields the solver reads or the step options it accepts.
 */
import type { StepStages } from "./step_sequence.js";

export interface TinyNedoCapsule {
  a: [number, number, number];
  b: [number, number, number];
  radius: number;
  vel?: [number, number, number];
}

/** A mesh as the mesh.js builders produce it and the solver reads it. */
export interface TinyNedoMeshData {
  positions: Float32Array;        // [N * 4] (xyz, mass)
  restPos?: Float32Array;         // [N * 4] (rx, ry, rz, layer_id); defaults to positions
  restExclR2?: number;            // Squared same-layer rest-pose exclusion radius
  pinned: Float32Array;           // [N] (0 or 1)
  faces: Uint32Array;             // [F * 4] (i, j, k, 0)
  faceDmInv: Float32Array;        // [F * 4] (dm00, dm10, dm01, dm11)
  faceArea: Float32Array;         // [F] (0 for non-cloth tet surface faces)
  hinges: Uint32Array;            // [H * 4] (x0, x1, x2, x3)
  hingeWeight: Float32Array;      // [H]
  edges: Uint32Array;             // [E * 2] surface edges for EE contact
  tets?: Uint32Array;             // [T * 4] optional volumetric tetrahedra
  tetDmInv?: Float32Array;        // [T * 12] 3 vec4 rows per tet
  tetMat?: Float32Array;          // [T * 4] (vol, mu, lam, 0)
  csrRowPtr: Uint32Array;         // [N + 1] fine 1-ring + self-loops
  csrNeighbors: Uint32Array;      // [nnz]
  clusterId: Uint32Array;         // [N] coarse cluster index in [0, C)
  clusterInvSize: Float32Array;   // [C] 1 / cluster_size
  coarseRowPtr: Uint32Array;      // [C + 1] coarse cluster CSR
  coarseNeighbors: Uint32Array;   // [c_nnz]
  numSupers?: number;             // Level-2 super-clusters (Tiny-NeDO v3); the v3 level
  superId?: Uint32Array;          //   runs only when superId, superInvSize, superRowPtr
  superInvSize?: Float32Array;    //   and superNeighbors are all present
  superRowPtr?: Uint32Array;
  superNeighbors?: Uint32Array;
  avgEdge?: number;               // Mean edge length (cloth builders); not read by the solver
}

/**
 * Extra contacts encoded into the solver's active compute pass.
 * Callbacks must bind their own pipeline and groups without ending the pass.
 */
export interface TinyNedoContactPass {
  /** Scatter fixed-point contact gradients into gradAccBuf before gradResolve. */
  gradient(pass: GPUComputePassEncoder): void;
  /** Project candidateBuf after prediction and after each accepted update. */
  project(pass: GPUComputePassEncoder): void;
}

export interface TinyNedoStepOptions {
  contactPasses?: readonly TinyNedoContactPass[];
  substeps?: number;
  iterations?: number;
  dt?: number;
  gravity?: number;
  damping?: number;
  mu?: number;
  ka?: number;
  warpScale?: number;
  weftScale?: number;
  wind?: [number, number, number];
  windDrag?: number;
  windLift?: number;
  floorY?: number;
  contactRadius?: number;
  contactStiffness?: number;
  sdfStiffness?: number;
  friction?: number;
  queryRadius?: number;
  enableEE?: boolean;
  usePinTargets?: boolean;
  pinchRadius?: number;
  pullVertex?: number;
  pullTarget?: [number, number, number];
  pullStiffness?: number;
  spherePos?: [number, number, number, number];
  sphereVel?: [number, number, number, number];
  boxPos?: [number, number, number, number];
  boxHalf?: [number, number, number];
  boxRot0?: [number, number, number];
  boxRot1?: [number, number, number];
  boxRot2?: [number, number, number];
  boxVel?: [number, number, number];
  capsules?: TinyNedoCapsule[];
}

/** One pair type's broadphase statistics since the solver was made. */
export interface TinyNedoPairStats {
  /** Pairs the buffer holds (initially `pairsPerElement` per vertex for VT, per edge for EE, at
   *  least 65,536; growBroadphase() enlarges it). EE: 0 until the first step with EE enabled. */
  capacity: number;
  /** Largest number of pairs one broadphase found. */
  maxTotal: number;
  /** Broadphases that found more pairs than the capacity; each dropped the same pairs in every run. */
  overflows: number;
  broadphases: number;
  /** Largest per-axis half-extent of an element's box. */
  maxHalfExtent: number;
  /** The cell size uses at most this half-extent (4 times the largest in the rest pose). */
  halfExtentLimit: number;
  /** Broadphases with an element above that limit: its pairs can be missed. */
  overLimit: number;
}

/** The solver's self-contact broadphase (broadphase.js): sizes, and the buffers the step uses. */
export interface TinyNedoBroadphase {
  /** Hash table size (buckets): a power of two, at least the number of faces or edges. */
  readonly tableSize: number;
  /** Pair buffer capacities (pairs); EE is 0 until the first step with EE enabled. */
  readonly vtCapacity: number;
  readonly eeCapacity: number;
  /** GPU memory of the broadphase's buffers, in bytes. */
  readonly bytes: number;
  readonly vtPairs: GPUBuffer;
  /** null until the first step with EE enabled makes the EE structures. */
  readonly eePairs: GPUBuffer | null;
  /** Incremented when a buffer the step binds is replaced (EE made, a pair buffer grown). */
  readonly version: number;
  /** [0] VT pairs, [1] EE pairs, as the contact passes see them. */
  readonly pairCounts: GPUBuffer;
  /** VT (offset 0) and EE (offset 16) dispatch arguments of the pair passes. */
  readonly indirect: GPUBuffer;
  /** Dispatch arguments of the deterministic pair rebuild after an overflow (bpCheck writes them). */
  readonly rebuildArgs: GPUBuffer;
  readStats(): Promise<TinyNedoBroadphaseStats>;
  /** Makes the EE structures if they do not exist yet; true if it made them. */
  ensureEE(): boolean;
  /** Enlarges each pair buffer that overflowed or passed 3/4 of its capacity, to twice its largest total. */
  grow(): Promise<{ grew: boolean; stats: TinyNedoBroadphaseStats }>;
}

export interface TinyNedoBroadphaseStats {
  /** Hash table size (buckets). */
  tableSize: number;
  /** GPU memory of the broadphase's buffers, in bytes. */
  bytes: number;
  vt: TinyNedoPairStats;
  ee: TinyNedoPairStats;
}

/** WGSL sources for the solver's pipelines; `superV3` enables the v3 level. */
export interface TinyNedoShaderSources {
  physics: string;
  tet: string;
  nedo: string;
  dat: string;
  superV3?: string;
}

export declare class TinyNedoWebGPUSolver {
  /**
   * @param weightBytes Tiny-NeDO weights: 13,384 (v3) or 11,272 (v2) values, FP16 when
   *   `opts.hasF16`, else FP32.
   */
  constructor(
    device: GPUDevice,
    mesh: TinyNedoMeshData,
    weightBytes: ArrayBuffer | ArrayBufferView,
    shaders: TinyNedoShaderSources,
    opts?: { hasF16?: boolean; hasSubgroups?: boolean; pairsPerElement?: number }
  );

  /** Fetch weights and shaders from `baseUrl` and build a solver with the best shader tier. */
  static load(
    device: GPUDevice,
    mesh: TinyNedoMeshData,
    baseUrl?: string,
    opts?: { preferF16?: boolean; preferSubgroups?: boolean; pairsPerElement?: number }
  ): Promise<TinyNedoWebGPUSolver>;

  readonly device: GPUDevice;
  readonly hasF16: boolean;
  readonly hasSubgroups: boolean;
  readonly isV3: boolean;
  readonly numVerts: number;
  readonly numFaces: number;
  readonly numHinges: number;
  readonly numEdges: number;
  readonly numTets: number;
  readonly numClusters: number;
  readonly numSupers: number;
  readonly reduceParts: number;
  readonly restExclR2: number;

  readonly simUniformBuf: GPUBuffer;
  readonly tetUniformBuf: GPUBuffer;
  readonly nedoUniformBuf: GPUBuffer;
  readonly datUniformBuf: GPUBuffer;
  readonly capSetBuf: GPUBuffer;
  readonly pinTargetsBuf: GPUBuffer;
  readonly facesBuf: GPUBuffer;
  readonly posCurrBuf: GPUBuffer;
  readonly velCurrBuf: GPUBuffer;
  readonly inertialBuf: GPUBuffer;
  readonly candidateBuf: GPUBuffer;
  readonly gradBuf: GPUBuffer;
  /** 64-bit fixed-point scatter accumulator, 8 u32 per vertex (physics_grad.wgsl, grad_fix_add). */
  readonly gradAccBuf: GPUBuffer;
  readonly rawGradBuf: GPUBuffer;
  readonly lastGradBuf: GPUBuffer;
  readonly lastUpdateBuf: GPUBuffer;
  readonly logScaleBuf: GPUBuffer;
  readonly updateOutBuf: GPUBuffer;
  readonly indirectBuf: GPUBuffer;

  private activeCapsules;
  private hasPinTargets;
  private bgs;
  /** Hash grid and pair buffers of the self-contact broadphase. */
  readonly broadphase: TinyNedoBroadphase;
  private pairPassBufs;
  private bpVersion;
  private bindPairPasses;
  private pPrepare;
  private pVertexGrad;
  private pGradResolve;
  private pElasticGrad;
  private pTetElastic;
  private pVtContactGrad;
  private pEeContactGrad;
  private pNedoReduce;
  private pNedoEncode;
  private pNedoRestrict;
  private pNedoCoarse1;
  private pNedoCoarse2;
  private pNedoProlong;
  private pNedoUpdate;
  private pNedoFinish;
  private pSuperClear;
  private pSuperRestrict;
  private pSuperHop1;
  private pSuperHop2;
  private pSuperProlong;
  private pDatInit;
  private pDatVtTrunc;
  private pDatEeTrunc;
  private pDatApplyPred;
  private pDatApply;
  private pDatCommitScale;
  private pFinishStep;

  /** Upload up to 32 dynamic capsule colliders (e.g. skinned character limbs). */
  setCapsules(capsules: TinyNedoCapsule[]): void;
  /**
   * Upload per-vertex kinematic pin targets: [N * 4] of (tx, ty, tz, active > 0.5).
   * Pinned vertices follow these targets from the next step on.
   */
  setPinTargets(targets: Float32Array): void;
  /** Whether a step with `opts` runs edge-edge contact (on by default when the mesh has edges). */
  eeEnabled(opts?: TinyNedoStepOptions): boolean;
  /** SimParams and DatParams for one step with `opts`; no GPU calls. Layouts are in uniforms.js. */
  packStepUniforms(opts?: TinyNedoStepOptions): { sim: ArrayBuffer; dat: ArrayBuffer };
  /** Pipeline and bind groups for each stage of step_sequence.js. */
  stepStages(): StepStages;
  /** Upload this step's uniforms and record its compute pass into `encoder`. */
  encodeStep(encoder: GPUCommandEncoder, opts?: TinyNedoStepOptions): void;
  /** Broadphase statistics so far, read back asynchronously (the steps do not wait for it). */
  readBroadphaseStats(): Promise<TinyNedoBroadphaseStats>;
  /**
   * Enlarges the pair buffers that overflowed or passed 3/4 of their capacity, to twice the largest
   * total. Waits for the submitted steps. Call it between scenes: within a scene, the step at which
   * the larger buffer takes effect would depend on readback timing, and so would the results.
   */
  growBroadphase(): Promise<{ grew: boolean; stats: TinyNedoBroadphaseStats }>;
}
