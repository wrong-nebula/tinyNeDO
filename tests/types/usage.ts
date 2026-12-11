// Compile-only usage of the declarations (npx tsc -p tests/types); never run. The line after
// each ts-expect-error directive must fail to compile, or tsc reports the directive as unused.
import { TinyNedoWebGPUSolver } from "../../engine.js";
import type { TinyNedoMeshData, TinyNedoShaderSources, TinyNedoStepOptions } from "../../engine.js";
import { encodeSubsteps, STEP_HOOKS, STEP_STAGES } from "../../step_sequence.js";
import type { StepPlan, StepStages } from "../../step_sequence.js";
import { DAT_PARAMS, SIM_PARAMS, packUniforms } from "../../uniforms.js";
import * as src from "../../packages/three/src/index.js";
import * as pkg from "../../packages/three/dist/index.js";
import type * as THREE from "three/webgpu";

declare const device: GPUDevice;
declare const mesh: TinyNedoMeshData;
declare const shaders: TinyNedoShaderSources;
declare const encoder: GPUCommandEncoder;
declare const renderer: THREE.WebGPURenderer;
declare const threeNs: typeof THREE;
declare const geometry: THREE.BufferGeometry;
declare const clothMesh: THREE.Mesh;
declare const material: THREE.Material;

export async function engineApi(): Promise<void> {
  // Weights as an ArrayBuffer or a typed array (packages/three passes Uint8Array or Float32Array).
  const a = new TinyNedoWebGPUSolver(device, mesh, new ArrayBuffer(13384 * 2), shaders, { hasF16: true });
  const b = new TinyNedoWebGPUSolver(device, mesh, new Float32Array(13384), shaders);
  const c: TinyNedoWebGPUSolver = await TinyNedoWebGPUSolver.load(device, mesh, "./", { preferF16: false });

  const opts: TinyNedoStepOptions = {
    substeps: 4,
    wind: [1, 0, 0],
    boxRot2: [0, 0, 1],
    capsules: [{ a: [0, 0, 0], b: [0, 1, 0], radius: 0.1 }],
  };
  a.encodeStep(encoder, opts);
  const contact: pkg.TinyNedoContactPass = {
    gradient: pass => pass.dispatchWorkgroups(1),
    project: pass => pass.dispatchWorkgroups(1),
  };
  a.encodeStep(encoder, { contactPasses: [contact] });
  const accumulator: GPUBuffer = a.gradAccBuf;
  void accumulator;
  // @ts-expect-error a contact pass requires both callbacks
  a.encodeStep(encoder, { contactPasses: [{ gradient() {} }] });
  const { sim, dat }: { sim: ArrayBuffer; dat: ArrayBuffer } = b.packStepUniforms(opts);
  const ee: boolean = c.eeEnabled({ enableEE: false });
  const faces: GPUBuffer = a.facesBuf;
  const v3: boolean = a.isV3 && b.hasF16 && c.hasSubgroups;
  a.setCapsules([]);
  a.setPinTargets(new Float32Array(a.numVerts * 4));

  // stepStages() plugs into encodeSubsteps.
  const stages: StepStages = a.stepStages();
  const plan: StepPlan = {
    verts: a.numVerts, faces: a.numFaces, hinges: a.numHinges, edges: a.numEdges, tets: a.numTets,
    clusters: a.numClusters, supers: a.numSupers, substeps: 1, iterations: 1, broadphaseEvery: 4,
    buckets: a.broadphase.tableSize, enableEE: ee, indirect: a.indirectBuf, rebuildArgs: a.broadphase.rebuildArgs,
  };
  const [pipeline, bindGroups] = stages.prepare ?? [];
  encodeSubsteps(encoder.beginComputePass(), stages, plan, {
    afterContact: (dispatch) => {
      if (pipeline && bindGroups) dispatch(pipeline, bindGroups, 1);
    },
  });
  const names: readonly string[] = [...STEP_STAGES, ...STEP_HOOKS];
  const sizes: number[] = [a.broadphase.vtCapacity, SIM_PARAMS.size, DAT_PARAMS.size, packUniforms(SIM_PARAMS, {}).byteLength];
  const stats: Promise<number> = a.readBroadphaseStats().then((s) => s.vt.maxTotal + s.ee.overflows);
  void stats;
  void [sim, dat, faces, v3, names, sizes];

  // @ts-expect-error buffers are read-only
  a.facesBuf = faces;
  // @ts-expect-error pipelines are private
  void a.pPrepare;
  // @ts-expect-error options are typed
  a.encodeStep(encoder, { substeps: "4" });
  // @ts-expect-error no such option
  a.encodeStep(encoder, { substep: 4 });
  // @ts-expect-error weights are bytes
  void new TinyNedoWebGPUSolver(device, mesh, [1, 2, 3], shaders);
  // @ts-expect-error the mesh needs its fine-level CSR
  void new TinyNedoWebGPUSolver(device, { ...mesh, csrRowPtr: undefined }, new ArrayBuffer(0), shaders);
}

export async function packageApi(): Promise<void> {
  // The source entry re-exports engine.js's solver, so its types are engine.d.ts's.
  const fromSrc: TinyNedoWebGPUSolver = src.createEmbeddedSolver(device, mesh);

  const grid: pkg.TinyNedoMeshData = pkg.buildClothGrid(32, 32, 1, 1, { plane: "xz", pinTop: true });
  const tets: pkg.TinyNedoMeshData = pkg.buildTetMesh(new Float32Array(12), new Uint32Array(4));
  const solver: pkg.TinyNedoWebGPUSolver = pkg.createEmbeddedSolver(device, grid, { preferF16: true });
  const weights: Uint8Array | Float32Array = pkg.decodeEmbeddedV3Weights(true);
  const direct = new pkg.TinyNedoWebGPUSolver(device, tets, weights, {
    physics: pkg.EMBEDDED_SHADERS.physics,
    tet: pkg.EMBEDDED_SHADERS.tet,
    nedo: pkg.EMBEDDED_SHADERS.nedo,
    dat: pkg.EMBEDDED_SHADERS.dat,
  });
  solver.encodeStep(encoder, { floorY: -1 });
  const stages = direct.stepStages();

  const cloth = await pkg.TinyNedoThreeCloth.fromBufferGeometry(renderer, threeNs, {}, geometry, { iterations: 8 });
  cloth.stepOptions = { ...cloth.stepOptions, gravity: -9.81 };
  cloth.step(renderer, 1 / 60, null, { substeps: 2 });
  const capsule: pkg.CapsuleCollider = { a: [0, 0, 0], b: [0, 1, 0], radius: 0.05 };
  cloth.setCapsules([capsule]);
  const bound: THREE.Material = cloth.bindMaterial(material, {});
  const attr: THREE.StorageBufferAttribute = cloth.posStorageAttr;
  const own: pkg.TinyNedoWebGPUSolver = cloth.solver;

  const physics = await pkg.TinyNedoPhysics(renderer, threeNs, {}, { substeps: 4 });
  const added: pkg.TinyNedoThreeCloth = await physics.addCloth(clothMesh, { attachTo: clothMesh });
  physics.addCollider(clothMesh, { type: "sphere", radius: 0.2 });
  physics.step(1 / 60);
  physics.dispose();
  void [fromSrc, stages, bound, attr, own, added];

  // The step-sequence internals of the bundle are not exports.
  // @ts-expect-error not exported
  void pkg.encodeSubsteps;
  // @ts-expect-error not exported
  void pkg.HASH_TABLE_SIZE;
  // @ts-expect-error not exported
  type Plan = pkg.StepPlan;
  // @ts-expect-error no such option
  cloth.step(renderer, 1 / 60, null, { substep: 2 });
  // @ts-expect-error a mesh is not a material
  cloth.bindMaterial(clothMesh, {});
}
