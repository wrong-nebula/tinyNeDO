/**
 * tinynedo-three — Drop-in 60 FPS WebGPU Neural Cloth & Soft-Body Physics
 * =========================================================================
 * Self-contained Three.js `WebGPURenderer` + TSL `StorageBufferAttribute`
 * adapter powered by Tiny-NeDO v3 (3-Level Multigrid V-Cycle, 26.8 KB FP16):
 *   - Zero external fetches by default (v3 weights + WGSL kernels embedded)
 *   - Converts ANY indexed `THREE.BufferGeometry` (Plane, glTF garment, cape,
 *     flag, drape) with automatic tangent `Dm^-1`, hinges, CSR & 3-level graph
 *   - Zero CPU-GPU readbacks: blits deformed positions & smooth normals GPU->GPU
 *     straight into Three.js `StorageBufferAttribute` buffers
 *   - High-level `TinyNedoPhysics` manager (matching `RapierPhysics` / `JoltPhysics`
 *     ergonomics) plus low-level `TinyNedoThreeCloth` & `TinyNedoWebGPUSolver`
 */

import { buildClothFromIndexedMesh, buildClothGrid, buildTetMesh } from "../../../mesh.js";
import { TinyNedoWebGPUSolver } from "../../../engine.js";
import { EMBEDDED_SHADERS, decodeEmbeddedV3Weights } from "./embedded_assets.js";

/**
 * Compute GPU smooth vertex normals directly from solver.posCurrBuf + facesBuf
 * (lock-free atomic accumulator from `shaders/normals.wgsl`).
 */
class GpuNormalsPass {
  constructor(device, numVerts, numFaces, posBuf, facesBuf, normalsWgsl) {
    this.device = device;
    this.numVerts = numVerts;
    this.numFaces = numFaces;
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;

    this.uniformBuf = device.createBuffer({ size: 16, usage: U });
    device.queue.writeBuffer(this.uniformBuf, 0, new Uint32Array([numVerts, numFaces, 0, 0]));
    this.accBuf = device.createBuffer({ size: Math.max(16, numVerts * 16), usage: S });
    this.normalBuf = device.createBuffer({ size: Math.max(16, numVerts * 16), usage: S });

    const mod = device.createShaderModule({ code: normalsWgsl });
    const cp = (entryPoint) =>
      device.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint } });
    this.pClear = cp("clear_normals");
    this.pAccum = cp("accum_normals");
    this.pFinal = cp("finalize_normals");

    const bg = (pipe, pairs) =>
      device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: pairs.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
      });
    this.bgClear = bg(this.pClear, [[0, this.uniformBuf], [3, this.accBuf]]);
    this.bgAccum = bg(this.pAccum, [[0, this.uniformBuf], [1, posBuf], [2, facesBuf], [3, this.accBuf]]);
    this.bgFinal = bg(this.pFinal, [[0, this.uniformBuf], [3, this.accBuf], [4, this.normalBuf]]);
  }

  encode(encoder) {
    const pass = encoder.beginComputePass();
    const wgV = Math.ceil(this.numVerts / 64);
    const wgF = Math.ceil(Math.max(this.numFaces, 1) / 64);
    pass.setPipeline(this.pClear); pass.setBindGroup(0, this.bgClear); pass.dispatchWorkgroups(wgV);
    if (this.numFaces > 0) {
      pass.setPipeline(this.pAccum); pass.setBindGroup(0, this.bgAccum); pass.dispatchWorkgroups(wgF);
    }
    pass.setPipeline(this.pFinal); pass.setBindGroup(0, this.bgFinal); pass.dispatchWorkgroups(wgV);
    pass.end();
  }

  dispose() {
    this.uniformBuf?.destroy();
    this.accBuf?.destroy();
    this.normalBuf?.destroy();
  }
}

/**
 * Create a TinyNedoWebGPUSolver directly from the embedded v3 26.8 KB FP16 weights
 * and embedded WGSL kernels (zero network fetches).
 */
export function createEmbeddedSolver(device, meshData, opts = {}) {
  const hasF16 = (opts.preferF16 ?? true) && device.features.has("shader-f16");
  const hasSubgroups = hasF16 && (opts.preferSubgroups ?? true) && device.features.has("subgroups");
  const weightBytes = decodeEmbeddedV3Weights(!hasF16);
  const nedo = hasSubgroups
    ? EMBEDDED_SHADERS.nedoF16Subgroups
    : hasF16
      ? EMBEDDED_SHADERS.nedoF16
      : EMBEDDED_SHADERS.nedoF32;

  return new TinyNedoWebGPUSolver(
    device,
    meshData,
    weightBytes,
    {
      physics: EMBEDDED_SHADERS.physics,
      tet: EMBEDDED_SHADERS.tet,
      nedo,
      superV3: EMBEDDED_SHADERS.superV3,
      dat: EMBEDDED_SHADERS.dat,
    },
    { hasF16, hasSubgroups }
  );
}

export class TinyNedoThreeCloth {
  constructor(solver, normalsPass, geometry, posStorageAttr, normStorageAttr, restLocalPositions) {
    this.solver = solver;
    this.normalsPass = normalsPass;
    this.geometry = geometry;
    this.posStorageAttr = posStorageAttr;
    this.normStorageAttr = normStorageAttr;
    this.restLocalPositions = restLocalPositions;
    this.pinBindings = []; // { vertexIndex, object3D, localOffset: [x,y,z] }
    this.pinTargetsArr = new Float32Array(solver.numVerts * 4);
    this.stepOptions = {
      substeps: 2,
      iterations: 6,
      mu: 28.0,
      ka: 28.0,
      warpScale: 1.0,
      weftScale: 1.0,
      wind: [0, 0, 0],
      windDrag: 0.0,
      windLift: 0.35,
      damping: 0.35,
      floorY: 0.0,
      enableEE: true,
    };
  }

  /**
   * Build a drop-in Tiny-NeDO v3 WebGPU cloth from ANY indexed `THREE.BufferGeometry`.
   * Uses embedded v3 weights & WGSL shaders by default (zero network fetches);
   * pass `opts.baseUrl` to load custom weights/shaders from a URL instead.
   *
   * @param {object} renderer Initialized Three.js `WebGPURenderer`
   * @param {object} THREE Three.js `three/webgpu` namespace
   * @param {object} TSL Three.js `three/tsl` namespace
   * @param {object} geometry Indexed `THREE.BufferGeometry`
   * @param {object} [opts]
   */
  static async fromBufferGeometry(renderer, THREE, TSL, geometry, opts = {}) {
    const device = renderer?.backend?.device;
    if (!device) {
      throw new Error("TinyNedoThreeCloth: call `await renderer.init()` before creating cloth.");
    }

    const posAttr = geometry.getAttribute("position");
    if (!posAttr) throw new Error("TinyNedoThreeCloth: geometry has no position attribute.");
    const N = posAttr.count;
    const rawPos = new Float32Array(N * 3);
    for (let i = 0; i < N; i++) {
      rawPos[i * 3 + 0] = posAttr.getX(i);
      rawPos[i * 3 + 1] = posAttr.getY(i);
      rawPos[i * 3 + 2] = posAttr.getZ(i);
    }

    let indices;
    const idxAttr = geometry.getIndex();
    if (idxAttr) {
      indices = new Uint32Array(idxAttr.array);
    } else {
      indices = new Uint32Array(N);
      for (let i = 0; i < N; i++) indices[i] = i;
      geometry.setIndex(new THREE.BufferAttribute(indices, 1));
    }

    const meshData = buildClothFromIndexedMesh(rawPos, indices, {
      density: opts.density ?? 0.24,
      kb: opts.kb ?? 1.1e-4,
      pinMask: opts.pinMask,
      layerId: opts.layerId ?? 0,
      clusterSize: opts.clusterSize ?? 16,
    });

    let solver;
    let normalsWgsl;
    if (opts.baseUrl) {
      [solver, normalsWgsl] = await Promise.all([
        TinyNedoWebGPUSolver.load(device, meshData, opts.baseUrl, {
          preferF16: opts.preferF16 ?? true,
          preferSubgroups: opts.preferSubgroups ?? true,
        }),
        fetch(`${opts.baseUrl}/shaders/normals.wgsl`, { cache: "no-store" }).then((r) => r.text()),
      ]);
    } else {
      solver = createEmbeddedSolver(device, meshData, {
        preferF16: opts.preferF16 ?? true,
        preferSubgroups: opts.preferSubgroups ?? true,
      });
      normalsWgsl = EMBEDDED_SHADERS.normals;
    }

    const normalsPass = new GpuNormalsPass(
      device, solver.numVerts, solver.numFaces, solver.posCurrBuf, solver.facesBuf, normalsWgsl
    );

    const initPos4 = new Float32Array(meshData.positions);
    const initNorm4 = new Float32Array(N * 4);
    for (let i = 0; i < N; i++) initNorm4[i * 4 + 2] = 1.0;

    const posStorageAttr = new THREE.StorageBufferAttribute(initPos4, 4);
    const normStorageAttr = new THREE.StorageBufferAttribute(initNorm4, 4);

    geometry.setAttribute("tinyNedoPos", posStorageAttr);
    geometry.setAttribute("tinyNedoNorm", normStorageAttr);
    geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 1, 0), 25.0);

    const instance = new TinyNedoThreeCloth(
      solver, normalsPass, geometry, posStorageAttr, normStorageAttr, rawPos
    );

    if (opts.mu !== undefined) instance.stepOptions.mu = opts.mu;
    if (opts.ka !== undefined) instance.stepOptions.ka = opts.ka;
    if (opts.damping !== undefined) instance.stepOptions.damping = opts.damping;
    if (opts.floorY !== undefined) instance.stepOptions.floorY = opts.floorY;
    if (opts.iterations !== undefined) instance.stepOptions.iterations = opts.iterations;
    if (opts.substeps !== undefined) instance.stepOptions.substeps = opts.substeps;
    if (opts.wind) instance.setWind(opts.wind[0], opts.wind[1], opts.wind[2], opts.windDrag ?? 0.25, opts.windLift ?? 0.16);
    if (opts.anisotropy) instance.setAnisotropy(opts.anisotropy[0], opts.anisotropy[1]);

    if (opts.material) {
      instance.bindMaterial(opts.material, TSL);
    }
    return instance;
  }

  /**
   * Wire a Three.js `MeshStandardNodeMaterial` / `MeshPhysicalNodeMaterial`
   * to read deformed positions & smooth normals straight from GPU storage buffers.
   */
  bindMaterial(material, TSL) {
    const N = this.solver.numVerts;
    const posNode = TSL.storage(this.posStorageAttr, "vec4", N).element(TSL.vertexIndex).xyz;
    const vertNorm = TSL.storage(this.normStorageAttr, "vec4", N).element(TSL.vertexIndex).xyz;
    const smoothNorm = typeof TSL.varying === "function" ? TSL.varying(vertNorm).normalize() : vertNorm.normalize();
    material.positionNode = posNode;
    if (typeof TSL.transformNormalToView === "function") {
      material.normalNode = TSL.transformNormalToView(smoothNorm);
    } else if (TSL.modelNormalMatrix) {
      material.normalNode = TSL.modelNormalMatrix.mul(smoothNorm).normalize();
    }
    material.needsUpdate = true;
    return material;
  }

  /**
   * Attach pinned cloth vertices to a moving Three.js `Object3D` or `THREE.Bone`.
   */
  attachVerticesToObject(vertexIndices, object3D, THREE) {
    object3D.updateWorldMatrix(true, false);
    const invMat = new THREE.Matrix4().copy(object3D.matrixWorld).invert();
    const tmp = new THREE.Vector3();
    for (const vi of vertexIndices) {
      tmp.set(
        this.restLocalPositions[vi * 3 + 0],
        this.restLocalPositions[vi * 3 + 1],
        this.restLocalPositions[vi * 3 + 2]
      ).applyMatrix4(invMat);
      this.pinBindings.push({ vertexIndex: vi, object3D, localOffset: [tmp.x, tmp.y, tmp.z] });
    }
  }

  setWind(vx, vy, vz, drag = 0.25, lift = 0.14) {
    this.stepOptions.wind = [vx, vy, vz];
    this.stepOptions.windDrag = drag;
    this.stepOptions.windLift = lift;
  }

  setAnisotropy(warpScale = 1.0, weftScale = 1.0) {
    this.stepOptions.warpScale = warpScale;
    this.stepOptions.weftScale = weftScale;
  }

  setSphereCollider(x, y, z, radius, vx = 0, vy = 0, vz = 0, stiffness = 5e4) {
    this.stepOptions.spherePos = [x, y, z, radius];
    this.stepOptions.sphereVel = [vx, vy, vz, stiffness];
  }

  setBoxCollider(pos, halfExtents, rotRows = [[1, 0, 0], [0, 1, 0], [0, 0, 1]], vel = [0, 0, 0]) {
    this.stepOptions.boxPos = [pos[0], pos[1], pos[2], 1.0];
    this.stepOptions.boxHalf = [halfExtents[0], halfExtents[1], halfExtents[2]];
    this.stepOptions.boxRot0 = rotRows[0];
    this.stepOptions.boxRot1 = rotRows[1];
    this.stepOptions.boxRot2 = rotRows[2];
    this.stepOptions.boxVel = vel;
  }

  setCapsules(capsules) {
    this.solver.setCapsules(capsules);
  }

  /**
   * Advance physics on GPU and zero-readback blit positions + normals to Three.js.
   */
  step(renderer, dt = 1 / 60, THREE = null, overrideOpts = {}) {
    const device = this.solver.device;

    if (this.pinBindings.length > 0 && THREE) {
      const v = new THREE.Vector3();
      this.pinTargetsArr.fill(0);
      for (const b of this.pinBindings) {
        b.object3D.updateWorldMatrix(true, false);
        v.set(b.localOffset[0], b.localOffset[1], b.localOffset[2]).applyMatrix4(b.object3D.matrixWorld);
        const o = b.vertexIndex * 4;
        this.pinTargetsArr[o + 0] = v.x;
        this.pinTargetsArr[o + 1] = v.y;
        this.pinTargetsArr[o + 2] = v.z;
        this.pinTargetsArr[o + 3] = 1.0;
      }
      this.solver.setPinTargets(this.pinTargetsArr);
    }

    const enc = device.createCommandEncoder();
    this.solver.encodeStep(enc, {
      ...this.stepOptions,
      ...overrideOpts,
      dt,
      usePinTargets: this.pinBindings.length > 0,
    });
    this.normalsPass.encode(enc);

    const backend = renderer?.backend;
    if (backend && typeof backend.get === "function") {
      const pData = backend.get(this.posStorageAttr);
      const nData = backend.get(this.normStorageAttr);
      const byteLen = this.solver.numVerts * 16;
      if (pData?.buffer) enc.copyBufferToBuffer(this.solver.posCurrBuf, 0, pData.buffer, 0, byteLen);
      if (nData?.buffer) enc.copyBufferToBuffer(this.normalsPass.normalBuf, 0, nData.buffer, 0, byteLen);
    }

    device.queue.submit([enc.finish()]);
  }

  dispose() {
    this.normalsPass?.dispose();
    this.solver?.posCurrBuf?.destroy();
    this.solver?.velCurrBuf?.destroy();
    this.solver?.inertialBuf?.destroy();
    this.solver?.candidateBuf?.destroy();
    this.solver?.gradBuf?.destroy();
    this.solver?.gradAccBuf?.destroy();
    this.solver?.rawGradBuf?.destroy();
    this.solver?.lastGradBuf?.destroy();
    this.solver?.lastUpdateBuf?.destroy();
    this.solver?.updateOutBuf?.destroy();
    this.solver?.pinTargetsBuf?.destroy();
  }
}

/**
 * High-level Three.js Physics Manager modeled after `RapierPhysics` / `JoltPhysics`.
 * Manages multiple cloth meshes, tracked Three.js sphere/capsule colliders, wind,
 * and zero-readback GPU stepping.
 */
export async function TinyNedoPhysics(renderer, THREE, TSL, options = {}) {
  const device = renderer?.backend?.device;
  if (!device) {
    throw new Error("TinyNedoPhysics: initialize Three.js WebGPURenderer (`await renderer.init()`) first.");
  }

  const cloths = [];
  const colliders = []; // { object3D, type: 'sphere'|'capsule'|'box', radius, height, halfExtents, prevPos }
  const tmpPos = new THREE.Vector3();
  const tmpQuat = new THREE.Quaternion();
  const tmpScale = new THREE.Vector3();
  const tmpUp = new THREE.Vector3();
  const tmpMat3 = new THREE.Matrix3();

  function buildPinMask(geometry, opts) {
    if (opts.pinMask) return opts.pinMask;
    const pos = geometry.getAttribute("position");
    let minX = Infinity, maxX = -Infinity;
    let minY = Infinity, maxY = -Infinity;
    let minZ = Infinity, maxZ = -Infinity;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
      if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
    }
    const eps = opts.pinTolerance ?? 1e-3;
    if (opts.pinTop) {
      return (_x, y) => y >= maxY - eps;
    }
    if (opts.pinCorners) {
      const isHorizontal = (maxZ - minZ) >= (maxY - minY);
      if (isHorizontal) {
        return (x, _y, z) => (x <= minX + eps || x >= maxX - eps) && (z <= minZ + eps || z >= maxZ - eps);
      }
      return (x, y) => y >= maxY - eps && (x <= minX + eps || x >= maxX - eps);
    }
    return undefined;
  }

  async function addCloth(mesh, opts = {}) {
    mesh.updateWorldMatrix(true, false);
    const geom = mesh.geometry;
    // Bake initial world transform into geometry so world-space GPU positions align 1:1
    if (!mesh.matrixWorld.equals(new THREE.Matrix4())) {
      geom.applyMatrix4(mesh.matrixWorld);
      mesh.position.set(0, 0, 0);
      mesh.rotation.set(0, 0, 0);
      mesh.scale.set(1, 1, 1);
      mesh.updateMatrix();
      mesh.updateWorldMatrix(true, false);
    }
    mesh.frustumCulled = false;

    const pinMask = buildPinMask(geom, opts);
    const cloth = await TinyNedoThreeCloth.fromBufferGeometry(renderer, THREE, TSL, geom, {
      ...options,
      ...opts,
      pinMask,
      material: opts.material ?? mesh.material,
    });

    if (opts.attachTo) {
      const pos = geom.getAttribute("position");
      const indices = [];
      for (let i = 0; i < pos.count; i++) {
        if (typeof pinMask === "function" && pinMask(pos.getX(i), pos.getY(i), pos.getZ(i), i)) {
          indices.push(i);
        }
      }
      if (indices.length > 0) cloth.attachVerticesToObject(indices, opts.attachTo, THREE);
    }

    cloths.push(cloth);
    return cloth;
  }

  function addCollider(object3D, opts = {}) {
    object3D.updateWorldMatrix(true, false);
    object3D.matrixWorld.decompose(tmpPos, tmpQuat, tmpScale);
    const gParams = object3D.geometry?.parameters ?? {};
    let type = opts.type;
    if (!type) {
      const gType = object3D.geometry?.type ?? "";
      if (gType.includes("Capsule")) type = "capsule";
      else if (gType.includes("Box")) type = "box";
      else type = "sphere";
    }
    const entry = {
      object3D,
      type,
      radius: opts.radius ?? (gParams.radius ?? 0.25) * Math.max(tmpScale.x, tmpScale.y, tmpScale.z),
      height: opts.height ?? (gParams.length ?? 0.4) * tmpScale.y,
      halfExtents: opts.halfExtents ?? [
        ((gParams.width ?? 0.4) * tmpScale.x) * 0.5,
        ((gParams.height ?? 0.4) * tmpScale.y) * 0.5,
        ((gParams.depth ?? 0.4) * tmpScale.z) * 0.5,
      ],
      prevPos: tmpPos.clone(),
    };
    colliders.push(entry);
    return entry;
  }

  function setWind(vx, vy, vz, drag = 0.25, lift = 0.16) {
    for (const c of cloths) c.setWind(vx, vy, vz, drag, lift);
  }

  function step(dt = 1 / 60) {
    const invDt = dt > 1e-6 ? 1.0 / dt : 60.0;
    const capsules = [];
    let primarySphere = null;
    let primaryBox = null;

    for (const col of colliders) {
      col.object3D.updateWorldMatrix(true, false);
      col.object3D.matrixWorld.decompose(tmpPos, tmpQuat, tmpScale);
      const vx = (tmpPos.x - col.prevPos.x) * invDt;
      const vy = (tmpPos.y - col.prevPos.y) * invDt;
      const vz = (tmpPos.z - col.prevPos.z) * invDt;
      col.prevPos.copy(tmpPos);

      if (col.type === "sphere" && !primarySphere) {
        primarySphere = [tmpPos.x, tmpPos.y, tmpPos.z, col.radius, vx, vy, vz];
      } else if (col.type === "box" && !primaryBox) {
        tmpMat3.setFromMatrix4(col.object3D.matrixWorld);
        const e = tmpMat3.elements;
        primaryBox = {
          pos: [tmpPos.x, tmpPos.y, tmpPos.z],
          half: col.halfExtents,
          rot: [[e[0], e[3], e[6]], [e[1], e[4], e[7]], [e[2], e[5], e[8]]],
          vel: [vx, vy, vz],
        };
      } else {
        tmpUp.set(0, col.type === "sphere" ? 0.001 : col.height * 0.5, 0).applyQuaternion(tmpQuat);
        capsules.push({
          a: [tmpPos.x - tmpUp.x, tmpPos.y - tmpUp.y, tmpPos.z - tmpUp.z],
          b: [tmpPos.x + tmpUp.x, tmpPos.y + tmpUp.y, tmpPos.z + tmpUp.z],
          radius: col.radius,
          vel: [vx, vy, vz],
        });
      }
    }

    for (const cloth of cloths) {
      if (primarySphere) {
        cloth.setSphereCollider(
          primarySphere[0], primarySphere[1], primarySphere[2], primarySphere[3],
          primarySphere[4], primarySphere[5], primarySphere[6]
        );
      }
      if (primaryBox) {
        cloth.setBoxCollider(primaryBox.pos, primaryBox.half, primaryBox.rot, primaryBox.vel);
      }
      if (capsules.length > 0) cloth.setCapsules(capsules);
      cloth.step(renderer, dt, THREE);
    }
  }

  function dispose() {
    for (const cloth of cloths) cloth.dispose();
    cloths.length = 0;
    colliders.length = 0;
  }

  return {
    addCloth,
    addCollider,
    setWind,
    step,
    dispose,
    cloths,
    colliders,
  };
}

export {
  buildClothFromIndexedMesh,
  buildClothGrid,
  buildTetMesh,
  TinyNedoWebGPUSolver,
  EMBEDDED_SHADERS,
  decodeEmbeddedV3Weights,
};
