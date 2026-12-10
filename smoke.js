// ============================================================================
// Tiny-NeDO v3 — Live 2D & 3D WebGPU Eulerian Smoke Solver & Renderer
// ============================================================================
// Reuses the exact compiled Tiny-NeDO v3 3-level V-cycle compute pipelines
// (`tiny_nedo_v2*.wgsl` + `tiny_nedo_v3_super.wgsl`) with the 26.8 KB jointly
// fine-tuned smoke weights (`weights/tiny_nedo_v3_smoke_joint_w32.{f16,f32}.bin`).
// ============================================================================

const WG_SIZE = 64;
const INIT_LOG_SCALE = Math.log(0.1);

function buildGridCsr(nx, ny, nz) {
  const N = nx * ny * nz;
  const is3d = nz > 1;
  const rowPtr = new Uint32Array(N + 1);
  const nbrs = [];
  const idx = (x, y, z) => (z * ny + y) * nx + x;
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const i = idx(x, y, z);
        rowPtr[i] = nbrs.length;
        nbrs.push(i);
        if (x > 0) nbrs.push(idx(x - 1, y, z));
        if (x + 1 < nx) nbrs.push(idx(x + 1, y, z));
        if (y > 0) nbrs.push(idx(x, y - 1, z));
        if (y + 1 < ny) nbrs.push(idx(x, y + 1, z));
        if (is3d) {
          if (z > 0) nbrs.push(idx(x, y, z - 1));
          if (z + 1 < nz) nbrs.push(idx(x, y, z + 1));
        }
      }
    }
  }
  rowPtr[N] = nbrs.length;
  return { rowPtr, nbrs: new Uint32Array(nbrs) };
}

/**
 * Builds the exact 3-level V-cycle grid hierarchy matching `train/finetune_smoke.py`:
 *   - 2D (nz = 1): 4-neighbor fine -> 4x4 L1 clusters (N/16) -> 4x4 L2 supers (N/256)
 *   - 3D (nz > 1): 6-neighbor fine -> 2x2x2 L1 clusters (N/8) -> 2x2x2 L2 supers (N/64)
 */
export function buildSmokeThreeLevelGraph(nx, ny, nz) {
  const N = nx * ny * nz;
  const is3d = nz > 1;
  const fine = buildGridCsr(nx, ny, nz);

  const step = is3d ? 2 : 4;
  const cnx = Math.ceil(nx / step);
  const cny = Math.ceil(ny / step);
  const cnz = is3d ? Math.ceil(nz / step) : 1;
  const C = cnx * cny * cnz;

  const clusterId = new Uint32Array(N);
  const clusterCounts = new Uint32Array(C);
  for (let z = 0; z < nz; z++) {
    const cz = is3d ? (z >> 1) : 0;
    for (let y = 0; y < ny; y++) {
      const cy = Math.floor(y / step);
      for (let x = 0; x < nx; x++) {
        const cx = Math.floor(x / step);
        const i = (z * ny + y) * nx + x;
        const cid = (cz * cny + cy) * cnx + cx;
        clusterId[i] = cid;
        clusterCounts[cid]++;
      }
    }
  }
  const clusterInv = new Float32Array(C);
  for (let c = 0; c < C; c++) clusterInv[c] = 1.0 / Math.max(clusterCounts[c], 1);
  const coarse = buildGridCsr(cnx, cny, cnz);

  const snx = Math.ceil(cnx / step);
  const sny = Math.ceil(cny / step);
  const snz = is3d ? Math.ceil(cnz / step) : 1;
  const S2 = snx * sny * snz;

  const superId = new Uint32Array(C);
  const superCounts = new Uint32Array(S2);
  for (let cz = 0; cz < cnz; cz++) {
    const sz = is3d ? (cz >> 1) : 0;
    for (let cy = 0; cy < cny; cy++) {
      const sy = Math.floor(cy / step);
      for (let cx = 0; cx < cnx; cx++) {
        const sx = Math.floor(cx / step);
        const c = (cz * cny + cy) * cnx + cx;
        const sid = (sz * sny + sy) * snx + sx;
        superId[c] = sid;
        superCounts[sid]++;
      }
    }
  }
  const superInv = new Float32Array(S2);
  for (let s = 0; s < S2; s++) superInv[s] = 1.0 / Math.max(superCounts[s], 1);
  const sup = buildGridCsr(snx, sny, snz);

  return {
    nx, ny, nz, N, C, S2, is3d,
    fineRowPtr: fine.rowPtr, fineNbrs: fine.nbrs,
    clusterId, clusterInv,
    coarseRowPtr: coarse.rowPtr, coarseNbrs: coarse.nbrs,
    superId, superInv,
    superRowPtr: sup.rowPtr, superNbrs: sup.nbrs,
  };
}

export class SmokeSolver {
  constructor(device, format, nedoPipelines, smokeWeightBytes, hasF16, simWgsl, renderWgsl) {
    this.device = device;
    this.format = format;
    this.np = nedoPipelines;
    this.hasF16 = hasF16;

    const mSim = device.createShaderModule({ label: "smoke_sim", code: simWgsl });
    const mRend = device.createShaderModule({ label: "smoke_render", code: renderWgsl });
    this._shaderModules = [
      ["smoke_sim.wgsl", mSim],
      ["smoke_render.wgsl", mRend],
    ];

    const cp = (entryPoint) =>
      device.createComputePipeline({ label: entryPoint, layout: "auto", compute: { module: mSim, entryPoint } });

    this.pMasks = cp("smoke_build_masks");
    this.pAdvect = cp("smoke_advect_forces");
    this.pVort = cp("smoke_vorticity");
    this.pConfine = cp("smoke_confine");
    this.pDiv = cp("smoke_divergence");
    this.pPoissonGrad = cp("smoke_poisson_grad");
    this.pApplyUpdate = cp("smoke_apply_update");
    this.pProject = cp("smoke_project");

    this.pRender2D = device.createRenderPipeline({
      label: "smoke_render_2d",
      layout: "auto",
      vertex: { module: mRend, entryPoint: "vs_fullscreen" },
      fragment: { module: mRend, entryPoint: "fs_smoke_2d", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
    });
    this.pRender3D = device.createRenderPipeline({
      label: "smoke_render_3d",
      layout: "auto",
      vertex: { module: mRend, entryPoint: "vs_fullscreen" },
      fragment: { module: mRend, entryPoint: "fs_smoke_3d", targets: [{ format }] },
      primitive: { topology: "triangle-list" },
    });

    this.weightsBuf = this._makeBuf(new Uint8Array(smokeWeightBytes), GPUBufferUsage.STORAGE);
    this.paramsBuf = device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.rendUniformBuf = device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.nedoUniformBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.superUniformBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    this.mode = "smoke2d";
    this.grid = null;
    this.simTime = 0;
    this.obs = { x: 0.5, y: 0.48, z: 0.5, r: 0.085 };
    this.brush = { active: false, x: 0.5, y: 0.5, z: 0.5, vx: 0, vy: 0, vz: 0, r: 0.055 };
    this._ownedBufs = [];
  }

  _makeBuf(typedArr, usage) {
    const size = Math.max(16, Math.ceil(typedArr.byteLength / 4) * 4);
    const buf = this.device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(buf, 0, typedArr);
    return buf;
  }

  _allocZero(bytes, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC) {
    const buf = this.device.createBuffer({ size: Math.max(16, bytes), usage });
    this._ownedBufs.push(buf);
    return buf;
  }

  loadMode(mode) {
    for (const b of this._ownedBufs) b.destroy();
    this._ownedBufs = [];

    this.mode = mode;
    this.simTime = 0;
    const is3d = mode === "smoke3d";
    const nx = is3d ? 32 : 128;
    const ny = is3d ? 32 : 128;
    const nz = is3d ? 32 : 1;

    this.obs = is3d
      ? { x: 0.5, y: 0.48, z: 0.5, r: 0.125 }
      : { x: 0.5, y: 0.48, z: 0.5, r: 0.082 };
    this.brush = { active: false, x: 0.5, y: 0.5, z: 0.5, vx: 0, vy: 0, vz: 0, r: is3d ? 0.11 : 0.052 };

    const g = buildSmokeThreeLevelGraph(nx, ny, nz);
    this.grid = g;

    const N = g.N;
    const C = g.C;
    const S2 = g.S2;
    const rp = Math.ceil(N / WG_SIZE);
    this.reduceParts = rp;

    this.device.queue.writeBuffer(this.nedoUniformBuf, 0, new Uint32Array([N, rp, C, 0]));
    this.device.queue.writeBuffer(this.superUniformBuf, 0, new Uint32Array([C, S2, this.hasF16 ? 1 : 0, 0]));

    const mkStatic = (arr) => {
      const b = this._makeBuf(arr, GPUBufferUsage.STORAGE);
      this._ownedBufs.push(b);
      return b;
    };

    this.csrRowBuf = mkStatic(g.fineRowPtr);
    this.csrNbrBuf = mkStatic(g.fineNbrs);
    this.clusterIdBuf = mkStatic(g.clusterId);
    this.clusterInvBuf = mkStatic(g.clusterInv);
    this.coarseRowBuf = mkStatic(g.coarseRowPtr);
    this.coarseNbrBuf = mkStatic(g.coarseNbrs);
    this.superIdBuf = mkStatic(g.superId);
    this.superInvBuf = mkStatic(g.superInv);
    this.superRowBuf = mkStatic(g.superRowPtr);
    this.superNbrBuf = mkStatic(g.superNbrs);

    // Fluid state buffers
    this.cellFlagsBuf = this._allocZero(N * 4);
    this.velABuf = this._allocZero(N * 16);
    this.velBBuf = this._allocZero(N * 16);
    this.fieldABuf = this._allocZero(N * 16);
    this.fieldBBuf = this._allocZero(N * 16);
    this.vortBuf = this._allocZero(N * 16);
    this.pressureBuf = this._allocZero(N * 4);
    this.rhsBuf = this._allocZero(N * 4);

    // Tiny-NeDO v3 state & scratch buffers
    this.gradBuf = this._allocZero(N * 16);
    this.rawGradBuf = this._allocZero(N * 16);
    this.lastGradBuf = this._allocZero(N * 16);
    this.lastUpdateBuf = this._allocZero(N * 16);
    this.updateOutBuf = this._allocZero(N * 16);
    this.logScaleBuf = this._allocZero(32);

    this.reduceStatsBuf = this._allocZero(rp * 16);
    this.h0Buf = this._allocZero(N * 32 * 4);
    this.vBuf = this._allocZero(N * 32 * 4);
    this.dirBuf = this._allocZero(N * 16);
    this.poolAccBuf = this._allocZero(32 * 4);
    this.coarseAccBuf = this._allocZero(C * 32 * 4);
    this.coarseHBuf = this._allocZero(C * 32 * 4);
    this.coarseOutBuf = this._allocZero(C * 32 * 4);
    this.superAccBuf = this._allocZero(S2 * 32 * 4);
    this.superHBuf = this._allocZero(S2 * 32 * 4);
    this.superOutBuf = this._allocZero(S2 * 32 * 4);

    const dev = this.device;
    const bgAuto = (pipe, grp, pairs) =>
      dev.createBindGroup({
        layout: pipe.getBindGroupLayout(grp),
        entries: pairs.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
      });

    const np = this.np;
    this.bg = {
      masks: [bgAuto(this.pMasks, 0, [[0, this.paramsBuf], [1, this.cellFlagsBuf]])],
      advect: [bgAuto(this.pAdvect, 0, [
        [0, this.paramsBuf], [1, this.cellFlagsBuf],
        [2, this.velABuf], [3, this.velBBuf], [4, this.fieldABuf], [5, this.fieldBBuf],
      ])],
      vort: [bgAuto(this.pVort, 0, [[0, this.paramsBuf], [1, this.cellFlagsBuf], [3, this.velBBuf], [6, this.vortBuf]])],
      confine: [bgAuto(this.pConfine, 0, [
        [0, this.paramsBuf], [1, this.cellFlagsBuf], [2, this.velABuf], [3, this.velBBuf], [6, this.vortBuf],
      ])],
      div: [
        bgAuto(this.pDiv, 0, [[0, this.paramsBuf], [1, this.cellFlagsBuf], [2, this.velABuf]]),
        bgAuto(this.pDiv, 1, [[0, this.pressureBuf], [1, this.rhsBuf], [4, this.lastGradBuf], [5, this.lastUpdateBuf], [7, this.logScaleBuf]]),
      ],
      poissonGrad: [
        bgAuto(this.pPoissonGrad, 0, [[0, this.paramsBuf], [1, this.cellFlagsBuf]]),
        bgAuto(this.pPoissonGrad, 1, [[0, this.pressureBuf], [1, this.rhsBuf], [2, this.gradBuf]]),
      ],
      applyUpdate: [
        bgAuto(this.pApplyUpdate, 0, [[0, this.paramsBuf], [1, this.cellFlagsBuf]]),
        bgAuto(this.pApplyUpdate, 1, [
          [0, this.pressureBuf], [3, this.rawGradBuf], [4, this.lastGradBuf],
          [5, this.lastUpdateBuf], [6, this.updateOutBuf], [7, this.logScaleBuf],
        ]),
      ],
      project: [
        bgAuto(this.pProject, 0, [[0, this.paramsBuf], [1, this.cellFlagsBuf], [2, this.velABuf], [3, this.velBBuf]]),
        bgAuto(this.pProject, 1, [[0, this.pressureBuf]]),
      ],

      // Exact unmodified Tiny-NeDO v3 3-level V-cycle bind groups
      nedoReduce: [
        bgAuto(np.pNedoReduce, 0, [[0, this.nedoUniformBuf]]),
        bgAuto(np.pNedoReduce, 1, [[0, this.gradBuf], [1, this.rawGradBuf]]),
        bgAuto(np.pNedoReduce, 2, [[0, this.reduceStatsBuf], [4, this.poolAccBuf], [5, this.coarseAccBuf]]),
      ],
      nedoEncode: [
        bgAuto(np.pNedoEncode, 0, [[0, this.nedoUniformBuf], [1, this.weightsBuf]]),
        bgAuto(np.pNedoEncode, 1, [[1, this.rawGradBuf], [2, this.lastGradBuf], [3, this.lastUpdateBuf], [4, this.logScaleBuf]]),
        bgAuto(np.pNedoEncode, 2, [[0, this.reduceStatsBuf], [1, this.h0Buf], [2, this.vBuf]]),
      ],
      nedoRestrict: [
        bgAuto(np.pNedoRestrict, 0, [[0, this.nedoUniformBuf], [4, this.clusterIdBuf]]),
        bgAuto(np.pNedoRestrict, 1, []),
        bgAuto(np.pNedoRestrict, 2, [[2, this.vBuf], [5, this.coarseAccBuf]]),
      ],
      nedoCoarse1: [
        bgAuto(np.pNedoCoarse1, 0, [[0, this.nedoUniformBuf], [1, this.weightsBuf], [5, this.clusterInvBuf], [6, this.coarseRowBuf], [7, this.coarseNbrBuf]]),
        bgAuto(np.pNedoCoarse1, 1, []),
        bgAuto(np.pNedoCoarse1, 2, [[5, this.coarseAccBuf], [6, this.coarseHBuf]]),
      ],
      superClear: [
        bgAuto(np.pSuperClear, 0, [[0, this.superUniformBuf]]),
        bgAuto(np.pSuperClear, 1, [[1, this.superAccBuf]]),
      ],
      superRestrict: [
        bgAuto(np.pSuperRestrict, 0, [[0, this.superUniformBuf], [2, this.superIdBuf]]),
        bgAuto(np.pSuperRestrict, 1, [[0, this.coarseHBuf], [1, this.superAccBuf]]),
      ],
      superHop1: [
        bgAuto(np.pSuperHop1, 0, [[0, this.superUniformBuf], [1, this.weightsBuf], [3, this.superInvBuf], [4, this.superRowBuf], [5, this.superNbrBuf]]),
        bgAuto(np.pSuperHop1, 1, [[1, this.superAccBuf], [2, this.superHBuf]]),
      ],
      superHop2: [
        bgAuto(np.pSuperHop2, 0, [[0, this.superUniformBuf], [1, this.weightsBuf], [4, this.superRowBuf], [5, this.superNbrBuf]]),
        bgAuto(np.pSuperHop2, 1, [[2, this.superHBuf], [3, this.superOutBuf]]),
      ],
      superProlong: [
        bgAuto(np.pSuperProlong, 0, [[0, this.superUniformBuf], [2, this.superIdBuf]]),
        bgAuto(np.pSuperProlong, 1, [[0, this.coarseHBuf], [3, this.superOutBuf]]),
      ],
      nedoCoarse2: [
        bgAuto(np.pNedoCoarse2, 0, [[0, this.nedoUniformBuf], [1, this.weightsBuf], [6, this.coarseRowBuf], [7, this.coarseNbrBuf]]),
        bgAuto(np.pNedoCoarse2, 1, []),
        bgAuto(np.pNedoCoarse2, 2, [[6, this.coarseHBuf], [7, this.coarseOutBuf]]),
      ],
      nedoProlong: [
        bgAuto(np.pNedoProlong, 0, [[0, this.nedoUniformBuf], [4, this.clusterIdBuf]]),
        bgAuto(np.pNedoProlong, 1, []),
        bgAuto(np.pNedoProlong, 2, [[1, this.h0Buf], [7, this.coarseOutBuf]]),
      ],
      nedoUpdate: [
        bgAuto(np.pNedoUpdate, 0, [[0, this.nedoUniformBuf], [1, this.weightsBuf], [2, this.csrRowBuf], [3, this.csrNbrBuf]]),
        bgAuto(np.pNedoUpdate, 1, []),
        bgAuto(np.pNedoUpdate, 2, [[1, this.h0Buf], [2, this.vBuf], [3, this.dirBuf], [4, this.poolAccBuf]]),
      ],
      nedoFinish: [
        bgAuto(np.pNedoFinish, 0, [[0, this.nedoUniformBuf], [1, this.weightsBuf]]),
        bgAuto(np.pNedoFinish, 1, [[1, this.rawGradBuf], [4, this.logScaleBuf], [5, this.updateOutBuf]]),
        bgAuto(np.pNedoFinish, 2, [[3, this.dirBuf], [4, this.poolAccBuf]]),
      ],

      render2D: bgAuto(this.pRender2D, 0, [[0, this.rendUniformBuf], [1, this.fieldABuf], [2, this.velABuf]]),
      render3D: bgAuto(this.pRender3D, 0, [[0, this.rendUniformBuf], [1, this.fieldABuf]]),
    };
  }

  _uploadParams(windSpeed) {
    const g = this.grid;
    const is3d = g.is3d;
    const buf = new ArrayBuffer(128);
    const u32 = new Uint32Array(buf);
    const f32 = new Float32Array(buf);

    u32[0] = g.nx;
    u32[1] = g.ny;
    u32[2] = g.nz;
    u32[3] = g.N;

    f32[4] = is3d ? 0.52 : 0.72;     // dt in cell-steps
    f32[5] = is3d ? 0.72 : 0.85;     // buoyancy
    f32[6] = is3d ? 0.92 : 0.55;     // vorticity confinement
    f32[7] = is3d ? 0.976 : 0.994;   // smoke dissipation

    f32[8] = this.simTime;
    f32[9] = windSpeed;
    f32[10] = INIT_LOG_SCALE;
    u32[11] = is3d ? 1 : 0;

    f32[12] = this.obs.x;
    f32[13] = this.obs.y;
    f32[14] = this.obs.z;
    f32[15] = this.obs.r;

    f32[16] = this.brush.x;
    f32[17] = this.brush.y;
    f32[18] = this.brush.z;
    f32[19] = this.brush.active ? 1.0 : 0.0;

    f32[20] = this.brush.vx;
    f32[21] = this.brush.vy;
    f32[22] = this.brush.vz;
    f32[23] = this.brush.r;

    this.device.queue.writeBuffer(this.paramsBuf, 0, buf);
  }

  step(encoder, iterations, windSpeed) {
    this.simTime += 1.0 / 60.0;
    this._uploadParams(windSpeed);

    const g = this.grid;
    const wgN = Math.ceil(g.N / WG_SIZE);
    const wgC = Math.ceil(g.C / WG_SIZE);
    const wgS = Math.ceil(g.S2 / WG_SIZE);
    const wgSClr = Math.ceil((g.S2 * 32) / WG_SIZE);
    const np = this.np;
    const bg = this.bg;

    const pass = encoder.beginComputePass();
    const run = (pipe, groups, wg) => {
      pass.setPipeline(pipe);
      for (let i = 0; i < groups.length; i++) if (groups[i]) pass.setBindGroup(i, groups[i]);
      pass.dispatchWorkgroups(wg);
    };

    // 1. Masks, advection + buoyancy/emitter, vorticity confinement, divergence
    run(this.pMasks, bg.masks, wgN);
    run(this.pAdvect, bg.advect, wgN);
    run(this.pVort, bg.vort, wgN);
    run(this.pConfine, bg.confine, wgN);
    run(this.pDiv, bg.div, wgN);

    // 2. Pressure projection via unmodified 3-level V-cycle Tiny-NeDO v3
    const nIters = Math.max(4, Math.min(iterations, 20));
    for (let it = 0; it < nIters; it++) {
      run(this.pPoissonGrad, bg.poissonGrad, wgN);

      run(np.pNedoReduce, bg.nedoReduce, wgN);
      run(np.pNedoEncode, bg.nedoEncode, wgN);
      run(np.pNedoRestrict, bg.nedoRestrict, wgN);
      run(np.pNedoCoarse1, bg.nedoCoarse1, wgC);

      run(np.pSuperClear, bg.superClear, wgSClr);
      run(np.pSuperRestrict, bg.superRestrict, wgC);
      run(np.pSuperHop1, bg.superHop1, wgS);
      run(np.pSuperHop2, bg.superHop2, wgS);
      run(np.pSuperProlong, bg.superProlong, wgC);

      run(np.pNedoCoarse2, bg.nedoCoarse2, wgC);
      run(np.pNedoProlong, bg.nedoProlong, wgN);
      run(np.pNedoUpdate, bg.nedoUpdate, wgN);
      run(np.pNedoFinish, bg.nedoFinish, wgN);

      run(this.pApplyUpdate, bg.applyUpdate, wgN);
    }

    // 3. Subtract pressure gradient -> vel_b
    run(this.pProject, bg.project, wgN);
    pass.end();

    // Commit projected velocity & advected density/temp to A buffers for next frame & render
    encoder.copyBufferToBuffer(this.velBBuf, 0, this.velABuf, 0, g.N * 16);
    encoder.copyBufferToBuffer(this.fieldBBuf, 0, this.fieldABuf, 0, g.N * 16);

    // Decay pointer velocity impulse smoothly
    this.brush.vx *= 0.5;
    this.brush.vy *= 0.5;
    this.brush.vz *= 0.5;
  }

  render(encoder, colorView, width, height, camBasis, wireframe) {
    const g = this.grid;
    const aspect = width / Math.max(height, 1);
    const buf = new ArrayBuffer(128);
    const f32 = new Float32Array(buf);
    const u32 = new Uint32Array(buf);

    f32[0] = camBasis.eye[0]; f32[1] = camBasis.eye[1]; f32[2] = camBasis.eye[2]; f32[3] = aspect;
    f32[4] = camBasis.right[0]; f32[5] = camBasis.right[1]; f32[6] = camBasis.right[2]; f32[7] = camBasis.tanHalfFov;
    f32[8] = camBasis.up[0]; f32[9] = camBasis.up[1]; f32[10] = camBasis.up[2]; f32[11] = this.simTime;
    f32[12] = camBasis.fwd[0]; f32[13] = camBasis.fwd[1]; f32[14] = camBasis.fwd[2]; f32[15] = wireframe ? 1.0 : 0.0;

    f32[16] = this.obs.x; f32[17] = this.obs.y; f32[18] = this.obs.z; f32[19] = this.obs.r;
    u32[20] = g.nx; u32[21] = g.ny; u32[22] = g.nz; u32[23] = g.is3d ? 1 : 0;

    this.device.queue.writeBuffer(this.rendUniformBuf, 0, buf);

    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: colorView,
        clearValue: { r: 0.02, g: 0.024, b: 0.032, a: 1.0 },
        loadOp: "clear",
        storeOp: "store",
      }],
    });
    pass.setPipeline(g.is3d ? this.pRender3D : this.pRender2D);
    pass.setBindGroup(0, g.is3d ? this.bg.render3D : this.bg.render2D);
    pass.draw(3);
    pass.end();
  }
}
