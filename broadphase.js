/**
 * The self-contact broadphase's buffers, pipelines and step stages (shared by engine.js and demo.js).
 *
 * The kernels that build the hash grid and find the pairs are in shaders/physics_grad.wgsl
 * (section 4, which explains the method). This module adds the prefix sums (bucket starts, and
 * the rebuild offsets after a pair buffer overflows), the overflow check, and the dispatch
 * arguments of the pair passes.
 *
 * Sizes follow the mesh: the hash table has a power of two of buckets, at least the number of
 * inserted elements; each pair buffer starts with `pairsPerElement` pairs per query element
 * (vertices for VT, edges for EE); with the default of 16, at least 65,536. The EE structures are
 * made on the first step with EE enabled (ensureEE), so a mesh that never enables EE does not
 * pay for them.
 *
 * A full pair buffer drops the same pairs in every run (physics_grad.wgsl, section 4), but it
 * drops them. grow() reads the statistics and enlarges each buffer that overflowed or came close.
 * Call it between scenes, not while one runs: the step at which a larger buffer took effect would
 * depend on when the asynchronous readback returned, and so would the results.
 */

/** Words of state after each table's 2 * tableSize bucket words (physics_grad.wgsl, BP_*). */
const STATE_WORDS = 16;
const S_H = 0, S_KEPT = 1, S_HLIM = 2, S_MAX_TOTAL = 4, S_OVERFLOWS = 5, S_BROADPHASES = 6, S_MAX_H = 7, S_H_CAPPED = 8;
/** The cell size uses at most this many times the largest rest-pose half-extent of an element. */
const H_LIMIT_FACTOR = 4;
const SCAN_BLOCK = 1024;
const MIN_PAIRS = 65536;
export const DEFAULT_PAIRS_PER_ELEMENT = 16;
/** grow() enlarges a pair buffer whose largest total passed this share of its capacity. */
const GROW_THRESHOLD = 0.75;

/** The step stages Broadphase.bind provides, in the order of STEP_STAGES (step_sequence.js). */
export const BROADPHASE_STAGES = Object.freeze([
  "bpClear", "bpExtent", "bpCount", "bpScan", "bpScanAdd", "bpScatter", "bpQuery",
  "bpClearEE", "bpExtentEE", "bpCountEE", "bpScanEE", "bpScanAddEE", "bpScatterEE", "bpQueryEE",
  "bpCheck", "bpRebuildScan", "bpRebuildScanAdd", "bpRebuild", "bpRebuildScanEE", "bpRebuildScanAddEE", "bpRebuildEE",
  "buildIndirect",
]);

const SUPPORT_WGSL = /* wgsl */ `
struct ScanParams { n: u32, src: u32, dst: u32, _p: u32 };
@group(0) @binding(0) var<uniform> sp: ScanParams;
@group(0) @binding(1) var<storage, read_write> data: array<u32>;
@group(0) @binding(2) var<storage, read_write> block_sums: array<u32>;

var<workgroup> wsum: array<u32, 256>;

// Exclusive prefix sum of data[src, src + n) into data[dst, dst + n), in two passes: each
// block of ${SCAN_BLOCK} entries (4 per thread), then each block's offset from the earlier blocks' sums.
@compute @workgroup_size(256)
fn scan_blocks(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let base = wid.x * ${SCAN_BLOCK}u + li * 4u;
    var v = vec4<u32>(0u);
    for (var k: u32 = 0u; k < 4u; k++) {
        if (base + k < sp.n) { v[k] = data[sp.src + base + k]; }
    }
    let t = v.x + v.y + v.z + v.w;
    wsum[li] = t;
    workgroupBarrier();
    for (var o: u32 = 1u; o < 256u; o = o << 1u) {
        var x = 0u;
        if (li >= o) { x = wsum[li - o]; }
        workgroupBarrier();
        wsum[li] += x;
        workgroupBarrier();
    }
    var run = wsum[li] - t;
    for (var k: u32 = 0u; k < 4u; k++) {
        if (base + k < sp.n) { data[sp.dst + base + k] = run; }
        run += v[k];
    }
    if (li == 255u) { block_sums[wid.x] = wsum[255]; }
}

@compute @workgroup_size(256)
fn scan_add(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    var acc = 0u;
    for (var j = li; j < wid.x; j += 256u) { acc += block_sums[j]; }
    wsum[li] = acc;
    workgroupBarrier();
    for (var o: u32 = 128u; o > 0u; o = o >> 1u) {
        if (li < o) { wsum[li] += wsum[li + o]; }
        workgroupBarrier();
    }
    let off = wsum[0];
    let base = wid.x * ${SCAN_BLOCK}u + li * 4u;
    for (var k: u32 = 0u; k < 4u; k++) {
        if (base + k < sp.n) { data[sp.dst + base + k] += off; }
    }
}

// has_ee: 0 until the EE structures exist (ee_table is then a placeholder that is never read).
struct CheckParams { vt_cap: u32, ee_cap: u32, num_verts: u32, num_edges: u32, state: u32, has_ee: u32, _p1: u32, _p2: u32 };
@group(0) @binding(3) var<uniform> cp: CheckParams;
@group(0) @binding(4) var<storage, read_write> pair_counts: array<u32>;
@group(0) @binding(5) var<storage, read_write> vt_table: array<u32>;
@group(0) @binding(6) var<storage, read_write> ee_table: array<u32>;
// bp_check: the rebuild's dispatches (VT scan, scan add, rebuild; then EE). build_indirect:
// the VT (offset 0) and EE (offset 16) pair dispatches.
@group(0) @binding(7) var<storage, read_write> args: array<u32>;

fn set_args(i: u32, x: u32) {
    args[4u * i] = x;
    args[4u * i + 1u] = 1u;
    args[4u * i + 2u] = 1u;
    args[4u * i + 3u] = 0u;
}

// After both queries: statistics, and the rebuild's dispatch sizes (0 unless the pairs overflowed).
@compute @workgroup_size(1)
fn bp_check() {
    let s = cp.state;
    if (vt_table[s + 3u] != 0u) {
        vt_table[s + 3u] = 0u;
        vt_table[s + ${S_MAX_TOTAL}u] = max(vt_table[s + ${S_MAX_TOTAL}u], pair_counts[0]);
        vt_table[s + ${S_BROADPHASES}u] += 1u;
        vt_table[s + ${S_MAX_H}u] = max(vt_table[s + ${S_MAX_H}u], vt_table[s + ${S_H}u]);
        if (vt_table[s + ${S_H}u] > vt_table[s + ${S_HLIM}u]) { vt_table[s + ${S_H_CAPPED}u] += 1u; }
    }
    if (cp.has_ee != 0u && ee_table[s + 3u] != 0u) {
        ee_table[s + 3u] = 0u;
        ee_table[s + ${S_MAX_TOTAL}u] = max(ee_table[s + ${S_MAX_TOTAL}u], pair_counts[1]);
        ee_table[s + ${S_BROADPHASES}u] += 1u;
        ee_table[s + ${S_MAX_H}u] = max(ee_table[s + ${S_MAX_H}u], ee_table[s + ${S_H}u]);
        if (ee_table[s + ${S_H}u] > ee_table[s + ${S_HLIM}u]) { ee_table[s + ${S_H_CAPPED}u] += 1u; }
    }
    var vb = 0u;
    var vq = 0u;
    if (pair_counts[0] > cp.vt_cap) {
        vt_table[s + ${S_OVERFLOWS}u] += 1u;
        vt_table[s + ${S_KEPT}u] = 0u;
        vb = (cp.num_verts + ${SCAN_BLOCK - 1}u) / ${SCAN_BLOCK}u;
        vq = (cp.num_verts + 63u) / 64u;
    }
    set_args(0u, vb);
    set_args(1u, vb);
    set_args(2u, vq);
    var eb = 0u;
    var eq = 0u;
    if (cp.has_ee != 0u && pair_counts[1] > cp.ee_cap) {
        ee_table[s + ${S_OVERFLOWS}u] += 1u;
        ee_table[s + ${S_KEPT}u] = 0u;
        eb = (cp.num_edges + ${SCAN_BLOCK - 1}u) / ${SCAN_BLOCK}u;
        eq = (cp.num_edges + 63u) / 64u;
    }
    set_args(3u, eb);
    set_args(4u, eb);
    set_args(5u, eq);
}

// The pair counts the contact and Planar-DAT passes see: the total, or after a rebuild the pairs it kept.
@compute @workgroup_size(1)
fn build_indirect() {
    let s = cp.state;
    var vt = pair_counts[0];
    if (vt > cp.vt_cap) { vt = vt_table[s + ${S_KEPT}u]; }
    var ee = pair_counts[1];
    if (cp.has_ee == 0u) { ee = 0u; } else if (ee > cp.ee_cap) { ee = ee_table[s + ${S_KEPT}u]; }
    pair_counts[0] = vt;
    pair_counts[1] = ee;
    set_args(0u, (vt + 63u) / 64u);
    set_args(1u, (ee + 63u) / 64u);
}
`;

const nextPow2 = (n) => 2 ** Math.ceil(Math.log2(Math.max(n, 1)));

/** Largest per-axis half-extent of the elements' boxes in the rest pose. */
function restHalfExtent(restPos, idx, stride, corners, count) {
  let h = 0;
  for (let e = 0; e < count; e++) {
    for (let k = 0; k < 3; k++) {
      let lo = Infinity, hi = -Infinity;
      for (let c = 0; c < corners; c++) {
        const x = restPos[idx[e * stride + c] * 4 + k];
        if (x < lo) lo = x;
        if (x > hi) hi = x;
      }
      h = Math.max(h, 0.5 * (hi - lo));
    }
  }
  return h;
}

/**
 * Pipelines for the broadphase stages. They depend only on the device and the physics module,
 * so a caller that rebuilds the broadphase per scene (demo.js) can create them once.
 * @param {GPUDevice} device
 * @param {GPUShaderModule} physicsModule shaders/physics_grad.wgsl
 */
export function createBroadphasePipelines(device, physicsModule) {
  const support = device.createShaderModule({ label: "broadphase_support", code: SUPPORT_WGSL });
  const cp = (module, entryPoint) =>
    device.createComputePipeline({ label: entryPoint, layout: "auto", compute: { module, entryPoint } });
  return {
    clear: cp(physicsModule, "bp_clear_vt"), clearEE: cp(physicsModule, "bp_clear_ee"),
    extent: cp(physicsModule, "bp_extent_faces"), extentEE: cp(physicsModule, "bp_extent_edges"),
    count: cp(physicsModule, "bp_count_faces"), countEE: cp(physicsModule, "bp_count_edges"),
    scatter: cp(physicsModule, "bp_scatter_faces"), scatterEE: cp(physicsModule, "bp_scatter_edges"),
    query: cp(physicsModule, "bp_query_vt"), queryEE: cp(physicsModule, "bp_query_ee"),
    rebuild: cp(physicsModule, "bp_rebuild_vt"), rebuildEE: cp(physicsModule, "bp_rebuild_ee"),
    scanBlocks: cp(support, "scan_blocks"), scanAdd: cp(support, "scan_add"),
    check: cp(support, "bp_check"), buildIndirect: cp(support, "build_indirect"),
  };
}

export class Broadphase {
  /**
   * @param {GPUDevice} device
   * @param {ReturnType<typeof createBroadphasePipelines>} pipelines
   * @param {{ verts: number, faces: number, edges: number, faceIdx: Uint32Array, edgeIdx: Uint32Array,
   *           restPos: Float32Array }} mesh  faceIdx: 4 per face (a, b, c, flag); edgeIdx: 2 per edge;
   *   restPos: 4 per vertex.
   * @param {{ pairsPerElement?: number }} [opts] pairsPerElement: initial pair buffer capacity per
   *   query element (default 16, and then at least 65,536 pairs).
   */
  constructor(device, pipelines, mesh, opts = {}) {
    this.device = device;
    this.p = pipelines;
    this.mesh = mesh;
    this.counts = { verts: mesh.verts, faces: mesh.faces, edges: mesh.edges };
    const ppe = opts.pairsPerElement ?? DEFAULT_PAIRS_PER_ELEMENT;
    const minPairs = opts.pairsPerElement === undefined ? MIN_PAIRS : 1;
    this.maxPairs = Math.floor(Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize) / 8);
    this.initialCapacity = (n) => Math.min(this.maxPairs, Math.max(minPairs, Math.ceil(ppe * n)));
    this.tableSize = nextPow2(Math.max(1024, mesh.faces, mesh.edges));
    this.stateOffset = 2 * this.tableSize;
    /** Incremented whenever a buffer the step binds is replaced (ensureEE, grow): rebind then. */
    this.version = 0;

    this.buffers = new Set();
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    this.vt = this.makePairType(mesh.faceIdx, 4, 3, mesh.faces, mesh.verts);
    this.vtCapacity = this.initialCapacity(mesh.verts);
    this.vtPairs = this.mk(this.vtCapacity * 8);
    /** EE structures, made by ensureEE() on the first step with EE enabled. */
    this.ee = null;
    this.eeCapacity = 0;
    this.eePairs = null;
    /** Bound in place of the EE buffers until they exist; the kernels that could read it do not run. */
    this.placeholder = this.mk(16);
    this.pairCounts = this.mk(16);
    /** VT (offset 0) and EE (offset 16) dispatch arguments of the pair passes. */
    this.indirect = this.mk(32, S | GPUBufferUsage.INDIRECT);
    /** The rebuild's dispatch arguments (bpCheck): VT at 0, 16, 32; EE at 48, 64, 80. */
    this.rebuildArgs = this.mk(96, S | GPUBufferUsage.INDIRECT);
    this.blockSums = this.mk(Math.ceil(Math.max(this.tableSize, mesh.verts, mesh.edges) / SCAN_BLOCK) * 4);
    this.scanUniforms = {
      table: this.uniform([this.tableSize, this.tableSize, 0, 0]),
      vtQ: this.uniform([mesh.verts, 0, mesh.verts, 0]),
      eeQ: this.uniform([mesh.edges, 0, mesh.edges, 0]),
    };
    this.checkUniform = this.uniform(this.checkWords());
    this.solverBuffers = null;
    this.stages = null;
  }

  mk(size, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC) {
    const b = this.device.createBuffer({ size: Math.max(16, Math.ceil(size / 4) * 4), usage });
    this.buffers.add(b);
    return b;
  }

  uniform(words) {
    const b = this.mk(words.length * 4, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    this.device.queue.writeBuffer(b, 0, new Uint32Array(words));
    return b;
  }

  checkWords() {
    return [this.vtCapacity, this.eeCapacity, this.counts.verts, this.counts.edges, this.stateOffset, this.ee ? 1 : 0, 0, 0];
  }

  /** One pair type's table (with its H limit in the state words) and element buffers. */
  makePairType(idx, stride, corners, elements, queries) {
    const restH = restHalfExtent(this.mesh.restPos, idx, stride, corners, elements);
    const st = new Float32Array(STATE_WORDS);
    st[S_HLIM] = restH > 0 && Number.isFinite(restH) ? H_LIMIT_FACTOR * restH : Infinity;
    const table = this.mk((this.stateOffset + STATE_WORDS) * 4);
    this.device.queue.writeBuffer(table, this.stateOffset * 4, st);
    const n = Math.max(elements, 1);
    return { table, cells: this.mk(n * 32), elems: this.mk(n * 32), rank: this.mk(n * 8), q: this.mk(Math.max(queries, 1) * 8) };
  }

  /** GPU memory of the broadphase's buffers, in bytes. */
  get bytes() {
    let n = 0;
    for (const b of this.buffers) n += b.size;
    return n;
  }

  /**
   * Makes the EE structures if they do not exist yet. Returns true when it made them: the
   * caller must then rebind everything that binds `eePairs`.
   */
  ensureEE() {
    if (this.ee || this.counts.edges === 0) return false;
    this.ee = this.makePairType(this.mesh.edgeIdx, 2, 2, this.counts.edges, this.counts.edges);
    this.eeCapacity = this.initialCapacity(this.counts.edges);
    this.eePairs = this.mk(this.eeCapacity * 8);
    this.changed();
    return true;
  }

  /** After a buffer was replaced: new limits for the kernels, new bind groups, a new version. */
  changed() {
    this.device.queue.writeBuffer(this.checkUniform, 0, new Uint32Array(this.checkWords()));
    if (this.solverBuffers) this.bind(this.solverBuffers);
    this.version++;
  }

  /**
   * Enlarges each pair buffer that overflowed or whose largest total passed 3/4 of its capacity,
   * to twice that total (up to the device's limit). Reads the statistics, so it waits for the
   * steps already submitted. Call it between scenes: see the top of this file. Returns the
   * statistics it read and whether it changed anything (then rebind what binds the pair buffers).
   */
  async grow() {
    const stats = await this.readStats();
    let grew = false;
    const target = (st) => {
      if (st.overflows === 0 && st.maxTotal <= GROW_THRESHOLD * st.capacity) return 0;
      const want = Math.min(this.maxPairs, Math.ceil(2 * st.maxTotal));
      return want > st.capacity ? want : 0;
    };
    const vt = target(stats.vt);
    if (vt) {
      this.buffers.delete(this.vtPairs);
      this.vtPairs.destroy();
      this.vtCapacity = vt;
      this.vtPairs = this.mk(vt * 8);
      grew = true;
    }
    const ee = this.ee ? target(stats.ee) : 0;
    if (ee) {
      this.buffers.delete(this.eePairs);
      this.eePairs.destroy();
      this.eeCapacity = ee;
      this.eePairs = this.mk(ee * 8);
      grew = true;
    }
    if (grew) this.changed();
    return { grew, stats };
  }

  /** SimParams fields that describe the broadphase. */
  simFields() {
    return { max_vt_pairs: this.vtCapacity, max_ee_pairs: this.eeCapacity, hash_table_mask: this.tableSize - 1 };
  }

  /**
   * Bind groups for the stages, from the solver's buffers. The EE stages exist once ensureEE()
   * has made the EE structures.
   * @param {{ sim: GPUBuffer, faces: GPUBuffer, edges: GPUBuffer, restPos: GPUBuffer, candidate: GPUBuffer }} b
   */
  bind(b) {
    this.solverBuffers = b;
    const d = this.device, p = this.p;
    const bg = (pipe, group, pairs) => d.createBindGroup({
      layout: pipe.getBindGroupLayout(group),
      entries: pairs.map(([binding, buffer]) => ({ binding, resource: { buffer } })),
    });
    // Group 0 topology, group 1 the candidate positions (empty when unused), group 2 the broadphase.
    const phys = (pipe, g0, g1, g2) => [bg(pipe, 0, [[0, b.sim], ...g0]), bg(pipe, 1, g1), bg(pipe, 2, g2)];
    const cand = [[3, b.candidate]];
    const t = this.vt, e = this.ee;
    const scan = (pipe, uniform, data) => [bg(pipe, 0, [[0, uniform], [1, data], [2, this.blockSums]])];
    const check = (pipe, args) => [bg(pipe, 0, [[3, this.checkUniform], [4, this.pairCounts], [5, t.table],
      [6, e ? e.table : this.placeholder], [7, args]])];
    const vtQuery = (pipe) => phys(pipe, [[1, b.faces], [7, b.restPos]], cand,
      [[0, t.table], [1, t.cells], [2, this.vtPairs], [3, this.pairCounts], [7, t.q]]);
    const stages = {
      bpClear: [p.clear, phys(p.clear, [], [], [[0, t.table], [3, this.pairCounts]])],
      bpExtent: [p.extent, phys(p.extent, [[1, b.faces]], cand, [[0, t.table], [5, t.elems]])],
      bpCount: [p.count, phys(p.count, [], [], [[0, t.table], [5, t.elems], [6, t.rank]])],
      bpScan: [p.scanBlocks, scan(p.scanBlocks, this.scanUniforms.table, t.table)],
      bpScanAdd: [p.scanAdd, scan(p.scanAdd, this.scanUniforms.table, t.table)],
      bpScatter: [p.scatter, phys(p.scatter, [], [], [[0, t.table], [1, t.cells], [5, t.elems], [6, t.rank]])],
      bpQuery: [p.query, vtQuery(p.query)],
      bpCheck: [p.check, check(p.check, this.rebuildArgs)],
      bpRebuildScan: [p.scanBlocks, scan(p.scanBlocks, this.scanUniforms.vtQ, t.q)],
      bpRebuildScanAdd: [p.scanAdd, scan(p.scanAdd, this.scanUniforms.vtQ, t.q)],
      bpRebuild: [p.rebuild, vtQuery(p.rebuild)],
      buildIndirect: [p.buildIndirect, check(p.buildIndirect, this.indirect)],
    };
    if (e) {
      const eeQuery = (pipe) => phys(pipe, [[6, b.edges], [7, b.restPos]], cand,
        [[0, e.table], [1, e.cells], [3, this.pairCounts], [4, this.eePairs], [7, e.q]]);
      Object.assign(stages, {
        bpClearEE: [p.clearEE, phys(p.clearEE, [], [], [[0, e.table], [3, this.pairCounts]])],
        bpExtentEE: [p.extentEE, phys(p.extentEE, [[6, b.edges]], cand, [[0, e.table], [5, e.elems]])],
        bpCountEE: [p.countEE, phys(p.countEE, [], [], [[0, e.table], [5, e.elems], [6, e.rank]])],
        bpScanEE: [p.scanBlocks, scan(p.scanBlocks, this.scanUniforms.table, e.table)],
        bpScanAddEE: [p.scanAdd, scan(p.scanAdd, this.scanUniforms.table, e.table)],
        bpScatterEE: [p.scatterEE, phys(p.scatterEE, [], [], [[0, e.table], [1, e.cells], [5, e.elems], [6, e.rank]])],
        bpQueryEE: [p.queryEE, eeQuery(p.queryEE)],
        bpRebuildScanEE: [p.scanBlocks, scan(p.scanBlocks, this.scanUniforms.eeQ, e.q)],
        bpRebuildScanAddEE: [p.scanAdd, scan(p.scanAdd, this.scanUniforms.eeQ, e.q)],
        bpRebuildEE: [p.rebuildEE, eeQuery(p.rebuildEE)],
      });
    }
    // In the order of BROADPHASE_STAGES (and STEP_STAGES).
    this.stages = Object.fromEntries(BROADPHASE_STAGES.filter((k) => k in stages).map((k) => [k, stages[k]]));
    return this.stages;
  }

  /**
   * Broadphase statistics since the buffers were made, read back asynchronously (no step waits
   * for it). Per pair type: the capacity, the largest pair total a broadphase needed, how many
   * broadphases overflowed (and dropped pairs, see physics_grad.wgsl), how many ran, the largest
   * element half-extent seen and the limit the cell size uses, and how many broadphases had an
   * element above that limit (its pairs can be missed). EE is all zeros until ensureEE().
   */
  async readStats() {
    const d = this.device;
    const n = STATE_WORDS * 4;
    const staging = d.createBuffer({ size: 2 * n, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.vt.table, this.stateOffset * 4, staging, 0, n);
    if (this.ee) enc.copyBufferToBuffer(this.ee.table, this.stateOffset * 4, staging, n, n);
    d.queue.submit([enc.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const u = new Uint32Array(staging.getMappedRange().slice(0));
    const f = new Float32Array(u.buffer);
    staging.unmap();
    staging.destroy();
    const one = (o, capacity) => ({
      capacity, maxTotal: u[o + S_MAX_TOTAL], overflows: u[o + S_OVERFLOWS], broadphases: u[o + S_BROADPHASES],
      maxHalfExtent: f[o + S_MAX_H], halfExtentLimit: f[o + S_HLIM], overLimit: u[o + S_H_CAPPED],
    });
    return { tableSize: this.tableSize, bytes: this.bytes, vt: one(0, this.vtCapacity), ee: one(STATE_WORDS, this.eeCapacity) };
  }

  destroy() {
    for (const b of this.buffers) b.destroy();
    this.buffers.clear();
  }
}
