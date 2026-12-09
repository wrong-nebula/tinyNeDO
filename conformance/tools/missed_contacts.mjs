#!/usr/bin/env node
/**
 * Contacts the broadphase misses (DETERMINISTIC_SCATTER.md, sections 13 and 14).
 *
 *   node tools/missed_contacts.mjs [--scenes a,b] [--workloads stack27,tet16] [--frames n]
 *                                  [--every k] [--ppe n] [--out file.json]
 *
 * Runs conformance scenes (out/packs; all of them unless --scenes or --workloads is given) or
 * the workloads of workloads.mjs through engine.js. In every k-th frame (default: every frame
 * of a scene, every 10th of a workload's 120) it copies, at every broadphase of the frame, the
 * candidate positions, the pair totals the VT and EE queries found, and the pairs the contact
 * passes get (after bpCheck and the rebuild). --ppe sets the solver's pairsPerElement (a small
 * value makes the buffers overflow, to test the rebuild).
 *
 * The reference is every pair that passes the acceptance tests of bp_visit_vt and bp_visit_ee
 * (physics_grad.wgsl) on those positions, with no grid: no shared vertex, rest exclusion within
 * a layer, AABB gap at most the query radius, e0 < e1 for EE, faces with a flag left out. The
 * tests are replicated in f32 (the GPU may fuse the gap's dot product; a pair within an ulp of
 * the radius could then differ). A pair is a contact when its point-triangle (VT) or
 * segment-segment (EE) distance is below contact_r, the distance below which
 * cloth_vt_contact_grad (cloth_ee_contact_grad) applies a force. Distances are taken on the
 * broadphase's positions; the contact kernels re-evaluate them in every iteration.
 *
 * Check: when the total fits the pair buffer, the GPU's pairs must be the reference, each once.
 * When it does not, they must be the pairs of the queries, in index order, up to the first
 * query whose pairs do not all fit (the rebuild's policy), and the count the contact passes see
 * must be their number.
 *
 * It also histograms the elements per non-empty bucket (max and p99 over all broadphases), from
 * the counts the GPU's count pass left in the table.
 *
 * Output: a table on stdout and, with --out, per-scene totals as JSON. Measurement only.
 */
import { readFileSync, readdirSync, existsSync, writeFileSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { create, globals } from "webgpu";
import { TinyNedoWebGPUSolver } from "../../engine.js";
import { decodeTnpk } from "../lib/tnpk.mjs";
import { capsulesAtFrame, pinTargetsAtFrame } from "../scenes.mjs";
import { WORKLOADS } from "./workloads.mjs";

Object.assign(globalThis, globals);

const here = dirname(fileURLToPath(import.meta.url));
const conf = join(here, "..");
const repo = join(conf, "..");
const packDir = join(conf, "out", "packs");

const args = { scenes: null, workloads: null, frames: null, every: null, ppe: undefined, out: null };
for (let i = 2; i < process.argv.length; i++) {
  const a = process.argv[i];
  if (a === "--scenes") args.scenes = process.argv[++i].split(",");
  else if (a === "--workloads") args.workloads = process.argv[++i].split(",");
  else if (a === "--frames") args.frames = Number(process.argv[++i]);
  else if (a === "--every") args.every = Number(process.argv[++i]);
  else if (a === "--ppe") args.ppe = Number(process.argv[++i]);
  else if (a === "--out") args.out = process.argv[++i];
  else throw new Error(`unknown argument ${a}`);
}

const text = (p) => readFileSync(join(repo, p), "utf8");

// ---- scene plumbing (mirrors run_webgpu.mjs) -----------------------------------------------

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
  if (pack.has("m.tets")) { mesh.tets = g("m.tets"); mesh.tetDmInv = g("m.tet_dm_inv"); mesh.tetMat = g("m.tet_mat"); }
  return mesh;
}

function stepOpts(pack) {
  const f = (k) => pack.get(`p.${k}`);
  return {
    substeps: f("substeps")[0], iterations: f("iterations")[0], dt: f("dt")[0],
    gravity: f("gravity")[0], damping: f("damping")[0], mu: f("mu")[0], ka: f("ka")[0],
    warpScale: f("warp_scale")[0], weftScale: f("weft_scale")[0],
    wind: [...f("wind")], windDrag: f("wind_drag")[0], windLift: f("wind_lift")[0],
    floorY: f("floor_y")[0], contactRadius: f("contact_r")[0], contactStiffness: f("contact_k")[0],
    friction: f("friction")[0], queryRadius: f("query_radius")[0],
    spherePos: [...f("sphere")], sphereVel: [...f("sphere_vel"), f("sdf_k")[0]],
    enableEE: f("ee_enabled")[0] !== 0, usePinTargets: pack.has("t.pin_vel"),
    boxPos: [0, -10, 0, 0], boxHalf: [0.1, 0.1, 0.1], boxRot0: [1, 0, 0], boxRot1: [0, 1, 0], boxRot2: [0, 0, 1],
    boxVel: [0, 0, 0], pullTarget: [0, 0, 0], pullStiffness: 0.0, pullVertex: 0xffffffff, pinchRadius: 0.12,
  };
}

function applyScript(s, pack, frame) {
  if (!pack) return;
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

/** A command encoder stand-in whose compute pass records dispatches (as bench_scatter.mjs). */
function recorder() {
  const ops = [];
  const bound = [];
  let pipeline = null;
  const pass = {
    setPipeline(p) { pipeline = p; },
    setBindGroup(g, bg) { bound[g] = bg; },
    dispatchWorkgroups(x) { ops.push({ pipeline, groups: bound.slice(), x }); },
    dispatchWorkgroupsIndirect(buf, off) { ops.push({ pipeline, groups: bound.slice(), indirect: [buf, off] }); },
    end() {},
  };
  return { ops, encoder: { beginComputePass: () => pass } };
}

// ---- f32 replica of the query's arithmetic -------------------------------------------------

const fr = Math.fround;
const dot3f = (x, y, z) => fr(fr(fr(x * x) + fr(y * y)) + fr(z * z));
const THIRD = fr(1.0 / 3.0);

// ---- exact distances (double precision on the f32 positions) -------------------------------

function pointTriDist2(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz) {
  const abx = bx - ax, aby = by - ay, abz = bz - az, acx = cx - ax, acy = cy - ay, acz = cz - az;
  const apx = px - ax, apy = py - ay, apz = pz - az;
  const d1 = abx * apx + aby * apy + abz * apz, d2 = acx * apx + acy * apy + acz * apz;
  let u, v, w;
  const sq = (x, y, z) => x * x + y * y + z * z;
  if (d1 <= 0 && d2 <= 0) return sq(apx, apy, apz);
  const bpx = px - bx, bpy = py - by, bpz = pz - bz;
  const d3 = abx * bpx + aby * bpy + abz * bpz, d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0 && d4 <= d3) return sq(bpx, bpy, bpz);
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) {
    const t = d1 / (d1 - d3);
    return sq(apx - t * abx, apy - t * aby, apz - t * abz);
  }
  const cpx = px - cx, cpy = py - cy, cpz = pz - cz;
  const d5 = abx * cpx + aby * cpy + abz * cpz, d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0 && d5 <= d6) return sq(cpx, cpy, cpz);
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) {
    const t = d2 / (d2 - d6);
    return sq(apx - t * acx, apy - t * acy, apz - t * acz);
  }
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const t = (d4 - d3) / ((d4 - d3) + (d5 - d6));
    return sq(bpx - t * (cx - bx), bpy - t * (cy - by), bpz - t * (cz - bz));
  }
  const den = 1 / (va + vb + vc);
  v = vb * den; w = vc * den; u = 1 - v - w;
  return sq(px - (u * ax + v * bx + w * cx), py - (u * ay + v * by + w * cy), pz - (u * az + v * bz + w * cz));
}

function segSegDist2(p1x, p1y, p1z, q1x, q1y, q1z, p2x, p2y, p2z, q2x, q2y, q2z) {
  const d1x = q1x - p1x, d1y = q1y - p1y, d1z = q1z - p1z;
  const d2x = q2x - p2x, d2y = q2y - p2y, d2z = q2z - p2z;
  const rx = p1x - p2x, ry = p1y - p2y, rz = p1z - p2z;
  const a = d1x * d1x + d1y * d1y + d1z * d1z, e = d2x * d2x + d2y * d2y + d2z * d2z;
  const f = d2x * rx + d2y * ry + d2z * rz;
  const clamp = (x) => Math.min(1, Math.max(0, x));
  let s = 0, t = 0;
  if (a <= 1e-24 && e <= 1e-24) { s = 0; t = 0; }
  else if (a <= 1e-24) { t = clamp(f / e); }
  else {
    const c = d1x * rx + d1y * ry + d1z * rz;
    if (e <= 1e-24) { s = clamp(-c / a); }
    else {
      const b = d1x * d2x + d1y * d2y + d1z * d2z;
      const den = a * e - b * b;
      s = den > 0 ? clamp((b * f - c * e) / den) : 0;
      t = (b * s + f) / e;
      if (t < 0) { t = 0; s = clamp(-c / a); } else if (t > 1) { t = 1; s = clamp((b - c) / a); }
    }
  }
  const x = rx + s * d1x - t * d2x, y = ry + s * d1y - t * d2y, z = rz + s * d1z - t * d2z;
  return x * x + y * y + z * z;
}


// ---- reference and check -------------------------------------------------------------------

function newStats() {
  return {
    snapshots: 0, refPairs: 0, refContacts: 0, gpuPairs: 0, gpuContacts: 0,
    missedPairs: 0, missedContacts: 0, snapshotsMissingContacts: 0, maxMissedContacts: 0,
    capacity: 0, maxTotal: 0, maxPerQuery: 0, overflowSnapshots: 0,
    occupancy: [], // occupancy[n]: non-empty buckets holding n elements, summed over broadphases
    check: { mismatch: 0, examples: [] },
  };
}

/** One broadphase (VT or EE): the reference on the CPU, and the check against the GPU's pairs. */
function analyse(kind, ctx, snap, st) {
  const { cand, restPos, restExcl, r2, contactR2, faces, edges, qr } = ctx;
  const isVT = kind === "vt";
  const nE = isVT ? ctx.numFaces : ctx.numEdges;
  const nQ = isVT ? ctx.N : nE;
  const cap = isVT ? ctx.vtCap : ctx.eeCap;

  // Element boxes (min/max are exact in f32) and rest-pose centres as the shader computes them.
  const lo = new Float32Array(nE * 3), hi = new Float32Array(nE * 3), rc = new Float32Array(nE * 3);
  const valid = new Uint8Array(nE);
  let H = 0;
  for (let e = 0; e < nE; e++) {
    if (isVT && faces[4 * e + 3] !== 0) continue;
    valid[e] = 1;
    const vs = isVT ? [faces[4 * e], faces[4 * e + 1], faces[4 * e + 2]] : [edges[2 * e], edges[2 * e + 1]];
    for (let k = 0; k < 3; k++) {
      if (isVT) rc[3 * e + k] = fr(fr(fr(restPos[4 * vs[0] + k] + restPos[4 * vs[1] + k]) + restPos[4 * vs[2] + k]) * THIRD);
      else rc[3 * e + k] = fr(0.5 * fr(restPos[4 * vs[0] + k] + restPos[4 * vs[1] + k]));
      let l = Infinity, h = -Infinity;
      for (const v of vs) { l = Math.min(l, cand[4 * v + k]); h = Math.max(h, cand[4 * v + k]); }
      lo[3 * e + k] = l; hi[3 * e + k] = h;
      H = Math.max(H, 0.5 * (h - l));
    }
  }
  // A CPU grid with cells of query radius + largest half-extent: a pair within the radius has
  // its element's box centre within one cell of the query's box.
  const c = qr + H;
  const OFF = 65536;
  const key = (x, y, z) => ((x + OFF) * 131072 + (y + OFF)) * 131072 + (z + OFF);
  const grid = new Map();
  for (let e = 0; e < nE; e++) {
    if (!valid[e]) continue;
    const k = key(...[0, 1, 2].map((a) => Math.floor(0.5 * (lo[3 * e + a] + hi[3 * e + a]) / c)));
    let l = grid.get(k);
    if (!l) grid.set(k, (l = []));
    l.push(e);
  }

  const perQ = new Uint32Array(nQ);
  const refByQ = new Array(nQ);
  const contactKeys = new Set();
  let refPairs = 0;
  const pad = 1.02 * c;
  for (let q = 0; q < nQ; q++) {
    let qa = 0, qb = 0, layer, rqx, rqy, rqz, l0, h0;
    if (isVT) {
      l0 = h0 = [cand[4 * q], cand[4 * q + 1], cand[4 * q + 2]];
      layer = restPos[4 * q + 3]; rqx = restPos[4 * q]; rqy = restPos[4 * q + 1]; rqz = restPos[4 * q + 2];
    } else {
      qa = edges[2 * q]; qb = edges[2 * q + 1];
      l0 = [lo[3 * q], lo[3 * q + 1], lo[3 * q + 2]]; h0 = [hi[3 * q], hi[3 * q + 1], hi[3 * q + 2]];
      layer = restPos[4 * qa + 3]; rqx = rc[3 * q]; rqy = rc[3 * q + 1]; rqz = rc[3 * q + 2];
    }
    const c0 = [0, 1, 2].map((a) => Math.floor((l0[a] - pad) / c)), c1 = [0, 1, 2].map((a) => Math.floor((h0[a] + pad) / c));
    let mine = null;
    for (let z = c0[2]; z <= c1[2]; z++) for (let y = c0[1]; y <= c1[1]; y++) for (let x = c0[0]; x <= c1[0]; x++) {
      const list = grid.get(key(x, y, z));
      if (!list) continue;
      for (const e of list) {
        let fx = 0, fy = 0, fz = 0, ex = 0, ey = 0;
        if (isVT) {
          fx = faces[4 * e]; fy = faces[4 * e + 1]; fz = faces[4 * e + 2];
          if (q === fx || q === fy || q === fz) continue;
          if (Math.abs(fr(layer - restPos[4 * fx + 3])) < 0.5) {
            if (dot3f(fr(rqx - rc[3 * e]), fr(rqy - rc[3 * e + 1]), fr(rqz - rc[3 * e + 2])) < restExcl) continue;
          }
          const g = [0, 1, 2].map((a) => Math.max(fr(lo[3 * e + a] - l0[a]), fr(l0[a] - hi[3 * e + a]), 0));
          if (!(dot3f(g[0], g[1], g[2]) <= r2)) continue;
        } else {
          if (!(q < e)) continue;
          ex = edges[2 * e]; ey = edges[2 * e + 1];
          if (qa === ex || qa === ey || qb === ex || qb === ey) continue;
          if (Math.abs(fr(layer - restPos[4 * ex + 3])) < 0.5) {
            if (dot3f(fr(rqx - rc[3 * e]), fr(rqy - rc[3 * e + 1]), fr(rqz - rc[3 * e + 2])) < restExcl) continue;
          }
          const g = [0, 1, 2].map((a) => Math.max(fr(l0[a] - hi[3 * e + a]), fr(lo[3 * e + a] - h0[a]), 0));
          if (!(dot3f(g[0], g[1], g[2]) <= r2)) continue;
        }
        let d2;
        if (isVT) {
          d2 = pointTriDist2(l0[0], l0[1], l0[2], cand[4 * fx], cand[4 * fx + 1], cand[4 * fx + 2],
            cand[4 * fy], cand[4 * fy + 1], cand[4 * fy + 2], cand[4 * fz], cand[4 * fz + 1], cand[4 * fz + 2]);
        } else {
          d2 = segSegDist2(cand[4 * qa], cand[4 * qa + 1], cand[4 * qa + 2], cand[4 * qb], cand[4 * qb + 1], cand[4 * qb + 2],
            cand[4 * ex], cand[4 * ex + 1], cand[4 * ex + 2], cand[4 * ey], cand[4 * ey + 1], cand[4 * ey + 2]);
        }
        (mine ??= []).push(e);
        if (d2 < contactR2 && d2 > 1e-16) contactKeys.add(q * nE + e);
      }
    }
    if (mine) { refByQ[q] = mine; perQ[q] = mine.length; refPairs += mine.length; }
  }

  // What the GPU should hold: everything, or after an overflow the index-order prefix of queries.
  const overflow = snap.total > cap;
  const expected = new Set();
  let off = 0;
  for (let q = 0; q < nQ; q++) {
    if (!refByQ[q]) continue;
    if (overflow && off + perQ[q] > cap) break;
    off += perQ[q];
    for (const e of refByQ[q]) expected.add(q * nE + e);
  }
  const gpu = new Set();
  let dup = 0;
  for (let i = 0; i < snap.count; i++) {
    const k = snap.pairs[2 * i] * nE + snap.pairs[2 * i + 1];
    if (gpu.has(k)) dup++;
    gpu.add(k);
  }
  const bad = [];
  if (snap.total !== refPairs) bad.push({ what: "total", gpu: snap.total, cpu: refPairs });
  if (snap.count !== expected.size) bad.push({ what: "count", gpu: snap.count, cpu: expected.size });
  if (dup) bad.push({ what: "duplicates", n: dup });
  for (const k of gpu) if (!expected.has(k)) { bad.push({ what: "gpu only", q: Math.floor(k / nE), e: k % nE }); break; }
  for (const k of expected) if (!gpu.has(k)) { bad.push({ what: "cpu only", q: Math.floor(k / nE), e: k % nE }); break; }
  if (bad.length) {
    st.check.mismatch++;
    for (const b of bad) if (st.check.examples.length < 6) st.check.examples.push(b);
  }

  let gpuContacts = 0;
  for (const k of contactKeys) if (gpu.has(k)) gpuContacts++;
  const missedC = contactKeys.size - gpuContacts;
  st.snapshots++;
  st.refPairs += refPairs; st.refContacts += contactKeys.size;
  st.gpuPairs += gpu.size; st.gpuContacts += gpuContacts;
  let found = 0;
  for (let q = 0; q < nQ; q++) if (refByQ[q]) for (const e of refByQ[q]) if (gpu.has(q * nE + e)) found++;
  st.missedPairs += refPairs - found;
  st.missedContacts += missedC;
  if (missedC > 0) st.snapshotsMissingContacts++;
  st.maxMissedContacts = Math.max(st.maxMissedContacts, missedC);
  st.capacity = cap;
  st.maxTotal = Math.max(st.maxTotal, snap.total);
  for (let q = 0; q < nQ; q++) st.maxPerQuery = Math.max(st.maxPerQuery, perQ[q]);
  if (overflow) st.overflowSnapshots++;
}

// ---- main ----------------------------------------------------------------------------------

async function runOne(gpu, id, mesh, opts, pack, frames, every, shaders, weights) {
  const adapter = await gpu.requestAdapter();
  const device = await adapter.requestDevice();
  const errors = [];
  device.addEventListener("uncapturederror", (e) => errors.push(e.error?.message ?? String(e)));
  const s = new TinyNedoWebGPUSolver(device, mesh, weights, shaders, { pairsPerElement: args.ppe });
  const bp = s.broadphase;
  const N = s.numVerts, F = s.numFaces, E = s.numEdges;
  const vtOn = F > 0, eeOn = s.eeEnabled(opts);
  if (eeOn) bp.ensureEE(); // the readback layout below needs the EE capacity

  // Readback layout of one broadphase.
  const L = {};
  let off = 0;
  const put = (k, bytes) => { L[k] = off; off += Math.ceil(bytes / 256) * 256; };
  put("cand", N * 16); put("vtTotal", 16); put("eeTotal", 16); put("final", 16);
  put("vtPairs", bp.vtCapacity * 8); put("eePairs", bp.eeCapacity * 8);
  put("vtCounts", bp.tableSize * 4); put("eeCounts", bp.tableSize * 4);
  const slotBytes = off;

  const qr = fr(opts.queryRadius);
  const ctx = {
    N, numFaces: F, numEdges: E, faces: mesh.faces, edges: mesh.edges, restPos: mesh.restPos ?? mesh.positions,
    restExcl: fr(s.restExclR2), r2: fr(qr * qr), qr, contactR2: opts.contactRadius ** 2,
    vtCap: bp.vtCapacity, eeCap: bp.eeCapacity,
  };
  const stats = { vt: newStats(), ee: newStats() };

  let rb = null;
  const t0 = performance.now();
  for (let frame = 1; frame <= frames; frame++) {
    applyScript(s, pack, frame);
    const enc = device.createCommandEncoder();
    if (frame % every !== 0) {
      s.encodeStep(enc, opts);
      device.queue.submit([enc.finish()]);
      if (frame % 8 === 0) await device.queue.onSubmittedWorkDone();
      continue;
    }
    const rec = recorder();
    s.encodeStep(rec.encoder, opts);
    const nBp = rec.ops.filter((o) => o.pipeline === bp.p.clear).length;
    if (!rb || rb.size < nBp * slotBytes) {
      rb?.destroy();
      rb = device.createBuffer({ size: nBp * slotBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    }
    let pass = enc.beginComputePass();
    let k = -1;
    const copy = (src, key, bytes, from = 0) => enc.copyBufferToBuffer(src, from, rb, k * slotBytes + L[key], bytes);
    for (const op of rec.ops) {
      pass.setPipeline(op.pipeline);
      op.groups.forEach((bg, g) => { if (bg) pass.setBindGroup(g, bg); });
      if (op.indirect) pass.dispatchWorkgroupsIndirect(op.indirect[0], op.indirect[1]);
      else pass.dispatchWorkgroups(op.x);
      const p = op.pipeline;
      let copies = null;
      if (p === bp.p.clear) { k++; copies = [[s.candidateBuf, "cand", N * 16]]; }
      else if (p === bp.p.count) copies = [[bp.vt.table, "vtCounts", bp.tableSize * 4, bp.tableSize * 4]];
      else if (p === bp.p.countEE) copies = [[bp.ee.table, "eeCounts", bp.tableSize * 4, bp.tableSize * 4]];
      else if (p === bp.p.query) copies = [[bp.pairCounts, "vtTotal", 16]];
      else if (p === bp.p.queryEE) copies = [[bp.pairCounts, "eeTotal", 16]];
      else if (p === bp.p.buildIndirect) {
        copies = [[bp.pairCounts, "final", 16], [bp.vtPairs, "vtPairs", bp.vtCapacity * 8], [bp.eePairs, "eePairs", bp.eeCapacity * 8]];
      }
      if (copies) {
        pass.end();
        for (const [src, key, bytes, from] of copies) copy(src, key, bytes, from);
        pass = enc.beginComputePass();
      }
    }
    pass.end();
    device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const all = rb.getMappedRange().slice(0);
    rb.unmap();
    for (let j = 0; j < nBp; j++) {
      const at = (key, Type, n) => new Type(all, j * slotBytes + L[key], n);
      ctx.cand = at("cand", Float32Array, N * 4);
      const fin = at("final", Uint32Array, 4);
      if (vtOn) {
        occupancy(at("vtCounts", Uint32Array, bp.tableSize), stats.vt);
        analyse("vt", ctx, { total: at("vtTotal", Uint32Array, 4)[0], count: fin[0], pairs: at("vtPairs", Uint32Array, bp.vtCapacity * 2) }, stats.vt);
      }
      if (eeOn) {
        occupancy(at("eeCounts", Uint32Array, bp.tableSize), stats.ee);
        analyse("ee", ctx, { total: at("eeTotal", Uint32Array, 4)[1], count: fin[1], pairs: at("eePairs", Uint32Array, bp.eeCapacity * 2) }, stats.ee);
      }
    }
  }
  await device.queue.onSubmittedWorkDone();
  const bpStats = await s.readBroadphaseStats();
  if (errors.length) throw new Error(`${id}: GPU errors:\n${errors.join("\n")}`);
  device.destroy();
  return {
    scene: id, verts: N, faces: F, edges: eeOn ? E : 0, frames, every, seconds: (performance.now() - t0) / 1000,
    tableSize: bp.tableSize, bytes: bp.bytes, gpuStats: bpStats, vt: vtOn ? stats.vt : null, ee: eeOn ? stats.ee : null,
  };
}

function occupancy(counts, st) {
  for (const n of counts) if (n > 0) st.occupancy[n] = (st.occupancy[n] ?? 0) + 1;
}

/** Smallest n with at least the fraction p of the non-empty buckets holding n or fewer. */
function pct(hist, p) {
  let all = 0; for (const c of hist) all += c ?? 0;
  let acc = 0; for (let i = 0; i < hist.length; i++) { acc += hist[i] ?? 0; if (acc >= p * all) return i; }
  return hist.length - 1;
}

function fmt(st) {
  if (!st) return "-";
  const ok = st.check.mismatch === 0;
  return `ref ${st.refContacts}/${st.refPairs} missed ${st.missedContacts}/${st.missedPairs}`
    + ` | buckets max ${st.occupancy.length - 1} p99 ${pct(st.occupancy, 0.99)}`
    + ` | buffer ${st.maxTotal}/${st.capacity} max per query ${st.maxPerQuery}`
    + (st.overflowSnapshots ? ` OVERFLOW in ${st.overflowSnapshots}` : "")
    + ` | check ${ok ? "ok" : `MISMATCH in ${st.check.mismatch}`}`
    + st.check.examples.map((x) => `\n     ${JSON.stringify(x)}`).join("");
}

async function main() {
  const shaders = {
    physics: text("shaders/physics_grad.wgsl"), tet: text("shaders/tet_grad.wgsl"), nedo: text("shaders/tiny_nedo_v2.wgsl"),
    superV3: text("shaders/tiny_nedo_v3_super.wgsl"), dat: text("shaders/planar_dat.wgsl"),
  };
  const wbuf = readFileSync(join(repo, "weights", "tiny_nedo_v3_w32.f32.bin"));
  const weights = wbuf.buffer.slice(wbuf.byteOffset, wbuf.byteOffset + wbuf.byteLength);
  const gpu = create([]);
  console.log("columns: contacts/pairs, summed over broadphases; buffer: largest total / capacity");

  const jobs = [];
  if (args.workloads) {
    for (const w of args.workloads) {
      const wl = WORKLOADS[w];
      if (!wl) throw new Error(`unknown workload ${w}`);
      jobs.push({ id: w, mesh: wl.build(), opts: wl.opts, pack: null, frames: args.frames ?? 120, every: args.every ?? 10 });
    }
  } else {
    if (!existsSync(packDir)) throw new Error("no scene packs: run `node pack_scenes.mjs` first");
    let ids = readdirSync(packDir).filter((f) => f.endsWith(".tnpk")).map((f) => f.slice(0, -5)).sort();
    if (args.scenes) ids = ids.filter((id) => args.scenes.includes(id));
    for (const id of ids) {
      const pack = decodeTnpk(readFileSync(join(packDir, `${id}.tnpk`)));
      jobs.push({ id, mesh: meshFromPack(pack), opts: stepOpts(pack), pack, frames: args.frames ?? pack.get("t.frames")[0], every: args.every ?? 1 });
    }
  }
  const results = [];
  for (const j of jobs) {
    const r = await runOne(gpu, j.id, j.mesh, j.opts, j.pack, j.frames, j.every, shaders, weights);
    results.push(r);
    const g = r.gpuStats;
    const h = (t) => `H max ${(t.maxHalfExtent * 1000).toFixed(1)} mm (limit ${(t.halfExtentLimit * 1000).toFixed(0)}, over ${t.overLimit})`;
    console.log(`${j.id.padEnd(16)} ${r.vt ? r.vt.snapshots : r.ee ? r.ee.snapshots : 0} broadphases, ${r.seconds.toFixed(1)} s,`
      + ` table ${r.tableSize}, broadphase memory ${(r.bytes / 1048576).toFixed(2)} MiB`);
    console.log(`  VT ${fmt(r.vt)}\n     gpu: max total ${g.vt.maxTotal}, overflows ${g.vt.overflows}/${g.vt.broadphases}, ${h(g.vt)}`);
    console.log(`  EE ${fmt(r.ee)}\n     gpu: max total ${g.ee.maxTotal}, overflows ${g.ee.overflows}/${g.ee.broadphases}, ${h(g.ee)}`);
  }
  if (args.out) writeFileSync(args.out, JSON.stringify({ ppe: args.ppe ?? null, results }, null, 1) + "\n");
}

main().catch((e) => { console.error(e); process.exit(1); });
