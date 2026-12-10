#!/usr/bin/env node
/**
 * Conformance comparator.
 *
 *   node compare.mjs [--results out/results] [--packs out/packs] [--goldens goldens]
 *                    [--rerun out/rerun] [--require a,b,c] [--report out/report.json]
 *                    [--strict-fingerprints]
 *   node compare.mjs --bless
 *   node compare.mjs --record-fingerprints path/to/report.json
 *
 * Every result directory (one per backend variant) is checked against the
 * committed goldens. Because all variants are checked against the same goldens,
 * passing means the backends agree with each other, not just with themselves.
 *
 * There are two goldens per scene, both recorded from the FP32 WGSL shader:
 * `goldens/f32` with the FP32 weight file and `goldens/f16` with the FP16 weight
 * file widened to FP32. A variant is compared with the one that matches the
 * weights it loads (its `meta.weights` record), so weight rounding does not
 * have to be absorbed by the tolerances.
 *
 * Checks, tightest first:
 *   pack         result and golden were produced from the current scene pack
 *   finite       no NaN / Inf anywhere
 *   forward      one neural V-cycle from fixed inputs, two input sets
 *                (relative L-inf over xyz; the free-vertex mask must match exactly)
 *   gradient     physics gradient at a perturbed state     (relative L-inf over xyz)
 *   frame1       positions after the first frame           (max vertex distance)
 *                A result may omit `traj.pos` only for scenes whose result depends on
 *                self-contact (`t.self_contact` = 1) and must give the reason in
 *                `traj.skipped`; the kernel checks still apply. Metal and CUDA have no
 *                self-contact.
 *   late         later checkpoints: centroid, extents, mean edge strain
 *                (aggregates only: per-vertex positions diverge chaotically)
 *   invariants   pinned vertices on their targets, floor / sphere / capsules respected,
 *                cloth layers not passed through each other, strain bounded
 *   determinism  (with --rerun) a second run of the same variant is bit-identical
 *   fingerprint  exact output hash per variant vs the hash recorded for the same
 *                platform, device and toolchain; advisory unless --strict-fingerprints
 *
 * Limits come from tolerances.json. A result whose device is a software rasteriser
 * (lavapipe) gets the top-level limits; a real GPU also gets the `hardware` overrides.
 */
import { readFileSync, readdirSync, existsSync, mkdirSync, copyFileSync, writeFileSync, statSync, rmSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { execFileSync } from "node:child_process";
import os from "node:os";
import { decodeTnpk, fnv1a64Words } from "./lib/tnpk.mjs";
import { capsulesAtFrame, pinTargetsAtFrame } from "./scenes.mjs";

const here = dirname(fileURLToPath(import.meta.url));

/** Golden family -> the reference variant it is recorded from. */
const REFERENCES = { f32: "webgpu-f32", f16: "webgpu-f32_w16" };
const RESULT_KEYS = ["fwd.update", "fwd.log_scale", "fwd2.update", "fwd2.log_scale", "grad.grad", "traj.pos"];

/** Software rasterisers: deterministic with LP_NUM_THREADS=1, held to the tighter limits. */
const SOFTWARE_DEVICE = /llvmpipe|lavapipe|swiftshader/i;
// Result directories are <backend>-<variant>[-<tag>] (variant names use "_", never "-"); a
// tagged run (e.g. a repeat run on the same GPU) gets the limits of its untagged variant.
const baseVariant = (dir) => dir.split("-").slice(0, 2).join("-");

function parseArgs(argv) {
  const a = {
    results: join(here, "out", "results"), packs: join(here, "out", "packs"), goldens: join(here, "goldens"),
    rerun: null, require: [], report: join(here, "out", "report.json"), bless: false,
    tolerances: join(here, "tolerances.json"), strictFingerprints: false, recordFingerprints: null,
  };
  for (let i = 2; i < argv.length; i++) {
    const k = argv[i];
    if (k === "--bless") a.bless = true;
    else if (k === "--strict-fingerprints") a.strictFingerprints = true;
    else if (k === "--record-fingerprints") a.recordFingerprints = argv[++i];
    else if (k === "--require") a.require = argv[++i].split(",").filter(Boolean);
    else if (["--results", "--packs", "--goldens", "--rerun", "--report", "--tolerances"].includes(k)) a[k.slice(2)] = argv[++i];
    else throw new Error(`unknown argument ${k}`);
  }
  return a;
}

const text = (rec) => (rec ? new TextDecoder().decode(rec) : "");
const hex64 = (words) => [...words].map((w) => w.toString(16).padStart(8, "0")).reverse().join("");
const listDirs = (root) => (existsSync(root) ? readdirSync(root).filter((d) => statSync(join(root, d)).isDirectory()).sort() : []);
const listScenes = (dir) => (existsSync(dir) ? readdirSync(dir).filter((f) => f.endsWith(".tnpk")).map((f) => f.slice(0, -5)).sort() : []);

function allFinite(arr) {
  for (let i = 0; i < arr.length; i++) if (!Number.isFinite(arr[i])) return false;
  return true;
}

/**
 * max |a - b| over the xyz of every vec4, divided by max |b| over the same components.
 * The fourth component is not a magnitude (pinned flag or free-vertex mask) and must
 * not enter the normalisation: it is 1.0 where xyz is around 1e-4.
 */
function relLinfXyz(a, b) {
  if (a.length !== b.length) return Infinity;
  let d = 0, m = 0;
  for (let i = 0; i < a.length; i += 4) {
    for (let c = 0; c < 3; c++) {
      d = Math.max(d, Math.abs(a[i + c] - b[i + c]));
      m = Math.max(m, Math.abs(b[i + c]));
    }
  }
  return m > 0 ? d / m : d;
}

function sameW(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 3; i < a.length; i += 4) if (a[i] !== b[i]) return false;
  return true;
}

function maxAbs(a, b) {
  if (a.length !== b.length) return Infinity;
  let d = 0;
  for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
  return d;
}

function frame(traj, k, N) { return traj.subarray(k * N * 3, (k + 1) * N * 3); }

function maxVertexDist(a, b) {
  if (a.length !== b.length) return Infinity;
  let d2 = 0;
  for (let i = 0; i < a.length; i += 3) {
    const dx = a[i] - b[i], dy = a[i + 1] - b[i + 1], dz = a[i + 2] - b[i + 2];
    d2 = Math.max(d2, dx * dx + dy * dy + dz * dz);
  }
  return Math.sqrt(d2);
}

/** Aggregates that stay comparable after per-vertex trajectories have diverged. */
function stats(pos, pack) {
  const N = pos.length / 3;
  const c = [0, 0, 0], lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < N; i++) {
    for (let k = 0; k < 3; k++) {
      const v = pos[i * 3 + k];
      c[k] += v / N; lo[k] = Math.min(lo[k], v); hi[k] = Math.max(hi[k], v);
    }
  }
  const rest = pack.get("m.positions"), edges = pack.get("m.edges");
  let sMean = 0, sMax = 0;
  const E = edges.length / 2;
  for (let e = 0; e < E; e++) {
    const i = edges[e * 2], j = edges[e * 2 + 1];
    const len = Math.hypot(pos[i * 3] - pos[j * 3], pos[i * 3 + 1] - pos[j * 3 + 1], pos[i * 3 + 2] - pos[j * 3 + 2]);
    const r = Math.hypot(rest[i * 4] - rest[j * 4], rest[i * 4 + 1] - rest[j * 4 + 1], rest[i * 4 + 2] - rest[j * 4 + 2]);
    const s = r > 0 ? len / r : 1;
    sMean += s / Math.max(E, 1); sMax = Math.max(sMax, s);
  }
  return { centroid: c, extent: [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]], minY: lo[1], strainMean: sMean, strainMax: sMax };
}

function distToSegment(px, py, pz, a, b) {
  const abx = b[0] - a[0], aby = b[1] - a[1], abz = b[2] - a[2];
  const len2 = abx * abx + aby * aby + abz * abz;
  let t = len2 > 0 ? ((px - a[0]) * abx + (py - a[1]) * aby + (pz - a[2]) * abz) / len2 : 0;
  t = Math.min(1, Math.max(0, t));
  return Math.hypot(px - (a[0] + abx * t), py - (a[1] + aby * t), pz - (a[2] + abz * t));
}

/**
 * Closest point on triangle abc to p (Ericson, Real-Time Collision Detection 5.1.5).
 * Returns the squared distance, the signed height of p over the triangle plane and
 * whether the closest point is strictly inside the face (not on an edge or vertex).
 */
function closestOnTriangle(p, a, b, c) {
  const ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  const ap = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
  const dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  const n = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]];
  const nLen = Math.hypot(n[0], n[1], n[2]) || 1;
  const height = dot(ap, n) / nLen;
  const d1 = dot(ab, ap), d2 = dot(ac, ap);
  let q, interior = false;
  const bp = [p[0] - b[0], p[1] - b[1], p[2] - b[2]], cp = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
  const d3 = dot(ab, bp), d4 = dot(ac, bp), d5 = dot(ab, cp), d6 = dot(ac, cp);
  const vc = d1 * d4 - d3 * d2, vb = d5 * d2 - d1 * d6, va = d3 * d6 - d5 * d4;
  if (d1 <= 0 && d2 <= 0) q = a;
  else if (d3 >= 0 && d4 <= d3) q = b;
  else if (vc <= 0 && d1 >= 0 && d3 <= 0) { const v = d1 / (d1 - d3); q = [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]]; }
  else if (d6 >= 0 && d5 <= d6) q = c;
  else if (vb <= 0 && d2 >= 0 && d6 <= 0) { const w = d2 / (d2 - d6); q = [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]]; }
  else if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
    const w = (d4 - d3) / (d4 - d3 + (d5 - d6));
    q = [b[0] + w * (c[0] - b[0]), b[1] + w * (c[1] - b[1]), b[2] + w * (c[2] - b[2])];
  } else {
    const denom = 1 / (va + vb + vc), v = vb * denom, w = vc * denom;
    q = [a[0] + ab[0] * v + ac[0] * w, a[1] + ab[1] * v + ac[1] * w, a[2] + ab[2] * v + ac[2] * w];
    interior = true;
  }
  const dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2];
  return { d2: dx * dx + dy * dy + dz * dz, height, interior };
}

/**
 * Which side of every other cloth layer each vertex is on.
 * For vertex i and another layer L, find the closest triangle of L. Returns
 * side[i * numLayers + L] = +1 / -1 for the side of that triangle the vertex is on,
 * or 0 where the closest point is on an edge or vertex (the vertex is beyond the
 * border of L or over a fold, so the side is not well defined).
 */
function layerSides(get, N, faces, vertLayer, faceLayer, numLayers) {
  const side = new Int8Array(N * numLayers);
  const F = faces.length / 4;
  for (let i = 0; i < N; i++) {
    const p = get(i);
    for (let L = 0; L < numLayers; L++) {
      if (L === vertLayer[i]) continue;
      let best = null;
      for (let f = 0; f < F; f++) {
        if (faceLayer[f] !== L) continue;
        const r = closestOnTriangle(p, get(faces[f * 4]), get(faces[f * 4 + 1]), get(faces[f * 4 + 2]));
        if (!best || r.d2 < best.d2) best = r;
      }
      if (best && best.interior && best.height !== 0) side[i * numLayers + L] = best.height > 0 ? 1 : -1;
    }
  }
  return side;
}

function layerInfo(pack, N) {
  const rest = pack.get("m.rest_pos"), faces = pack.get("m.faces");
  const ids = [...new Set(Array.from({ length: N }, (_, i) => rest[i * 4 + 3]))].sort((a, b) => a - b);
  if (ids.length < 2 || pack.has("m.tets")) return null;
  const vertLayer = Int32Array.from({ length: N }, (_, i) => ids.indexOf(rest[i * 4 + 3]));
  const faceLayer = Int32Array.from({ length: faces.length / 4 }, (_, f) => vertLayer[faces[f * 4]]);
  const pos = pack.get("m.positions");
  const restSide = layerSides((i) => [pos[i * 4], pos[i * 4 + 1], pos[i * 4 + 2]], N, faces, vertLayer, faceLayer, ids.length);
  return { faces, vertLayer, faceLayer, numLayers: ids.length, restSide };
}

function invariants(res, pack, N, K, layers) {
  const traj = res.get("traj.pos");
  const pinned = pack.get("m.pinned"), rest = pack.get("m.positions"), restPos = pack.get("m.rest_pos");
  const floorY = pack.get("p.floor_y")[0], sph = pack.get("p.sphere"), dt = pack.get("p.dt")[0];
  const checkpoints = pack.get("t.checkpoints");
  const caps0 = pack.get("p.capsules"), pinVel = pack.get("t.pin_vel");
  let pinDrift = 0, floorPen = 0, sphPen = 0, capPen = 0, crossings = 0;
  for (let k = 0; k < K; k++) {
    const p = frame(traj, k, N);
    const targets = pinVel ? pinTargetsAtFrame(restPos, pinned, pinVel, checkpoints[k], dt) : rest;
    const caps = caps0 ? capsulesAtFrame(caps0, checkpoints[k], dt) : null;
    for (let i = 0; i < N; i++) {
      const x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2];
      if (pinned[i] > 0.5) {
        pinDrift = Math.max(pinDrift, Math.abs(x - targets[i * 4]), Math.abs(y - targets[i * 4 + 1]), Math.abs(z - targets[i * 4 + 2]));
      }
      floorPen = Math.max(floorPen, floorY - y);
      if (sph[3] > 0) sphPen = Math.max(sphPen, sph[3] - Math.hypot(x - sph[0], y - sph[1], z - sph[2]));
      if (caps) {
        for (let c = 0; c < caps.length; c += 12) {
          capPen = Math.max(capPen, caps[c + 3] - distToSegment(x, y, z, caps.subarray(c, c + 3), caps.subarray(c + 4, c + 7)));
        }
      }
    }
    if (layers) {
      const side = layerSides((i) => [p[i * 3], p[i * 3 + 1], p[i * 3 + 2]], N, layers.faces, layers.vertLayer, layers.faceLayer, layers.numLayers);
      for (let j = 0; j < side.length; j++) if (side[j] !== 0 && layers.restSide[j] !== 0 && side[j] !== layers.restSide[j]) crossings++;
    }
  }
  return { pinDrift, floorPen, sphPen, capPen, crossings };
}

/** Exact fingerprint of everything a variant produced for one scene. */
function fingerprint(res) {
  const parts = RESULT_KEYS.filter((k) => res.has(k)).map((k) => {
    const a = res.get(k);
    return new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  });
  const all = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let off = 0;
  for (const p of parts) { all.set(p, off); off += p.length; }
  return hex64(fnv1a64Words(all));
}

function sameWords(a, b) { return a && b && a.length === 2 && b.length === 2 && a[0] === b[0] && a[1] === b[1]; }

// ---- fingerprints --------------------------------------------------------------------------
//
// Exact output bits depend on more than the solver: the driver and its shader compiler,
// the CPU a software rasteriser JIT-compiles for, the thread count and the shader
// toolchain. A hash is therefore stored with everything that produced it and only
// compared when all of it matches:
//
//   platform  CPU model, architecture, OS type, LP_NUM_THREADS
//   variant   device string (driver + version) and the toolchain that built its shaders
//
// fingerprints.json: { platforms: [{ cpu, arch, os, lp_num_threads,
//                                    variants: { <variant>: { device, toolchain,
//                                                             scenes: { <id>: { pack, hash } } } } }] }

function cpuModel() {
  const model = os.cpus()[0]?.model?.trim();
  if (model && model !== "unknown") return model;
  // Node reports "unknown" for most ARM Linux CPUs; lavapipe JIT-compiles for the exact
  // CPU, so tell them apart by the ID registers Linux exposes.
  try {
    const info = readFileSync("/proc/cpuinfo", "utf8");
    const field = (name) => info.match(new RegExp(`^${name}\\s*:\\s*(\\S+)`, "m"))?.[1];
    if (field("CPU implementer")) return `ARM implementer ${field("CPU implementer")} part ${field("CPU part")} variant ${field("CPU variant")}`;
  } catch { /* not Linux */ }
  return "unknown";
}

function hostPlatform() {
  return {
    cpu: cpuModel(), arch: process.arch,
    // OS type only: the release (kernel) does not change GPU output; driver versions are
    // in each variant's device string, and Dawn's includes the macOS version.
    os: os.type(), lp_num_threads: process.env.LP_NUM_THREADS ?? "",
  };
}

const platformKey = (p) => [p.cpu, p.arch, p.os, `LP_NUM_THREADS=${p.lp_num_threads}`].join(" | ");

let toolVersions = null;
function toolchainOf(variant) {
  if (!toolVersions) {
    toolVersions = { webgpu: "", glslang: "" };
    try { toolVersions.webgpu = `webgpu ${JSON.parse(readFileSync(join(here, "node_modules", "webgpu", "package.json"), "utf8")).version}`; } catch { /* not installed */ }
    try { toolVersions.glslang = execFileSync("glslangValidator", ["--version"], { encoding: "utf8" }).split("\n")[0].trim(); } catch { /* not installed */ }
  }
  if (variant.startsWith("webgpu-")) return toolVersions.webgpu;
  if (variant.startsWith("vulkan-")) return toolVersions.glslang;
  // metal-*: shaders are compiled by the OS at runtime; the OS release covers it.
  // cuda-*: the device string names the CUDA and PyTorch versions that built the extension.
  return "";
}

function loadPrints(goldens) {
  const path = join(goldens, "fingerprints.json");
  const data = existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : {};
  return { path, platforms: Array.isArray(data.platforms) ? data.platforms : [] };
}

function savePrints(prints) {
  writeFileSync(prints.path, JSON.stringify({
    _about: "Exact output hashes, stored with the platform, device and toolchain that produced them. See README.md, 'Fingerprints'.",
    platforms: prints.platforms,
  }, null, 2) + "\n");
}

/** Fingerprints of every result file in `resultsDir`, grouped as in fingerprints.json. */
function observePrints(resultsDir, variants, scenes, packHashes) {
  const out = {};
  for (const variant of variants) {
    for (const id of scenes) {
      const path = join(resultsDir, variant, `${id}.tnpk`);
      if (!existsSync(path)) continue;
      const res = decodeTnpk(readFileSync(path));
      if (!res.has("fwd.update")) continue;
      out[variant] ??= { device: text(res.get("meta.device")), toolchain: toolchainOf(variant), scenes: {} };
      out[variant].scenes[id] = { pack: packHashes[id], hash: fingerprint(res) };
    }
  }
  return out;
}

/** Merge observed fingerprints into the stored ones for `platform`. */
function storePrints(prints, platform, observed) {
  let entry = prints.platforms.find((p) => platformKey(p) === platformKey(platform));
  if (!entry) { entry = { ...platform, variants: {} }; prints.platforms.push(entry); }
  for (const [variant, obs] of Object.entries(observed)) {
    const cur = entry.variants[variant];
    const same = cur && cur.device === obs.device && cur.toolchain === obs.toolchain;
    entry.variants[variant] = { device: obs.device, toolchain: obs.toolchain, scenes: { ...(same ? cur.scenes : {}), ...obs.scenes } };
  }
  prints.platforms.sort((a, b) => platformKey(a).localeCompare(platformKey(b)));
}

function recordFingerprints(args) {
  const report = JSON.parse(readFileSync(args.recordFingerprints, "utf8"));
  if (!report.platform || !report.fingerprints?.observed) throw new Error("report has no platform / fingerprints.observed block");
  const real = (report.rows ?? []).filter((r) => !r.ok && !r.check.startsWith("fingerprint"));
  if (real.length) throw new Error(`refusing to record: the run failed ${real.length} check(s) other than fingerprints`);
  const prints = loadPrints(args.goldens);
  storePrints(prints, report.platform, report.fingerprints.observed);
  savePrints(prints);
  const n = Object.values(report.fingerprints.observed).reduce((s, v) => s + Object.keys(v.scenes).length, 0);
  console.log(`recorded ${n} fingerprints for: ${platformKey(report.platform)}`);
}

// ---- bless ---------------------------------------------------------------------------------

function bless(args) {
  const packScenes = listScenes(args.packs);
  const manifest = { references: REFERENCES, scenes: {} };
  for (const [family, reference] of Object.entries(REFERENCES)) {
    const src = join(args.results, reference);
    if (!existsSync(src)) throw new Error(`cannot bless: no results for reference variant at ${src}`);
    const missing = packScenes.filter((s) => !listScenes(src).includes(s));
    if (missing.length) throw new Error(`cannot bless: ${reference} results missing for ${missing.join(", ")}`);
    const dst = join(args.goldens, family);
    rmSync(dst, { recursive: true, force: true });
    mkdirSync(dst, { recursive: true });
    for (const id of packScenes) {
      const bytes = readFileSync(join(src, `${id}.tnpk`));
      const res = decodeTnpk(bytes);
      const packWords = fnv1a64Words(readFileSync(join(args.packs, `${id}.tnpk`)));
      if (!sameWords(res.get("meta.pack_fnv1a64"), packWords)) throw new Error(`cannot bless ${id}: ${reference} results are from a different scene pack`);
      if (text(res.get("meta.weights")) !== family) throw new Error(`cannot bless ${id}: ${reference} did not run with ${family} weights`);
      copyFileSync(join(src, `${id}.tnpk`), join(dst, `${id}.tnpk`));
      manifest.scenes[id] ??= { pack_fnv1a64: hex64(packWords), device: text(res.get("meta.device")) };
    }
    console.log(`blessed ${packScenes.length} scenes for ${family} weights from ${reference}`);
  }
  writeFileSync(join(args.goldens, "manifest.json"), JSON.stringify(manifest, null, 2) + "\n");

  // Fingerprints: record this platform's, and drop every stored hash for a scene whose
  // pack changed or that no longer exists (it can never match again).
  const variants = listDirs(args.results);
  const packs = Object.fromEntries(packScenes.map((id) => [id, manifest.scenes[id].pack_fnv1a64]));
  const prints = loadPrints(args.goldens);
  for (const p of prints.platforms) {
    for (const v of Object.values(p.variants ?? {})) {
      for (const [id, e] of Object.entries(v.scenes ?? {})) if (packs[id] !== e.pack) delete v.scenes[id];
    }
    for (const [name, v] of Object.entries(p.variants ?? {})) if (Object.keys(v.scenes).length === 0) delete p.variants[name];
  }
  prints.platforms = prints.platforms.filter((p) => Object.keys(p.variants ?? {}).length > 0);
  const platform = hostPlatform();
  storePrints(prints, platform, observePrints(args.results, variants, packScenes, packs));
  savePrints(prints);
  console.log(`recorded fingerprints for ${variants.length} variants on: ${platformKey(platform)}`);
}

// ---- check ---------------------------------------------------------------------------------

function main() {
  const args = parseArgs(process.argv);
  if (args.recordFingerprints) return recordFingerprints(args);
  if (args.bless) return bless(args);

  const tolFile = JSON.parse(readFileSync(args.tolerances, "utf8"));
  // Later entries win: default < scene < hardware default < hardware scene < variant.
  // "hardware" applies to real GPUs: their shader compilers round differently from lavapipe's
  // (fused multiply-adds, fast math on Metal), and the simulation amplifies that, so
  // trajectories spread further from the goldens than on a software rasteriser.
  const tolFor = (scene, variant, device) => {
    const hw = !SOFTWARE_DEVICE.test(device) ? tolFile.hardware ?? {} : {};
    return { ...tolFile.default, ...(tolFile.scenes?.[scene] ?? {}), ...(hw.default ?? {}), ...(hw.scenes?.[scene] ?? {}),
      ...(tolFile.variants?.[variant] ?? tolFile.variants?.[baseVariant(variant)] ?? {}) };
  };
  const scenes = listScenes(args.packs);
  const variants = listDirs(args.results);
  const rows = [];
  const add = (variant, scene, check, value, limit, ok, unit = "") => rows.push({ variant, scene, check, value, limit, ok, unit });

  const platform = hostPlatform();
  const recorded = loadPrints(args.goldens).platforms.find((p) => platformKey(p) === platformKey(platform));
  const printChanges = [], printStale = [], printMissing = [];
  let printsChecked = 0;
  const packHashes = {};
  for (const scene of scenes) packHashes[scene] = hex64(fnv1a64Words(readFileSync(join(args.packs, `${scene}.tnpk`))));
  const observed = observePrints(args.results, variants, scenes, packHashes);

  for (const need of args.require) {
    if (!variants.includes(need)) add(need, "*", "present", 0, 1, false);
  }
  if (Object.keys(REFERENCES).some((family) => listScenes(join(args.goldens, family)).length === 0)) {
    console.error(`no goldens in ${args.goldens}: run the reference variants, then \`node compare.mjs --bless\``);
    process.exit(2);
  }

  for (const scene of scenes) {
    const packBytes = readFileSync(join(args.packs, `${scene}.tnpk`));
    const pack = decodeTnpk(packBytes);
    const packWords = fnv1a64Words(packBytes);
    const N = pack.get("m.positions").length / 4;
    const K = pack.get("t.checkpoints").length;
    const gold = {}, goldStats = {};
    let stale = false;
    for (const family of Object.keys(REFERENCES)) {
      const goldPath = join(args.goldens, family, `${scene}.tnpk`);
      if (!existsSync(goldPath)) { add(`goldens/${family}`, scene, "present", 0, 1, false); stale = true; continue; }
      gold[family] = decodeTnpk(readFileSync(goldPath));
      if (!sameWords(gold[family].get("meta.pack_fnv1a64"), packWords)) {
        // The mesh builder or scene definition changed: every comparison below would be meaningless.
        add(`goldens/${family}`, scene, "pack (scene changed: re-bless if intended)", 0, 1, false);
        stale = true;
        continue;
      }
      goldStats[family] = [];
      for (let k = 0; k < K; k++) goldStats[family].push(stats(frame(gold[family].get("traj.pos"), k, N), pack));
    }
    if (stale) continue;
    const layers = layerInfo(pack, N);

    for (const variant of variants) {
      const path = join(args.results, variant, `${scene}.tnpk`);
      if (!existsSync(path)) { add(variant, scene, "present", 0, 1, false); continue; }
      const res = decodeTnpk(readFileSync(path));
      const tol = tolFor(scene, variant, text(res.get("meta.device")));
      add(variant, scene, "pack", 0, 0, sameWords(res.get("meta.pack_fnv1a64"), packWords));

      const family = text(res.get("meta.weights"));
      if (!gold[family]) { add(variant, scene, "meta.weights (must be f32 or f16)", 0, 0, false); continue; }
      const g = gold[family];
      const fwd = res.get("fwd.update"), fwd2 = res.get("fwd2.update"), grad = res.get("grad.grad"), traj = res.get("traj.pos");
      const skipped = !traj && res.has("traj.skipped");
      const shapesOk = fwd?.length === N * 4 && fwd2?.length === N * 4 && grad?.length === N * 4 &&
        (skipped || traj?.length === K * N * 3) &&
        res.get("fwd.log_scale")?.length === 3 && res.get("fwd2.log_scale")?.length === 3;
      if (!shapesOk) { add(variant, scene, "shapes", 0, 0, false); continue; }
      const finite = RESULT_KEYS.every((k) => !res.has(k) || allFinite(res.get(k)));
      add(variant, scene, "finite", 0, 0, finite);
      if (!finite) continue;

      for (const [name, key] of [["forward", "fwd"], ["forward.small", "fwd2"]]) {
        const a = res.get(`${key}.update`), b = g.get(`${key}.update`);
        const f = sameW(a, b) ? relLinfXyz(a, b) : Infinity;
        const limit = key === "fwd" ? tol.kernel_forward_rel : tol.kernel_forward_small_rel;
        add(variant, scene, name, f, limit, f <= limit);
        const ls = maxAbs(res.get(`${key}.log_scale`), g.get(`${key}.log_scale`));
        add(variant, scene, `${name}.log_scale`, ls, tol.kernel_log_scale_abs, ls <= tol.kernel_log_scale_abs);
      }
      const gr = relLinfXyz(grad, g.get("grad.grad"));
      add(variant, scene, "gradient", gr, tol.kernel_grad_rel, gr <= tol.kernel_grad_rel);

      if (skipped) {
        // Only scenes that depend on self-contact may be skipped; a backend cannot opt out of the rest.
        const allowed = pack.has("t.self_contact") && pack.get("t.self_contact")[0] !== 0;
        add(variant, scene, allowed ? `trajectory skipped (${text(res.get("traj.skipped"))})`
          : `trajectory skipped, but this scene does not need self-contact (backend said: ${text(res.get("traj.skipped"))})`, 0, 0, allowed);
      }

      if (!skipped) {
        const d1 = maxVertexDist(frame(traj, 0, N), frame(g.get("traj.pos"), 0, N)) * 1000;
        add(variant, scene, "frame1", d1, tol.first_frame_max_mm, d1 <= tol.first_frame_max_mm, "mm");

        let cen = 0, ext = 0, strain = 0, strainMax = 0;
        for (let k = 1; k < K; k++) {
          const s = stats(frame(traj, k, N), pack), gs = goldStats[family][k];
          cen = Math.max(cen, Math.hypot(s.centroid[0] - gs.centroid[0], s.centroid[1] - gs.centroid[1], s.centroid[2] - gs.centroid[2]) * 1000);
          for (let a = 0; a < 3; a++) ext = Math.max(ext, Math.abs(s.extent[a] - gs.extent[a]) * 1000);
          strain = Math.max(strain, Math.abs(s.strainMean - gs.strainMean));
          strainMax = Math.max(strainMax, s.strainMax);
        }
        add(variant, scene, "late.centroid", cen, tol.late_centroid_mm, cen <= tol.late_centroid_mm, "mm");
        add(variant, scene, "late.extent", ext, tol.late_extent_mm, ext <= tol.late_extent_mm, "mm");
        add(variant, scene, "late.mean_strain", strain, tol.late_mean_strain_abs, strain <= tol.late_mean_strain_abs);

        const inv = invariants(res, pack, N, K, layers);
        add(variant, scene, "inv.pinned", inv.pinDrift * 1000, tol.pinned_drift_mm, inv.pinDrift * 1000 <= tol.pinned_drift_mm, "mm");
        add(variant, scene, "inv.floor", inv.floorPen * 1000, tol.floor_penetration_mm, inv.floorPen * 1000 <= tol.floor_penetration_mm, "mm");
        add(variant, scene, "inv.sphere", inv.sphPen * 1000, tol.sphere_penetration_mm, inv.sphPen * 1000 <= tol.sphere_penetration_mm, "mm");
        if (pack.has("p.capsules")) {
          add(variant, scene, "inv.capsule", inv.capPen * 1000, tol.capsule_penetration_mm, inv.capPen * 1000 <= tol.capsule_penetration_mm, "mm");
        }
        if (layers) add(variant, scene, "inv.layers", inv.crossings, tol.layer_crossings, inv.crossings <= tol.layer_crossings, "vertices through another layer");
        add(variant, scene, "inv.max_strain", strainMax, tol.max_edge_strain, strainMax <= tol.max_edge_strain);
      }

      const env = recorded?.variants?.[variant];
      const want = env && env.device === observed[variant]?.device && env.toolchain === observed[variant]?.toolchain ? env.scenes?.[scene] : null;
      if (!want) printMissing.push(`${variant}/${scene}`);
      else if (want.pack !== packHashes[scene]) printStale.push(`${variant}/${scene}`);
      else {
        printsChecked++;
        if (observed[variant]?.scenes?.[scene]?.hash !== want.hash) {
          printChanges.push(`${variant}/${scene}`);
          if (args.strictFingerprints) add(variant, scene, "fingerprint (output changed bit-for-bit)", 0, 0, false);
        }
      }

      if (args.rerun) {
        const p2 = join(args.rerun, variant, `${scene}.tnpk`);
        if (!existsSync(p2)) add(variant, scene, "determinism (rerun missing)", 0, 0, false);
        else {
          const r2 = decodeTnpk(readFileSync(p2));
          let diff = 0;
          for (const key of RESULT_KEYS.filter((k) => res.has(k))) {
            const x = res.get(key), y = r2.get(key);
            if (!y || x.length !== y.length) { diff = Infinity; break; }
            const a = new Uint32Array(x.buffer, x.byteOffset, x.length), b = new Uint32Array(y.buffer, y.byteOffset, y.length);
            for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) diff++;
          }
          add(variant, scene, "determinism", diff, 0, diff === 0, "differing floats");
        }
      }
    }
  }

  // ---- report ----
  const fmt = (v) => (v === 0 ? "0" : Math.abs(v) >= 0.01 && Math.abs(v) < 1e4 ? v.toFixed(3) : v.toExponential(2));
  const groups = new Map();
  for (const r of rows) {
    const key = `${r.variant}\u0000${r.scene}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(r);
  }
  const pick = (rs, name) => rs.find((r) => r.check === name);
  console.log(`${"variant".padEnd(22)} ${"scene".padEnd(15)} ${"forward".padStart(8)} ${"fwd.small".padStart(9)} ${"gradient".padStart(8)} ${"frame1 mm".padStart(9)} ${"late mm".padStart(8)}  result`);
  for (const [key, rs] of groups) {
    const [variant, scene] = key.split("\u0000");
    const ok = rs.every((r) => r.ok);
    const kernelsOnly = rs.some((r) => r.check.startsWith("trajectory skipped"));
    const cell = (name) => { const r = pick(rs, name); return (r ? fmt(r.value) : "-"); };
    console.log(`${variant.padEnd(22)} ${scene.padEnd(15)} ${cell("forward").padStart(8)} ${cell("forward.small").padStart(9)} ${cell("gradient").padStart(8)} ${cell("frame1").padStart(9)} ${cell("late.centroid").padStart(8)}  ${ok ? "PASS" : "FAIL"}${kernelsOnly ? " (kernels only)" : ""}`);
    for (const r of rs.filter((x) => !x.ok)) {
      // Pass/fail-only checks (pack, shapes, present, ...) carry no measurement.
      const measured = r.unit || r.value !== 0 || r.limit !== 0;
      console.log(`    FAIL ${r.check}${measured ? `: ${fmt(r.value)}${r.unit ? " " + r.unit : ""} (limit ${fmt(r.limit)})` : ""}`);
    }
  }

  // Worst value per check, split by reference variants and the rest: this is the
  // measured spread the limits in tolerances.json are derived from.
  const refs = new Set(Object.values(REFERENCES));
  const worst = new Map();
  for (const r of rows) {
    if (!Number.isFinite(r.limit) || /^(pack|finite|present|shapes|fingerprint|meta|trajectory)/.test(r.check)) continue;
    const key = `${r.check}\u0000${r.scene}`;
    const w = worst.get(key) ?? { check: r.check, scene: r.scene, limit: r.limit, unit: r.unit, ref: 0, other: 0 };
    if (refs.has(r.variant)) w.ref = Math.max(w.ref, r.value); else w.other = Math.max(w.other, r.value);
    worst.set(key, w);
  }

  const failed = rows.filter((r) => !r.ok);
  const annotate = (msg) => { if (process.env.GITHUB_ACTIONS) console.log(`::warning title=Conformance fingerprints::${msg}`); };
  console.log(`\nplatform: ${platformKey(platform)}`);
  if (printsChecked === 0) {
    const msg = "no fingerprints are recorded for this platform, device and toolchain, so bit-exact output was not checked. " +
      "Record them with `node conformance/compare.mjs --record-fingerprints <report.json>` (the report of this run).";
    console.log(`fingerprints: ${msg}`);
    if (args.strictFingerprints) annotate(msg);
  } else if (printChanges.length === 0) {
    console.log(`fingerprints: ${printsChecked}/${printsChecked} outputs are bit-identical to the recorded run`);
  } else {
    console.log(`fingerprints: ${printChanges.length}/${printsChecked} outputs differ bit-for-bit from the recorded run` +
      ` (${args.strictFingerprints ? "failing: --strict-fingerprints" : "advisory"}):`);
    console.log(`    ${printChanges.join(", ")}`);
    console.log("    Expected after an intended solver change: review, then record this run's report with --record-fingerprints.");
  }
  if (printsChecked > 0 && printMissing.length) {
    const msg = `${printMissing.length} outputs have no recorded fingerprint for this device and toolchain and were not checked: ${printMissing.join(", ")}`;
    console.log(`fingerprints: ${msg}`);
    if (args.strictFingerprints) annotate(msg);
  }
  if (printStale.length) {
    const msg = `${printStale.length} recorded fingerprints are for an older scene pack and were skipped; record this run's report to refresh them.`;
    console.log(`fingerprints: ${msg}`);
    if (args.strictFingerprints) annotate(msg);
  }

  mkdirSync(dirname(args.report), { recursive: true });
  writeFileSync(args.report, JSON.stringify({
    passed: failed.length === 0, checks: rows.length, failed: failed.length,
    platform, packs: packHashes,
    fingerprints: { checked: printsChecked, changed: printChanges, stale: printStale, missing: printMissing, observed },
    worst: [...worst.values()], rows,
  }, null, 2) + "\n");
  console.log(`\n${failed.length === 0 ? "CONFORMANCE: ALL PASSED" : "CONFORMANCE: " + failed.length + " CHECK(S) FAILED"} (${rows.length} checks, ${variants.length} backend variants, ${scenes.length} scenes)`);
  process.exit(failed.length === 0 ? 0 : 1);
}

main();
