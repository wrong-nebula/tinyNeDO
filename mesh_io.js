/**
 * Zero-Dependency .OBJ & .GLB (glTF 2.0) Mesh Loader for tinyNeDO WebGPU
 * =====================================================================
 * Parses user drag-and-drop .obj or .glb files cleanly in the browser:
 *   - As Cloth: auto-feeds into `buildClothFromIndexedMesh` (3-level V-cycle)
 *   - As 3D SDF Obstacle: normalizes scale + packs triangle soup for <5ms GPU
 *     `mesh_to_sdf.wgsl` 64^3 rgba16float baking + smooth rendering!
 */

export function parseObj(text) {
  const verts = [];
  const indices = [];
  const lines = text.split(/\r?\n/);
  for (let li = 0; li < lines.length; li++) {
    const line = lines[li].trim();
    if (!line || line[0] === "#") continue;
    const parts = line.split(/\s+/);
    if (parts[0] === "v" && parts.length >= 4) {
      verts.push(parseFloat(parts[1]), parseFloat(parts[2]), parseFloat(parts[3]));
    } else if (parts[0] === "f" && parts.length >= 4) {
      const nVerts = verts.length / 3;
      const faceIdx = [];
      for (let k = 1; k < parts.length; k++) {
        const tok = parts[k].split("/")[0];
        let idx = parseInt(tok, 10);
        if (Number.isNaN(idx)) continue;
        idx = idx < 0 ? nVerts + idx : idx - 1;
        if (idx >= 0 && idx < nVerts) faceIdx.push(idx);
      }
      for (let k = 1; k + 1 < faceIdx.length; k++) {
        indices.push(faceIdx[0], faceIdx[k], faceIdx[k + 1]);
      }
    }
  }
  return {
    positions: new Float32Array(verts),
    indices: new Uint32Array(indices),
  };
}

export function parseGlb(buffer) {
  const dv = new DataView(buffer);
  if (buffer.byteLength < 20 || dv.getUint32(0, true) !== 0x46546c67) {
    throw new Error("Invalid .glb header (expected glTF 2.0 binary magic)");
  }
  const totalLen = dv.getUint32(8, true);
  let off = 12;
  let gltf = null;
  let binChunk = null;
  while (off + 8 <= totalLen) {
    const chunkLen = dv.getUint32(off, true);
    const chunkType = dv.getUint32(off + 4, true);
    const dataOff = off + 8;
    if (chunkType === 0x4e4f534a) {
      gltf = JSON.parse(new TextDecoder("utf-8").decode(new Uint8Array(buffer, dataOff, chunkLen)));
    } else if (chunkType === 0x004e4942) {
      binChunk = new Uint8Array(buffer, dataOff, chunkLen);
    }
    off = dataOff + chunkLen;
  }
  if (!gltf || !binChunk || !gltf.meshes || gltf.meshes.length === 0) {
    throw new Error("GLB contains no valid mesh primitives");
  }

  const readAccessor = (accIdx) => {
    const acc = gltf.accessors[accIdx];
    const bv = gltf.bufferViews[acc.bufferView];
    const byteOff = (bv.byteOffset || 0) + (acc.byteOffset || 0);
    const stride = bv.byteStride || 0;
    const compMap = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 };
    const comps = compMap[acc.type] || 1;
    const ct = acc.componentType;
    const count = acc.count;
    const out = ct === 5126 ? new Float32Array(count * comps) : new Uint32Array(count * comps);
    const elemBytes = ct === 5126 || ct === 5125 ? 4 : (ct === 5123 ? 2 : 1);
    const step = stride || (comps * elemBytes);
    const view = new DataView(binChunk.buffer, binChunk.byteOffset, binChunk.byteLength);
    for (let i = 0; i < count; i++) {
      const base = byteOff + i * step;
      for (let c = 0; c < comps; c++) {
        const p = base + c * elemBytes;
        if (ct === 5126) out[i * comps + c] = view.getFloat32(p, true);
        else if (ct === 5125) out[i * comps + c] = view.getUint32(p, true);
        else if (ct === 5123) out[i * comps + c] = view.getUint16(p, true);
        else out[i * comps + c] = view.getUint8(p);
      }
    }
    return out;
  };

  const allPos = [];
  const allIdx = [];
  const TRIANGLES = 4, TRIANGLE_STRIP = 5, TRIANGLE_FAN = 6;
  let vBase = 0;
  for (const mesh of gltf.meshes) {
    for (const prim of mesh.primitives || []) {
      if (prim.attributes?.POSITION === undefined) continue;
      const mode = prim.mode ?? TRIANGLES;
      // Points and lines have no surface; exclude their vertices from normalization too.
      if (mode !== TRIANGLES && mode !== TRIANGLE_STRIP && mode !== TRIANGLE_FAN) continue;
      const pos = readAccessor(prim.attributes.POSITION);
      const nV = pos.length / 3;
      const idx = prim.indices === undefined ? null : readAccessor(prim.indices);
      const count = idx ? idx.length : nV;
      const vertex = i => vBase + (idx ? idx[i] : i);
      const start = allIdx.length;
      if (mode === TRIANGLES) {
        if (count % 3 !== 0) throw new Error("GLB triangle list has an incomplete face");
        for (let i = 0; i < count; i++) allIdx.push(vertex(i));
      } else {
        for (let i = 2; i < count; i++) {
          const a = vertex(mode === TRIANGLE_FAN ? 0 : i - 2);
          const b = vertex(i - 1);
          const c = vertex(i);
          // Strip connectors still count toward winding parity, but are not faces.
          if (a === b || b === c || c === a) continue;
          if (mode === TRIANGLE_STRIP && i % 2) allIdx.push(b, a, c);
          else allIdx.push(a, b, c);
        }
      }
      if (allIdx.length === start) continue;
      for (let i = 0; i < pos.length; i++) allPos.push(pos[i]);
      vBase += nV;
    }
  }
  if (!allIdx.length) throw new Error("GLB contains no triangles");
  return {
    positions: new Float32Array(allPos),
    indices: new Uint32Array(allIdx),
  };
}

export async function loadMeshFile(file) {
  const name = file.name.toLowerCase();
  if (name.endsWith(".obj")) {
    return parseObj(await file.text());
  }
  if (name.endsWith(".glb")) {
    return parseGlb(await file.arrayBuffer());
  }
  throw new Error(`Unsupported file format "${file.name}" (drop a .glb or .obj file)`);
}

/**
 * Center mesh on X/Z, rest bottom cleanly at `baseY`, and normalize max extent to `targetSpan`.
 */
export function normalizeMesh(positions, targetSpan = 0.64, baseY = 0.08) {
  const N = Math.floor(positions.length / 3);
  if (N === 0) throw new Error("Empty mesh (0 vertices)");
  let minX = 1e9, minY = 1e9, minZ = 1e9;
  let maxX = -1e9, maxY = -1e9, maxZ = -1e9;
  for (let i = 0; i < N; i++) {
    const x = positions[i * 3], y = positions[i * 3 + 1], z = positions[i * 3 + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 1e-6);
  const scale = targetSpan / span;
  const cx = 0.5 * (minX + maxX);
  const cz = 0.5 * (minZ + maxZ);
  const out = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    out[i * 3 + 0] = (positions[i * 3 + 0] - cx) * scale;
    out[i * 3 + 1] = (positions[i * 3 + 1] - minY) * scale + baseY;
    out[i * 3 + 2] = (positions[i * 3 + 2] - cz) * scale;
  }
  const bmin = [(minX - cx) * scale - 0.14, Math.max(0.0, baseY - 0.10), (minZ - cz) * scale - 0.14];
  const bmax = [(maxX - cx) * scale + 0.14, (maxY - minY) * scale + baseY + 0.14, (maxZ - cz) * scale + 0.14];
  return { positions: out, bmin, bmax };
}

/**
 * Pack triangle soup for BOTH `mesh_to_sdf.wgsl` (3 vec4/tri) and `vs_sdf_mesh` ([x,y,z,nx,ny,nz]).
 */
export function packObstacleMeshBuffers(positions, indices, maxBakeTris = 1536) {
  const F = Math.floor(indices.length / 3);
  const renderVerts = new Float32Array(F * 18); // 3 verts * 6 floats
  const step = Math.max(1, Math.ceil(F / maxBakeTris));
  const bakeTriList = [];

  for (let fi = 0; fi < F; fi++) {
    const i0 = indices[fi * 3 + 0] * 3;
    const i1 = indices[fi * 3 + 1] * 3;
    const i2 = indices[fi * 3 + 2] * 3;
    const ax = positions[i0], ay = positions[i0 + 1], az = positions[i0 + 2];
    const bx = positions[i1], by = positions[i1 + 1], bz = positions[i1 + 2];
    const cx = positions[i2], cy = positions[i2 + 1], cz = positions[i2 + 2];
    const ex = bx - ax, ey = by - ay, ez = bz - az;
    const fx = cx - ax, fy = cy - ay, fz = cz - az;
    let nx = ey * fz - ez * fy, ny = ez * fx - ex * fz, nz = ex * fy - ey * fx;
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;

    const r = fi * 18;
    renderVerts[r + 0] = ax; renderVerts[r + 1] = ay; renderVerts[r + 2] = az;
    renderVerts[r + 3] = nx; renderVerts[r + 4] = ny; renderVerts[r + 5] = nz;
    renderVerts[r + 6] = bx; renderVerts[r + 7] = by; renderVerts[r + 8] = bz;
    renderVerts[r + 9] = nx; renderVerts[r + 10] = ny; renderVerts[r + 11] = nz;
    renderVerts[r + 12] = cx; renderVerts[r + 13] = cy; renderVerts[r + 14] = cz;
    renderVerts[r + 15] = nx; renderVerts[r + 16] = ny; renderVerts[r + 17] = nz;

    if (fi % step === 0) {
      bakeTriList.push(ax, ay, az, 0, bx, by, bz, 0, cx, cy, cz, 0);
    }
  }
  return {
    renderVerts,
    renderVertCount: F * 3,
    bakeTris: new Float32Array(bakeTriList),
    numBakeTris: bakeTriList.length / 12,
  };
}
