using System;
using System.Collections.Generic;
using System.Linq;

namespace TinyNedo.Editor
{
    /// <summary>
    /// Checks TinyNedoMeshBuilder against mesh.js: rebuilds a scene pack's mesh from its rest positions, faces
    /// (or tetrahedra), pins and layer ids, with the builder's default options as the scenes use them, and
    /// compares every array bit for bit with the one mesh.js wrote into the pack.
    /// </summary>
    public static class MeshBuilderCheck
    {
        /// <summary>The arrays that differ, with the first differing index; empty when the meshes are identical.</summary>
        public static List<string> Differences(Tnpk pack)
        {
            var want = ConformanceRunner.MeshFromPack(pack);
            var got = Rebuild(want);
            var diffs = new List<string>();
            void F(string name, float[] a, float[] b) { string d = Diff(a, b, (x, y) => BitConverter.SingleToInt32Bits(x) == BitConverter.SingleToInt32Bits(y)); if (d != null) diffs.Add($"{name}: {d}"); }
            void U(string name, uint[] a, uint[] b) { string d = Diff(a, b, (x, y) => x == y); if (d != null) diffs.Add($"{name}: {d}"); }

            F("positions", want.positions, got.positions);
            F("rest_pos", want.restPos, got.restPos);
            F("rest_excl_r2", new[] { want.restExclR2 }, new[] { got.restExclR2 });
            F("pinned", want.pinned, got.pinned);
            U("faces", want.faces, got.faces);
            F("face_dm_inv", want.faceDmInv, got.faceDmInv);
            F("face_area", want.faceArea, got.faceArea);
            U("hinges", want.hinges, got.hinges);
            F("hinge_weight", want.hingeWeight, got.hingeWeight);
            U("edges", want.edges, got.edges);
            U("csr_row_ptr", want.csrRowPtr, got.csrRowPtr);
            U("csr_neighbors", want.csrNeighbors, got.csrNeighbors);
            U("cluster_id", want.clusterId, got.clusterId);
            F("cluster_inv_size", want.clusterInvSize, got.clusterInvSize);
            U("coarse_row_ptr", want.coarseRowPtr, got.coarseRowPtr);
            U("coarse_neighbors", want.coarseNeighbors, got.coarseNeighbors);
            U("super_id", want.superId, got.superId);
            F("super_inv_size", want.superInvSize, got.superInvSize);
            U("super_row_ptr", want.superRowPtr, got.superRowPtr);
            U("super_neighbors", want.superNeighbors, got.superNeighbors);
            U("tets", want.tets, got.tets);
            F("tet_dm_inv", want.tetDmInv, got.tetDmInv);
            F("tet_mat", want.tetMat, got.tetMat);
            return diffs;
        }

        static string Diff<T>(T[] want, T[] got, Func<T, T, bool> same)
        {
            if (want == null && got == null) return null;
            if (want == null || got == null) return want == null ? "not in the pack" : "not built";
            if (want.Length != got.Length) return $"length {got.Length}, pack {want.Length}";
            int n = 0, first = -1;
            for (int i = 0; i < want.Length; i++)
                if (!same(want[i], got[i])) { n++; if (first < 0) first = i; }
            return n == 0 ? null : $"{n} of {want.Length} differ, first [{first}] = {got[first]}, pack {want[first]}";
        }

        /// <summary>The mesh rebuilt from the pack's own inputs. Cloth layers are runs of one layer id; each is
        /// built on its own and merged, as scenes.mjs builds cloth_two_layer.</summary>
        static TinyNedoMesh Rebuild(TinyNedoMesh m)
        {
            int N = m.NumVerts;
            if (m.tets != null)
            {
                return TinyNedoMeshBuilder.BuildTets(Xyz(m.restPos, 0, N), m.tets.Select(x => (int)x).ToArray(),
                    new TetOptions { pinMask = m.pinned, layerId = (int)m.restPos[3] });
            }
            var layers = new List<TinyNedoMesh>();
            for (int start = 0, end; start < N; start = end)
            {
                float layer = m.restPos[start * 4 + 3];
                for (end = start; end < N && m.restPos[end * 4 + 3] == layer; end++) { }
                var idx = new List<int>();
                for (int f = 0; f < m.NumFaces; f++)
                {
                    if (m.faces[f * 4] < start || m.faces[f * 4] >= end) continue;
                    for (int c = 0; c < 3; c++) idx.Add((int)m.faces[f * 4 + c] - start);
                }
                layers.Add(TinyNedoMeshBuilder.BuildCloth(Xyz(m.restPos, start, end), idx.ToArray(),
                    new ClothOptions { layerId = (int)layer, pinMask = m.pinned.Skip(start).Take(end - start).ToArray() }));
            }
            return layers.Count == 1 ? layers[0] : TinyNedoMeshBuilder.MergeCloth(layers);
        }

        static float[] Xyz(float[] xyzw, int from, int to)
        {
            var o = new float[(to - from) * 3];
            for (int i = from; i < to; i++)
                for (int c = 0; c < 3; c++) o[(i - from) * 3 + c] = xyzw[i * 4 + c];
            return o;
        }
    }
}
