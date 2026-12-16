using System;
using System.Collections.Generic;

namespace TinyNedo
{
    /// <summary>Options of <see cref="TinyNedoMeshBuilder.BuildCloth"/>, with mesh.js's defaults.</summary>
    public sealed class ClothOptions
    {
        /// <summary>Mass per square metre (kg/m²).</summary>
        public double density = 0.28;
        /// <summary>Dihedral bending stiffness.</summary>
        public double kb = 1.2e-4;
        /// <summary>Layer id: the broadphase skips rest-pose neighbours within one layer only.</summary>
        public int layerId = 0;
        /// <summary>Target vertices per V-cycle cluster.</summary>
        public int clusterSize = 16;
        /// <summary>Pinned vertices, one value per vertex (above 0.5 pinned). Ignored when <see cref="pinWhere"/> is set.</summary>
        public float[] pinMask;
        /// <summary>Pins vertex i at (x, y, z) when it returns true.</summary>
        public Func<float, float, float, int, bool> pinWhere;
    }

    /// <summary>Options of <see cref="TinyNedoMeshBuilder.BuildClothGrid"/>.</summary>
    public sealed class GridOptions
    {
        public double[] origin = { 0, 1.0, 0 };
        /// <summary>"xy": hanging, rows go down from the origin; "xz": lying flat, centred on the origin.</summary>
        public string plane = "xy";
        public ClothOptions cloth = new ClothOptions();
    }

    /// <summary>Options of <see cref="TinyNedoMeshBuilder.BuildTets"/>, with mesh.js's defaults.</summary>
    public sealed class TetOptions
    {
        /// <summary>Density (kg/m³).</summary>
        public double density = 900.0;
        public double poisson = 0.36;
        /// <summary>Young's modulus (Pa), unless <see cref="youngAt"/> is set.</summary>
        public double youngModulus = 5000.0;
        /// <summary>Young's modulus of tet i from its centroid (x, y, z).</summary>
        public Func<double, double, double, int, double> youngAt;
        public int layerId = 10;
        public int clusterSize = 16;
        public float[] pinMask;
        public Func<float, float, float, int, bool> pinWhere;
    }

    /// <summary>
    /// mesh.js in C#: turns a triangle mesh or a tetrahedral mesh into a <see cref="TinyNedoMesh"/>, with the
    /// same arrays in the same order. It computes in doubles and rounds to f32 where mesh.js stores into a
    /// Float32Array, so a mesh built here is bit-identical to the one mesh.js builds from the same input
    /// (the conformance runner checks this on every scene pack).
    /// </summary>
    public static class TinyNedoMeshBuilder
    {
        public sealed class CoarseGraph
        {
            public int numClusters;
            public uint[] clusterId;
            public float[] clusterInvSize;
            public uint[] rowPtr, neighbors;
        }

        /// <summary>buildCoarseGraph: clusters of about <paramref name="targetSize"/> vertices grown breadth-first
        /// from the lowest unassigned vertex, and the cluster graph's adjacency (with self-loops).</summary>
        public static CoarseGraph BuildCoarseGraph(int numVerts, uint[] csrRowPtr, uint[] csrNeighbors, int targetSize = 16)
        {
            const uint None = 0xffffffffu;
            var clusterId = new uint[numVerts];
            for (int i = 0; i < numVerts; i++) clusterId[i] = None;
            var sizes = new List<int>();
            var queue = new int[numVerts];

            for (int seed = 0; seed < numVerts; seed++)
            {
                if (clusterId[seed] != None) continue;
                uint cid = (uint)sizes.Count;
                int qh = 0, qt = 0;
                clusterId[seed] = cid;
                queue[qt++] = seed;
                int sz = 1;
                while (qh < qt && sz < targetSize)
                {
                    int u = queue[qh++];
                    for (uint k = csrRowPtr[u], e = csrRowPtr[u + 1]; k < e && sz < targetSize; k++)
                    {
                        uint nb = csrNeighbors[k];
                        if (clusterId[nb] == None)
                        {
                            clusterId[nb] = cid;
                            queue[qt++] = (int)nb;
                            sz++;
                        }
                    }
                }
                sizes.Add(sz);
            }

            int C = sizes.Count;
            var invSize = new float[C];
            for (int c = 0; c < C; c++) invSize[c] = (float)(1.0 / Math.Max(sizes[c], 1));

            var sets = new HashSet<uint>[C];
            for (int c = 0; c < C; c++) sets[c] = new HashSet<uint> { (uint)c };
            for (int u = 0; u < numVerts; u++)
            {
                uint cu = clusterId[u];
                for (uint k = csrRowPtr[u]; k < csrRowPtr[u + 1]; k++)
                {
                    uint cv = clusterId[csrNeighbors[k]];
                    sets[cu].Add(cv);
                    sets[cv].Add(cu);
                }
            }

            var (rowPtr, nbrs) = SortedCsr(sets);
            return new CoarseGraph { numClusters = C, clusterId = clusterId, clusterInvSize = invSize, rowPtr = rowPtr, neighbors = nbrs };
        }

        /// <summary>buildCsrFromEdges: each vertex's sorted neighbours, itself included.</summary>
        static (uint[] rowPtr, uint[] nbrs) CsrWithSelfLoops(HashSet<uint>[] adj)
        {
            for (int i = 0; i < adj.Length; i++) adj[i].Add((uint)i);
            return SortedCsr(adj);
        }

        static (uint[] rowPtr, uint[] nbrs) SortedCsr(HashSet<uint>[] sets)
        {
            var rowPtr = new uint[sets.Length + 1];
            int total = 0;
            foreach (var s in sets) total += s.Count;
            var nbrs = new uint[total];
            int at = 0;
            for (int i = 0; i < sets.Length; i++)
            {
                rowPtr[i] = (uint)at;
                sets[i].CopyTo(nbrs, at);
                Array.Sort(nbrs, at, sets[i].Count);
                at += sets[i].Count;
            }
            rowPtr[sets.Length] = (uint)at;
            return (rowPtr, nbrs);
        }

        /// <summary>Math.hypot as V8 computes it (normalised by the largest value, Kahan-summed), so lengths
        /// round as they do in mesh.js.</summary>
        static double Hypot(double a, double b, double c)
        {
            a = Math.Abs(a); b = Math.Abs(b); c = Math.Abs(c);
            double max = Math.Max(a, Math.Max(b, c));
            if (double.IsInfinity(max)) return double.PositiveInfinity;
            if (double.IsNaN(a) || double.IsNaN(b) || double.IsNaN(c)) return double.NaN;
            if (max == 0) return 0;
            double sum = 0, comp = 0;
            foreach (double v in new[] { a, b, c })
            {
                double n = v / max;
                double summand = n * n - comp;
                double pre = sum + summand;
                comp = (pre - sum) - summand;
                sum = pre;
            }
            return Math.Sqrt(sum) * max;
        }

        static float PinValue(float[] mask, Func<float, float, float, int, bool> where, float x, float y, float z, int i)
        {
            if (where != null) return where(x, y, z, i) ? 1f : 0f;
            if (mask != null) return i < mask.Length && mask[i] > 0.5f ? 1f : 0f; // past the end: unpinned, as in mesh.js
            return 0f;
        }

        struct EdgeUse { public uint opp, lo, hi; public double area; }

        /// <summary>buildClothFromIndexedMesh: any triangle mesh (flat or curved) as cloth.</summary>
        /// <param name="rawPositions">x, y, z per vertex.</param>
        /// <param name="rawIndices">Three vertex indices per triangle.</param>
        public static TinyNedoMesh BuildCloth(float[] rawPositions, int[] rawIndices, ClothOptions opts = null)
        {
            opts = opts ?? new ClothOptions();
            int N = rawPositions.Length / 3;
            int F = rawIndices.Length / 3;
            float[] P = rawPositions;

            var positions = new float[N * 4];
            var restPos = new float[N * 4];
            var pinned = new float[N];
            var massAcc = new float[N];
            for (int i = 0; i < N; i++)
            {
                float x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2];
                positions[i * 4] = x; positions[i * 4 + 1] = y; positions[i * 4 + 2] = z;
                restPos[i * 4] = x; restPos[i * 4 + 1] = y; restPos[i * 4 + 2] = z; restPos[i * 4 + 3] = opts.layerId;
                pinned[i] = PinValue(opts.pinMask, opts.pinWhere, x, y, z, i);
            }

            var faces = new uint[F * 4];
            var faceDmInv = new float[F * 4];
            var faceArea = new float[F];
            var adj = new HashSet<uint>[N];
            for (int i = 0; i < N; i++) adj[i] = new HashSet<uint>();
            // Edges in the order mesh.js's Map first sees them.
            var edgeIndex = new Dictionary<long, int>();
            var edgeUses = new List<List<EdgeUse>>();
            double edgeLenSum = 0;
            int edgeLenCount = 0;

            for (int fi = 0; fi < F; fi++)
            {
                uint i0 = (uint)rawIndices[fi * 3], i1 = (uint)rawIndices[fi * 3 + 1], i2 = (uint)rawIndices[fi * 3 + 2];
                faces[fi * 4] = i0; faces[fi * 4 + 1] = i1; faces[fi * 4 + 2] = i2; faces[fi * 4 + 3] = 0;

                double ax = (double)P[i1 * 3] - P[i0 * 3], ay = (double)P[i1 * 3 + 1] - P[i0 * 3 + 1], az = (double)P[i1 * 3 + 2] - P[i0 * 3 + 2];
                double bx = (double)P[i2 * 3] - P[i0 * 3], by = (double)P[i2 * 3 + 1] - P[i0 * 3 + 1], bz = (double)P[i2 * 3 + 2] - P[i0 * 3 + 2];

                // Local orthonormal tangent basis: e1 along edge 01, e2 orthogonal in the triangle's plane.
                double l1 = Hypot(ax, ay, az);
                double invL1 = l1 > 1e-9 ? 1.0 / l1 : 0.0;
                double u1x = ax * invL1, u1y = ay * invL1, u1z = az * invL1;
                double proj = bx * u1x + by * u1y + bz * u1z;
                double rx = bx - proj * u1x, ry = by - proj * u1y, rz = bz - proj * u1z;
                double h = Hypot(rx, ry, rz);
                double area = 0.5 * l1 * h;
                faceArea[fi] = (float)area;

                // Dm = [[l1, proj], [0, h]]; Dm^-1 stored as (dm00, dm10, dm01, dm11).
                if (l1 > 1e-8 && h > 1e-8)
                {
                    faceDmInv[fi * 4] = (float)(1.0 / l1);
                    faceDmInv[fi * 4 + 1] = 0f;
                    faceDmInv[fi * 4 + 2] = (float)(-proj / (l1 * h));
                    faceDmInv[fi * 4 + 3] = (float)(1.0 / h);
                }

                double triMass = (opts.density * area) / 3.0;
                massAcc[i0] = (float)(massAcc[i0] + triMass);
                massAcc[i1] = (float)(massAcc[i1] + triMass);
                massAcc[i2] = (float)(massAcc[i2] + triMass);

                // The three edges in mesh.js's order, each with its opposite vertex.
                for (int p = 0; p < 3; p++)
                {
                    uint u = p == 0 ? i0 : p == 1 ? i1 : i2;
                    uint v = p == 0 ? i1 : p == 1 ? i2 : i0;
                    uint opp = p == 0 ? i2 : p == 1 ? i0 : i1;
                    adj[u].Add(v);
                    adj[v].Add(u);
                    uint lo = u < v ? u : v, hi = u < v ? v : u;
                    long key = (long)lo * N + hi;
                    if (!edgeIndex.TryGetValue(key, out int ei))
                    {
                        ei = edgeUses.Count;
                        edgeIndex[key] = ei;
                        edgeUses.Add(new List<EdgeUse>(2));
                        edgeLenSum += Hypot((double)P[hi * 3] - P[lo * 3], (double)P[hi * 3 + 1] - P[lo * 3 + 1], (double)P[hi * 3 + 2] - P[lo * 3 + 2]);
                        edgeLenCount++;
                    }
                    edgeUses[ei].Add(new EdgeUse { opp = opp, area = area, lo = lo, hi = hi });
                }
            }

            double avgMass = 0;
            for (int i = 0; i < N; i++) avgMass += massAcc[i];
            avgMass = Math.Max(avgMass / Math.Max(N, 1), 1e-4);
            for (int i = 0; i < N; i++) positions[i * 4 + 3] = (float)Math.Max(massAcc[i], avgMass * 0.2);

            var edges = new List<uint>(edgeUses.Count * 2);
            var hinges = new List<uint>();
            var hingeW = new List<float>();
            foreach (var list in edgeUses)
            {
                uint lo = list[0].lo, hi = list[0].hi;
                edges.Add(lo); edges.Add(hi);
                if (list.Count == 2)
                {
                    double dx = (double)P[hi * 3] - P[lo * 3], dy = (double)P[hi * 3 + 1] - P[lo * 3 + 1], dz = (double)P[hi * 3 + 2] - P[lo * 3 + 2];
                    double elen2 = dx * dx + dy * dy + dz * dz;
                    double w = opts.kb * (3.0 * elen2) / Math.Max(list[0].area + list[1].area, 1e-8);
                    hinges.Add(list[0].opp); hinges.Add(list[1].opp); hinges.Add(lo); hinges.Add(hi);
                    hingeW.Add((float)w);
                }
            }

            var (csrRowPtr, csrNbrs) = CsrWithSelfLoops(adj);
            double avgEdge = edgeLenCount > 0 ? edgeLenSum / edgeLenCount : 0.04;
            double excl = avgEdge * 2.35;
            var mesh = new TinyNedoMesh
            {
                positions = positions, restPos = restPos, restExclR2 = (float)(excl * excl), pinned = pinned,
                faces = faces, faceDmInv = faceDmInv, faceArea = faceArea,
                hinges = hinges.ToArray(), hingeWeight = hingeW.ToArray(), edges = edges.ToArray(),
            };
            SetGraphs(mesh, N, csrRowPtr, csrNbrs, opts.clusterSize);
            return mesh;
        }

        static void SetGraphs(TinyNedoMesh m, int N, uint[] csrRowPtr, uint[] csrNbrs, int clusterSize)
        {
            var coarse = BuildCoarseGraph(N, csrRowPtr, csrNbrs, clusterSize);
            var super = BuildCoarseGraph(coarse.numClusters, coarse.rowPtr, coarse.neighbors, clusterSize);
            m.csrRowPtr = csrRowPtr; m.csrNeighbors = csrNbrs;
            m.clusterId = coarse.clusterId; m.clusterInvSize = coarse.clusterInvSize;
            m.coarseRowPtr = coarse.rowPtr; m.coarseNeighbors = coarse.neighbors;
            m.superId = super.clusterId; m.superInvSize = super.clusterInvSize;
            m.superRowPtr = super.rowPtr; m.superNeighbors = super.neighbors;
        }

        /// <summary>buildClothGrid: an nx by ny sheet of width by height metres.</summary>
        public static TinyNedoMesh BuildClothGrid(int nx, int ny, double width, double height, GridOptions opts = null)
        {
            opts = opts ?? new GridOptions();
            var o = opts.origin;
            var raw = new float[nx * ny * 3];
            for (int j = 0; j < ny; j++)
            {
                double v = ny > 1 ? (double)j / (ny - 1) : 0;
                for (int i = 0; i < nx; i++)
                {
                    double u = nx > 1 ? (double)i / (nx - 1) : 0;
                    int idx = (j * nx + i) * 3;
                    if (opts.plane == "xz")
                    {
                        raw[idx] = (float)(o[0] + (u - 0.5) * width);
                        raw[idx + 1] = (float)o[1];
                        raw[idx + 2] = (float)(o[2] + (v - 0.5) * height);
                    }
                    else
                    {
                        raw[idx] = (float)(o[0] + (u - 0.5) * width);
                        raw[idx + 1] = (float)(o[1] - v * height);
                        raw[idx + 2] = (float)o[2];
                    }
                }
            }
            var indices = new int[(nx - 1) * (ny - 1) * 6];
            int p = 0;
            for (int j = 0; j < ny - 1; j++)
            {
                for (int i = 0; i < nx - 1; i++)
                {
                    int a = j * nx + i, b = a + 1, c = a + nx, d = c + 1;
                    indices[p++] = a; indices[p++] = c; indices[p++] = b;
                    indices[p++] = b; indices[p++] = c; indices[p++] = d;
                }
            }
            return BuildCloth(raw, indices, opts.cloth);
        }

        /// <summary>buildTetMesh: a tetrahedral mesh as a Neo-Hookean solid; its boundary triangles become
        /// the contact surface.</summary>
        /// <param name="rawPositions">x, y, z per vertex.</param>
        /// <param name="rawTets">Four vertex indices per tetrahedron, either orientation.</param>
        public static TinyNedoMesh BuildTets(float[] rawPositions, int[] rawTets, TetOptions opts = null)
        {
            opts = opts ?? new TetOptions();
            int N = rawPositions.Length / 3;
            int T = rawTets.Length / 4;
            float[] P = rawPositions;
            double nu = opts.poisson;

            var positions = new float[N * 4];
            var restPos = new float[N * 4];
            var pinned = new float[N];
            var massAcc = new float[N];
            for (int i = 0; i < N; i++)
            {
                float x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2];
                positions[i * 4] = x; positions[i * 4 + 1] = y; positions[i * 4 + 2] = z;
                restPos[i * 4] = x; restPos[i * 4 + 1] = y; restPos[i * 4 + 2] = z; restPos[i * 4 + 3] = opts.layerId;
                pinned[i] = PinValue(opts.pinMask, opts.pinWhere, x, y, z, i);
            }

            var tets = new uint[T * 4];
            var tetDmInv = new float[T * 12];
            var tetMat = new float[T * 4];
            var adj = new HashSet<uint>[N];
            for (int i = 0; i < N; i++) adj[i] = new HashSet<uint>();
            // Faces in the order mesh.js's Map first sees them: (sorted key) -> index into faceList.
            var faceIndex = new Dictionary<(uint, uint, uint), int>();
            var faceList = new List<(int count, uint a, uint b, uint c)>();

            for (int ti = 0; ti < T; ti++)
            {
                uint i0 = (uint)rawTets[ti * 4], i1 = (uint)rawTets[ti * 4 + 1], i2 = (uint)rawTets[ti * 4 + 2], i3 = (uint)rawTets[ti * 4 + 3];
                double p0x = P[i0 * 3], p0y = P[i0 * 3 + 1], p0z = P[i0 * 3 + 2];
                double d1x = P[i1 * 3] - p0x, d1y = P[i1 * 3 + 1] - p0y, d1z = P[i1 * 3 + 2] - p0z;
                double d2x = P[i2 * 3] - p0x, d2y = P[i2 * 3 + 1] - p0y, d2z = P[i2 * 3 + 2] - p0z;
                double d3x = P[i3 * 3] - p0x, d3y = P[i3 * 3 + 1] - p0y, d3z = P[i3 * 3 + 2] - p0z;

                double det = d1x * (d2y * d3z - d2z * d3y) - d1y * (d2x * d3z - d2z * d3x) + d1z * (d2x * d3y - d2y * d3x);
                if (det < 0)
                {
                    (i2, i3) = (i3, i2);
                    (d2x, d3x) = (d3x, d2x); (d2y, d3y) = (d3y, d2y); (d2z, d3z) = (d3z, d2z);
                    det = -det;
                }
                tets[ti * 4] = i0; tets[ti * 4 + 1] = i1; tets[ti * 4 + 2] = i2; tets[ti * 4 + 3] = i3;

                double vol = Math.Max(det / 6.0, 1e-10);
                double invDet = 1.0 / Math.Max(det, 1e-12);
                // Dm columns = (d1, d2, d3); rows of Dm^-1, stride 4 per row.
                int b = ti * 12;
                tetDmInv[b + 0] = (float)((d2y * d3z - d2z * d3y) * invDet);
                tetDmInv[b + 1] = (float)((d3x * d2z - d2x * d3z) * invDet);
                tetDmInv[b + 2] = (float)((d2x * d3y - d3x * d2y) * invDet);
                tetDmInv[b + 4] = (float)((d3y * d1z - d1y * d3z) * invDet);
                tetDmInv[b + 5] = (float)((d1x * d3z - d3x * d1z) * invDet);
                tetDmInv[b + 6] = (float)((d3x * d1y - d1x * d3y) * invDet);
                tetDmInv[b + 8] = (float)((d1y * d2z - d2y * d1z) * invDet);
                tetDmInv[b + 9] = (float)((d2x * d1z - d1x * d2z) * invDet);
                tetDmInv[b + 10] = (float)((d1x * d2y - d2x * d1y) * invDet);

                double cx = p0x + 0.25 * (d1x + d2x + d3x);
                double cy = p0y + 0.25 * (d1y + d2y + d3y);
                double cz = p0z + 0.25 * (d1z + d2z + d3z);
                double E = opts.youngAt != null ? opts.youngAt(cx, cy, cz, ti) : opts.youngModulus;
                double mu = E / (2.0 * (1.0 + nu));
                double lam = (E * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
                tetMat[ti * 4] = (float)vol; tetMat[ti * 4 + 1] = (float)mu; tetMat[ti * 4 + 2] = (float)lam;

                double m4 = (opts.density * vol) * 0.25;
                massAcc[i0] = (float)(massAcc[i0] + m4);
                massAcc[i1] = (float)(massAcc[i1] + m4);
                massAcc[i2] = (float)(massAcc[i2] + m4);
                massAcc[i3] = (float)(massAcc[i3] + m4);

                var verts = new[] { i0, i1, i2, i3 };
                for (int a = 0; a < 4; a++)
                    for (int bb = a + 1; bb < 4; bb++) { adj[verts[a]].Add(verts[bb]); adj[verts[bb]].Add(verts[a]); }

                AddFace(i0, i2, i1); AddFace(i0, i1, i3); AddFace(i1, i2, i3); AddFace(i0, i3, i2);
            }

            void AddFace(uint a, uint b, uint c)
            {
                uint s0 = Math.Min(a, Math.Min(b, c)), s2 = Math.Max(a, Math.Max(b, c)), s1 = a + b + c - s0 - s2;
                var key = (s0, s1, s2);
                if (faceIndex.TryGetValue(key, out int at)) faceList[at] = (faceList[at].count + 1, faceList[at].a, faceList[at].b, faceList[at].c);
                else { faceIndex[key] = faceList.Count; faceList.Add((1, a, b, c)); }
            }

            for (int i = 0; i < N; i++) positions[i * 4 + 3] = (float)Math.Max(massAcc[i], 1e-4);

            var bTris = new List<uint>();
            var edgeSet = new HashSet<long>();
            var edges = new List<uint>();
            foreach (var f in faceList)
            {
                if (f.count != 1) continue;
                bTris.Add(f.a); bTris.Add(f.b); bTris.Add(f.c); bTris.Add(0);
                foreach (var (u, v) in new[] { (f.a, f.b), (f.b, f.c), (f.c, f.a) })
                {
                    uint lo = u < v ? u : v, hi = u < v ? v : u;
                    if (edgeSet.Add((long)lo * N + hi)) { edges.Add(lo); edges.Add(hi); }
                }
            }

            int F = bTris.Count / 4;
            var (csrRowPtr, csrNbrs) = CsrWithSelfLoops(adj);
            var mesh = new TinyNedoMesh
            {
                positions = positions, restPos = restPos, restExclR2 = 0.01f, pinned = pinned,
                faces = bTris.ToArray(),
                faceDmInv = new float[F * 4],
                faceArea = new float[F], // 0: a contact and render surface with no membrane energy
                hinges = new uint[0], hingeWeight = new float[0], edges = edges.ToArray(),
                tets = tets, tetDmInv = tetDmInv, tetMat = tetMat,
            };
            SetGraphs(mesh, N, csrRowPtr, csrNbrs, opts.clusterSize);
            return mesh;
        }

        /// <summary>Several cloth meshes as one (conformance/scenes.mjs's mergeClothLayers): arrays concatenated,
        /// indices offset, the cluster graphs rebuilt over the whole. Give the layers different layer ids so
        /// they collide with each other.</summary>
        public static TinyNedoMesh MergeCloth(IReadOnlyList<TinyNedoMesh> layers, int clusterSize = 16)
        {
            int N = 0, nnz = 0;
            foreach (var m in layers) { N += m.NumVerts; nnz += m.csrNeighbors.Length; }
            var csrRowPtr = new uint[N + 1];
            var csrNbrs = new uint[nnz];
            uint vOff = 0, eOff = 0;
            float excl = float.NegativeInfinity;
            foreach (var m in layers)
            {
                int n = m.NumVerts;
                for (int i = 0; i < n; i++) csrRowPtr[vOff + i] = eOff + m.csrRowPtr[i];
                for (int e = 0; e < m.csrNeighbors.Length; e++) csrNbrs[eOff + e] = m.csrNeighbors[e] + vOff;
                vOff += (uint)n; eOff += (uint)m.csrNeighbors.Length;
                excl = Math.Max(excl, m.restExclR2);
            }
            csrRowPtr[N] = eOff;

            var mesh = new TinyNedoMesh
            {
                positions = Cat(layers, m => m.positions),
                restPos = Cat(layers, m => m.restPos),
                restExclR2 = excl,
                pinned = Cat(layers, m => m.pinned),
                faces = CatIndexed(layers, m => m.faces, 4, 3), // the fourth value is a flag, not a vertex
                faceDmInv = Cat(layers, m => m.faceDmInv),
                faceArea = Cat(layers, m => m.faceArea),
                hinges = CatIndexed(layers, m => m.hinges, 4, 4),
                hingeWeight = Cat(layers, m => m.hingeWeight),
                edges = CatIndexed(layers, m => m.edges, 2, 2),
            };
            SetGraphs(mesh, N, csrRowPtr, csrNbrs, clusterSize);
            return mesh;
        }

        static T[] Cat<T>(IReadOnlyList<TinyNedoMesh> layers, Func<TinyNedoMesh, T[]> get)
        {
            int n = 0;
            foreach (var m in layers) n += get(m).Length;
            var outArr = new T[n];
            int off = 0;
            foreach (var m in layers) { var a = get(m); Array.Copy(a, 0, outArr, off, a.Length); off += a.Length; }
            return outArr;
        }

        static uint[] CatIndexed(IReadOnlyList<TinyNedoMesh> layers, Func<TinyNedoMesh, uint[]> get, int stride, int comps)
        {
            var outArr = Cat(layers, get);
            int off = 0;
            uint vOff = 0;
            foreach (var m in layers)
            {
                var a = get(m);
                for (int i = 0; i < a.Length; i += stride)
                    for (int c = 0; c < comps; c++) outArr[off + i + c] += vOff;
                off += a.Length;
                vOff += (uint)m.NumVerts;
            }
            return outArr;
        }
    }
}
