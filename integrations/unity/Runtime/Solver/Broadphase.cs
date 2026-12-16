using System;
using System.Collections.Generic;
using UnityEngine;

namespace TinyNedo
{
    /// <summary>
    /// The self-contact broadphase's buffers and step stages: a port of broadphase.js, which explains the
    /// sizes. The kernels are in TinyNedoPhysics.compute (section 4) and TinyNedoBroadphase.compute.
    /// </summary>
    public sealed class Broadphase : IDisposable
    {
        const int StateWords = 16;
        const int S_HLIM = 2, S_MAX_TOTAL = 4, S_OVERFLOWS = 5, S_BROADPHASES = 6, S_MAX_H = 7, S_H_CAPPED = 8;
        const double HLimitFactor = 4;
        public const int ScanBlock = 1024;
        const int MinPairs = 65536;
        public const int DefaultPairsPerElement = 16;

        sealed class PairType
        {
            public GraphicsBuffer table, cells, elems, rank, q;
        }

        readonly TinyNedoShaders shaders;
        readonly int verts, faces, edges;
        readonly uint[] faceIdx, edgeIdx;
        readonly float[] restPos;
        readonly double pairsPerElement;
        readonly int minPairs;
        readonly long maxPairs;
        readonly List<GraphicsBuffer> buffers = new List<GraphicsBuffer>();

        public readonly int TableSize;
        public readonly int StateOffset;
        /// <summary>Incremented whenever a buffer the step binds is replaced (EnsureEE): rebind then.</summary>
        public int Version { get; private set; }
        public int VtCapacity { get; private set; }
        public int EeCapacity { get; private set; }
        public GraphicsBuffer VtPairs { get; private set; }
        public GraphicsBuffer EePairs { get; private set; }
        public readonly GraphicsBuffer PairCounts;
        public readonly GraphicsBuffer Snapshot;
        public readonly GraphicsBuffer Graph;
        /// <summary>Dispatch arguments of the pair passes: VT (offset 0), EE (16), the solver's fused
        /// gradient pass grad_all (32) and its fused truncation pass dat_truncate_all (48).</summary>
        public readonly GraphicsBuffer Indirect;
        /// <summary>The rebuild's dispatch arguments (bpCheck): VT at 0, 16, 32; EE at 48, 64, 80.</summary>
        public readonly GraphicsBuffer RebuildArgs;
        readonly GraphicsBuffer placeholder, blockSums, scanTable, scanVtQ, scanEeQ, checkUniform;
        readonly PairType vt;
        PairType ee;
        (GraphicsBuffer sim, GraphicsBuffer faces, GraphicsBuffer edges, GraphicsBuffer candidate)? solverBuffers;

        public Dictionary<string, GpuStage> Stages { get; private set; }

        public Broadphase(TinyNedoShaders shaders, TinyNedoMesh mesh, float[] restPos, int? pairsPerElement = null)
        {
            this.shaders = shaders;
            verts = mesh.NumVerts;
            faces = mesh.NumFaces;
            edges = mesh.NumEdges;
            faceIdx = mesh.faces;
            edgeIdx = mesh.edges;
            this.restPos = restPos;
            this.pairsPerElement = pairsPerElement ?? DefaultPairsPerElement;
            minPairs = pairsPerElement == null ? MinPairs : 1;
            maxPairs = Math.Min(SystemInfo.maxGraphicsBufferSize / 8, int.MaxValue);
            TableSize = NextPow2(Math.Max(1024, Math.Max(faces, edges)));
            StateOffset = 2 * TableSize;

            vt = MakePairType(faceIdx, 4, 3, faces, verts);
            VtCapacity = InitialCapacity(verts);
            VtPairs = Mk(VtCapacity, 8);
            placeholder = Mk(4, 4);
            PairCounts = Mk(4, 4);
            Snapshot = Mk(verts, 16);
            // Both parts of the fine graph in one binding, as in broadphase.js.
            var graph = new uint[mesh.csrRowPtr.Length + mesh.csrNeighbors.Length];
            Array.Copy(mesh.csrRowPtr, graph, mesh.csrRowPtr.Length);
            Array.Copy(mesh.csrNeighbors, 0, graph, mesh.csrRowPtr.Length, mesh.csrNeighbors.Length);
            Graph = Mk(graph.Length, 4);
            Graph.SetData(graph);
            Indirect = Mk(16, 4, GraphicsBuffer.Target.IndirectArguments);
            RebuildArgs = Mk(24, 4, GraphicsBuffer.Target.IndirectArguments);
            blockSums = Mk((Math.Max(TableSize, Math.Max(verts, edges)) + ScanBlock - 1) / ScanBlock, 4);
            scanTable = Uniform(new uint[] { (uint)TableSize, (uint)TableSize, 0, 0 });
            scanVtQ = Uniform(new uint[] { (uint)verts, 0, (uint)verts, 0 });
            scanEeQ = Uniform(new uint[] { (uint)edges, 0, (uint)edges, 0 });
            checkUniform = Uniform(CheckWords());
        }

        static int NextPow2(int n)
        {
            int p = 1;
            while (p < Math.Max(n, 1)) p <<= 1;
            return p;
        }

        int InitialCapacity(int n) => (int)Math.Min(maxPairs, Math.Max(minPairs, Math.Ceiling(pairsPerElement * n)));

        GraphicsBuffer Mk(int count, int stride, GraphicsBuffer.Target target = GraphicsBuffer.Target.Structured)
        {
            var b = Gpu.Make(count, stride, target);
            buffers.Add(b);
            return b;
        }

        GraphicsBuffer Uniform(uint[] words)
        {
            var b = Mk(1, words.Length * 4);
            b.SetData(words);
            return b;
        }

        uint gradBase;

        /// <summary>grad_all's workgroups before its contact ones (the vertex and elastic passes'), which
        /// build_indirect adds to the contact workgroups for grad_all's dispatch arguments.</summary>
        public void SetGradBase(int workgroups)
        {
            gradBase = (uint)workgroups;
            checkUniform.SetData(CheckWords());
        }

        uint[] CheckWords() => new uint[]
        {
            (uint)VtCapacity, (uint)EeCapacity, (uint)verts, (uint)edges, (uint)StateOffset, ee != null ? 1u : 0u, gradBase, 0,
        };

        /// <summary>Largest per-axis half-extent of the elements' boxes in the rest pose (in doubles, as in JS).</summary>
        double RestHalfExtent(uint[] idx, int stride, int corners, int count)
        {
            double h = 0;
            for (int e = 0; e < count; e++)
            {
                for (int k = 0; k < 3; k++)
                {
                    double lo = double.PositiveInfinity, hi = double.NegativeInfinity;
                    for (int c = 0; c < corners; c++)
                    {
                        double x = restPos[idx[e * stride + c] * 4 + k];
                        if (x < lo) lo = x;
                        if (x > hi) hi = x;
                    }
                    h = Math.Max(h, 0.5 * (hi - lo));
                }
            }
            return h;
        }

        PairType MakePairType(uint[] idx, int stride, int corners, int elements, int queries)
        {
            double restH = elements > 0 ? RestHalfExtent(idx, stride, corners, elements) : 0;
            float hlim = restH > 0 && !double.IsInfinity(restH) && !double.IsNaN(restH)
                ? (float)(HLimitFactor * restH) : float.PositiveInfinity;
            var table = Mk(StateOffset + StateWords, 4);
            var words = new uint[StateOffset + StateWords];
            words[StateOffset + S_HLIM] = (uint)BitConverter.SingleToInt32Bits(hlim);
            table.SetData(words);
            int n = Math.Max(elements, 1);
            return new PairType
            {
                table = table, cells = Mk(n * 2, 16), elems = Mk(n * 2, 16), rank = Mk(n, 8), q = Mk(Math.Max(queries, 1) * 2, 4),
            };
        }

        public bool HasEE => ee != null;

        /// <summary>Makes the EE structures if they do not exist yet; true when it made them (rebind then).</summary>
        public bool EnsureEE()
        {
            if (ee != null || edges == 0) return false;
            ee = MakePairType(edgeIdx, 2, 2, edges, edges);
            EeCapacity = InitialCapacity(edges);
            EePairs = Mk(EeCapacity, 8);
            Changed();
            return true;
        }

        void Changed()
        {
            checkUniform.SetData(CheckWords());
            if (solverBuffers.HasValue) Bind(solverBuffers.Value.sim, solverBuffers.Value.faces, solverBuffers.Value.edges, solverBuffers.Value.candidate);
            Version++;
        }

        /// <summary>SimParams fields that describe the broadphase.</summary>
        public (uint maxVtPairs, uint maxEePairs, uint hashTableMask) SimFields() => ((uint)VtCapacity, (uint)EeCapacity, (uint)(TableSize - 1));

        /// <summary>The stages, from the solver's buffers. The EE stages exist once EnsureEE has run.</summary>
        public void Bind(GraphicsBuffer sim, GraphicsBuffer facesBuf, GraphicsBuffer edgesBuf, GraphicsBuffer candidate)
        {
            solverBuffers = (sim, facesBuf, edgesBuf, candidate);
            var p = shaders.physics;
            var s = shaders.broadphase;
            var t = vt;
            var st = new Dictionary<string, GpuStage>
            {
                ["bpClear"] = new GpuStage(p, "bp_clear_vt", ("sim_buf", sim), ("candidate", candidate), ("snapshot", Snapshot),
                    ("bp_table", t.table), ("pair_counts", PairCounts)),
                ["bpExtent"] = new GpuStage(p, "bp_extent_faces", ("sim_buf", sim), ("faces", facesBuf), ("candidate", candidate),
                    ("bp_table", t.table), ("bp_elems", t.elems)),
                ["bpCount"] = new GpuStage(p, "bp_count_faces", ("sim_buf", sim), ("bp_table", t.table), ("bp_elems", t.elems), ("bp_rank", t.rank)),
                ["bpScan"] = Scan("scan_blocks", scanTable, t.table),
                ["bpScanAdd"] = Scan("scan_add", scanTable, t.table),
                ["bpScatter"] = new GpuStage(p, "bp_scatter_faces", ("sim_buf", sim), ("bp_table", t.table), ("bp_cells", t.cells),
                    ("bp_elems", t.elems), ("bp_rank", t.rank)),
                ["bpQuery"] = VtQuery("bp_query_vt", sim, facesBuf),
                ["bpCheck"] = Check("bp_check", RebuildArgs),
                ["bpRebuildScan"] = Scan("scan_blocks", scanVtQ, t.q),
                ["bpRebuildScanAdd"] = Scan("scan_add", scanVtQ, t.q),
                ["bpRebuild"] = VtQuery("bp_rebuild_vt", sim, facesBuf),
                ["buildIndirect"] = Check("build_indirect", Indirect),
            };
            if (ee != null)
            {
                var e = ee;
                st["bpClearEE"] = new GpuStage(p, "bp_clear_ee", ("sim_buf", sim), ("bp_table", e.table), ("pair_counts", PairCounts));
                st["bpExtentEE"] = new GpuStage(p, "bp_extent_edges", ("sim_buf", sim), ("edges", edgesBuf), ("candidate", candidate),
                    ("bp_table", e.table), ("bp_elems", e.elems));
                st["bpCountEE"] = new GpuStage(p, "bp_count_edges", ("sim_buf", sim), ("bp_table", e.table), ("bp_elems", e.elems), ("bp_rank", e.rank));
                st["bpScanEE"] = Scan("scan_blocks", scanTable, e.table);
                st["bpScanAddEE"] = Scan("scan_add", scanTable, e.table);
                st["bpScatterEE"] = new GpuStage(p, "bp_scatter_edges", ("sim_buf", sim), ("bp_table", e.table), ("bp_cells", e.cells),
                    ("bp_elems", e.elems), ("bp_rank", e.rank));
                st["bpQueryEE"] = EeQuery("bp_query_ee", sim, edgesBuf);
                st["bpRebuildScanEE"] = Scan("scan_blocks", scanEeQ, e.q);
                st["bpRebuildScanAddEE"] = Scan("scan_add", scanEeQ, e.q);
                st["bpRebuildEE"] = EeQuery("bp_rebuild_ee", sim, edgesBuf);
            }
            Stages = st;

            GpuStage Scan(string kernel, GraphicsBuffer uniform, GraphicsBuffer data) =>
                new GpuStage(s, kernel, ("sp_buf", uniform), ("data", data), ("block_sums", blockSums));
            GpuStage Check(string kernel, GraphicsBuffer args) =>
                new GpuStage(s, kernel, ("cp_buf", checkUniform), ("pair_counts", PairCounts), ("vt_table", vt.table),
                    ("ee_table", ee != null ? ee.table : placeholder), ("args", args));
            GpuStage VtQuery(string kernel, GraphicsBuffer simB, GraphicsBuffer f) =>
                new GpuStage(p, kernel, ("sim_buf", simB), ("faces", f), ("graph", Graph), ("snapshot", Snapshot),
                    ("bp_table", vt.table), ("bp_cells", vt.cells), ("vt_pairs", VtPairs), ("pair_counts", PairCounts), ("bp_q", vt.q));
            GpuStage EeQuery(string kernel, GraphicsBuffer simB, GraphicsBuffer ed) =>
                new GpuStage(p, kernel, ("sim_buf", simB), ("edges", ed), ("graph", Graph), ("snapshot", Snapshot),
                    ("bp_table", ee.table), ("bp_cells", ee.cells), ("pair_counts", PairCounts), ("ee_pairs", EePairs), ("bp_q", ee.q));
        }

        /// <summary>Broadphase statistics so far (readStats in broadphase.js); waits for the GPU.</summary>
        public string ReadStats()
        {
            string One(PairType pt, int capacity)
            {
                if (pt == null) return "none";
                var u = new uint[StateWords];
                pt.table.GetData(u, 0, StateOffset, StateWords);
                return $"capacity {capacity}, max total {u[S_MAX_TOTAL]}, overflows {u[S_OVERFLOWS]}, broadphases {u[S_BROADPHASES]}, " +
                       $"max half-extent {BitConverter.Int32BitsToSingle((int)u[S_MAX_H])}, over limit {u[S_H_CAPPED]}";
            }
            return $"VT: {One(vt, VtCapacity)}; EE: {One(ee, EeCapacity)}";
        }

        public void Dispose()
        {
            foreach (var b in buffers) b.Dispose();
            buffers.Clear();
        }
    }
}
