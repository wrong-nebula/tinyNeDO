using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

namespace TinyNedo
{
    /// <summary>
    /// The compute dispatch order of one solver step: a port of step_sequence.js (encodeSubsteps), which
    /// documents it, with the network section of EncodeNetwork. One substep:
    ///   prepare, broadphase, DAT on the predicted step,
    ///   iterations x (broadphase every broadphaseEvery iterations; vertex, elastic and tet gradients;
    ///   VT and EE contact; resolve; the Tiny-NeDO V-cycle; DAT on the update; commit step scale),
    ///   finish.
    /// Passes that give the same bits together are fused, to save Unity's per-dispatch cost: the vertex,
    /// elastic and contact gradients (gradAll), VT and EE truncation (datTruncate), resolve into the
    /// network's reduce and the scale commit into datApply.
    /// </summary>
    public static class StepSequence
    {
        const uint GradArgs = 32;
        const uint DatArgs = 48;
        static readonly uint[] VtRebuildArgs = { 0, 16, 32 };
        static readonly uint[] EeRebuildArgs = { 48, 64, 80 };

        public struct Plan
        {
            public int verts, faces, hinges, edges, tets, clusters, supers, substeps, iterations, broadphaseEvery, buckets;
            public bool enableEE;
            public GraphicsBuffer indirect, rebuildArgs;
        }

        /// <summary>
        /// The network section of an iteration: step_sequence.js's nedoReduce .. nedoFinish, with the passes
        /// TinyNedoNet.compute folds into their neighbours left out (nedoRestrict, superClear, superRestrict,
        /// superProlong, nedoProlong) and the pool split out of nedoUpdate (nedoPool). nedoReduce also
        /// resolves the gradient (gradResolve). TinyNedoNet.compute's channel-parallel kernels take 16
        /// vertices (encode, update) or 4 clusters (coarse, super) per workgroup. supers is 0 without the
        /// v3 super level.
        /// </summary>
        public static void EncodeNetwork(CommandBuffer cmd, IReadOnlyDictionary<string, GpuStage> stages, int verts, int clusters, int supers)
        {
            int wgV = (verts + 63) / 64, wgV16 = (verts + 15) / 16;
            int wgC4 = (clusters + 3) / 4, wgS4 = (supers + 3) / 4;
            stages["nedoReduce"].Dispatch(cmd, wgV);
            stages["nedoEncode"].Dispatch(cmd, wgV16);
            stages["nedoCoarse1"].Dispatch(cmd, wgC4);
            if (wgS4 > 0)
            {
                stages["superHop1"].Dispatch(cmd, wgS4);
                stages["superHop2"].Dispatch(cmd, wgS4);
            }
            stages["nedoCoarse2"].Dispatch(cmd, wgC4);
            stages["nedoUpdate"].Dispatch(cmd, wgV16);
            stages["nedoPool"].Dispatch(cmd, wgV);
            stages["nedoFinish"].Dispatch(cmd, wgV);
        }

        public static void EncodeSubsteps(CommandBuffer cmd, IReadOnlyDictionary<string, GpuStage> stages, Plan plan)
        {
            if (plan.indirect == null || plan.rebuildArgs == null) throw new ArgumentException("EncodeSubsteps: the indirect buffers are missing");

            GpuStage Stage(string name)
            {
                if (!stages.TryGetValue(name, out var s) || s == null) throw new ArgumentException($"EncodeSubsteps: stage \"{name}\" is missing");
                return s;
            }
            void Run(string name, int workgroups) { if (workgroups > 0) Stage(name).Dispatch(cmd, workgroups); }
            void RunIndirect(string name, uint offset, GraphicsBuffer buffer) => Stage(name).DispatchIndirect(cmd, buffer, offset);

            int Wg(int n) => (n + 63) / 64;
            int wgV = Wg(plan.verts);
            int wgB = Wg(plan.buckets);
            int scanB = (plan.buckets + Broadphase.ScanBlock - 1) / Broadphase.ScanBlock;

            void Build(string sfx, int n, int queries)
            {
                Run("bpExtent" + sfx, Wg(n));
                Run("bpCount" + sfx, Wg(n));
                Run("bpScan" + sfx, scanB);
                Run("bpScanAdd" + sfx, scanB);
                Run("bpScatter" + sfx, Wg(n));
                Run("bpQuery" + sfx, Wg(queries));
            }
            void Rebuild(string sfx, uint[] args)
            {
                RunIndirect("bpRebuildScan" + sfx, args[0], plan.rebuildArgs);
                RunIndirect("bpRebuildScanAdd" + sfx, args[1], plan.rebuildArgs);
                RunIndirect("bpRebuild" + sfx, args[2], plan.rebuildArgs);
            }
            void BroadphasePass()
            {
                Run("bpClear", Math.Max(wgB, wgV));
                if (plan.faces > 0) Build("", plan.faces, plan.verts);
                if (plan.enableEE)
                {
                    Run("bpClearEE", wgB);
                    Build("EE", plan.edges, plan.edges);
                }
                Run("bpCheck", 1);
                if (plan.faces > 0) Rebuild("", VtRebuildArgs);
                if (plan.enableEE) Rebuild("EE", EeRebuildArgs);
                Run("buildIndirect", 1);
            }

            for (int s = 0; s < plan.substeps; s++)
            {
                Run("prepare", wgV);
                BroadphasePass();
                Run("datInit", wgV);
                RunIndirect("datTruncate", DatArgs, plan.indirect);
                Run("datApplyPred", wgV);

                for (int it = 0; it < plan.iterations; it++)
                {
                    if (plan.broadphaseEvery > 0 && it % plan.broadphaseEvery == 0) BroadphasePass();
                    RunIndirect("gradAll", GradArgs, plan.indirect);
                    if (plan.tets > 0) Run("tetElastic", Wg(plan.tets));

                    EncodeNetwork(cmd, stages, plan.verts, plan.clusters, plan.supers);

                    Run("datInit", wgV);
                    RunIndirect("datTruncate", DatArgs, plan.indirect);
                    Run("datApply", wgV);
                }
                Run("finishStep", wgV);
            }
        }
    }
}
