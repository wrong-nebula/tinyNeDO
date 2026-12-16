using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

namespace TinyNedo
{
    /// <summary>
    /// The tinyNeDO solver on Unity compute shaders: a port of TinyNedoWebGPUSolver (engine.js) with the
    /// same buffers and the same dispatch order (StepSequence), so the conformance suite holds it to the
    /// web engine's goldens. FP32 network only (the web engine's f32 path); the network's passes are
    /// laid out for speed as TinyNedoNet.compute describes.
    /// </summary>
    public sealed class TinyNedoSolver : IDisposable
    {
        public const int ExpectedV3Weights = 13384;
        public const int ExpectedV2Weights = 11272;
        public const int MaxCapsules = 32;
        const int CapsuleStride = 16 + MaxCapsules * 48; // 1552 B

        public readonly int NumVerts, NumFaces, NumHinges, NumEdges, NumTets, NumClusters, NumSupers, ReduceParts;
        public readonly bool IsV3;
        public int ActiveCapsules { get; private set; }
        public bool HasPinTargets { get; private set; }
        public readonly Broadphase Broadphase;

        readonly float restExclR2;
        readonly List<GraphicsBuffer> owned = new List<GraphicsBuffer>();
        readonly Dictionary<string, GpuStage> stages = new Dictionary<string, GpuStage>();
        readonly TinyNedoShaders shaders;
        int bpVersion = -1;
        CommandBuffer stepCmd;
        (int substeps, int iterations, bool ee, int bp) stepShape;

        // Buffers the conformance runner and the renderer reach (engine.js exposes the same ones).
        public readonly GraphicsBuffer SimUniform, DatUniform, CapSet, PinTargets;
        public readonly GraphicsBuffer PosCurr, VelCurr, Inertial, Candidate, Grad, GradAcc, RawGrad, LastGrad, LastUpdate, LogScale, UpdateOut;
        readonly GraphicsBuffer facesBuf, edgesBuf, fracBuf, restPosBuf, dmBuf, areaBuf, hingesBuf, hingeWBuf;

        public TinyNedoSolver(TinyNedoMesh mesh, float[] weights, TinyNedoShaders shaders, int? pairsPerElement = null)
        {
            shaders.Check();
            this.shaders = shaders;
            if (weights.Length != ExpectedV3Weights && weights.Length != ExpectedV2Weights)
                throw new ArgumentException($"TinyNedoSolver: expected {ExpectedV3Weights} (v3) or {ExpectedV2Weights} (v2) weights, got {weights.Length}");
            IsV3 = weights.Length == ExpectedV3Weights && mesh.HasSupers;
            int S2 = IsV3 ? mesh.superInvSize.Length : 0;
            NumSupers = S2;

            int N = mesh.NumVerts, F = mesh.NumFaces, H = mesh.NumHinges, E = mesh.NumEdges, T = mesh.NumTets, C = mesh.NumClusters;
            NumVerts = N; NumFaces = F; NumHinges = H; NumEdges = E; NumTets = T; NumClusters = C;
            ReduceParts = (N + 63) / 64;
            restExclR2 = mesh.restExclR2;

            float[] restPos = mesh.restPos ?? mesh.positions;
            var velInit = new float[N * 4];
            for (int i = 0; i < N; i++) velInit[i * 4 + 3] = mesh.pinned[i];
            float initLogS = (float)Math.Log(1e-4);

            SimUniform = Own(Gpu.Make(1, 256));
            var tetUniform = Own(Gpu.Make(new uint[] { (uint)T, 0, 0, 0 }, 16));
            // The fourth word (the WGSL's _pad0) is the super-cluster count: TinyNedoNet.compute folds the
            // v3 level's clear, restrict and prolong passes into its neighbours and skips them when it is 0.
            var nedoUniform = Own(Gpu.Make(new uint[] { (uint)N, (uint)ReduceParts, (uint)C, (uint)S2 }, 16));
            DatUniform = Own(Gpu.Make(1, 128));
            CapSet = Own(Gpu.Make(1, CapsuleStride));
            PinTargets = Own(Gpu.Make(N, 16));

            var weightsBuf = Own(Gpu.Make(weights, 4));
            facesBuf = Own(Gpu.Make(F > 0 ? mesh.faces : new uint[4], 16));
            dmBuf = Own(Gpu.Make(F > 0 ? mesh.faceDmInv : new float[4], 16));
            areaBuf = Own(Gpu.Make(F > 0 ? mesh.faceArea : new float[4], 4));
            hingesBuf = Own(Gpu.Make(H > 0 ? mesh.hinges : new uint[4], 16));
            hingeWBuf = Own(Gpu.Make(H > 0 ? mesh.hingeWeight : new float[4], 4));
            edgesBuf = Own(Gpu.Make(E > 0 ? mesh.edges : new uint[4], 8));
            restPosBuf = Own(Gpu.Make(restPos, 16));
            var tetsBuf = Own(Gpu.Make(T > 0 ? mesh.tets : new uint[4], 16));
            var tetDmBuf = Own(Gpu.Make(T > 0 ? mesh.tetDmInv : new float[12], 16));
            var tetMatBuf = Own(Gpu.Make(T > 0 ? mesh.tetMat : new float[4], 16));
            var csrRowBuf = Own(Gpu.Make(mesh.csrRowPtr, 4));
            var csrNbrBuf = Own(Gpu.Make(mesh.csrNeighbors, 4));
            var clusterIdBuf = Own(Gpu.Make(mesh.clusterId, 4));
            var clusterInvBuf = Own(Gpu.Make(mesh.clusterInvSize, 4));
            var coarseRowBuf = Own(Gpu.Make(mesh.coarseRowPtr, 4));
            var coarseNbrBuf = Own(Gpu.Make(mesh.coarseNeighbors, 4));

            PosCurr = Own(Gpu.Make(mesh.positions, 16));
            VelCurr = Own(Gpu.Make(velInit, 16));
            Inertial = Own(Gpu.Make(mesh.positions, 16));
            Candidate = Own(Gpu.Make(mesh.positions, 16));
            Grad = Own(Gpu.Make(N, 16));
            // Order-independent scatter sum: 64-bit fixed point per component (TinyNedoPhysics.compute).
            GradAcc = Own(Gpu.Make(N * 8, 4));
            RawGrad = Own(Gpu.Make(N, 16));
            LastGrad = Own(Gpu.Make(N, 16));
            LastUpdate = Own(Gpu.Make(N, 16));
            LogScale = Own(Gpu.Make(new[] { initLogS, initLogS, initLogS, 0f, initLogS, initLogS, initLogS, 0f }, 16));
            UpdateOut = Own(Gpu.Make(N, 16));

            var reduceStats = Own(Gpu.Make(ReduceParts, 16));
            // The super level's buffers exist (at least one element) even without it: the kernels declare them.
            int S1 = Math.Max(S2, 1);
            var superId = Own(Gpu.Make(IsV3 ? mesh.superId : new uint[1], 4));
            var superInv = Own(Gpu.Make(IsV3 ? mesh.superInvSize : new float[1], 4));
            var superRow = Own(Gpu.Make(IsV3 ? mesh.superRowPtr : new uint[2], 4));
            var superNbr = Own(Gpu.Make(IsV3 && mesh.superNeighbors.Length > 0 ? mesh.superNeighbors : new uint[1], 4));
            var superAcc = Own(Gpu.Make(S1 * 32, 4));
            var superH = Own(Gpu.Make(S1 * 32, 4));
            var superOut = Own(Gpu.Make(S1 * 32, 4));
            var h0 = Own(Gpu.Make(N * 32, 4));
            var v = Own(Gpu.Make(N * 32, 4));
            var dir = Own(Gpu.Make(N, 16));
            var poolAcc = Own(Gpu.Make(32, 4));
            var coarseAcc = Own(Gpu.Make(C * 32, 4));
            var coarseH = Own(Gpu.Make(C * 32, 4));
            var coarseOut = Own(Gpu.Make(C * 32, 4));
            fracBuf = Own(Gpu.Make(N, 4));

            Broadphase = new Broadphase(shaders, mesh, restPos, pairsPerElement);
            Broadphase.Bind(SimUniform, facesBuf, edgesBuf, Candidate);
            Broadphase.SetGradBase(Gpu.Groups(N) + (F > 0 || H > 0 ? Gpu.Groups(Math.Max(F, H)) : 0));

            var ph = shaders.physics; var nt = shaders.net; var dt = shaders.dat;
            Add("prepare", new GpuStage(ph, "prepare_step", ("sim_buf", SimUniform), ("pos_curr", PosCurr), ("vel_curr", VelCurr),
                ("inertial", Inertial), ("candidate", Candidate), ("pred_disp", UpdateOut), ("cap_set_buf", CapSet), ("pin_targets", PinTargets)));
            Add("vertexGrad", new GpuStage(ph, "vertex_grad_sdf", ("sim_buf", SimUniform), ("rest_pos", restPosBuf), ("pos_curr", PosCurr),
                ("vel_curr", VelCurr), ("inertial", Inertial), ("candidate", Candidate), ("grad_u32", Grad), ("grad_acc", GradAcc),
                ("cap_set_buf", CapSet)));
            Add("elasticGrad", new GpuStage(ph, "cloth_elastic_grad", ("sim_buf", SimUniform), ("faces", facesBuf), ("face_dm_area", dmBuf),
                ("face_area", areaBuf), ("hinges", hingesBuf), ("hinge_weight", hingeWBuf), ("vel_curr", VelCurr), ("candidate", Candidate),
                ("grad_acc", GradAcc)));
            Add("tetElastic", new GpuStage(shaders.tet, "tet_elastic_grad", ("tp_buf", tetUniform), ("tets", tetsBuf), ("tet_dm_inv", tetDmBuf),
                ("tet_mat", tetMatBuf), ("candidate", Candidate), ("grad_acc", GradAcc)));
            Add("gradResolve", new GpuStage(ph, "grad_resolve", ("sim_buf", SimUniform), ("grad_u32", Grad), ("grad_acc", GradAcc)));

            Add("nedoReduce", new GpuStage(nt, "nedo_reduce", ("u_nedo_buf", nedoUniform), ("grad_in", Grad), ("grad_acc", GradAcc), ("raw_grad", RawGrad),
                ("reduce_stats", reduceStats), ("pool_acc", poolAcc), ("coarse_acc", coarseAcc), ("super_acc", superAcc)));
            Add("nedoEncode", new GpuStage(nt, "nedo_encode", ("u_nedo_buf", nedoUniform), ("weights", weightsBuf), ("raw_grad", RawGrad),
                ("last_grad", LastGrad), ("last_update", LastUpdate), ("log_scale", LogScale), ("reduce_stats", reduceStats),
                ("h0_buf", h0), ("v_buf", v), ("cluster_id", clusterIdBuf), ("coarse_acc", coarseAcc)));
            Add("nedoCoarse1", new GpuStage(nt, "nedo_coarse1", ("u_nedo_buf", nedoUniform), ("weights", weightsBuf),
                ("cluster_inv_size", clusterInvBuf), ("coarse_row_ptr", coarseRowBuf), ("coarse_neighbors", coarseNbrBuf),
                ("coarse_acc", coarseAcc), ("coarse_h", coarseH), ("super_id", superId), ("super_acc", superAcc)));
            Add("superHop1", new GpuStage(nt, "super_hop1", ("u_nedo_buf", nedoUniform), ("weights", weightsBuf),
                ("super_inv_size", superInv), ("super_row_ptr", superRow), ("super_neighbors", superNbr), ("super_acc", superAcc),
                ("super_h", superH)));
            Add("superHop2", new GpuStage(nt, "super_hop2", ("u_nedo_buf", nedoUniform), ("weights", weightsBuf),
                ("super_row_ptr", superRow), ("super_neighbors", superNbr), ("super_h", superH), ("super_out", superOut)));
            Add("nedoCoarse2", new GpuStage(nt, "nedo_coarse2", ("u_nedo_buf", nedoUniform), ("weights", weightsBuf),
                ("coarse_row_ptr", coarseRowBuf), ("coarse_neighbors", coarseNbrBuf), ("coarse_h", coarseH), ("coarse_out", coarseOut),
                ("super_id", superId), ("super_out", superOut)));
            Add("nedoUpdate", new GpuStage(nt, "nedo_update", ("u_nedo_buf", nedoUniform), ("weights", weightsBuf), ("csr_row_ptr", csrRowBuf),
                ("csr_neighbors", csrNbrBuf), ("h0_buf", h0), ("v_buf", v), ("dir_buf", dir), ("pool_acc", poolAcc),
                ("cluster_id", clusterIdBuf), ("coarse_out", coarseOut)));
            Add("nedoPool", new GpuStage(nt, "nedo_pool", ("u_nedo_buf", nedoUniform), ("h0_buf", h0), ("pool_acc", poolAcc)));
            Add("nedoFinish", new GpuStage(nt, "nedo_finish", ("u_nedo_buf", nedoUniform), ("weights", weightsBuf), ("raw_grad", RawGrad),
                ("log_scale", LogScale), ("update_out", UpdateOut), ("dir_buf", dir), ("pool_acc", poolAcc)));

            Add("datInit", new GpuStage(dt, "dat_init", ("dat_buf", DatUniform), ("cap_set_buf", CapSet), ("pos_curr", PosCurr),
                ("candidate", Candidate), ("update_in", UpdateOut), ("frac_u32", fracBuf), ("snapshot", Broadphase.Snapshot)));
            Add("datApplyPred", new GpuStage(dt, "dat_apply_pred", ("dat_buf", DatUniform), ("candidate", Candidate), ("update_in", UpdateOut),
                ("frac_u32", fracBuf), ("snapshot", Broadphase.Snapshot)));
            Add("datApply", new GpuStage(dt, "dat_apply_and_accept", ("dat_buf", DatUniform), ("candidate", Candidate), ("update_in", UpdateOut),
                ("raw_grad", RawGrad), ("last_grad", LastGrad), ("last_update", LastUpdate), ("frac_u32", fracBuf),
                ("snapshot", Broadphase.Snapshot), ("log_scale", LogScale)));
            Add("finishStep", new GpuStage(dt, "finish_step", ("dat_buf", DatUniform), ("pos_curr", PosCurr), ("vel_curr", VelCurr),
                ("candidate", Candidate)));

            BindPairPasses();
        }

        GraphicsBuffer Own(GraphicsBuffer b)
        {
            owned.Add(b);
            return b;
        }

        void Add(string name, GpuStage stage) => stages[name] = stage;

        /// <summary>The stages that read the contact pairs; the broadphase replaces its pair buffers in EnsureEE.</summary>
        void BindPairPasses()
        {
            var bp = Broadphase;
            var ph = shaders.physics; var dt = shaders.dat;
            Add("vtContactGrad", new GpuStage(ph, "cloth_vt_contact_grad", ("sim_buf", SimUniform), ("faces", facesBuf), ("pos_curr", PosCurr),
                ("candidate", Candidate), ("grad_acc", GradAcc), ("vt_pairs_in", bp.VtPairs), ("pair_counts_in", bp.PairCounts)));
            var datVt = new GpuStage(dt, "dat_vt_truncate", ("dat_buf", DatUniform), ("faces", facesBuf), ("vt_pairs", bp.VtPairs),
                ("pair_counts", bp.PairCounts), ("candidate", Candidate), ("update_in", UpdateOut), ("frac_u32", fracBuf));
            Add("datVt", datVt);
            Add("datVtPred", datVt);
            if (bp.EePairs != null)
            {
                Add("eeContactGrad", new GpuStage(ph, "cloth_ee_contact_grad", ("sim_buf", SimUniform), ("edges", edgesBuf), ("pos_curr", PosCurr),
                    ("candidate", Candidate), ("grad_acc", GradAcc), ("pair_counts_in", bp.PairCounts), ("ee_pairs_in", bp.EePairs)));
                var datEe = new GpuStage(dt, "dat_ee_truncate", ("dat_buf", DatUniform), ("pair_counts", bp.PairCounts), ("edges", edgesBuf),
                    ("ee_pairs", bp.EePairs), ("candidate", Candidate), ("update_in", UpdateOut), ("frac_u32", fracBuf));
                Add("datEe", datEe);
                Add("datEePred", datEe);
            }
            // The fused passes StepSequence dispatches (TinyNedoPhysics.compute grad_all, TinyNedoDat.compute
            // dat_truncate_all). Without the EE structures their EE pairs are never read: VT's stand in.
            var eePairs = bp.EePairs ?? bp.VtPairs;
            Add("gradAll", new GpuStage(ph, "grad_all", ("sim_buf", SimUniform), ("rest_pos", restPosBuf), ("pos_curr", PosCurr),
                ("vel_curr", VelCurr), ("inertial", Inertial), ("candidate", Candidate), ("grad_u32", Grad), ("grad_acc", GradAcc),
                ("cap_set_buf", CapSet), ("faces", facesBuf), ("face_dm_area", dmBuf), ("face_area", areaBuf), ("hinges", hingesBuf),
                ("hinge_weight", hingeWBuf), ("edges", edgesBuf), ("vt_pairs_in", bp.VtPairs), ("ee_pairs_in", eePairs),
                ("pair_counts_in", bp.PairCounts)));
            Add("datTruncate", new GpuStage(dt, "dat_truncate_all", ("dat_buf", DatUniform), ("faces", facesBuf), ("edges", edgesBuf),
                ("vt_pairs", bp.VtPairs), ("ee_pairs", eePairs), ("pair_counts", bp.PairCounts), ("candidate", Candidate),
                ("update_in", UpdateOut), ("frac_u32", fracBuf)));
            bpVersion = bp.Version;
        }

        /// <summary>Records one pass of the network (the V-cycle) on the current gradient: StepSequence's
        /// network section, also used by the conformance kernel tests.</summary>
        public void EncodeNetwork(CommandBuffer cmd) =>
            StepSequence.EncodeNetwork(cmd, stages, NumVerts, NumClusters, IsV3 ? NumSupers : 0);

        /// <summary>A stage by its name in step_sequence.js, for tests that dispatch single stages.</summary>
        public GpuStage Stage(string name) => stages[name];

        public void SetCapsules(IReadOnlyList<TinyNedoCapsule> capsules)
        {
            int n = Math.Min(capsules.Count, MaxCapsules);
            ActiveCapsules = n;
            var words = new uint[CapsuleStride / 4];
            words[0] = (uint)n;
            for (int i = 0; i < n; i++)
            {
                var c = capsules[i];
                int b = 4 + i * 12;
                words[b + 0] = Bits(c.a.x); words[b + 1] = Bits(c.a.y); words[b + 2] = Bits(c.a.z); words[b + 3] = Bits(c.radius);
                words[b + 4] = Bits(c.b.x); words[b + 5] = Bits(c.b.y); words[b + 6] = Bits(c.b.z);
                words[b + 8] = Bits(c.vel.x); words[b + 9] = Bits(c.vel.y); words[b + 10] = Bits(c.vel.z);
            }
            CapSet.SetData(words);
        }

        /// <summary>4 floats per vertex: target xyz, and w above 0.5 for a pinned vertex that follows it.</summary>
        public void SetPinTargets(float[] targets)
        {
            HasPinTargets = true;
            PinTargets.SetData(targets, 0, 0, Math.Min(targets.Length, NumVerts * 4));
        }

        public bool EeEnabled(StepOptions o) => o.enableEE && NumEdges > 0;

        static uint Bits(float f) => (uint)BitConverter.SingleToInt32Bits(f);
        static uint Bits(double d) => Bits((float)d);

        /// <summary>SimParams and DatParams for one step (packStepUniforms in engine.js; layouts in uniforms.js).</summary>
        public (uint[] sim, uint[] dat) PackStepUniforms(StepOptions o)
        {
            int substeps = o.substeps;
            double dt = o.dt / substeps;
            double mu = o.mu, ka = o.ka;
            double bulk = mu + ka;
            double slope = (bulk * (1e-10 - 1.0) - mu) / 2e-10;
            bool usePinTargets = o.usePinTargets ?? HasPinTargets;
            var sp = o.spherePos; var sv = o.sphereVel; var bp = o.boxPos; var bh = o.boxHalf;
            var r0 = o.boxRot0; var r1 = o.boxRot1; var r2 = o.boxRot2; var bv = o.boxVel; var pt = o.pullTarget; var wind = o.wind;
            var f = Broadphase.SimFields();

            var sim = new uint[64];
            sim[0] = (uint)NumVerts; sim[1] = (uint)NumFaces; sim[2] = (uint)NumHinges; sim[3] = (uint)NumEdges;
            sim[4] = Bits(dt); sim[5] = Bits(o.gravity); sim[6] = Bits(o.damping); sim[7] = Bits(mu);
            sim[8] = Bits(bulk); sim[9] = Bits(slope); sim[10] = Bits(o.contactRadius); sim[11] = Bits(o.contactStiffness);
            sim[12] = Bits(o.friction); sim[13] = Bits(0.01); sim[14] = Bits(o.queryRadius); sim[15] = Bits(0.0);
            Vec(sim, 16, pt[0], pt[1], pt[2], o.pullStiffness);
            sim[20] = o.pullVertex; sim[21] = f.maxVtPairs; sim[22] = Bits(restExclR2); sim[23] = f.hashTableMask;
            Vec(sim, 24, sp[0], sp[1], sp[2], sp[3]);
            Vec(sim, 28, sv[0], sv[1], sv[2], sv[3]);
            Vec(sim, 32, bp[0], bp[1], bp[2], bp[3]);
            Vec(sim, 36, bh[0], bh[1], bh[2], o.pinchRadius);
            Vec(sim, 40, r0[0], r0[1], r0[2], bv[0]);
            Vec(sim, 44, r1[0], r1[1], r1[2], bv[1]);
            Vec(sim, 48, r2[0], r2[1], r2[2], bv[2]);
            sim[52] = f.maxEePairs; sim[53] = EeEnabled(o) ? 1u : 0u; sim[54] = (uint)ActiveCapsules; sim[55] = usePinTargets ? 1u : 0u;
            Vec(sim, 56, wind[0], wind[1], wind[2], o.windDrag);
            Vec(sim, 60, o.warpScale, o.weftScale, o.windLift, o.floorY);

            var dat = new uint[32];
            dat[0] = (uint)NumVerts; dat[1] = (uint)NumFaces; dat[2] = Bits(dt); dat[3] = Bits(0.85);
            dat[4] = Bits(o.queryRadius * 0.45); dat[5] = Bits(sp[3]); dat[6] = Bits(o.floorY); dat[7] = (uint)ActiveCapsules;
            Vec(dat, 8, sp[0], sp[1], sp[2], 0);
            Vec(dat, 12, bp[0], bp[1], bp[2], bp[3]);
            Vec(dat, 16, bh[0], bh[1], bh[2], 0);
            Vec(dat, 20, r0[0], r0[1], r0[2], 0);
            Vec(dat, 24, r1[0], r1[1], r1[2], 0);
            Vec(dat, 28, r2[0], r2[1], r2[2], 0);
            return (sim, dat);

            static void Vec(uint[] w, int i, double x, double y, double z, double ww)
            {
                w[i] = Bits(x); w[i + 1] = Bits(y); w[i + 2] = Bits(z); w[i + 3] = Bits(ww);
            }
        }

        /// <summary>Makes the EE structures when needed and uploads this step's uniforms (now, as engine.js's writeBuffer).</summary>
        public void PrepareStep(StepOptions o)
        {
            if (EeEnabled(o)) Broadphase.EnsureEE();
            if (bpVersion != Broadphase.Version)
            {
                Broadphase.Bind(SimUniform, facesBuf, edgesBuf, Candidate);
                BindPairPasses();
            }
            var (sim, dat) = PackStepUniforms(o);
            SimUniform.SetData(sim);
            DatUniform.SetData(dat);
        }

        /// <summary>Runs one step (o.substeps substeps) on the GPU: uploads the step's uniforms and executes its
        /// commands, which are recorded once and replayed while the step's shape (substeps, iterations,
        /// EE contact, the broadphase's buffers) stays the same. Recording a step costs the main thread far
        /// more than replaying it.</summary>
        public void Step(StepOptions o)
        {
            PrepareStep(o);
            var shape = (o.substeps, o.iterations, EeEnabled(o), bpVersion);
            if (stepCmd == null || shape != stepShape)
            {
                stepCmd ??= new CommandBuffer { name = "TinyNeDO step" };
                stepCmd.Clear();
                EncodeSequence(stepCmd, o);
                stepShape = shape;
            }
            Graphics.ExecuteCommandBuffer(stepCmd);
        }

        /// <summary>Records one step (o.substeps substeps) into cmd: encodeStep in engine.js. The uniforms are
        /// uploaded now, so cmd must run before the next step is recorded.</summary>
        public void EncodeStep(CommandBuffer cmd, StepOptions o)
        {
            PrepareStep(o);
            EncodeSequence(cmd, o);
        }

        void EncodeSequence(CommandBuffer cmd, StepOptions o)
        {
            var all = new Dictionary<string, GpuStage>(stages);
            foreach (var kv in Broadphase.Stages) all[kv.Key] = kv.Value;
            StepSequence.EncodeSubsteps(cmd, all, new StepSequence.Plan
            {
                verts = NumVerts, faces = NumFaces, hinges = NumHinges, edges = NumEdges, tets = NumTets, clusters = NumClusters,
                supers = IsV3 ? NumSupers : 0, substeps = o.substeps, iterations = o.iterations, broadphaseEvery = 4,
                buckets = Broadphase.TableSize, enableEE = EeEnabled(o), indirect = Broadphase.Indirect, rebuildArgs = Broadphase.RebuildArgs,
            });
        }

        public void Dispose()
        {
            stepCmd?.Release();
            stepCmd = null;
            foreach (var b in owned) b.Dispose();
            owned.Clear();
            Broadphase.Dispose();
        }
    }
}
