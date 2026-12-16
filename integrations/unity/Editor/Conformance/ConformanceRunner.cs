using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using Debug = UnityEngine.Debug;

namespace TinyNedo.Editor
{
    /// <summary>
    /// The conformance runner for the Unity port: the counterpart of conformance/run_webgpu.mjs. It reads the
    /// scene packs, runs the forward and gradient kernel tests and the trajectories on this machine's GPU,
    /// and writes &lt;out&gt;/unity-&lt;variant&gt;/&lt;scene&gt;.tnpk for conformance/compare.mjs.
    ///
    ///   Unity -batchmode -projectPath &lt;project&gt; -executeMethod TinyNedo.Editor.ConformanceRunner.Run
    ///         -tinynedoRepo &lt;tinyNeDO checkout&gt; [-tinynedoVariants f32,f32_w16] [-tinynedoScenes a,b]
    ///         [-tinynedoOut &lt;dir&gt;] [-tinynedoCheck]
    ///
    /// Run it without -nographics: compute needs a graphics device. -tinynedoCheck only compiles the shaders
    /// and reports their errors.
    /// </summary>
    public static class ConformanceRunner
    {
        const string ShaderDir = "Packages/com.wrongnebula.tinynedo/Runtime/Shaders/";

        sealed class Variant
        {
            public string weights;
            public bool widen;
            public string precision;
        }

        // `precision` is the precision of the weight values the variant computes with; it selects the golden.
        static readonly Dictionary<string, Variant> Variants = new Dictionary<string, Variant>
        {
            ["f32"] = new Variant { weights = "tiny_nedo_v3_w32.f32.bin", widen = false, precision = "f32" },
            ["f32_w16"] = new Variant { weights = "tiny_nedo_v3_w32.f16.bin", widen = true, precision = "f16" },
        };

        static string Arg(string name, string fallback = null)
        {
            var args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length - 1; i++) if (args[i] == name) return args[i + 1];
            return fallback;
        }

        static bool Flag(string name) => Environment.GetCommandLineArgs().Contains(name);

        public static TinyNedoShaders LoadShaders()
        {
            ComputeShader L(string file)
            {
                var cs = AssetDatabase.LoadAssetAtPath<ComputeShader>(ShaderDir + file);
                if (cs == null) throw new FileNotFoundException($"no compute shader at {ShaderDir}{file}");
                return cs;
            }
            return new TinyNedoShaders
            {
                physics = L("TinyNedoPhysics.compute"), tet = L("TinyNedoTet.compute"), net = L("TinyNedoNet.compute"),
                dat = L("TinyNedoDat.compute"), broadphase = L("TinyNedoBroadphase.compute"),
            };
        }

        /// <summary>Logs every shader message; returns the number of errors.</summary>
        static int ReportShaders(TinyNedoShaders s)
        {
            int errors = 0;
            foreach (var cs in new[] { s.physics, s.tet, s.net, s.dat, s.broadphase })
            {
                foreach (var m in ShaderUtil.GetComputeShaderMessages(cs))
                {
                    bool err = m.severity == UnityEditor.Rendering.ShaderCompilerMessageSeverity.Error;
                    if (err) errors++;
                    Log($"[tinynedo] shader {(err ? "ERROR" : "warning")} {cs.name}:{m.line} {m.message} ({m.platform})");
                }
            }
            return errors;
        }

        static string logPath;

        /// <summary>Progress lines, to -tinynedoLog (default &lt;out&gt;/unity-run.log) and to the Unity log.</summary>
        static void Log(string line)
        {
            line = "[tinynedo] " + line.Replace("[tinynedo] ", "");
            if (logPath != null) File.AppendAllText(logPath, line + "\n");
            Debug.Log(line);
        }

        /// <summary>Kernel compile errors that only reach the Unity log (a kernel is compiled
        /// for the device when first used, after GetComputeShaderMessages has answered).</summary>
        static readonly System.Collections.Generic.List<string> shaderLog = new System.Collections.Generic.List<string>();

        static void OnLog(string message, string stack, LogType type)
        {
            if (message.StartsWith("[tinynedo]")) return;
            if (message.Contains("Shader error") || message.Contains("Shader warning in 'TinyNedo") || message.Contains("than the maximum supported"))
                lock (shaderLog) shaderLog.Add(message.Trim());
        }

        /// <summary>Logs and clears the collected compile messages; returns how many were errors.</summary>
        static int FlushShaderLog()
        {
            string[] messages;
            lock (shaderLog) { messages = shaderLog.ToArray(); shaderLog.Clear(); }
            int errors = 0;
            foreach (var m in messages)
            {
                // A kernel over a binding limit (more UAVs than Unity binds) runs with a buffer missing.
                if (m.Contains("Shader error") || m.Contains("than the maximum supported")) errors++;
                Log("[tinynedo] [shader] " + m);
            }
            return errors;
        }

        public static void Run()
        {
            Application.SetStackTraceLogType(LogType.Log, StackTraceLogType.None);
            Application.logMessageReceived += OnLog;
            int code = 1;
            try { code = RunAll(); }
            catch (Exception e) { Log($"[tinynedo] FAILED: {e}"); }
            if (FlushShaderLog() > 0) code = 1;
            Application.logMessageReceived -= OnLog;
            EditorApplication.Exit(code);
        }

        static int RunAll()
        {
            string repo = Arg("-tinynedoRepo") ?? throw new ArgumentException("-tinynedoRepo is required");
            string outRoot = Arg("-tinynedoOut", Path.Combine(repo, "conformance", "out", "results"));
            string packDir = Path.Combine(repo, "conformance", "out", "packs");
            var variants = Arg("-tinynedoVariants", "f32,f32_w16").Split(',');
            var only = Arg("-tinynedoScenes")?.Split(',');
            Directory.CreateDirectory(outRoot);
            logPath = Arg("-tinynedoLog", Path.Combine(outRoot, "unity-run.log"));
            File.WriteAllText(logPath, "");

            Log($"[tinynedo] device: {SystemInfo.graphicsDeviceName} ({SystemInfo.graphicsDeviceType}), compute {SystemInfo.supportsComputeShaders}");
            var shaders = LoadShaders();
            int shaderErrors = ReportShaders(shaders);
            if (shaderErrors > 0 || Flag("-tinynedoCheck"))
            {
                Log($"[tinynedo] shader errors: {shaderErrors}");
                return shaderErrors > 0 ? 1 : 0;
            }

            var scenes = Directory.GetFiles(packDir, "*.tnpk").Select(Path.GetFileNameWithoutExtension).OrderBy(x => x, StringComparer.Ordinal).ToList();
            if (only != null) scenes = scenes.Where(only.Contains).ToList();
            string device = $"{SystemInfo.graphicsDeviceName} ({SystemInfo.graphicsDeviceType})";
            int failed = 0;

            // The C# mesh builder against mesh.js, on the CPU, before any GPU work.
            foreach (var id in scenes)
            {
                var diffs = MeshBuilderCheck.Differences(Tnpk.Decode(File.ReadAllBytes(Path.Combine(packDir, id + ".tnpk"))));
                if (diffs.Count == 0) { Log($"[tinynedo] [ok] mesh builder     {id,-16} identical to mesh.js"); continue; }
                failed++;
                foreach (var d in diffs) Log($"[tinynedo] [FAIL] mesh builder   {id,-16} {d}");
            }

            foreach (var vName in variants)
            {
                if (!Variants.TryGetValue(vName, out var variant)) throw new ArgumentException($"unknown variant {vName}");
                var weights = LoadWeights(Path.Combine(repo, "weights", variant.weights), variant.widen);
                string outDir = Path.Combine(outRoot, $"unity-{vName}");
                Directory.CreateDirectory(outDir);
                foreach (var id in scenes)
                {
                    var sw = Stopwatch.StartNew();
                    byte[] packBytes = File.ReadAllBytes(Path.Combine(packDir, id + ".tnpk"));
                    var pack = Tnpk.Decode(packBytes);
                    var mesh = MeshFromPack(pack);
                    var opts = StepOpts(pack);

                    float[] fwdU, fwdL, fwd2U, fwd2L, grad, traj;
                    using (var k = new TinyNedoSolver(mesh, weights, shaders))
                    {
                        if (!k.IsV3) throw new Exception("expected the v3 3-level path to be active");
                        (fwdU, fwdL) = KernelForward(k, pack, "k");
                        (fwd2U, fwd2L) = KernelForward(k, pack, "k2");
                        grad = KernelGrad(k, pack, opts);
                    }
                    using (var s = new TinyNedoSolver(mesh, weights, shaders))
                    {
                        traj = Trajectory(s, pack, opts);
                    }

                    var res = new Tnpk()
                        .AddText("meta.backend", "unity")
                        .AddText("meta.variant", vName)
                        .AddText("meta.device", device)
                        .AddText("meta.weights", variant.precision)
                        .Add("meta.pack_fnv1a64", Tnpk.Fnv1a64Words(packBytes))
                        .Add("fwd.update", fwdU)
                        .Add("fwd.log_scale", fwdL)
                        .Add("fwd2.update", fwd2U)
                        .Add("fwd2.log_scale", fwd2L)
                        .Add("grad.grad", grad)
                        .Add("traj.checkpoints", pack.U("t.checkpoints"))
                        .Add("traj.pos", traj);
                    int kernelErrors = FlushShaderLog();
                    if (kernelErrors > 0)
                    {
                        Log($"[tinynedo] [FAIL] unity-{vName,-8} {id,-16} {kernelErrors} kernel compile error(s); result not written");
                        failed++;
                        continue;
                    }
                    File.WriteAllBytes(Path.Combine(outDir, id + ".tnpk"), res.Encode());
                    Log($"[tinynedo] [ok] unity-{vName,-8} {id,-16} {sw.Elapsed.TotalSeconds:F1} s");
                }
            }
            return failed > 0 ? 1 : 0;
        }

        public static float[] LoadWeights(string path, bool widen) => TinyNedoWeights.Load(File.ReadAllBytes(path), widen);

        public static TinyNedoMesh MeshFromPack(Tnpk p)
        {
            var m = new TinyNedoMesh
            {
                positions = p.F("m.positions"), restPos = p.F("m.rest_pos"), restExclR2 = p.F("m.rest_excl_r2")[0],
                pinned = p.F("m.pinned"), faces = p.U("m.faces"), faceDmInv = p.F("m.face_dm_inv"), faceArea = p.F("m.face_area"),
                hinges = p.U("m.hinges"), hingeWeight = p.F("m.hinge_weight"), edges = p.U("m.edges"),
                csrRowPtr = p.U("m.csr_row_ptr"), csrNeighbors = p.U("m.csr_neighbors"),
                clusterId = p.U("m.cluster_id"), clusterInvSize = p.F("m.cluster_inv_size"),
                coarseRowPtr = p.U("m.coarse_row_ptr"), coarseNeighbors = p.U("m.coarse_neighbors"),
                superId = p.U("m.super_id"), superInvSize = p.F("m.super_inv_size"),
                superRowPtr = p.U("m.super_row_ptr"), superNeighbors = p.U("m.super_neighbors"),
            };
            if (p.Has("m.tets"))
            {
                m.tets = p.U("m.tets"); m.tetDmInv = p.F("m.tet_dm_inv"); m.tetMat = p.F("m.tet_mat");
            }
            return m;
        }

        static double[] D(float[] a) => a.Select(x => (double)x).ToArray();

        /// <summary>Every step parameter explicitly, as run_webgpu.mjs's stepOpts: engine defaults must not matter.</summary>
        public static StepOptions StepOpts(Tnpk p)
        {
            float F(string k) => p.F("p." + k)[0];
            return new StepOptions
            {
                substeps = (int)p.U("p.substeps")[0], iterations = (int)p.U("p.iterations")[0], dt = F("dt"),
                gravity = F("gravity"), damping = F("damping"), mu = F("mu"), ka = F("ka"),
                warpScale = F("warp_scale"), weftScale = F("weft_scale"),
                wind = D(p.F("p.wind")), windDrag = F("wind_drag"), windLift = F("wind_lift"),
                floorY = F("floor_y"), contactRadius = F("contact_r"), contactStiffness = F("contact_k"),
                friction = F("friction"), queryRadius = F("query_radius"),
                spherePos = D(p.F("p.sphere")), sphereVel = D(p.F("p.sphere_vel").Append(F("sdf_k")).ToArray()),
                enableEE = p.U("p.ee_enabled")[0] != 0, usePinTargets = p.Has("t.pin_vel"),
                boxPos = new double[] { 0, -10, 0, 0 }, boxHalf = new[] { 0.1, 0.1, 0.1 },
                boxRot0 = new double[] { 1, 0, 0 }, boxRot1 = new double[] { 0, 1, 0 }, boxRot2 = new double[] { 0, 0, 1 },
                boxVel = new double[] { 0, 0, 0 }, pullTarget = new double[] { 0, 0, 0 }, pullStiffness = 0.0,
                pullVertex = 0xffffffff, pinchRadius = 0.12,
            };
        }

        /// <summary>Scripted colliders and pin targets for one frame (1-based): scenes.mjs's motion rules, in doubles.</summary>
        static void ApplyScript(TinyNedoSolver s, Tnpk p, int frame)
        {
            double dt = p.F("p.dt")[0];
            if (p.Has("p.capsules"))
            {
                var c0 = p.F("p.capsules");
                double t = (frame - 1) * dt;
                var caps = new List<TinyNedoCapsule>();
                for (int c = 0; c < c0.Length; c += 12)
                {
                    float At(int k) => (float)(c0[c + k] + c0[c + 8 + k] * t);
                    float Bt(int k) => (float)(c0[c + 4 + k] + c0[c + 8 + k] * t);
                    caps.Add(new TinyNedoCapsule
                    {
                        a = new Vector3(At(0), At(1), At(2)), radius = c0[c + 3], b = new Vector3(Bt(0), Bt(1), Bt(2)),
                        vel = new Vector3(c0[c + 8], c0[c + 9], c0[c + 10]),
                    });
                }
                s.SetCapsules(caps);
            }
            if (p.Has("t.pin_vel"))
            {
                var rest = p.F("m.rest_pos");
                var pinned = p.F("m.pinned");
                var vel = p.F("t.pin_vel");
                double t = frame * dt;
                var outp = new float[pinned.Length * 4];
                for (int i = 0; i < pinned.Length; i++)
                {
                    if (pinned[i] <= 0.5f) continue;
                    for (int k = 0; k < 3; k++) outp[i * 4 + k] = (float)(rest[i * 4 + k] + vel[k] * t);
                    outp[i * 4 + 3] = 1;
                }
                s.SetPinTargets(outp);
            }
        }

        static float[] Read(GraphicsBuffer b, int floats)
        {
            var a = new float[floats];
            b.GetData(a, 0, 0, floats);
            return a;
        }

        static void Execute(Action<CommandBuffer> record)
        {
            using var cmd = new CommandBuffer { name = "tinynedo conformance" };
            record(cmd);
            Graphics.ExecuteCommandBuffer(cmd);
        }

        /// <summary>One neural V-cycle forward pass from fixed inputs (mirrors encodeStep's network section).</summary>
        static (float[] update, float[] logScale) KernelForward(TinyNedoSolver s, Tnpk p, string set)
        {
            int N = s.NumVerts;
            var ls = p.F($"{set}.log_scale_in");
            s.Grad.SetData(p.F($"{set}.grad_in"));
            s.LastGrad.SetData(p.F($"{set}.last_grad"));
            s.LastUpdate.SetData(p.F($"{set}.last_update"));
            s.LogScale.SetData(new[] { ls[0], ls[1], ls[2], 0f, 0f, 0f, 0f, 0f });
            Execute(cmd => s.EncodeNetwork(cmd));
            var update = Read(s.UpdateOut, N * 4);
            var logScale = Read(s.LogScale, 8).Skip(4).Take(3).ToArray();
            return (update, logScale);
        }

        /// <summary>Physics gradient at a perturbed state with candidate = inertial = positions (no inertia term).</summary>
        static float[] KernelGrad(TinyNedoSolver s, Tnpk p, StepOptions opts)
        {
            int N = s.NumVerts;
            ApplyScript(s, p, 1);
            s.PrepareStep(opts); // uploads the uniforms, as encodeStep's side effect in run_webgpu.mjs
            var pos = p.F("k.pos_perturbed");
            s.PosCurr.SetData(pos);
            s.Candidate.SetData(pos);
            s.Inertial.SetData(pos);
            Execute(cmd =>
            {
                s.Stage("vertexGrad").Dispatch(cmd, Gpu.Groups(N));
                if (s.NumFaces > 0 || s.NumHinges > 0)
                    s.Stage("elasticGrad").Dispatch(cmd, Gpu.Groups(Math.Max(Math.Max(s.NumFaces, s.NumHinges), 1)));
                if (s.NumTets > 0) s.Stage("tetElastic").Dispatch(cmd, Gpu.Groups(s.NumTets));
                s.Stage("gradResolve").Dispatch(cmd, Gpu.Groups(N));
            });
            return Read(s.Grad, N * 4);
        }

        static float[] Trajectory(TinyNedoSolver s, Tnpk p, StepOptions opts)
        {
            int N = s.NumVerts;
            int frames = (int)p.U("t.frames")[0];
            var checkpoints = p.U("t.checkpoints");
            var outp = new float[checkpoints.Length * N * 3];
            int c = 0;
            for (int frame = 1; frame <= frames; frame++)
            {
                ApplyScript(s, p, frame);
                s.Step(opts);   // the recorded step, replayed: what a game runs
                if (c < checkpoints.Length && checkpoints[c] == frame)
                {
                    var pos = Read(s.PosCurr, N * 4);
                    for (int i = 0; i < N; i++)
                    {
                        outp[(c * N + i) * 3 + 0] = pos[i * 4 + 0];
                        outp[(c * N + i) * 3 + 1] = pos[i * 4 + 1];
                        outp[(c * N + i) * 3 + 2] = pos[i * 4 + 2];
                    }
                    c++;
                }
            }
            return outp;
        }
    }
}
