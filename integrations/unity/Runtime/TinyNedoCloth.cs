using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

namespace TinyNedo
{
    /// <summary>
    /// Simulates this object's mesh as cloth with the tinyNeDO solver, on the GPU: every step's positions and
    /// normals are written straight into the mesh's vertex buffer, and nothing is read back.
    ///
    /// The simulation runs in world space on the mesh's welded vertices (vertices split at UV seams or hard
    /// edges move as one). Pinned vertices follow <see cref="pinAnchor"/>. Colliders are Unity's own
    /// components: one sphere, one box, up to 32 capsules, and a floor plane.
    /// </summary>
    [RequireComponent(typeof(MeshFilter))]
    [DisallowMultipleComponent]
    public sealed class TinyNedoCloth : MonoBehaviour
    {
        public enum PinSource { None, VertexColorRed, TopEdge }

        [Header("Assets")]
        [Tooltip("tiny_nedo_v3_w32 weights as a .bytes file, FP16 or FP32 (the package ships Runtime/Weights/tiny_nedo_v3_w32.f16.bytes)")]
        public TextAsset weights;
        public TinyNedoShaders shaders = new TinyNedoShaders();
        [Tooltip("TinyNedoRender.compute")] public ComputeShader renderShader;

        [Header("Cloth")]
        [Tooltip("Mass per square metre (kg/m²)")] public float density = 0.28f;
        [Tooltip("Dihedral bending stiffness")] public float bending = 1.2e-4f;
        [Tooltip("Which vertices are pinned: red vertex colour above 0.5, or the highest vertices")]
        public PinSource pinBy = PinSource.VertexColorRed;
        [Tooltip("Top Edge: vertices within this height (m) of the highest one are pinned")] public float pinBand = 0.001f;
        [Tooltip("Pinned vertices move with this transform; empty: this object's")] public Transform pinAnchor;

        [Header("Solver")]
        [Range(1, 4)] public int substeps = 2;
        [Range(2, 16)] public int iterations = 8;
        [Tooltip("Seconds per step (the network was trained at 1/60)")] public float timeStep = 1f / 60f;
        [Tooltip("Steps a frame at most; the rest of a long frame is dropped")] [Range(1, 4)] public int maxStepsPerFrame = 2;
        public float gravity = 9.81f;
        public float damping = 0.3f;
        [Tooltip("Membrane stretch stiffness (mu)")] public float stretch = 30f;
        [Tooltip("Membrane area stiffness (ka)")] public float areaStiffness = 30f;
        [Tooltip("Stiffness scale along the warp (first tangent) direction")] public float warpScale = 1f;
        [Tooltip("Stiffness scale along the weft direction")] public float weftScale = 1f;
        [Tooltip("Edge-edge self-contact, on top of vertex-triangle contact")] public bool edgeContact = true;

        [Header("Wind")]
        public Vector3 wind = Vector3.zero;
        public float windDrag = 0f;
        public float windLift = 0.35f;

        [Header("Contact")]
        public bool floor = true;
        public float floorY = 0f;
        public SphereCollider sphere;
        public BoxCollider box;
        [Tooltip("Up to 32")] public CapsuleCollider[] capsules = Array.Empty<CapsuleCollider>();
        public float friction = 0.35f;
        [Tooltip("Contact thickness (m); the broadphase searches three times as far")] public float contactRadius = 0.012f;
        [Tooltip("Stiffness of the sphere, box and floor contact")] public float colliderStiffness = 5e4f;

        [Header("Rendering")]
        [Tooltip("Margin (m) around the rest mesh's bounds for culling")] public float boundsMargin = 1f;

        /// <summary>The solver, while the component is enabled.</summary>
        public TinyNedoSolver Solver { get; private set; }
        /// <summary>The options of the next step, filled from the fields above before each step.</summary>
        public StepOptions Options { get; } = new StepOptions();
        /// <summary>For code: pins the vertex at this world position when it returns true. The index is the
        /// first mesh vertex at that position (vertices at one position are welded). Read when enabled.</summary>
        public Func<Vector3, int, bool> pinWhere;

        MeshFilter filter;
        Mesh source, renderMesh;
        GraphicsBuffer faceBuffer, normalAcc, renderToSim, vertexBuffer;
        int numSim, numRender, numFaces;
        uint vbStride, posOffset, nrmOffset;
        int kClear, kAccum, kWrite;
        float accumulated, sinceColliders;
        Transform anchor;
        int[] pinnedIds;
        Vector3[] pinLocal;
        float[] pinTargets;
        Matrix4x4 lastAnchor;
        // Collider centres at the last steps, for velocities; a collider not live then starts at rest.
        Dictionary<Collider, Vector3> lastCentres = new Dictionary<Collider, Vector3>(), nextCentres = new Dictionary<Collider, Vector3>();
        Bounds restBounds;
        Vector3 anchorRestLocal;
        readonly List<TinyNedoCapsule> capsuleList = new List<TinyNedoCapsule>();

        void OnEnable()
        {
            try { Build(); }
            catch (Exception e)
            {
                Debug.LogException(e, this);
                Release();
                enabled = false;
            }
        }

        void OnDisable() => Release();

        /// <summary>Starts again from the mesh's rest pose.</summary>
        public void ResetCloth()
        {
            Release();
            if (isActiveAndEnabled) Build();
        }

        void Build()
        {
            if (!SystemInfo.supportsComputeShaders) throw new NotSupportedException("TinyNedoCloth: this device has no compute shaders");
            if (weights == null || renderShader == null) throw new ArgumentException("TinyNedoCloth: set the weights and the shaders");
            filter = GetComponent<MeshFilter>();
            source = filter.sharedMesh;
            if (source == null) throw new ArgumentException("TinyNedoCloth: the MeshFilter has no mesh");
            if (!source.isReadable) throw new ArgumentException($"TinyNedoCloth: turn on Read/Write in the import settings of {source.name}");

            // Weld the render vertices by position; the simulation runs on the welded ones, in world space.
            var local = source.vertices;
            numRender = local.Length;
            var map = new int[numRender];
            var index = new Dictionary<(int, int, int), int>();
            var world = new List<Vector3>();
            var colors = pinBy == PinSource.VertexColorRed ? source.colors : null;
            var colorPin = new List<bool>();
            var firstRender = new List<int>();
            for (int r = 0; r < numRender; r++)
            {
                var v = local[r];
                var key = (Bits(v.x), Bits(v.y), Bits(v.z));
                if (!index.TryGetValue(key, out int id))
                {
                    id = world.Count;
                    index[key] = id;
                    world.Add(transform.TransformPoint(v));
                    colorPin.Add(false);
                    firstRender.Add(r);
                }
                map[r] = id;
                if (colors != null && colors.Length == numRender && colors[r].r > 0.5f) colorPin[id] = true;
            }
            numSim = world.Count;

            // Triangles and quads (split in two) are simulated. Vertices of no simulated triangle (lines,
            // points, unused) are pinned, so they keep their place instead of falling.
            var tris = new List<int>();
            var inTriangle = new bool[numSim];
            void Tri(int ra, int rb, int rc)
            {
                int a = map[ra], b = map[rb], c = map[rc];
                if (a == b || b == c || c == a) return; // collapsed by the weld
                tris.Add(a); tris.Add(b); tris.Add(c);
                inTriangle[a] = inTriangle[b] = inTriangle[c] = true;
            }
            for (int s = 0; s < source.subMeshCount; s++)
            {
                var topology = source.GetTopology(s);
                var idx = source.GetIndices(s);
                if (topology == MeshTopology.Triangles)
                    for (int t = 0; t + 2 < idx.Length; t += 3) Tri(idx[t], idx[t + 1], idx[t + 2]);
                else if (topology == MeshTopology.Quads)
                    for (int q = 0; q + 3 < idx.Length; q += 4) { Tri(idx[q], idx[q + 1], idx[q + 2]); Tri(idx[q], idx[q + 2], idx[q + 3]); }
            }
            if (tris.Count == 0) throw new ArgumentException("TinyNedoCloth: the mesh has no triangles or quads");

            var xyz = new float[numSim * 3];
            float top = float.NegativeInfinity;
            for (int i = 0; i < numSim; i++)
            {
                xyz[i * 3] = world[i].x; xyz[i * 3 + 1] = world[i].y; xyz[i * 3 + 2] = world[i].z;
                top = Mathf.Max(top, world[i].y);
            }
            var pins = new float[numSim];
            var pinned = new List<int>();
            for (int i = 0; i < numSim; i++)
            {
                bool pin = !inTriangle[i]
                    || (pinWhere != null ? pinWhere(world[i], firstRender[i])
                        : pinBy == PinSource.VertexColorRed ? colorPin[i]
                        : pinBy == PinSource.TopEdge && world[i].y >= top - pinBand);
                if (!pin) continue;
                pins[i] = 1f;
                pinned.Add(i);
            }

            var mesh = TinyNedoMeshBuilder.BuildCloth(xyz, tris.ToArray(), new ClothOptions { density = density, kb = bending, pinMask = pins });
            numFaces = mesh.NumFaces;
            Solver = new TinyNedoSolver(mesh, TinyNedoWeights.Load(weights.bytes), shaders);

            anchor = pinAnchor != null ? pinAnchor : transform;
            pinnedIds = pinned.ToArray();
            pinLocal = new Vector3[pinnedIds.Length];
            var toAnchor = anchor.worldToLocalMatrix;
            for (int k = 0; k < pinnedIds.Length; k++) pinLocal[k] = toAnchor.MultiplyPoint3x4(world[pinnedIds[k]]);
            pinTargets = new float[numSim * 4];
            lastAnchor = default;
            lastCentres.Clear();
            nextCentres.Clear();
            accumulated = 0f;
            sinceColliders = 0f;

            renderMesh = CopyForGpu(source);
            // The margin is in metres; the bounds are in the object's local space.
            var scale = Abs(transform.lossyScale);
            float minScale = Mathf.Max(Mathf.Min(scale.x, Mathf.Min(scale.y, scale.z)), 1e-6f);
            restBounds = source.bounds;
            restBounds.Expand(2f * boundsMargin / minScale);
            anchorRestLocal = transform.InverseTransformPoint(anchor.position);
            renderMesh.bounds = restBounds;
            if (renderMesh.GetVertexAttributeStream(VertexAttribute.Position) != 0
                || (renderMesh.HasVertexAttribute(VertexAttribute.Normal) && renderMesh.GetVertexAttributeStream(VertexAttribute.Normal) != 0))
                throw new NotSupportedException("TinyNedoCloth: positions and normals must be in vertex stream 0");
            vbStride = (uint)renderMesh.GetVertexBufferStride(0);
            posOffset = (uint)renderMesh.GetVertexAttributeOffset(VertexAttribute.Position);
            nrmOffset = renderMesh.HasVertexAttribute(VertexAttribute.Normal) ? (uint)renderMesh.GetVertexAttributeOffset(VertexAttribute.Normal) : 0xffffffffu;
            vertexBuffer = renderMesh.GetVertexBuffer(0);

            faceBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured, numFaces, 16);
            faceBuffer.SetData(mesh.faces);
            normalAcc = new GraphicsBuffer(GraphicsBuffer.Target.Structured, numSim * 4, 4);
            renderToSim = new GraphicsBuffer(GraphicsBuffer.Target.Structured, numRender, 4);
            renderToSim.SetData(map);
            kClear = renderShader.FindKernel("clear_normals");
            kAccum = renderShader.FindKernel("accum_normals");
            kWrite = renderShader.FindKernel("write_vertices");

            filter.sharedMesh = renderMesh;
            WriteMesh();
        }

        void Release()
        {
            Solver?.Dispose(); Solver = null;
            faceBuffer?.Release(); faceBuffer = null;
            normalAcc?.Release(); normalAcc = null;
            renderToSim?.Release(); renderToSim = null;
            vertexBuffer?.Dispose(); vertexBuffer = null;
            if (filter != null && source != null && filter.sharedMesh == renderMesh) filter.sharedMesh = source;
            if (renderMesh != null)
            {
                if (Application.isPlaying) Destroy(renderMesh); else DestroyImmediate(renderMesh);
                renderMesh = null;
            }
        }

        void LateUpdate()
        {
            if (Solver == null) return;
            accumulated += Time.deltaTime;
            sinceColliders += Time.deltaTime;
            if (accumulated >= timeStep)
            {
                UpdateColliders(sinceColliders);
                sinceColliders = 0f;
                for (int n = 0; n < maxStepsPerFrame && accumulated >= timeStep; n++)
                {
                    StepOnce();
                    accumulated -= timeStep;
                }
                accumulated = Mathf.Min(accumulated, timeStep);
            }
            UpdateBounds();
            // Every frame, stepped or not: the object may have moved, and the mesh is drawn in its local space.
            WriteMesh();
        }

        /// <summary>Cloth pinned to another transform goes where that transform goes: the bounds cover the rest
        /// pose and the rest pose moved by the anchor's travel.</summary>
        void UpdateBounds()
        {
            if (anchor == transform) return;
            var moved = restBounds;
            moved.center += transform.InverseTransformPoint(anchor.position) - anchorRestLocal;
            var b = restBounds;
            b.Encapsulate(moved);
            renderMesh.bounds = b;
        }

        void StepOnce()
        {
            var o = Options;
            o.substeps = substeps; o.iterations = iterations; o.dt = timeStep;
            o.gravity = gravity; o.damping = damping; o.mu = stretch; o.ka = areaStiffness;
            o.warpScale = warpScale; o.weftScale = weftScale; o.enableEE = edgeContact;
            o.wind = new double[] { wind.x, wind.y, wind.z }; o.windDrag = windDrag; o.windLift = windLift;
            o.floorY = floor ? floorY : -1e4;
            o.friction = friction; o.contactRadius = contactRadius; o.queryRadius = 3.0 * contactRadius;
            o.sphereVel[3] = colliderStiffness;

            if (pinnedIds.Length > 0)
            {
                var m = anchor.localToWorldMatrix;
                if (m != lastAnchor)
                {
                    for (int k = 0; k < pinnedIds.Length; k++)
                    {
                        var p = m.MultiplyPoint3x4(pinLocal[k]);
                        int b = pinnedIds[k] * 4;
                        pinTargets[b] = p.x; pinTargets[b + 1] = p.y; pinTargets[b + 2] = p.z; pinTargets[b + 3] = 1f;
                    }
                    Solver.SetPinTargets(pinTargets);
                    lastAnchor = m;
                }
            }
            Solver.Step(o);
        }

        /// <summary>Collider positions for this frame's steps; velocities from where they were at the last steps.</summary>
        void UpdateColliders(float elapsed)
        {
            var o = Options;
            float inv = elapsed > 0f ? 1f / elapsed : 0f;
            Vector3 Velocity(Collider col, Vector3 centre)
            {
                nextCentres[col] = centre;
                return lastCentres.TryGetValue(col, out var was) ? (centre - was) * inv : Vector3.zero;
            }

            if (Live(sphere))
            {
                var t = sphere.transform;
                var c = t.TransformPoint(sphere.center);
                var v = Velocity(sphere, c);
                o.spherePos = new double[] { c.x, c.y, c.z, sphere.radius * MaxAbs(t.lossyScale) };
                o.sphereVel = new double[] { v.x, v.y, v.z, colliderStiffness };
            }
            else o.spherePos = new double[] { 0, -10, 0, 0 };

            if (Live(box))
            {
                var t = box.transform;
                var c = t.TransformPoint(box.center);
                var v = Velocity(box, c);
                var s = Vector3.Scale(box.size, Abs(t.lossyScale)) * 0.5f;
                o.boxPos = new double[] { c.x, c.y, c.z, 1 };
                o.boxHalf = new double[] { s.x, s.y, s.z };
                o.boxRot0 = D(t.right); o.boxRot1 = D(t.up); o.boxRot2 = D(t.forward);
                o.boxVel = new double[] { v.x, v.y, v.z };
            }
            else o.boxPos = new double[] { 0, -10, 0, 0 };

            capsuleList.Clear();
            for (int i = 0; i < capsules.Length && capsuleList.Count < TinyNedoSolver.MaxCapsules; i++)
            {
                var cap = capsules[i];
                if (!Live(cap)) continue;
                var t = cap.transform;
                var scale = Abs(t.lossyScale);
                int axis = cap.direction;
                var dir = axis == 0 ? t.right : axis == 1 ? t.up : t.forward;
                float along = scale[axis];
                float across = Mathf.Max(scale[(axis + 1) % 3], scale[(axis + 2) % 3]);
                float radius = cap.radius * across;
                float half = Mathf.Max(cap.height * along * 0.5f - radius, 0f);
                var c = t.TransformPoint(cap.center);
                var v = Velocity(cap, c);
                capsuleList.Add(new TinyNedoCapsule { a = c - dir * half, b = c + dir * half, radius = radius, vel = v });
            }
            Solver.SetCapsules(capsuleList);
            (lastCentres, nextCentres) = (nextCentres, lastCentres);
            nextCentres.Clear();
        }

        void WriteMesh()
        {
            var cs = renderShader;
            cs.SetInt("num_verts", numSim);
            cs.SetInt("num_faces", numFaces);
            cs.SetInt("num_render", numRender);
            cs.SetInt("vb_stride", (int)vbStride);
            cs.SetInt("vb_pos_offset", (int)posOffset);
            cs.SetInt("vb_nrm_offset", unchecked((int)nrmOffset));
            cs.SetMatrix("world_to_local", transform.worldToLocalMatrix);
            cs.SetMatrix("local_to_world", transform.localToWorldMatrix);
            cs.SetFloat("normal_sign", transform.localToWorldMatrix.determinant < 0f ? -1f : 1f);

            cs.SetBuffer(kClear, "n_acc", normalAcc);
            cs.Dispatch(kClear, Groups(numSim), 1, 1);
            cs.SetBuffer(kAccum, "n_pos", Solver.PosCurr);
            cs.SetBuffer(kAccum, "n_faces", faceBuffer);
            cs.SetBuffer(kAccum, "n_acc", normalAcc);
            cs.Dispatch(kAccum, Groups(numFaces), 1, 1);
            cs.SetBuffer(kWrite, "n_pos", Solver.PosCurr);
            cs.SetBuffer(kWrite, "n_acc", normalAcc);
            cs.SetBuffer(kWrite, "render_to_sim", renderToSim);
            cs.SetBuffer(kWrite, "vb", vertexBuffer);
            cs.Dispatch(kWrite, Groups(numRender), 1, 1);
        }

        /// <summary>A copy of the mesh with float32 attributes in stream 0, whose vertex buffer compute can write.</summary>
        static Mesh CopyForGpu(Mesh src)
        {
            // GetIndices adds each submesh's base vertex, which can take a 16-bit index past 65535.
            var m = new Mesh { name = src.name + " (TinyNeDO)", indexFormat = src.vertexCount > 65535 ? IndexFormat.UInt32 : src.indexFormat };
            m.vertexBufferTarget |= GraphicsBuffer.Target.Raw;
            m.MarkDynamic();
            int n = src.vertexCount;
            m.SetVertices(src.vertices);
            var normals = src.normals;
            if (normals.Length == n) m.SetNormals(normals);
            var tangents = src.tangents;
            if (tangents.Length == n) m.SetTangents(tangents);
            if (src.HasVertexAttribute(VertexAttribute.Color)) m.SetColors(src.colors);
            var uv = new List<Vector4>();
            for (int ch = 0; ch < 8; ch++)
            {
                var attr = VertexAttribute.TexCoord0 + ch;
                if (!src.HasVertexAttribute(attr)) continue;
                src.GetUVs(ch, uv);
                int dim = src.GetVertexAttributeDimension(attr);
                if (dim == 2) m.SetUVs(ch, uv.ConvertAll(v => (Vector2)v));
                else if (dim == 3) m.SetUVs(ch, uv.ConvertAll(v => (Vector3)v));
                else m.SetUVs(ch, uv);
            }
            m.subMeshCount = src.subMeshCount;
            for (int s = 0; s < src.subMeshCount; s++) m.SetIndices(src.GetIndices(s), src.GetTopology(s), s, false);
            if (normals.Length != n) m.RecalculateNormals();
            return m;
        }

        static bool Live(Collider c) => c != null && c.enabled && c.gameObject.activeInHierarchy;
        static int Bits(float f) => BitConverter.SingleToInt32Bits(f + 0f); // +0f: -0 welds with 0
        static int Groups(int n) => Math.Max((n + 63) / 64, 1);
        static float MaxAbs(Vector3 v) => Mathf.Max(Mathf.Abs(v.x), Mathf.Max(Mathf.Abs(v.y), Mathf.Abs(v.z)));
        static Vector3 Abs(Vector3 v) => new Vector3(Mathf.Abs(v.x), Mathf.Abs(v.y), Mathf.Abs(v.z));
        static double[] D(Vector3 v) => new double[] { v.x, v.y, v.z };

#if UNITY_EDITOR
        const string PackageRuntime = "Packages/com.wrongnebula.tinynedo/Runtime/";

        /// <summary>Fills the asset fields from the package when the component is added.</summary>
        void Reset()
        {
            T Load<T>(string path) where T : UnityEngine.Object => UnityEditor.AssetDatabase.LoadAssetAtPath<T>(PackageRuntime + path);
            weights = Load<TextAsset>("Weights/tiny_nedo_v3_w32.f16.bytes");
            renderShader = Load<ComputeShader>("Shaders/TinyNedoRender.compute");
            shaders = new TinyNedoShaders
            {
                physics = Load<ComputeShader>("Shaders/TinyNedoPhysics.compute"),
                tet = Load<ComputeShader>("Shaders/TinyNedoTet.compute"),
                net = Load<ComputeShader>("Shaders/TinyNedoNet.compute"),
                dat = Load<ComputeShader>("Shaders/TinyNedoDat.compute"),
                broadphase = Load<ComputeShader>("Shaders/TinyNedoBroadphase.compute"),
            };
        }
#endif
    }
}
