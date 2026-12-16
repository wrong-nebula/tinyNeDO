# tinyNeDO for Unity

The v3 solver as Unity compute shaders: the WGSL kernels of [`engine.js`](../../engine.js) ported to HLSL,
the step and broadphase ported to C#, and [`mesh.js`](../../mesh.js) ported to C#. It runs the
[conformance suite](../../conformance/README.md) and passes it (`unity-f32`, `unity-f32_w16`).

Tested on Unity 6000.7.0f1 with Direct3D 12 on an NVIDIA RTX 4090. Vulkan and Metal are not tested yet.

## Install

Package Manager → **Add package from git URL**:

```
https://github.com/wrong-nebula/tinyNeDO.git?path=integrations/unity
```

or **Add package from disk** with this folder's `package.json`.

## The cloth component

1. Put your cloth mesh on an object with a `MeshFilter` and a `MeshRenderer`, and give it a two-sided
   material: cloth is seen from both sides. An imported mesh needs **Read/Write** on in its import
   settings.
2. Add **TinyNeDO Cloth**. The weights and compute shaders fill in from the package.
3. Choose the pins: **Vertex Color Red** (red above 0.5), **Top Edge** (the highest vertices), or `pinWhere`
   from code (it gets each welded vertex's world position and the index of the first mesh vertex there).
   Pinned vertices follow **Pin Anchor** (this object when empty), so a cape pinned to a bone follows the
   bone.
4. Add colliders: one `SphereCollider`, one `BoxCollider`, up to 32 `CapsuleCollider`s, and the floor plane.
   Their velocities come from how far they moved, for friction.

Every step runs on the GPU and writes positions and normals straight into the mesh's vertex buffer; nothing
is read back. The simulation runs in world space on the mesh's welded vertices: vertices split at a UV seam
or a hard edge move as one, and their normals are smooth. Triangle and quad submeshes are simulated; vertices
that are in no triangle or quad (lines, points) are pinned. Tangents keep their rest values, so normal maps
do not follow the folds. The network was trained on cloth with edges of a few centimetres, as in the
conformance scenes.

The component steps at a fixed 1/60 s (`timeStep`), at most `maxStepsPerFrame` times a frame, in
`LateUpdate`, after animation has moved the colliders and the pin anchor. It writes the mesh every frame,
stepped or not, so the cloth stays in place in the world when the object moves between steps.

From code, set the fields before the component is enabled, since enabling builds the solver:

```csharp
var go = new GameObject("flag", typeof(MeshFilter), typeof(MeshRenderer));
go.SetActive(false);
go.GetComponent<MeshFilter>().sharedMesh = flagMesh;
var cloth = go.AddComponent<TinyNedo.TinyNedoCloth>();
cloth.weights = weights;               // Runtime/Weights/tiny_nedo_v3_w32.f16.bytes
cloth.shaders = shaders;               // the five solver compute shaders
cloth.renderShader = renderShader;     // TinyNedoRender.compute
cloth.pinBy = TinyNedo.TinyNedoCloth.PinSource.TopEdge;
cloth.wind = new Vector3(1.5f, 0f, -3f);
go.SetActive(true);
```

`ResetCloth()` starts again from the rest pose. `Solver` and `Options` give the solver and the step
options to code that needs more than the inspector shows.

## The solver

| C# | Port of |
| :--- | :--- |
| `TinyNedoSolver`: `Step`, `EncodeStep`, `SetCapsules`, `SetPinTargets`; `PosCurr` holds the positions | [`engine.js`](../../engine.js) |
| `StepOptions`, with `engine.js`'s defaults | `encodeStep`'s options |
| `StepSequence` | [`step_sequence.js`](../../step_sequence.js) |
| `Broadphase` | [`broadphase.js`](../../broadphase.js) |
| `TinyNedoMeshBuilder`: `BuildCloth`, `BuildClothGrid`, `BuildTets`, `MergeCloth` | [`mesh.js`](../../mesh.js), and `mergeClothLayers` in [`scenes.mjs`](../../conformance/scenes.mjs) |
| `TinyNedoWeights` | the weight loading in `engine.js` |

| Compute shader | Port of |
| :--- | :--- |
| `TinyNedoPhysics.compute` | [`physics_grad.wgsl`](../../shaders/physics_grad.wgsl) |
| `TinyNedoTet.compute` | [`tet_grad.wgsl`](../../shaders/tet_grad.wgsl) |
| `TinyNedoNet.compute` | [`tiny_nedo_v2.wgsl`](../../shaders/tiny_nedo_v2.wgsl) and [`tiny_nedo_v3_super.wgsl`](../../shaders/tiny_nedo_v3_super.wgsl) |
| `TinyNedoDat.compute` | [`planar_dat.wgsl`](../../shaders/planar_dat.wgsl) |
| `TinyNedoBroadphase.compute` | the indirect arguments `broadphase.js` writes |
| `TinyNedoRender.compute` | [`normals.wgsl`](../../shaders/normals.wgsl), plus the copy into the mesh |

`TinyNedoMeshBuilder` computes in doubles and rounds to f32 where `mesh.js` stores into a `Float32Array`, so it
builds the same mesh bit for bit; the conformance runner checks this on every scene before the GPU tests.

### Where the port differs from engine.js

None of these change a result: the conformance output is bit-identical to a straight port that dispatches
every WGSL entry point as `engine.js` does.

- **Fewer dispatches.** A 2-substep, 8-iteration step makes 350 dispatches instead of 512. The vertex,
  membrane, VT-contact and EE-contact gradients run as one dispatch (`grad_all`), and so do the VT and EE
  Planar-DAT truncations (`dat_truncate_all`). The gradient's fixed-point sum is resolved and cleared in
  `nedo_reduce`, which reads it next, and the log-scale commit is folded into `dat_apply_and_accept`. Sums in
  fixed point and atomic minimums do not depend on order (see
  [`DETERMINISTIC_SCATTER.md`](../../conformance/DETERMINISTIC_SCATTER.md)), so passes that only add or take
  minimums can share a dispatch.
- **Recorded once.** `Step()` records its commands into a `CommandBuffer` once and replays them while the
  step's shape stays the same (substeps, iterations, EE contact, the broadphase's buffers).
- **A cap on broadphase visits.** A query checks at most 32,768 records (`BP_MAX_VISITS`), where `engine.js`
  checks every record of every bucket it visits. When a mesh blows up, one bucket can hold most of the mesh,
  and the queries then take long enough for Windows to reset the GPU (TDR), which takes the editor down too. A
  query that reaches the cap holds its vertex, as an overflowing rebuild holds the vertices of the pairs it
  drops. The conformance scenes give the same bits with and without the cap.
- **Read-only views of the pair buffers** in the gradient passes, so `grad_all` binds 6 UAVs; Unity binds
  at most 8 a kernel.

## Performance

`TinyNedoSolver.Step()` on cloth sheets like `cloth_hang`'s, replayed back to back, Unity 6000.7.0f1, Direct3D 12,
RTX 4090, i9-14900KF:

| Vertices | 2 substeps × 8 iterations | 1 × 8 | 1 × 4 |
| ---: | ---: | ---: | ---: |
| 625 | 2.90 ms | 1.62 ms | 0.95 ms |
| 1,089 | 3.16 ms | 1.70 ms | 1.00 ms |
| 4,096 | 3.83 ms | 1.92 ms | 1.14 ms |
| 16,384 | 5.50 ms | 2.75 ms | 1.60 ms |

The time is mostly Unity's cost per dispatch, about 8 µs each, which is why it grows slowly with the mesh.
`Step()` costs the main thread about 0.8 ms at 2 × 8.

## Conformance

The runner, `TinyNedo.Editor.ConformanceRunner`, is the Unity counterpart of
[`run_webgpu.mjs`](../../conformance/run_webgpu.mjs). It needs a Unity project that references this package
from disk (in `Packages/manifest.json`: `"com.wrongnebula.tinynedo": "file:<repo>/integrations/unity"`) and a
GPU, so it is not on CI. Run Unity without `-nographics`: compute needs a graphics device.

```bash
node conformance/pack_scenes.mjs
Unity -batchmode -projectPath <project> -executeMethod TinyNedo.Editor.ConformanceRunner.Run \
      -tinynedoRepo <repo> -logFile <log>
node conformance/compare.mjs --require unity-f32,unity-f32_w16
```

`-tinynedoVariants f32,f32_w16` and `-tinynedoScenes a,b` pick variants and scenes, `-tinynedoOut` the
results folder, and `-tinynedoCheck` only compiles the shaders. Its progress goes to
`conformance/out/results/unity-run.log`. A kernel that fails to compile, or binds more buffers than Unity
allows, fails the run.

A second run into another folder (`-tinynedoOut conformance/out/rerun`), compared with
`compare.mjs --rerun conformance/out/rerun`, checks that runs are bit-identical. On the RTX 4090 they are.
