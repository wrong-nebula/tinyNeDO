# `tinynedo-three`

Self-contained **60 FPS WebGPU neural cloth & soft-body physics** for Three.js `WebGPURenderer` + TSL (`StorageBufferAttribute`), powered by **Tiny-NeDO v3** (3-level multigrid V-cycle, **26.8 KB FP16** on-chip SRAM weights).

- **Zero external fetches by default:** `dist/index.js` (~65.8 KB packed tarball) embeds all 8 WGSL compute kernels (`shader-f16` + `subgroups` + `f32` fallback + Level-2 super-cluster + Planar-DAT) and the 26.8 KB v3 FP16 weight table.
- **Zero CPU–GPU readbacks:** Deformed positions and smooth GPU normals copy GPU-to-GPU straight into Three.js `StorageBufferAttribute` buffers for full PBR shadows and lighting.
- **Live Three.js WebGPU Demo:** https://wrong-nebula.github.io/tinyNeDO/examples/three/

## Quick Start (`TinyNedoPhysics` — Zero-Install CDN Import)

```js
import * as THREE from "three/webgpu";
import * as TSL from "three/tsl";
import { TinyNedoPhysics } from "https://cdn.jsdelivr.net/gh/wrong-nebula/tinyNeDO@v0.3.0/packages/three/dist/index.js";

const renderer = new THREE.WebGPURenderer({ antialias: true });
await renderer.init();

const clothMesh = new THREE.Mesh(
  new THREE.PlaneGeometry(1.35, 1.15, 32, 32),
  new THREE.MeshStandardNodeMaterial({ color: 0xe11d48, side: THREE.DoubleSide })
);
clothMesh.position.set(0, 1.2, 0);
scene.add(clothMesh);

const physics = await TinyNedoPhysics(renderer, THREE, TSL);
await physics.addCloth(clothMesh, { pinTop: true, wind: [0, 0, -3.2] });
physics.addCollider(sphereMesh);

renderer.setAnimationLoop(() => {
  physics.step(1 / 60);
  renderer.render(scene, camera);
});
```

## Low-Level API (`TinyNedoThreeCloth`)

For skinned character bone pins, multi-capsule rigs, or custom weights (`opts.baseUrl`):

```js
import { TinyNedoThreeCloth } from "tinynedo-three";

const cloth = await TinyNedoThreeCloth.fromBufferGeometry(renderer, THREE, TSL, geometry, {
  pinMask: (_x, y) => y > 1.4,
  material: capeMat,
});
cloth.attachVerticesToObject(topRowIndices, torsoBone, THREE);
cloth.setWind(0.4, 0.1, -3.6, 0.25, 0.15);
cloth.setAnisotropy(3.0, 1.0); // Twill weave
cloth.setCapsules(capsules);
cloth.step(renderer, 1 / 60, THREE);
```

## Custom GPU contacts

Use the optional `contactPasses` step option on the low-level solver to encode
additional contact constraints without CPU readback or a second simulation loop:

```js
cloth.step(renderer, 1 / 60, THREE, {
  contactPasses: [{
    gradient(pass) {
      pass.setPipeline(gradientPipeline);
      pass.setBindGroup(0, gradientBindings);
      pass.dispatchWorkgroups(Math.ceil(cloth.solver.numVerts / 64));
    },
    project(pass) {
      pass.setPipeline(projectionPipeline);
      pass.setBindGroup(0, projectionBindings);
      pass.dispatchWorkgroups(Math.ceil(cloth.solver.numVerts / 64));
    },
  }],
});
```

The gradient stage scatters fixed-point values into `solver.gradAccBuf` (eight u32 words per vertex) before gradResolve and neural reduction. Projection updates `solver.candidateBuf` after prediction and each
iteration's accepted update; pinned vertices must be left unchanged.
Callbacks run in the active compute pass and must not end it. Omit
`contactPasses` to retain the default dispatch sequence.

The package exports `EMBEDDED_SHADERS.voxelBake` and
`EMBEDDED_SHADERS.voxelContact` for building custom mesh SDF colliders.
The bake shader writes a local-space rgba16float texture; its optional
`z_offset` uniform enables slice dispatches (zero retains full-volume baking).
The contact shader samples with a world-to-local matrix and transforms normals
back to world space, so translated and rotated colliders do not need rebaking. Distance and projection are exact for rigid/uniform-scale transforms and approximate for non-uniform scale.
The caller owns textures, uniform buffers, bindings and dispatch pipelines.
This is a low-level integration API, not an automatic mesh collider in
`TinyNedoPhysics.addCollider`.

## Build & Publish to npm

```bash
cd packages/three
npm run build            # rebuilds dist/index.js (self-contained) + LICENSE
npm pack --dry-run       # inspect 65.8 KB tarball
npm publish --access public
```

## Upstream Three.js Addon PR Kit

See [`three-pr/`](three-pr/THREE_DISCUSSION_PROPOSAL.md) for the MIT-licensed `examples/jsm/physics/TinyNedoPhysics.js` wrapper, `examples/webgpu_physics_tinynedo.html` example, and GitHub Discussion proposal modeled after Three.js's `RapierPhysics.js` and `JoltPhysics.js`.
