# tinyNeDO for Godot 4 (`RenderingDevice`)

Godot 4.3+ Forward+ / Mobile `RenderingDevice` compute addon running **Tiny-NeDO v3** (`26.8 KB` `FP16` SRAM, 3-level V-cycle) and **Tiny-NeDO v2** (`22.5 KB` `FP16` SRAM, 2-level V-cycle) cloth physics **100% on-GPU with zero CPU–GPU readback** across Vulkan, Metal (MoltenVK), and D3D12.

## Architecture

- **[`addons/tinynedo/tiny_nedo_mesh_builder.gd`](addons/tinynedo/tiny_nedo_mesh_builder.gd)** (`TinyNedoMeshBuilder`) — Converts any indexed Godot `Mesh` (`PlaneMesh`, `ArrayMesh`, imported `.glb`/`.obj`) into local tangent-frame `Dm⁻¹`, rest areas, dihedral bending hinges, surface edges, 1-ring CSR adjacency, Level-1 coarse clusters (~16 verts), and Level-2 super-clusters.
- **[`addons/tinynedo/tiny_nedo_solver.gd`](addons/tinynedo/tiny_nedo_solver.gd)** (`TinyNedoSolver`) — Pure `RenderingDevice` GPU solver loading `weights/tiny_nedo_v3_w32.f16.bin` (`26,768` B) or `weights/tiny_nedo_v2_w32.f16.bin` (`22,544` B), executing all 17 universal GLSL 450 (`#[compute]`) shaders (`unpackHalf2x16()` FP16 workgroup SRAM + lock-free CAS float atomics, zero optional Vulkan extensions) including anisotropic Stable Neo-Hookean elasticity, wind drag/lift, Floor/Sphere/Box/32-Capsule SDF contact, indirect-dispatch VT & EE spatial-hash broadphase, and lock-free Planar-DAT truncation.
- **[`addons/tinynedo/tiny_nedo_cloth.gd`](addons/tinynedo/tiny_nedo_cloth.gd)** (`TinyNedoCloth`) — Drop-in `Node3D` with Inspector-exposed controls (fabric presets **Silk / Linen / Denim / Twill / Bias**, stiffness multiplier, wind vector/drag/lift, simulation Hz, substeps, V-cycle iterations, rigid-body/collision-shape colliders, pinned vertex modes & bone attachment) and full `free_rid` lifecycle cleanup on exit/reload.
- **Zero-Readback Rendering (`Texture2DRD` + `VERTEX_ID`)** — Because Godot 4's `RenderingServer` does not expose `ArrayMesh` vertex buffer `RID`s for direct compute writes, [`cloth_normals_blit.glsl`](addons/tinynedo/shaders/cloth_normals_blit.glsl) computes smooth vertex normals on-GPU and writes world positions and normals directly into two `RGBA32F` `Texture2DRD` storage images on Godot's main `RenderingDevice` (`RenderingServer.get_rendering_device()`). [`cloth_surface.gdshader`](addons/tinynedo/shaders/cloth_surface.gdshader) (`render_mode cull_disabled, world_vertex_coords`) fetches them in `vertex()` via `texelFetch(..., VERTEX_ID)` for both PBR shading and real-time shadow passes with **zero CPU–GPU readback**.

## Quick Start (Runnable Demo)

Open `integrations/godot/project.godot` in **Godot 4.3+ (Forward+)** and press **F5**, or run from the repository root:

```bash
godot --path integrations/godot
```

When opened inside a `tinyNeDO` checkout, `TinyNedoCloth` automatically locates [`../../weights/tiny_nedo_v3_w32.f16.bin`](../../weights/tiny_nedo_v3_w32.f16.bin).

The demo ([`demo/cape_demo.tscn`](demo/cape_demo.tscn)) includes three switchable scenes:
1. **Cape** — Tapered crimson silk cape (`1,015` verts) pinned to an articulated 7-capsule striding rig with gusting wind and fabric anisotropy presets (matching [`examples/three/index.html`](../../examples/three/index.html)).
2. **Sphere** — Silk sheet (`1,089` verts) draping over a spinning metallic sphere collider with frictional twist and VT/EE Planar-DAT contact safety.
3. **Box** — Linen cloth (`1,089` verts) draping over a tilted oriented rigid box collider.

Drag with the mouse to orbit and scroll to zoom.

## Adding to Your Own Godot 4 Project

1. Copy [`addons/tinynedo/`](addons/tinynedo/) into your project's `res://addons/tinynedo/`.
2. Copy [`weights/tiny_nedo_v3_w32.f16.bin`](../../weights/tiny_nedo_v3_w32.f16.bin) (or [`weights/tiny_nedo_v2_w32.f16.bin`](../../weights/tiny_nedo_v2_w32.f16.bin)) into `res://weights/`.
3. *(Optional)* Enable **tinyNeDO Neural Physics** in **Project → Project Settings → Plugins**.
4. Add a `TinyNedoCloth` node to your scene and configure in the Inspector:
   - **Assets**: `target_mesh_instance` (any `MeshInstance3D` with an indexed mesh), `weights_f16_path`.
   - **Simulation**: `simulation_hz`, `substeps`, `iterations`, `broadphase_every`, `gravity`, `damping`, `enable_self_contact`, `enable_ee_contact`.
   - **Fabric & Stiffness**: `fabric_preset` (`Silk`, `Linen`, `Denim`, `Twill`, `Bias`, `Custom`), `stiffness_scale`, `stretch_mu`, `area_ka`, `bending_stiffness`, `warp_scale`, `weft_scale`.
   - **Wind & Aerodynamics**: `wind_velocity`, `wind_drag`, `wind_lift`.
   - **Colliders**: `floor_enabled`, `floor_y`, `sphere_colliders`, `box_collider`, `capsule_colliders`, or the unified `colliders` array (accepts `CollisionShape3D`, `RigidBody3D`/`StaticBody3D`/`AnimatableBody3D`, or primitive `MeshInstance3D`).
   - **Pinned Vertices**: `pin_mode` (`Vertex Color Red`, `Top Edge`, `Top Corners`, `All Corners`, `Left Edge`, `Custom Indices`, `None`), `pinned_vertex_indices`, and optional `pin_bone_attachment` (`BoneAttachment3D` or any `Node3D`).

## Verification & Conformance Tests

Run the automated byte-layout, edge-case, physics, and RID-cleanup suite (requires Forward+/Mobile `RenderingDevice`, i.e. without `--headless`):

```bash
godot --audio-driver Dummy --path integrations/godot --script res://tests/verify_tinynedo.gd
```

To verify numerical parity and bit-exact determinism against tinyNeDO's cross-backend conformance goldens (`cloth_hang`, `cloth_sphere`, `cloth_capsule`, `cloth_pin_drag`, `cloth_two_layer`) with Node.js 22+ (or Node 18–20 with `--experimental-default-type=module`):

```bash
node conformance/pack_scenes.mjs
LP_NUM_THREADS=1 godot --audio-driver Dummy --path integrations/godot --script res://tests/verify_tinynedo.gd -- --conformance
LP_NUM_THREADS=1 godot --audio-driver Dummy --path integrations/godot --script res://tests/verify_tinynedo.gd -- --conformance --rerun
node conformance/compare.mjs --require godot-f16 --rerun conformance/out/rerun
```

Note: `conformance/pack_scenes.mjs` also generates `jelly_tet.tnpk`, a volumetric tetrahedra scene outside this cloth-only Godot addon. Because `compare.mjs` checks every pack in `conformance/out/packs/`, `compare.mjs` will report all 5 cloth scenes as `PASS` (including `determinism`) and exit with code `1` on `jelly_tet` (`FAIL present: 0`). For an exit-0 cloth-only check, remove `conformance/out/packs/jelly_tet.tnpk` or pass a cloth-only `--packs` directory. Remove temporary `conformance/out/` artifacts when finished.

## Precompiled Slang SPIR-V

The bundled `addons/tinynedo/shaders/*.glsl` files are universal GLSL 450 ports of [`shaders/slang/tiny_nedo_v2.slang`](../../shaders/slang/tiny_nedo_v2.slang) and [`shaders/slang/tiny_nedo_v3_super.slang`](../../shaders/slang/tiny_nedo_v3_super.slang) that Godot compiles automatically as `RDShaderFile` resources without requiring `slangc` or optional 16-bit storage extensions. For standalone Slang SPIR-V builds across all 5 GPU targets, see [`shaders/slang/build_shaders.sh`](../../shaders/slang/build_shaders.sh).

## Limitations

- Requires Godot 4.3+ with **Forward+** or **Mobile** renderer (the Compatibility / OpenGL3 backend does not expose `RenderingDevice`).
- Covers cloth membranes, dihedral bending, wind, VT/EE self-contact, Planar-DAT, and Floor/Sphere/Box/Capsule SDF colliders; volumetric tetrahedra, Cosserat hair rods, voxel SDF baking, and cloth tearing are not yet included in the Godot addon.
- Uses universal GLSL 450 `unpackHalf2x16()` and CAS `atomicCompSwap` for maximum GPU portability rather than vendor-specific cooperative matrix extensions.
