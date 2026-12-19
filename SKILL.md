---
name: glb-gim
description: Generate procedural 3D game assets and rigged animated characters as downloadable .glb (glTF 2.0 binary) files using pure Python, NumPy, and Pillow/PIL, packaged inside a .zip file. Use whenever the user asks to create, generate, build, or export a 3D model, character, prop, vehicle, building, or object in .glb or glTF format for game engines (such as VibePlay3D, Unreal Engine, Unity, or Three.js), or mentions glb_gim or glb-gim.
---
# GLB Gim - Generate 3D GLB Asset

Create and export procedural, game-ready 3D assets and rigged animated characters in `.glb` (glTF 2.0 binary) format using pure Python, NumPy, and Pillow/PIL inside the sandbox, packaged as a downloadable `.zip` archive.

Created by Israel Vaknin (@thevaknins5), founder of Devforev (Shani, VibePlay3D, CashQAI QA).

## When to Use

- The user mentions `glb_gim` or `glb-gim`, or requests a `.glb` or `glTF` 3D model file of a character, vehicle, prop, environment piece, or building.
- The user wants a downloadable, mobile-ready 3D game asset without relying on `blender`, `trimesh`, or `pygltflib`.
- The user wants separate sub-nodes or a full skeletal rig (`skins`, `JOINTS_0`, `WEIGHTS_0`, `inverseBindMatrices`, and `animations`).

## Workflow

1. **Plan Proportions, Reference Alignment & Coordinate Orientation**:
   - When the user provides reference images, match the silhouette, proportions, cuffs, clothing drape, emblem shape, and face details before writing geometry code.
   - Use standard glTF coordinates: **Y-up**, **+Z forward**, dimensions in meters, shoe/base bottoms resting flush at **`y = 0.0`**.
   - Group geometry by PBR material (`Mesh` with multiple `primitives`) to keep mobile draw calls low.

2. **Full Character Skeleton Standard (31 Joints for Characters)**:
   - Body: `Root`, `Hips`, `Spine`, `Spine2`, `Chest`, `Neck`, `Head`, `Jaw`
   - Ears: `Ear_L`, `Ear_R`
   - Arms: `Clavicle_L/R`, `Shoulder_L/R`, `Elbow_L/R`, `Wrist_L/R`, `Hand_L/R`
   - Legs: `Hip_L/R`, `Knee_L/R`, `Ankle_L/R`, `Toe_L/R`
   - Tail (when applicable): `Tail_1`, `Tail_2`, `Tail_3`
   - Compute world positions and store `inverseBindMatrices` in column-major order per glTF 2.0.
   - Assign `JOINTS_0` and blended `WEIGHTS_0` at bend regions (elbows, knees, waist, tail) so joints deform cleanly without cracking.

3. **Build the `.glb` Binary Using Pure Python + NumPy + PIL**:
   - Do NOT attempt to import `trimesh`, `pygltflib`, or `blender`.
   - Serialize the glTF header (`glTF`, version `2`, total length), `JSON` chunk (`0x4E4F534A`), and `BIN` chunk (`0x004E4942`) directly via `struct`, 4-byte padded (`0x20` for JSON, `0x00` for BIN).
   - **Mandatory Outward-Winding & Normal Verification**: Enforce right-handed outward CCW triangle winding relative to the shape center for every closed primitive (`Loft Tubes`, `Ellipsoids`), and assert `np.sum(np.cross(v1 - v0, v2 - v0) * vertex_normals) > 0` for **every material primitive** before export.
   - **Prevent Clipping & Z-Fighting**: Keep facial decals thin and strictly on the front hemisphere (`z > 0`). For open clothing shells and flat tattoo/logo quad patches, emit a single clean outward-facing layer with `doubleSided: true`.

4. **Embedded Lightweight Textures & Strict Branding**:
   - Generate compact PNG textures (`128x128` to `256x256`) in memory with NumPy and PIL, and embed them directly in the `BIN` chunk (`images` with `bufferView` and `mimeType: "image/png"`).
   - On tattoos, buckles, and decals, include **only** the exact logos/text requested by the user.

5. **Animations (When Requested)**:
   - Bake `LINEAR` keyframe clips (`VEC3` `translation` on `Hips`, `VEC4` quaternion `rotation` on joints including ears, jaw, hands, toes, and tail), such as `Idle`, `Walk`, `Run`, `Wave`, and `Jump`.
   - Handle 1D time arrays cleanly when computing required accessor `min`/`max`.

6. **Validate, Visually Check & Package as `.zip`**:
   - Re-read the generated `.glb` binary to verify header magic/version, `BIN` length matching `byteLength`, joint/skin counts, embedded image counts, and animation names.
   - Render a fast 3-view software preview (front, side, back) and inspect it to catch inverted faces, clipping, or proportion errors before delivery.
   - Archive `<asset_name>.glb` into `<asset_name>_glb.zip` and target lightweight mobile sizes (under ~1 MB for the `.glb`).

## Gotchas

- **Missing Libraries**: `trimesh` and `pygltflib` are not available. Always serialize glTF 2.0 chunks directly via `struct`.
- **Direct `.glb` Export**: Always wrap the `.glb` inside a `.zip` file so the download file tag attaches reliably.
- **Image Generation Trap**: Never generate a 2D concept image instead of building the actual `.glb` binary file.
- **Inside-Out Ellipsoids in Three.js/VibePlay3D**: Software renderers can hide inverted winding; always mathematically assert outward normals against geometric face cross products before export.
