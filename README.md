# glb-gim

**Pure-Python procedural glTF 2.0 (`.glb`) game asset & rigged character generator skill for AI agents.**

Build lightweight, mobile-ready 3D assets and fully rigged, animated characters using only **Python**, **NumPy**, and **Pillow/PIL** — with zero dependency on Blender, `trimesh`, or `pygltflib`. Designed for **VibePlay3D**, **Three.js**, **Unity**, **Unreal Engine**, and **Blender**.

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![glTF 2.0](https://img.shields.io/badge/glTF-2.0-orange.svg)
![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-green.svg)

## Author

Created by **Israel Vaknin** ([@thevaknins5](https://github.com/thevaknins5)), founder of **Devforev** — builder of **Shani** (AI video), **VibePlay3D** (AI games & 3D creation), and **CashQAI QA** (AI code quality & security testing).

This skill was born in the field: Israel taught it to his AI agent while building a rigged tiger character for VibePlay3D, refined it through real engine imports, and open-sourced it so any AI agent can build game-ready 3D assets with zero external dependencies.

## Why `glb-gim`?

Many AI coding sandboxes lack Blender, `trimesh`, or `pygltflib`. `glb-gim` serializes compliant **glTF 2.0 binary (`.glb`)** files directly via Python's `struct` and `json`, while enforcing battle-tested game-engine quality rules:

- **Zero external 3D dependencies**: Only `numpy` and `Pillow` (`PIL`).
- **31-Joint Game-Ready Skeleton Standard**: Includes `Root`, `Hips`, `Spine`, `Spine2`, `Chest`, `Neck`, `Head`, `Jaw`, `Ear_L/R`, `Clavicle_L/R`, `Shoulder_L/R`, `Elbow_L/R`, `Wrist_L/R`, `Hand_L/R`, `Hip_L/R`, `Knee_L/R`, `Ankle_L/R`, `Toe_L/R`, and `Tail_1..3`.
- **Mathematically Verified Outward Normals**: Checks triangle winding against shape centers and asserts `dot(geometric_normal, vertex_normal) > 0` across every material primitive — preventing inside-out black shading artifacts in PBR engines like Three.js and VibePlay3D.
- **Anti-Clipping & Clean Open Shells**: Uses single-layer outward-facing shells with `doubleSided: true` for open clothing/decals and clamps face masks strictly to the front hemisphere (`z > 0`).
- **Embedded Lightweight PNG Textures**: Generates compact textures (`128x128` to `256x256`) in memory and embeds them directly into the `.glb` `BIN` chunk for single-file portability under ~1 MB.
- **Built-In Keyframe Animations**: Exports `LINEAR` keyframe clips (`Idle`, `Walk`, `Run`, `Wave`, `Jump`) with `VEC3` translations and `VEC4` quaternion rotations.

## Quick Start

    pip install numpy pillow
    python3 examples/build_rigged_character_example.py
    python3 scripts/verify_glb.py path/to/model.glb

## Using as an AI Agent Skill

Copy `SKILL.md` and `scripts/` into your agent's skills directory (for example, `skills/glb-gim/`). Trigger it whenever you ask an agent to generate a `.glb` / `glTF` 3D prop, vehicle, building, or rigged animated character.

## Coordinate & Export Conventions

| Setting | Value |
| :--- | :--- |
| Format | glTF 2.0 Binary (`.glb`) |
| Up Axis | `Y-up` |
| Forward Axis | `+Z forward` |
| Units | Meters (`y = 0.0` ground contact) |
| Packaging | Wrapped in `.zip` for reliable agent download |
| Target Mobile Size | Under ~1 MB (`.glb`) |

## License

Released under the MIT License (see `LICENSE`). Copyright (c) 2026 Israel Vaknin.
