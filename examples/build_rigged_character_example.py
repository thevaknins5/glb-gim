#!/usr/bin/env python3
"""Build a generic rigged character as a glTF 2.0 binary (.glb) file.

This is the reference example for the glb-gim skill. It demonstrates the
complete pipeline with no external 3D dependencies:

* pure Python + NumPy + Pillow only (no Blender, trimesh, or pygltflib),
* procedural geometry (ellipsoids and lofted tubes) grouped by material,
* a 31-joint game-ready skeleton with blended skinning weights,
* embedded PNG textures generated in memory,
* five baked LINEAR animation clips (Idle, Walk, Run, Wave, Jump),
* outward-normal verification for every material primitive,
* direct glTF 2.0 binary serialization via ``struct`` and ``json``.

Conventions: Y-up, +Z forward, units in meters, feet resting on ``y = 0``.
The character is a neutral stylized robot/mannequin, so the example can be
adapted to any humanoid design by changing proportions, materials, and parts.

Usage:
    pip install numpy pillow
    python3 examples/build_rigged_character_example.py

Writes ``rigged_character.glb`` and ``rigged_character_glb.zip`` to the
current working directory. MIT License.
"""

import io
import json
import math
import struct
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# --------------------------------------------------------------------------
# Skeleton: 31 joints (name, parent name, world-space bind position in meters)
# --------------------------------------------------------------------------

JOINT_DEFS = [
    ("Root",       None,         (0.00, 0.00,  0.00)),
    ("Hips",       "Root",       (0.00, 0.95,  0.00)),
    ("Spine",      "Hips",       (0.00, 1.08,  0.00)),
    ("Spine2",     "Spine",      (0.00, 1.20,  0.00)),
    ("Chest",      "Spine2",     (0.00, 1.32,  0.00)),
    ("Neck",       "Chest",      (0.00, 1.48,  0.00)),
    ("Head",       "Neck",       (0.00, 1.58,  0.00)),
    ("Jaw",        "Head",       (0.00, 1.52,  0.05)),
    ("Ear_L",      "Head",       (0.17, 1.66,  0.00)),
    ("Ear_R",      "Head",       (-0.17, 1.66, 0.00)),
    ("Clavicle_L", "Chest",      (0.10, 1.43,  0.00)),
    ("Shoulder_L", "Clavicle_L", (0.24, 1.42,  0.00)),
    ("Elbow_L",    "Shoulder_L", (0.35, 1.12,  0.00)),
    ("Wrist_L",    "Elbow_L",    (0.39, 0.85,  0.00)),
    ("Hand_L",     "Wrist_L",    (0.40, 0.76,  0.00)),
    ("Clavicle_R", "Chest",      (-0.10, 1.43, 0.00)),
    ("Shoulder_R", "Clavicle_R", (-0.24, 1.42, 0.00)),
    ("Elbow_R",    "Shoulder_R", (-0.35, 1.12, 0.00)),
    ("Wrist_R",    "Elbow_R",    (-0.39, 0.85, 0.00)),
    ("Hand_R",     "Wrist_R",    (-0.40, 0.76, 0.00)),
    ("Hip_L",      "Hips",       (0.11, 0.94,  0.00)),
    ("Knee_L",     "Hip_L",      (0.12, 0.52,  0.00)),
    ("Ankle_L",    "Knee_L",     (0.12, 0.14,  0.00)),
    ("Toe_L",      "Ankle_L",    (0.12, 0.05,  0.15)),
    ("Hip_R",      "Hips",       (-0.11, 0.94, 0.00)),
    ("Knee_R",     "Hip_R",      (-0.12, 0.52, 0.00)),
    ("Ankle_R",    "Knee_R",     (-0.12, 0.14, 0.00)),
    ("Toe_R",      "Ankle_R",    (-0.12, 0.05, 0.15)),
    ("Tail_1",     "Hips",       (0.00, 0.98, -0.14)),
    ("Tail_2",     "Tail_1",     (0.08, 0.84, -0.31)),
    ("Tail_3",     "Tail_2",     (0.17, 0.66, -0.39)),
]
JOINT_INDEX = {name: i for i, (name, _, _) in enumerate(JOINT_DEFS)}
JOINT_POS = {name: np.array(pos, dtype=np.float64) for name, _, pos in JOINT_DEFS}
assert len(JOINT_DEFS) == 31


def weights(spec):
    """Normalize a {joint_name: weight} dict to (indices[4], weights[4])."""
    items = sorted(spec.items(), key=lambda kv: -kv[1])[:4]
    total = sum(w for _, w in items)
    idx = [JOINT_INDEX[name] for name, _ in items] + [0] * (4 - len(items))
    wts = [w / total for _, w in items] + [0.0] * (4 - len(items))
    return idx, wts


def blend_weights(a, b, t):
    """Linearly blend two {joint_name: weight} dicts."""
    out = {}
    for name, w in a.items():
        out[name] = out.get(name, 0.0) + w * (1.0 - t)
    for name, w in b.items():
        out[name] = out.get(name, 0.0) + w * t
    return out


# --------------------------------------------------------------------------
# Procedural geometry, grouped by material into one mesh with primitives
# --------------------------------------------------------------------------

class GeometryBuilder:
    def __init__(self):
        self.parts = {}  # material -> dict of attribute lists

    def _bucket(self, material):
        return self.parts.setdefault(material, {
            "pos": [], "norm": [], "uv": [], "joints": [], "weights": [],
            "indices": [],
        })

    def add(self, material, pos, norm, uv, weight_specs, indices):
        """Append one closed part, flipping winding if normals point inward."""
        pos = np.asarray(pos, dtype=np.float64)
        norm = np.asarray(norm, dtype=np.float64)
        indices = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
        # Outward-normal verification: geometric face normals must agree
        # with the authored vertex normals, otherwise flip the winding.
        tri = pos[indices]
        geo = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        dots = np.einsum("ij,ij->i", geo, norm[indices].mean(axis=1))
        if dots.sum() < 0:
            indices = indices[:, ::-1]
            dots = -dots
        assert dots.sum() > 0, f"inside-out geometry in material {material!r}"

        bucket = self._bucket(material)
        offset = len(bucket["pos"])
        bucket["pos"].extend(pos.tolist())
        bucket["norm"].extend(norm.tolist())
        bucket["uv"].extend(np.asarray(uv, dtype=np.float64).tolist())
        for spec in weight_specs:
            idx, wts = weights(spec)
            bucket["joints"].append(idx)
            bucket["weights"].append(wts)
        bucket["indices"].extend((indices + offset).ravel().tolist())

    def ellipsoid(self, center, radii, material, weight_spec,
                  segments=16, rings=12):
        center = np.array(center, dtype=np.float64)
        radii = np.array(radii, dtype=np.float64)
        pos, norm, uv = [], [], []
        for r in range(rings + 1):
            phi = math.pi * r / rings
            for s in range(segments + 1):
                theta = 2.0 * math.pi * s / segments
                direction = np.array([
                    math.sin(phi) * math.cos(theta),
                    math.cos(phi),
                    math.sin(phi) * math.sin(theta),
                ])
                pos.append(center + direction * radii)
                n = direction / radii
                norm.append(n / np.linalg.norm(n))
                uv.append((s / segments, r / rings))
        indices = []
        stride = segments + 1
        for r in range(rings):
            for s in range(segments):
                a = r * stride + s
                b, c, d = a + 1, a + stride, a + stride + 1
                indices += [(a, b, c), (b, d, c)]
        self.add(material, pos, norm, uv, [weight_spec] * len(pos), indices)

    def tube(self, rings, material, segments=16):
        """Loft a tube through rings of (center, radius_x, radius_z, weights)."""
        centers = [np.array(r[0], dtype=np.float64) for r in rings]
        pos, norm, uv, specs = [], [], [], []
        for i, (center, rx, rz, spec) in enumerate(rings):
            center = centers[i]
            prev_c = centers[max(i - 1, 0)]
            next_c = centers[min(i + 1, len(rings) - 1)]
            tangent = next_c - prev_c
            tangent /= np.linalg.norm(tangent)
            helper = np.array([0.0, 0.0, 1.0])
            if abs(np.dot(tangent, helper)) > 0.9:
                helper = np.array([1.0, 0.0, 0.0])
            u = np.cross(tangent, helper)
            u /= np.linalg.norm(u)
            v = np.cross(tangent, u)
            for s in range(segments + 1):
                theta = 2.0 * math.pi * s / segments
                offset = u * (math.cos(theta) * rx) + v * (math.sin(theta) * rz)
                n = u * (math.cos(theta) / rx) + v * (math.sin(theta) / rz)
                pos.append(center + offset)
                norm.append(n / np.linalg.norm(n))
                uv.append((s / segments, i / max(len(rings) - 1, 1)))
                specs.append(spec)
        indices = []
        stride = segments + 1
        for i in range(len(rings) - 1):
            for s in range(segments):
                a = i * stride + s
                b, c, d = a + 1, a + stride, a + stride + 1
                indices += [(a, c, b), (b, c, d)]
        # End caps as fans around the ring centers.
        for ring_i, flip in ((0, False), (len(rings) - 1, True)):
            center_i = len(pos)
            tangent = centers[min(ring_i + 1, len(rings) - 1)] - \
                centers[max(ring_i - 1, 0)]
            tangent = tangent / np.linalg.norm(tangent)
            pos.append(centers[ring_i])
            norm.append(tangent if flip else -tangent)
            uv.append((0.5, 0.5))
            specs.append(rings[ring_i][3])
            base = ring_i * stride
            for s in range(segments):
                if flip:
                    indices.append((center_i, base + s + 1, base + s))
                else:
                    indices.append((center_i, base + s, base + s + 1))
        self.add(material, pos, norm, uv, specs, indices)

    def limb(self, joint_a, joint_b, radius_a, radius_b, material, bulge=0.12):
        """A tapered, slightly bulging tube between two joints."""
        a, b = JOINT_POS[joint_a], JOINT_POS[joint_b]
        rings = []
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            radius = (radius_a * (1 - t) + radius_b * t) * \
                (1.0 + bulge * math.sin(math.pi * t))
            rings.append((
                a * (1 - t) + b * t, radius, radius,
                blend_weights({joint_a: 1.0}, {joint_b: 1.0}, t),
            ))
        self.tube(rings, material)


def build_geometry():
    g = GeometryBuilder()

    # Torso: lofted rings with weights blended up the spine chain.
    torso_rings = [
        ((0, 0.90, 0), 0.185, 0.135, {"Hips": 1.0}),
        ((0, 1.00, 0), 0.200, 0.145, {"Hips": 0.7, "Spine": 0.3}),
        ((0, 1.12, 0), 0.175, 0.130, {"Spine": 0.7, "Spine2": 0.3}),
        ((0, 1.24, 0), 0.195, 0.140, {"Spine2": 0.6, "Chest": 0.4}),
        ((0, 1.36, 0), 0.215, 0.150, {"Chest": 0.85, "Neck": 0.15}),
        ((0, 1.46, 0), 0.165, 0.120, {"Chest": 0.5, "Neck": 0.5}),
    ]
    g.tube(torso_rings, "body", segments=24)
    # Pelvis shell and a glowing chest core on the front (+Z).
    g.ellipsoid((0, 0.96, 0), (0.20, 0.13, 0.145), "body", {"Hips": 1.0})
    g.ellipsoid((0, 1.30, 0.145), (0.055, 0.055, 0.030), "warm",
                {"Chest": 1.0})
    g.ellipsoid((0, 1.30, 0.135), (0.085, 0.085, 0.025), "dark",
                {"Chest": 1.0})

    # Neck and head with a dark visor, glowing eyes, chin plate, ear discs.
    g.limb("Neck", "Head", 0.055, 0.050, "dark", bulge=0.0)
    g.ellipsoid((0, 1.65, 0), (0.155, 0.170, 0.150), "body",
                {"Head": 0.9, "Neck": 0.1}, segments=24, rings=18)
    g.ellipsoid((0, 1.66, 0.105), (0.115, 0.085, 0.060), "visor",
                {"Head": 1.0}, segments=24, rings=16)
    for side in (1, -1):
        g.ellipsoid((0.048 * side, 1.68, 0.158), (0.020, 0.026, 0.012),
                    "accent", {"Head": 1.0})
    g.ellipsoid((0, 1.53, 0.075), (0.075, 0.045, 0.070), "body",
                {"Jaw": 0.7, "Head": 0.3})
    for side, ear in ((1, "Ear_L"), (-1, "Ear_R")):
        g.ellipsoid((0.160 * side, 1.66, 0), (0.035, 0.075, 0.075),
                    "dark", {ear: 0.8, "Head": 0.2})
        g.ellipsoid((0.185 * side, 1.66, 0), (0.018, 0.045, 0.045),
                    "accent", {ear: 1.0})

    # Arms: shoulder shells, upper arms, elbow joints, forearms, hands.
    for side in ("L", "R"):
        shoulder = JOINT_POS[f"Shoulder_{side}"]
        g.ellipsoid(shoulder, (0.085, 0.085, 0.085), "body",
                    {f"Shoulder_{side}": 0.8, f"Clavicle_{side}": 0.2})
        g.limb(f"Shoulder_{side}", f"Elbow_{side}", 0.062, 0.050, "body")
        g.ellipsoid(JOINT_POS[f"Elbow_{side}"], (0.058, 0.058, 0.058),
                    "dark", {f"Elbow_{side}": 1.0})
        g.limb(f"Elbow_{side}", f"Wrist_{side}", 0.055, 0.042, "body")
        g.ellipsoid(JOINT_POS[f"Wrist_{side}"], (0.046, 0.046, 0.046),
                    "dark", {f"Wrist_{side}": 1.0})
        hand = JOINT_POS[f"Hand_{side}"]
        g.ellipsoid(hand + (0, -0.030, 0.01), (0.045, 0.075, 0.055),
                    "dark", {f"Hand_{side}": 0.85, f"Wrist_{side}": 0.15})
        sign = 1 if side == "L" else -1
        g.ellipsoid(hand + (-0.045 * sign, -0.03, 0.035),
                    (0.020, 0.040, 0.022), "dark", {f"Hand_{side}": 1.0})

    # Legs: thighs, knee joints, shins, feet resting flat on y = 0.
    for side in ("L", "R"):
        g.limb(f"Hip_{side}", f"Knee_{side}", 0.085, 0.062, "body")
        g.ellipsoid(JOINT_POS[f"Knee_{side}"], (0.068, 0.068, 0.068),
                    "dark", {f"Knee_{side}": 1.0})
        g.limb(f"Knee_{side}", f"Ankle_{side}", 0.060, 0.045, "body")
        ankle = JOINT_POS[f"Ankle_{side}"]
        g.ellipsoid((ankle[0], 0.105, 0.0), (0.050, 0.065, 0.050),
                    "dark", {f"Ankle_{side}": 1.0})
        g.ellipsoid((ankle[0], 0.045, 0.055), (0.070, 0.045, 0.145),
                    "dark", {f"Ankle_{side}": 0.6, f"Toe_{side}": 0.4})
        g.ellipsoid((ankle[0], 0.038, 0.165), (0.048, 0.034, 0.038),
                    "accent", {f"Toe_{side}": 1.0})

    # Segmented rear cable ("tail" chain) with a glowing tip.
    tail_rings = [
        (JOINT_POS["Tail_1"], 0.035, 0.035, {"Tail_1": 0.8, "Hips": 0.2}),
        (JOINT_POS["Tail_2"], 0.030, 0.030, {"Tail_2": 1.0}),
        (JOINT_POS["Tail_3"], 0.024, 0.024, {"Tail_3": 1.0}),
        (JOINT_POS["Tail_3"] + (0, -0.10, -0.03), 0.018, 0.018,
         {"Tail_3": 1.0}),
    ]
    g.tube(tail_rings, "dark")
    g.ellipsoid(JOINT_POS["Tail_3"] + (0, -0.12, -0.035),
                (0.032, 0.032, 0.032), "accent", {"Tail_3": 1.0})
    return g


# --------------------------------------------------------------------------
# Embedded textures, generated in memory with Pillow
# --------------------------------------------------------------------------

def png_bytes(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def panel_texture():
    size = 256
    img = Image.new("RGB", (size, size), (216, 226, 238))
    draw = ImageDraw.Draw(img)
    for y in range(size):  # soft vertical gradient
        shade = int(10 * math.sin(y / size * math.pi))
        draw.line([(0, y), (size, y)],
                  fill=(216 - shade, 226 - shade, 238 - shade))
    for p in (0, 85, 170, 255):  # panel seams
        draw.line([(p, 0), (p, size)], fill=(150, 165, 185), width=2)
        draw.line([(0, p), (size, p)], fill=(150, 165, 185), width=2)
    for x in (12, 97, 182, 243):  # rivets
        for y in (12, 97, 182, 243):
            draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(120, 135, 155))
    return png_bytes(img)


def gradient_texture(top, bottom, stripe=None):
    size = 128
    img = Image.new("RGB", (size, size))
    draw = ImageDraw.Draw(img)
    for y in range(size):
        t = y / (size - 1)
        color = tuple(int(top[i] * (1 - t) + bottom[i] * t) for i in range(3))
        draw.line([(0, y), (size, y)], fill=color)
    if stripe:
        draw.rectangle([0, size // 2 - 6, size, size // 2 + 6], fill=stripe)
    return png_bytes(img)


TEXTURES = {
    "body": panel_texture(),
    "dark": gradient_texture((58, 64, 74), (34, 38, 46)),
    "visor": gradient_texture((24, 34, 52), (8, 12, 22)),
    "accent": gradient_texture((120, 235, 255), (20, 160, 220),
                               stripe=(235, 255, 255)),
    "warm": gradient_texture((255, 190, 90), (235, 110, 30),
                             stripe=(255, 240, 210)),
}

# material name -> (texture key, baseColorFactor, roughness, metallic, emissive)
MATERIALS = {
    "body":   ("body",   [1.0, 1.0, 1.0, 1.0],    0.45, 0.25, [0, 0, 0]),
    "dark":   ("dark",   [1.0, 1.0, 1.0, 1.0],    0.60, 0.40, [0, 0, 0]),
    "visor":  ("visor",  [1.0, 1.0, 1.0, 1.0],    0.15, 0.60, [0, 0, 0]),
    "accent": ("accent", [1.0, 1.0, 1.0, 1.0],    0.30, 0.10,
               [0.10, 0.55, 0.70]),
    "warm":   ("warm",   [1.0, 1.0, 1.0, 1.0],    0.35, 0.10,
               [0.65, 0.30, 0.05]),
}


# --------------------------------------------------------------------------
# Animation clips: joint -> [(time, (x, y, z) Euler degrees)], plus Hips moves
# --------------------------------------------------------------------------

def clip(duration, rotations, hips=None):
    return {"duration": duration, "rotations": rotations,
            "hips": hips or [(0.0, (0, 0, 0)), (duration, (0, 0, 0))]}


ANIMATIONS = {
    "Idle": clip(2.4, {
        "Chest":  [(0, (0, 0, 0)), (1.2, (2, 0, 0)), (2.4, (0, 0, 0))],
        "Head":   [(0, (0, 0, 0)), (0.8, (0, 8, 2)), (1.6, (0, -8, -2)),
                   (2.4, (0, 0, 0))],
        "Ear_L":  [(0, (0, 0, 0)), (0.6, (0, 0, 6)), (1.2, (0, 0, 0)),
                   (1.8, (0, 0, 6)), (2.4, (0, 0, 0))],
        "Ear_R":  [(0, (0, 0, 0)), (0.6, (0, 0, -6)), (1.2, (0, 0, 0)),
                   (1.8, (0, 0, -6)), (2.4, (0, 0, 0))],
        "Shoulder_L": [(0, (0, 0, 3)), (1.2, (0, 0, 6)), (2.4, (0, 0, 3))],
        "Shoulder_R": [(0, (0, 0, -3)), (1.2, (0, 0, -6)),
                       (2.4, (0, 0, -3))],
        "Jaw":    [(0, (0, 0, 0)), (1.2, (4, 0, 0)), (2.4, (0, 0, 0))],
        "Tail_1": [(0, (0, -6, 0)), (1.2, (0, 6, 0)), (2.4, (0, -6, 0))],
        "Tail_2": [(0, (0, -10, 0)), (1.2, (0, 10, 0)), (2.4, (0, -10, 0))],
        "Tail_3": [(0, (0, -14, 0)), (1.2, (0, 14, 0)), (2.4, (0, -14, 0))],
    }, hips=[(0, (0, 0, 0)), (1.2, (0, 0.012, 0)), (2.4, (0, 0, 0))]),

    "Walk": clip(1.0, {
        "Hip_L":  [(0, (-26, 0, 0)), (0.5, (22, 0, 0)), (1.0, (-26, 0, 0))],
        "Hip_R":  [(0, (22, 0, 0)), (0.5, (-26, 0, 0)), (1.0, (22, 0, 0))],
        "Knee_L": [(0, (8, 0, 0)), (0.25, (42, 0, 0)), (0.5, (6, 0, 0)),
                   (0.75, (18, 0, 0)), (1.0, (8, 0, 0))],
        "Knee_R": [(0, (6, 0, 0)), (0.25, (18, 0, 0)), (0.5, (8, 0, 0)),
                   (0.75, (42, 0, 0)), (1.0, (6, 0, 0))],
        "Ankle_L": [(0, (10, 0, 0)), (0.5, (-12, 0, 0)), (1.0, (10, 0, 0))],
        "Ankle_R": [(0, (-12, 0, 0)), (0.5, (10, 0, 0)), (1.0, (-12, 0, 0))],
        "Toe_L":  [(0, (-8, 0, 0)), (0.5, (14, 0, 0)), (1.0, (-8, 0, 0))],
        "Toe_R":  [(0, (14, 0, 0)), (0.5, (-8, 0, 0)), (1.0, (14, 0, 0))],
        "Shoulder_L": [(0, (20, 0, 4)), (0.5, (-20, 0, 4)),
                       (1.0, (20, 0, 4))],
        "Shoulder_R": [(0, (-20, 0, -4)), (0.5, (20, 0, -4)),
                       (1.0, (-20, 0, -4))],
        "Elbow_L": [(0, (-18, 0, 0)), (0.5, (-38, 0, 0)), (1.0, (-18, 0, 0))],
        "Elbow_R": [(0, (-38, 0, 0)), (0.5, (-18, 0, 0)), (1.0, (-38, 0, 0))],
        "Chest":  [(0, (4, -6, 0)), (0.5, (4, 6, 0)), (1.0, (4, -6, 0))],
        "Head":   [(0, (0, 4, 0)), (0.5, (0, -4, 0)), (1.0, (0, 4, 0))],
        "Tail_1": [(0, (6, -8, 0)), (0.5, (6, 8, 0)), (1.0, (6, -8, 0))],
        "Tail_2": [(0, (0, -12, 0)), (0.5, (0, 12, 0)), (1.0, (0, -12, 0))],
        "Tail_3": [(0, (0, -16, 0)), (0.5, (0, 16, 0)), (1.0, (0, -16, 0))],
    }, hips=[(0, (0, 0.0, 0)), (0.25, (0, -0.035, 0)), (0.5, (0, 0.0, 0)),
             (0.75, (0, -0.035, 0)), (1.0, (0, 0.0, 0))]),

    "Run": clip(0.64, {
        "Hip_L":  [(0, (-52, 0, 0)), (0.32, (38, 0, 0)), (0.64, (-52, 0, 0))],
        "Hip_R":  [(0, (38, 0, 0)), (0.32, (-52, 0, 0)), (0.64, (38, 0, 0))],
        "Knee_L": [(0, (24, 0, 0)), (0.16, (95, 0, 0)), (0.32, (18, 0, 0)),
                   (0.48, (55, 0, 0)), (0.64, (24, 0, 0))],
        "Knee_R": [(0, (18, 0, 0)), (0.16, (55, 0, 0)), (0.32, (24, 0, 0)),
                   (0.48, (95, 0, 0)), (0.64, (18, 0, 0))],
        "Ankle_L": [(0, (22, 0, 0)), (0.32, (-24, 0, 0)), (0.64, (22, 0, 0))],
        "Ankle_R": [(0, (-24, 0, 0)), (0.32, (22, 0, 0)), (0.64, (-24, 0, 0))],
        "Toe_L":  [(0, (-16, 0, 0)), (0.32, (26, 0, 0)), (0.64, (-16, 0, 0))],
        "Toe_R":  [(0, (26, 0, 0)), (0.32, (-16, 0, 0)), (0.64, (26, 0, 0))],
        "Shoulder_L": [(0, (42, 0, 6)), (0.32, (-42, 0, 6)),
                       (0.64, (42, 0, 6))],
        "Shoulder_R": [(0, (-42, 0, -6)), (0.32, (42, 0, -6)),
                       (0.64, (-42, 0, -6))],
        "Elbow_L": [(0, (-70, 0, 0)), (0.32, (-95, 0, 0)),
                    (0.64, (-70, 0, 0))],
        "Elbow_R": [(0, (-95, 0, 0)), (0.32, (-70, 0, 0)),
                    (0.64, (-95, 0, 0))],
        "Chest":  [(0, (16, -9, 0)), (0.32, (16, 9, 0)), (0.64, (16, -9, 0))],
        "Head":   [(0, (-8, 5, 0)), (0.32, (-8, -5, 0)), (0.64, (-8, 5, 0))],
        "Ear_L":  [(0, (-14, 0, 0)), (0.32, (-20, 0, 0)), (0.64, (-14, 0, 0))],
        "Ear_R":  [(0, (-14, 0, 0)), (0.32, (-20, 0, 0)), (0.64, (-14, 0, 0))],
        "Tail_1": [(0, (22, -6, 0)), (0.32, (22, 6, 0)), (0.64, (22, -6, 0))],
        "Tail_2": [(0, (10, -10, 0)), (0.32, (10, 10, 0)),
                   (0.64, (10, -10, 0))],
        "Tail_3": [(0, (6, -14, 0)), (0.32, (6, 14, 0)), (0.64, (6, -14, 0))],
    }, hips=[(0, (0, 0.02, 0)), (0.16, (0, -0.05, 0)), (0.32, (0, 0.02, 0)),
             (0.48, (0, -0.05, 0)), (0.64, (0, 0.02, 0))]),

    "Wave": clip(2.0, {
        "Shoulder_R": [(0, (0, 0, -4)), (0.4, (0, 0, -152)),
                       (1.6, (0, 0, -152)), (2.0, (0, 0, -4))],
        "Elbow_R": [(0, (-6, 0, 0)), (0.4, (-14, 0, -18)),
                    (0.7, (-14, 0, 16)), (1.0, (-14, 0, -18)),
                    (1.3, (-14, 0, 16)), (1.6, (-14, 0, -10)),
                    (2.0, (-6, 0, 0))],
        "Hand_R": [(0, (0, 0, 0)), (0.7, (0, 0, -20)), (1.0, (0, 0, 20)),
                   (1.3, (0, 0, -20)), (2.0, (0, 0, 0))],
        "Shoulder_L": [(0, (0, 0, 4)), (1.0, (0, 0, 8)), (2.0, (0, 0, 4))],
        "Head":   [(0, (0, 0, 0)), (0.6, (0, -10, -6)), (1.4, (0, -10, 4)),
                   (2.0, (0, 0, 0))],
        "Jaw":    [(0, (0, 0, 0)), (0.8, (10, 0, 0)), (1.4, (4, 0, 0)),
                   (2.0, (0, 0, 0))],
        "Ear_L":  [(0, (0, 0, 0)), (0.8, (0, 0, 10)), (2.0, (0, 0, 0))],
        "Ear_R":  [(0, (0, 0, 0)), (0.8, (0, 0, -10)), (2.0, (0, 0, 0))],
        "Chest":  [(0, (0, 0, 0)), (1.0, (0, -6, 0)), (2.0, (0, 0, 0))],
        "Tail_2": [(0, (0, -8, 0)), (1.0, (0, 12, 0)), (2.0, (0, -8, 0))],
        "Tail_3": [(0, (0, -12, 0)), (1.0, (0, 16, 0)), (2.0, (0, -12, 0))],
    }),

    "Jump": clip(1.2, {
        "Hip_L":  [(0, (0, 0, 0)), (0.3, (-42, 0, 0)), (0.55, (14, 0, 0)),
                   (0.8, (-8, 0, 0)), (1.0, (-36, 0, 0)), (1.2, (0, 0, 0))],
        "Hip_R":  [(0, (0, 0, 0)), (0.3, (-42, 0, 0)), (0.55, (14, 0, 0)),
                   (0.8, (-8, 0, 0)), (1.0, (-36, 0, 0)), (1.2, (0, 0, 0))],
        "Knee_L": [(0, (0, 0, 0)), (0.3, (72, 0, 0)), (0.55, (8, 0, 0)),
                   (0.8, (22, 0, 0)), (1.0, (64, 0, 0)), (1.2, (0, 0, 0))],
        "Knee_R": [(0, (0, 0, 0)), (0.3, (72, 0, 0)), (0.55, (8, 0, 0)),
                   (0.8, (22, 0, 0)), (1.0, (64, 0, 0)), (1.2, (0, 0, 0))],
        "Ankle_L": [(0, (0, 0, 0)), (0.3, (-34, 0, 0)), (0.55, (38, 0, 0)),
                    (0.8, (18, 0, 0)), (1.0, (-28, 0, 0)), (1.2, (0, 0, 0))],
        "Ankle_R": [(0, (0, 0, 0)), (0.3, (-34, 0, 0)), (0.55, (38, 0, 0)),
                    (0.8, (18, 0, 0)), (1.0, (-28, 0, 0)), (1.2, (0, 0, 0))],
        "Toe_L":  [(0, (0, 0, 0)), (0.55, (30, 0, 0)), (1.2, (0, 0, 0))],
        "Toe_R":  [(0, (0, 0, 0)), (0.55, (30, 0, 0)), (1.2, (0, 0, 0))],
        "Shoulder_L": [(0, (0, 0, 4)), (0.3, (36, 0, 10)),
                       (0.55, (-30, 0, 155)), (0.8, (-10, 0, 120)),
                       (1.0, (28, 0, 24)), (1.2, (0, 0, 4))],
        "Shoulder_R": [(0, (0, 0, -4)), (0.3, (36, 0, -10)),
                       (0.55, (-30, 0, -155)), (0.8, (-10, 0, -120)),
                       (1.0, (28, 0, -24)), (1.2, (0, 0, -4))],
        "Elbow_L": [(0, (-8, 0, 0)), (0.3, (-24, 0, 0)), (0.55, (-6, 0, 0)),
                    (1.2, (-8, 0, 0))],
        "Elbow_R": [(0, (-8, 0, 0)), (0.3, (-24, 0, 0)), (0.55, (-6, 0, 0)),
                    (1.2, (-8, 0, 0))],
        "Chest":  [(0, (0, 0, 0)), (0.3, (20, 0, 0)), (0.55, (-8, 0, 0)),
                   (1.0, (16, 0, 0)), (1.2, (0, 0, 0))],
        "Head":   [(0, (0, 0, 0)), (0.3, (-10, 0, 0)), (0.55, (8, 0, 0)),
                   (1.2, (0, 0, 0))],
        "Ear_L":  [(0, (0, 0, 0)), (0.55, (-18, 0, 8)), (1.2, (0, 0, 0))],
        "Ear_R":  [(0, (0, 0, 0)), (0.55, (-18, 0, -8)), (1.2, (0, 0, 0))],
        "Tail_1": [(0, (0, 0, 0)), (0.3, (-18, 0, 0)), (0.55, (26, 0, 0)),
                   (1.2, (0, 0, 0))],
        "Tail_2": [(0, (0, 0, 0)), (0.55, (20, 0, 0)), (1.2, (0, 0, 0))],
        "Tail_3": [(0, (0, 0, 0)), (0.55, (16, 0, 0)), (1.2, (0, 0, 0))],
    }, hips=[(0, (0, 0, 0)), (0.3, (0, -0.20, 0)), (0.55, (0, 0.34, 0)),
             (0.8, (0, 0.10, 0)), (1.0, (0, -0.16, 0)), (1.2, (0, 0, 0))]),
}


def euler_to_quaternion(euler_deg):
    """XYZ Euler angles (degrees) to a glTF quaternion (x, y, z, w)."""
    x, y, z = (math.radians(a) / 2.0 for a in euler_deg)
    qx = np.array([math.sin(x), 0, 0, math.cos(x)])
    qy = np.array([0, math.sin(y), 0, math.cos(y)])
    qz = np.array([0, 0, math.sin(z), math.cos(z)])

    def multiply(a, b):
        ax, ay, az, aw = a
        bx, by, bz, bw = b
        return np.array([
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ])

    q = multiply(multiply(qx, qy), qz)
    return q / np.linalg.norm(q)


# --------------------------------------------------------------------------
# glTF 2.0 binary serialization
# --------------------------------------------------------------------------

class GlbWriter:
    def __init__(self):
        self.bin = bytearray()
        self.buffer_views = []
        self.accessors = []

    def add_view(self, data, target=None):
        while len(self.bin) % 4:
            self.bin.append(0)
        offset = len(self.bin)
        self.bin.extend(data)
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        self.buffer_views.append(view)
        return len(self.buffer_views) - 1

    def add_accessor(self, array, component_type, acc_type, target=None):
        array = np.ascontiguousarray(array)
        view = self.add_view(array.tobytes(), target)
        accessor = {
            "bufferView": view,
            "componentType": component_type,
            "count": int(array.shape[0]),
            "type": acc_type,
            "min": array.min(axis=0).tolist() if array.ndim > 1
                   else [float(array.min())],
            "max": array.max(axis=0).tolist() if array.ndim > 1
                   else [float(array.max())],
        }
        self.accessors.append(accessor)
        return len(self.accessors) - 1


def build_glb(geometry):
    writer = GlbWriter()

    # Embedded images / textures.
    images, textures = [], []
    texture_index = {}
    for key in sorted(TEXTURES):
        view = writer.add_view(TEXTURES[key])
        images.append({"bufferView": view, "mimeType": "image/png",
                       "name": key})
        textures.append({"source": len(images) - 1, "sampler": 0})
        texture_index[key] = len(textures) - 1

    materials, material_index = [], {}
    for name in sorted(MATERIALS):
        tex_key, factor, roughness, metallic, emissive = MATERIALS[name]
        materials.append({
            "name": name,
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": texture_index[tex_key]},
                "baseColorFactor": factor,
                "roughnessFactor": roughness,
                "metallicFactor": metallic,
            },
            "emissiveFactor": emissive,
        })
        material_index[name] = len(materials) - 1

    # One mesh, one primitive per material (keeps mobile draw calls low).
    primitives = []
    for name in sorted(geometry.parts):
        part = geometry.parts[name]
        pos = np.array(part["pos"], dtype=np.float32)
        primitives.append({
            "attributes": {
                "POSITION": writer.add_accessor(pos, 5126, "VEC3", 34962),
                "NORMAL": writer.add_accessor(
                    np.array(part["norm"], dtype=np.float32),
                    5126, "VEC3", 34962),
                "TEXCOORD_0": writer.add_accessor(
                    np.array(part["uv"], dtype=np.float32),
                    5126, "VEC2", 34962),
                "JOINTS_0": writer.add_accessor(
                    np.array(part["joints"], dtype=np.uint8),
                    5121, "VEC4", 34962),
                "WEIGHTS_0": writer.add_accessor(
                    np.array(part["weights"], dtype=np.float32),
                    5126, "VEC4", 34962),
            },
            "indices": writer.add_accessor(
                np.array(part["indices"], dtype=np.uint32),
                5125, "SCALAR", 34963),
            "material": material_index[name],
        })

    # Inverse bind matrices (column-major, translation-only bind pose).
    ibm = []
    for _, _, pos in JOINT_DEFS:
        matrix = np.eye(4)
        matrix[:3, 3] = -np.array(pos)
        ibm.append(matrix.T.ravel())  # column-major flattening
    ibm_accessor = writer.add_accessor(
        np.array(ibm, dtype=np.float32), 5126, "MAT4")

    # Nodes: joints first, then the skinned mesh node.
    children = {name: [] for name, _, _ in JOINT_DEFS}
    for name, parent, _ in JOINT_DEFS:
        if parent:
            children[parent].append(JOINT_INDEX[name])
    nodes = []
    for name, parent, pos in JOINT_DEFS:
        local = np.array(pos) - (JOINT_POS[parent] if parent else 0.0)
        node = {"name": name, "translation": local.tolist()}
        if children[name]:
            node["children"] = children[name]
        nodes.append(node)
    mesh_node = len(nodes)
    nodes.append({"name": "Character", "mesh": 0, "skin": 0})

    # Animation samplers and channels.
    animations = []
    for clip_name, data in ANIMATIONS.items():
        samplers, channels = [], []

        def add_channel(joint, path, times, values, acc_type):
            time_acc = writer.add_accessor(
                np.array(times, dtype=np.float32), 5126, "SCALAR")
            value_acc = writer.add_accessor(
                np.array(values, dtype=np.float32), 5126, acc_type)
            samplers.append({"input": time_acc, "output": value_acc,
                             "interpolation": "LINEAR"})
            channels.append({
                "sampler": len(samplers) - 1,
                "target": {"node": JOINT_INDEX[joint], "path": path},
            })

        for joint, keys in data["rotations"].items():
            quats, previous = [], None
            for _, euler in keys:
                q = euler_to_quaternion(euler)
                if previous is not None and np.dot(q, previous) < 0:
                    q = -q
                quats.append(q)
                previous = q
            add_channel(joint, "rotation", [t for t, _ in keys], quats,
                        "VEC4")
        hips_base = JOINT_POS["Hips"]
        add_channel(
            "Hips", "translation", [t for t, _ in data["hips"]],
            [hips_base + np.array(offset) for _, offset in data["hips"]],
            "VEC3")
        animations.append({"name": clip_name, "samplers": samplers,
                           "channels": channels})

    gltf = {
        "asset": {"version": "2.0", "generator": "glb-gim example"},
        "scene": 0,
        "scenes": [{"nodes": [mesh_node, JOINT_INDEX["Root"]]}],
        "nodes": nodes,
        "meshes": [{"name": "Character", "primitives": primitives}],
        "skins": [{
            "name": "Skeleton",
            "joints": list(range(len(JOINT_DEFS))),
            "skeleton": JOINT_INDEX["Root"],
            "inverseBindMatrices": ibm_accessor,
        }],
        "materials": materials,
        "textures": textures,
        "images": images,
        "samplers": [{"magFilter": 9729, "minFilter": 9987,
                      "wrapS": 10497, "wrapT": 10497}],
        "animations": animations,
        "accessors": writer.accessors,
        "bufferViews": writer.buffer_views,
        "buffers": [{"byteLength": len(writer.bin)}],
    }

    json_chunk = json.dumps(gltf).encode("utf-8")
    json_chunk += b" " * (-len(json_chunk) % 4)
    bin_chunk = bytes(writer.bin)
    bin_chunk += b"\x00" * (-len(bin_chunk) % 4)
    total = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)
    return b"".join([
        struct.pack("<III", 0x46546C67, 2, total),          # glTF, v2, length
        struct.pack("<II", len(json_chunk), 0x4E4F534A),    # JSON chunk
        json_chunk,
        struct.pack("<II", len(bin_chunk), 0x004E4942),     # BIN chunk
        bin_chunk,
    ])


def validate_glb(data):
    """Re-read the serialized file and check the structural invariants."""
    magic, version, length = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and version == 2 and length == len(data)
    offset, gltf, bin_length = 12, None, None
    while offset < len(data):
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        if chunk_type == 0x4E4F534A:
            gltf = json.loads(data[offset + 8: offset + 8 + chunk_len])
        elif chunk_type == 0x004E4942:
            bin_length = chunk_len
        offset += 8 + chunk_len
    assert gltf is not None and bin_length >= gltf["buffers"][0]["byteLength"]
    assert len(gltf["skins"][0]["joints"]) == 31
    assert [a["name"] for a in gltf["animations"]] == \
        ["Idle", "Walk", "Run", "Wave", "Jump"]
    for accessor in gltf["accessors"]:
        assert "min" in accessor and "max" in accessor
    return gltf


def main():
    geometry = build_geometry()
    data = build_glb(geometry)
    gltf = validate_glb(data)
    assert len(data) < 1_000_000, f"GLB too large: {len(data)} bytes"

    out_glb = Path.cwd() / "rigged_character.glb"
    out_zip = Path.cwd() / "rigged_character_glb.zip"
    out_glb.write_bytes(data)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("rigged_character.glb", data)

    triangles = sum(len(p["indices"]) // 3 for p in geometry.parts.values())
    vertices = sum(len(p["pos"]) for p in geometry.parts.values())
    print(f"Wrote {out_glb} ({len(data) / 1024:.1f} KB)")
    print(f"Wrote {out_zip} ({out_zip.stat().st_size / 1024:.1f} KB)")
    print(f"Vertices: {vertices}, triangles: {triangles}, "
          f"joints: {len(gltf['skins'][0]['joints'])}, "
          f"materials: {len(gltf['materials'])}, "
          f"embedded images: {len(gltf['images'])}")
    print("Animations:", ", ".join(a["name"] for a in gltf["animations"]))


if __name__ == "__main__":
    main()
