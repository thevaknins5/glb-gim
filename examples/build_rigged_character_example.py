#!/usr/bin/env python3
"""Example: rigged tiger character built with glb-gim.
Created by Israel Vaknin (@thevaknins5), Devforev. MIT License.
"""
#!/usr/bin/env python3
"""Build moti-tiger-v3.glb: stocky big-head tiger matching Israel's in-city character.
Pure Python + NumPy + Pillow. Writes glTF 2.0 binary directly (struct/json).
Skill: ~/workspace/custom-skills/glb_character_rig/SKILL.md (31 joints).
Axes: Y up, +Z forward, meters, soles exactly on y=0. Target < ~1 MB.
Proportions from reference photo: head ~29% of height, wide torso, short thick
arms/legs, orange chest with white ab spots, round Play buckle, baggy blue pants.
"""
import json, math, struct, io, os, zipfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

OUT = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- joints (31)
# name, parent, local translation. World height ~1.37 m (chibi/stocky).
JOINTS = [
    ("Root",        None,          (0.00, 0.00, 0.00)),
    ("Hips",        "Root",        (0.00, 0.56, 0.00)),
    ("Spine",       "Hips",        (0.00, 0.10, 0.00)),
    ("Spine2",      "Spine",       (0.00, 0.09, 0.00)),
    ("Chest",       "Spine2",      (0.00, 0.09, 0.00)),
    ("Neck",        "Chest",       (0.00, 0.10, 0.00)),
    ("Head",        "Neck",        (0.00, 0.07, 0.00)),
    ("Jaw",         "Head",        (0.00, -0.10, 0.07)),
    ("Ear_L",       "Head",        (0.145, 0.16, -0.01)),
    ("Ear_R",       "Head",        (-0.145, 0.16, -0.01)),
    ("Clavicle_L",  "Chest",       (0.09, 0.06, 0.00)),
    ("Shoulder_L",  "Clavicle_L",  (0.17, 0.01, 0.00)),
    ("Elbow_L",     "Shoulder_L",  (0.075, -0.23, 0.00)),
    ("Wrist_L",     "Elbow_L",     (0.025, -0.185, 0.00)),
    ("Hand_L",      "Wrist_L",     (0.005, -0.085, 0.005)),
    ("Clavicle_R",  "Chest",       (-0.09, 0.06, 0.00)),
    ("Shoulder_R",  "Clavicle_R",  (-0.17, 0.01, 0.00)),
    ("Elbow_R",     "Shoulder_R",  (-0.075, -0.23, 0.00)),
    ("Wrist_R",     "Elbow_R",     (-0.025, -0.185, 0.00)),
    ("Hand_R",      "Wrist_R",     (-0.005, -0.085, 0.005)),
    ("Hip_L",       "Hips",        (0.115, -0.045, 0.00)),
    ("Knee_L",      "Hip_L",       (0.01, -0.185, 0.01)),
    ("Ankle_L",     "Knee_L",      (0.01, -0.21, -0.01)),
    ("Toe_L",       "Ankle_L",     (0.00, -0.065, 0.135)),
    ("Hip_R",       "Hips",        (-0.115, -0.045, 0.00)),
    ("Knee_R",      "Hip_R",       (-0.01, -0.185, 0.01)),
    ("Ankle_R",     "Knee_R",      (-0.01, -0.21, -0.01)),
    ("Toe_R",       "Ankle_R",     (0.00, -0.065, 0.135)),
    ("Tail_1",      "Hips",        (0.00, 0.03, -0.15)),
    ("Tail_2",      "Tail_1",      (0.01, -0.07, -0.17)),
    ("Tail_3",      "Tail_2",      (0.04, 0.09, -0.13)),
]
assert len(JOINTS) == 31
JIDX = {n: i for i, (n, _, _) in enumerate(JOINTS)}
WORLD = {}
for name, parent, t in JOINTS:
    WORLD[name] = np.array(t, float) + (WORLD[parent] if parent else 0.0)

def W(*pairs):
    js = [JIDX[n] for n, _ in pairs] + [0] * (4 - len(pairs))
    ws = [w for _, w in pairs] + [0.0] * (4 - len(pairs))
    s = sum(ws)
    return js[:4], [w / s for w in ws[:4]]

def blend_w(a, b, t):
    d = {}
    for n, w in a: d[n] = d.get(n, 0.0) + w * (1 - t)
    for n, w in b: d[n] = d.get(n, 0.0) + w * t
    items = sorted(d.items(), key=lambda kv: -kv[1])[:4]
    return [(n, w) for n, w in items if w > 1e-4] or [items[0]]

def smooth_rings(rings, subdiv=2):
    if len(rings) < 3 or subdiv < 2:
        return rings
    out = []
    ext = [rings[0]] + list(rings) + [rings[-1]]
    for i in range(len(rings) - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        for k in range(subdiv):
            t = k / subdiv; t2, t3 = t * t, t * t * t
            def cr(a, b, c, d):
                return 0.5 * ((2 * b) + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t2
                              + (-a + 3 * b - 3 * c + d) * t3)
            center = tuple(cr(p0[0][j], p1[0][j], p2[0][j], p3[0][j]) for j in range(3))
            ra = max(0.004, cr(p0[1], p1[1], p2[1], p3[1]))
            rb = max(0.004, cr(p0[2], p1[2], p2[2], p3[2]))
            out.append((center, ra, rb, blend_w(p1[3], p2[3], t)))
    out.append(rings[-1])
    return out

# ---------------------------------------------------------------- geometry
class Part:
    """One material's geometry. groups: (tri_start, tri_end, [ref points]) used by
    ensure_outward_winding — a tri must face away from its nearest ref point."""
    def __init__(self, material):
        self.material = material
        self.pos, self.uv, self.joints, self.weights, self.idx = [], [], [], [], []
        self.groups = []
    def add_vert(self, p, uv, wspec):
        j, w = W(*wspec)
        self.pos.append(np.asarray(p, float)); self.uv.append(uv)
        self.joints.append(j); self.weights.append(w)
        return len(self.pos) - 1
    def group(self, refs):
        start = len(self.idx) // 3
        refs = [np.asarray(r, float) for r in refs]
        return lambda: self.groups.append((start, len(self.idx) // 3, refs))

PARTS = []
def part(mat):
    p = Part(mat); PARTS.append(p); return p

def _frames(centers, hint):
    n = len(centers); frames = []
    a = np.array(hint, float); a /= np.linalg.norm(a)
    for i in range(n):
        if i == 0: tan = centers[1] - centers[0]
        elif i == n - 1: tan = centers[-1] - centers[-2]
        else: tan = centers[i + 1] - centers[i - 1]
        tan = tan / np.linalg.norm(tan)
        a = a - tan * np.dot(a, tan)
        if np.linalg.norm(a) < 1e-6:
            a = np.cross(tan, [0, 0, 1.0])
        a = a / np.linalg.norm(a)
        frames.append((a.copy(), np.cross(tan, a)))
    return frames

def loft(p, rings, seg=16, cap_start=True, cap_end=True, u_rep=1.0, v_scale=1.0,
         ang0=0.0, ang1=2 * math.pi, hint=(1, 0, 0), smooth=2):
    """rings: (center, ra, rb, wspec). Elliptical tube / open shell loft."""
    rings = smooth_rings(rings, smooth)
    centers = [np.array(r[0], float) for r in rings]
    done = p.group(centers)
    frames = _frames(centers, hint)
    cols = seg + 1
    vlen = [0.0]
    for i in range(1, len(centers)):
        vlen.append(vlen[-1] + float(np.linalg.norm(centers[i] - centers[i - 1])))
    grid = []
    for i, (c, ra, rb, wspec) in enumerate(rings):
        a, b = frames[i]; row = []
        for j in range(cols):
            th = ang0 + (ang1 - ang0) * j / seg
            pt = centers[i] + a * (math.cos(th) * ra) + b * (math.sin(th) * rb)
            row.append(p.add_vert(pt, (u_rep * j / seg, vlen[i] * v_scale), wspec))
        grid.append(row)
    for i in range(len(rings) - 1):
        for j in range(seg):
            A, B = grid[i][j], grid[i + 1][j]
            C, D = grid[i][j + 1], grid[i + 1][j + 1]
            p.idx += [A, B, C, B, D, C]
    done()
    # caps get their own winding group: ref point stepped inside along the
    # axis, otherwise cap tris (in the ring plane) have no outward signal
    if cap_start:
        tan = centers[1] - centers[0]; tan /= np.linalg.norm(tan)
        done_cap = p.group([centers[0] + tan * 0.05])
        c = p.add_vert(centers[0], (0.5, 0.0), rings[0][3])
        for j in range(seg):
            p.idx += [c, grid[0][j + 1], grid[0][j]]
        done_cap()
    if cap_end:
        tan = centers[-1] - centers[-2]; tan /= np.linalg.norm(tan)
        done_cap = p.group([centers[-1] - tan * 0.05])
        c = p.add_vert(centers[-1], (0.5, vlen[-1] * v_scale), rings[-1][3])
        for j in range(seg):
            p.idx += [c, grid[-1][j], grid[-1][j + 1]]
        done_cap()

def ellipsoid(p, center, radii, wspec, seg=None, rings_n=None, rot=(0, 0, 0)):
    rmax = max(radii)
    if seg is None:      # mobile budget: detail scales with part size
        seg, rings_n = (10, 8) if rmax < 0.032 else (12, 9) if rmax < 0.075 else (18, 12)
    c = np.array(center, float); r = np.array(radii, float)
    done = p.group([c])
    Rx = np.array([[1, 0, 0], [0, math.cos(rot[0]), -math.sin(rot[0])],
                   [0, math.sin(rot[0]), math.cos(rot[0])]])
    Ry = np.array([[math.cos(rot[1]), 0, math.sin(rot[1])], [0, 1, 0],
                   [-math.sin(rot[1]), 0, math.cos(rot[1])]])
    Rz = np.array([[math.cos(rot[2]), -math.sin(rot[2]), 0],
                   [math.sin(rot[2]), math.cos(rot[2]), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx
    grid = []
    for i in range(rings_n + 1):
        phi = math.pi * i / rings_n
        row = []
        for j in range(seg + 1):
            th = 2 * math.pi * j / seg
            d = np.array([math.sin(phi) * math.cos(th), math.cos(phi),
                          math.sin(phi) * math.sin(th)])
            row.append(p.add_vert(c + R @ (d * r), (j / seg, i / rings_n), wspec))
        grid.append(row)
    for i in range(rings_n):
        for j in range(seg):
            A, B = grid[i][j], grid[i + 1][j]
            C, D = grid[i][j + 1], grid[i + 1][j + 1]
            p.idx += [A, C, B, B, C, D]
    done()

def quad_patch(p, center, width, height, wspec, normal=(0, 0, 1), up=(0, 1, 0)):
    c = np.array(center, float); n = np.array(normal, float); n /= np.linalg.norm(n)
    done = p.group([c - n * 0.1])
    u = np.cross(np.array(up, float), n); u /= np.linalg.norm(u)
    v = np.cross(n, u)
    corners = [c - u * width / 2 - v * height / 2, c + u * width / 2 - v * height / 2,
               c + u * width / 2 + v * height / 2, c - u * width / 2 + v * height / 2]
    uvs = [(0, 1), (1, 1), (1, 0), (0, 0)]
    ids = [p.add_vert(corners[i], uvs[i], wspec) for i in range(4)]
    p.idx += [ids[0], ids[1], ids[2], ids[0], ids[2], ids[3]]
    done()

def tube_between(p, a, b, r0, r1, wspec_a, wspec_b, seg=16, u_rep=1.15, hint=(0, 0, 1),
                 cap_start=False, cap_end=False, bulge=0.0, rb_scale=1.0):
    a, b = np.array(a, float), np.array(b, float)
    rings = []
    for i in range(5):
        t = i / 4
        wt = min(1.0, max(0.0, (t - 0.3) / 0.4)); wt = wt * wt * (3 - 2 * wt)
        r = r0 + (r1 - r0) * (t * t * (3 - 2 * t)) + bulge * math.sin(math.pi * t)
        rings.append((tuple(a + (b - a) * t), r, r * rb_scale, blend_w(wspec_a, wspec_b, wt)))
    loft(p, rings, seg=seg, u_rep=u_rep, v_scale=2.0, hint=hint,
         cap_start=cap_start, cap_end=cap_end, smooth=1)

def curved_patch(p, center, axis, radius, half_angle, height, wspec, cols=8, rows=3):
    """Tattoo patch wrapped on a limb cylinder, facing +Z at its centre."""
    c = np.array(center, float); ax = np.array(axis, float); ax /= np.linalg.norm(ax)
    done = p.group([c])  # tris face away from the limb axis point
    front = np.array([0.0, 0.0, 1.0]); front -= ax * np.dot(front, ax)
    front /= np.linalg.norm(front)
    side = np.cross(ax, front)
    grid = []
    for i in range(rows + 1):
        row = []
        for j in range(cols + 1):
            ang = -half_angle + 2 * half_angle * j / cols
            dirv = front * math.cos(ang) + side * math.sin(ang)
            pt = c + ax * ((i / rows - 0.5) * height) + dirv * radius
            row.append(p.add_vert(pt, (1 - j / cols, i / rows), wspec))
        grid.append(row)
    for i in range(rows):
        for j in range(cols):
            A, B = grid[i][j], grid[i + 1][j]
            C, D = grid[i][j + 1], grid[i + 1][j + 1]
            p.idx += [A, B, C, B, D, C]
    done()

# ---------------------------------------------------------------- textures
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
def png_bytes(img, quantize=True):
    if quantize and img.mode == "RGB":   # palette PNG: much smaller on mobile
        img = img.quantize(colors=128, method=Image.MEDIANCUT)
    buf = io.BytesIO(); img.save(buf, "PNG", optimize=True); return buf.getvalue()

def tex_fur(size=256, base=(250, 158, 52), spacing=74, width=9, seed=7):
    """Tapered soft tiger stripes, tiles in U. Low grain -> small PNG (v3)."""
    img = Image.new("RGB", (size, size), base)
    d = ImageDraw.Draw(img)
    for y in range(size):
        f = 1.0 + 0.025 * math.sin(y / size * 2 * math.pi)
        d.line([(0, y), (size, y)], fill=tuple(min(255, int(c * f)) for c in base))
    stripes = Image.new("L", (size, size), 0)
    sd = ImageDraw.Draw(stripes)
    rng = np.random.default_rng(seed)
    for sx in range(-spacing + 27, size + spacing, spacing):  # keep face centre clear
        left, right = [], []
        phase = rng.uniform(0, 6.28)
        for y in range(-10, size + 11, 8):
            cx = sx + 8 * math.sin(y / 46.0 + phase)
            w = width * (0.35 + 0.65 * math.sin(math.pi * (y + 10) / (size + 20)) ** 0.7)
            left.append((cx - w / 2, y)); right.append((cx + w / 2, y))
        sd.polygon(left + right[::-1], fill=235)
    stripes = stripes.filter(ImageFilter.GaussianBlur(1.4))
    img = Image.composite(Image.new("RGB", (size, size), (48, 32, 22)), img, stripes)
    return png_bytes(img)

def tex_weave(size, base, line):
    img = Image.new("RGB", (size, size), base)
    d = ImageDraw.Draw(img)
    for i in range(0, size, 4):
        d.line([(i, 0), (i, size)], fill=line, width=1)
    return png_bytes(img.filter(ImageFilter.GaussianBlur(0.6)))

def tex_buckle(size=256):
    """Round buckle like the reference: dark disc, gold ring, white Play
    triangle, VibePlay3D text under it. Transparent corners (alpha MASK)."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.ellipse([6, 6, size - 7, size - 7], fill=(38, 40, 48, 255),
              outline=(212, 160, 32, 255), width=10)
    cx, cy, r = size / 2, size / 2 - 18, 52
    d.polygon([(cx - r * 0.62, cy - r), (cx - r * 0.62, cy + r), (cx + r * 0.95, cy)],
              fill=(250, 250, 250, 255))
    f = ImageFont.truetype(FONT, 30)
    bb = d.textbbox((0, 0), "VibePlay3D", font=f)
    d.text(((size - (bb[2] - bb[0])) / 2 - bb[0], size - 62 - bb[1]),
           "VibePlay3D", font=f, fill=(212, 160, 32, 255))
    return png_bytes(img, quantize=False)

def tex_tattoo(text):
    img = Image.new("RGBA", (256, 128), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([6, 10, 250, 118], radius=26, fill=(255, 243, 222, 215),
                        outline=(26, 26, 58, 255), width=7)
    fs = 72
    while fs > 10:
        f = ImageFont.truetype(FONT, fs)
        bb = d.textbbox((0, 0), text, font=f)
        if bb[2] - bb[0] <= 224 and bb[3] - bb[1] <= 88:
            break
        fs -= 2
    bb = d.textbbox((0, 0), text, font=f)
    d.text(((256 - (bb[2] - bb[0])) / 2 - bb[0],
            (128 - (bb[3] - bb[1])) / 2 - bb[1]), text, font=f, fill=(26, 26, 58, 255))
    return png_bytes(img, quantize=False)

TEXTURES = {
    "fur":    tex_fur(),
    "shirt":  tex_weave(128, (252, 252, 250), (243, 243, 239)),
    "pants":  tex_weave(128, (38, 96, 214), (34, 88, 198)),
    "buckle": tex_buckle(),
    "tat_shani": tex_tattoo("Shani"),
    "tat_vibe":  tex_tattoo("VibePlay3D"),
    "tat_cash":  tex_tattoo("CashQAI"),
}

# name, texture-or-None, baseColorFactor, metallic, roughness, doubleSided, alphaMask
MATERIALS = [
    ("fur_orange", "fur",    [1, 1, 1, 1],          0.0, 0.85, False, False),
    ("fur_cream",  None,     [0.99, 0.96, 0.90, 1], 0.0, 0.85, False, False),
    ("shirt",      "shirt",  [1, 1, 1, 1],          0.0, 0.80, True,  False),
    ("pants",      "pants",  [1, 1, 1, 1],          0.0, 0.75, False, False),
    ("belt",       None,     [0.23, 0.24, 0.28, 1], 0.1, 0.55, False, False),
    ("buckle",     "buckle", [1, 1, 1, 1],          0.55, 0.35, True, True),
    ("shoe",       None,     [0.42, 0.27, 0.17, 1], 0.0, 0.45, False, False),
    ("bow_blue",   None,     [0.55, 0.78, 0.98, 1], 0.0, 0.55, False, False),
    ("eye_white",  None,     [1, 1, 1, 1],          0.0, 0.22, False, False),
    ("iris",       None,     [0.08, 0.06, 0.06, 1], 0.0, 0.18, False, False),
    ("dark",       None,     [0.07, 0.05, 0.05, 1], 0.0, 0.40, False, False),
    ("nose",       None,     [0.88, 0.45, 0.48, 1], 0.0, 0.35, False, False),
    ("tat_shani",  "tat_shani", [1, 1, 1, 1],       0.0, 0.85, True,  True),
    ("tat_vibe",   "tat_vibe",  [1, 1, 1, 1],       0.0, 0.85, True,  True),
    ("tat_cash",   "tat_cash",  [1, 1, 1, 1],       0.0, 0.85, True,  True),
    ("sole",       None,     [0.16, 0.11, 0.08, 1], 0.0, 0.70, False, False),
]
MAT = {m[0]: i for i, m in enumerate(MATERIALS)}

# ---------------------------------------------------------------- build body
def build_geometry():
    fur, cream, shirt, pants = part(MAT["fur_orange"]), part(MAT["fur_cream"]), \
        part(MAT["shirt"]), part(MAT["pants"])
    belt, buckle, shoe, bow = part(MAT["belt"]), part(MAT["buckle"]), \
        part(MAT["shoe"]), part(MAT["bow_blue"])
    ewhite, iris, dark, nose = part(MAT["eye_white"]), part(MAT["iris"]), \
        part(MAT["dark"]), part(MAT["nose"])
    sole = part(MAT["sole"])

    # ---- torso: wide, short, belly. Orange chest stays exposed (reference).
    torso = [
        ((0, 0.50, 0.000), 0.185, 0.126, [("Hips", 1)]),
        ((0, 0.58, 0.005), 0.205, 0.140, [("Hips", .7), ("Spine", .3)]),
        ((0, 0.66, 0.010), 0.202, 0.150, [("Spine", .7), ("Spine2", .3)]),
        ((0, 0.75, 0.008), 0.218, 0.152, [("Spine2", .7), ("Chest", .3)]),
        ((0, 0.84, 0.004), 0.238, 0.156, [("Chest", 1)]),
        ((0, 0.92, 0.000), 0.228, 0.146, [("Chest", .7), ("Neck", .3)]),
        ((0, 0.97, 0.000), 0.165, 0.118, [("Chest", .3), ("Neck", .7)]),
        ((0, 1.00, 0.000), 0.105, 0.092, [("Neck", 1)]),
    ]
    loft(fur, torso, seg=20, u_rep=2.0, v_scale=2.2)
    # white ab spots on the orange chest (the reference's signature)
    for s in (1, -1):
        ellipsoid(cream, (s * 0.082, 0.855, 0.138), (0.056, 0.050, 0.042),
                  [("Chest", 1)])                                   # pecs
        ellipsoid(cream, (s * 0.066, 0.778, 0.146), (0.046, 0.040, 0.036),
                  [("Spine2", .6), ("Chest", .4)])                  # abs row 1
        ellipsoid(cream, (s * 0.060, 0.715, 0.144), (0.040, 0.032, 0.032),
                  [("Spine", .5), ("Spine2", .5)])                  # abs row 2
    # thick short neck
    loft(fur, [((0, 0.92, 0), 0.095, 0.088, [("Neck", 1)]),
               ((0, 1.00, 0.004), 0.088, 0.082, [("Neck", .6), ("Head", .4)]),
               ((0, 1.07, 0.008), 0.082, 0.078, [("Neck", .25), ("Head", .75)])],
         seg=16, u_rep=2.0, v_scale=2.2)

    # ---- open white shirt: single open shell, doubleSided, wide front gap
    gap = math.radians(31)
    shirt_rings = [
        ((0, 0.600, 0.002), 0.230, 0.174, [("Spine", .8), ("Spine2", .2)]),
        ((0, 0.70, 0.006), 0.234, 0.178, [("Spine2", .8), ("Chest", .2)]),
        ((0, 0.79, 0.004), 0.256, 0.182, [("Chest", 1)]),
        ((0, 0.88, 0.000), 0.262, 0.176, [("Chest", 1)]),
        ((0, 0.95, 0.000), 0.228, 0.156, [("Chest", .5), ("Neck", .5)]),
        ((0, 1.00, 0.000), 0.150, 0.122, [("Neck", 1)]),
    ]
    loft(shirt, shirt_rings, seg=22, cap_start=False, cap_end=False,
         ang0=-math.pi / 2 + gap, ang1=-math.pi / 2 - gap + 2 * math.pi,
         u_rep=2.0, v_scale=2.2)
    for s in (1, -1):  # rolled lapel edges
        edge = []
        for (c, ra, rb, ws) in shirt_rings:
            th = -math.pi / 2 + s * gap
            edge.append(((math.cos(th) * (ra + 0.001), c[1],
                          -math.sin(th) * (rb + 0.001) + c[2]), 0.009, 0.009, ws))
        loft(shirt, edge, seg=10, u_rep=1.0, v_scale=2.2, hint=(0, 0, 1))
    ellipsoid(shirt, (0, 0.995, -0.008), (0.138, 0.024, 0.116),
              [("Chest", .4), ("Neck", .6)])  # collar

    # ---- pelvis (baggy pants) + belt + round Play buckle
    ellipsoid(pants, (0, 0.540, 0.002), (0.220, 0.145, 0.154), [("Hips", 1)])
    loft(belt, [((0, 0.612, 0.004), 0.224, 0.168, [("Hips", .6), ("Spine", .4)]),
                ((0, 0.645, 0.005), 0.227, 0.170, [("Hips", .5), ("Spine", .5)]),
                ((0, 0.678, 0.004), 0.223, 0.167, [("Spine", .8), ("Spine2", .2)])],
         seg=20, cap_start=False, cap_end=False, u_rep=3.0, v_scale=2.2)
    quad_patch(buckle, (0, 0.642, 0.176), 0.126, 0.126,
               [("Hips", .5), ("Spine", .5)])

    # ---- head: big and round (reference), white cheek puffs, small ears
    HW = [("Head", 1)]
    ellipsoid(fur, (0, 1.13, 0.010), (0.205, 0.195, 0.185), HW, seg=21, rings_n=15)
    for s in (1, -1):
        ellipsoid(cream, (s * 0.174, 1.072, 0.055), (0.082, 0.090, 0.080),
                  [("Head", .85), ("Jaw", .15)])                    # cheek puff
        # ears weighted to Ear joints so they can flop/twitch
        EW = [(f"Ear_{'L' if s > 0 else 'R'}", .8), ("Head", .2)]
        ellipsoid(fur, (s * 0.150, 1.298, -0.010), (0.066, 0.070, 0.036), EW,
                  rot=(0, 0, s * -0.22))
        ellipsoid(cream, (s * 0.150, 1.298, 0.020), (0.042, 0.048, 0.016), EW,
                  rot=(0, 0, s * -0.22))                            # white inner ear
        # eyes: big, dark and shiny like the reference
        ellipsoid(ewhite, (s * 0.076, 1.162, 0.163), (0.043, 0.051, 0.030), HW)
        ellipsoid(iris, (s * 0.076, 1.160, 0.188), (0.031, 0.039, 0.018), HW)
        ellipsoid(ewhite, (s * 0.064, 1.180, 0.203), (0.009, 0.011, 0.005), HW)
        ellipsoid(ewhite, (s * 0.088, 1.144, 0.203), (0.005, 0.006, 0.004), HW)
        ellipsoid(dark, (s * 0.078, 1.242, 0.156), (0.040, 0.006, 0.011), HW,
                  rot=(0, 0, s * -0.10))                             # brow
        # cheek stripes (thin, front only z>0)
        ellipsoid(dark, (s * 0.150, 1.170, 0.118), (0.010, 0.036, 0.012), HW,
                  rot=(0.2, 0, s * -0.85))
        ellipsoid(dark, (s * 0.168, 1.105, 0.098), (0.009, 0.030, 0.011), HW,
                  rot=(0.2, 0, s * -1.15))
        for wy, wz, dy in [(1.045, 0.185, 0.016), (1.030, 0.190, 0.0),
                           (1.015, 0.185, -0.016)]:                 # whiskers
            tube_between(cream, (s * 0.060, wy, wz), (s * 0.235, wy + dy, wz - 0.040),
                         0.0018, 0.0010, HW, HW, seg=6)
    # forehead stripes
    for sx, rz in [(0, 0), (0.062, -0.35), (-0.062, 0.35)]:
        ellipsoid(dark, (sx, 1.285, 0.128), (0.010, 0.038, 0.012), HW,
                  rot=(0.35, 0, rz))
    # muzzle + jaw-weighted chin (Jaw animation moves it)
    ellipsoid(cream, (0, 1.032, 0.148), (0.096, 0.066, 0.072),
              [("Head", .7), ("Jaw", .3)])
    ellipsoid(cream, (0, 0.976, 0.126), (0.058, 0.037, 0.050),
              [("Head", .25), ("Jaw", .75)])
    ellipsoid(nose, (0, 1.086, 0.212), (0.036, 0.023, 0.021), HW)
    for s in (1, -1):
        ellipsoid(dark, (s * 0.016, 1.080, 0.230), (0.008, 0.006, 0.005), HW)
        tube_between(dark, (0, 1.042, 0.216), (s * 0.038, 1.028, 0.202),
                     0.0035, 0.0030, [("Head", .5), ("Jaw", .5)],
                     [("Head", .5), ("Jaw", .5)], seg=6)            # mouth
    tube_between(dark, (0, 1.066, 0.222), (0, 1.042, 0.216), 0.0035, 0.0035,
                 HW, [("Head", .5), ("Jaw", .5)], seg=6)            # philtrum

    # ---- arms: short and thick, puffy white sleeves, cream paws
    for side, s in (("L", 1), ("R", -1)):
        sh, el, wr = WORLD[f"Shoulder_{side}"], WORLD[f"Elbow_{side}"], WORLD[f"Wrist_{side}"]
        hd = WORLD[f"Hand_{side}"]
        CW = [(f"Clavicle_{side}", .2), (f"Shoulder_{side}", .8)]
        SW = [(f"Shoulder_{side}", 1)]
        EW = [(f"Elbow_{side}", 1)]
        WW = [(f"Wrist_{side}", .6), (f"Hand_{side}", .4)]
        ellipsoid(fur, sh + [s * 0.010, 0.010, 0], (0.098, 0.096, 0.098), CW)
        tube_between(fur, sh, el + (el - sh) * 0.10, 0.088, 0.070, SW,
                     [(f"Shoulder_{side}", .4), (f"Elbow_{side}", .6)],
                     seg=16, bulge=0.013)
        ellipsoid(fur, el, (0.068, 0.068, 0.068),
                  [(f"Shoulder_{side}", .3), (f"Elbow_{side}", .7)])
        tube_between(fur, el - (wr - el) * 0.18, wr, 0.072, 0.056,
                     [(f"Elbow_{side}", .7), (f"Wrist_{side}", .3)], WW,
                     seg=16, bulge=0.010)
        # puffy short sleeve + folded hem (reference: big white shoulder caps)
        ellipsoid(shirt, sh + [s * 0.018, 0.038, 0], (0.126, 0.112, 0.126), CW)
        sl_a = sh + np.array([s * 0.010, 0.045, 0])
        sl_b = sh + (el - sh) * 0.44
        tube_between(shirt, sl_a, sl_b, 0.122, 0.102, SW, SW, seg=16, cap_start=True)
        tube_between(shirt, sl_b - (el - sh) * 0.04, sl_b + (el - sh) * 0.05,
                     0.104, 0.096, SW, SW, seg=16)
        # cream paw, finger bumps, thumb (Hand joint)
        ellipsoid(cream, wr + [0, -0.020, 0.004], (0.052, 0.055, 0.046), WW)
        hand_c = hd + np.array([0, 0.012, 0.008])
        ellipsoid(cream, hand_c, (0.056, 0.070, 0.046), [(f"Hand_{side}", 1)])
        for fx in (-0.032, 0.0, 0.032):
            ellipsoid(cream, hand_c + [fx, -0.062, 0.016], (0.017, 0.026, 0.018),
                      [(f"Hand_{side}", 1)])
        ellipsoid(cream, hand_c + [-s * 0.050, -0.020, 0.026], (0.018, 0.030, 0.018),
                  [(f"Hand_{side}", 1)], rot=(0, 0, s * 0.5))
    # tattoos: only the three app logos (curved onto the arm, front)
    curved_patch(part(MAT["tat_shani"]), (0.352, 0.585, 0), (0.025, -0.185, 0),
                 0.075, 0.88, 0.068, [("Elbow_L", .55), ("Wrist_L", .45)])
    curved_patch(part(MAT["tat_cash"]), (-0.352, 0.585, 0), (-0.025, -0.185, 0),
                 0.075, 0.88, 0.068, [("Elbow_R", .55), ("Wrist_R", .45)])
    curved_patch(part(MAT["tat_vibe"]), (0.334, 0.698, 0), (0.075, -0.23, 0),
                 0.083, 0.88, 0.060, [("Shoulder_L", .45), ("Elbow_L", .55)])

    # ---- legs: baggy bright-blue pants cropped above the ankle, loafers
    for side, s in (("L", 1), ("R", -1)):
        hip, knee, ank = WORLD[f"Hip_{side}"], WORLD[f"Knee_{side}"], WORLD[f"Ankle_{side}"]
        HW2, KW, AW = [(f"Hip_{side}", 1)], [(f"Knee_{side}", 1)], [(f"Ankle_{side}", 1)]
        loft(pants, [
            ((s * 0.115, 0.575, 0), 0.138, 0.140, [("Hips", .6), (f"Hip_{side}", .4)]),
            ((s * 0.122, 0.470, 0.004), 0.133, 0.135, HW2),
            ((s * 0.127, 0.380, 0.008), 0.124, 0.127,
             [(f"Hip_{side}", .65), (f"Knee_{side}", .35)]),
            ((s * 0.130, 0.300, 0.006), 0.118, 0.121,
             [(f"Hip_{side}", .35), (f"Knee_{side}", .65)]),
            ((s * 0.133, 0.220, 0.002), 0.114, 0.117,
             [(f"Knee_{side}", .7), (f"Ankle_{side}", .3)]),
            ((s * 0.135, 0.165, 0), 0.112, 0.115, AW),               # cuff
        ], seg=16, u_rep=2.0, v_scale=2.2)
        loft(pants, [((s * 0.135, 0.185, 0), 0.117, 0.120, AW),
                     ((s * 0.135, 0.150, 0), 0.116, 0.119, AW)],
             seg=16, cap_start=False, cap_end=False, u_rep=2.0, v_scale=2.2,
             smooth=1)                                               # cuff band
        # striped ankle fur between cuff and shoe (reference)
        tube_between(fur, (s * 0.135, 0.175, 0), (s * 0.135, 0.075, 0.005),
                     0.052, 0.047, AW, AW, seg=16)
        x = ank[0]
        TW = [(f"Ankle_{side}", .35), (f"Toe_{side}", .65)]
        ellipsoid(sole, (x, 0.018, 0.048), (0.070, 0.018, 0.148), AW)   # sole y=0
        ellipsoid(shoe, (x, 0.066, 0.032), (0.071, 0.056, 0.140), AW)
        ellipsoid(shoe, (x, 0.056, 0.130), (0.063, 0.043, 0.062), TW)   # toe cap
        ellipsoid(shoe, (x, 0.100, -0.042), (0.061, 0.036, 0.056), AW)  # heel cup
        ellipsoid(cream, (x, 0.108, 0.010), (0.043, 0.017, 0.062), AW)  # sock
        for bs in (1, -1):  # small light-blue bow, shoes only
            ellipsoid(bow, (x + bs * 0.030, 0.104, 0.112), (0.030, 0.013, 0.019),
                      TW, rot=(0, bs * 0.35, bs * 0.45))
        ellipsoid(bow, (x, 0.104, 0.114), (0.014, 0.013, 0.014), TW)

    # ---- tail: thick, striped, curving up behind
    loft(fur, [
        ((0.00, 0.580, -0.140), 0.056, 0.056, [("Hips", .4), ("Tail_1", .6)]),
        ((0.00, 0.505, -0.295), 0.051, 0.051, [("Tail_1", .7), ("Tail_2", .3)]),
        ((0.02, 0.480, -0.415), 0.046, 0.046, [("Tail_1", .3), ("Tail_2", .7)]),
        ((0.06, 0.555, -0.500), 0.041, 0.041, [("Tail_2", .7), ("Tail_3", .3)]),
        ((0.09, 0.675, -0.520), 0.035, 0.035, [("Tail_2", .3), ("Tail_3", .7)]),
        ((0.10, 0.780, -0.480), 0.027, 0.027, [("Tail_3", 1)]),
    ], seg=16, u_rep=1.0, v_scale=3.0, hint=(1, 0, 0))
    for (c0, c1, r0, r1, ws) in [
            ((0.008, 0.488, -0.365), (0.016, 0.482, -0.405), 0.049, 0.047,
             [("Tail_1", .45), ("Tail_2", .55)]),
            ((0.042, 0.520, -0.478), (0.060, 0.556, -0.500), 0.043, 0.041,
             [("Tail_2", .75), ("Tail_3", .25)]),
            ((0.082, 0.640, -0.522), (0.090, 0.685, -0.518), 0.037, 0.035,
             [("Tail_2", .35), ("Tail_3", .65)])]:
        loft(dark, [(c0, r0, r0, ws), (c1, r1, r1, ws)], seg=16, u_rep=1.0,
             v_scale=3.0, hint=(1, 0, 0), cap_start=False, cap_end=False, smooth=1)
    loft(dark, [
        ((0.095, 0.720, -0.505), 0.033, 0.033, [("Tail_2", .2), ("Tail_3", .8)]),
        ((0.10, 0.800, -0.475), 0.025, 0.025, [("Tail_3", 1)]),
        ((0.105, 0.865, -0.440), 0.013, 0.013, [("Tail_3", 1)]),
    ], seg=16, u_rep=1.0, v_scale=3.0, hint=(1, 0, 0))

# ---------------------------------------------------------------- animations
def quat_euler(x, y, z):
    qx = (math.sin(x / 2), 0, 0, math.cos(x / 2))
    qy = (0, math.sin(y / 2), 0, math.cos(y / 2))
    qz = (0, 0, math.sin(z / 2), math.cos(z / 2))
    def mul(a, b):
        ax, ay, az, aw = a; bx, by, bz, bw = b
        return (aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
                aw * bw - ax * bx - ay * by - az * bz)
    return mul(qx, mul(qy, qz))

def sampled(duration, n, fn):
    times = [duration * i / n for i in range(n + 1)]
    tracks = {}
    for i in range(n + 1):
        for joint, val in fn(i / n).items():
            tracks.setdefault(joint, []).append(val)
    return times, tracks

def anim_idle(ph):
    a = ph * 2 * math.pi; s = math.sin(a)
    twitch = max(0.0, math.sin(a * 2 + 1.0)) ** 8 * 0.18  # occasional ear twitch
    return {
        "Hips_t": (0, 0.005 * s, 0),
        "Spine": (0.015 * s, 0, 0), "Spine2": (0.02 * s, 0, 0),
        "Chest": (0.03 * s, 0, 0),
        "Head": (0.02 * s, 0.06 * math.sin(a + 1), 0.02 * math.sin(a * 0.5)),
        "Jaw": (0.04 + 0.03 * s, 0, 0),
        "Ear_L": (twitch, 0, 0.04 * s), "Ear_R": (0, 0, -0.04 * s),
        "Clavicle_L": (0, 0, 0.02 * s), "Clavicle_R": (0, 0, -0.02 * s),
        "Shoulder_L": (0.04 * s, 0, 0.05), "Shoulder_R": (0.04 * s, 0, -0.05),
        "Elbow_L": (-0.14 - 0.03 * s, 0, 0), "Elbow_R": (-0.14 - 0.03 * s, 0, 0),
        "Wrist_L": (0.05 * s, 0, 0), "Wrist_R": (0.05 * s, 0, 0),
        "Hand_L": (0.04 * math.sin(a - 0.5), 0, 0),
        "Hand_R": (0.04 * math.sin(a - 0.5), 0, 0),
        "Toe_L": (0.02 * s, 0, 0), "Toe_R": (0.02 * s, 0, 0),
        "Tail_1": (0, 0.18 * s, 0), "Tail_2": (0, 0.22 * math.sin(a - 0.6), 0),
        "Tail_3": (0, 0.26 * math.sin(a - 1.2), 0),
    }

def _gait(ph, swing, knee_amp, arm, bob, lean, elbow_base, ear_flop, jaw):
    a = ph * 2 * math.pi
    sl, sr = math.sin(a), math.sin(a + math.pi)
    kl = knee_amp * max(0.0, math.sin(a - 0.9)) ** 1.2
    kr = knee_amp * max(0.0, math.sin(a + math.pi - 0.9)) ** 1.2
    return {
        "Hips_t": (0, bob * abs(math.cos(a)) - bob * 0.4, 0),
        "Hips": (0, 0.08 * sl, 0.04 * sl),
        "Spine": (lean * 0.4, -0.04 * sl, 0), "Spine2": (lean * 0.3, -0.03 * sl, 0),
        "Chest": (lean, -0.07 * sl, 0), "Head": (-lean * 0.6, 0.05 * sl, 0.02 * sl),
        "Jaw": (jaw + 0.03 * abs(math.cos(a)), 0, 0),
        "Ear_L": (ear_flop * math.sin(a * 2 - 0.7), 0, 0.05 * sl),
        "Ear_R": (ear_flop * math.sin(a * 2 - 0.7), 0, -0.05 * sl),
        "Clavicle_L": (0, -0.05 * sl, 0), "Clavicle_R": (0, -0.05 * sr, 0),
        "Hip_L": (-swing * sl, 0, 0), "Hip_R": (-swing * sr, 0, 0),
        "Knee_L": (kl + 0.06, 0, 0), "Knee_R": (kr + 0.06, 0, 0),
        "Ankle_L": (swing * 0.55 * sl - kl * 0.4, 0, 0),
        "Ankle_R": (swing * 0.55 * sr - kr * 0.4, 0, 0),
        "Toe_L": (0.45 * max(0.0, math.sin(a + 2.2)), 0, 0),
        "Toe_R": (0.45 * max(0.0, math.sin(a + math.pi + 2.2)), 0, 0),
        "Shoulder_L": (arm * sl, 0, 0.07), "Shoulder_R": (arm * sr, 0, -0.07),
        "Elbow_L": (elbow_base - 0.18 * max(0, sl), 0, 0),
        "Elbow_R": (elbow_base - 0.18 * max(0, sr), 0, 0),
        "Wrist_L": (0.10 * math.sin(a - 0.6), 0, 0),
        "Wrist_R": (0.10 * math.sin(a + math.pi - 0.6), 0, 0),
        "Hand_L": (0.12 * math.sin(a - 0.9), 0, 0),
        "Hand_R": (0.12 * math.sin(a + math.pi - 0.9), 0, 0),
        "Tail_1": (0.15, 0.12 * sl, 0), "Tail_2": (0.1, 0.15 * math.sin(a - 0.6), 0),
        "Tail_3": (0.05, 0.18 * math.sin(a - 1.2), 0),
    }

def anim_walk(ph): return _gait(ph, 0.55, 0.85, 0.45, 0.024, 0.06, -0.28, 0.06, 0.03)
def anim_run(ph):  return _gait(ph, 0.95, 1.55, 0.85, 0.048, 0.22, -0.95, 0.16, 0.10)

def anim_wave(ph):
    raise_t = min(1.0, ph / 0.18) if ph < 0.82 else max(0.0, (1 - ph) / 0.18)
    raise_t = raise_t * raise_t * (3 - 2 * raise_t)
    wig = math.sin(ph * 2 * math.pi * 3) * 0.45 * raise_t
    bounce = abs(math.sin(ph * 2 * math.pi * 3)) * raise_t
    return {
        "Hips_t": (0, 0.006 * bounce, 0),
        "Spine2": (0, -0.04 * raise_t, 0.02 * raise_t),
        "Chest": (0, -0.08 * raise_t, 0.05 * raise_t),
        "Head": (0, -0.12 * raise_t, 0.15 * raise_t),
        "Jaw": (0.16 * raise_t, 0, 0),                       # open smile
        "Ear_L": (0.10 * bounce, 0, 0.06 * raise_t),
        "Ear_R": (0.10 * bounce, 0, -0.10 * raise_t),
        "Clavicle_R": (0, 0, -0.18 * raise_t),
        "Shoulder_R": (0, 0, -2.55 * raise_t - 0.05),
        "Elbow_R": (0, 0, (-0.25 + wig) * raise_t - 0.14 * (1 - raise_t)),
        "Wrist_R": (0, 0, wig * 0.7), "Hand_R": (0, 0, wig * 0.9),
        "Clavicle_L": (0, 0, 0.03), "Shoulder_L": (0.03, 0, 0.06),
        "Elbow_L": (-0.18, 0, 0), "Hand_L": (0.05 * bounce, 0, 0),
        "Toe_L": (0.05 * bounce, 0, 0), "Toe_R": (0.05 * bounce, 0, 0),
        "Tail_1": (0, 0.15 * math.sin(ph * 2 * math.pi * 2), 0),
        "Tail_2": (0, 0.18 * math.sin(ph * 2 * math.pi * 2 - 0.6), 0),
        "Tail_3": (0, 0.20 * math.sin(ph * 2 * math.pi * 2 - 1.2), 0),
    }

def anim_jump(ph):
    def seg(p, a, b):
        t = min(1.0, max(0.0, (p - a) / (b - a)))
        return t * t * (3 - 2 * t)
    crouch = seg(ph, 0.0, 0.22) - seg(ph, 0.22, 0.38) \
        + seg(ph, 0.68, 0.80) - seg(ph, 0.80, 1.0)
    air = seg(ph, 0.30, 0.48) - seg(ph, 0.58, 0.74)
    return {
        "Hips_t": (0, -0.16 * crouch + 0.34 * air, 0),
        "Spine": (0.16 * crouch - 0.04 * air, 0, 0),
        "Spine2": (0.14 * crouch - 0.03 * air, 0, 0),
        "Chest": (0.34 * crouch - 0.10 * air, 0, 0),
        "Head": (-0.24 * crouch + 0.08 * air, 0, 0),
        "Jaw": (0.05 * crouch + 0.18 * air, 0, 0),
        "Ear_L": (0.35 * crouch - 0.30 * air, 0, 0.10 * air),
        "Ear_R": (0.35 * crouch - 0.30 * air, 0, -0.10 * air),
        "Hip_L": (-0.95 * crouch - 0.35 * air, 0, 0.04),
        "Hip_R": (-0.95 * crouch - 0.35 * air, 0, -0.04),
        "Knee_L": (1.35 * crouch + 0.55 * air, 0, 0),
        "Knee_R": (1.35 * crouch + 0.55 * air, 0, 0),
        "Ankle_L": (-0.55 * crouch + 0.45 * air, 0, 0),
        "Ankle_R": (-0.55 * crouch + 0.45 * air, 0, 0),
        "Toe_L": (-0.30 * crouch + 0.55 * air, 0, 0),
        "Toe_R": (-0.30 * crouch + 0.55 * air, 0, 0),
        "Clavicle_L": (0, 0, 0.15 * air), "Clavicle_R": (0, 0, -0.15 * air),
        "Shoulder_L": (0.85 * crouch - 2.6 * air, 0, 0.28 * air + 0.05),
        "Shoulder_R": (0.85 * crouch - 2.6 * air, 0, -0.28 * air - 0.05),
        "Elbow_L": (-0.25 - 0.30 * air, 0, 0), "Elbow_R": (-0.25 - 0.30 * air, 0, 0),
        "Wrist_L": (-0.30 * air, 0, 0), "Wrist_R": (-0.30 * air, 0, 0),
        "Hand_L": (-0.25 * air, 0, 0), "Hand_R": (-0.25 * air, 0, 0),
        "Tail_1": (0.35 * crouch - 0.30 * air, 0, 0),
        "Tail_2": (0.25 * crouch - 0.25 * air, 0, 0),
        "Tail_3": (0.20 * crouch - 0.20 * air, 0, 0),
    }

ANIMATIONS = [("Idle", 2.4, 12, anim_idle), ("Walk", 1.0, 14, anim_walk),
              ("Run", 0.64, 14, anim_run), ("Wave", 2.0, 20, anim_wave),
              ("Jump", 1.2, 20, anim_jump)]

# ---------------------------------------------------------------- GLB writer
class BinBuilder:
    def __init__(self):
        self.buf = bytearray(); self.views = []; self.accessors = []
    def add(self, data, comp_type, acc_type, count, minmax=None, target=None):
        while len(self.buf) % 4: self.buf.append(0)
        off = len(self.buf); self.buf += data
        view = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target: view["target"] = target
        self.views.append(view)
        acc = {"bufferView": len(self.views) - 1, "componentType": comp_type,
               "count": count, "type": acc_type}
        if minmax:
            acc["min"], acc["max"] = minmax
        self.accessors.append(acc)
        return len(self.accessors) - 1
    def add_f32(self, arr, acc_type, target=None, minmax=True):
        a = np.asarray(arr, dtype=np.float32)
        mm = None
        if minmax:
            mm = (a.min(axis=0).tolist() if a.ndim > 1 else [float(a.min())],
                  a.max(axis=0).tolist() if a.ndim > 1 else [float(a.max())])
        return self.add(a.tobytes(), 5126, acc_type, len(a), mm, target)
    def add_image(self, data):
        while len(self.buf) % 4: self.buf.append(0)
        off = len(self.buf); self.buf += data
        self.views.append({"buffer": 0, "byteOffset": off, "byteLength": len(data)})
        return len(self.views) - 1

FLIPS = 0
def ensure_outward_winding(p, pos, idx):
    """Flip any triangle whose geometric normal points toward its shape's
    reference point(s) (skill: zero inside-out normals). Returns fixed idx."""
    global FLIPS
    idx = idx.copy()
    for start, end, refs in p.groups:
        refs = np.array(refs)
        for t in range(start, end):
            v0, v1, v2 = pos[idx[t, 0]], pos[idx[t, 1]], pos[idx[t, 2]]
            fn = np.cross(v1 - v0, v2 - v0)
            if np.linalg.norm(fn) < 1e-12:
                continue
            centroid = (v0 + v1 + v2) / 3.0
            ref = refs[np.argmin(np.linalg.norm(refs - centroid, axis=1))]
            if np.dot(fn, centroid - ref) < 0:
                idx[t] = idx[t][[0, 2, 1]]
                FLIPS += 1
    return idx

def finalize_part(p):
    pos = np.array(p.pos, float)
    idx = np.array(p.idx, dtype=np.int64).reshape(-1, 3)
    idx = ensure_outward_winding(p, pos, idx)
    v0, v1, v2 = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    normals = np.zeros_like(pos)
    for k in range(3):
        np.add.at(normals, idx[:, k], fn)
    keys = {}  # weld normals of coincident vertices (UV seam / poles)
    for i, pt in enumerate(pos):
        keys.setdefault(tuple(np.round(pt, 5)), []).append(i)
    for group in keys.values():
        if len(group) > 1:
            normals[group] = normals[group].sum(axis=0)
    ln = np.linalg.norm(normals, axis=1, keepdims=True); ln[ln == 0] = 1
    normals = normals / ln
    # skill QA: geometric normal vs vertex normals must agree (dot > 0)
    area = np.linalg.norm(fn, axis=1)
    ok = area > 1e-10
    avg_n = (normals[idx[:, 0]] + normals[idx[:, 1]] + normals[idx[:, 2]]) / 3.0
    dots = np.einsum('ij,ij->i', fn[ok] / area[ok, None], avg_n[ok])
    assert dots.min() > 0, \
        f"material {MATERIALS[p.material][0]}: min normal dot {dots.min():.4f}"
    return pos, normals, np.array(p.uv, float), \
        np.array(p.joints, dtype=np.uint8), np.array(p.weights, float), idx, \
        float(dots.min())

def main():
    build_geometry()
    bb = BinBuilder()
    by_mat = {}
    for p in PARTS:
        by_mat.setdefault(p.material, []).append(p)
    primitives = []
    total_v = total_t = 0
    min_dot = 1.0
    for mat_i in sorted(by_mat):
        pos_l, nor_l, uv_l, j_l, w_l, idx_l = [], [], [], [], [], []
        base = 0
        for p in by_mat[mat_i]:
            pos, nor, uv, j, w, idx, md = finalize_part(p)
            min_dot = min(min_dot, md)
            pos_l.append(pos); nor_l.append(nor); uv_l.append(uv)
            j_l.append(j); w_l.append(w); idx_l.append(idx + base)
            base += len(pos)
        pos = np.vstack(pos_l); nor = np.vstack(nor_l); uv = np.vstack(uv_l)
        jnt = np.vstack(j_l); wgt = np.vstack(w_l); idx = np.vstack(idx_l)
        total_v += len(pos); total_t += len(idx)
        use_u32 = len(pos) > 65535
        idx_acc = bb.add(idx.astype(np.uint32 if use_u32 else np.uint16).tobytes(),
                         5125 if use_u32 else 5123, "SCALAR", idx.size,
                         ([int(idx.min())], [int(idx.max())]), 34963)
        primitives.append({
            "attributes": {
                "POSITION": bb.add_f32(pos, "VEC3", 34962),
                "NORMAL": bb.add_f32(nor, "VEC3", 34962),
                "TEXCOORD_0": bb.add_f32(uv, "VEC2", 34962),
                "JOINTS_0": bb.add(jnt.tobytes(), 5121, "VEC4", len(jnt), None, 34962),
                "WEIGHTS_0": bb.add_f32(wgt, "VEC4", 34962),
            },
            "indices": idx_acc, "material": mat_i, "mode": 4,
        })
        print(f"material {MATERIALS[mat_i][0]}: {len(pos)} verts, {len(idx)} tris, "
              f"y[{pos[:,1].min():.3f},{pos[:,1].max():.3f}]")
    print(f"ensure_outward_winding flipped {FLIPS} tris; min normal dot {min_dot:.3f}")

    ibm = []
    for name, _, _ in JOINTS:  # translation-only rest pose, column-major
        m = np.eye(4); m[:3, 3] = -WORLD[name]
        ibm.append(m.T.flatten())
    ibm_acc = bb.add_f32(np.array(ibm), "MAT4", minmax=False)

    images, textures, tex_index = [], [], {}
    for tname, data in TEXTURES.items():
        view = bb.add_image(data)
        images.append({"bufferView": view, "mimeType": "image/png", "name": tname})
        textures.append({"source": len(images) - 1, "sampler": 0})
        tex_index[tname] = len(textures) - 1
        print(f"texture {tname}: {len(data)/1024:.1f} KB")
    materials = []
    for name, tex, color, metal, rough, dbl, mask in MATERIALS:
        m = {"name": name, "pbrMetallicRoughness": {
            "baseColorFactor": color, "metallicFactor": metal, "roughnessFactor": rough}}
        if tex:
            m["pbrMetallicRoughness"]["baseColorTexture"] = {"index": tex_index[tex]}
        if dbl: m["doubleSided"] = True
        if mask: m["alphaMode"] = "MASK"; m["alphaCutoff"] = 0.5
        materials.append(m)

    children = {n: [] for n, _, _ in JOINTS}
    for name, parent, _ in JOINTS:
        if parent: children[parent].append(JIDX[name])
    nodes = []
    for name, parent, t in JOINTS:
        node = {"name": name, "translation": list(t)}
        if children[name]: node["children"] = children[name]
        nodes.append(node)
    nodes.append({"name": "MotiTiger", "mesh": 0, "skin": 0})

    animations = []
    for aname, dur, nkeys, fn in ANIMATIONS:
        times, tracks = sampled(dur, nkeys, fn)
        time_acc = bb.add_f32(np.array(times), "SCALAR")
        samplers, channels = [], []
        for joint, values in tracks.items():
            if joint == "Hips_t":
                rest = np.array(JOINTS[JIDX["Hips"]][2], float)
                arr = np.array([rest + np.array(v) for v in values])
                acc = bb.add_f32(arr, "VEC3")
                path, node = "translation", JIDX["Hips"]
            else:
                arr = np.array([quat_euler(*v) for v in values])
                acc = bb.add_f32(arr, "VEC4")
                path, node = "rotation", JIDX[joint]
            samplers.append({"input": time_acc, "output": acc, "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers) - 1,
                             "target": {"node": node, "path": path}})
        animations.append({"name": aname, "samplers": samplers, "channels": channels})
        print(f"anim {aname}: {dur}s, {len(channels)} channels")

    gltf = {
        "asset": {"version": "2.0",
                  "generator": "moti-tiger v3 procedural builder (NumPy+Pillow)"},
        "scene": 0,
        "scenes": [{"name": "MotiTiger", "nodes": [0, len(nodes) - 1]}],
        "nodes": nodes,
        "meshes": [{"name": "MotiTigerMesh", "primitives": primitives}],
        "skins": [{"name": "TigerSkin", "inverseBindMatrices": ibm_acc,
                   "skeleton": 0, "joints": list(range(len(JOINTS)))}],
        "materials": materials,
        "textures": textures,
        "images": images,
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "animations": animations,
        "accessors": bb.accessors,
        "bufferViews": bb.views,
        "buffers": [{"byteLength": len(bb.buf)}],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode()
    while len(json_bytes) % 4: json_bytes += b" "
    bin_bytes = bytes(bb.buf)
    while len(bin_bytes) % 4: bin_bytes += b"\x00"
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    glb = struct.pack("<III", 0x46546C67, 2, total)
    glb += struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    glb += struct.pack("<II", len(bin_bytes), 0x004E4942) + bin_bytes
    path = os.path.join(OUT, "moti-tiger-v3.glb")
    with open(path, "wb") as f:
        f.write(glb)
    zpath = os.path.join(OUT, "moti-tiger-v3.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(path, "moti-tiger-v3.glb")
    with zipfile.ZipFile(zpath) as z:
        bad = z.testzip()
    assert bad is None, f"zip testzip failed: {bad}"
    print(f"wrote {path}: {len(glb)/1024:.1f} KB, {total_v} verts, {total_t} tris, "
          f"{len(JOINTS)} joints, {len(MATERIALS)} materials, {len(TEXTURES)} textures")
    print(f"zip {zpath}: {os.path.getsize(zpath)/1024:.1f} KB, testzip ok")

if __name__ == "__main__":
    main()
