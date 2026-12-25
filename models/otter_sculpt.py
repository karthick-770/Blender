"""Cute sea otter holding a heart pebble, built to match the reference sheet.

usage: python otter_sculpt.py OUTDIR draft|final [view ...]
  views: hero face hands front right back left top   (final also writes otter.blend)
needs: bpy 5.x, numpy, scipy, scikit-image

Shapes are signed-distance sculpts (smooth-blended ellipsoids) turned into quad
meshes. Fur is a real Curves groom: every stored curve is one tuft guide, and a
Geometry Nodes modifier multiplies it into clumped hairs, so it stays editable.
Axes: -Y front (feet), +Y back (head), Z up. The model is about 31 units long.
"""
import math
import sys

import bpy
import bmesh
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector, noise
from skimage.measure import marching_cubes

OUT, MODE, WANT = sys.argv[1], sys.argv[2], sys.argv[3:]
FINAL = MODE == "final"
CHILDREN = 14 if FINAL else 8
rng = np.random.default_rng(11)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def lin(h):
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


CREAM, CREAM_TIP = lin("E3A780"), lin("FFE8D8")
GOLD, GOLD_TIP = lin("AE6C42"), lin("F4C29A")                               # shaded parts of the face
TAN, TAN_TIP = lin("85492B"), lin("DDA274")
BROWN, BROWN_TIP = lin("26140D"), lin("6A3E2C")
LOCK_TIP, ARM_TIP = lin("B47656"), lin("D3976E")                            # sunlit ends of the long locks
PAW, PAW_TIP = lin("331D15"), lin("5C3B2B")


def collection(name):
    c = bpy.data.collections.new(name)
    scene.collection.children.link(c)
    return c


C_BODY, C_FACE, C_FUR, C_STUDIO = (collection(n) for n in ("Otter Body", "Otter Details", "Otter Fur", "Studio"))


def smooth01(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ frames
def rot(axis, deg):
    return np.array(Matrix.Rotation(math.radians(deg), 3, axis))


class Frame:
    """Local frame -> world. p_world = c + R @ p_local"""

    def __init__(self, c, R):
        self.c, self.R = np.array(c, float), np.array(R, float)

    def to(self, p):
        return self.c + np.asarray(p, float) @ self.R.T

    def dir(self, v):
        return np.asarray(v, float) @ self.R.T

    def inv(self, p):
        return (np.asarray(p, float) - self.c) @ self.R


HEAD = Frame((0, 7.1, 14.0), rot("Z", 10) @ rot("X", -17) @ rot("Y", 2))
FOOT = {s: Frame((s * 6.2, -13.5, 6.6), rot("Z", s * 6) @ rot("Y", s * 19) @ rot("X", 18)) for s in (-1, 1)}
HEART = Frame((0.0, -2.35, 10.35), rot("Z", 5) @ rot("X", -38))
HEART_S = 0.98


# ------------------------------------------------------------------ SDF kit
def ell(p, c, r, R=None):
    q = p - np.array(c, float)
    if R is not None:
        q = q @ R
    r = np.array(r, float)
    k0 = np.linalg.norm(q / r, axis=-1)
    k1 = np.linalg.norm(q / (r * r), axis=-1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-6)


def cap(p, a, b, ra, rb):
    a, b = np.array(a, float), np.array(b, float)
    ab = b - a
    t = np.clip((p - a) @ ab / (ab @ ab), 0, 1)
    return np.linalg.norm(p - a - t[..., None] * ab, axis=-1) - (ra + (rb - ra) * t)


def U(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def SUB(a, b, k):
    return -U(-a, b, k)


def head_local(q):
    """Skull measured from the reference: short, wide, domed; eyes well behind the nose, ears low at the back."""
    d = ell(q, (0, 1.05, 0.2), (5.8, 4.2, 4.15))                            # cranium
    d = U(d, ell(q, (0, -1.2, 1.7), (3.3, 2.4, 2.35)), 1.4)                # domed forehead
    for s in (-1, 1):
        d = U(d, ell(q, (s * 2.55, 0.6, -1.8), (3.15, 3.7, 2.9)), 2.4)     # one wide jaw: no separate cheeks under the eyes
    d = U(d, ell(q, (0, -3.0, -0.7), (2.7, 2.1, 1.9)), 1.6)                # short muzzle
    d = U(d, ell(q, (0, -3.2, 1.5), (1.6, 2.1, 1.05)), 0.9)                # flat bridge behind the nose
    d = U(d, ell(q, (0, -2.70, -2.45), (3.1, 2.0, 1.5)), 1.6)                # jaw
    pads = U(*(ell(q, (s * 1.30, -4.10, -0.98), (1.85, 1.42, 1.25), rot("Y", s * 30) @ rot("Z", s * 22))
               for s in (-1, 1)), 0.20)                                    # two whisker muscles, starting beside the nose
    d = U(d, pads, 0.75)
    d = U(d, ell(q, (0, -4.25, -1.40), (0.95, 1.05, 0.90)), 0.50)          # lips between them
    return U(d, ell(q, (0, -3.95, -2.60), (1.50, 1.25, 0.85)), 0.50)       # small chin with its own jawline


EYE_X, EYE_Z = 3.65, 1.35
NOSE_Z = 1.1
MOUTH_Z = -1.33


def march(f, start, direction, n=90):
    """Sphere-trace onto a surface."""
    p, v = np.array(start, float), np.array(direction, float)
    for _ in range(n):
        p = p + v * float(f(p[None])[0]) * 0.8
    return p


def front(x, z):
    return march(head_local, (x, -14, z), (0, 1, 0))


EYE_L = {s: front(s * EYE_X, EYE_Z) for s in (-1, 1)}
MOUTH_L = front(0, MOUTH_Z)


def mouth(q):
    """Small teardrop opening, pointed toward the nose."""
    m = q - MOUTH_L
    m = m * np.array([1, 0.4, 1])
    return cap(m, (0, 0, 0.42), (0, 0, -0.06), 0.16, 0.50)


MOUTH_W, MOUTH_H = 0.46, 0.51


def mouth_rim(q):
    """1 on the lip line of the teardrop mouth, below 1 inside it."""
    x, z = q[..., 0] - MOUTH_L[0], q[..., 2] - MOUTH_L[2]
    w = MOUTH_W * (1 - 0.55 * smooth01(-0.1, 0.9, z / MOUTH_H))
    return np.hypot(x / w, z / MOUTH_H)


EYE_R = 0.62
EYE_N = {s: np.array([s * 0.52, -0.84, 0.16]) / np.linalg.norm([0.52, 0.84, 0.16]) for s in (-1, 1)}
EYE_C = {s: EYE_L[s] - EYE_N[s] * 0.40 for s in (-1, 1)}                    # set back into the skull


def head_full(q):
    d = head_local(q)
    for s in (-1, 1):
        d = SUB(d, ell(q, EYE_L[s] + (0, -0.30, 0.05), (1.05, 0.50, 0.95)), 0.8)        # soft hollow
        d = U(d, ell(q, EYE_L[s] + (-s * 0.75, 0.10, -0.80), (1.15, 0.62, 0.50), rot("Y", s * 38)), 0.45)   # muzzle side tucks over the inner corner
        d = SUB(d, ell(q, EYE_C[s], (EYE_R + 0.03,) * 3), 0.10)
        d = SUB(d, ell(q, EYE_C[s] + (-s * 0.08, -0.18, 0.32), (EYE_R,) * 3), 0.22)   # brow lifted off the top edge, so it never frowns
    d = SUB(d, cap(q, MOUTH_L + (0, -0.05, 0.4), front(0, NOSE_Z - 1.2) + (0, -0.05, 0), 0.07, 0.09), 0.26)   # groove from nose to mouth
    for s in (-1, 1):                                                       # fur bed that the nose rests in
        d = U(d, ell(q, HEAD.inv(NOSE_F.to((s * 1.12, 0.32, -0.78))), (0.78, 0.85, 0.50)), 0.40)
    d = SUB(d, cap(q, MOUTH_L + (0, -0.05, 0.4), front(0, NOSE_Z - 1.2) + (0, -0.12, 0), 0.12, 0.15), 0.22)
    d = SUB(d, ell(NOSE_F.inv(HEAD.to(q)) / NOSE_SIZE, (0, -0.55, 0.05), (1.40, 0.90, 0.75)) * NOSE_SIZE, 0.05)     # hollow behind the nostrils, hidden by the nose
    return SUB(d, mouth(q), 0.10)


def f_trunk(p):
    """One bowl-shaped curve from the nape to the hips, fitted to the reference side outline."""
    d = ell(p, (0, -2.4, 4.3), (7.8, 7.6, 4.15))                           # seat, the lowest part of the bowl
    d = U(d, ell(p, (0, 3.0, 6.55), (7.4, 6.7, 4.85), rot("X", 38)), 2.4)    # lower back sweeps up
    d = U(d, ell(p, (0, 6.1, 8.65), (5.7, 6.0, 3.95), rot("X", 58)), 2.4)    # upper back and shoulders
    d = U(d, ell(p, (0, 7.4, 11.5), (4.9, 4.05, 4.6)), 2.0)                # nape runs into the skull
    d = U(d, ell(p, (0, -7.0, 4.6), (6.2, 5.2, 3.3), rot("X", -24)), 2.6)  # hips tip upward
    d = U(d, ell(p, (0, -4.4, 4.7), (6.4, 4.8, 3.4)), 2.4)                 # round tummy
    return SUB(d, ell(p, (0, -3.2, 10.6), (3.2, 3.4, 2.1)), 1.6)           # soft seat, so the pebble rests on top


def f_core(p):
    d = f_trunk(p)
    for s in (-1, 1):
        d = U(d, f_leg(s)(p), 2.0)
        d = U(d, cap(p, (s * 4.2, 6.2, 8.2), (s * 5.4, 3.2, 7.7), 2.2, 1.7), 1.8)   # shoulder
    d = U(d, ell(p, (-0.3, -10.4, 2.5), (2.9, 4.8, 1.8), rot("Z", -4) @ rot("X", -13)), 1.3)  # paddle tail
    d = np.maximum(d, -(p[..., 2] - 0.12))                                  # sits flat
    return U(d, head_full(HEAD.inv(p)), 1.5)


TOES = [(-1.62, 1.95), (-0.58, 2.72), (0.58, 2.72), (1.62, 1.95)]
HAND = {s: HEART.to((s * 3.58, 0.10, -0.50 - 0.32 * s)) for s in (-1, 1)}


def f_leg(s):
    F = FOOT[s]

    def f(p):
        q = F.inv(p)
        d = ell(q, (0, 0.25, 1.15), (2.45, 1.55, 2.6))
        d = U(d, ell(q, (0, 0.4, -1.5), (2.1, 1.7, 2.35)), 1.4)
        for x, z in TOES:                                                  # soft bulge under each toe
            d = U(d, ell(q, (x, -0.55, z + 0.1), (0.72, 0.75, 0.8)), 0.45)
        d = U(d, cap(p, F.to((0, 1.4, -1.6)), (s * 4.0, -7.4, 5.4), 2.0, 2.9), 1.3)
        return U(d, ell(p, (s * 4.1, -8.2, 5.2), (3.0, 4.6, 3.0), rot("X", -18)), 1.7)
    return f


ELBOW = {s: np.array([s * 5.9, 1.3, 7.8]) for s in (-1, 1)}


def fingers(s, p):
    """Distance to each of the three plump fingers, wrapped round the pebble."""
    h, out = HAND[s], []
    for z, reach, rad in ((0.90, 1.50, 0.62), (0.02, 1.74, 0.68), (-0.88, 1.42, 0.62)):
        back = h + HEART.dir((s * 1.05, -0.62 + 0.20 * z * z, z * 0.78))
        mid = h + HEART.dir((-s * 0.45, -1.14 + 0.24 * z * z, z))
        tip = h + HEART.dir((-s * reach, -0.86 + 0.20 * z * z, z * 0.86))
        out.append(U(cap(p, back, mid, rad * 0.86, rad), cap(p, mid, tip, rad, rad * 0.80), 0.35))
    return out


def f_arm(s):
    h = HAND[s]
    shoulder = (s * 4.9, 5.1, 8.2)

    def f(p):
        d = U(cap(p, shoulder, ELBOW[s], 2.0, 1.8), cap(p, ELBOW[s], h + (s * 0.4, 0.3, -0.1), 1.8, 1.55), 0.8)
        d = U(d, ell(p, h, (1.75, 1.55, 1.70)), 0.8)
        g = fingers(s, p)
        return U(d, U(U(g[0], g[1], 0.09), g[2], 0.09), 0.30)
    return f


def crease(s, p):
    """1 in the folds between fingers."""
    g = np.sort(np.stack(fingers(s, p)), axis=0)
    return (1 - smooth01(0.02, 0.24, g[1] - g[0])) * (1 - smooth01(0.15, 0.45, g[0]))


def f_heart(p):
    q = HEART.inv(p) / HEART_S * np.array([1, 1.35, 1])
    q[..., 0] = np.sqrt(q[..., 0] ** 2 + 0.07)
    a, b = np.array((1.25, 0, 0.75)), np.array((0.0, 0, -1.55))
    t = np.clip((q - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return (np.linalg.norm(q - a - t[..., None] * (b - a), axis=-1) - 1.52 + 0.47 * t * t * (3 - 2 * t)) * 0.65


def smax(ds, k):
    out = ds[0]
    for d in ds[1:]:
        out = -U(-out, -d, k)
    return out


def outline(points, steps=12, reach=3.6, n=241):
    """Smooth closed curve through traced points, as a signed 2D distance function (looked up from a fine table)."""
    P = np.array(points, float)
    A, B, C, D = np.roll(P, 1, 0), P, np.roll(P, -1, 0), np.roll(P, -2, 0)
    t = (np.arange(steps) / steps)[:, None, None]
    V = 0.5 * (2 * B + (C - A) * t + (2 * A - 5 * B + 4 * C - D) * t ** 2 + (3 * B - A - 3 * C + D) * t ** 3)
    V = V.transpose(1, 0, 2).reshape(-1, 2)
    g = np.linspace(-reach, reach, n)
    u, v = np.meshgrid(g, g, indexing="ij")
    best, inside = np.full(u.shape, 1e9), np.zeros(u.shape, bool)
    for (ax, ay), (bx, by) in zip(V, np.roll(V, -1, 0)):
        ex, ey, wx, wy = bx - ax, by - ay, u - ax, v - ay
        h = np.clip((wx * ex + wy * ey) / (ex * ex + ey * ey + 1e-12), 0, 1)
        best = np.minimum(best, (wx - ex * h) ** 2 + (wy - ey * h) ** 2)
        if ay != by:
            inside ^= ((ay > v) != (by > v)) & (u < (bx - ax) * (v - ay) / (by - ay) + ax)
    table = np.where(inside, -1, 1) * np.sqrt(best)
    k = np.array([1, 4, 6, 4, 1]) / 16
    for _ in range(3):                                                      # take the pixel corners off
        for axis in (0, 1):
            pad = np.pad(table, [(2, 2) if a == axis else (0, 0) for a in (0, 1)], mode="reflect", reflect_type="odd")
            table = sum(w * np.take(pad, np.arange(n) + o, axis) for o, w in enumerate(k))

    def f(a, b):
        a, b = ((np.clip(c, -reach, reach - 1e-6) + reach) * (n - 1) / (2 * reach) for c in (a, b))
        i, j = np.minimum(a.astype(int), n - 2), np.minimum(b.astype(int), n - 2)
        a, b = a - i, b - j
        return (table[i, j] * (1 - a) + table[i + 1, j] * a) * (1 - b) + (table[i, j + 1] * (1 - a) + table[i + 1, j + 1] * a) * b
    return f


# Traced on a pixel grid laid over the reference sheet: front view (half, then mirrored) and right side view.
_half = [(0, 84), (4, 84.5), (7.5, 85.7), (11.2, 88.0), (13.4, 90.4), (15.0, 94), (15.9, 97), (15.9, 99), (14.6, 100.3),
         (11.2, 101.0), (7.8, 102.4), (6.2, 104.8), (3.8, 107.6), (1.4, 109), (0, 109.3)]
_px = 1 / 9.77
NOSE_FRONT = outline([(a * _px, (98.5 - b) * _px) for a, b in _half] + [(-a * _px, (98.5 - b) * _px) for a, b in _half[-2:0:-1]])
_side = [(1155.4, 115.6), (1154.0, 112.5), (1154.3, 108), (1155.0, 104), (1156.0, 100.8), (1157.8, 98.6), (1160.4, 97.3), (1164, 97),
         (1170, 97.2), (1174, 98.4), (1173.2, 101), (1171.6, 105), (1169.4, 108.6), (1166, 111.1), (1163, 111.8), (1160, 111.6), (1157.8, 113.4)]
NOSE_SIDE = outline([((a - 1154) * 0.12 - 1.15, (115.6 - b) * 0.13 - 1.07) for a, b in _side])


_dome_x, _dome_z = np.array([(a * _px, (98.5 - b) * _px) for a, b in _half[:7]]).T
NOSE_SIZE = 0.93
SIDE_FIT = 0.84


def f_nose(q):
    """The solid whose front, side and top outlines are the traced ones. Local axes are upright: -Y forward, +Z up."""
    q = np.asarray(q, float) / NOSE_SIZE
    far = np.linalg.norm(q, axis=-1)
    d = far - 2.3
    near = far < 3.2
    if near.any():
        d[near] = _nose_near(q[near])
    return d * NOSE_SIZE


def nose_solid(q):
    """The nose before the nostrils are cut."""
    x, y, z = q[..., 0], q[..., 1], q[..., 2]
    ax = np.sqrt(x ** 2 + 0.004)
    zf = z + 0.13 * (y + 0.4)
    front_view = NOSE_FRONT(x, zf) - 0.08
    crown = np.maximum(np.interp(ax, _dome_x, _dome_z), 0.30) / _dome_z[0]      # every slice is the side outline, shrunk to the dome above it
    zs = np.where(z > -0.1, (z + 0.1) / crown * SIDE_FIT - 0.1, z)
    side_view = (NOSE_SIDE(y + 0.24 * ax ** 2, zs) - 0.03) * (0.35 + 0.65 * crown)      # the front falls back toward the sides
    top_view = (np.sqrt((ax / 1.86) ** 2 + ((y - 0.45) / 1.72) ** 2) - 1) * 1.5
    d = smax([front_view, side_view, top_view], 0.24)
    for s in (-1, 1):                                                       # wing: a round lobe behind the nostril
        d = U(d, ell(q, (s * 0.98, 0.16, 0.26), (0.68, 0.70, 0.62)), 0.35)
    return d


def _nose_near(q):
    d = nose_solid(q)
    for s in (-1, 1):                                                       # nostril: one comma, deep and round beside the centre column, fading out in front of the wing
        d = SUB(d, cap(q, (s * 0.92, -1.05, 0.06), (s * 1.75, -0.74, -0.14), 0.37, 0.32), 0.24)
        d = SUB(d, cap(q, (s * 0.78, -1.10, 0.06), (s * 1.02, -0.24, 0.08), 0.33, 0.26), 0.11)
    return SUB(d, cap(q, (0, -1.10, 0.28), (0, -1.16, -1.00), 0.045, 0.045), 0.08)                              # fine centre line


def f_ear(q):                                                              # local: -Y opens forward
    """Small round cup: fat rolled rim, deep funnel, domed back."""
    q = q / np.array([0.98, 1.0, 1.06])
    ring = np.hypot(np.hypot(q[..., 0], q[..., 2]) - 0.68, q[..., 1]) - 0.33
    d = U(ring, ell(q, (0, 0.24, 0), (0.93, 0.50, 0.93)), 0.22)
    return SUB(d, ell(q, (-0.10, -0.42, -0.04), (0.47, 0.86, 0.49)), 0.16)


def ear_color(q):
    """Dark brown rim, almost black down in the funnel."""
    deep = (1 - smooth01(0.36, 0.74, np.hypot(q[:, 0] + 0.10, q[:, 2] + 0.04))) * (q[:, 1] < 0.42)
    return lin("3E2A24") * (1 - 0.94 * deep)[:, None]


NOSE_F = Frame(HEAD.to(front(0, NOSE_Z) + (0, 0.30, 0)), rot("Z", 7))                 # upright, like the traced views


# ------------------------------------------------------------------ meshing
def mesh_from_sdf(name, f, lo, hi, h, faces, mat, coll, frame=None, subsurf=1):
    lo, hi = np.array(lo, float), np.array(hi, float)
    n = np.ceil((hi - lo) / h).astype(int) + 1
    axes = [lo[i] + np.arange(n[i]) * h for i in range(3)]
    grid = np.empty(tuple(n), np.float32)
    yz = np.stack(np.meshgrid(axes[1], axes[2], indexing="ij"), -1)
    for i, x in enumerate(axes[0]):
        grid[i] = f(np.concatenate([np.full(yz.shape[:2] + (1,), x), yz], -1))
    v, t, _, _ = marching_cubes(grid, 0.0)
    v = v * h + lo
    if frame:
        v = frame.to(v)
    me = bpy.data.meshes.new(name)
    me.from_pydata(v.tolist(), [], t[:, ::-1].tolist())
    me.validate()
    bm = bmesh.new()
    bm.from_mesh(me)
    if bm.calc_volume(signed=True) < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    for size in (h, h * 1.07, h * 0.93, h * 1.15):                         # QuadriFlow needs a clean manifold: retry if it refuses
        raw = me.copy()
        ob.data = raw
        vox = ob.modifiers.new("manifold", "REMESH")
        vox.mode, vox.voxel_size = "VOXEL", size
        bpy.ops.object.modifier_apply(modifier=vox.name)
        try:
            res = bpy.ops.object.quadriflow_remesh(mode="FACES", target_faces=faces, seed=3)
        except RuntimeError as err:
            res = {str(err)}
        if res == {"FINISHED"}:
            break
    else:
        raise RuntimeError(f"{name}: retopology failed")
    bpy.data.meshes.remove(me)
    ob.data.name = name
    me = ob.data
    print(f"{name}: {len(me.polygons)} faces, {sum(len(p.vertices) == 4 for p in me.polygons)} quads, {res}")
    # pull the retopologised cage back onto the sculpt
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).astype(float)
    g = f if not frame else (lambda p: f(frame.inv(p)))
    e = 1e-2
    for _ in range(3):
        d = g(co)
        grad = np.stack([(g(co + np.eye(3)[i] * e) - g(co - np.eye(3)[i] * e)) / (2 * e) for i in range(3)], -1)
        grad /= np.linalg.norm(grad, axis=1)[:, None] + 1e-9
        co -= np.clip(d, -0.15, 0.15)[:, None] * grad
    me.vertices.foreach_set("co", co.astype(np.float32).ravel())
    me.update()
    me.materials.clear()
    me.materials.append(mat)
    me.shade_smooth()
    if subsurf:
        m = ob.modifiers.new("Subdivision", "SUBSURF")
        m.levels, m.render_levels = subsurf, subsurf + (1 if FINAL else 0)
    return ob


def blob(name, c, radii, mat, R=None, seg=32):
    bm = bmesh.new()
    m = Matrix.Translation(Vector(c)) @ (Matrix(R) if R is not None else Matrix.Identity(3)).to_4x4() \
        @ Matrix.Diagonal((*radii, 1))
    bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=seg // 2, radius=1, matrix=m)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    me.shade_smooth()
    ob = bpy.data.objects.new(name, me)
    C_FACE.objects.link(ob)
    return ob


# ------------------------------------------------------------------ materials
def surface_mat(name, color=None, rough=0.6, spec=0.3, attr=None, coat=0.0, bumps=(), sss=0.0, mottled=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    b = N["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = spec
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Subsurface Weight"].default_value = sss
    b.inputs["Subsurface Scale"].default_value = 0.4
    tc = N.new("ShaderNodeTexCoord")
    if color is not None:
        b.inputs["Base Color"].default_value = (*color, 1)
        m.diffuse_color = (*color, 1)
        if mottled:
            n = N.new("ShaderNodeTexNoise")
            n.inputs["Scale"].default_value = 3.0
            n.inputs["Detail"].default_value = 6
            r = N.new("ShaderNodeValToRGB")
            r.color_ramp.elements[0].position, r.color_ramp.elements[1].position = 0.3, 0.7
            r.color_ramp.elements[0].color = (*(color * (1 - mottled)), 1)
            r.color_ramp.elements[1].color = (*np.minimum(color * (1 + mottled), 1), 1)
            L.new(tc.outputs["Object"], n.inputs["Vector"])
            L.new(n.outputs["Fac"], r.inputs["Fac"])
            L.new(r.outputs["Color"], b.inputs["Base Color"])
    if attr:
        a = N.new("ShaderNodeAttribute")
        a.attribute_name = attr
        L.new(a.outputs["Color"], b.inputs["Base Color"])
    prev = None
    for kind, scale, dist in bumps:
        t = N.new("ShaderNodeTexVoronoi" if kind in ("pores", "pits") else "ShaderNodeTexNoise")
        t.inputs["Scale"].default_value = scale
        if kind == "wrinkle":                                               # skin folds running along the fingers
            mp = N.new("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = (0.42, 1.3, 1.5)
            L.new(tc.outputs["Object"], mp.inputs["Vector"])
            L.new(mp.outputs["Vector"], t.inputs["Vector"])
        else:
            L.new(tc.outputs["Object"], t.inputs["Vector"])
        bp = N.new("ShaderNodeBump")
        bp.inputs["Distance"].default_value = dist
        height = t.outputs["Distance" if kind in ("pores", "pits") else "Fac"]
        if kind == "pits":                                                  # small separate dimples
            ramp_ = N.new("ShaderNodeMapRange")
            ramp_.inputs["From Min"].default_value, ramp_.inputs["From Max"].default_value = 0.08, 0.22
            L.new(height, ramp_.inputs["Value"])
            height = ramp_.outputs["Result"]
        L.new(height, bp.inputs["Height"])
        if prev:
            L.new(prev.outputs["Normal"], bp.inputs["Normal"])
        prev = bp
    if prev:
        L.new(prev.outputs["Normal"], b.inputs["Normal"])
    return m


def stone():
    m = surface_mat("Pebble", lin("9A9A9A"), rough=0.62, spec=0.35)
    N, L = m.node_tree.nodes, m.node_tree.links
    b = N["Principled BSDF"]
    tc = N.new("ShaderNodeTexCoord")
    n = N.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = 5.0, 8
    n.inputs["Roughness"].default_value = 0.75
    r = N.new("ShaderNodeValToRGB")
    e = r.color_ramp.elements
    e[0].position, e[0].color = 0.32, (*lin("6B6866"), 1)
    e[1].position, e[1].color = 0.70, (*lin("A6A3A0"), 1)
    v = N.new("ShaderNodeTexVoronoi")                                       # pale mineral flecks
    v.inputs["Scale"].default_value = 4.2
    mr = N.new("ShaderNodeMapRange")
    for k, x in (("From Min", 0.10), ("From Max", 0.22), ("To Min", 0.42), ("To Max", 0.0)):
        mr.inputs[k].default_value = x
    mix = N.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs[7].default_value = (*lin("BDB9B5"), 1)
    bp = N.new("ShaderNodeBump")
    bp.inputs["Distance"].default_value = 0.10
    for t in (n, v):
        L.new(tc.outputs["Object"], t.inputs["Vector"])
    L.new(n.outputs["Fac"], r.inputs["Fac"])
    L.new(v.outputs["Distance"], mr.inputs["Value"])
    L.new(mr.outputs["Result"], mix.inputs[0])
    L.new(r.outputs["Color"], mix.inputs[6])
    shade, mul = N.new("ShaderNodeAttribute"), N.new("ShaderNodeMix")      # painted contact shadow
    shade.attribute_name, mul.data_type, mul.blend_type = "col", "RGBA", "MULTIPLY"
    mul.inputs[0].default_value = 1
    L.new(mix.outputs[2], mul.inputs[6])
    L.new(shade.outputs["Color"], mul.inputs[7])
    L.new(mul.outputs[2], b.inputs["Base Color"])
    L.new(n.outputs["Fac"], bp.inputs["Height"])
    L.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


def hair_mat():
    m = bpy.data.materials.new("Fur")
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    N.clear()
    out = N.new("ShaderNodeOutputMaterial")
    h = N.new("ShaderNodeBsdfHairPrincipled")
    h.parametrization = "COLOR"
    h.inputs["Roughness"].default_value = 0.42
    h.inputs["Radial Roughness"].default_value = 0.55
    h.inputs["Random Roughness"].default_value = 0.2
    h.inputs["IOR"].default_value = 1.38                                    # less grey shine on dark fur in the shade
    a = N.new("ShaderNodeAttribute")
    a.attribute_name = "col"
    L.new(a.outputs["Color"], h.inputs["Color"])
    L.new(h.outputs[0], out.inputs["Surface"])
    m.diffuse_color = (*lin("7C5B4A"), 1)
    return m


M_SKIN = surface_mat("Skin under fur", attr="col", rough=0.85, spec=0.1)
M_PAW = surface_mat("Paw skin", attr="col", rough=0.62, spec=0.28, bumps=[("wrinkle", 2.4, 0.16), ("wrinkle", 6, 0.07), ("noise", 18, 0.03)])
M_PAD = surface_mat("Toe pads", lin("5B4034"), rough=0.5, spec=0.35, bumps=[("noise", 9, 0.03)], mottled=0.12, sss=0.05)
M_NOSE = surface_mat("Nose", attr="col", rough=0.62, spec=0.28, bumps=[("pits", 4.6, 0.07), ("noise", 6, 0.07), ("noise", 16, 0.035)])
M_EYE = surface_mat("Eye", lin("050302"), rough=0.03, spec=0.35)
M_GLINT = surface_mat("Eye glint", np.array([0.95, 0.95, 0.95]), rough=0.2)
M_GLINT.node_tree.nodes["Principled BSDF"].inputs["Emission Color"].default_value = (1, 1, 1, 1)
M_GLINT.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 0.8
M_LID = surface_mat("Eyelid", lin("1C0F0A"), rough=0.7, spec=0.3)
M_MOUTH = surface_mat("Mouth", lin("4A1D17"), rough=0.45, spec=0.4)
M_TONGUE = surface_mat("Tongue", lin("A2574B"), rough=0.35, spec=0.5, sss=0.2)
M_EAR = surface_mat("Ear", attr="col", rough=0.55, spec=0.32, bumps=[("noise", 6, 0.05), ("noise", 16, 0.025)])
M_WHISKER = surface_mat("Whisker", lin("F3DDBF"), rough=0.35, spec=0.5)
M_STONE = stone()
M_FUR = hair_mat()

# ------------------------------------------------------------------ build shapes
H = 0.17
core = mesh_from_sdf("Body", f_core, (-10.5, -19.5, -0.4), (10.5, 16, 21.5), H, 26000, M_SKIN, C_BODY)
ARMS = {s: mesh_from_sdf("Arm.L" if s < 0 else "Arm.R", f_arm(s), (s * 5 - 5.0, -6.4, 4.4), (s * 5 + 5.0, 9, 14.8),
                         0.12, 8000, M_PAW, C_BODY) for s in (-1, 1)}
pebble = mesh_from_sdf("Heart Pebble", f_heart, HEART.c - 4, HEART.c + 4, 0.12, 7000, M_STONE, C_FACE)

nose = mesh_from_sdf("Nose", f_nose, (-2.4, -2.1, -2.4), (2.4, 2.1, 2.2), 0.045, 7000, M_NOSE, C_FACE, frame=NOSE_F)

EYE_W = {}
EAR_W, EAR_F, EARS = {}, {}, {}
for s in (-1, 1):
    side = "L" if s < 0 else "R"
    nrm, c = EYE_N[s], EYE_C[s]
    EYE_W[s] = HEAD.to(c)
    blob(f"Eye.{side}", HEAD.to(c), (EYE_R,) * 3, M_EYE, seg=48)
    for tag, dx, dz, gr in (("Glint", -0.22, 0.36, 0.15), ("Glint small", 0.24, -0.16, 0.05)):
        g = np.array([dx, -0.92, dz]) + nrm * 0.35
        blob(f"{tag}.{side}", HEAD.to(c + g / np.linalg.norm(g) * (EYE_R - 0.015)), (gr * 0.55,) * 3, M_GLINT, seg=16)
    Rl = Vector(HEAD.dir(nrm)).to_track_quat("Z", "Y").to_matrix().to_4x4()
    bpy.ops.mesh.primitive_torus_add(major_radius=0.56, minor_radius=0.04, major_segments=40, minor_segments=12)
    lid = bpy.context.object
    lid.name = f"Eyelid.{side}"
    lid.data.transform(Matrix.Translation(Vector(HEAD.to(c + nrm * 0.27))) @ Rl)
    lid.data.materials.append(M_LID)
    lid.data.shade_smooth()
    for cl in list(lid.users_collection):
        cl.objects.unlink(lid)
    C_FACE.objects.link(lid)

cup_v, cup_f, NA, NR = [], [], 48, 10                                       # open cup whose rim follows the lips
for a in np.linspace(0, 2 * np.pi, NA, endpoint=False):
    z = MOUTH_H * math.sin(a)
    x = MOUTH_W * (1 - 0.55 * smooth01(-0.1, 0.9, z / MOUTH_H)) * math.cos(a)
    lip = front(MOUTH_L[0] + x, MOUTH_L[2] + z)
    for k in range(NR):
        u = 1.06 * (1 - k / NR)
        cup_v.append(HEAD.to(MOUTH_L + (lip - MOUTH_L) * u + (0, 0.85 * math.sqrt(max(0.0, 1 - min(u, 1) ** 2)) - 0.03, 0)))
cup_v.append(HEAD.to(MOUTH_L + (0, 0.82, 0)))
for a in range(NA):
    b = (a + 1) % NA
    cup_f += [(a * NR + k, a * NR + k + 1, b * NR + k + 1, b * NR + k) for k in range(NR - 1)]
    cup_f.append((a * NR + NR - 1, len(cup_v) - 1, b * NR + NR - 1))
cup_me = bpy.data.meshes.new("Mouth")
cup_me.from_pydata([tuple(v) for v in cup_v], [], cup_f)
cup_me.materials.append(M_MOUTH)
cup_me.shade_smooth()
C_FACE.objects.link(bpy.data.objects.new("Mouth", cup_me))
blob("Tongue", HEAD.to(MOUTH_L + (0, 0.42, -0.27)), (0.29, 0.42, 0.17), M_TONGUE, HEAD.R @ rot("X", 14))

for s in (-1, 1):
    base = march(lambda q: f_core(HEAD.to(q)), (s * 12, 2.4, -0.1), (-s, 0, 0))
    EAR_W[s] = HEAD.to(base)
    EAR_F[s] = Frame(HEAD.to(base + (s * 1.02, -0.30, 0.10)), HEAD.R @ rot("Z", s * 24) @ rot("Y", s * 6))
    EARS[s] = mesh_from_sdf("Ear.L" if s < 0 else "Ear.R", (lambda q, s=s: f_ear(q * np.array([s, 1, 1]))),
                            (-1.4, -1.2, -1.4), (1.4, 1.2, 1.4), 0.05, 2200, M_EAR, C_FACE, frame=EAR_F[s])

for s in (-1, 1):
    for i, (x, z) in enumerate(TOES):
        y = march(lambda p: f_leg(s)(FOOT[s].to(p)), (x, -8, z), (0, 1, 0))[1]
        r = 0.60 if abs(x) < 1 else 0.54
        blob(f"Toe.{'L' if s < 0 else 'R'}.{i + 1}", FOOT[s].to((x, y + 0.2, z)), (r, 0.45, r * 1.12), M_PAD, FOOT[s].R)


def whisker(name, pts, r0):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions, cu.bevel_depth, cu.bevel_resolution, cu.resolution_u = "3D", 1.0, 2, 16
    sp = cu.splines.new("BEZIER")
    sp.bezier_points.add(len(pts) - 1)
    for i, (bp, p) in enumerate(zip(sp.bezier_points, pts)):
        bp.co = p
        bp.radius = r0 * (1 - i / (len(pts) - 1)) + 0.004
        bp.handle_left_type = bp.handle_right_type = "AUTO"
    cu.materials.append(M_WHISKER)
    C_FACE.objects.link(bpy.data.objects.new(name, cu))


k = 0
for s in (-1, 1):
    for x, z, out, drop, fwd in [(2.9, -0.45, 3.9, -2.0, 1.0), (3.1, -0.95, 3.6, -3.0, 0.9), (2.9, -1.45, 3.1, -3.7, 0.9),
                                 (2.5, -1.85, 2.2, -3.6, 0.8)]:
        a = front(s * x, z)
        j = rng.normal(0, 0.15, 3)
        pts = [a + (0, 0.15, 0), a + (s * out * 0.36, -fwd * 0.55, 0.10),
               a + (s * out * 0.78, -fwd * 0.40, drop * 0.40) + j * 0.5, a + (s * out, fwd * 0.2, drop) + j]
        whisker(f"Whisker.{k:02d}", [HEAD.to(p) for p in pts], 0.046)
        k += 1


# ------------------------------------------------------------------ fur groom
def nz(P, scale, seed=0.0):
    off = Vector((seed, seed * 1.7, -seed))
    return np.array([noise.noise(Vector(p) * scale + off) for p in P])


def nzv(P, scale, seed=0.0):
    off = Vector((seed, -seed, seed * 0.6))
    return np.array([noise.noise_vector(Vector(p) * scale + off) for p in P])


CROWN = 18.9
RAMP = (0.0, 0.34, 0.66, 1.0)                                              # cream, gold, rust, brown: sampled from the reference
RAMP_TIP = np.stack([lin("FFDFD0") * 0.95, lin("EDB28C"), lin("A8674A"), BROWN_TIP])
RAMP_ROOT = np.stack([CREAM, lin("B06F4C"), lin("5A3222"), BROWN])


def coat(P, shift=0.0):
    """0 on the cream head, 1 on the brown body. The fade starts at ear height and is lowest at the nape."""
    d = CROWN - P[:, 2] - shift + 0.55 * nz(P, 0.9, 3.1) + 0.35 * nz(P, 2.6, 7.7)
    top = np.interp(P[:, 1], (2.0, 7.5, 11.0), (6.7, 2.4, 0.6))
    low = np.interp(P[:, 1], (2.0, 7.5, 11.0), (9.3, 9.9, 10.9))
    u = (d - top) / (low - top)
    off = smooth01(0.1, 1.0, head_full(HEAD.inv(P))) * smooth01(4.2, 5.8, np.abs(P[:, 0]))
    u = u + 1.2 * off + 1.6 * (1 - smooth01(-2.2, -0.4, P[:, 1]))          # shoulders, belly and feet stay brown
    for e in EAR_W.values():                                               # dark patch behind and below each ear
        near = np.linalg.norm((P - e - (0, 0.55, -0.95)) * (0.8, 1, 0.85), axis=1)
        u = u + 0.34 * (1 - smooth01(0.6, 3.1, near))
    return u


def headness(P, shift=0.0):
    """1 on the cream head, 0 on the brown body, with a feathered neckline."""
    return 1 - smooth01(0.62, 1.12, coat(P, shift))


def ramp(table, u):
    return np.stack([np.interp(u, RAMP, table[:, k]) for k in range(3)], -1)


def everything(P):
    return np.min([f_core(P), f_heart(P) / 0.65, f_arm(-1)(P), f_arm(1)(P), f_nose(NOSE_F.inv(P))], axis=0)


def cavity(P, N, amount):
    """Colour multiplier: warm soft shadow wherever the sculpt folds or touches something."""
    ao = np.ones(len(P))
    for h, w in ((0.35, 0.40), (0.9, 0.35), (1.8, 0.25)):
        ao -= w * (1 - np.clip(everything(P + N * h) / h, 0, 1))
    s = np.maximum(1 - amount * (1 - np.clip(ao, 0, 1)), 0.40 + 0.5 * tail_root(P))              # never so dark that only grey shine is left
    return np.stack([s, s ** 1.16, s ** 1.32], -1)


def outward(f, P, e=0.03):
    g = np.stack([f(P + np.eye(3)[i] * e) - f(P - np.eye(3)[i] * e) for i in range(3)], -1)
    return g / (np.linalg.norm(g, axis=1)[:, None] + 1e-9)


def groove(q):
    """1 on the line that joins the nose to the mouth."""
    z = q[:, 2] - MOUTH_L[2]
    return (1 - smooth01(0.03, 0.20, np.abs(q[:, 0]))) * smooth01(0.24, 0.46, z) * (1 - smooth01(2.6, 3.0, z)) * (q[:, 1] < -3.5)


LINE = lin("3A1E13")


def tail_root(P):
    """1 on the ledge where the tail leaves the belly: it faces the back light, so dark roots there glint grey."""
    return np.exp(-((P[:, 1] + 12.6) / 1.5) ** 2) * (1 - smooth01(2.4, 3.6, np.abs(P[:, 0]))) * (1 - smooth01(5.2, 6.2, P[:, 2])) * (P[:, 2] > 2.5)




def core_colors(P, jitter=0.0):
    q = HEAD.inv(P)
    u = coat(P, jitter)
    root, tip = ramp(RAMP_ROOT, u + 0.16), ramp(RAMP_TIP, u - 0.10)        # light tips over darker roots
    eye = np.min([np.linalg.norm((q - EYE_L[s]) * (0.85, 1, 1), axis=1) for s in (-1, 1)], axis=0)
    g = np.maximum(0.42 * (1 - smooth01(-4.8, -0.9, q[:, 2])), 0.05 * (1 - smooth01(0.65, 1.6, eye)))
    g = (g * (1 - smooth01(0.0, 0.4, u)))[:, None]
    var = 1 + 0.18 * nz(P, 0.5, 9.0)[:, None] * smooth01(0.5, 1.0, u)[:, None]
    ln = (0.85 * groove(q))[:, None]
    lips = (1 - 0.45 * (1 - smooth01(1.0, 1.55, mouth_rim(q))) * (q[:, 1] < -3.0))[:, None]
    root, tip = (root * (1 - g) + GOLD * g) * var * lips, (tip * (1 - g) + GOLD_TIP * g) * var * lips
    b = 0.62 * tail_root(P)[:, None]
    root = root * (1 - b) + lin("523426") * b
    return root * (1 - ln) + LINE * ln, tip * (1 - ln) + LINE * ln


def paint(ob, fn):
    me = ob.data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    c = fn(co.reshape(-1, 3).astype(float))
    a = me.color_attributes.new("col", "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", np.c_[c, np.ones(len(c))].astype(np.float32).ravel())
    me.color_attributes.active_color = a


def scatter(ob, density):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    me.calc_loop_triangles()

    def grab(coll, attr, n, dt):
        a = np.empty(len(coll) * n, dt)
        coll.foreach_get(attr, a)
        return a.reshape(-1, n)

    co = grab(me.vertices, "co", 3, np.float32).astype(float)
    nr = grab(me.vertices, "normal", 3, np.float32).astype(float)
    tr = grab(me.loop_triangles, "vertices", 3, np.int32)
    ev.to_mesh_clear()
    A = np.linalg.norm(np.cross(co[tr[:, 1]] - co[tr[:, 0]], co[tr[:, 2]] - co[tr[:, 0]]), axis=1) / 2
    n = int(A.sum() * density)
    # stratified by cumulative area: more even than plain random
    i = np.searchsorted(np.cumsum(A), (np.arange(n) + rng.random(n)) / n * A.sum()).clip(0, len(A) - 1)
    u, v = rng.random(n), rng.random(n)
    fl = u + v > 1
    u[fl], v[fl] = 1 - u[fl], 1 - v[fl]
    w = np.c_[1 - u - v, u, v][:, :, None]
    N = (nr[tr[i]] * w).sum(1)
    return (co[tr[i]] * w).sum(1), N / np.linalg.norm(N, axis=1)[:, None]


SEG = 6


def make_tufts(P, N, flow, length, lift, wander=0.25, curl=0.0, wave=0.0):
    T = flow + nzv(P, 0.55, 5.0) * wander + rng.normal(0, 0.10, P.shape)
    T -= N * (T * N).sum(1)[:, None]
    T /= np.linalg.norm(T, axis=1)[:, None] + 1e-9
    B = np.cross(N, T)
    t = np.linspace(0, 1, SEG)[None, :, None]
    L = length[:, None, None]
    lift = np.broadcast_to(lift, length.shape)[:, None, None]
    # leaves the skin at an angle, bends to lie along the body, tip flicks up
    pts = P[:, None] + T[:, None] * L * t + N[:, None] * L * lift * (1.9 * t - 1.45 * t ** 2 + 0.25 * t ** 3)
    side = (rng.normal(0, 1, len(P)) * curl)[:, None, None]
    ph = rng.uniform(0, 2 * np.pi, len(P))[:, None, None]
    return pts + B[:, None] * L * (side * t ** 2 + wave * t * np.sin(6.0 * t + ph))


def gradient(root, tip, start, amount):
    g = smooth01(start, 1.0, np.linspace(0, 1, SEG))[None, :, None] * amount[:, None, None]
    root, tip = np.broadcast_to(root, (len(amount), 3)), np.broadcast_to(tip, (len(amount), 3))
    return root[:, None] * (1 - g) + tip[:, None] * g


def fur_nodes(children_render, children_view):
    g = bpy.data.node_groups.new("Tuft Fur", "GeometryNodeTree")
    I = g.interface
    I.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    for nm, val in (("Hairs per tuft (render)", children_render), ("Hairs per tuft (viewport)", children_view)):
        so = I.new_socket(nm, in_out="INPUT", socket_type="NodeSocketInt")
        so.default_value, so.min_value, so.max_value = val, 1, 60
    for nm in ("Tuft width", "Clumping", "Frizz"):
        so = I.new_socket(nm, in_out="INPUT", socket_type="NodeSocketFloat")
        so.default_value, so.min_value, so.max_value = 1.0, 0.0, 4.0
    I.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = g.nodes, g.links

    def nd(t, **kw):
        n = N.new(t)
        for a, b in kw.items():
            setattr(n, a, b)
        return n

    def put(sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            L.new(v, sock)
        else:
            sock.default_value = v

    def pick(socks, name):
        return next(s for s in socks if s.name == name and s.enabled)

    def named(name, kind="FLOAT_VECTOR"):
        n = nd("GeometryNodeInputNamedAttribute", data_type=kind)
        n.inputs["Name"].default_value = name
        return pick(n.outputs, "Attribute")

    def M(op, *a):
        n = nd("ShaderNodeMath", operation=op)
        for i, v in enumerate(a):
            put(n.inputs[i], v)
        return n.outputs[0]

    def V(op, *a):
        n = nd("ShaderNodeVectorMath", operation=op)
        for i, v in enumerate(a):
            put(n.inputs["Scale"] if op == "SCALE" and i == 1 else n.inputs[i], v)
        return n.outputs["Value"] if op == "DOT_PRODUCT" else n.outputs["Vector"]

    gi, go = nd("NodeGroupInput"), nd("NodeGroupOutput")
    sw = nd("GeometryNodeSwitch", input_type="INT")
    put(pick(sw.inputs, "Switch"), nd("GeometryNodeIsViewport").outputs[0])
    put(pick(sw.inputs, "False"), gi.outputs[1])
    put(pick(sw.inputs, "True"), gi.outputs[2])
    dup = nd("GeometryNodeDuplicateElements", domain="SPLINE")
    put(dup.inputs["Geometry"], gi.outputs[0])
    put(dup.inputs["Amount"], pick(sw.outputs, "Output"))

    geo = dup.outputs["Geometry"]
    for i, (nm, lo, hi, kind) in enumerate([("off", (-1,) * 3, (1,) * 3, "FLOAT_VECTOR"), ("rl", 0.72, 1.12, "FLOAT")]):
        r = nd("FunctionNodeRandomValue", data_type=kind)
        put(pick(r.inputs, "Min"), lo)
        put(pick(r.inputs, "Max"), hi)
        put(pick(r.inputs, "Seed"), i + 5)
        st = nd("GeometryNodeStoreNamedAttribute", data_type=kind, domain="CURVE")
        put(st.inputs["Geometry"], geo)
        st.inputs["Name"].default_value = nm
        put(pick(st.inputs, "Value"), pick(r.outputs, "Value"))
        geo = st.outputs["Geometry"]

    t = nd("GeometryNodeSplineParameter").outputs["Factor"]
    pos = nd("GeometryNodeInputPosition").outputs[0]
    root, nrm, off, spread = named("root"), named("nrm"), named("off"), named("spread", "FLOAT")
    flat = V("SUBTRACT", off, V("SCALE", nrm, V("DOT_PRODUCT", off, nrm)))
    clump = M("MINIMUM", M("MULTIPLY", named("clump", "FLOAT"), gi.outputs[4]), 1.0)
    taper = M("SUBTRACT", 1.0, M("MULTIPLY", clump, M("POWER", t, 0.8)))
    width = M("MULTIPLY", M("MULTIPLY", spread, gi.outputs[3]), taper)
    tex = nd("ShaderNodeTexNoise")
    tex.inputs["Scale"].default_value = 2.2
    put(tex.inputs["Vector"], V("ADD", pos, V("SCALE", off, 7.0)))
    friz = V("SCALE", V("SUBTRACT", tex.outputs["Color"], (0.5, 0.5, 0.5)),
             M("MULTIPLY", M("MULTIPLY", M("MULTIPLY", t, gi.outputs[5]), spread), 1.1))
    p = V("SCALE", V("SUBTRACT", pos, root), named("rl", "FLOAT"))
    p = V("ADD", V("ADD", V("ADD", root, p), V("SCALE", flat, width)), friz)
    sp = nd("GeometryNodeSetPosition")
    put(sp.inputs["Geometry"], geo)
    put(sp.inputs["Position"], p)
    put(go.inputs[0], sp.outputs[0])
    for i, n in enumerate(N):
        n.location = ((i % 9) * 200, -(i // 9) * 220)
    return g


GROUP = fur_nodes(CHILDREN, 3)


def fur_by_color(P, N, pts, cols, radius, spread, clump):
    """One fur object per colour zone: Solid view can only show a single colour per object."""
    lum = cols[:, -1] @ (0.2126, 0.7152, 0.0722)
    zone = np.digitize(lum, (0.14, 0.30, 0.56))
    for i, nm in enumerate(("Body", "Neck", "Cheeks", "Face")):
        k = zone == i
        if not k.any():                                                   # Blender crashes on empty curves
            continue
        fur_object(f"Fur {nm}", P[k], N[k], pts[k], cols[k], radius[k], spread[k], clump[k])


def fur_object(name, P, N, pts, cols, radius, spread, clump):
    n = len(P)
    cu = bpy.data.hair_curves.new(name)
    cu.add_curves([SEG] * n)
    cu.attributes["position"].data.foreach_set("vector", pts.astype(np.float32).ravel())
    prof = np.array([1.0, 1.0, 0.92, 0.72, 0.45, 0.10])
    r = cu.attributes.get("radius") or cu.attributes.new("radius", "FLOAT", "POINT")
    r.data.foreach_set("value", (np.broadcast_to(radius, n)[:, None] * prof).astype(np.float32).ravel())
    a = cu.attributes.new("col", "FLOAT_COLOR", "POINT")
    cols = cols * rng.uniform(0.88, 1.12, n)[:, None, None]
    gold = (rng.random(n) < 0.09) & (cols[:, 0, 0] < 0.12)
    cols[gold, 3:] = cols[gold, 3:] * 0.45 + lin("A8754F") * 0.55
    cols = np.clip(cols, 0, 0.97)
    a.data.foreach_set("color", np.concatenate([cols, np.ones((n, SEG, 1))], -1).astype(np.float32).ravel())
    for nm, val in (("root", P), ("nrm", N)):
        a = cu.attributes.new(nm, "FLOAT_VECTOR", "CURVE")
        a.data.foreach_set("vector", val.astype(np.float32).ravel())
    for nm, val in (("spread", spread), ("clump", clump)):
        a = cu.attributes.new(nm, "FLOAT", "CURVE")
        a.data.foreach_set("value", np.broadcast_to(val, n).astype(np.float32).copy())
    m = M_FUR.copy()
    m.name = name
    m.diffuse_color = (*np.clip(cols[:, 2:5].mean((0, 1)), 0, 1), 1)
    cu.materials.append(m)
    ob = bpy.data.objects.new(name, cu)
    C_FUR.objects.link(ob)
    ob.modifiers.new("Tuft Fur", "NODES").node_group = GROUP
    print(f"{name}: {n} tufts")


D = 1.0 if FINAL else 0.7


def foot_masks(P, N=None):
    """How much each point is foot (velvet) and sole."""
    foot, sole, up = np.zeros(len(P)), np.zeros(len(P)), np.zeros(P.shape)
    for s in (-1, 1):
        q = FOOT[s].inv(P)
        f = (1 - smooth01(1.6, 4.2, q[:, 1])) * (1 - smooth01(0.1, 0.6, f_leg(s)(P)))
        up += FOOT[s].dir((0, -0.15, 1.0)) * f[:, None]
        foot = np.maximum(foot, f)
        if N is not None:
            sole = np.maximum(sole, smooth01(0.35, 0.75, -(N @ FOOT[s].R)[:, 1]) * f)
    return foot, sole, up


def core_skin(P):
    q = HEAD.inv(P)
    inside = (1 - smooth01(0.02, 0.10, mouth(q))) * (q[:, 1] < -2.5)          # dark mouth lining, right up to the lip
    a, b = core_colors(P)
    ft = foot_masks(P)[0][:, None]
    a = a * (1 - ft) + PAW * 1.15 * ft
    h = headness(P)[:, None]
    c = (a * 0.8 * (1 - h) + (b * 0.74 + 0.07) * h) * cavity(P, outward(f_core, P), 0.8)
    ln = groove(q)[:, None] ** 0.5
    c = c * (1 - ln) + LINE * 0.7 * ln
    return c * (1 - inside[:, None]) + lin("3E1713") * inside[:, None]


paint(core, core_skin)

def stone_shadow(P):
    touch = np.min([f_arm(-1)(P), f_arm(1)(P), f_core(P)], axis=0)          # darkest right where fingers and belly touch it
    return cavity(P, outward(f_heart, P), 0.9) * (1 - 0.55 * (1 - smooth01(0.0, 0.75, touch)))[:, None]


paint(pebble, stone_shadow)


def nose_color(P):
    """Lighter grey-brown dome, darker toward the point, almost black inside the nostrils."""
    q = NOSE_F.inv(P) / NOSE_SIZE
    k = smooth01(0.0, 1.1, q[:, 2] - 0.15 * q[:, 1])[:, None]
    c = lin("2B1A13") * (1 - k) + lin("5A443C") * k
    deep = smooth01(0.04, 0.34, -nose_solid(q))
    line = 0.75 * (1 - smooth01(0.02, 0.08, np.abs(q[:, 0]))) * (1 - smooth01(0.15, 0.35, q[:, 2])) * (q[:, 1] < -0.5)
    return c * ((1 - 0.93 * deep) * (1 - line))[:, None]


paint(nose, nose_color)
for s, ob in EARS.items():
    paint(ob, lambda P: ear_color(EAR_F[s].inv(P) * np.array([s, 1, 1])))

# --- head + body
P, N = scatter(core, 88 * D)
q, h = HEAD.inv(P), headness(P)
nose_d = np.linalg.norm(P - NOSE_F.c, axis=1)
foot, sole, foot_up = foot_masks(P, N)
keep = (rng.random(len(P)) < 0.58 + 0.42 * np.maximum(h, foot)) & (P[:, 2] > 0.35) & (f_heart(P) > 0.05)   # denser on the head
keep &= (f_nose(NOSE_F.inv(P)) > 0.02) & ((mouth_rim(q) > 1.03) | (q[:, 1] > -2.5)) & ((groove(q) < 0.6) | (rng.random(len(P)) < 0.12))
for s in (-1, 1):
    keep &= np.linalg.norm(P - EYE_W[s], axis=1) > EYE_R + 0.04
    keep &= f_arm(s)(P) > -0.25
    qf = FOOT[s].inv(P)
    keep &= np.min([ell(qf, (x, -1.2, z), (0.70, 1.4, 0.78)) for x, z in TOES], axis=0) > 0.0
P, N, q, h, nose_d = P[keep], N[keep], q[keep], h[keep], nose_d[keep]
foot, sole, foot_up = foot[keep], sole[keep], foot_up[keep]

back = smooth01(3.5, 10.5, P[:, 1])
flow_b = np.c_[0.22 * np.tanh(P[:, 0] / 3), -(1 - back) - 0.05, -0.15 - 1.1 * back]
away = q - np.array([0, -5.3, NOSE_Z])
from_mouth = (q - MOUTH_L) * (1.2, 0.3, 0.6)
mouth_d = np.linalg.norm(q - MOUTH_L, axis=1)
away += from_mouth * (3.0 * (1 - smooth01(0.4, 1.9, mouth_d)))[:, None]
away /= np.linalg.norm(away, axis=1)[:, None]
hb = smooth01(-0.5, 3.5, q[:, 1])[:, None]
flow_h = HEAD.dir(away * (1 - hb) + np.array([0, 0.15, -1.0]) * hb)
flow_h[:, 2] -= 0.35 * (1 - smooth01(-3, 1.5, q[:, 2]))                     # chin and cheeks hang down
flow = flow_b * (1 - h[:, None]) + flow_h * h[:, None]
flow = flow * (1 - foot[:, None]) + foot_up
ruff = (1 - smooth01(-4.6, -0.4, q[:, 2])) * (1 - 0.85 * smooth01(-2.5, 1.5, q[:, 1]))         # short at the nape, so no ledge
len_h = 0.26 + 0.50 * smooth01(1.3, 4.0, nose_d) + 0.95 * ruff * smooth01(2.5, 5.5, nose_d) + 0.24 * hb[:, 0]
eye_d = np.min([np.linalg.norm(P - EYE_W[s], axis=1) for s in (-1, 1)], axis=0)
brow = np.max([(1 - smooth01(0.9, 1.8, np.linalg.norm(q - EYE_C[s] - (0, 0, 0.45), axis=1))) for s in (-1, 1)], axis=0)
len_h *= (1 - 0.55 * brow) * (0.45 + 0.55 * smooth01(0.8, 1.9, eye_d)) * (0.45 + 0.55 * smooth01(0.6, 1.6, mouth_d)) * (1 - 0.6 * groove(q))
fringe = np.exp(-((coat(P) - 0.55) / 0.28) ** 2) * h                         # golden collar hangs over the brown
length = (1.0 * (1 - h) + 1.15 * len_h * (1 + 0.55 * fringe) * h)
length = (length * (1 - foot) + (0.42 * (1 - sole) + 0.15 * sole) * foot) * rng.uniform(0.8, 1.2, len(P))
nape = hb[:, 0] * (1 - smooth01(-3.5, 1.5, q[:, 2]))                        # lies as flat as the back fur
pts = make_tufts(P, N, flow, length, 0.21 * (1 - h) + (0.42 - 0.21 * nape) * h + 0.80 * sole, wander=0.22, curl=0.08)
c0, c1 = core_colors(P, rng.normal(0, 0.70, len(P)))
near = np.min([f_heart(P), f_arm(-1)(P), f_arm(1)(P)], axis=0)
under = (1 - 0.30 * (1 - smooth01(0.0, 1.9, near)) * (1 - 0.6 * h))[:, None] * cavity(P, N, 0.95)
c0, c1 = c0 * under, c1 * under
w = foot[:, None]
c0, c1 = c0 * (1 - w) + PAW * w, c1 * (1 - w) + (PAW_TIP * sole[:, None] + lin("94694C") * (1 - sole[:, None])) * w
amt = np.clip(rng.normal(0.36, 0.16, len(P)), 0.05, 1.0) * (1 - h) + 0.8 * h
lock = h * np.maximum(hb[:, 0], smooth01(-0.1, 0.35, coat(P)))
fur_by_color(P, N, pts, gradient(c0, c1, 0.45, amt), 0.021 * (1 - h) + 0.0145 * h - 0.004 * foot + 0.004 * lock,
             0.18 * (1 - h) + 0.17 * h - 0.03 * foot, 0.90 * (1 - h) + 0.82 * h - 0.30 * foot + 0.12 * lock)

# --- long wavy locks lying over the soft undercoat, golden at the ends
P, N = scatter(core, 17 * D)
h, (foot, sole, foot_up) = headness(P), foot_masks(P, N)
keep = (h < 0.45) & (rng.random(len(P)) > 1.4 * foot) & (P[:, 2] > 0.7) & (f_heart(P) > 0.35) & (f_arm(-1)(P) > 0.25) & (f_arm(1)(P) > 0.25)
P, N, foot = P[keep], N[keep], foot[keep]
back = smooth01(3.5, 10.5, P[:, 1])
flow = np.c_[0.40 * np.tanh(P[:, 0] / 3), -(1 - back) - 0.05, -0.15 - 1.1 * back]
flow += nzv(P, 0.22, 21.0) * 0.55                                           # broad swirls, so it never looks combed
pts = make_tufts(P, N, flow, rng.uniform(1.15, 1.9, len(P)) * (1 - 0.6 * foot) * (0.65 + 0.35 * smooth01(-12, -8, P[:, 1])), 0.21,
                 wander=0.32, curl=0.10, wave=0.05)
c0, c1 = core_colors(P)
shade = cavity(P, N, 0.9)
glow = rng.uniform(0.25, 0.95, len(P))[:, None]
fur_object("Fur Locks", P, N, pts, gradient(c0 * 1.1 * shade, (c1 * (1 - glow) + LOCK_TIP * glow) * shade, 0.48, np.full(len(P), 0.95)),
           0.021, 0.12, 0.94)

# --- streaky tufts over the back and sides of the head, longest at the collar
P, N = scatter(core, 26 * D)
q, h = HEAD.inv(P), headness(P)
rear = smooth01(-2.6, 0.6, q[:, 1])
keep = (h > 0.30) & (rng.random(len(P)) < rear) & (f_arm(-1)(P) > 0.25) & (f_arm(1)(P) > 0.25)
for e in EYE_W.values():
    keep &= np.linalg.norm(P - e, axis=1) > 2.1
for e in EAR_W.values():
    keep &= np.linalg.norm(P - e, axis=1) > 0.75
P, N, q, rear = P[keep], N[keep], q[keep], rear[keep][:, None]
away = q - np.array([0, -5.3, NOSE_Z])
flow = HEAD.dir(away / np.linalg.norm(away, axis=1)[:, None] * (1 - rear) + np.array([0, 0.15, -1.0]) * rear)
u = coat(P)
size = rng.uniform(0.75, 1.15, len(P)) * (1 + 0.55 * np.exp(-((u - 0.55) / 0.30) ** 2))
pts = make_tufts(P, N, flow, size, 0.26, wander=0.30, curl=0.10, wave=0.03)
c0, c1 = core_colors(P, rng.normal(0, 0.6, len(P)))
shade = cavity(P, N, 0.9)
fur_object("Fur Head Locks", P, N, pts, gradient(c0 * 0.80 * shade, np.minimum(c1 * 1.08, 0.95) * shade, 0.22, np.full(len(P), 0.95)), 0.017, 0.10, 0.92)

# --- ears: dark fuzz on the back, cream tufts from the head tucked over the front edge
for s, ob in EARS.items():
    P, N = scatter(ob, 170 * D)
    keep = (N @ EAR_F[s].R)[:, 1] > 0.15
    P, N = P[keep], N[keep]
    out = P - EAR_W[s]
    pts = make_tufts(P, N, out / np.linalg.norm(out, axis=1)[:, None], rng.uniform(0.16, 0.30, len(P)), 0.35, wander=0.3, curl=0.1)
    fur_object(f"Fur {ob.name}", P, N, pts, gradient(lin("2E1D17"), lin("553C31"), 0.4, rng.uniform(0.2, 0.9, len(P))), 0.012, 0.05, 0.7)
P, N = scatter(core, 60 * D)
q = HEAD.inv(P)
keep = np.zeros(len(P), bool)
for s in (-1, 1):
    e = HEAD.inv(EAR_W[s])
    gap = np.linalg.norm((q - e)[:, 1:], axis=1)
    keep |= (q[:, 0] * s > 2) & (gap > 0.65) & (gap < 1.45) & (q[:, 1] < e[1] + 0.1)
P, N, q = P[keep], N[keep], q[keep]
flow = HEAD.dir(np.c_[0.35 * np.sign(q[:, 0]), np.full(len(q), 0.9), -0.45 * np.ones(len(q))])
pts = make_tufts(P, N, flow, rng.uniform(0.50, 0.85, len(P)), 0.42, wander=0.3, curl=0.12, wave=0.03)
c0, c1 = core_colors(P, rng.normal(0, 0.5, len(P)))
fur_object("Fur Ear Tufts", P, N, pts, gradient(c0 * 0.85, c1, 0.25, np.full(len(P), 0.9)), 0.015, 0.09, 0.9)

# --- arms and paws
FORE_TIP = lin("B4734A")                                                    # sunlit golden forearm tufts
for s, ob in ARMS.items():
    paint(ob, lambda P: PAW * (1.35 - 0.75 * crease(s, P)[:, None]) * cavity(P, outward(f_arm(s), P), 0.75))
    P, N = scatter(ob, 135 * D)
    keep = (f_core(P) > -0.25) & (f_heart(P) > 0.05)
    P, N = P[keep], N[keep]
    paw = 1 - smooth01(1.5, 3.0, np.linalg.norm(P - (HAND[s] + HEART.dir((-s * 0.5, -0.5, 0))), axis=1))
    keep = rng.random(len(P)) < 0.62 * (1 - paw) ** 0.6 + 0.05              # bare creased skin on the fingers
    P, N, paw = P[keep], N[keep], paw[keep]
    up_arm = smooth01(1.5, 4.0, P[:, 1])[:, None]
    flow = (HAND[s] - ELBOW[s]) * (1 - up_arm) + np.array([s * 0.5, -3.0, -1.2]) * up_arm
    flow /= np.linalg.norm(flow, axis=1)[:, None]
    length = (1.05 * (1 - paw) ** 1.5 + 0.11) * rng.uniform(0.8, 1.2, len(P))
    pts = make_tufts(P, N, flow, length, 0.30 - 0.12 * paw, wander=0.22, curl=0.1)
    w = paw[:, None]
    amt = np.clip(rng.normal(0.65, 0.25, len(P)), 0.15, 1) * (1 - 0.4 * paw)
    shade = (1 - 0.45 * crease(s, P)[:, None]) * cavity(P, N, 0.75)
    tip = BROWN_TIP * 0.88 + FORE_TIP * 0.12
    fur_object(f"Fur {ob.name}", P, N, pts,
               gradient((BROWN * (1 - w) + PAW * w) * shade, (tip * (1 - w) + PAW_TIP * w) * shade, 0.32, amt),
               0.021 - 0.007 * paw, 0.19 - 0.07 * paw, 0.88 - 0.3 * paw)
    P, N = scatter(ob, 30 * D)                                              # golden locks on the forearm
    paw = 1 - smooth01(1.3, 2.5, np.linalg.norm(P - (HAND[s] + HEART.dir((-s * 0.5, -0.5, 0))), axis=1))
    keep = (f_core(P) > 0.0) & (f_heart(P) > 0.6) & (paw < 0.60)
    P, N, paw = P[keep], N[keep], paw[keep]
    up_arm = smooth01(1.5, 4.0, P[:, 1])[:, None]
    flow = (HAND[s] - ELBOW[s]) * (1 - up_arm) + np.array([s * 0.5, -3.0, -1.2]) * up_arm
    flow /= np.linalg.norm(flow, axis=1)[:, None]
    pts = make_tufts(P, N, flow, rng.uniform(0.8, 1.35, len(P)) * (1 - 0.6 * paw), 0.28, wander=0.40, curl=0.14, wave=0.05)
    glow, shade = rng.uniform(0.55, 1.0, len(P))[:, None], cavity(P, N, 0.75)
    fur_object(f"Fur Locks {ob.name}", P, N, pts,
               gradient(BROWN * 1.3 * shade, (BROWN_TIP * (1 - glow) + ARM_TIP * glow) * shade, 0.40, np.full(len(P), 0.95)), 0.017, 0.10, 0.92)

# ------------------------------------------------------------------ studio
M_BG = surface_mat("Backdrop", lin("DED1C9"), rough=0.95, spec=0.05)
bg_n, bg_l = M_BG.node_tree.nodes, M_BG.node_tree.links                   # darker near the lights, lighter far back = even tone
crd, dot, rng_n, mixc = (bg_n.new(t) for t in ("ShaderNodeTexCoord", "ShaderNodeVectorMath", "ShaderNodeMapRange", "ShaderNodeMix"))
mixc.data_type, dot.operation = "RGBA", "DOT_PRODUCT"
mixc.inputs[6].default_value, mixc.inputs[7].default_value = (*(lin("F8EAE1") * 0.39), 1), (*(lin("F8EAE1") * 0.66), 1)
dot.inputs[1].default_value = (-math.sin(math.radians(30)), math.cos(math.radians(30)), 0)
rng_n.inputs["From Min"].default_value, rng_n.inputs["From Max"].default_value = 0, 55
bg_l.new(crd.outputs["Object"], dot.inputs[0])
bg_l.new(dot.outputs["Value"], rng_n.inputs["Value"])
bg_l.new(rng_n.outputs["Result"], mixc.inputs[0])
bg_l.new(mixc.outputs[2], bg_n["Principled BSDF"].inputs["Base Color"])
prof = [(-300, 0), (60, 0)] + [(60 + 70 * math.sin(a), 70 - 70 * math.cos(a)) for a in np.linspace(0.1, math.pi / 2, 14)]
prof.append((130, 400))
me = bpy.data.meshes.new("Backdrop")
RB = Matrix.Rotation(math.radians(30), 3, "Z")
me.from_pydata([RB @ Vector((x, y, z)) for y, z in prof for x in (-400, 400)], [],
               [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(prof) - 1)])
me.materials.append(M_BG)
me.shade_smooth()
backdrop = bpy.data.objects.new("Backdrop", me)
backdrop.location.z = 0.05
C_STUDIO.objects.link(backdrop)

world = bpy.data.worlds.new("Studio")
scene.world = world
world.use_nodes = True
bgn = world.node_tree.nodes["Background"]
bgn.inputs["Color"].default_value = (*lin("E8E0DB"), 1)
bgn.inputs["Strength"].default_value = 0.62


def area_light(name, loc, power, size, color):
    lt = bpy.data.lights.new(name, "AREA")
    lt.energy, lt.size, lt.color = power, size, color
    ob = bpy.data.objects.new(name, lt)
    ob.location = loc
    ob.rotation_euler = (Vector((0, 0, 8)) - ob.location).to_track_quat("-Z", "Y").to_euler()
    C_STUDIO.objects.link(ob)
    return ob


KEY = area_light("Key softbox", (-30, -36, 68), 56000, 32, (1.0, 0.97, 0.94))
area_light("Fill softbox", (60, -40, 28), 5500, 50, (1.0, 0.92, 0.86))
area_light("Warm bounce", (6, -62, 24), 10500, 36, (1.0, 0.80, 0.63))
area_light("Rim softbox", (30, 50, 52), 10000, 48, (1.0, 0.87, 0.74))

FILL = bpy.data.lights.new("Turntable fill", "AREA")                        # follows the camera in the side and back pictures only
FILL.energy, FILL.size, FILL.color = 0, 50, (1.0, 0.93, 0.87)
FILL_OB = bpy.data.objects.new("Turntable fill", FILL)
C_STUDIO.objects.link(FILL_OB)
cam = bpy.data.cameras.new("Hero Camera")
camo = bpy.data.objects.new("Hero Camera", cam)
C_STUDIO.objects.link(camo)
scene.camera = camo
cam.clip_end = 2000

scene.render.engine = "CYCLES"
cy = scene.cycles
cy.use_denoising = True
cy.use_adaptive_sampling = True
cy.adaptive_threshold = 0.02 if FINAL else 0.05
cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces, cy.transmission_bounces = 10, 3, 4, 8
cy.sample_clamp_indirect = 6
scene.cycles_curves.shape = "RIBBONS"
scene.render.use_persistent_data = True
scene.view_settings.view_transform = "Standard"
scene.view_settings.exposure = 0.50


def aim(az, el, dist, target, lens=None, ortho=None, fstop=None):
    a, e = math.radians(az), math.radians(el)
    t = Vector(target)
    camo.location = t + Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * dist
    camo.rotation_euler = (t - camo.location).to_track_quat("-Z", "Y").to_euler()
    cam.type = "ORTHO" if ortho else "PERSP"
    if ortho:
        cam.ortho_scale = ortho
    else:
        cam.lens = lens
    cam.dof.use_dof = fstop is not None
    if fstop:
        cam.dof.focus_distance = (camo.location - Vector(NOSE_F.c)).length + 1.5
        cam.dof.aperture_fstop = fstop


CLOSE = {"face": (HEAD.to((0, -3, -0.4)), 0.224, 0.199), "hands": (HEART.c, 0.235, 0.163)}


def border(point, w, h):
    bpy.context.view_layer.update()
    c = world_to_camera_view(scene, camo, Vector(point))
    return c.x - w, c.x + w, c.y - h, c.y + h


def setup(view):
    backdrop.rotation_euler.z = 0
    backdrop.is_shadow_catcher = scene.render.film_transparent = view not in ("hero", "face", "hands")   # side views: clean cut-outs
    FILL.energy = {"back": 11000, "right": 7000, "left": 7000}.get(view, 0)
    FILL_OB.hide_render = FILL_OB.hide_viewport = FILL.energy == 0
    KEY.data.size = 32 if view in ("hero", "face", "hands") else 75           # softer floor shadow in the turnaround pictures
    rd = scene.render
    rd.use_border = rd.use_crop_to_border = view in CLOSE
    if view in CLOSE:                                                     # zoomed part of the hero shot
        aim(23, 11, 74, (-0.5, -1.9, 8.8), lens=89, fstop=0.42)
        rd.resolution_x, rd.resolution_y = 1800, 1500                     # before measuring where the crop goes
        rd.border_min_x, rd.border_max_x, rd.border_min_y, rd.border_max_y = border(*CLOSE[view])
        size, cy.samples = (1800, 1500), (48 if FINAL else 20)
    elif view == "hero":
        aim(23, 11, 74, (-0.5, -1.9, 8.8), lens=89, fstop=0.42)
        size, cy.samples = ((1440, 1200), 48) if FINAL else ((800, 667), 16)
    else:
        az, el = {"front": (0, 4), "right": (90, 4), "back": (180, 4), "left": (-90, 4), "top": (0, 89.9)}[view]
        backdrop.rotation_euler.z = math.radians(az - 30)
        aim(az, el, 120, (0, -1.4, 9.8), ortho=38)
        a = math.radians(az)
        FILL_OB.location = (62 * math.sin(a), -62 * math.cos(a), 34)
        FILL_OB.rotation_euler = (Vector((0, 0, 9)) - FILL_OB.location).to_track_quat("-Z", "Y").to_euler()
        size, cy.samples = ((640, 640), 64) if FINAL else ((420, 420), 12)
    scene.render.resolution_x, scene.render.resolution_y = size


for view in WANT:
    setup(view)
    scene.render.filepath = f"{OUT}/{MODE}_{view}.png"
    bpy.ops.render.render(write_still=True)

if FINAL:
    setup("hero")
    scene.render.filepath = "//otter_render.png"
    # show real miniature size: the 31-unit model reads as 20 mm in Blender
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.length_unit = "MILLIMETERS"
    scene.unit_settings.scale_length = 0.020 / 31.0
    bpy.ops.object.select_all(action="DESELECT")
    M_SKIN.diffuse_color, M_PAW.diffuse_color = (*lin("5A382A"), 1), (*lin("4A2D22"), 1)
    for ob in scene.objects:                                              # Solid view colours
        if getattr(ob.data, "materials", None):
            ob.color = ob.data.materials[0].diffuse_color
    for scr in bpy.data.screens:                                          # open on the camera view, in colour
        for sp in (a.spaces[0] for a in scr.areas if a.type == "VIEW_3D"):
            sp.shading.color_type = "VERTEX"
            if scr.name in ("Layout", "Shading"):
                sp.shading.type = "MATERIAL"
                sp.shading.use_scene_lights = sp.shading.use_scene_world = True
                sp.region_3d.view_perspective = "CAMERA"
    bpy.ops.wm.save_as_mainfile(filepath=f"{OUT}/otter.blend", compress=True)
