"""Sea otter miniature holding a heart pebble. Units are millimetres.

usage: python otter_blender.py OUTDIR [preview|final]
(needs the `bpy` module, or run through `blender -b --python`)
"""
import math
import random
import sys

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Vector, noise

OUT = sys.argv[-2]
FINAL = sys.argv[-1] == "final"
rng = np.random.default_rng(7)
random.seed(7)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def lin(hex_):
    """sRGB hex to linear RGB."""
    c = [int(hex_[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return np.array([x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c])


CREAM, TAN, BROWN = lin("EBD3BA"), lin("B98D68"), lin("553526")
DARK, PAD = lin("3D251C"), lin("6B4435")

HEAD_C = Vector((0, 4.2, 14.1))
HEAD_R = Vector((5.25, 4.4, 4.2))
HEAD_ROT = Matrix.Rotation(math.radians(18), 3, "Z") @ Matrix.Rotation(math.radians(13), 3, "X")


def H(p):
    """Point given relative to an upright, forward-facing head -> world."""
    return HEAD_C + HEAD_ROT @ Vector(p)


# ---------------------------------------------------------------- materials
def material(name, color=None, rough=0.6, spec=0.3, attr=None, coat=0.0, bump=0.0, bump_scale=6.0, speckle=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = spec
    b.inputs["Coat Weight"].default_value = coat
    if color is not None:
        b.inputs["Base Color"].default_value = (*color, 1)
    if attr:
        a = nt.nodes.new("ShaderNodeAttribute")
        a.attribute_name = attr
        nt.links.new(a.outputs["Color"], b.inputs["Base Color"])
    coord = nt.nodes.new("ShaderNodeTexCoord")
    if speckle:
        n = nt.nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = 4.5
        n.inputs["Detail"].default_value = 4
        nt.links.new(coord.outputs["Object"], n.inputs["Vector"])
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        els = ramp.color_ramp.elements
        els[0].position, els[0].color = 0.36, (*lin("6E6C6A"), 1)
        els[1].position, els[1].color = 0.66, (*lin("C4C2BE"), 1)
        els.new(0.50).color = (*lin("9A9A9A"), 1)
        nt.links.new(n.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    if bump:
        n = nt.nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = bump_scale
        nt.links.new(coord.outputs["Object"], n.inputs["Vector"])
        bm_ = nt.nodes.new("ShaderNodeBump")
        bm_.inputs["Strength"].default_value = 1.0
        bm_.inputs["Distance"].default_value = bump
        nt.links.new(n.outputs["Fac"], bm_.inputs["Height"])
        nt.links.new(bm_.outputs["Normal"], b.inputs["Normal"])
    return m


skin_mat = material("skin", attr="col", rough=0.8, spec=0.15, bump=0.06, bump_scale=5)
fur_mat = material("fur", attr="col", rough=0.55, spec=0.18)
pad_mat = material("pad", PAD, rough=0.62, spec=0.3, bump=0.07, bump_scale=7)
sole_mat = material("sole", DARK * 1.25, rough=0.8, spec=0.2, bump=0.16, bump_scale=5)
nose_mat = material("nose", lin("3A231C"), rough=0.4, spec=0.45, bump=0.05, bump_scale=8)
black_mat = material("eye", lin("100A08"), rough=0.05, spec=0.6, coat=0.6)
glint_mat = material("glint", (0.9, 0.9, 0.9), rough=0.1)
mouth_mat = material("mouth", lin("4A1C18"), rough=0.5)
tongue_mat = material("tongue", lin("A4534A"), rough=0.5)
ear_mat = material("ear", lin("4A2E23"), rough=0.7, spec=0.2, bump=0.05)
whisk_mat = material("whisker", lin("F4E6D2"), rough=0.35, spec=0.5)
stone_mat = material("pebble", rough=0.48, spec=0.45, speckle=True, bump=0.08, bump_scale=4)


# ---------------------------------------------------------------- geometry
def link(name, me, mat=None):
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    if mat:
        me.materials.append(mat)
    for p in me.polygons:
        p.use_smooth = True
    return ob


def add_ball(bm, c, radii, rot=None, subdiv=3):
    r = Vector(radii) if hasattr(radii, "__len__") else Vector((radii,) * 3)
    m = Matrix.Translation(c) @ (rot.to_4x4() if rot else Matrix()) @ Matrix.Diagonal((*r, 1))
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1, matrix=m)


def add_capsule(bm, a, b, ra, rb):
    a, b = Vector(a), Vector(b)
    n = max(2, int((b - a).length / (0.2 * min(ra, rb))) + 1)
    for i in range(n + 1):
        t = i / n
        add_ball(bm, a.lerp(b, t), ra + (rb - ra) * t, subdiv=2)


def sculpt(name, build, voxel=0.16, smooth=12, mat=None):
    """Union of blobs -> voxel remesh -> smooth: one seamless organic surface."""
    bm = bmesh.new()
    build(bm)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = link(name, me)
    mod = ob.modifiers.new("remesh", "REMESH")
    mod.mode, mod.voxel_size = "VOXEL", voxel
    s = ob.modifiers.new("smooth", "SMOOTH")
    s.iterations, s.factor = smooth, 0.55
    dg = bpy.context.evaluated_depsgraph_get()
    new = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    ob.modifiers.clear()
    ob.data = new
    bpy.data.meshes.remove(me)
    if mat:
        new.materials.append(mat)
    for p in new.polygons:
        p.use_smooth = True
    return ob


def blob(name, c, radii, mat, rot=None):
    bm = bmesh.new()
    add_ball(bm, c, radii, rot, subdiv=4)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return link(name, me, mat)


def curve_tube(name, pts, radii, mat):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions, cu.bevel_depth, cu.bevel_resolution = "3D", 1.0, 3
    cu.use_fill_caps = True
    sp = cu.splines.new("BEZIER")
    sp.bezier_points.add(len(pts) - 1)
    for bp, p, r in zip(sp.bezier_points, pts, radii):
        bp.co, bp.radius = p, r
        bp.handle_left_type = bp.handle_right_type = "AUTO"
    cu.materials.append(mat)
    ob = bpy.data.objects.new(name, cu)
    scene.collection.objects.link(ob)
    return ob


def smoothstep(a, b, x):
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def head_dist(p):
    q = HEAD_ROT.inverted() @ (p - HEAD_C)
    return math.sqrt(sum((q[i] / HEAD_R[i]) ** 2 for i in range(3))), q


def body_color(p, n):
    """Cream face fading to brown body, darker tan on the back of the head."""
    d, q = head_dist(p)
    jag = noise.noise(p * 0.9) * 0.55
    head = (1 - smoothstep(1.12, 1.24, d + jag * 0.12)) * smoothstep(-4.0, -2.5, q.z + jag)
    face = CREAM.copy()
    back = smoothstep(-0.6, 3.2, q.y) * 0.85 + smoothstep(2.4, 4.6, q.z) * 0.35
    face = face + (TAN - face) * min(1.0, back)
    brown = BROWN * (1 + 0.22 * noise.noise(p * 0.45))
    return brown + (face - brown) * head


# head + torso + tail
def build_core(bm):
    add_ball(bm, (0, -0.6, 4.3), (4.7, 4.4, 4.3))
    add_ball(bm, (0, 1.7, 5.5), (4.8, 4.6, 4.4))
    add_ball(bm, (0, 3.9, 7.8), (4.2, 3.9, 3.9))
    add_capsule(bm, (0, 4.4, 9.0), H((0, 0.4, -2.0)), 3.5, 3.3)
    add_ball(bm, HEAD_C, HEAD_R, HEAD_ROT, subdiv=4)
    for s in (-1, 1):  # full cheeks
        add_ball(bm, H((s * 2.3, -1.2, -1.5)), (2.5, 2.4, 2.1), HEAD_ROT)
    add_ball(bm, H((0, -3.55, -1.15)), (2.5, 1.45, 1.75), HEAD_ROT)  # muzzle
    tail = [((-0.5, -0.8, 3.0), 3.2), ((-4.4, -2.4, 2.0), 2.2), ((-7.2, -2.3, 1.35), 1.4),
            ((-9.0, -0.9, 0.85), 0.8)]
    for (a, ra), (b, rb) in zip(tail, tail[1:]):
        add_capsule(bm, a, b, ra, rb)


core = sculpt("body", build_core, smooth=10, mat=skin_mat)

# legs
FEET = {-1: Vector((-5.7, -6.7, 5.5)), 1: Vector((3.9, -7.9, 2.5))}
limbs = []
for s, foot in FEET.items():
    hip = Vector((s * 2.9, -1.0, 3.9))
    knee = Vector((s * 4.7, -3.6, 2.9 if s > 0 else 4.2))
    ankle = foot + Vector((0, 1.3, -0.6))

    def build(bm, hip=hip, knee=knee, ankle=ankle, foot=foot):
        add_capsule(bm, hip, knee, 2.6, 2.05)
        add_capsule(bm, knee, ankle, 2.05, 1.6)
        add_ball(bm, foot + Vector((0, 0.45, 0)), (1.95, 1.25, 2.4))

    leg = sculpt("leg_L" if s < 0 else "leg_R", build, smooth=8, mat=skin_mat)
    limbs.append((leg, (foot - hip).normalized(), 0.62, foot))

# arms and hands
HEART_C = Vector((0.1, -3.7, 7.8))
for s in (-1, 1):
    shoulder = Vector((s * 3.3, 3.4, 9.1))
    elbow = Vector((s * 5.0, 0.7, 6.3))
    wrist = Vector((s * 3.45, -3.0, 6.8))

    def build(bm, s=s, shoulder=shoulder, elbow=elbow, wrist=wrist):
        add_capsule(bm, shoulder, elbow, 1.9, 1.55)
        add_capsule(bm, elbow, wrist, 1.55, 1.3)
        add_ball(bm, wrist + Vector((-s * 0.35, -0.3, 0.1)), (1.4, 1.3, 1.35))
        for i in range(4):  # fingers curling over the pebble
            z = -0.85 + i * 0.6
            a = wrist + Vector((-s * 0.3, -0.5, z))
            b = Vector((s * (2.0 - 0.1 * i), -4.9, HEART_C.z - 0.6 + z * 0.75))
            add_capsule(bm, a, b, 0.55, 0.4)

    arm = sculpt("arm_L" if s < 0 else "arm_R", build, voxel=0.12, smooth=3, mat=skin_mat)
    limbs.append((arm, (wrist - elbow).normalized(), 0.55, None))


# heart pebble
def heart():
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=6, radius=1)
    n = 180
    ts = np.linspace(0, 2 * math.pi, n, endpoint=False)
    hx = 16 * np.sin(ts) ** 3
    hz = 13 * np.cos(ts) - 5 * np.cos(2 * ts) - 2 * np.cos(3 * ts) - np.cos(4 * ts) + 2.5
    ang = np.arctan2(hz, hx)
    rad = np.hypot(hx, hz)
    order = np.argsort(ang)
    ang, rad = ang[order], rad[order]
    for v in bm.verts:
        x, y, z = v.co
        rho = math.hypot(x, z)
        R = np.interp(math.atan2(z, x), ang, rad, period=2 * math.pi) / 16
        k = rho ** 0.8 if rho > 1e-6 else 0
        ux, uz = (x / rho, z / rho) if rho > 1e-6 else (0, 0)
        v.co = (ux * k * R * 2.7, y * 1.25 * (0.55 + 0.45 * min(R, 1)), uz * k * R * 2.55)
        v.co *= 1 + 0.02 * noise.noise(v.co * 1.3)
    me = bpy.data.meshes.new("heart")
    bm.to_mesh(me)
    bm.free()
    ob = link("heart_pebble", me, stone_mat)
    ob.location = HEART_C
    ob.rotation_euler = (math.radians(-18), 0, math.radians(5))
    s = ob.modifiers.new("smooth", "SMOOTH")
    s.iterations, s.factor = 8, 0.5
    return ob


heart()

# foot soles and toe pads
for s, foot in FEET.items():
    tilt = Matrix.Rotation(math.radians(s * 20), 3, "Y") @ Matrix.Rotation(math.radians(-8), 3, "X")

    def F(p, foot=foot, tilt=tilt):
        return foot + tilt @ Vector(p)

    blob(f"sole{s}", F((0, -0.45, -0.1)), (1.62, 0.72, 2.15), sole_mat, tilt)
    for i, (x, z) in enumerate([(-1.05, 1.35), (0.0, 1.8), (1.05, 1.35)]):
        blob(f"toe{s}{i}", F((x, -0.82, z * 0.95)), (0.53, 0.4, 0.6), pad_mat, tilt)


# ---------------------------------------------------------------- face
def surface(x, z, lift=0.0):
    """Point on the front of the head at head-local (x, z)."""
    origin, direction = H((x, -12, z)), HEAD_ROT @ Vector((0, 1, 0))
    hit, loc, nrm, _ = core.ray_cast(origin, direction)
    assert hit, (x, z)
    return loc - direction * lift


EYES = []
for s in (-1, 1):
    p = surface(s * 2.75, 0.3, -0.12)
    EYES.append(p)
    blob(f"eye{s}", p, 0.66, black_mat)
    blob(f"glint{s}", p + HEAD_ROT @ Vector((-0.2, -0.57, 0.24)), 0.13, glint_mat)

NOSE = surface(0, -0.35, 0.05)


def build_nose(bm):
    for s in (-1, 1):
        add_ball(bm, NOSE + HEAD_ROT @ Vector((s * 0.55, 0, 0.16)), (0.66, 0.55, 0.5), HEAD_ROT)
    add_ball(bm, NOSE + HEAD_ROT @ Vector((0, 0.02, 0.2)), (0.85, 0.55, 0.52), HEAD_ROT)
    add_ball(bm, NOSE + HEAD_ROT @ Vector((0, -0.06, -0.22)), (0.6, 0.55, 0.55), HEAD_ROT)


sculpt("nose", build_nose, voxel=0.06, smooth=14, mat=nose_mat)
for s in (-1, 1):
    blob(f"nostril{s}", NOSE + HEAD_ROT @ Vector((s * 0.55, -0.52, 0.03)), (0.2, 0.1, 0.11), black_mat,
         HEAD_ROT @ Matrix.Rotation(math.radians(s * 25), 3, "Y"))
curve_tube("philtrum", [NOSE + HEAD_ROT @ Vector((0, -0.45, -0.6)), surface(0, -1.35, 0.02),
                        surface(0, -1.7, 0.02)], [0.06, 0.07, 0.06], ear_mat)
MOUTH = surface(0, -2.2, -0.05)
blob("mouth", MOUTH, (0.52, 0.28, 0.6), mouth_mat, HEAD_ROT)
blob("tongue", MOUTH + HEAD_ROT @ Vector((0, -0.2, -0.25)), (0.3, 0.14, 0.2), tongue_mat, HEAD_ROT)

for s in (-1, 1):  # ears
    c = H((s * 4.85, 0.3, 1.25))
    r = HEAD_ROT @ Matrix.Rotation(math.radians(s * 32), 3, "Y") @ Matrix.Rotation(math.radians(s * 25), 3, "Z")
    blob(f"ear{s}", c, (0.75, 0.52, 0.9), ear_mat, r)
    blob(f"ear_in{s}", c + r @ Vector((s * 0.08, -0.5, 0)), (0.38, 0.2, 0.48), mouth_mat, r)

for s in (-1, 1):  # whiskers
    for i, (x, z, dx, dz, ln) in enumerate([
            (1.2, -0.9, 3.8, 0.5, 1.0), (1.5, -1.25, 4.2, -0.4, 1.0), (1.3, -1.65, 3.7, -1.3, 1.0),
            (1.9, -1.05, 3.6, -0.1, 0.9), (1.0, -1.9, 2.6, -1.9, 0.9), (1.8, -1.55, 3.3, -0.9, 0.9)]):
        a = surface(s * x, z, -0.05)
        mid = a + HEAD_ROT @ Vector((s * dx * 0.5, -0.9, dz * 0.25 + 0.25)) * ln
        end = a + HEAD_ROT @ Vector((s * dx, -0.35, dz - 0.3)) * ln
        curve_tube(f"whisker{s}{i}", [a, mid, end], [0.04, 0.026, 0.005], whisk_mat)


# ---------------------------------------------------------------- colour + fur
def mesh_data(ob):
    me = ob.data
    me.calc_loop_triangles()
    co = np.array([v.co for v in me.vertices])
    nrm = np.array([v.normal for v in me.vertices])
    tri = np.array([t.vertices for t in me.loop_triangles])
    return co, nrm, tri


def paint(ob, colors):
    a = ob.data.color_attributes.new("col", "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", np.c_[colors, np.ones(len(colors))].ravel().astype(np.float32))


def area_of(co, tri):
    return np.linalg.norm(np.cross(co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]]), axis=1) / 2


strands = []  # (points[n,4,3], radii[n,4], colors[n,3])
KEEP_OUT = [(EYES[0], 0.82), (EYES[1], 0.82), (NOSE, 1.3), (MOUTH, 0.68)]
KEEP_OUT += [(FEET[s] + Vector((0, -0.6, 0)), 2.0) for s in FEET]
bpy.context.view_layer.update()


def grow(ob, density, limb_dir=None):
    co, nrm, tri = mesh_data(ob)
    cols = np.array([body_color(Vector(p), None) if ob == core else
                     BROWN * (0.95 + 0.2 * noise.noise(Vector(p) * 0.45)) for p in co])
    paint(ob, cols)
    area = area_of(co, tri)
    n = int(area.sum() * density)
    idx = rng.choice(len(tri), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    w = np.c_[1 - u - v, u, v]
    P = (co[tri[idx]] * w[:, :, None]).sum(1)
    N = (nrm[tri[idx]] * w[:, :, None]).sum(1)
    N /= np.linalg.norm(N, axis=1)[:, None]
    C = (cols[tri[idx]] * w[:, :, None]).sum(1)

    keep = np.ones(n, bool)
    for c, r in KEEP_OUT:
        keep &= np.linalg.norm(P - np.array(c), axis=1) > r
    keep &= P[:, 2] > 0.15
    P, N, C = P[keep], N[keep], C[keep]
    n = len(P)

    Rinv = np.array(HEAD_ROT.inverted())
    q = (P - np.array(HEAD_C)) @ Rinv.T
    is_head = (ob == core) & (np.linalg.norm(q / np.array(HEAD_R), axis=1) < 1.3) & (q[:, 2] > -3.4)

    if limb_dir is None:
        flow = np.tile([0.0, -0.55, -0.85], (n, 1))
        away = P - np.array(NOSE)
        away /= np.linalg.norm(away, axis=1)[:, None] + 1e-9
        flow[is_head] = away[is_head]
    else:
        flow = np.tile(np.array(limb_dir), (n, 1))
    T = flow - N * (flow * N).sum(1)[:, None]
    T /= np.linalg.norm(T, axis=1)[:, None] + 1e-9

    muzzle = np.clip((np.linalg.norm(P - np.array(NOSE), axis=1) - 1.0) / 3.0, 0, 1)
    if limb_dir is None:
        length = np.where(is_head, 0.2 + 0.4 * muzzle, 0.78)
        lift = np.where(is_head, 0.32, 0.2)
    else:
        length, lift = np.full(n, 0.48), np.full(n, 0.2)
    length = length * rng.uniform(0.7, 1.3, n)

    # clumping noise gives the tufted look of the reference
    jit = np.array([noise.noise_vector(Vector(p) * 1.7) for p in P]) * 0.38 + rng.normal(0, 0.09, (n, 3))
    D = T + N * lift[:, None] + jit
    D /= np.linalg.norm(D, axis=1)[:, None]

    t = np.array([0, 0.34, 0.68, 1.0])
    pts = P[:, None, :] - N[:, None, :] * 0.05 + D[:, None, :] * (length[:, None] * t)[:, :, None]
    pts += T[:, None, :] * (length[:, None] * t ** 2 * 0.3)[:, :, None]
    pts -= N[:, None, :] * (length[:, None] * t ** 2 * 0.22)[:, :, None]
    root = np.where(is_head, 0.022, 0.028)
    radii = root[:, None] * np.array([1.0, 0.8, 0.5, 0.08])

    bright = rng.uniform(0.86, 1.18, n)[:, None]
    C = C * bright
    tips = (~is_head) & (rng.random(n) < 0.09)
    C[tips] = C[tips] * 0.5 + lin("B5825C") * 0.5
    strands.append((pts, radii, C))


DENS = 1.0 if FINAL else 0.45
grow(core, 170 * DENS)
for ob, d, dens, _ in limbs:
    grow(ob, 200 * DENS * dens / 0.55, limb_dir=d)

P = np.concatenate([s[0] for s in strands])
R = np.concatenate([s[1] for s in strands])
C = np.concatenate([s[2] for s in strands])
hair = bpy.data.hair_curves.new("fur")
hair.add_curves([4] * len(P))
hair.attributes["position"].data.foreach_set("vector", P.astype(np.float32).ravel())
rad = hair.attributes.get("radius") or hair.attributes.new("radius", "FLOAT", "POINT")
rad.data.foreach_set("value", R.astype(np.float32).ravel())
ca = hair.attributes.new("col", "FLOAT_COLOR", "CURVE")
ca.data.foreach_set("color", np.c_[C, np.ones(len(C))].astype(np.float32).ravel())
hair.materials.append(fur_mat)
fur = bpy.data.objects.new("fur", hair)
scene.collection.objects.link(fur)
print("strands:", len(P))

# ---------------------------------------------------------------- recline
LEAN = math.radians(-19)
rig = bpy.data.objects.new("otter", None)
rig.matrix_world = (Matrix.Translation((0, 0, 4)) @ Matrix.Rotation(LEAN, 4, "X") @ Matrix.Translation((0, 0, -4)))
otter_objects = list(scene.collection.objects)
scene.collection.objects.link(rig)
for o in otter_objects:
    o.parent = rig
bpy.context.view_layer.update()

# ---------------------------------------------------------------- studio
bg = lin("D9C9BD")
floor_mat = material("backdrop", bg, rough=0.95, spec=0.05)
me = bpy.data.meshes.new("floor")
me.from_pydata([(-400, -400, 0), (400, -400, 0), (400, 400, 0), (-400, 400, 0)], [], [(0, 1, 2, 3)])
floor = link("floor", me, floor_mat)
zmin = min((o.matrix_world @ v.co).z for o in otter_objects if o.type == "MESH" for v in o.data.vertices)
floor.location.z = zmin + 0.12

world = bpy.data.worlds.new("w")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (*lin("DCCEC4"), 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.62


def look_at(ob, target):
    ob.rotation_euler = (Vector(target) - ob.location).to_track_quat("-Z", "Y").to_euler()


def area_light(name, loc, power, size, color):
    lt = bpy.data.lights.new(name, "AREA")
    lt.energy, lt.size, lt.color = power, size, color
    ob = bpy.data.objects.new(name, lt)
    ob.location = loc
    scene.collection.objects.link(ob)
    look_at(ob, (0, 0, 8))


area_light("key", (-25, -38, 45), 27000, 18, (1.0, 0.95, 0.89))
area_light("fill", (38, -22, 18), 6500, 30, (0.93, 0.95, 1.0))
area_light("rim", (16, 34, 32), 15000, 12, (1.0, 0.9, 0.8))

cam = bpy.data.cameras.new("cam")
camo = bpy.data.objects.new("cam", cam)
scene.collection.objects.link(camo)
scene.camera = camo

scene.render.engine = "CYCLES"
scene.cycles.use_denoising = True
scene.cycles_curves.shape = "RIBBONS"
scene.view_settings.view_transform = "Standard"
scene.view_settings.exposure = -0.08


def render(name, az, el, size, samples, dist=70, lens=None, ortho=None, target=(-0.7, 0.8, 8.8)):
    a, e = math.radians(az), math.radians(el)
    t = Vector(target)
    camo.location = t + Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * dist
    look_at(camo, t)
    if ortho:
        cam.type, cam.ortho_scale = "ORTHO", ortho
    else:
        cam.type, cam.lens = "PERSP", lens
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.cycles.samples = samples
    scene.render.filepath = f"{OUT}/{name}.png"
    bpy.ops.render.render(write_still=True)


if FINAL:
    render("otter_hero", 32, 21, (1400, 1150), 96, lens=98)
    for name, az, el in [("front", 0, 6), ("right", 90, 6), ("back", 180, 6), ("top", 0, 89)]:
        floor.hide_render = False
        render(f"view_{name}", az, el, (600, 600), 40, ortho=27, dist=100, target=(-0.5, 1, 8))
    bpy.ops.wm.save_as_mainfile(filepath=f"{OUT}/otter.blend", compress=True)
    # ---------------------------------------------------------- exports
    # fur strands are render-only: GLB keeps the sculpted, coloured surfaces;
    # STL is a single fused solid without the whiskers.
    bpy.ops.object.select_all(action="DESELECT")
    keep = [o for o in otter_objects if o.type in ("MESH", "CURVE")]
    dg = bpy.context.evaluated_depsgraph_get()
    baked = []
    for o in keep:
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
        me.transform(o.matrix_world)
        me.transform(Matrix.Translation((0, 0, -floor.location.z)))
        n = bpy.data.objects.new(o.name + "_x", me)
        scene.collection.objects.link(n)
        baked.append((o.name, n))
    co = np.array([v.co for _, o in baked for v in o.data.vertices])
    size = co.max(0) - co.min(0)
    k = 20.0 / max(size[0], size[1])  # reference miniature: 20 mm
    for _, o in baked:
        o.data.transform(Matrix.Scale(k, 4))
    print("size mm:", np.round(size * k, 1))

    for _, o in baked:
        o.data.transform(Matrix.Scale(0.001, 4))  # glTF is in metres
        o.select_set(True)
    # glTF cannot carry the procedural speckle: export the pebble as flat grey
    bsdf = stone_mat.node_tree.nodes["Principled BSDF"]
    for link_ in list(bsdf.inputs["Base Color"].links):
        stone_mat.node_tree.links.remove(link_)
    bsdf.inputs["Base Color"].default_value = (*lin("9A9A9A"), 1)
    bpy.ops.export_scene.gltf(filepath=f"{OUT}/otter.glb", use_selection=True, export_vertex_color="MATERIAL")
    for _, o in baked:
        o.data.transform(Matrix.Scale(1000, 4))

    bpy.ops.object.select_all(action="DESELECT")
    solids = [o for name, o in baked if not name.startswith("whisker")]
    for o in solids:
        o.select_set(True)
    bpy.context.view_layer.objects.active = solids[0]
    bpy.ops.object.join()
    one = solids[0]
    mod = one.modifiers.new("fuse", "REMESH")
    mod.mode, mod.voxel_size = "VOXEL", 0.12
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bm = bmesh.new()
    bm.from_mesh(one.data)
    print("stl: faces", len(bm.faces), "non-manifold edges", sum(not e.is_manifold for e in bm.edges))
    bm.free()
    bpy.ops.wm.stl_export(filepath=f"{OUT}/otter_20mm.stl", export_selected_objects=True)
else:
    render("preview_hero", 32, 21, (900, 740), 24, lens=98)
    render("preview_front", 0, 6, (500, 500), 16, ortho=27, dist=100, target=(-0.5, 1, 8))
    render("preview_right", 90, 6, (500, 500), 16, ortho=27, dist=100, target=(-0.5, 1, 8))
