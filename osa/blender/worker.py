"""Runs inside Blender: builds a scene from generators, renders it and audits it.

    python worker.py job.json                  (with the bpy module)
    blender -b --python-exit-code 1 -P worker.py -- job.json

Only depends on bpy and numpy, so any recent Blender can run it.
"""
import importlib.util, json, math, os, random, sys, time, traceback
import bpy
import bmesh     # needs bpy loaded first
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kit import Kit     # noqa: E402

CONTACT = 0.03          # metres; larger gaps count as floating
GROUND, LUMINAIRE = "ground", "luminaire"
DETAIL = "detail"       # leaves, grass, setts: labelled, but too fine for contact and closure audits


# ------------------------------------------------------------------ generator API

class Ctx(Kit):
    """Handed to every generator's build(ctx, params)."""

    def __init__(self, component, fps, seed=0):
        self.component, self.fps = component, fps
        self.rng = random.Random(seed)
        self.collection = bpy.data.collections.new(component)
        bpy.context.scene.collection.children.link(self.collection)

    # materials
    def material(self, name, color, roughness=0.7, metallic=0.0, color2=None, noise_scale=2.0,
                 pattern="noise", bump=0.0, emission=0.0, alpha=1.0, transmission=0.0, brick=(0.4, 0.15), light=None):
        """Principled material. Colours are linear RGB albedo in 0.02-1. With color2, the
        two are mixed by `pattern`: noise | voronoi | wave | brick (scale in 1/metres). light: strength with which
        an emissive pane lights the scene, when the camera sees it at `emission` (a clipped highlight)."""
        m = bpy.data.materials.new(f"{self.component}.{name}")
        m.use_nodes = True
        nt = m.node_tree
        b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        b.inputs["Base Color"].default_value = (*color[:3], 1)
        b.inputs["Roughness"].default_value = roughness
        b.inputs["Metallic"].default_value = metallic
        b.inputs["Alpha"].default_value = alpha
        b.inputs["Transmission Weight"].default_value = transmission
        if emission:
            b.inputs["Emission Color"].default_value = (*color[:3], 1)
            b.inputs["Emission Strength"].default_value = emission
            if light is not None:
                lp, mr = nt.nodes.new("ShaderNodeLightPath"), nt.nodes.new("ShaderNodeMapRange")
                mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = light, emission
                nt.links.new(lp.outputs["Is Camera Ray"], mr.inputs["Value"])
                nt.links.new(mr.outputs[0], b.inputs["Emission Strength"])
        if color2 is not None or bump:
            geo = nt.nodes.new("ShaderNodeNewGeometry")
            if pattern == "brick":
                t = nt.nodes.new("ShaderNodeTexBrick")
                t.inputs["Color1"].default_value = (*color[:3], 1)
                t.inputs["Color2"].default_value = (*[0.8 * c + 0.2 * d for c, d in zip(color, color2 or color)], 1)
                t.inputs["Mortar"].default_value = (*(color2 or color)[:3], 1)
                t.inputs["Scale"].default_value = 1.0
                t.inputs["Brick Width"].default_value, t.inputs["Row Height"].default_value = brick
                t.inputs["Mortar Size"].default_value = 0.06 * brick[1]
                # map (x+y, z) so that courses are horizontal on vertical walls
                sep, add, com = (nt.nodes.new(f"ShaderNode{k}") for k in ("SeparateXYZ", "Math", "CombineXYZ"))
                nt.links.new(geo.outputs["Position"], sep.inputs[0])
                nt.links.new(sep.outputs[0], add.inputs[0])
                nt.links.new(sep.outputs[1], add.inputs[1])
                nt.links.new(add.outputs[0], com.inputs[0])
                nt.links.new(sep.outputs[2], com.inputs[1])
                nt.links.new(com.outputs[0], t.inputs["Vector"])
                fac, col = t.outputs[1], t.outputs[0]
            else:
                t = nt.nodes.new({"noise": "ShaderNodeTexNoise", "voronoi": "ShaderNodeTexVoronoi",
                                  "wave": "ShaderNodeTexWave"}[pattern])
                t.inputs["Scale"].default_value = noise_scale
                nt.links.new(geo.outputs["Position"], t.inputs["Vector"])
                fac = t.outputs[1] if pattern != "voronoi" else t.outputs[0]
                r = nt.nodes.new("ShaderNodeValToRGB")
                r.color_ramp.elements[0].position, r.color_ramp.elements[1].position = 0.3, 0.7
                r.color_ramp.elements[0].color = (*color[:3], 1)
                r.color_ramp.elements[1].color = (*(color2 or color)[:3], 1)
                nt.links.new(t.outputs[0] if pattern != "noise" else fac, r.inputs[0])
                col = r.outputs[0]
            if color2 is not None:
                nt.links.new(col, b.inputs["Base Color"])
            if bump:
                bp = nt.nodes.new("ShaderNodeBump")
                bp.inputs["Strength"].default_value = bump
                bp.inputs["Distance"].default_value = 0.02
                nt.links.new(fac, bp.inputs["Height"])
                nt.links.new(bp.outputs[0], b.inputs["Normal"])
        return m

    # objects
    def mesh(self, name, verts, faces, material=None, label=None, element=None, role=None,
             location=(0, 0, 0), rotation=(0, 0, 0), smooth=False):
        me = bpy.data.meshes.new(name)
        me.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
        if smooth:
            me.shade_smooth()
        o = bpy.data.objects.new(name, me)
        self.collection.objects.link(o)
        o.location, o.rotation_euler = location, rotation
        return self.tag(o, label or name, element, role, material)

    def tag(self, o, label, element=None, role=None, material=None):
        """Label an object. role: 'ground' (support for everything) or 'luminaire'."""
        o["label"], o["component"] = label, self.component
        if element:
            o["element"] = element
        if role:
            o["role"] = role
        if material:
            o.data.materials.clear()
            o.data.materials.append(material)
        return o

    def copy(self, o, location, rotation=(0, 0, 0), scale=(1, 1, 1), name=None):
        """Linked duplicate: a separate, movable object sharing mesh data."""
        c = o.copy()
        c.name = name or o.name
        self.collection.objects.link(c)
        c.location, c.rotation_euler, c.scale = location, rotation, scale
        return c

    def box(self, name, size, base=(0, 0, 0), yaw=0.0, **kw):
        """Box of size (x, y, z) standing with its bottom centre at `base`; yaw in radians."""
        x, y, z = size[0] / 2, size[1] / 2, size[2]
        v = [(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0), (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]
        f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        return self.mesh(name, v, f, location=base, rotation=(0, 0, yaw), **kw)

    def lathe(self, name, profile, base=(0, 0, 0), segments=24, **kw):
        """Closed solid of revolution from [(radius, z), ...], listed bottom to top."""
        v, f, n = [], [], segments
        for r, z in profile:
            v += [(max(r, 1e-4) * math.cos(2 * math.pi * i / n), max(r, 1e-4) * math.sin(2 * math.pi * i / n), z)
                  for i in range(n)]
        for k in range(len(profile) - 1):
            f += [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for i in range(n)]
        f += [tuple(range(n))[::-1], tuple(range((len(profile) - 1) * n, len(profile) * n))]
        return self.mesh(name, v, f, location=base, smooth=kw.pop("smooth", False), **kw)

    def cylinder(self, name, radius, height, base=(0, 0, 0), top_radius=None, **kw):
        return self.lathe(name, [(radius, 0), (radius if top_radius is None else top_radius, height)], base, **kw)

    def prism(self, name, outline, height, base=(0, 0, 0), yaw=0.0, **kw):
        """Extrude a plan-view outline [(x, y), ...] upwards."""
        n = len(outline)
        v = [(x, y, 0) for x, y in outline] + [(x, y, height) for x, y in outline]
        f = [tuple(range(n))[::-1], tuple(range(n, 2 * n))]
        f += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        return self.mesh(name, v, f, location=base, rotation=(0, 0, yaw), **kw)

    def gable(self, name, size, base=(0, 0, 0), yaw=0.0, **kw):
        """Gable roof solid of size (x, y, z) with its ridge along local x."""
        x, y, z = size[0] / 2, size[1] / 2, size[2]
        v = [(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0), (-x, 0, z), (x, 0, z)]
        f = [(0, 3, 2, 1), (0, 1, 5, 4), (2, 3, 4, 5), (1, 2, 5), (3, 0, 4)]
        return self.mesh(name, v, f, location=base, rotation=(0, 0, yaw), **kw)

    def blob(self, name, radius, center=(0, 0, 0), squash=1.0, roughen=0.2, subdivisions=3, **kw):
        """Irregular closed blob, for foliage masses and rocks."""
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=subdivisions, radius=1.0)
        off = Vector([self.rng.uniform(-50, 50) for _ in range(3)])
        from mathutils import noise
        for vert in bm.verts:
            k = 1 + roughen * noise.noise(vert.co * 2.2 + off) + 0.5 * roughen * noise.noise(vert.co * 6 + off)
            vert.co = Vector((vert.co.x * radius * k, vert.co.y * radius * k, vert.co.z * radius * k * squash))
        v, f = [tuple(q.co) for q in bm.verts], [tuple(q.index for q in p.verts) for p in bm.faces]
        bm.free()
        return self.mesh(name, v, f, location=center, smooth=True, **kw)

    # motion
    def key(self, o, t, location=None, rotation=None):
        """Keyframe an object at video time t (seconds). Interpolation is linear."""
        frame = 1 + t * self.fps
        for path, value in (("location", location), ("rotation_euler", rotation)):
            if value is not None:
                setattr(o, path, value)
                o.keyframe_insert(path, frame=frame)
        o["moving"] = True
        for curve in fcurves(o.animation_data.action):
            for k in curve.keyframe_points:
                k.interpolation = "LINEAR"


def fcurves(action):
    if hasattr(action, "fcurves"):          # Blender 4
        return list(action.fcurves)
    return [c for layer in action.layers for strip in layer.strips for bag in strip.channelbags for c in bag.fcurves]


# ------------------------------------------------------------------ scene set-up

def build(scene_spec):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = int(round(scene_spec.get("fps", 30)))
    errors = {}
    for c in scene_spec["components"]:
        try:
            spec = importlib.util.spec_from_file_location("gen_" + c["id"], c["generator"])
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.build(Ctx(c["id"], sc.render.fps, c.get("seed", 0)), c.get("params", {}))
        except Exception:
            errors[c["id"]] = traceback.format_exc(limit=-3)
    for o in sc.objects:
        o.data and o.data.update()
    bpy.context.view_layer.update()
    lighting(scene_spec.get("lighting", {}))
    return errors


def lighting(spec):
    for o in [o for o in bpy.context.scene.objects if o.type == "LIGHT" and o.get("rig")]:
        bpy.data.objects.remove(o)

    def lamp(name, kind, strength, color):
        d = bpy.data.lights.new(name, kind)
        d.energy, d.color = strength, color
        o = bpy.data.objects.new(name, d)
        o["rig"], o["label"] = True, name
        bpy.context.scene.collection.objects.link(o)
        return o

    s = spec.get("sun")
    if s:
        o = lamp("Sun", "SUN", s.get("strength", 3.0), s.get("color", [1, 0.95, 0.88]))
        o.data.angle = math.radians(s.get("angle_deg", 0.6))
        o.rotation_euler = sun_dir(s["azimuth_deg"], s["elevation_deg"]).to_track_quat("Z", "Y").to_euler()
    for i, l in enumerate(spec.get("lamps", [])):
        o = lamp(l.get("name", f"Lamp.{i}"), l.get("type", "POINT"), l.get("strength", 100), l.get("color", [1, 1, 1]))
        o.location = l["location"]
        if "target" in l:
            o.rotation_euler = (Vector(l["location"]) - Vector(l["target"])).to_track_quat("Z", "Y").to_euler()
        if o.data.type == "AREA":
            o.data.size = l.get("size", 1.0)
    sky = spec.get("sky", {})
    w = bpy.data.worlds.new("Sky")
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    bg = next(n for n in nt.nodes if n.type == "BACKGROUND")
    zen, hor = sky.get("zenith", [0.25, 0.45, 0.85]), sky.get("horizon", [0.75, 0.85, 0.95])
    bg.inputs[1].default_value = sky.get("strength", 1.0)
    if sky.get("physical") and s:       # atmospheric scattering that follows the sun; the disc is the Sun lamp
        t = nt.nodes.new("ShaderNodeTexSky")
        try:
            t.sky_type = "MULTIPLE_SCATTERING"
        except TypeError:
            t.sky_type = "NISHITA"      # Blender 4
        t.sun_disc = False
        t.sun_elevation, t.sun_rotation = math.radians(s["elevation_deg"]), math.radians(90 - s["azimuth_deg"])
        nt.links.new(t.outputs[0], bg.inputs[0])
        bg.inputs[1].default_value = sky.get("strength", 1.0) * 0.12
        return
    tc, sep, ramp = (nt.nodes.new(f"ShaderNode{k}") for k in ("TexCoord", "SeparateXYZ", "ValToRGB"))
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    nt.links.new(sep.outputs[2], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], bg.inputs[0])
    e = ramp.color_ramp.elements
    e[0].color, e[1].color, e[1].position = (*hor, 1), (*zen, 1), 0.6


def sun_dir(az, el):
    """Unit vector towards the sun; azimuth is counter-clockwise from +X."""
    a, e = math.radians(az), math.radians(el)
    return Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)))


def camera(cams, view, width):
    sc = bpy.context.scene
    o = sc.objects.get("Camera")
    if o is None:
        o = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
        o["rig"] = True
        sc.collection.objects.link(o)
        sc.camera = o
    K, W, H = cams["K"], cams["W"], cams["H"]
    d = o.data
    d.sensor_fit, d.sensor_width = "HORIZONTAL", 36.0
    d.lens = K[0][0] * 36.0 / W
    d.shift_x, d.shift_y = (W / 2 - K[0][2]) / W, (K[1][2] - H / 2) / W
    d.clip_start, d.clip_end = 0.01, 1e5
    o.matrix_world = Matrix(view["c2w"]) @ Matrix.Diagonal((1, -1, -1, 1))
    sc.render.resolution_x, sc.render.resolution_y = width, int(round(H * width / W))
    sc.render.resolution_percentage = 100
    f = 1 + view["t"] * sc.render.fps
    if any(q.animation_data and q.animation_data.action for q in bpy.data.objects):   # else Cycles would resync a static scene
        sc.frame_set(int(f), subframe=f - int(f))
    bpy.context.view_layer.update()


def set_cycles(samples, seed=0):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples, sc.cycles.seed = samples, seed
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 6
    sc.render.use_persistent_data = True
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
            try:
                prefs.compute_device_type = kind
            except TypeError:
                continue
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == kind
                sc.cycles.device = "GPU"
                break
    except KeyError:
        pass


# ------------------------------------------------------------------ operations

def op_render(cams, op):
    """Linear radiance per view as float32 .npy (h, w, 3)."""
    sc = bpy.context.scene
    set_cycles(op.get("samples", 32))
    im = sc.render.image_settings
    im.file_format, im.color_depth, im.color_mode = "OPEN_EXR", "32", "RGB"
    for v in op["views"]:
        camera(cams, v, op["width"])
        tmp = os.path.join(op["out"], v["name"] + ".exr")
        sc.render.filepath = tmp
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(tmp)
        img.colorspace_settings.name = "Non-Color"
        a = np.empty(len(img.pixels), np.float32)
        img.pixels.foreach_get(a)
        w, h = img.size
        np.save(os.path.join(op["out"], v["name"] + ".npy"), a.reshape(h, w, -1)[::-1, :, :3])
        bpy.data.images.remove(img)
        os.remove(tmp)


def op_ids(cams, op):
    """Object-id and depth buffers by ray casting; ids index into the returned table."""
    table, index = [], {}
    K = np.array(cams["K"])
    for v in op["views"]:
        w = op["width"]
        camera(cams, v, w)
        h = bpy.context.scene.render.resolution_y
        dg = bpy.context.evaluated_depsgraph_get()
        c2w = np.array(v["c2w"])
        gx, gy = np.meshgrid((np.arange(w) + .5) * cams["W"] / w, (np.arange(h) + .5) * cams["H"] / h)
        d = np.stack([gx, gy, np.ones_like(gx)], -1).reshape(-1, 3) @ np.linalg.inv(K).T
        nrm = np.linalg.norm(d, axis=1)
        dw = (d / nrm[:, None]) @ c2w[:3, :3].T
        o = Vector(c2w[:3, 3])
        ids, dep = np.zeros(w * h, np.int32), np.zeros(w * h, np.float32)
        cast = bpy.context.scene.ray_cast
        for i, r in enumerate(dw):
            hit, loc, _, _, ob, _ = cast(dg, o, r)
            if hit:
                k = ob.name
                if k not in index:
                    index[k] = len(table) + 1
                    src = bpy.data.objects[k]
                    table.append({"object": k, "label": src.get("label"), "component": src.get("component"),
                                  "element": src.get("element")})
                ids[i] = index[k]
                dep[i] = (loc - o).length / nrm[i]
        np.savez_compressed(os.path.join(op["out"], v["name"] + ".ids.npz"),
                            ids=ids.reshape(h, w), depth=dep.reshape(h, w))
    return table


def op_idpass(cams, op):
    """Same output as op_ids, rendered by Cycles: much faster for heavy scenes and large images."""
    sc = bpy.context.scene
    set_cycles(1)
    r = sc.render
    im = r.image_settings
    im.file_format, im.color_depth, im.color_mode = "OPEN_EXR", "32", "RGB"
    objs = mesh_objects()
    table = [{"object": o.name, "label": o.get("label"), "component": o.get("component"), "element": o.get("element")} for o in objs]
    for i, o in enumerate(objs):
        o.pass_index = i + 1
    m = bpy.data.materials.new("id_pass")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    info, cam, com, em, out = (nt.nodes.new("ShaderNode" + k) for k in ("ObjectInfo", "CameraData", "CombineColor", "Emission", "OutputMaterial"))
    nt.links.new(info.outputs["Object Index"], com.inputs[0])
    nt.links.new(cam.outputs["View Distance"], com.inputs[1])
    nt.links.new(com.outputs[0], em.inputs[0])
    nt.links.new(em.outputs[0], out.inputs[0])
    vl, world, lights = bpy.context.view_layer, sc.world, [o for o in sc.objects if o.type == "LIGHT"]
    keep = (sc.cycles.use_denoising, sc.cycles.pixel_filter_type, sc.cycles.max_bounces)
    vl.material_override, sc.world = m, None
    sc.cycles.use_denoising, sc.cycles.pixel_filter_type, sc.cycles.max_bounces = False, "BOX", 0
    sc.cycles.use_adaptive_sampling = False
    for l in lights:
        l.hide_render = True
    K = np.array(cams["K"])
    for v in op["views"]:
        camera(cams, v, op["width"])
        r.filepath = os.path.join(op["out"], v["name"] + ".id.exr")
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(r.filepath)
        img.colorspace_settings.name = "Non-Color"
        a = np.empty(len(img.pixels), np.float32)
        img.pixels.foreach_get(a)
        w, h = img.size
        a = a.reshape(h, w, -1)[::-1]
        bpy.data.images.remove(img)
        os.remove(r.filepath)
        gx, gy = np.meshgrid((np.arange(w) + .5) * cams["W"] / w, (np.arange(h) + .5) * cams["H"] / h)
        n = np.linalg.norm(np.stack([gx, gy, np.ones_like(gx)], -1) @ np.linalg.inv(K).T, axis=-1)
        np.savez_compressed(os.path.join(op["out"], v["name"] + ".ids.npz"), ids=np.round(a[..., 0]).astype(np.int32), depth=(a[..., 1] / n).astype(np.float32))
    vl.material_override, sc.world = None, world
    sc.cycles.use_denoising, sc.cycles.pixel_filter_type, sc.cycles.max_bounces = keep
    sc.cycles.use_adaptive_sampling = True
    for l in lights:
        l.hide_render = False
    return table


def op_remove(cams, op):
    """Delete objects by label or name prefix, for edits."""
    for o in [o for o in bpy.context.scene.objects if any(o.name.startswith(k) or o.get("label") == k for k in op["match"])]:
        bpy.data.objects.remove(o)


def mesh_objects():
    return [o for o in bpy.context.scene.objects if o.type == "MESH"]


def op_audit(cams, op):
    """Physical findings: floating, interpenetration, emission, albedo, image textures, open meshes."""
    sc = bpy.context.scene
    sc.frame_set(1)
    bpy.context.view_layer.update()
    out = {k: [] for k in ("floating", "interpenetration", "emission", "albedo", "image_texture", "open_mesh", "unlabeled")}
    data = []
    for o in mesh_objects():
        if not o.get("label") or not o.get("component"):
            out["unlabeled"].append(o.name)
        fine = o.get("role") == DETAIL
        if fine and len(o.data.polygons) > 20000:
            continue
        me, M = o.data, o.matrix_world
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3) @ np.array(M)[:3, :3].T + np.array(M)[:3, 3]
        if not len(co):
            continue
        tree = BVHTree.FromPolygons([Vector(c) for c in co], [tuple(p.vertices) for p in me.polygons])
        glass = any(m and transparent(m) for m in me.materials)
        data.append((o, co, tree, co.min(0) - CONTACT, co.max(0) + CONTACT, glass))
        if o.get("role") != GROUND and not fine:
            bm = bmesh.new()
            bm.from_mesh(me)
            if any(not e.is_manifold for e in bm.edges):
                out["open_mesh"].append(o.name)
            bm.free()
    n = len(data)
    lo, hi = (np.array([d[k] for d in data]).reshape(-1, 3) for k in (3, 4))
    link = [set() for _ in data]
    pairs = {}
    exempt = {tuple(sorted(p)) for p in op.get("supports", [])}
    for i in range(n):
        near = np.where((lo[i] <= hi[i + 1:]).all(1) & (hi[i] >= lo[i + 1:]).all(1))[0] + i + 1
        for j in near:
            a, b = data[i], data[j]
            cut = a[2].overlap(b[2])
            if cut or touching(a, b) or touching(b, a):
                link[i].add(j)
                link[j].add(i)
            ca, cb = a[0].get("component"), b[0].get("component")
            roles = {a[0].get("role"), b[0].get("role")}
            if cut and ca != cb and not roles & {GROUND, DETAIL} and tuple(sorted((str(ca), str(cb)))) not in exempt:
                k = " x ".join(sorted((str(ca), str(cb))))
                pairs[k] = pairs.get(k, 0) + len(cut)
    out["interpenetration"] = [f"{k} ({c} triangle pairs)" for k, c in sorted(pairs.items())]
    todo = [i for i in range(n) if data[i][0].get("role") == GROUND]
    held = set(todo)
    while todo:
        for j in link[todo.pop()] - held:
            held.add(j)
            todo.append(j)
    out["floating"] = [data[i][0].name for i in range(n) if i not in held and not data[i][5] and data[i][0].get("role") != DETAIL]
    lum = {m.name for o in mesh_objects() if o.get("role") == LUMINAIRE for m in o.data.materials if m}
    used = {m.name for o in mesh_objects() for m in o.data.materials if m}
    for m in bpy.data.materials:
        if m.name not in used:
            continue
        for nd in m.node_tree.nodes:
            if nd.type == "TEX_IMAGE":
                out["image_texture"].append(m.name)
            if nd.type == "EMISSION" and m.name not in lum:
                out["emission"].append(m.name)
            if nd.type == "BSDF_PRINCIPLED":
                if nd.inputs["Emission Strength"].default_value > 0 and max(nd.inputs["Emission Color"].default_value[:3]) > 0 \
                        and m.name not in lum:
                    out["emission"].append(m.name)
                bc = nd.inputs["Base Color"]
                cols = [bc.default_value] if not bc.is_linked else ramp_colors(bc.links[0].from_node)
                if any(not 0.02 <= max(c[:3]) <= 1.0 or max(c[:3]) > 1 for c in cols):
                    out["albedo"].append(m.name)
    return out


def transparent(m):
    p = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    return p is not None and p.inputs["Transmission Weight"].default_value > 0.5


def ramp_colors(node):
    if node.type == "VALTORGB":
        return [e.color for e in node.color_ramp.elements]
    return [i.default_value for i in node.inputs if i.type == "RGBA" and not i.is_linked]


def touching(a, b, n=300):
    """Any (sampled) vertex of a within CONTACT of b's surface?"""
    pts = a[1][((a[1] >= b[3]) & (a[1] <= b[4])).all(1)]
    for p in pts[:: max(1, len(pts) // n)]:
        if b[2].find_nearest(Vector(p), CONTACT)[0] is not None:
            return True
    return False


def op_beauty(cams, op):
    """Presentation render: filmic tone mapping, optional depth of field."""
    sc = bpy.context.scene
    set_cycles(op.get("samples", 256))
    sc.cycles.max_bounces, sc.cycles.transparent_max_bounces = 8, 16
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = op.get("look", "AgX - Medium High Contrast")
    sc.view_settings.exposure = op.get("exposure", 0.0)
    sc.render.image_settings.file_format = "PNG"
    for v in op["views"]:
        camera(cams, v, op["width"])
        if op.get("focus"):
            d = sc.camera.data
            d.dof.use_dof, d.dof.focus_distance, d.dof.aperture_fstop = True, op["focus"], op.get("fstop", 5.6)
        sc.render.filepath = os.path.join(op["out"], v["name"])
        bpy.ops.render.render(write_still=True)


def op_manifest(cams, op):
    return [{"name": o.name, "label": o.get("label"), "component": o.get("component"), "element": o.get("element"),
             "polygons": len(o.data.polygons), "moving": bool(o.get("moving")),
             "min": [round(min((o.matrix_world @ Vector(c))[k] for c in o.bound_box), 3) for k in range(3)],
             "max": [round(max((o.matrix_world @ Vector(c))[k] for c in o.bound_box), 3) for k in range(3)]}
            for o in mesh_objects()]


def op_lighting(cams, op):
    lighting(op["spec"])


def op_save(cams, op):
    """Save .blend (and .glb) with an animated camera following the input path."""
    sc = bpy.context.scene
    for v in cams["views"]:
        camera(cams, v, op.get("width", cams["W"]))
        o, f = sc.camera, 1 + v["t"] * sc.render.fps
        o.rotation_mode = "QUATERNION"
        o.keyframe_insert("location", frame=f)
        o.keyframe_insert("rotation_quaternion", frame=f)
    sc.frame_start, sc.frame_end = 1, int(1 + cams["views"][-1]["t"] * sc.render.fps)
    sc.frame_set(1)
    set_cycles(64)
    p = op.get("photometric")
    if p:
        sc.view_settings.view_transform = "Standard"
        sc.view_settings.exposure = p["g0"]
        sc["photometric"] = json.dumps(p)
    if op.get("glb"):
        bpy.ops.export_scene.gltf(filepath=op["glb"], export_apply=True)
    bpy.ops.wm.save_as_mainfile(filepath=op["blend"], compress=True)


OPS = {k[3:]: f for k, f in list(globals().items()) if k.startswith("op_")}


def main(path):
    job = json.load(open(path))
    t0 = time.time()
    res = {"errors": build(job["scene"]), "ops": []}
    for op in job["ops"]:
        if op.get("out"):
            os.makedirs(op["out"], exist_ok=True)
        res["ops"].append(OPS[op["op"]](job["cameras"], op))
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(job["result"], "w"))


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else sys.argv[1])
