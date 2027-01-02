"""Build and render a video-textured scene written by `osa/projection.py`.

    python -m osa.blender.projected scene.npz textures views.json renders [--width 1920] [--samples 12] [--blend scene.blend]

views.json is a list of {"name", "c2w"} with OpenCV camera axes. Surfaces show the video as emission, so there are no lights.
"""
import argparse
import json
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix


def projection_material(name, folder, files, C, K, size):
    """Sum of the texture frames, each looked up through its own camera and weighted per vertex by attribute view<k>."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    tree = m.node_tree
    tree.nodes.clear()
    node, link = lambda kind: tree.nodes.new("ShaderNode" + kind), tree.links.new

    def math(op, *args):
        q = node("Math")
        q.operation = op
        for i, x in enumerate(args):
            if isinstance(x, (int, float)):
                q.inputs[i].default_value = x
            else:
                link(x, q.inputs[i])
        return q.outputs[0]

    def vector(op, a, b=None, scale=None):
        q = node("VectorMath")
        q.operation = op
        link(a, q.inputs[0])
        if b is not None:
            if hasattr(b, "links"):
                link(b, q.inputs[1])
            else:
                q.inputs[1].default_value = b
        if scale is not None:
            link(scale, q.inputs["Scale"])
        return q.outputs["Value"] if op == "DOT_PRODUCT" else q.outputs[0]

    position, total, weight = node("NewGeometry").outputs["Position"], None, None
    w, h = size
    for k, file in enumerate(files):
        d = vector("SUBTRACT", position, C[k][:3, 3])
        x, y, z = (vector("DOT_PRODUCT", d, C[k][:3, i]) for i in range(3))
        uv = node("CombineXYZ")
        link(math("ADD", math("MULTIPLY", math("DIVIDE", x, z), float(K[0, 0] / w)), float(K[0, 2] / w)), uv.inputs[0])
        link(math("SUBTRACT", float(1 - K[1, 2] / h), math("MULTIPLY", math("DIVIDE", y, z), float(K[1, 1] / h))), uv.inputs[1])
        image = node("TexImage")
        image.image = bpy.data.images.load(str(Path(folder).resolve() / file), check_existing=True)
        image.image.colorspace_settings.name = "Non-Color"
        image.extension = "EXTEND"
        link(uv.outputs[0], image.inputs[0])
        attribute, gain = node("Attribute"), node("Value")
        attribute.attribute_name = f"view{k}"
        gain.name = f"gain{k}"
        gain.outputs[0].default_value = 1.
        part = math("MULTIPLY", attribute.outputs["Fac"], gain.outputs[0])
        color = vector("SCALE", image.outputs[0], scale=part)
        total = color if total is None else vector("ADD", total, color)
        weight = part if weight is None else math("ADD", weight, part)
    total = vector("SCALE", total, scale=math("DIVIDE", 1., math("MAXIMUM", weight, 1e-12)))
    emission, out = node("Emission"), node("OutputMaterial")
    link(total, emission.inputs[0])
    link(emission.outputs[0], out.inputs[0])
    m.cycles.emission_sampling = "NONE"
    return m


def add_mesh(name, vertices, faces, weights, material):
    me, corners = bpy.data.meshes.new(name), faces.shape[1]
    me.vertices.add(len(vertices))
    me.vertices.foreach_set("co", vertices.astype(np.float32).ravel())
    me.loops.add(faces.size)
    me.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(0, faces.size, corners, dtype=np.int32))
    me.update(calc_edges=True)
    for k in range(weights.shape[1]):
        me.attributes.new(f"view{k}", "FLOAT", "POINT").data.foreach_set("value", weights[:, k].astype(np.float32).copy())
    me.materials.append(material)
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    return o


def build(scene, textures, background=(.34, .25, .13)):
    """One object per label (or one surface), plus optional ground and sky plates. Returns the data and its materials."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    D = np.load(scene, allow_pickle=True)
    info = json.loads((Path(textures) / "names.json").read_text())
    shared = textures, D["C"], D["K"], info["size"]
    make = lambda name, files: projection_material(name, shared[0], files, *shared[1:])
    surface = make("Video projection", info["t"])
    plate = make("Background plate", info["b"]) if "GP" in D else None
    if "objs" in D:
        for i, name in enumerate(D["names"]):
            f = D["F"][D["objs"] == i]
            if len(f):
                used, inverse = np.unique(f, return_inverse=True)
                add_mesh(str(name), D["P"][used], inverse.reshape(f.shape), D["W"][used], surface)
    else:
        add_mesh("surface", D["P"], D["F"], D["W"], surface)
    if plate:
        add_mesh("ground", D["GP"], D["GF"], D["GW"], plate)
        add_mesh("sky", D["SP"], D["SF"], D["SW"], plate)
    world = bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    next(n for n in world.node_tree.nodes if n.type == "BACKGROUND").inputs[0].default_value = (*background, 1)
    return D, info["size"], [m for m in (surface, plate) if m]


def render(D, size, materials, views, out, width=1920, samples=12):
    sc, K, (w, h) = bpy.context.scene, D["K"], size
    sc.render.engine = "CYCLES"
    c = sc.cycles
    c.samples, c.use_denoising, c.max_bounces, c.use_adaptive_sampling = samples, False, 0, False
    c.pixel_filter_type, c.filter_width = "BLACKMAN_HARRIS", 1.2
    sc.view_settings.view_transform = "Raw"
    r = sc.render
    r.resolution_x, r.resolution_y, r.use_persistent_data = width, round(width * h / w), True
    r.image_settings.file_format = "PNG"
    data = bpy.data.cameras.new("Camera")
    camera = bpy.data.objects.new("Camera", data)
    sc.collection.objects.link(camera)
    sc.camera = camera
    data.sensor_width, data.lens = 36, 36 * K[0, 0] / w
    data.shift_x, data.shift_y = (w / 2 - K[0, 2]) / w, (K[1, 2] - h / 2) / w
    data.clip_start, data.clip_end = .02, 1e5
    for v in views:
        M = np.array(v["c2w"])
        camera.matrix_world = Matrix((M @ np.diag([1, -1, -1, 1])).tolist())
        if "sigma" in D:                                  # favour the texture frames filmed from closest to this camera
            s = float(D["sigma"])
            d = np.linalg.norm(D["C"][:, :3, 3] - M[:3, 3], axis=1)
            g = np.exp(-((d - d.min()) / s) ** 2) + 1e-4 * np.exp(-d / (3 * s))
            for m in materials:
                for k in range(len(d)):
                    m.node_tree.nodes[f"gain{k}"].outputs[0].default_value = float(g[k])
        r.filepath = str(Path(out).resolve() / f"{v['name']}.png")
        bpy.ops.render.render(write_still=True)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("scene", "textures", "views", "out"):
        a.add_argument(name)
    a.add_argument("--width", type=int, default=1920)
    a.add_argument("--samples", type=int, default=12)
    a.add_argument("--blend", help="also save the scene here, textures packed")
    a = a.parse_args()
    D, size, materials = build(a.scene, a.textures)
    render(D, size, materials, json.loads(Path(a.views).read_text()), a.out, a.width, a.samples)
    if a.blend:
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(a.blend).resolve()), compress=True)


if __name__ == "__main__":
    main()
