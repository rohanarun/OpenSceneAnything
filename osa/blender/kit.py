"""Detailed, physically based building blocks for generators (mixed into Ctx)."""
import math
import bpy
import numpy as np


def frame_from(d):
    d = d / np.linalg.norm(d)
    a = np.cross(d, [0, 0, 1.0]) if abs(d[2]) < 0.95 else np.cross(d, [1.0, 0, 0])
    a /= np.linalg.norm(a)
    return a, np.cross(d, a), d


class Kit:
    def np_rng(self):
        return np.random.default_rng(self.rng.randrange(2 ** 31))

    def raw_mesh(self, name, verts, faces, material=None, label=None, element=None, role=None, base=(0, 0, 0), yaw=0.0,
                 smooth=False, shade=None):
        """Large meshes from arrays. faces: (n, 3|4) int array. shade: per-face 0-1 value, read by surface(varied=True)."""
        verts, faces = np.asarray(verts, np.float32), np.asarray(faces, np.int32)
        n, k = faces.shape
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(verts))
        me.vertices.foreach_set("co", verts.ravel())
        me.loops.add(n * k)
        me.loops.foreach_set("vertex_index", faces.ravel())
        me.polygons.add(n)
        me.polygons.foreach_set("loop_start", np.arange(n, dtype=np.int32) * k)
        if smooth:
            me.polygons.foreach_set("use_smooth", np.ones(n, bool))
        if shade is not None:
            me.attributes.new("shade", "FLOAT", "FACE").data.foreach_set("value", np.asarray(shade, np.float32))
        me.update(calc_edges=True)
        o = bpy.data.objects.new(name, me)
        self.collection.objects.link(o)
        o.location, o.rotation_euler = base, (0, 0, yaw)
        return self.tag(o, label or name, element, role, material)

    # ---------------------------------------------------------------- materials
    def surface(self, name, color, roughness=0.85, metallic=0.0, variation=0.25, scale=1.0, bump=0.3, grain=60.0,
                dirt=0.4, dirt_color=(0.07, 0.055, 0.04), splash=0.0, streaks=0.0, varied=False, specular=0.4, stretch=None, courses=None, mortar=0.45):
        """Weathered material: stains at several scales, dirt in crevices (ambient occlusion), a damp band of height
        `splash` metres above z=0, vertical rain `streaks` 0-1, micro bump. stretch=(1, 1, .06) runs the pattern along z, for wood grain. varied=True adds per-tile tone from `shade`."""
        m = bpy.data.materials.new(f"{self.component}.{name}")
        m.use_nodes = True
        nt, L = m.node_tree, m.node_tree.links
        b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        new = lambda k: nt.nodes.new("ShaderNode" + k)
        pos = new("NewGeometry").outputs["Position"]
        world = pos
        if stretch:
            sm = new("Mapping")
            sm.inputs["Scale"].default_value = stretch
            L.new(pos, sm.inputs["Vector"])
            pos = sm.outputs[0]

        def noise(s, detail=8, vec=pos, rough=0.6):
            t = new("TexNoise")
            t.inputs["Scale"].default_value, t.inputs["Detail"].default_value, t.inputs["Roughness"].default_value = s, detail, rough
            L.new(vec, t.inputs["Vector"])
            return t.outputs[0]

        def remap(v, a, b_, c, d):
            r = new("MapRange")
            for i, x in zip(("From Min", "From Max", "To Min", "To Max"), (a, b_, c, d)):
                r.inputs[i].default_value = x
            L.new(v, r.inputs["Value"])
            return r.outputs[0]

        def math_(op, a, c):
            n = new("Math")
            n.operation = op
            for i, x in enumerate((a, c)):
                if isinstance(x, (int, float)):
                    n.inputs[i].default_value = x
                else:
                    L.new(x, n.inputs[i])
            return n.outputs[0]
        # tone: product of large, medium and fine variation, as a value multiplier
        tone = math_("MULTIPLY", remap(noise(0.5 * scale), 0.3, 0.7, 1 - variation, 1 + variation * 0.6),
                     remap(noise(6 * scale), 0.3, 0.7, 1 - variation * 0.5, 1 + variation * 0.4))
        if varied:
            at = new("Attribute")
            at.attribute_name = "shade"
            tone = math_("MULTIPLY", tone, remap(at.outputs["Fac"], 0, 1, 0.6, 1.3))
        if streaks:
            mp = new("Mapping")
            mp.inputs["Scale"].default_value = (5, 5, 0.25)
            L.new(world, mp.inputs["Vector"])
            tone = math_("MULTIPLY", tone, remap(noise(1.0, 6, mp.outputs[0]), 0.45, 0.75, 1, 1 - 0.55 * streaks))
        joint = None
        if courses:
            geo, sep, vec = new("NewGeometry"), new("SeparateXYZ"), new("CombineXYZ")
            nrm = new("SeparateXYZ")
            L.new(world, sep.inputs[0])
            L.new(geo.outputs["True Normal"], nrm.inputs[0])
            along = math_("SUBTRACT", math_("MULTIPLY", sep.outputs[1], nrm.outputs[0]), math_("MULTIPLY", sep.outputs[0], nrm.outputs[1]))
            wob = remap(noise(1.7, 2), 0.3, 0.7, -0.12 * courses[1], 0.12 * courses[1])
            L.new(along, vec.inputs[0])
            L.new(math_("ADD", sep.outputs[2], wob), vec.inputs[1])
            bk = new("TexBrick")
            for k_, v_ in (("Color1", (.75, .75, .75, 1)), ("Color2", (1.2, 1.2, 1.2, 1)), ("Mortar", (1 - mortar,) * 3 + (1,)), ("Scale", 1.0),
                           ("Brick Width", courses[0]), ("Row Height", courses[1]), ("Mortar Size", 0.07 * courses[1]), ("Mortar Smooth", 0.4)):
                bk.inputs[k_].default_value = v_
            L.new(vec.outputs[0], bk.inputs["Vector"])
            tone = math_("MULTIPLY", tone, bk.outputs[0])
            joint = bk.outputs[1]
        hsv = new("HueSaturation")
        hsv.inputs["Color"].default_value = (*color[:3], 1)
        L.new(tone, hsv.inputs["Value"])
        L.new(remap(noise(1.3 * scale, 3), 0.3, 0.7, 0.485, 0.515), hsv.inputs["Hue"])
        L.new(remap(noise(0.8 * scale, 4), 0.3, 0.7, 0.75, 1.1), hsv.inputs["Saturation"])
        # dirt mask
        ao = new("AmbientOcclusion")
        ao.samples, ao.inputs["Distance"].default_value = 4, 0.25
        mask = math_("MULTIPLY", remap(ao.outputs["AO"], 0.35, 0.95, 1, 0), dirt)
        if splash:
            sep = new("SeparateXYZ")
            L.new(world, sep.inputs[0])
            edge = math_("ADD", sep.outputs[2], remap(noise(2.5), 0.3, 0.7, -0.4 * splash, 0.4 * splash))
            mask = math_("MAXIMUM", mask, remap(edge, 0, splash, 0.75, 0))
        mix = new("Mix")
        mix.data_type = "RGBA"
        col = [s for s in mix.inputs if s.type == "RGBA"]
        L.new(mask, mix.inputs[0])
        L.new(hsv.outputs[0], col[0])
        col[1].default_value = (*dirt_color, 1)
        L.new(next(s for s in mix.outputs if s.type == "RGBA"), b.inputs["Base Color"])
        L.new(remap(noise(4 * scale), 0.3, 0.7, max(0.03, roughness - 0.12), min(1, roughness + 0.1)), b.inputs["Roughness"])
        b.inputs["Metallic"].default_value = metallic
        b.inputs["Specular IOR Level"].default_value = specular
        height = math_("ADD", math_("MULTIPLY", noise(grain, 4), 0.25), noise(grain / 8, 8))
        if joint is not None:
            height = math_("SUBTRACT", height, math_("MULTIPLY", joint, 1.2))
        bp = new("Bump")
        bp.inputs["Strength"].default_value, bp.inputs["Distance"].default_value = bump, 0.02 if grain >= 20 else 0.4 / grain
        L.new(height, bp.inputs["Height"])
        L.new(bp.outputs[0], b.inputs["Normal"])
        return m

    def leaf_material(self, name, color, back=None, roughness=0.45):
        """Leaves with light shining through, and per-leaf tone from `shade`."""
        m = bpy.data.materials.new(f"{self.component}.{name}")
        m.use_nodes = True
        nt, L = m.node_tree, m.node_tree.links
        b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        at, ramp, tr, mix = (nt.nodes.new("ShaderNode" + k) for k in ("Attribute", "ValToRGB", "BsdfTranslucent", "MixShader"))
        at.attribute_name = "shade"
        e = ramp.color_ramp.elements
        e[0].color = (*[max(0.02, 0.5 * c) for c in color], 1)
        e[1].color = (*[min(0.9, c * k) for c, k in zip(color, (1.9, 1.5, 1.3))], 1)
        L.new(at.outputs["Fac"], ramp.inputs[0])
        L.new(ramp.outputs[0], b.inputs["Base Color"])
        b.inputs["Roughness"].default_value = roughness
        tr.inputs[0].default_value = (*(back or [min(0.9, c * k) for c, k in zip(color, (2.4, 2.2, 1.0))]), 1)
        mix.inputs[0].default_value = 0.35
        L.new(b.outputs[0], mix.inputs[1])
        L.new(tr.outputs[0], mix.inputs[2])
        L.new(mix.outputs[0], out.inputs["Surface"])
        return m

    def glass(self, name="glass", tint=(0.8, 0.85, 0.85)):
        m = self.material(name, tint, roughness=0.02, transmission=1.0)
        next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["IOR"].default_value = 1.45
        return m

    # ---------------------------------------------------------------- masonry
    def rounded_box(self, name, size, base=(0, 0, 0), yaw=0.0, bevel=0.01, segments=2, **kw):
        """Box with bevelled edges: real edges catch light."""
        o = self.box(name, size, base, yaw, **kw)
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=min(bevel, 0.4 * min(size)), segments=segments, affect="EDGES", profile=0.5)
        bm.to_mesh(o.data)
        bm.free()
        return o

    def hewn(self, name, size, base=(0, 0, 0), yaw=0.0, rough=0.008, bevel=0.02, cell=0.06, **kw):
        """Dressed stone or old timber: subdivided block whose faces and edges are uneven."""
        import bmesh
        from mathutils import Vector, noise
        o = self.rounded_box(name, size, base, yaw, bevel, 2, **kw)
        bm = bmesh.new()
        bm.from_mesh(o.data)
        for axis in range(3):
            n = min(40, int(size[axis] / cell))
            lo = 0 if axis == 2 else -size[axis] / 2
            for k in range(1, n):
                co, no = Vector(), Vector()
                co[axis], no[axis] = lo + k * size[axis] / n, 1
                bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=co, plane_no=no)
        off = Vector([self.rng.uniform(-50, 50) for _ in range(3)])
        for v in bm.verts:
            v.co += rough * (noise.noise_vector(v.co * 5 + off) + 0.6 * noise.noise_vector(v.co * 17 + off))
        bm.to_mesh(o.data)
        bm.free()
        o.data.shade_smooth()
        return o

    def wall(self, name, width, height, thickness, openings=(), base=(0, 0, 0), yaw=0.0, relief=0.0, **kw):
        """Solid wall along local x with real holes. openings: [(x centre, sill z, width, height)]. The outer face is at
        local y=0 and thickness goes back (+y)."""
        eps = 1e-6
        xs = sorted({-width / 2, width / 2, *(x + s * w / 2 for x, _, w, _ in openings for s in (-1, 1))})
        zs = sorted({0.0, height, *(q for _, z, _, h in openings for q in (z, z + h))})
        solid = np.array([[not any(x - w / 2 - eps < (a + b) / 2 < x + w / 2 + eps and z - eps < (c + d) / 2 < z + h + eps
                                   for x, z, w, h in openings) for c, d in zip(zs, zs[1:])] for a, b in zip(xs, xs[1:])])
        vid, V, F = {}, [], []

        def v(i, j, k):
            if (i, j, k) not in vid:
                vid[i, j, k] = len(V)
                V.append((xs[i], j * thickness, zs[k]))
            return vid[i, j, k]
        full = lambda i, k: 0 <= i < solid.shape[0] and 0 <= k < solid.shape[1] and solid[i, k]
        for i in range(solid.shape[0]):
            for k in range(solid.shape[1]):
                if not solid[i, k]:
                    continue
                F.append((v(i, 0, k), v(i + 1, 0, k), v(i + 1, 0, k + 1), v(i, 0, k + 1)))
                F.append((v(i + 1, 1, k), v(i, 1, k), v(i, 1, k + 1), v(i + 1, 1, k + 1)))
                if not full(i - 1, k):
                    F.append((v(i, 1, k), v(i, 0, k), v(i, 0, k + 1), v(i, 1, k + 1)))
                if not full(i + 1, k):
                    F.append((v(i + 1, 0, k), v(i + 1, 1, k), v(i + 1, 1, k + 1), v(i + 1, 0, k + 1)))
                if not full(i, k - 1):
                    F.append((v(i, 1, k), v(i + 1, 1, k), v(i + 1, 0, k), v(i, 0, k)))
                if not full(i, k + 1):
                    F.append((v(i, 0, k + 1), v(i + 1, 0, k + 1), v(i + 1, 1, k + 1), v(i, 1, k + 1)))
        return self.raw_mesh(name, V, F, base=base, yaw=yaw, **kw)

    def window(self, name, width, height, base, yaw=0.0, frame=None, pane=None, cols=2, rows=3, shutters=None, sill=None,
               recess=0.14, element=None):
        """Casement window for a wall() opening: base is the opening's bottom centre on the outer face."""
        c, s = math.cos(yaw), math.sin(yaw)
        at = lambda u, v, z=0.0: (base[0] + c * u - s * v, base[1] + s * u + c * v, base[2] + z)
        frame = frame or self.surface(name + " paint", (0.62, 0.6, 0.55), 0.5, bump=0.1, dirt=0.5)
        pane = pane or self.glass(name + " glass")
        kw, t = dict(element=element), 0.055
        for n, u, z, w, h in (("left", -width / 2 + t / 2, 0, t, height), ("right", width / 2 - t / 2, 0, t, height),
                              ("bottom", 0, 0, width - 2 * t, t), ("top", 0, height - t, width - 2 * t, t)):
            self.rounded_box(f"{name}_{n}", (w + .004, 0.07, h), at(u, recess, z), yaw, 0.006, material=frame, label="window frame", **kw)
        for i in range(1, cols):
            self.rounded_box(f"{name}_mullion{i}", (0.03 if cols % 2 or i != cols // 2 else 0.07, 0.05, height - t), at(-width / 2 + i * width / cols, recess, t / 2),
                             yaw, 0.004, material=frame, label="mullion", **kw)
        for i in range(1, rows):
            self.rounded_box(f"{name}_bar{i}", (width - t, 0.035, 0.025), at(0, recess, i * height / rows), yaw, 0.004, material=frame, label="glazing bar", **kw)
        self.box(name + "_pane", (width - t, 0.006, height - t), at(0, recess, t / 2), yaw, material=pane, label="window pane", **kw)
        if sill:
            self.rounded_box(name + "_sill", (width + 0.24, 0.3, 0.07), at(0, 0.06, -0.07), yaw, 0.012, material=sill, label="window sill", **kw)
        if shutters:
            for sgn in (-1, 1):
                self.shutter(f"{name}_shutter{'LR'[sgn > 0]}", width / 2, height, at(sgn * (width * 0.75 + 0.02), -0.028), yaw, shutters, element)

    def shutter(self, name, width, height, base, yaw, material, element=None, pitch=0.045):
        """Louvred shutter as one mesh: frame plus tilted slats."""
        V, F = [], []

        def add(cx, z0, w, h, d=0.035, tilt=0.0):
            n = len(V)
            for z in (0, h):
                for x, y in ((-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2)):
                    V.append((cx + x, y + tilt * (z / h - 0.5), z0 + z))
            F.extend([tuple(n + i for i in f) for f in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))])
        r = 0.055
        add(-width / 2 + r / 2, 0, r, height), add(width / 2 - r / 2, 0, r, height)
        for z in (0, height / 2 - r / 2, height - r):
            add(0, z, width - 2 * r + .004, r)
        for z in np.arange(r + 0.01, height - r - pitch, pitch):
            if abs(z + pitch / 2 - height / 2) > r:
                add(0, z, width - 2 * r + .004, pitch * 0.95, 0.008, 0.028)
        return self.raw_mesh(name, V, F, base=base, yaw=yaw, material=material, label="shutter", element=element)

    def roof_tiles(self, name, width, run, rise, base, yaw=0.0, tile=(0.2, 0.34), **kw):
        """One slope of overlapping barrel tiles, as a single mesh. base: middle of the eave; the slope rises towards +y."""
        r = self.np_rng()
        L = math.hypot(run, rise)
        nx, ny, seg = int(width / tile[0]), int(math.ceil(L / tile[1])), 7
        ca, sa = run / L, rise / L
        V, F, S = [], [], []
        ang = np.linspace(0, math.pi, seg)
        for j in range(ny):
            for i in range(nx):
                for kind in (0, 1):          # channel tile, then cover tile
                    cx = -width / 2 + (i + 0.5 + 0.5 * kind) * tile[0] + r.normal(0, 0.004)
                    y0, ln = j * tile[1] - 0.06 + r.normal(0, 0.006), tile[1] * 1.3
                    rad, turn, lift = tile[0] * (0.36 if kind else 0.33), r.normal(0, 0.015), r.normal(0, 0.003)
                    n = len(V)
                    for end, q in ((0, 1.0), (1, 0.85)):
                        for th in (0.0, 0.014):
                            for a in ang:
                                x, h = math.cos(a) * (rad * q + th), math.sin(a) * (rad * q + th) * (1 if kind else -0.55)
                                h += (0.035 if kind else 0.055) + (0.02 if end == 0 else 0) + lift
                                y = y0 + end * ln
                                X = cx + x + turn * end * ln
                                V.append((X, y * ca - h * sa, y * sa + h * ca))
                    idx = lambda e, t, k: n + e * 2 * seg + t * seg + k
                    for k in range(seg - 1):
                        F += [(idx(0, 1, k), idx(0, 1, k + 1), idx(1, 1, k + 1), idx(1, 1, k)), (idx(0, 0, k + 1), idx(0, 0, k), idx(1, 0, k), idx(1, 0, k + 1)),
                              (idx(0, 0, k), idx(0, 0, k + 1), idx(0, 1, k + 1), idx(0, 1, k)), (idx(1, 0, k + 1), idx(1, 0, k), idx(1, 1, k), idx(1, 1, k + 1))]
                    for k in (0, seg - 1):
                        F.append((idx(0, 0, k), idx(0, 1, k), idx(1, 1, k), idx(1, 0, k)))
                    S += [r.beta(2, 2)] * (4 * (seg - 1) + 2)
        return self.raw_mesh(name, V, F, base=base, yaw=yaw, shade=S, **kw)

    def paving(self, name, x_range, y_range, stone=(0.17, 0.13), height=0.035, z=0.0, wear=0.3, slope=None, **kw):
        """Individually rounded setts in staggered courses, as one mesh. Lay it over a ground plane at the joint level."""
        r = self.np_rng()
        g = 5
        t = np.linspace(-1, 1, g)
        u, v = np.meshgrid(t, t)
        dome = (1 - np.abs(u) ** 5) * (1 - np.abs(v) ** 5)
        sq = np.sign(u) * np.abs(u) ** 0.8, np.sign(v) * np.abs(v) ** 0.8
        q = [(a * g + b, a * g + b + 1, (a + 1) * g + b + 1, (a + 1) * g + b) for a in range(g - 1) for b in range(g - 1)]
        rows = np.arange(y_range[0], y_range[1], stone[1])
        C = []
        for j, y in enumerate(rows):
            x = x_range[0] - r.uniform(0, stone[0])
            while x < x_range[1]:
                w = stone[0] * r.uniform(0.75, 1.25)
                C.append((x + w / 2, y + r.normal(0, 0.006), w))
                x += w
        C = np.array(C)
        n = len(C)
        w, d = C[:, 2] * r.uniform(0.44, 0.475, n), stone[1] * r.uniform(0.42, 0.475, n)
        a = r.normal(0, 0.05, n)
        X, Y = sq[0].ravel()[None] * w[:, None], sq[1].ravel()[None] * d[:, None]
        X, Y = X + r.normal(0, 0.003, X.shape), Y + r.normal(0, 0.003, Y.shape)
        Z = dome.ravel()[None] * height * r.uniform(1 - wear, 1 + wear, n)[:, None] - 0.01
        Z = Z + (X * r.normal(0, 0.05, n)[:, None] + Y * r.normal(0, 0.05, n)[:, None]) * dome.ravel()[None] + r.normal(0, 0.001, X.shape)
        P = np.stack([C[:, :1] + X * np.cos(a)[:, None] - Y * np.sin(a)[:, None], C[:, 1:2] + X * np.sin(a)[:, None] + Y * np.cos(a)[:, None], Z + z], -1)
        F = (np.array(q)[None] + (np.arange(n) * g * g)[:, None, None]).reshape(-1, 4)
        return self.raw_mesh(name, P.reshape(-1, 3), F, shade=np.repeat(r.beta(2, 2, n), len(q)), smooth=True, **{"role": "detail", **kw})

    # ---------------------------------------------------------------- vegetation
    def leaves(self, name, points, normals, size, material, droop=0.4, aspect=0.55, **kw):
        """One folded, pointed leaf per point, as a single mesh."""
        r = self.np_rng()
        P, N = np.asarray(points, float), np.asarray(normals, float)
        n = len(P)
        N = N + r.normal(0, 0.45, (n, 3))
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
        D = np.cross(N, r.normal(size=(n, 3)))
        D[:, 2] -= droop
        D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-9
        A = np.cross(N, D)
        A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-9
        N = np.cross(D, A)
        s = size * r.uniform(0.6, 1.25, n)
        # outline along the midrib: base, two shoulders, tip; halves folded up
        shape = [(0, 0, 0), (0.35, 0.5, 0.10), (0.75, 0.33, 0.04), (1, 0, -0.12), (0.75, -0.33, 0.04), (0.35, -0.5, 0.10), (0.5, 0, 0)]
        V = np.stack([P + s[:, None] * (a * D + b * aspect * A + c * N) for a, b, c in shape], 1)
        f = np.array([(0, 6, 2, 1), (6, 3, 3, 2), (0, 5, 4, 6), (6, 4, 3, 3)])
        tri = np.array([(0, 6, 1), (1, 6, 2), (2, 6, 3), (0, 5, 6), (5, 4, 6), (4, 3, 6)])
        del f
        F = (tri[None] + (np.arange(n) * 7)[:, None, None]).reshape(-1, 3)
        return self.raw_mesh(name, V.reshape(-1, 3), F, material=material, shade=np.repeat(r.beta(2, 2.5, n), 6), **{"role": "detail", "label": "leaves", **kw})

    def tree(self, name, height, crown_radius, base=(0, 0, 0), trunk_radius=None, clear=0.3, leaf_size=0.09, leaves=22000,
             bark=None, leaf=None, lean=0.04, element=None):
        """Broadleaf tree: branches grown towards points filling the crown (space colonization), then leaves on the twigs."""
        r = self.np_rng()
        trunk_radius = trunk_radius or 0.022 * height + 0.03
        z0, rz = height * clear, height * (1 - clear) / 2
        c = np.array([lean * height, 0, z0 + rz])
        # lumpy crown: a few overlapping ellipsoids rather than one ball
        cen = np.vstack([c, c + r.normal(size=(9, 3)) * [0.5 * crown_radius, 0.5 * crown_radius, 0.42 * rz]])
        rad = np.r_[0.62, r.uniform(0.32, 0.55, 9)]
        q = c + r.uniform(-1, 1, (9000, 3)) * [crown_radius, crown_radius, rz]
        e = np.array([crown_radius, crown_radius, rz])
        q = q[(np.linalg.norm((q[:, None] - cen) / e, axis=2) < rad).any(1)][:1500]
        step = height / 32
        nodes, parent = [np.zeros(3)], [-1]
        while nodes[-1][2] < z0:
            nodes.append(nodes[-1] + np.array([lean * step + r.normal(0, 0.06) * step, r.normal(0, 0.06) * step, step]))
            parent.append(len(nodes) - 2)
        alive = q
        for _ in range(110):
            if not len(alive) or len(nodes) > 5000:
                break
            Nn = np.array(nodes)
            d = np.linalg.norm(alive[:, None] - Nn[None], axis=2)
            near = d.argmin(1)
            grown = 0
            for k in np.unique(near):
                v = alive[near == k] - Nn[k]
                g = (v / np.linalg.norm(v, axis=1, keepdims=True)).mean(0) + r.normal(0, 0.12, 3) + [0, 0, 0.05]
                p = Nn[k] + step * 0.8 * g / (np.linalg.norm(g) + 1e-9)
                if np.linalg.norm(Nn - p, axis=1).min() > 0.25 * step:
                    nodes.append(p), parent.append(int(k))
                    grown += 1
            alive = alive[np.linalg.norm(alive[:, None] - np.array(nodes)[None], axis=2).min(1) > 1.1 * step]
            if not grown:
                break
        Nn, par = np.array(nodes), np.array(parent)
        tips = np.ones(len(Nn))
        kids = np.zeros(len(Nn), int)
        for i in range(len(Nn) - 1, 0, -1):
            kids[par[i]] += 1
        w = np.where(kids == 0, 1.0, 0.0)
        for i in range(len(Nn) - 1, 0, -1):
            w[par[i]] += w[i]
        R = trunk_radius * (w / w[0]) ** 0.45
        R = np.maximum(R, 0.004)
        k = min(int(z0 / step), len(R))
        R[:3] *= np.array([1.5, 1.2, 1.06])
        # one ring per node; the thickest child continues its parent's ring, other branches start inside the limb
        seg = 10
        heir = {}
        for i in range(1, len(Nn)):
            if par[i] not in heir or R[i] > R[heir[par[i]]]:
                heir[par[i]] = i
        d = Nn - Nn[np.maximum(par, 0)]
        d[0] = d[1]
        ang = 2 * math.pi * np.arange(seg) / seg

        def ring(p, direction, radius):
            q = direction / (np.linalg.norm(direction) + 1e-9)
            ref = np.array([1.0, 0, 0]) if abs(q[0]) < 0.9 else np.array([0, 1.0, 0])
            x = ref - (ref @ q) * q
            x /= np.linalg.norm(x)
            flute = 1 + 0.07 * np.cos(3 * ang + 1) + 0.04 * np.cos(5 * ang)
            return p + radius * (flute * np.cos(ang))[:, None] * x + radius * (flute * np.sin(ang))[:, None] * np.cross(q, x)
        V = [ring(Nn[i], d[i] + (d[heir[i]] if i in heir else 0), R[i]) for i in range(len(Nn))]
        F = []
        for i in range(1, len(Nn)):
            start = par[i]
            if heir[par[i]] != i:
                V.append(ring(Nn[par[i]], d[i], min(R[i] * 1.3, R[par[i]] * 0.95)))
                start = len(V) - 1
            F += [(start * seg + k, start * seg + (k + 1) % seg, i * seg + (k + 1) % seg, i * seg + k) for k in range(seg)]
        V = np.concatenate(V)
        bark = bark or self.surface(name + " bark", (0.13, 0.095, 0.065), 0.95, bump=1.0, grain=25, variation=0.4, dirt=0.3)
        self.raw_mesh(name + "_wood", V, F, base=base, material=bark, label="trunk and branches", element=element, smooth=True, role="detail")
        twig = np.where(R < 0.22 * trunk_radius)[0]
        pick = r.choice(twig if len(twig) else np.arange(1, len(Nn)), leaves)
        P = Nn[par[pick]] + r.uniform(0, 1, (leaves, 1)) * (Nn[pick] - Nn[par[pick]]) + r.normal(0, 0.55 * step, (leaves, 3))
        out = (P - c) / e
        leaf = leaf or self.leaf_material(name + " leaf", (0.07, 0.135, 0.03))
        self.leaves(name + "_leaves", P, out + [0, 0, 0.7], leaf_size, leaf, base=base, element=element)

    def shrub(self, name, radius, height, base=(0, 0, 0), leaf_size=0.05, leaves=3500, leaf=None, element=None, flowers=None, flower_count=60):
        """Leafy mound; flowers: optional colour."""
        r = self.np_rng()
        d = r.normal(size=(leaves, 3))
        d[:, 2] = np.abs(d[:, 2])
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        lump = 1 + 0.22 * np.sin(5 * d[:, 0] + r.uniform(0, 6)) * np.cos(4 * d[:, 1] + r.uniform(0, 6))
        P = d * r.uniform(0.45, 1.0, (leaves, 1)) ** 0.5 * lump[:, None] * [radius, radius, height]
        self.leaves(name + "_leaves", P, d, leaf_size, leaf or self.leaf_material(name + " leaf", (0.06, 0.12, 0.03)), base=base, element=element)
        if flowers:
            k = r.choice(leaves, flower_count)
            pet = np.repeat(P[k] + d[k] * leaf_size, 6, 0)
            self.leaves(name + "_flowers", pet, np.repeat(d[k], 6, 0), leaf_size * 0.8, self.leaf_material(name + " petal", flowers, flowers),
                        droop=0, aspect=0.9, base=base, element=element, label="flowers")

    def ivy(self, name, spots, base, yaw=0.0, leaf_size=0.085, density=900, leaf=None, element=None):
        """Climber on a wall face (local x-z plane, facing -y). spots: [(x, z, radius_x, radius_z)] ellipses to cover."""
        r = self.np_rng()
        P = []
        for x, z, a, b in spots:
            n = int(density * math.pi * a * b)
            t, q = r.uniform(0, 2 * math.pi, n), np.sqrt(r.uniform(0, 1, n))
            edge = 1 + 0.25 * np.sin(5 * t + x) + 0.15 * np.sin(11 * t + z)
            P.append(np.stack([x + a * q * edge * np.cos(t), -np.abs(r.normal(0.02, 0.05, n)) * (1.3 - q), z + b * q * edge * np.sin(t)], 1))
        P = np.vstack(P)
        P = P[P[:, 2] > 0.02]
        N = np.tile([0, -1.0, 0.35], (len(P), 1))
        self.leaves(name, P, N, leaf_size, leaf or self.leaf_material(name + " leaf", (0.05, 0.11, 0.025)), droop=1.2, aspect=0.9,
                    base=base, yaw=yaw, element=element, label="climbing plant")

    def grass(self, name, x_range, y_range, height=0.12, density=400, material=None, keep=None, z=0.0, **kw):
        """Blades scattered over a rectangle; keep(x, y) -> bool array limits where."""
        r = self.np_rng()
        n = int(density * (x_range[1] - x_range[0]) * (y_range[1] - y_range[0]))
        x, y = r.uniform(*x_range, n), r.uniform(*y_range, n)
        if keep is not None:
            k = keep(x, y)
            x, y = x[k], y[k]
        n = len(x)
        h, t = height * r.uniform(0.4, 1.3, n), r.uniform(0, 2 * math.pi, n)
        b, w = r.uniform(0.1, 0.7, n) * h, 0.0035 * np.ones(n)
        d, s = np.stack([np.cos(t), np.sin(t)], 1), np.stack([-np.sin(t), np.cos(t)], 1)
        o = np.stack([x, y], 1)
        lv = [(o + s * w[:, None], z * np.ones(n)), (o - s * w[:, None], z * np.ones(n)), (o + d * .35 * b[:, None] - s * .8 * w[:, None], z + .6 * h),
              (o + d * .35 * b[:, None] + s * .8 * w[:, None], z + .6 * h), (o + d * b[:, None], z + h)]
        V = np.stack([np.c_[p, q] for p, q in lv], 1).reshape(-1, 3)
        F = (np.array([(0, 1, 2), (0, 2, 3), (3, 2, 4)])[None] + (np.arange(n) * 5)[:, None, None]).reshape(-1, 3)
        return self.raw_mesh(name, V, F, material=material or self.leaf_material(name + " blade", (0.08, 0.13, 0.03)),
                             shade=np.repeat(r.beta(2, 2, n), 3), **{"role": "detail", "label": "grass", **kw})

    # ---------------------------------------------------------------- landscape
    @staticmethod
    def height(grid, x, y):
        """Bilinear height of a terrain grid (see osa/terrain.py) at arrays x, y."""
        Z = np.asarray(grid["z"], float).reshape(grid["ny"], grid["nx"])
        u = np.clip((np.asarray(x, float) - grid["x0"]) / grid["cell"], 0, grid["nx"] - 1.001)
        v = np.clip((np.asarray(y, float) - grid["y0"]) / grid["cell"], 0, grid["ny"] - 1.001)
        i, j = u.astype(int), v.astype(int)
        a, b = u - i, v - j
        return (Z[j, i] * (1 - a) + Z[j, i + 1] * a) * (1 - b) + (Z[j + 1, i] * (1 - a) + Z[j + 1, i + 1] * a) * b

    def terrain(self, name, grid, step=None, relief=0.0, material=None, keep=None, **kw):
        """Terrain mesh from a grid, refined to `step` metres, with fractal relief of the given amplitude."""
        from mathutils import Vector, noise
        s = step or grid["cell"]
        xs = np.arange(grid["x0"], grid["x0"] + grid["cell"] * (grid["nx"] - 1) + 1e-6, s)
        ys = np.arange(grid["y0"], grid["y0"] + grid["cell"] * (grid["ny"] - 1) + 1e-6, s)
        X, Y = np.meshgrid(xs, ys)
        Z = self.height(grid, X, Y)
        if relief:
            f = 0.12 / s
            Z = Z + relief * np.array([noise.fractal(Vector((x * f, y * f, 3.1)), 0.9, 2.1, 5) for x, y in zip(X.ravel(), Y.ravel())]).reshape(X.shape)
        n = len(xs)
        q = (np.arange(len(ys) - 1)[:, None] * n + np.arange(n - 1)[None]).ravel()
        if keep is not None:
            q = q[keep(X.ravel()[q], Y.ravel()[q])]
        return self.raw_mesh(name, np.stack([X, Y, Z], -1).reshape(-1, 3), np.stack([q, q + 1, q + n + 1, q + n], 1), material=material, smooth=True,
                             **{"role": "ground", "label": "terrain", **kw})

    def rocks(self, name, points, sizes, material, flat=0.75, **kw):
        """Many irregular boulders as one mesh: jittered cubes with cut corners, sunk slightly into the ground."""
        r = self.np_rng()
        P, S = np.asarray(points, float), np.asarray(sizes, float)
        n = len(P)
        c = np.array([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], float) * [.5, .5, .5]
        V = c[None] * (1 + r.uniform(-.32, .32, (n, 8, 3))) * r.uniform(.7, 1.3, (n, 1, 3)) * [1, 1, flat]
        a = r.uniform(0, 2 * math.pi, n)
        x = V[..., 0] * np.cos(a)[:, None] - V[..., 1] * np.sin(a)[:, None]
        y = V[..., 0] * np.sin(a)[:, None] + V[..., 1] * np.cos(a)[:, None]
        V = np.stack([x, y, V[..., 2] + .3 * flat + x * r.normal(0, .2, (n, 1))], -1) * S[:, None, None] + P[:, None]
        f = np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
        return self.raw_mesh(name, V.reshape(-1, 3), (f[None] + 8 * np.arange(n)[:, None, None]).reshape(-1, 4), material=material,
                             shade=np.repeat(r.beta(2, 2, n), 6), **{"role": "detail", "label": "rocks", **kw})

    def boxes(self, name, centers, sizes, yaws, material=None, tint=None, **kw):
        """Many upright boxes (bottom centre, size, yaw) as one mesh, with per-box tone in `shade`."""
        P, S, a = np.asarray(centers, float), np.asarray(sizes, float), np.broadcast_to(np.asarray(yaws, float), len(centers))
        c = np.array([(-.5, -.5, 0), (.5, -.5, 0), (.5, .5, 0), (-.5, .5, 0), (-.5, -.5, 1), (.5, -.5, 1), (.5, .5, 1), (-.5, .5, 1)])
        V = c[None] * S[:, None]
        x, y = V[..., 0] * np.cos(a)[:, None] - V[..., 1] * np.sin(a)[:, None], V[..., 0] * np.sin(a)[:, None] + V[..., 1] * np.cos(a)[:, None]
        V = np.stack([x, y, V[..., 2]], -1) + P[:, None]
        f = np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
        t = self.np_rng().beta(2, 2, len(P)) if tint is None else np.asarray(tint, float)
        return self.raw_mesh(name, V.reshape(-1, 3), (f[None] + 8 * np.arange(len(P))[:, None, None]).reshape(-1, 4), material=material,
                             shade=np.repeat(t, 6), **{"role": "detail", **kw})
