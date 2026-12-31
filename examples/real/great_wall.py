"""Great Wall tower and ridge from an aerial clip. Metres; the tower is centred on the origin with its parapet near z=0."""
import math
import numpy as np


def build(ctx, p):
    S, G = ctx.surface, p["terrain"]
    H = lambda x, y: ctx.height(G, x, y)
    r = ctx.np_rng()
    brick = S("grey brick", (0.34, 0.255, 0.165), .95, variation=.5, scale=.8, bump=.8, grain=14, dirt=.6, dirt_color=(.06, .045, .03), streaks=.6, courses=(.62, .24))
    pale = S("worn paving", (0.50, 0.43, 0.33), .9, variation=.35, scale=.7, bump=.6, grain=9, dirt=.5)
    stone = S("base stone", (0.29, 0.22, 0.15), .95, variation=.6, scale=1.1, bump=.9, grain=10, dirt=.6, courses=(1.1, .42), streaks=.4)
    earth = S("hillside", (0.115, 0.075, 0.045), 1.0, variation=.45, scale=.07, bump=.8, grain=1.6, dirt=.3)
    dark = S("dark interior", (.022, .017, .013), 1.0, bump=.1)
    wood = S("old timber", (.16, .075, .035), .85, bump=.4)
    ctx.terrain("hills", G, step=2.5, relief=2.2, material=earth, label="hillside")

    def tower(name, x, y, yaw, w, d, top, depth, merlons=6, detail=True):
        """Hollow battlemented tower with real window openings. top = parapet height, depth = height of the walls."""
        c, s = math.cos(yaw), math.sin(yaw)
        P = lambda u, v, z: (x + c * u - s * v, y + s * u + c * v, top + z)
        t = .85
        for k, (L, a, off) in enumerate(((w, 0, -d / 2), (d, math.pi / 2, -w / 2), (w, math.pi, -d / 2), (d, 3 * math.pi / 2, -w / 2))):
            n = np.array([math.sin(a), -math.cos(a)]) * -off
            o = P(n[0], n[1], -depth)
            win = [(u * L, depth - 3.75, .62, 1.05) for u in (-.27, -.05, .10)] + [(.30 * L, depth - 4.6, .85, 1.75)] if k == 0 else \
                [(u * L, depth - 3.7, .62, 1.1) for u in (-.3, .02, .32)] + ([(.02 * L + .02, depth - 3.7, .62, 1.1)] if 0 else [])
            ctx.wall(f"{name}_wall{k}", L, depth - .75, t, win if detail else [], o, yaw + a, material=brick, label="tower wall")
            ca, sa = math.cos(yaw + a), math.sin(yaw + a)
            Q = lambda u, v, z: (o[0] + ca * u - sa * v, o[1] + sa * u + ca * v, top + z)
            for (u, zz, ww, hh) in win if detail else []:            # arched heads
                for q in (-1, 1):
                    ctx.mesh("arch_corner", [Q(u + q * ww / 2, .02, zz + hh - depth), Q(u + q * ww / 2, .02, zz + hh - ww * .45 - depth), Q(u + q * ww * .08, .02, zz + hh - depth),
                                              Q(u + q * ww / 2, .5, zz + hh - depth), Q(u + q * ww / 2, .5, zz + hh - ww * .45 - depth), Q(u + q * ww * .08, .5, zz + hh - depth)],
                             [(0, 1, 2), (5, 4, 3), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)], material=brick, label="arched window head")
                ctx.box("window_dark", (ww + .1, .05, hh + .1), Q(u, .75, zz - .05 - depth), yaw + a, material=dark, label="window recess")
            ctx.rounded_box(f"{name}_string{k}", (L + .24, .3, .16), Q(0, .03, -1.9), yaw + a, .02, material=brick, label="string course")
            m = merlons if k % 2 == 0 else max(3, int(merlons * d / w))
            for j in range(m):
                u = (j + .5) / m * L - L / 2
                hh = .95 * (r.uniform(.75, 1.05) if r.uniform() > (.45 if k == 0 else .2) else r.uniform(.2, .6))
                ctx.hewn(f"{name}_merlon", (L / m * .64, .42, hh), Q(u, .22, -.78), yaw + a, rough=.05, bevel=.04, cell=.3, material=brick, label="merlon")
        ctx.box(name + "_deck", (w - 2 * t + .1, d - 2 * t + .1, .4), P(0, 0, -4.3), yaw, material=stone, label="tower floor")
        if detail:      # ruined upper chamber seen from above: piers and lintels
            for v, us in ((1.0, (-3.0, -1.9, -.6, .6, 1.9, 3.0)), (-1.1, (-3.1, 3.1))):
                for u in us:
                    ctx.hewn("pier", (.62, .75, 2.5 * r.uniform(.8, 1.05)), P(u, v, -3.95), yaw, rough=.06, cell=.35, material=brick, label="chamber pier")
            ctx.hewn("chamber_wall", (w - 2 * t, .55, 1.0), P(0, 1.05, -1.75), yaw, rough=.07, cell=.35, material=brick, label="chamber wall")
            for u in (-2.4, 0, 2.4):
                ctx.box("lintel", (1.6, .3, .16), P(u, .72, -1.85), yaw, material=wood, label="timber lintel")
        ctx.box(name + "_base", (w + .25, d + .25, 14), P(0, 0, -depth - 12.6), yaw, material=stone, label="tower base")

    w, d, yaw = p["tower"]
    tower("tower", 0.05, .1, yaw, w, d, .35, 9.5)

    def curtain(name, pts, width, top_off, parapet=.85, fall=7.0, step=1.2):
        """Wall walk along a 3D path: paved top, two parapets with crenels, battered faces."""
        P = np.array(pts, float)
        seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]
        from numpy import interp
        q = np.arange(0, seg[-1], step)
        C = np.stack([interp(q, seg, P[:, i]) for i in range(3)], 1)
        ker = np.ones(5) / 5
        C = np.stack([np.convolve(np.pad(C[:, i], 2, "edge"), ker, "valid") for i in range(3)], 1)
        T = np.gradient(C[:, :2], axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        N = np.c_[-T[:, 1], T[:, 0]]
        n = len(C)
        zt = C[:, 2] + top_off
        rough = lambda a: r.normal(0, a, n)
        rows = []
        for off, dz in ((width / 2 + .75, -fall), (width / 2 + .12, 0), (width / 2 - .25, 0), (-width / 2 + .25, 0), (-width / 2 - .12, 0), (-width / 2 - .75, -fall)):
            e = off + rough(.05)
            rows.append(np.c_[C[:, :2] + N * e[:, None], zt + dz + rough(.03)])
        V = np.concatenate(rows)
        F = [((k + 1) * n + i, k * n + i, k * n + i + 1, (k + 1) * n + i + 1) for k in range(5) for i in range(n - 1)]
        ctx.raw_mesh(name, V, F, material=stone, label="wall body", role="detail")
        V2 = np.concatenate([rows[2] + [0, 0, .03], rows[3] + [0, 0, .03]])
        ctx.raw_mesh(name + "_walk", V2, [(n + i, i, i + 1, n + i + 1) for i in range(n - 1)], material=pale, label="wall walk", role="detail")
        B, Sz, A = [], [], []
        ang = np.arctan2(T[:, 1], T[:, 0])
        for sg in (-1, 1):
            for i in range(n):
                if r.uniform() < .08:
                    continue
                h = parapet * r.uniform(.55, 1.05) * (1 if i % 3 else .55)
                o = C[i, :2] + N[i] * sg * (width / 2 - .1)
                B.append((*o, zt[i] - .05)), Sz.append((step * 1.02, .45, h)), A.append(ang[i])
        ctx.boxes(name + "_parapet", B, Sz, A, material=brick, tint=r.beta(2, 2, len(B)), label="parapet")
    curtain("wall_main", p["path"], 4.4, 0)
    curtain("wall_ramp", p["ramp"], 3.4, 0, parapet=1.0, fall=6)
    curtain("wall_far", p["far_path"], 4.2, 0, step=2.4)
    for i, (x, y, z, yw, a, b, h) in enumerate(p["far_towers"]):
        tower(f"far_tower_{i}", x, y, yw, a, b, z, h, 6, False)

    # bare winter scrub: thousands of twig tufts, thicker in gullies
    path = np.array([q[:2] for q in p["path"] + p["ramp"] + p["far_path"]], float)

    def scrub(name, xr, yr, n, size, col, blades=9):
        x, y = r.uniform(*xr, n), r.uniform(*yr, n)
        dist = np.min(np.hypot(x[:, None] - path[None, :, 0], y[:, None] - path[None, :, 1]), 1)
        patch = np.sin(x * .13) + np.sin(y * .11 + x * .05) + r.normal(0, .8, n)
        k = (dist > 3.6) & (np.maximum(np.abs(x) - w / 2, np.abs(y) - d / 2) > 1.2) & (patch > -1.4)
        x, y = x[k], y[k]
        m = len(x)
        base = np.repeat(np.c_[x, y, H(x, y)], blades, 0)
        s = np.repeat(size * r.uniform(.5, 1.5, m), blades)
        a, lean = r.uniform(0, 2 * math.pi, m * blades), r.uniform(.15, 1.15, m * blades)
        tip = base + np.c_[np.cos(a) * lean, np.sin(a) * lean, r.uniform(.6, 1.2, m * blades)] * s[:, None]
        mid = base * .45 + tip * .55 + r.normal(0, .12, base.shape) * s[:, None]
        sd = np.c_[-np.sin(a), np.cos(a), np.zeros(len(a))] * (s * .055)[:, None]
        V = np.stack([base - sd * .4, base + sd * .4, mid + sd * 1.5, tip, mid - sd * 1.5], 1).reshape(-1, 3)
        F = (np.array([(0, 1, 2), (0, 2, 4), (4, 2, 3)])[None] + 5 * np.arange(len(a))[:, None, None]).reshape(-1, 3)
        ctx.raw_mesh(name, V, F, material=ctx.leaf_material(name + " twigs", col, col, .9), shade=np.repeat(r.beta(2, 2, len(a)), 3), label="winter scrub", role="detail")
    x0, x1 = G["x0"], G["x0"] + G["cell"] * (G["nx"] - 1)
    y0, y1 = G["y0"], G["y0"] + G["cell"] * (G["ny"] - 1)
    scrub("scrub_near_warm", (4, 42), (-32, 60), 18000, .38, (.21, .105, .045), 14)
    scrub("scrub_near_dark", (-42, 6), (-32, 60), 18000, .38, (.14, .10, .066), 14)
    scrub("scrub_mid", (x0, 60), (30, 170), 30000, .62, (.15, .105, .072), 8)
    scrub("scrub_far", (x0, x1), (120, y1), 26000, 1.2, (.15, .105, .075), 5)
    # leafless bushes: twig clouds scattered in the terrain's own shape, merged per zone and tone
    def bushes(name, xr, yr, n, size, tones, twigs, leaf):
        x, y = r.uniform(*xr, n), r.uniform(*yr, n)
        q = np.min(np.hypot(x[:, None] - path[None, :, 0], y[:, None] - path[None, :, 1]), 1)
        keep = (q > 3.2 + size) & (np.maximum(np.abs(x) - w / 2, np.abs(y) - d / 2) > 1.4) & (np.sin(x * .21 + 1) + np.sin(y * .17) + r.normal(0, .7, n) > -2.0)
        x, y = x[keep], y[keep]
        wall_x = np.interp(y, [q[1] for q in p["path"]], [q[0] for q in p["path"]])
        warm = np.where(np.where(y > 0, x > wall_x, x > 5), .92, .08) > r.uniform(0, 1, len(x))
        for tag, sel in (("warm", warm), ("dark", ~warm)):
            c = np.c_[x, y, H(x, y)][sel]
            if not len(c):
                continue
            m, sz = len(c), size * r.uniform(.5, 1.5, len(c))
            u = r.normal(size=(m, twigs, 3))
            u[..., 2] = np.abs(u[..., 2]) * .9
            u /= np.linalg.norm(u, axis=-1, keepdims=True)
            rad = r.uniform(.25, 1, (m, twigs, 1)) ** .6 * (1 + .35 * np.sin(4 * u[..., :1] + r.uniform(0, 6, (m, 1, 1))))
            P = c[:, None] + u * rad * sz[:, None, None] * [1, 1, .95]
            ctx.leaves(f"{name}_{tag}", P.reshape(-1, 3), u.reshape(-1, 3), leaf, ctx.leaf_material(f"{name} {tag}", tones[tag], tones[tag], .9), droop=-.5, aspect=.28, label="winter shrubs")
    tones = {"warm": (.25, .115, .045), "dark": (.125, .095, .066)}
    bushes("shrubs_near", (-45, 45), (-32, 70), 3600, 1.0, tones, 78, .38)
    bushes("shrubs_mid", (x0 + 5, 45), (45, 170), 4200, 1.65, tones, 44, .7)
    bushes("shrubs_far", (x0 + 5, x1 - 5), (150, y1 - 5), 3400, 2.7, tones, 26, 1.3)
    # distant ranges
    for i, (dist, zb, amp, col) in enumerate(p["ranges"]):
        a = np.linspace(-1.35, 1.35, 260)
        from mathutils import Vector, noise
        crest = np.array([noise.fractal(Vector((q * 3.1 + i * 9, i * 2.7, 0)), .9, 2.1, 6) for q in a])
        X, Y = np.sin(a) * dist, np.cos(a) * dist
        V = np.concatenate([np.c_[X * k, Y * k, zb + amp * (.75 + crest) * g - (1 - g) * 90] for k, g in ((1.0, 0), (1.0, .5), (1.0, 1))])
        n = len(a)
        ctx.raw_mesh(f"range{i}", V, [(k * n + j, (k + 1) * n + j, (k + 1) * n + j + 1, k * n + j + 1) for k in range(2) for j in range(n - 1)], smooth=True,
                     material=S(f"range {i}", [.35 * q for q in col], 1.0, variation=.04, scale=.004, bump=0, dirt=0), label="distant mountains", role="detail")
