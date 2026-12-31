"""Pyramid of Menkaure from an orbiting drone clip. Metres; the base is centred on the origin."""
import math
import numpy as np


def pyramid(ctx, name, cx, cy, base, h, course, block, mat, yaw=0.0, wear=0.3, gash=None, top=1.0, z0=0.0, core=None, casing=None):
    """Coursed masonry of individual blocks around a solid core."""
    r = ctx.np_rng()
    n = int(h * top / course)
    C, S, A, T = [], [], [], []
    for k in range(n):
        z = k * course
        half = base / 2 * (1 - z / h)
        if half < block * .6:
            C.append((0, 0, z)), S.append((2 * half + .3, 2 * half + .3, course)), A.append(0), T.append(.6)
            continue
        m = max(1, int(2 * half / block))
        for side in range(4):
            u = (np.arange(m) + .5) / m * 2 * half - half + r.normal(0, .08, m)
            d = 4.0 * np.ones(m)
            inset = np.abs(r.normal(0, wear * .35, m)) + abs(r.normal(0, wear * 1.5)) + (r.uniform(0, 1, m) < .10) * r.uniform(.3, 1.2, m) * wear / .3
            hh = course * r.uniform(.94, 1.08, m)
            if casing and side == casing[0] and z < casing[1]:
                inset *= .15
            if gash and side == 0:
                g = (np.abs(u - gash[0] - .5 * np.sin(z * .3)) < gash[1] * r.uniform(.7, 1.2, m)) & (z > gash[2]) & (z < gash[3])
                inset = np.where(g, 9.0, inset)
            rad = half - inset - d / 2
            a = side * math.pi / 2
            C += list(zip(np.cos(a) * u + np.sin(a) * rad, np.sin(a) * u - np.cos(a) * rad, np.full(m, z)))
            S += list(zip(np.full(m, 2 * half / m) * r.uniform(.98, 1.05, m), d, hh))
            A += [a + q for q in r.normal(0, .015, m)]
            T += list(r.beta(2, 2, m))
    C = np.array(C)
    c, s = math.cos(yaw), math.sin(yaw)
    C = np.c_[cx + c * C[:, 0] - s * C[:, 1], cy + s * C[:, 0] + c * C[:, 1], z0 + C[:, 2]]
    ctx.boxes(name + "_blocks", C, S, np.array(A) + yaw, material=mat, tint=T, label="pyramid blocks")
    b, q = base / 2 - 6.0, h * top * .985
    t = max(.02, (1 - top) * b)
    ctx.mesh(name + "_core", [(-b, -b, -4), (b, -b, -4), (b, b, -4), (-b, b, -4), (-t, -t, q - 2.4), (t, -t, q - 2.4), (t, t, q - 2.4), (-t, t, q - 2.4)],
             [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], material=core or mat, location=(cx, cy, z0), rotation=(0, 0, yaw), label="pyramid core")


def build(ctx, p):
    S, G = ctx.surface, p["terrain"]
    sand = S("sand", (0.66, 0.43, 0.17), 0.95, variation=.13, scale=.02, bump=.5, grain=1.4, dirt=.1, dirt_color=(.25, .14, .06))
    lime = S("limestone blocks", (0.60, 0.40, 0.18), 0.95, variation=.25, scale=.15, bump=.7, grain=6, dirt=.75, dirt_color=(.10, .055, .025), varied=True)
    dark = S("weathered core", (0.30, 0.18, 0.08), 0.95, variation=.35, scale=.2, bump=.8, grain=5, dirt=.6)
    rub = S("rubble", (0.42, 0.265, 0.115), 0.95, variation=.4, scale=.3, bump=.6, grain=5, dirt=.6, dirt_color=(.09, .05, .025), varied=True)
    pale = S("pale paving", (0.62, 0.45, 0.25), 0.9, variation=.15, scale=.15, bump=.3, grain=5)
    H = lambda x, y: ctx.height(G, x, y)
    ctx.terrain("desert", G, step=3.0, relief=1.3, material=sand, label="desert")
    pyramid(ctx, "menkaure", 0, 0, 104.6, 63, 1.0, 1.7, lime, wear=.36, gash=(1.5, 2.3, 15, 36), top=.985, core=dark, casing=(0, 6.5))
    for i, (x, y, b, h, t, w) in enumerate(p["satellites"]):
        z = float(H(x, y))
        pyramid(ctx, f"queen_{i + 1}", x, y, b, h, 1.35 if i else .95, 1.9, rub if i else lime, wear=.8 if i else .4, top=t, z0=z - .6, core=dark)
    r = ctx.np_rng()
    # rubble skirt round the base, densest against the masonry, and separate debris fields
    P, Z = [], []
    n = 60000
    side, u, d = r.integers(0, 4, n), r.uniform(-1, 1, n) * 62, 51 + r.exponential(6.5, n)
    keep = np.abs(u) < d + 2
    ang = side * math.pi / 2
    lump = np.sin(u * .21 + side) + np.sin(u * .09 + 2 * side) + np.sin(u * .5) * .4 > -1.1 + .06 * (d - 51)
    k = keep & lump & ~((side == 0) & (np.abs(u) < 11))
    x, y = np.cos(ang) * u + np.sin(ang) * d, np.sin(ang) * u - np.cos(ang) * d
    P.append(np.c_[x, y][k]), Z.append(np.clip(r.lognormal(-1.2, .75, n)[k], .2, 2.4))
    for cx, cy, a, b, m, s in p["debris"]:
        m = m * 6
        q = r.normal(size=(m, 2)) * [a, b] * .6
        P.append(q + [cx, cy]), Z.append(np.clip(r.lognormal(math.log(s * .36), .5, m), .2, 2.4))
    q = np.c_[r.uniform(G["x0"], -G["x0"], 5000), r.uniform(G["y0"], -G["y0"], 5000)]
    q = q[np.abs(q).max(1) > 60]
    P.append(q), Z.append(np.clip(r.lognormal(-.7, .5, len(q)), .2, 1.6))
    P, Z = np.vstack(P), np.concatenate(Z)
    ctx.rocks("rubble", np.c_[P, H(P[:, 0], P[:, 1]) + .15], Z, rub, label="limestone rubble")
    # mortuary temples: roofless enclosures of thick, broken walls
    for name, x, y, w, d, yaw, h, rooms in p["temples"]:
        c, s = math.cos(yaw), math.sin(yaw)
        C, D, A = [], [], []

        def run(u0, v0, u1, v1, hh):
            L = math.hypot(u1 - u0, v1 - v0)
            m = max(1, int(L / 2.2))
            for k in range(m):
                t = (k + .5) / m
                uu, vv = u0 + t * (u1 - u0), v0 + t * (v1 - v0)
                for lev in range(max(1, int(hh / 1.1 * r.uniform(.55, 1.1)))):
                    C.append((x + c * uu - s * vv, y + s * uu + c * vv, 1.1 * lev)), D.append((L / m * .98, 1.9 * r.uniform(.85, 1.1), 1.12)), A.append(yaw + math.atan2(v1 - v0, u1 - u0) + r.normal(0, .02))
        a, b = w / 2, d / 2
        for q in ((-a, -b, a, -b), (a, -b, a, b), (a, b, -a, b), (-a, b, -a, -b)):
            run(*q, h)
        for q in rooms:
            run(*[t * (a if i % 2 == 0 else b) for i, t in enumerate(q)], h * .75)
        C = np.array(C)
        C[:, 2] += H(C[:, 0], C[:, 1]) - .3
        ctx.boxes(name, C, D, A, material=rub, label="temple wall")
        ctx.box(name + "_floor", (w, d, .5), (x, y, float(H(x, y)) - .25), yaw, material=pale, label="temple floor")
    for i, (x0, y0, x1, y1, w, h) in enumerate(p["slabs"]):       # causeway and roads, draped on the terrain
        m = 40
        t = np.linspace(0, 1, m)
        X, Y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
        nx, ny = -(y1 - y0), x1 - x0
        l = math.hypot(nx, ny)
        nx, ny = nx / l * w / 2, ny / l * w / 2
        z = H(X, Y) + h
        V = np.concatenate([np.c_[X - nx, Y - ny, z], np.c_[X + nx, Y + ny, z], np.c_[X - nx, Y - ny, z - 1.5], np.c_[X + nx, Y + ny, z - 1.5]])
        F = [f for k in range(m - 1) for f in ((k, k + 1, m + k + 1, m + k), (2 * m + k, 2 * m + k + 1, k + 1, k), (m + k, m + k + 1, 3 * m + k + 1, 3 * m + k))]
        ctx.raw_mesh(f"causeway{i}", V, F, material=pale, label="causeway", role="detail")
    skin = S("clothing", (.12, .09, .08), .9, varied=True)
    n = 26
    q = np.c_[r.uniform(8, 30, n), r.uniform(-125, -72, n)]
    ctx.boxes("visitors", np.c_[q, H(q[:, 0], q[:, 1]) + .1], np.tile([.55, .4, 1.7], (n, 1)), r.uniform(0, 3, n), material=skin, label="visitors")
    z = float(H(125, -300))
    red = S("tent red", (.5, .04, .02), .7)
    ctx.box("tent", (17, 9, 4), (124, -317, float(H(124, -317))), .1, material=red, label="red tent")
