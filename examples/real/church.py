"""Church interior from a pivoting phone clip. Dimensions come from bearings; metres; nave runs along +y."""
import math
import numpy as np

A, B, D, YC = 6.2, -4.8, 28.4, 10.2          # nave walls x=A and x=B, far wall y=D, nave starts at y=YC
CX = (A + B) / 2
TX, TL, TR, TC = 17.8, 4.9, -6.0, -0.55      # transept: far wall x=TX, side walls, ridge y
EAVE, RIDGE = 6.7, 8.75
WINS = [11.4, 15.5, 19.6, 23.7]


def build(ctx, p):
    S = ctx.surface
    mint = S("mint wall paint", (0.43, 0.70, 0.545), 0.6, variation=0.05, scale=0.3, bump=0.05, grain=40, dirt=0.18, streaks=0.0, dirt_color=(.16, .2, .15))
    mint2 = S("mint trim", (0.50, 0.74, 0.60), 0.55, variation=0.08, bump=0.05, dirt=0.3, dirt_color=(.16, .2, .15))
    tan = S("tan dado", (0.66, 0.46, 0.22), 0.55, variation=0.15, bump=0.06, dirt=0.4)
    ceil = S("pink-grey ceiling", (0.74, 0.65, 0.61), 0.9, variation=0.10, scale=.6, bump=0.05, dirt=0.15)
    pink = S("pink cornice line", (0.55, 0.36, 0.31), 0.8, variation=0.1, bump=0.05)
    floor = S("worn terrazzo", (0.46, 0.44, 0.38), 0.28, variation=0.10, scale=.8, bump=0.04, grain=120, dirt=0.3)
    cream = S("cream column paint", (0.74, 0.60, 0.36), 0.5, variation=0.07, scale=.6, bump=0.05, grain=30, dirt=0.3)
    wood = S("dark bench wood", (0.045, 0.026, 0.020), 0.16, variation=0.5, scale=4, bump=0.2, grain=90, dirt=0.2, stretch=(0.08, 1, 1), specular=.6)
    frame = S("dark green joinery", (0.030, 0.050, 0.047), 0.5, variation=0.3, bump=0.1, dirt=0.3)
    carved = S("carved wood", (0.27, 0.115, 0.05), 0.4, variation=0.5, scale=6, bump=0.6, grain=60, dirt=0.8)
    white = S("white enamel", (0.62, 0.62, 0.58), 0.4, variation=0.1, bump=0.03)
    metal = S("fan enamel", (0.34, 0.31, 0.26), 0.4, metallic=.3, variation=0.2, bump=0.03)
    black = S("black plastic", (0.025, 0.025, 0.025), 0.6, bump=0.05)
    lead = S("window tracery", (0.70, 0.68, 0.58), 0.6, variation=0.05, bump=0.05)
    pane = {k: ctx.material("pane " + k, c, emission=e, light=e * p.get("window_light", 9.0) * (.12 if k == "vent" else 1)) for k, c, e in (
        ("white", (0.95, 0.97, 1.0), 3.2), ("cream", (1.0, 0.86, 0.50), 2.2), ("green", (0.05, 0.58, 0.36), 1.5), ("amber", (1.0, 0.45, 0.05), 1.6), ("blue", (0.18, 0.48, 1.0), 1.5), ("vent", (1.0, .70, .60), .75), ("day", (0.72, 0.82, 1.0), 2.4))}

    ctx.mesh("floor", [(-16, -9, 0), (19, -9, 0), (19, 30, 0), (-16, 30, 0)], [(0, 1, 2, 3)], material=floor, label="floor", role="ground")

    # ---- walls: each is (start, end) in plan, interior on the left-hand side of the direction of travel
    def wall(name, a, b, h, openings=(), dado=True):
        """openings: (distance from start, sill, width, height)"""
        a, b = np.array(a, float), np.array(b, float)
        L = float(np.linalg.norm(b - a))
        yaw = math.atan2(*(b - a)[::-1])
        m = (a + b) / 2
        ctx.wall(name, L, h, 0.3, [(d - L / 2, z, w, q) for d, z, w, q in openings], (*m, 0), yaw, material=mint, label="wall")
        if dado:
            cuts = sorted((d - w / 2, d + w / 2) for d, z, w, q in openings if z < 0.3)
            x = 0
            for c0, c1 in cuts + [(L, L)]:
                if c0 - x > 0.05:
                    q = a + (b - a) / L * (x + c0) / 2
                    ctx.box(name + "_dado", (c0 - x, 0.05, 0.74), (*q, 0), yaw, material=tan, label="painted dado")
                    ctx.rounded_box(name + "_rail", (c0 - x, 0.075, 0.035), (*q, 0.735), yaw, 0.008, material=tan, label="dado rail")
                x = c1
        return lambda d, out=0.0, z=0.0: (*(a + (b - a) / L * d + out * np.array([(b - a)[1], -(b - a)[0]]) / L), z), yaw

    def rosette(name, at, yaw, r, colours, z):
        """Flower tracery with real glass panes: eight petals, a hub and corner pieces."""
        c, s = math.cos(yaw), math.sin(yaw)
        W = lambda u, v, w: (at[0] + c * u - s * v, at[1] + s * u + c * v, z + w)

        def poly(nm, pts, mat, v=0.1):
            n = len(pts)
            V = [W(x, v, y) for x, y in pts] + [W(x, v + .008, y) for x, y in pts]
            ctx.mesh(nm, V, [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))] + [(i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n)], material=mat, label="glass pane", role="luminaire")
        poly(name + "_hub", [(0.17 * r * math.cos(a), 0.17 * r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)], pane[colours[1]])
        V, F = [], []

        def bar(x0, y0, x1, y1, w=0.032):
            d = np.array([x1 - x0, y1 - y0])
            l = np.linalg.norm(d) + 1e-9
            q = np.array([-d[1], d[0]]) / l * w / 2
            n = len(V)
            for v in (0.05, 0.13):
                for x, y in ((x0 - q[0], y0 - q[1]), (x1 - q[0], y1 - q[1]), (x1 + q[0], y1 + q[1]), (x0 + q[0], y0 + q[1])):
                    V.append(W(x, v, y))
            F.extend(tuple(n + i for i in f) for f in ((0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)))
        N = 8
        for k in range(N):
            a = 2 * math.pi * k / N + math.pi / 8
            e = lambda q, t: (q * r * math.cos(a + t), q * r * math.sin(a + t))
            petal = [e(.2, -.32), e(.55, -.36), e(.76, -.27), e(.90, 0), e(.76, .27), e(.55, .36), e(.2, .32)]
            poly(f"{name}_petal{k}", petal, pane[colours[0]])
            for q0, q1 in zip(petal, petal[1:]):
                bar(*q0, *q1)
            b = a + math.pi / N
            g = lambda q, t: (q * r * math.cos(b + t), q * r * math.sin(b + t))
            poly(f"{name}_spandrel{k}", [g(.80, -.10), g(.98, -.34), g(.99, -.12), g(.99, .12), g(.98, .34), g(.80, .10), g(.62, 0)], pane[colours[2]], 0.105)
        for q in (.18, 1.0):
            t = np.linspace(0, 2 * math.pi, 33)
            for i in range(32):
                bar(q * r * math.cos(t[i]), q * r * math.sin(t[i]), q * r * math.cos(t[i + 1]), q * r * math.sin(t[i + 1]), .05 if q == 1 else .032)
        ctx.raw_mesh(name + "_tracery", V, F, material=lead, label="window tracery", role="detail")

    def arch_window(name, place, yaw, d, colours, sill=0.8, w=1.15, tall=1.5, state=0):
        """Double-leaf casement below, rose window above, moulded arch round both."""
        c, s = math.cos(yaw), math.sin(yaw)
        o = place(d)
        P = lambda u, v, z: (o[0] + c * u - s * v, o[1] + s * u + c * v, z)
        top, r = sill + tall, w / 2
        zc = top + 0.13 + r
        for sg in (-1, 1):
            ctx.rounded_box(f"{name}_jamb{sg}", (0.075, 0.14, tall), P(sg * (w / 2 - .03), .08, sill), yaw, .008, material=frame, label="window frame")
        ctx.rounded_box(name + "_transom", (w, 0.2, 0.13), P(0, .06, top), yaw, .01, material=mint2, label="transom")
        ctx.rounded_box(name + "_sill", (w + .2, 0.22, 0.06), P(0, -.01, sill - .06), yaw, .012, material=white, label="window sill")
        for sg in (-1, 1):
            shut = (state == 1 and sg < 0) or (state == 2 and sg > 0) or state == 3
            x = sg * w / 4
            if shut:
                ctx.shutter(f"{name}_leaf{sg}", w / 2 - .06, tall, P(x, .10, sill), yaw, frame)
                ctx.box(f"{name}_back{sg}", (w / 2 - .06, .02, tall), P(x, .16, sill), yaw, material=frame, label="shutter backing")
            else:
                ctx.box(f"{name}_day{sg}", (w / 2 - .05, .01, tall), P(x, .2, sill), yaw, material=pane["day"], label="daylight pane", role="luminaire")
                for q in (-.13, 0, .13):
                    ctx.box(f"{name}_grille{sg}{q}", (.014, .014, tall), P(x + q, .12, sill), yaw, material=frame, label="window grille")
                for zz in np.linspace(.2, tall - .2, 5):
                    ctx.box(f"{name}_bar{sg}{zz}", (w / 2 - .05, .012, .014), P(x, .12, sill + zz), yaw, material=frame, label="window grille")
        rosette(name + "_rose", o, yaw, r - .02, colours, zc)
        for k, col in ((-1, "blue"), (1, "blue")):       # little lower corners beside the rose
            q = [P(k * r, .1, top + .13), P(k * r * .45, .1, top + .13), P(k * r, .1, top + .13 + r * .55)]
            ctx.mesh(f"{name}_corner{k}", q + [(x + s * -.008, y + c * .008, z) for x, y, z in q], [(0, 1, 2), (5, 4, 3), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)], material=pane[col], label="glass pane", role="luminaire")
        V, F = [], []                                     # moulded surround: two steps
        for ra, rb, dep in ((r, r + .10, .07), (r + .10, r + .20, .035)):
            prof = [(-1, sill - .06)] + [None] * 0
            path = [(-1, sill - .06), (-1, zc)] + [(math.cos(t), t) for t in np.linspace(math.pi, 0, 25)][1:-1] + [(1, zc), (1, sill - .06)]
            n0 = len(V)
            pts = []
            for k, (x, t) in enumerate(path):
                for rad in (ra, rb):
                    pts.append((x * rad, t) if k in (0, 1, len(path) - 1, len(path) - 2) else (math.cos(t) * rad, zc + math.sin(t) * rad))
            for v in (-dep, .02):
                V += [P(x, v, z) for x, z in pts]
            m = len(pts)
            for k in range(len(path) - 1):
                a, b, e, f = n0 + 2 * k, n0 + 2 * k + 1, n0 + 2 * k + 3, n0 + 2 * k + 2
                F += [(a, b, e, f), (a + m, f + m, e + m, b + m), (a, f, f + m, a + m), (b, b + m, e + m, e)]
            F += [(n0, n0 + m, n0 + m + 1, n0 + 1), (n0 + m - 2, n0 + m - 1, n0 + 2 * m - 1, n0 + 2 * m - 2)]
        ctx.raw_mesh(name + "_arch", V, F, material=mint2, label="arch moulding")
        return zc

    op = lambda d, w=1.15, sill=0.8, tall=1.5: [(d, sill, w, tall), (d, sill + tall + .13, w, w)]
    # nave, right wall (x=A) seen travelling towards the far end
    H = EAVE + .1
    warm, cool, green = ("white", "cream", "blue"), ("cream", "amber", "cream"), ("green", "amber", "cream")
    at, yr = wall("nave_right", (A, D), (A, YC), H, [o for y in WINS for o in op(D - y)])
    for k, y in enumerate(WINS):
        arch_window(f"right_window{k}", at, yr, D - y, green, state=0)
    atl, yl = wall("nave_left", (B, YC), (B, D), H, [o for y in WINS for o in op(y - YC)])
    for k, y in enumerate(WINS):
        arch_window(f"left_window{k}", atl, yl, y - YC, warm if k else cool, state=2)

    def station(name, place, yaw, d, z=2.15, k=1.15):
        """Carved station of the cross: frame, pediment, niche and a small figure group."""
        c, s = math.cos(yaw), math.sin(yaw)
        o = place(d)
        P = lambda u, v, zz: (o[0] + c * u * k - s * v, o[1] + s * u * k + c * v, z + zz * k)
        ctx.rounded_box(name + "_base", (.80 * k, .22, .09 * k), P(0, -.11, 0), yaw, .012, material=carved, label="station of the cross")
        for sg in (-1, 1):
            ctx.lathe(name + "_col", [(.055, 0), (.075, .05), (.05, .12), (.06, .6), (.05, 1.18), (.08, 1.28)], P(sg * .31, -.13, .09), 12, material=carved, label="carved column")
        ctx.box(name + "_backing", (.68 * k, .05, 1.0 * k), P(0, -.025, .08), yaw, material=carved, label="station backing")
        V = [(-.42, 0), (.42, 0), (.36, .12), (.20, .22), (.10, .40), (0, .48), (-.10, .40), (-.20, .22), (-.36, .12)]
        n = len(V)
        ctx.mesh(name + "_pediment", [P(x, -.2, 1.03 + y) for x, y in V] + [P(x, 0, 1.03 + y) for x, y in V],
                 [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))] + [(i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n)], material=carved, label="carved pediment")
        for q, (x, h, col) in enumerate(((-.13, .62, (.30, .07, .05)), (.03, .74, (.42, .36, .27)), (.16, .58, (.05, .13, .28)))):
            m = S(f"{name} robe{q}", col, .6, variation=.3, bump=.2)
            ctx.lathe(f"{name}_figure{q}", [(r * k, q * h * k) for r, q in ((.085, 0), (.075, .45), (.085, .72), (.03, .8), (.05, .87), (.045, .95), (.01, 1))], P(x, -.1, .09), 12, material=m, label="painted figure", smooth=True)

    def speaker(name, place, d, z=2.0, h=1.0):
        yaw = place[1]
        o = place[0](d, .07)
        ctx.rounded_box(name, (.14, .12, h), (o[0], o[1], z), yaw, .02, material=white, label="column speaker")

    def tube(name, place, d, z=3.75, l=1.25, tilt=0.0):
        o = place[0](d, .05)
        ctx.rounded_box(name + "_batten", (l, .06, .07), (o[0], o[1], z), place[1], .01, material=metal, label="light batten")
        o = place[0](d, .10)
        ctx.rounded_box(name + "_tube", (l * .95, .035, .035), (o[0], o[1], z + .015), place[1], .015, material=white, label="fluorescent tube")
    for k, y in enumerate((13.45, 17.55, 21.65, 25.7)):
        station(f"station_r{k}", at, yr, D - y)
        station(f"station_l{k}", atl, yl, y - YC)
        tube(f"tube_r{k}", (at, yr), D - y, 4.2)
        tube(f"tube_l{k}", (atl, yl), y - YC, 4.2)
        speaker(f"speaker_r{k}", (at, yr), D - y + .72, 1.8, .9)
        speaker(f"speaker_l{k}", (atl, yl), y - YC - .72, 1.8, .9)

    # angled corner walls behind the columns, with their own low ceilings
    cr0, cr1 = (A, YC), (11.5, 3.45)
    Lr = math.dist(cr0, cr1)
    atc, yc = wall("corner_right", cr0, cr1, 5.3, [o for d in (1.72, 5.95) for o in op(d, 1.2, .66, 1.62)])
    for k, d in enumerate((1.72, 5.95)):
        arch_window(f"corner_window{k}", atc, yc, d, ("white", "cream", "white"), .66, 1.2, 1.62, state=2)
    tube("corner_tube", (atc, yc), 3.75, 3.75, 1.45)
    o = atc(3.75, .015)
    ctx.rounded_box("notice", (.26, .02, .34), (o[0], o[1], 1.62), yc, .004, material=S("blue notice", (.12, .36, .45), .5, bump=.02), label="blue notice")
    atL, yL = wall("corner_left", (-10.1, 3.45), (B, YC), 5.3, [o for d in (2.6, 6.7) for o in op(d, 1.2, .66, 1.62)])
    for k, d in enumerate((2.6, 6.7)):
        arch_window(f"corner_window_l{k}", atL, yL, d, ("white", "cream", "white"), .66, 1.2, 1.62, state=3)
    # transept
    att, yt = wall("transept_far", (TX, TL), (TX, TR), 8.9, [o for y in (2.4, .1, -2.05) for o in op(TL - y, 1.12, .8, 1.45)] + [(TL + 4.05, 0, 1.05, 2.1)])
    for k, (y, c) in enumerate(((2.4, green), (.1, ("cream", "amber", "cream")), (-2.05, warm))):
        arch_window(f"transept_window{k}", att, yt, TL - y, c, .8, 1.12, 1.45, state=(3, 1, 2)[k])
    ctx.box("transept_door", (.06, 1.05, 2.1), (TX + .12, -4.05, 0), material=frame, label="door")
    for k, y in enumerate((2.0, -.15, -2.3)):
        for q in range(3):
            ctx.box(f"vent{k}{q}", (.05, .72, .055), (TX - .02, y, 4.62 + .085 * q), material=pane["vent"], label="ventilator slot", role="luminaire")
    wall("transept_left", cr1, (TX, TL), EAVE)
    wall("transept_right", (TX, TR), (6.2, TR), EAVE)

    # far end of the nave: wall with three roses, gallery on two posts, doors under it
    ctx.wall("far_wall", A - B, 8.9, .3, [(-3.9 + (CX - CX), 0, 1.5, 2.3), (0, 0, 1.8, 2.5), (3.9, 0, 1.5, 2.3), (-3.35, 4.0, 1.3, 1.3), (3.35, 4.0, 1.3, 1.3), (0, 6.1, 1.6, 1.6)], (CX, D, 0), material=mint, label="far wall")
    for k, (x, r, z) in enumerate(((-3.35, .65, 4.65), (3.35, .65, 4.65), (0, .8, 6.9))):
        side, zc = (1.3 if k < 2 else 1.6) / 2 + .01, z      # wall plate with a round hole, closing the square opening
        t = np.linspace(0, 2 * math.pi, 49)[:-1]
        sq = [(np.clip(1.5 * math.cos(q), -1, 1) * side, np.clip(1.5 * math.sin(q), -1, 1) * side) for q in t]
        V = [(CX + x + r * math.cos(q), D + v, zc + r * math.sin(q)) for v in (.02, .10) for q in t] + [(CX + x + a, D + v, zc + b) for v in (.02, .10) for a, b in sq]
        F = [f for i in range(48) for j in [(i + 1) % 48] for f in ((i, j, 96 + j, 96 + i), (48 + i, 144 + i, 144 + j, 48 + j), (i, 48 + i, 48 + j, j), (96 + i, 96 + j, 144 + j, 144 + i))]
        ctx.raw_mesh(f"rose_plate{k}", V, F, material=mint, label="wall plate", role="detail")
        rosette(f"far_rose{k}", (CX + x, D), 0, r, ("white", "white", "white"), z)
    dark = S("dark doorway", (.018, .024, .022), .7, bump=.1)
    for k, (x, w, h) in enumerate(((-3.9, 1.5, 2.3), (0, 1.8, 2.5), (3.9, 1.5, 2.3))):
        ctx.box(f"far_door{k}", (w, .08, h), (CX + x, D + .15, 0), material=dark, label="far door")
        for sg in (-1, 1):
            ctx.rounded_box(f"far_door_jamb{k}{sg}", (.11, .09, h + .11), (CX + x + sg * (w / 2 + .055), D - .02, 0), bevel=.01, material=mint2, label="door surround")
    yg = D - 4.2
    ctx.rounded_box("gallery_slab", (A - B, 4.2, .24), (CX, D - 2.1, 3.05), bevel=.01, material=mint2, label="gallery floor")
    ctx.rounded_box("gallery_front", (A - B, .14, .55), (CX, yg, 3.0), bevel=.02, material=mint2, label="gallery front")
    ctx.rounded_box("gallery_cap", (A - B, .2, .06), (CX, yg, 3.53), bevel=.015, material=white, label="gallery coping")
    for zz in (3.9, 4.28):
        ctx.box("gallery_rail", (A - B, .035, .035), (CX, yg, zz), material=black, label="gallery rail")
    for x in np.linspace(B + .3, A - .3, 9):
        ctx.box("gallery_post", (.03, .03, .75), (x, yg, 3.55), material=black, label="gallery baluster")
    for x in (CX - 1.95, CX + 1.95):
        ctx.cylinder("gallery_column", .115, 3.06, (x, yg + .1, 0), segments=20, material=cream, label="gallery column", smooth=True)
    ctx.rounded_box("gallery_speaker", (.55, .4, .85), (CX - .2, yg + .32, 3.29), bevel=.03, material=black, label="loudspeaker")
    pew = S("reddish pew", (.16, .055, .03), .5, variation=.3, bump=.15)
    for x in (-3.0, 2.9):
        ctx.rounded_box("rear_table", (1.9, .55, .06), (CX + x, D - 2.2, .74), bevel=.01, material=pew, label="table")
        for sg in (-1, 1):
            ctx.box("rear_table_leg", (.07, .5, .74), (CX + x + sg * .85, D - 2.2, 0), material=pew, label="table leg")

    # ---- ceiling: two crossing gables, as one continuous surface, with haunched ribs
    slope = (RIDGE - EAVE) / ((A - B) / 2)
    gN = lambda x: RIDGE - slope * abs(x - CX)
    gT = lambda y: RIDGE - slope * abs(y - TC)
    xs = np.unique(np.r_[np.linspace(-10.1, TX, 60), CX, A, B])
    ys = np.unique(np.r_[np.linspace(TR, D, 72), TC, YC])
    V = [(x, y, max(gN(x) if B - .01 <= x <= A + .01 else 0, gT(y) if y <= YC else 0, 5.2)) for y in ys for x in xs]
    n = len(xs)
    F = [(j * n + i, (j + 1) * n + i, (j + 1) * n + i + 1, j * n + i + 1) for j in range(len(ys) - 1) for i in range(n - 1)
         if ys[j] < YC - .01 or (xs[i] >= B - .01 and xs[i + 1] <= A + .01)]
    ctx.raw_mesh("ceiling", V, F, material=ceil, label="ceiling", role="detail")

    def rib(name, a, b, apex, half, axis):
        """Pitched beam with haunches; axis 'x' spans x at y=a, axis 'y' spans y at x=a."""
        t = np.array([-1, -.93, -.80, -.62, 0, .62, .80, .93, 1])
        top = RIDGE - slope * np.abs(t) * half + .03
        low = top - np.array([1.75, 1.35, .74, .52, .48, .52, .74, 1.35, 1.75])
        V = []
        for v in (-.17, .17):
            for z in (low, top):
                V += [(apex + q * half, a + v, w) if axis == "x" else (a + v, apex + q * half, w) for q, w in zip(t, z)]
        n = len(t)
        F = []
        for i in range(n - 1):
            F += [(i, i + 1, 3 * n + i + 1 - n, 2 * n + i), (n + i, 3 * n + i, 3 * n + i + 1, n + i + 1), (i, n + i, n + i + 1, i + 1), (2 * n + i, 2 * n + i + 1, 3 * n + i + 1, 3 * n + i)]
        F += [(0, 2 * n, 3 * n, n), (n - 1, 2 * n - 1, 4 * n - 1, 3 * n - 1)]
        ctx.mesh(name, V, F, material=mint2, label="ceiling rib")
        for v in (-.2, .2):       # thin pink line where rib meets ceiling
            V = []
            for z0 in (.1, .03):
                V += [(apex + q * half, a + v, w - z0) if axis == "x" else (a + v, apex + q * half, w - z0) for q, w in zip(t, top)]
            V += [(x + (0 if axis == "x" else math.copysign(.03, v)), y + (math.copysign(.03, v) if axis == "x" else 0), z) for x, y, z in V]
            F = [q for i in range(n - 1) for q in ((i, i + 1, n + i + 1, n + i), (2 * n + i, 3 * n + i, 3 * n + i + 1, 2 * n + i + 1), (i, 2 * n + i, 2 * n + i + 1, i + 1), (n + i, n + i + 1, 3 * n + i + 1, 3 * n + i))]
            F += [(0, n, 3 * n, 2 * n), (n - 1, 3 * n - 1, 4 * n - 1, 2 * n - 1)]
            ctx.mesh(name + "_line", V, F, material=pink, label="pink cornice line")
    for k, y in enumerate((10.3, 13.45, 17.55, 21.65, 25.7)):
        rib(f"rib_nave{k}", y, None, CX, (A - B) / 2, "x")
    for k, x in enumerate((8.6, 11.8, 15.0)):
        rib(f"rib_transept{k}", x, None, TC, (TL - TR) / 2, "y")
    for y in (12.0, 15.5, 19.6, 23.7):         # pierced ventilators high in the side walls
        for sg, x in ((1, A), (-1, B)):
            for q in range(3):
                for w in range(5):
                    ctx.box("ventilator", (.05, .10, .085), (x - sg * .02, y - .3 + .15 * w, 5.72 + .13 * q), material=pane["vent"], label="pierced ventilator", role="luminaire")

    # columns and the beam they carry
    def column(name, x, y, r, h, cap=True):
        ctx.lathe(name, [(r * 1.35, 0), (r * 1.35, .12), (r * 1.08, .18), (r * 1.05, .3), (r * .98, h - .26), (r * 1.0, h - .25), (r * 1.32, h - .16), (r * 1.4, h - .08), (r * 1.4, h)] if cap else
                  [(r, 0), (r, 1.95), (r * 1.03, 1.96), (r * 1.03, 2.0), (r, 2.01), (r, 3.95), (r * 1.03, 3.96), (r * 1.03, 4.0), (r, 4.01), (r, h)], (x, y, 0), 40, material=cream, label="column", smooth=False)
    column("column_1", 5.1, 4.93, .205, 4.62)
    column("column_2", 6.38, 3.1, .205, 4.62)
    column("column_big", 4.72, 1.78, .225, 8.4, False)
    column("column_l1", -3.7, 4.93, .205, 4.62)
    column("column_l2", -5.0, 3.1, .205, 4.62)

    def beam(name, a, b, z, w=.34, h=.42):
        a, b = np.array(a, float), np.array(b, float)
        ctx.rounded_box(name, (float(np.linalg.norm(b - a)), w, h), (*((a + b) / 2), z), math.atan2(*(b - a)[::-1]), .015, material=mint2, label="beam")
    beam("beam_r", (5.0, 5.05), (6.95, 2.29), 4.6)
    beam("beam_r2", (5.1, 4.93), (A, YC), 4.6)
    beam("beam_l", (-3.6, 5.05), (-5.55, 2.29), 4.6)
    beam("beam_l2", (-3.7, 4.93), (B, YC), 4.6)
    ctx.rounded_box("pillar_speaker", (.2, .2, 1.55), (5.02, 2.18, 2.35), -.9, .03, material=white, label="column speaker")

    # ---- benches: a single design, placed by row
    def bench(name, x0, x1, y, along="x"):
        L, m = x1 - x0, (x0 + x1) / 2
        P = (lambda u, v, z: (m + u, y + v, z)) if along == "x" else (lambda u, v, z: (y + v, m + u, z))
        yaw = 0 if along == "x" else math.pi / 2
        j = ctx.rng.uniform(-.012, .012)
        ctx.rounded_box(name + "_seat", (L, .31, .05), P(0, j, .42), yaw, .009, material=wood, label="bench seat")
        for u in np.linspace(-L / 2 + .22, L / 2 - .22, 4):
            for v in (-.1, .1):
                ctx.box(name + "_leg", (.05, .05, .42), P(u, v + j, 0), yaw, material=wood, label="bench leg")
            ctx.box(name + "_brace", (.04, .2, .05), P(u, j, .16), yaw, material=wood, label="bench brace")
        ctx.box(name + "_apron", (L - .3, .03, .07), P(0, j, .352), yaw, material=wood, label="bench rail")
    rows = np.arange(5.6, 23.4, .72)
    for k, y in enumerate(rows):
        wide = y > YC + .3
        bench(f"nave_r{k}", CX + .95, A - .45 if wide else 4.6, y)
        bench(f"nave_l{k}", B + .45 if wide else -3.2, CX - .95, y)
    for k, x in enumerate(np.arange(8.0, 16.8, .72)):
        bench(f"transept_a{k}", -.15, 3.4 if x < 10.8 else 4.1, x, "y")
        bench(f"transept_b{k}", -5.3, -1.75, x, "y")
    for k, d in enumerate((1.6, 5.4)):          # two benches along the angled wall
        o = atc(d, 1.55)
        c, s = math.cos(yc), math.sin(yc)
        ctx.rounded_box(f"wall_bench{k}", (3.1, .3, .04), (o[0], o[1], .43), yc, .008, material=wood, label="bench seat")
        for u in (-1.3, 0, 1.3):
            ctx.box("wall_bench_leg", (.05, .26, .43), (o[0] + c * u, o[1] + s * u, 0), yc, material=wood, label="bench leg")

    # moulded plastic chairs
    plastic = S("salmon plastic", (.72, .27, .12), .32, variation=.06, bump=.02, dirt=.15)

    def chair(name, x, y, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        P = lambda u, v, z: (x + c * u - s * v, y + s * u + c * v, z)
        ctx.rounded_box(name + "_seat", (.44, .42, .035), P(0, 0, .42), yaw, .015, material=plastic, label="chair seat")
        for u in (-.19, .19):
            for v in (-.18, .19):
                ctx.box(name + "_leg", (.045, .045, .42), P(u, v, 0), yaw, material=plastic, label="chair leg")
            ctx.rounded_box(name + "_stile", (.04, .035, .42), P(u, .2, .44), yaw, .012, material=plastic, label="chair stile")
        t = np.linspace(0, math.pi, 13)
        V = []
        for v in (.185, .215):
            for q in (.21, .17):
                V += [P(q * math.cos(a), v, .85 + q * .55 * math.sin(a)) for a in t]
        n = 13
        F = [f for i in range(n - 1) for f in ((i, i + 1, n + i + 1, n + i), (2 * n + i, 3 * n + i, 3 * n + i + 1, 2 * n + i + 1), (i, 2 * n + i, 2 * n + i + 1, i + 1), (n + i, n + i + 1, 3 * n + i + 1, 3 * n + i))]
        F += [(0, n, 3 * n, 2 * n), (n - 1, 3 * n - 1, 4 * n - 1, 2 * n - 1)]
        ctx.raw_mesh(name + "_crest", V, F, material=plastic, label="chair crest")
        for u in (-.09, 0, .09):
            ctx.rounded_box(name + "_slat", (.10, .02, .50), P(u, .2, .44), yaw, .008, material=plastic, label="chair slat")
    for k, d in enumerate((-.15, .75, 3.6, 5.35, 5.75)):
        o = atc(d, .95 + (.25 if k == 4 else 0))
        chair(f"chair{k}", o[0], o[1], yc + ctx.rng.uniform(-.15, .15))

    # ceiling fans on long rods
    def fan(name, x, y, z, top, turn):
        ctx.cylinder(name + "_rod", .014, top - z - .1, (x, y, z + .1), segments=10, material=white, label="fan rod")
        ctx.lathe(name + "_motor", [(.03, .16), (.05, .1), (.13, .06), (.14, -.02), (.06, -.07), (.02, -.08)][::-1], (x, y, z), 24, material=metal, label="fan motor", smooth=True)
        for k in range(3):
            a = turn + 2 * math.pi * k / 3
            c, s = math.cos(a), math.sin(a)
            pts = [(.12, -.035, .0), (.3, -.075, .012), (.68, -.065, .012), (.68, .06, -.012), (.3, .07, -.012), (.12, .035, 0)]
            V = [(x + c * u - s * v, y + s * u + c * v, z + w + q) for q in (0, .012) for u, v, w in pts]
            n = 6
            ctx.mesh(f"{name}_blade{k}", V, [tuple(range(n))[::-1], tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], material=metal, label="fan blade")
    F = [(3.55, 6.6, 3.75), (3.7, 13.4, 3.9), (3.7, 18.0, 3.9), (-2.3, 9.2, 3.9), (-2.3, 13.4, 3.9), (-2.3, 18.0, 3.9), (3.7, 21.7, 3.9)]
    for k, (x, y, z) in enumerate(F):
        fan(f"fan{k}", x, y, z, max(gN(x), gT(y) if y < YC else 0) + .02, .5 + k * 1.1)
    for k, (x, y) in enumerate(((13.0, 1.6), (9.5, 1.6), (13.0, -2.8))):
        fan(f"fan_t{k}", x, y, 3.8, gT(y) + .02, .3 + k)
    o = atc(3.1, 1.9)
    fan("fan_corner", o[0], o[1], 3.05, 5.22, 1.0)
