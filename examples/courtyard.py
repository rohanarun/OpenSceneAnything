"""A detailed courtyard that uses the realism kit; an example of the generator style authors should aim for."""
import math


def build(ctx, p):
    S = ctx.surface
    joint = S("joint sand", (0.13, 0.105, 0.08), 0.95, grain=90, bump=0.6)
    ctx.mesh("ground", [(-400, -400, 0), (400, -400, 0), (400, 400, 0), (-400, 400, 0)], [(0, 1, 2, 3)], material=joint, label="bedding", role="ground")
    ctx.paving("setts", (-8.5, 8.5), (-8.5, 5.0), material=S("granite setts", (0.24, 0.225, 0.205), 0.62, varied=True, variation=0.3, grain=140, bump=0.35, dirt=0.7),
               label="granite setts")
    wear = lambda x, y: ((x * 7.3 + y * 3.1) % 1 < 0.22) | (y > 4.6)
    ctx.grass("joint_weeds", (-8, 8), (-4, 4.95), 0.06, 28, keep=wear)

    # main house, facade at y = 5
    plaster = S("ochre plaster", (0.56, 0.37, 0.19), 0.92, variation=0.3, scale=0.8, bump=0.35, grain=45, dirt=0.35, splash=0.75, streaks=0.55)
    stone = S("limestone", (0.40, 0.355, 0.275), 0.9, variation=0.5, scale=2.2, bump=0.9, grain=55, dirt=0.8, splash=0.3, streaks=0.35)
    shutter = S("faded green paint", (0.13, 0.21, 0.17), 0.6, variation=0.35, scale=2, bump=0.15, grain=80, streaks=0.4, dirt=0.6)
    white = S("old white paint", (0.55, 0.52, 0.45), 0.5, variation=0.2, bump=0.1, dirt=0.6)
    glass = ctx.glass()
    y0, W, H = 5.0, 11.0, 6.3
    wins = [(x, z, 1.0, h) for z, h in ((1.0, 1.45), (4.0, 1.5)) for x in (-3.6, 0.2, 3.8)]
    door = (-1.75, 0.0, 1.15, 2.3)
    ctx.wall("facade", W, H, 0.45, wins + [(door[0], 0.0, door[2], door[3])], (0, y0, 0), material=plaster, label="facade")
    room = S("dim interior", (0.10, 0.085, 0.07), 0.95, dirt=0)
    ctx.box("interior_back", (W, 0.1, H), (0, y0 + 2.4, 0), material=room, label="interior wall")
    ctx.box("interior_floor", (W, 2.0, 0.2), (0, y0 + 1.4, 3.3), material=room, label="interior floor")
    ctx.box("interior_left", (0.2, 2.0, H), (-W / 2 + .1, y0 + 1.4, 0), material=room, label="interior wall")
    ctx.box("interior_right", (0.2, 2.0, H), (W / 2 - .1, y0 + 1.4, 0), material=room, label="interior wall")
    linen = S("linen", (0.6, 0.57, 0.5), 0.9, bump=0.1, dirt=0.1)
    for i, (x, z, w, h) in enumerate(wins):
        ctx.window(f"window{i}", w, h, (x, y0, z), frame=white, pane=glass, sill=stone, shutters=shutter)
        for sg in (-1, 1):                                          # curtains, gently folded
            n, V = 24, []
            for zz in (0.02, h - 0.02):
                V += [(sg * (w / 2 - 0.27 * k / n), 0.035 * math.sin(k * 1.35), zz) for k in range(n + 1)]
            m = n + 1
            ctx.raw_mesh(f"curtain{i}_{sg}", V, [(k, k + 1, m + k + 1, m + k) for k in range(n)], material=linen, label="curtain",
                         role="detail", base=(x, y0 + 0.28, z), smooth=True)
        for sg in (-1, 1):
            ctx.hewn(f"jamb{i}_{sg}", (0.12, 0.09, h), (x + sg * (w / 2 + 0.055), y0 + .025, z), bevel=0.008, material=stone, label="stone surround")
        ctx.hewn(f"lintel{i}", (w + 0.34, 0.1, 0.17), (x, y0 + .02, z + h), bevel=0.01, material=stone, label="lintel")
    # door
    oak = S("weathered oak", (0.125, 0.07, 0.036), 0.7, variation=0.6, scale=5, bump=0.9, grain=110, dirt=0.6, splash=0.35, stretch=(1, 1, 0.05))
    n = 6
    for k in range(n):
        ctx.rounded_box(f"door_plank{k}", (door[2] / n - 0.005, 0.05, door[3] - .04), (door[0] + (k - (n - 1) / 2) * door[2] / n, y0 + 0.2, .02), bevel=0.008,
                        material=oak, label="door plank")
    iron = S("wrought iron", (0.035, 0.033, 0.032), 0.5, metallic=0.8, variation=0.3, bump=0.25)
    for z in (0.4, 1.8):
        ctx.rounded_box(f"hinge{z}", (door[2] * 0.85, 0.014, 0.05), (door[0], y0 + 0.17, z), bevel=0.004, material=iron, label="strap hinge")
    for sg in (-1, 1):
        for k in range(7):
            z = k * door[3] / 7
            ctx.hewn(f"quoin{sg}_{k}", (0.2 + 0.09 * (k % 2), 0.13, door[3] / 7 - 0.006), (door[0] + sg * (door[2] / 2 + 0.095 + .045 * (k % 2)), y0 + .03, z), bevel=0.014,
                            material=stone, label="door quoin")
    ctx.hewn("door_lintel", (door[2] + 0.62, 0.14, 0.26), (door[0], y0 + .03, door[3]), bevel=0.016, material=stone, label="door lintel")
    ctx.hewn("door_step", (1.7, 0.55, 0.15), (door[0], y0 - 0.2, 0), bevel=0.03, rough=0.012, material=stone, label="door step")
    ctx.hewn("plinth_l", (3.05, 0.09, 0.42), (-3.95, y0 - .01, 0), bevel=0.012, material=stone, label="plinth")
    ctx.hewn("plinth_r", (6.35, 0.09, 0.42), (2.3, y0 - .01, 0), bevel=0.012, material=stone, label="plinth")
    # roof
    beam = S("dark timber", (0.09, 0.058, 0.036), 0.8, bump=0.6, grain=30)
    ctx.box("roof_deck", (W + 0.5, 0.12, 0.1), (0, y0 - 0.02, H), material=beam, label="wall plate")
    for k in range(24):
        x = -W / 2 + (k + 0.5) * W / 24
        ctx.mesh(f"rafter{k}", [(x - .04, -.62, -.16), (x + .04, -.62, -.16), (x + .04, 2.9, 1.42), (x - .04, 2.9, 1.42),
                               (x - .04, -.62, -.05), (x + .04, -.62, -.05), (x + .04, 2.9, 1.53), (x - .04, 2.9, 1.53)],
                 [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], material=beam, label="rafter", location=(0, y0, H - .04))
    ctx.roof_tiles("roof", W + 0.7, 3.8, 1.71, (0, y0 - 0.72, H - 0.12), label="roof tiles",
                   material=S("terracotta", (0.40, 0.17, 0.085), 0.88, varied=True, variation=0.35, scale=1.5, bump=0.4, dirt=0.65, dirt_color=(0.09, 0.08, 0.055)))
    # gutter pipe
    zinc = S("zinc", (0.32, 0.33, 0.33), 0.5, metallic=0.7, variation=0.25, streaks=0.5, bump=0.1)
    ctx.cylinder("downpipe", 0.05, H - 0.2, (5.05, y0 - 0.055, 0), material=zinc, label="downpipe", smooth=True)
    # side wall of rough stone, at the left
    r = ctx.rng
    rub = [S(f"rubble{k}", c, 0.92, variation=0.35, scale=2, bump=0.9, grain=28, dirt=0.75) for k, c in
           enumerate([(0.36, 0.31, 0.24), (0.29, 0.26, 0.21), (0.42, 0.35, 0.25)])]
    ctx.box("mortar_core", (0.34, 7.0, 2.35), (-6.0, 1.6, 0), material=S("mortar", (0.30, 0.26, 0.2), 0.95, grain=70, bump=0.6), label="wall core")
    z = 0.0
    while z < 2.3:
        h, y = r.uniform(0.13, 0.25), -1.95
        while y < 4.95:
            l = r.uniform(0.2, 0.52)
            o = ctx.rounded_box("rubble", (r.uniform(0.40, 0.46), l - 0.018, h - 0.018), (-6.0, y + l / 2, z), r.uniform(-.02, .02), bevel=0.035, segments=3,
                                material=r.choice(rub), label="rubble stone")
            for vert in o.data.vertices:
                vert.co.x += r.gauss(0, 0.006)
                vert.co.z += r.gauss(0, 0.004)
            y += l
        z += h
    for k in range(9):
        ctx.rounded_box(f"coping{k}", (0.62, 0.77, 0.09), (-6.0, -1.55 + k * 0.785, z - .02), r.uniform(-.015, .015), bevel=0.02, segments=3, material=stone, label="coping stone")
    ctx.ivy("ivy_wall", [(-3.3, 1.7, 1.2, 0.9), (-2.2, 1.0, 0.8, 1.0), (-1.2, 2.0, 0.9, 0.5)], (-5.78, 1.6, 0), math.pi / 2, density=1500)
    ctx.ivy("climber", [(-5.1, 1.2, 0.35, 1.3), (-4.95, 3.0, 0.5, 1.1), (-4.3, 3.35, 0.9, 0.4), (-2.6, 3.4, 1.1, 0.33), (-1.0, 3.35, 0.7, 0.28), (-5.0, 4.6, 0.45, 0.9)],
            (0, y0, 0), density=1500)
    # plants
    ctx.tree("linden", 6.4, 2.3, (3.55, 1.7, 0), trunk_radius=0.17, clear=0.32, leaves=30000, leaf_size=0.105)
    for k in range(20):
        a = 2 * math.pi * k / 20
        ctx.rounded_box(f"tree_ring{k}", (0.25, 0.13, 0.12), (3.55 + 0.85 * math.cos(a), 1.7 + 0.85 * math.sin(a), 0), a + math.pi / 2, bevel=0.02, material=stone, label="tree pit kerb")
    ctx.cylinder("tree_soil", 0.82, 0.06, (3.55, 1.7, 0), segments=40, material=S("soil", (0.055, 0.04, 0.028), 1.0, bump=1.0, grain=40), label="soil")
    ctx.grass("tree_grass", (2.75, 4.35), (0.9, 2.5), 0.13, 900, z=0.05, keep=lambda x, y: (x - 3.55) ** 2 + (y - 1.7) ** 2 < 0.6)
    clay = S("clay pot", (0.42, 0.19, 0.1), 0.85, variation=0.3, scale=3, bump=0.25, dirt=0.5, streaks=0.4)
    pots = [(-0.75, 4.55, 0.24, (0.55, 0.05, 0.06)), (-2.85, 4.5, 0.28, (0.6, 0.16, 0.3)), (0.0, 4.6, 0.17, None), (1.35, 4.55, 0.26, (0.65, 0.55, 0.5)), (2.0, 4.6, 0.18, (0.55, 0.05, 0.06))]
    for k, (x, y, q, fl) in enumerate(pots):
        ctx.lathe(f"pot{k}", [(q * .68, .015), (q * .72, 0.05), (q * .95, q * 1.5), (q * 1.08, q * 1.52), (q * 1.1, q * 1.78), (q * 1.0, q * 1.8), (q * .93, q * 1.62), (.02, q * 1.6)],
                  (x, y, 0), 40, smooth=True, material=clay, label="terracotta pot")
        ctx.shrub(f"plant{k}", q * 1.5, q * 2.1, (x, y, q * 1.55), leaf_size=0.055, leaves=2200, flowers=fl, flower_count=42)
    # bench
    teak = S("grey teak", (0.27, 0.215, 0.16), 0.75, variation=0.5, scale=6, bump=0.7, grain=110, dirt=0.5, stretch=(0.05, 1, 1))
    bx, by, yw = 0.3, 2.9, 0.0
    for k in range(4):
        ctx.rounded_box(f"seat{k}", (1.6, 0.095, 0.03), (bx, by - 0.16 + k * 0.108, 0.42), yw, bevel=0.006, material=teak, label="bench slat")
    for k in range(3):
        ctx.rounded_box(f"backrest{k}", (1.6, 0.028, 0.09), (bx, by + 0.245, 0.55 + k * 0.125), yw, bevel=0.006, material=teak, label="bench slat")
    for sg in (-1, 1):
        for q, h in ((-0.17, 0.425), (0.215, 0.92)):
            ctx.rounded_box(f"leg{sg}_{q}", (0.055, 0.04, h), (bx + sg * 0.7, by + q, 0), yw, bevel=0.006, material=iron, label="bench leg")
        ctx.rounded_box(f"rail{sg}", (0.05, 0.42, 0.035), (bx + sg * 0.7, by + 0.02, 0.39), yw, bevel=0.006, material=iron, label="bench rail")
    # wall lantern
    ctx.rounded_box("lantern_arm", (0.03, 0.34, 0.03), (-0.72, y0 - 0.16, 2.72), bevel=0.006, material=iron, label="lantern bracket")
    ctx.lathe("lantern_cap", [(0.13, 0), (0.135, 0.02), (0.05, 0.11), (0.02, 0.17)], (-0.72, y0 - 0.3, 2.56), 6, material=iron, label="lantern cap")
    ctx.lathe("lantern_glass", [(0.07, 0), (0.105, 0.27)], (-0.72, y0 - 0.3, 2.29), 6, material=glass, label="lantern glass")
    ctx.cylinder("lantern_base", 0.075, 0.025, (-0.72, y0 - 0.3, 2.27), segments=6, material=iron, label="lantern base")
    # beyond the yard
    far = ctx.leaf_material("far leaf", (0.065, 0.11, 0.03))
    for k, (x, y, h, q) in enumerate([(-9.5, 9.5, 7.5, 3.2), (-13.0, 14, 9.5, 4.0), (-8.6, 17, 8.5, 3.4), (9.5, 13, 8.0, 3.4), (14.5, 17, 10, 4.2)]):
        ctx.tree(f"far_tree{k}", h, q, (x, y, 0), clear=0.12, leaves=16000, leaf_size=0.2, leaf=far)
    ctx.grass("verge", (-16, -6.4), (0, 9), 0.35, 130)
    # fallen leaves
    g = ctx.np_rng()
    k = 420
    P = [(3.2 + g.normal(0, 1.9), 1.0 + g.normal(0, 1.7), 0.034) for _ in range(k)]
    ctx.leaves("fallen_leaves", P, [(0, 0, 2.0)] * k, 0.075, ctx.leaf_material("dry leaf", (0.22, 0.13, 0.04), (0.3, 0.16, 0.04)), droop=0)
    # neighbour across the yard: closes the view on the right and shades the edge
    ctx.wall("neighbour", 9, 7, 0.4, [(-2.4, 1, 1, 1.5), (0.4, 1, 1, 1.5), (-2.4, 4, 1, 1.5), (0.4, 4, 1, 1.5)], (6.6, 1.5, 0), -math.pi / 2 , label="neighbour wall",
             material=S("grey plaster", (0.5, 0.45, 0.37), 0.92, variation=0.3, splash=0.8, streaks=0.6, bump=0.35, grain=45))
