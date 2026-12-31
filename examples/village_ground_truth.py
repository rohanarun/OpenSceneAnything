import math


def house(ctx, e, x, y, yaw, w, d, h, roof, wall, wall2, tile):
    c, s = math.cos(yaw), math.sin(yaw)
    at = lambda u, v, z=0: (x + c * u - s * v, y + s * u + c * v, z)
    tag = dict(element=e)
    ctx.box(e + "_walls", (w, d, h), at(0, 0), yaw, material=wall, label="house walls", **tag)
    ctx.gable(e + "_roof", (w + .5, d + .7, roof), at(0, 0, h - .02), yaw, material=tile, label="roof", **tag)
    wood = ctx.material(e + "wood", (.09, .05, .03), .6)
    glass = ctx.material(e + "pane", (.05, .07, .09), .1)
    ctx.box(e + "_door", (1.0, .12, 2.1), at(0, -d / 2), yaw, material=wood, label="door", **tag)
    n = int(w // 2)
    for i in range(n):
        u = (i - (n - 1) / 2) * w / n
        for z in ([1.1] if abs(u) > .9 else []) + ([h - 1.7] if h > 4 else []):
            ctx.box(f"{e}_win{i}_{z:.1f}", (.9, .1, 1.1), at(u, -d / 2, z), yaw, material=glass, label="window", **tag)


def build(ctx, p):
    M = ctx.material
    g = M("cobble", (.30, .27, .23), .9, color2=(.13, .12, .11), pattern="voronoi", noise_scale=2.2)
    ctx.mesh("ground", [(-40, -40, 0), (40, -40, 0), (40, 40, 0), (-40, 40, 0)], [(0, 1, 2, 3)], material=g,
             label="ground", element="ground_1", role="ground")
    plaster = M("plaster", (.72, .60, .40), .85, color2=(.52, .40, .25), noise_scale=1.6)
    brick = M("brick", (.38, .13, .08), .85, color2=(.55, .50, .44), pattern="brick", brick=(.5, .2))
    stone = M("stone", (.45, .43, .40), .9, color2=(.24, .23, .21), pattern="voronoi", noise_scale=1.7)
    red = M("tiles", (.36, .11, .05), .8, color2=(.20, .06, .03), noise_scale=5)
    slate = M("slate", (.10, .12, .15), .7, color2=(.20, .22, .25), noise_scale=5)
    house(ctx, "house_1", -6.5, 6, .12, 7, 5, 5.4, 2.2, plaster, None, red)
    house(ctx, "house_2", 1.8, 8, 0, 6, 5, 3.2, 1.9, brick, None, slate)
    house(ctx, "house_3", 9, 5, -.35, 5, 5, 5.0, 2.4, stone, None, red)
    ctx.lathe("basin", [(1.7, 0), (1.7, .6), (1.45, .6), (1.4, .35), (.25, .35), (.2, 1.3), (.7, 1.5), (.65, 1.6), (.12, 1.55), (.1, 2.1)],
              (0, 1, 0), 40, material=stone, label="fountain", element="fountain_1")
    bark = M("bark", (.12, .08, .05), .9, color2=(.06, .04, .03), noise_scale=8)
    leaf = M("leaf", (.08, .19, .04), .8, color2=(.03, .08, .02), noise_scale=4)
    for i, (x, y, h) in enumerate([(-3.8, 1.8, 4.2), (5.0, 1.2, 3.6), (4.6, 11.8, 6.0)]):
        e = f"tree_{i + 1}"
        ctx.cylinder(e + "_trunk", .16, h * .55, (x, y, 0), top_radius=.1, material=bark, label="trunk", element=e)
        for k in range(5):
            a = k * 1.256
            r = 0 if k == 0 else .6
            ctx.blob(f"{e}_crown{k}", .24 * h, (x + r * math.cos(a), y + r * math.sin(a), h * (.72 if k else .8)), .85, .35,
                     material=leaf, label="crown", element=e)
    iron = M("iron", (.03, .03, .035), .4, .8)
    for i, (x, y) in enumerate([(-2.6, -2.2), (3.2, -2.0)]):
        e = f"lamp_{i + 1}"
        ctx.lathe(e + "_post", [(.16, 0), (.16, .3), (.06, .4), (.05, 3.0), (.2, 3.1), (.24, 3.5), (.05, 3.75)], (x, y, 0), 16,
                  material=iron, label="lamp post", element=e)
    red2 = M("cart", (.45, .05, .04), .5)
    body = ctx.box("cart_body", (1.6, .9, .8), (0, 0, 0), material=red2, label="cart", element="cart_1")
    for t in (0.0, 3.9):
        ctx.key(body, t, location=(-5.0 + 1.9 * t, -1.6, 0))
