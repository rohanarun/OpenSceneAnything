"""Stand-in geometry: measured boxes, and a ground plane for the environment."""
import math


def build(ctx, params):
    if params["environment"]:
        e = params["extent"]
        m = ctx.material("ground", (0.3, 0.29, 0.27), roughness=0.9)
        ctx.mesh("ground", [(-e, -e, 0), (e, -e, 0), (e, e, 0), (-e, e, 0)], [(0, 1, 2, 3)], material=m,
                 label="ground", role="ground", element=params["boxes"][0]["element"] if params["boxes"] else None)
        return
    for b in params["boxes"]:
        m = ctx.material(b["element"], b["color"])
        o = ctx.box(b["element"], b["size"], base=(*b["center"], 0), yaw=math.radians(b["yaw"]), material=m,
                    label=b["label"], element=b["element"])
        for t, x, y in b["track"] or []:
            ctx.key(o, t, location=(x, y, 0))
