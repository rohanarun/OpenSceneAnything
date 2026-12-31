```python
import math


def build(ctx, p):
    wood = ctx.material("door wood", p["wood"], roughness=0.6)
    glass = ctx.material("window glass", p["glass"], roughness=0.12)
    for h in p["houses"]:
        e, (x, y), yaw, (w, d) = h["element"], h["front"], h["yaw"], h["size"]
        c, s = math.cos(yaw), math.sin(yaw)

        def at(u, v, z=0.0):       # u along the front, v back from it
            return (x + c * u - s * v, y + s * u + c * v, z)
        wall = ctx.material(e + " wall", roughness=0.85, **h["wall"])
        tile = ctx.material(e + " roof", roughness=0.8, **h["roof"])
        ov = p["overhang"]
        ctx.box(e + "_walls", (w, d, h["eave"]), at(0, d / 2), yaw, material=wall, label="house walls", element=e)
        ctx.gable(e + "_roof", (w + 2 * ov[0], d + 2 * ov[1], h["ridge"] - h["eave"]), at(0, d / 2, h["eave"] - 0.02), yaw,
                  material=tile, label="gable roof", element=e)
        for side, v in (("front", 0.0), ("back", d)):      # the back repeats the front (inferred)
            ctx.box(f"{e}_{side}_door", (p["door"][0], 0.12, p["door"][1]), at(0, v), yaw, material=wood, label="door", element=e)
            for i, u in enumerate(h["columns"]):
                for j, z in enumerate(h["sills"]):
                    if j == 0 and abs(u) < 0.9:
                        continue                              # the door is here
                    ctx.box(f"{e}_{side}_window_{i}_{j}", (p["window"][0], 0.1, p["window"][1]), at(u, v, z), yaw,
                            material=glass, label="window", element=e)
```
```json
{"params":{"wood":[0.085,0.05,0.03],"glass":[0.05,0.07,0.1],"overhang":[0.25,0.35],"door":[1.0,2.1],"window":[0.92,1.12],
"houses":[
{"element":"house_1","front":[-6.22,5.68],"yaw":0.122,"size":[7.1,5.0],"eave":5.42,"ridge":7.6,"columns":[-2.33,0,2.33],"sills":[1.08,3.7],
 "wall":{"color":[0.68,0.56,0.37],"color2":[0.52,0.41,0.26],"noise_scale":1.6},"roof":{"color":[0.36,0.12,0.06],"color2":[0.22,0.07,0.035],"noise_scale":5}},
{"element":"house_2","front":[2.1,7.45],"yaw":0.0,"size":[6.0,5.0],"eave":3.2,"ridge":5.1,"columns":[-2.02,0,2.02],"sills":[1.07],
 "wall":{"color":[0.38,0.13,0.08],"color2":[0.52,0.47,0.41],"pattern":"brick","brick":[0.5,0.2]},"roof":{"color":[0.11,0.13,0.17],"color2":[0.19,0.21,0.24],"noise_scale":5}},
{"element":"house_3","front":[8.62,4.35],"yaw":-0.3,"size":[5.0,5.0],"eave":5.02,"ridge":7.42,"columns":[-1.28,1.28],"sills":[1.06,3.25],
 "wall":{"color":[0.45,0.43,0.4],"color2":[0.26,0.25,0.23],"pattern":"voronoi","noise_scale":1.6},"roof":{"color":[0.36,0.12,0.06],"color2":[0.22,0.07,0.035],"noise_scale":5}}]},
"supports":["ground"],"measured":["front corners, eaves, ridges, openings"],"inferred":["depth","backs"]}
```
