```python
import math


def build(ctx, p):
    bark = ctx.material("bark", p["bark"], roughness=0.9, color2=p["bark2"], noise_scale=8)
    leaf = ctx.material("leaves", p["leaf"], roughness=0.85, color2=p["leaf2"], noise_scale=4)
    for t in p["trees"]:
        e, (x, y), top, r = t["element"], t["base"], t["top"], t["crown_radius"]
        lobe = r * 0.62
        z0 = top - lobe * 0.85
        ctx.cylinder(e + "_trunk", t["trunk"], z0 - 0.3 * lobe, (x, y, 0), top_radius=0.65 * t["trunk"], segments=16, material=bark,
                     label="trunk", element=e)
        ctx.blob(e + "_crown_top", lobe, (x, y, z0), 0.85, 0.35, material=leaf, label="crown", element=e)
        for k in range(p["lobes"]):
            a = 2 * math.pi * k / p["lobes"]
            ctx.blob(f"{e}_crown_{k}", lobe, (x + (r - lobe) * math.cos(a), y + (r - lobe) * math.sin(a), z0 - t["drop"]),
                     0.85, 0.35, material=leaf, label="crown", element=e)
```
```json
{"params":{"bark":[0.12,0.08,0.05],"bark2":[0.07,0.045,0.03],"leaf":[0.08,0.18,0.045],"leaf2":[0.035,0.085,0.022],"lobes":5,
"trees":[{"element":"tree_1","base":[-3.63,3.88],"top":4.44,"crown_radius":1.65,"trunk":0.16,"drop":0.35},
{"element":"tree_2","base":[5.36,3.18],"top":3.78,"crown_radius":1.5,"trunk":0.16,"drop":0.3},
{"element":"tree_3","base":[5.4,14.2],"top":6.3,"crown_radius":2.0,"trunk":0.17,"drop":0.4}]},
"supports":["ground"],"measured":["trunk feet, heights and widths of trees 1 and 2"],"inferred":["trunk of tree_3"]}
```
