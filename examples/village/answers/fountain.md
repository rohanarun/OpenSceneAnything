```python
def build(ctx, p):
    m = ctx.material("stone", roughness=0.9, **p["stone"])
    ctx.lathe("fountain", p["profile"], (*p["center"], 0), 40, material=m, label="fountain", element="fountain_1")
```
```json
{"params":{"center":[0.35,2.9],"stone":{"color":[0.45,0.43,0.4],"color2":[0.26,0.25,0.23],"pattern":"voronoi","noise_scale":1.6},
"profile":[[1.7,0],[1.7,0.6],[1.45,0.6],[1.42,0.35],[0.27,0.35],[0.22,1.28],[0.7,1.48],[0.66,1.6],[0.13,1.55],[0.1,2.1]]},
"supports":["ground"],"measured":["centre, radius, height"],"inferred":["basin floor"]}
```
