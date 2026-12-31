```python
def build(ctx, p):
    e = p["extent"]
    m = ctx.material("cobbles", p["stone"], roughness=0.9, color2=p["gap"], pattern="voronoi", noise_scale=p["stones_per_m"])
    ctx.mesh("ground", [(-e, -e, 0), (e, -e, 0), (e, e, 0), (-e, e, 0)], [(0, 1, 2, 3)],
             material=m, label="cobbled square", element="ground_1", role="ground")
```
```json
{"params":{"extent":60,"stone":[0.28,0.26,0.23],"gap":[0.12,0.11,0.10],"stones_per_m":2.0},"supports":[],"measured":["flat ground at z=0"],"inferred":["ground beyond the houses"]}
```
