```python
def build(ctx, p):
    iron = ctx.material("iron", p["iron"], roughness=0.45, metallic=0.7)
    for e, x, y in p["posts"]:
        ctx.lathe(e + "_post", p["profile"], (x, y, 0), 16, material=iron, label="lamp post", element=e)
```
```json
{"params":{"iron":[0.03,0.03,0.035],"posts":[["lamp_1",-2.5,-0.37],["lamp_2",3.48,-0.25]],
"profile":[[0.17,0],[0.17,0.32],[0.065,0.42],[0.055,3.08],[0.2,3.2],[0.25,3.55],[0.05,3.85]]},
"supports":["ground"],"measured":["feet and heights"],"inferred":[]}
```
