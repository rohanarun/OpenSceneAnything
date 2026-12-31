```python
def build(ctx, p):
    red = ctx.material("red paint", p["red"], roughness=0.5)
    o = ctx.box("cart", p["size"], material=red, label="cart", element="cart_1")
    for t, x, y in p["track"]:
        ctx.key(o, t, location=(x, y, 0))
```
```json
{"params":{"red":[0.45,0.055,0.045],"size":[1.65,0.9,0.82],"track":[[0,-5.0,0.4],[0.4,-4.75,0.4],[0.8,-4.1,0.4],[1.2,-3.2,0.4],[1.6,-2.1,0.4],[2.0,-0.9,0.4],[2.4,0.35,0.4],[2.8,1.45,0.4],[3.2,2.35,0.4],[3.6,2.9,0.4],[3.9,3.0,0.4]]},
"supports":["ground"],"measured":["track from the lower mask edge"],"inferred":["back"]}
```
