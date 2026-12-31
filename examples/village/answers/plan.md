```json
{"components":[
{"id":"ground","kind":"environment","family":"ground","elements":["ground_1"],"supports":[],"neighbours":["houses","fountain"],"brief":"Flat cobbled square, irregular light and dark grey-brown stones about 0.4 m across, extending to the horizon."},
{"id":"houses","kind":"structure","family":"house","elements":["house_1","house_2","house_3"],"supports":["ground"],"neighbours":["trees"],"brief":"Three gabled houses, ridges along the front: ochre plaster two-storey (left), red brick one-storey with slate roof (centre), grey stone two-storey (right). Roofs overhang. Each has a central dark wooden door and dark glass windows in rows. Backs are inferred."},
{"id":"fountain","kind":"structure","family":"fountain","elements":["fountain_1"],"supports":["ground"],"neighbours":[],"brief":"Round stone basin with a low wall, central column carrying a shallow bowl and a spout."},
{"id":"trees","kind":"family","family":"tree","elements":["tree_1","tree_2","tree_3"],"supports":["ground"],"neighbours":["houses"],"brief":"Three small round-crowned broadleaf trees with thin trunks; tree_3 stands behind the brick house, trunk inferred."},
{"id":"lamps","kind":"family","family":"lamp","elements":["lamp_1","lamp_2"],"supports":["ground"],"neighbours":[],"brief":"Two identical black iron lamp posts: stepped foot, thin shaft, lantern head."},
{"id":"cart","kind":"family","family":"cart","elements":["cart_1"],"supports":["ground"],"neighbours":[],"brief":"Plain red box-shaped cart sliding left to right along the measured track."}],
"lighting":{"indoor":false,"lamps":[],"sky":{"zenith":[0.25,0.45,0.85],"horizon":[0.75,0.85,0.95]}},"lessons":[],"inferred":["house backs","trunk of tree_3"]}
```
