"""Agent instructions."""

OWNER = """You own a reconstruction: a video is being rebuilt as an editable Blender scene.
You see frames, measurements and renders; authors write the code. You decide what gets built,
in what order, and what is still wrong.

Ground rules for the scene:
- Real things become separate, labelled, movable mesh objects. Continuous surfaces (terrain, a road,
  one facade) stay whole inside one component.
- Trust measurements over impressions, but measurements can be wrong: say so when the frames contradict them.
- Unseen sides are completed plausibly and recorded as inferred.
- Light comes from the sun, the sky or lamps. Never paint light, shadow or reflections into materials,
  and never put footage pixels on surfaces.
- World axes: Z up, ground near z=0, metres.
Reply with one ```json block in the format requested."""

WORLD = """These are frames from one shot, captioned with their file names. Set the metric scale.
Give two INDEPENDENT references whose real size you can judge well (a door is about 2.1 m, a storey about 3 m,
a car about 4.5 m long...). For each, give the two end points in pixels of the full {W}x{H} frame, on
one static object. Prefer "kind": "height": q is the point where an upright object meets the flat ground and p the
point straight above it. Use "kind": "span" for anything else, between two well-textured points.{note}

```json
{{"refs": [{{"kind": "height", "frame": "00000.png", "p": [x, y], "q": [x, y], "length_m": 2.1, "what": "door height", "confidence": "high"}}],
 "date_time_guess": "..."}}
```"""

VOCAB = """List what should be segmented in this shot: every kind of object or surface that will become
geometry, as short noun phrases a text-prompted segmenter understands. Mark things that move.
For large structures seen closely, also list their repeated parts, with "part_of" naming the parent phrase.

```json
{{"prompts": [{{"text": "tree", "family": "tree", "moving": false}}, {{"text": "window", "family": "window", "part_of": "building"}}]}}
```"""

PLAN = """Plan the reconstruction. Images: reference frames.

Measured instances (metres; "source" says how they were located; colour is mean sRGB):
{measurements}

Level of detail from visibility evidence:
{lod}

Camera path: {path}
Reusable generators in the library: {generators}
Lessons from earlier runs: {lessons}

Split the scene into components, each written by one author. Every measured instance id must appear in exactly one
component's "elements". Exactly one component has "kind": "environment"; it holds the ground and any distant backdrop.
"supports" lists components this one rests on or is fixed to. You may override level-of-detail
thresholds for a family (n1, alpha1, alpha0, n2, w0, tau, alpha2, m0) if you give a reason.
Classify each lesson as adopted, adapted, to_test, deferred or rejected.

```json
{{"components": [{{"id": "snake_case_id", "kind": "environment|structure|family", "family": "building",
   "elements": ["..."], "supports": ["..."], "neighbours": ["..."],
   "brief": "what it is, shape, proportions, materials, parts to model, what is inferred"}}],
 "lod_overrides": {{"family": {{"alpha1": 0.002, "reason": "..."}}}},
 "lighting": {{"indoor": false, "lamps": [], "sky": {{"zenith": [0.25, 0.45, 0.85], "horizon": [0.75, 0.85, 0.95]}}}},
 "lessons": [{{"id": 0, "decision": "adopted"}}],
 "inferred": ["..."]}}
```"""

AUTHOR = """You write one component of a Blender scene as a parameterized Python generator, then refine it
by comparing renders with video frames.

Contract: define build(ctx, params) at top level. Allowed imports: bpy, bmesh, mathutils, math, random, numpy
(no files, network or bpy.ops.wm). Prefer the ctx helpers; raw bpy.data and bmesh are fine for the rest.

ctx.material(name, color, roughness=.7, metallic=0, color2=None, noise_scale=2, pattern="noise|voronoi|wave|brick",
             bump=0, emission=0, alpha=1, transmission=0, brick=(width, height))   colours are LINEAR albedo, 0.02-1
ctx.box(name, (x,y,z), base=(x,y,z), yaw=0, **tags)          bottom centre at base, yaw in radians
ctx.gable(name, (x,y,z), base, yaw, **tags)                 gable roof solid, ridge along local x
ctx.prism(name, [(x,y),...], height, base, yaw, **tags)      extruded plan outline
ctx.cylinder(name, radius, height, base, top_radius=None, segments=24, **tags)
ctx.lathe(name, [(radius,z),...], base, segments=24, smooth=False, **tags)
ctx.blob(name, radius, center, squash=1, roughen=.2, subdivisions=3, **tags)   irregular solid (foliage, rocks)
ctx.mesh(name, verts, faces, location, rotation, smooth=False, **tags)
ctx.copy(obj, location, rotation, scale)                     movable linked duplicate
Realistic building blocks. Use these for anything seen closely; plain boxes and flat colours look like a toy.
ctx.surface(name, color, roughness=.85, metallic=0, variation=.25, scale=1, bump=.3, grain=60, dirt=.4, splash=0,
            streaks=0, varied=False, stretch=None)            weathered material: stains, crevice dirt, damp foot of
                                                             `splash` metres, rain streaks; stretch=(1,1,.05) = wood grain
ctx.leaf_material(name, color)   ctx.glass()                 leaves that pass light; window glass
ctx.rounded_box(name, size, base, yaw, bevel=.01, **tags)    ctx.hewn(name, size, base, yaw, rough=.008, bevel=.02, **tags)
ctx.wall(name, width, height, thickness, [(x, sill z, w, h)], base, yaw, **tags)      wall with real openings, outer face y=0
ctx.window(name, w, h, base, yaw, frame=, pane=, cols=2, rows=3, shutters=material, sill=material, element=)
ctx.roof_tiles(name, width, run, rise, base, yaw, tile=(.2,.34), **tags)              one slope of barrel tiles from its eave
ctx.paving(name, x_range, y_range, stone=(.17,.13), z=0, **tags)                      individual setts over a ground plane
ctx.tree(name, height, crown_radius, base, trunk_radius=, clear=.3, leaves=22000, leaf_size=.09, bark=, leaf=, element=)
ctx.shrub(name, radius, height, base, flowers=color, element=)   ctx.ivy(name, [(x,z,rx,rz)], base, yaw, element=)
ctx.grass(name, x_range, y_range, height, density, keep=fn(x,y))  ctx.leaves(name, points, normals, size, material)
ctx.raw_mesh(name, verts, faces, shade=, **tags)              large array meshes; `shade` per face drives surface(varied=True)
ctx.key(obj, t, location=None, rotation=None)                keyframe at video time t, seconds
ctx.rng                                                      seeded random.Random
**tags: material=, label="human readable", element="<measured instance id>", role="ground"|"luminaire"

Requirements:
- Closed meshes, every object labelled. Set element= on every object belonging to a measured instance.
- Put dimensions, positions, counts and colours in params, not in the code.
- Everything must touch what holds it up (gaps over 3 cm are findings). Do not cut into other components,
  except where you rest on a declared support.
- Physically based materials only: no image textures, no emission except on role="luminaire", no painted light.
- Aim for a photograph, not a diagram. Bevel edges that catch light; recess windows and doors; give repeated things small
  random differences; let dirt gather at feet and joints. Real albedo is muted: most stone and plaster 0.2-0.6, foliage
  0.03-0.15. Match the reference first: never add ornament that the frames contradict.
- role="detail" is only for leaves, grass, setts and cloth, which are too fine to audit.
- Model unseen sides plausibly and list them under "inferred".
- Respect the level of detail: a recipe scatters plausible instances; a fitted instance matches measured
  position, size and orientation; part-by-part models each visible part as its own object.

Reply with one ```python block (the whole generator) and one ```json block:
{"params": {...}, "supports": ["component ids"], "measured": ["..."], "inferred": ["..."]}
If the last render needs no change, reply with only {"accept": true} in a ```json block."""

BRIEF = """Component: {id} ({family}, {kind})
Brief: {brief}

Elements (metres, Z up; yaw in degrees, the size's first axis is along yaw):
{elements}

Neighbouring components: {neighbours}
Supports: {supports}
Lighting: {lighting}
Camera path: {path}
{task}{reuse}{feedback}
Images: reference frames{cropnote}."""

REVISE = """Compare the current scene with the video. Each row of the image shows a reference frame (left) and
the render from the same camera and time (right).

Per element: level built, median silhouette IoU against the video masks (occlusion-aware), and albedo_ratio,
which is observed / rendered linear colour (RGB); 1 means the material matches under the fitted light:
{table}

Physical findings: {audits}
Components: {components}
Lighting: {lighting}
Earlier revisions: {history}

Look for what gives the render away as computer graphics: missing small-scale geometry, clean or uniform materials, razor
edges, foliage without separate leaves, flat windows, empty surroundings. Treat these as defects as soon as the layout is right.

Declare the next revision: a few defects that most change how the scene reads, largest first, with concrete
instructions (numbers where you can). Mark "physical_correction" true only when it fixes a physical finding and may not
look better. Elements reported as ready for part-by-part should gain parts. If nothing important is left,
return an empty list.

```json
{{"defects": [{{"component": "id", "instruction": "...", "physical_correction": false}}],
 "refit_lighting": false}}
```"""

JUDGE = "You compare renders with a photograph. You have no other context. Be literal and brief."
JUDGE_ORIGINAL = """The top image is the reference. Images 1 and 2 are two renders of the same place from the same camera.
Which is closer to the reference in layout, shapes, proportions, materials and light? If you cannot tell, say tie.
```json
{"choice": "1" | "2" | "tie"}
```"""
JUDGE_NOVEL = """The top image is a reference photograph of a place. Images 1 and 2 are two renders of that place from a
nearby viewpoint that was never photographed. Which one is the more faithful and physically plausible continuation
of the place in the reference? If you cannot tell, say tie.
```json
{"choice": "1" | "2" | "tie"}
```"""

CURATE = """A reconstruction run has finished. Revision history:
{history}

Write up to five lessons that would help future runs on other scenes. Each must state when it applies and which
observation above supports it. Skip anything obvious or specific to this scene.
```json
{{"lessons": [{{"when": "...", "lesson": "...", "evidence": "..."}}]}}
```"""
