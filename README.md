# OpenSceneAnything

An open, **unofficial** implementation of the method in
[SceneAnything: Agentic Reconstruction of Large-Scale Mesh Scenes from a Single Video](https://arxiv.org/abs/2611.25340).
One video goes in; an editable Blender scene comes out, with separate labelled meshes, procedural materials and a fitted sun.

Written from the paper's description. It contains no NVIDIA code and is not affiliated with or endorsed by NVIDIA or
the authors. They have said they will release their own harness; when they do, prefer it for reproducing the paper's results.

## Real footage

[![Highlight reel: the original video wipes to the reconstruction, then to one color per object](docs/preview.gif)](docs/highlight_reel.mp4)

**[Watch the full highlight reel](docs/highlight_reel.mp4)** (78 s, 1080p): before and after side by side, separate objects, a forklift
and a church's benches removed, and viewpoints that are not in the original clips.

There are two kinds of scene here, and they are not the same achievement:

| | Surfaces | Strength | Weakness |
|---|---|---|---|
| **Video-textured**: factory, Mont-Saint-Michel | measured mesh with the source video projected on to it | close to the footage from the filmed side | lighting is baked in; nothing real where the camera did not look |
| **Procedural**: church, Great Wall, pyramid | written generators, no footage on any surface | can be relit, edited and seen from anywhere | visibly a recreation |

### Video-textured scenes

**Factory, from an FPV drone video.** The forklift and its driver are removed from the model.

![Factory: original video, Blender scene with the forklift removed, one color per object](docs/factory_side_by_side.jpg)

**Mont-Saint-Michel, from a drone video**

![Mont-Saint-Michel: original video, Blender scene from the same cameras, one color per object](docs/mont_saint_michel_side_by_side.jpg)

| Scene | Footage | Cameras | Match on frames not used as texture | Objects |
|---|---|---|---|---|
| Factory | 3 s FPV flight | 87 of 87 frames, 0.60 px | PSNR 23-25 dB on 3 frames, measured before the forklift was removed | about 60 |
| Mont-Saint-Michel | 9 s drone orbit | 56 of 56 sampled frames, 0.37 px | PSNR 28-30 dB on 4 frames | about 120 |

**These two needed hand work.** Claude drew the object outlines on a few frames and named them, fitted planes to five flat panels in the
factory, cut out the forklift cab, added the abbey's spire from its silhouette, and filled the places the forklift hid. Known faults: the
factory doorway and the floor where the forklift stood were never filmed and look plain; some stacked boards have rough edges; people on
the sand are frozen and a few are smeared.

Try the method on your own clip. This part needs no hand work, and no API key:

```bash
pip install -e ".[bpy,projection]"
python -m osa.projection run_folder out           # needs cameras.json, points.npz and frames/ from a solved run
python -m osa.blender.projected out/scene.npz out/textures views.json renders --blend scene.blend
```

Run like that on the Mont-Saint-Michel clip it took about 30 seconds on two CPU cores and recovered the island, but as one object, with
gaps, and with no sky or distance. Its built-in depth needs a camera that travels sideways. The scripts behind the two scenes above are in
[`examples/video_texture`](examples/video_texture).

### Procedural scenes

**Church interior, from a phone video**

![Church: original video, reconstruction from the same cameras, one color per object](docs/church_side_by_side.jpg)

**Great Wall of China, from a drone video**

![Great Wall: original video, reconstruction from the same cameras, one color per object](docs/great_wall_side_by_side.jpg)

**Pyramid of Menkaure, from a drone video**

![Pyramid: original video, reconstruction from the same cameras, one color per object](docs/pyramid_side_by_side.jpg)

These three are rebuilt as geometry with no image textures and no footage on any surface:

| Scene | Footage | Cameras | Independent check |
|---|---|---|---|
| Church interior | 5 s phone pan | 60 of 60 sampled frames, 0.76 px, with the new pivoting-camera solver (COLMAP alone kept 43 of 120) | none available |
| Pyramid of Menkaure | 29 s drone orbit | 72 of 72, 0.38 px | scaled to its real base, height is 63 m; really about 62-65 m |
| Great Wall tower | 12 s drone | 60 of 60, 0.41 px | none available |

**How the procedural scenes were made, plainly.** Cameras, points, terrain and rendering are this repository's code. The scenes
(`examples/real/*.py`) were written by Claude in an interactive session: it looked at frames, triangulated landmarks,
wrote each generator, compared renders with the footage and revised. That is the owner/author loop done by hand. The unattended
pipeline (`osa my_video.mp4`) has **not** been run on these clips, there was no blind judging, no segmentation model was used,
and the sun and exposure were set by eye with an automatic colour match.

**It is not as good as SceneAnything.** The paper's scenes have far more objects, tighter alignment and finer
detail, across 100 scenes. Known faults here: the Great Wall's far towers are approximate, shrubs and rubble
are scattered rather than matched one by one, and small objects can sit a few pixels off. A fourth scene, the Colosseum, was dropped
because its surroundings were not convincing.

Rebuild one: `python examples/real/render.py church out_folder`.

## Synthetic test with ground truth

![Video frames (left) and the reconstruction from the same cameras (right)](docs/comparison.jpg)

*Left: input frames. Right: reconstruction. This is a rendered test clip.*

![New viewpoint, relit, then edited](docs/edits.jpg)

*The exported `.blend` from an unseen viewpoint; relit; with the fountain deleted and the cart moved.*

## Realism

![Courtyard made with the realism kit](docs/courtyard.jpg)
![Close-up of the same scene](docs/courtyard_detail.jpg)

*This is **not** a reconstruction from video.* It is a scene written by Claude as a generator, to show what the toolkit can render:
individual leaves, setts and roof tiles, walls with real openings, weathered procedural materials, a physical sky. No image
textures. Authoring agents get the same building blocks (`osa/blender/kit.py`). Render it with
`python examples/showcase.py showcase 1280 64` (`examples/courtyard.py` is the generator).

A reconstruction can only be as photographic as its footage, and as good as the model that writes it. The village clip
below is low-poly because its source is.

## Try it without an API key

```bash
pip install -e ".[bpy]"        # bpy wheels need one exact Python version (3.13 for bpy 5.3)
python examples/replay.py run-village
```

This runs the bundled clip with recorded agent replies. Everything else runs for real. It takes about 9 minutes on two CPU cores.

## Run it on your own video

You need a video that is one continuous shot with a **moving** camera. For a camera that only pivots, see `osa/pivot.py`.

```bash
pip install -e ".[bpy,sam3]"
huggingface-cli login          # facebook/sam3 weights are gated
export ANTHROPIC_API_KEY=...
osa my_video.mp4 -o runs/my_video
```

Fully open-weight, through any OpenAI-compatible server with a vision model:

```bash
osa my_video.mp4 -o runs/my_video --provider openai --base-url http://localhost:8000/v1 --model your-vision-model
```

| Need | Option |
|---|---|
| Use an installed Blender instead of `bpy` | `--blender /path/to/blender` |
| Supply your own masks | `--masks folder` with `instances.json` and `masks/<id>/<frame>.png` |
| Supply cameras from ViPE, GLOMAP, etc. | `--colmap-model folder`, image names `00000.png`, `00001.png`, ... |
| Known focal length (improves scale and depth) | `--focal 820`, in px at the working width |
| Mix models | `--owner-model`, `--author-model`, `--judge-model` |
| Cap time and cost | `--budget-minutes`, `--max-revisions` |
| Judge without a model | `--judge metric` |
| Play the agents yourself, or with a coding agent | `--provider files` |

Every other setting is in [`osa/config.py`](osa/config.py), settable with `--config file.json`. Rerun the same command to resume.

Results are in `<run>/output/`: `scene.blend`, `scene.glb`, `comparison.png`, `report.json` and the generator source for
each component. Every prompt and reply is kept in `<run>/agent/`.

**Cost.** The paper reports a median of 2.4 million output tokens per scene, about $47 at its prices. This version sends
one request per step instead of running open-ended agent sessions, so it should use less, but it has not been measured.
Start with `--max-revisions 2`.

## How it works

1. **Observe.** Extract frames, solve cameras with COLMAP, segment and track with SAM 3. The owner agent names two objects of
   known size to set metric scale. Points vote for masks and are clustered into measured boxes.
2. **Plan.** The owner splits the scene into components. Visibility evidence sets each element's level of detail.
3. **Author.** Agents write a parameterized Python generator per component, see it rendered beside the video, and refine it.
   Measured proxy boxes stand in for components that are not written yet.
4. **Light.** The sun is swept against shading inside each region, so wrong albedo does not bias it. Then exposure, white
   balance and tone curve are fitted with every fourth view held out.
5. **Revise.** The owner lists defects and authors produce a candidate. It is rejected if it adds any physical finding
   (floating, interpenetrating, emissive, implausible albedo, image textures, open meshes) or worsens motion.
6. **Judge.** Blind judges compare candidate and parent in both display orders. It is accepted only if it wins a sign test at
   0.05 on the original views and loses no other view group.

## Status

Verified on the bundled clip, against its ground truth:

| | Result |
|---|---|
| Cameras | 40 of 40 frames registered, 0.54 px reprojection error |
| Distances between objects | median 2% too large (range -5% to +8%) |
| Camera distance | about 8% too large, from a 3.5% focal length error |
| Sun | 210° / 40° against a true 215° / 42° |
| Silhouette IoU | ground and buildings 0.93-0.97, fountain 0.90, cart 0.79, trees 0.67-0.85, lamp posts 0.61 (a few px wide) |
| Physical findings | 0 |

**Read this as a test of the pipeline, not of reconstruction quality.** The clip is synthetic, its masks are exact, and the
agent replies were written by Claude, which had also written the scene.

Not yet exercised:

- the unattended pipeline on real video, or with a model called through an API in any role;
- SAM 3 (written against the transformers 5.27 API, never run with weights);
- the realism kit inside a reconstruction (it is tested on its own, and in the courtyard scene);
- part-by-part detail (the rule is unit-tested; the clip has no part masks);
- GPU rendering, and Blender versions other than 5.3.

Differences from the paper:

- Cameras come from COLMAP alone, not Lyra 2 / ViPE with Depth Anything 3. There is no depth prior. `osa/pivot.py` solves cameras that
  only pivot, but gives no 3D points, so the unattended pipeline cannot use it yet.
- SAM 3 replaces the paper's mix of Mask2Former, SAM 3.1 and SAM 2.1.
- Authors answer one request at a time; they do not have a shell or tools.
- Motion is keyframed by the author from measured tracks and checked by silhouette. There is no automatic pose fit, and no water.
- There is no extra detail pass for close-up novel views.
- "Floating" means not connected to the ground through contacts of 3 cm or less, rather than a median gap.
- Leaves, grass, setts and cloth (`role="detail"`) are exempt from contact and closure audits.
- The lighting fit uses a gradient sky. The physical sky is for presentation renders.
- The paper gives no defaults for two level-of-detail thresholds. `alpha2` (1%) and `m0` (8) are guesses.
- The `.blend` carries fitted exposure only. White balance and tone curve are stored on the scene as `photometric`.

## Safety

The pipeline **executes Python written by a model**. Generators are screened for file, process and network access and run in
a subprocess without your API keys, but that screen is not a sandbox. Run it in a container without network access for
Blender if you do not trust the model or the footage.

## Tests

```bash
pip install -e ".[bpy,dev]"
pytest            # seconds
pytest -m slow    # full replay, about 10 minutes on CPU
```

## Footage

- Mont-Saint-Michel: "Mont Saint Michel in 4k Drone With Relaxing Music" by Relaxation Corner, YouTube.
- Factory: "Inside a Factory with an FPV Drone - One Shot Fly Through", YouTube.
- Church: the video on the [SceneAnything project page](https://research.nvidia.com/labs/rtr/project/sceneanything/) (NVIDIA). In the reel, the label burned into that clip was retouched
  out of one corner and replaced with our own.
- Great Wall and pyramid: the example videos in [facebookresearch/vggt](https://github.com/facebookresearch/vggt).

No source video or texture frame is included, but the images and the reel show excerpts for comparison, and the two video-textured
scenes are made of their footage. Their rights stay with their owners and the Apache licence does not cover them. If you own one of these
clips and want it taken down, open an issue.

## Contributors

- [rohanarun](https://github.com/rohanarun): project owner and direction
- Claude (Anthropic): code, scene generators and documentation

The method is by the SceneAnything authors, credited under [Licence and citation](#licence-and-citation). They did not contribute to
this repository.

Contributions are welcome: open an issue or a pull request, and run `pytest` first. The most useful next step is running the
unattended pipeline on real footage.

## Licence and citation

Code: Apache-2.0. SAM 3 weights have their own licence, and `bpy` is GPL, so check both before redistributing a bundle.
If you use the method, cite the paper:

```bibtex
@article{xue2026sceneanything,
  title  = {SceneAnything: Agentic Reconstruction of Large-Scale Mesh Scenes from a Single Video},
  author = {Xue, Bowen and Hadadan, Saeed and Rousselle, Fabrice and Montazeri, Zahra and Ramamoorthi, Ravi and Ha{\v{s}}an, Milo{\v{s}}},
  journal = {arXiv preprint arXiv:2611.25340},
  year   = {2026}
}
```
