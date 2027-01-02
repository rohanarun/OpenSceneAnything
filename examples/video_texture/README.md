# Scripts behind the two video-textured scenes

These are the scripts that made the factory and Mont-Saint-Michel scenes, kept for reference. They are specific to those two clips: the
numbers in them (outlines, planes, boxes, the spire) were read off those frames by hand. For your own clip, start from
`python -m osa.projection` instead.

Run them in order from an empty folder that holds `runs/<scene>/` (`cameras.json`, `points.npz`, `frames/`) and the clip. Each reads what
the one before wrote. The solved cameras are here (`<scene>/cameras.json`, and the factory's
`points.npz`), because the hand-read numbers only make sense in that coordinate frame. The clips and frames are not included; see *Footage*
in the main README.

| Scene | Order | Also needed |
|---|---|---|
| `mont_saint_michel` | `tsdf_msm`, `fuse_msm`, `fuse_fine`, `tex_msm`, `obj_msm` | every frame of the clip as `src_msm/0001.jpg`, ... |
| `factory` | `dfac`, `afac`, `fuse_fac`, `refine`, `fuse_fac1`, `tex_fac`, `obj_fac`, `tail_fac`, `clean_fac` | `factory.mp4`; `depth_anything_v2_vits.onnx` from [Depth-Anything-ONNX](https://github.com/fabio-sim/Depth-Anything-ONNX/releases/tag/v2.0.0); `pip install onnxruntime` |

`clean_fac` is the step that removes the forklift. Then render with `python -m osa.blender.projected <scene>.npz tex_<scene> views.json out`.
