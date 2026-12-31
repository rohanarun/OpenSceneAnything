"""Render a small village square with known geometry, plus ground-truth masks, to test the pipeline.

    python examples/make_test_clip.py out_folder
"""
import json, math, pathlib, sys
import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from osa import photometric
from osa.blender import run as blender
from osa.config import Config

N, W, H, F = 40, 640, 360, 560.0
SUN = {"azimuth_deg": 215, "elevation_deg": 42, "strength": 4.0}


def path(i):
    a = math.radians(-112 + 44 * i / (N - 1))
    pos = np.array([15 * math.cos(a), 15 * math.sin(a), 3.2 + 1.2 * i / (N - 1)])
    f = np.array([0, 1.5, 1.6]) - pos
    f /= np.linalg.norm(f)
    x = np.cross(f, [0, 0, 1])
    x /= np.linalg.norm(x)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = np.stack([x, np.cross(f, x), f], 1), pos
    return M


def main(out):
    out = pathlib.Path(out).resolve()
    (out / "masks").mkdir(parents=True, exist_ok=True)
    views = [{"name": f"{i:05d}.png", "t": i / 10, "c2w": path(i).tolist()} for i in range(N)]
    cams = {"W": W, "H": H, "K": [[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]], "views": views}
    gen = pathlib.Path(__file__).with_name("village_ground_truth.py")
    scene = {"fps": 30, "components": [{"id": "gt", "generator": str(gen), "params": {}}],
             "lighting": {"sun": SUN, "sky": {"strength": 1.0}}}
    tmp = str(out / "tmp")
    res = blender.run(Config(), scene, cams, [{"op": "render", "views": views, "width": W, "samples": 48, "out": tmp},
                                              {"op": "ids", "views": views, "width": W, "out": tmp}, {"op": "manifest"}])
    if res["errors"]:
        raise SystemExit(res["errors"])
    cam = {"g0": -1.6, "w": [1.06, 1.0, 0.93], "gamma": 1.0, "s": 20.0, "delta": {}}
    vw = cv2.VideoWriter(str(out / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    inst = {}
    for v in views:
        img = photometric.apply(np.load(f"{tmp}/{v['name']}.npy"), cam)
        vw.write((img[..., ::-1] * 255 + .5).astype(np.uint8))
        ids = np.load(f"{tmp}/{v['name']}.ids.npz")["ids"]
        for e in {r["element"] for r in res["ops"][1]} - {None}:
            m = np.isin(ids, [k + 1 for k, r in enumerate(res["ops"][1]) if r["element"] == e])
            if m.sum() > 60:
                fam = e.rsplit("_", 1)[0]
                inst[e] = {"id": e, "label": fam, "family": fam, "moving": fam == "cart"}
                (out / "masks" / e).mkdir(exist_ok=True)
                cv2.imwrite(str(out / "masks" / e / v["name"]), m.astype(np.uint8) * 255)
    vw.release()
    (out / "instances.json").write_text(json.dumps([inst[k] for k in sorted(inst)], indent=1))
    (out / "ground_truth.json").write_text(json.dumps({"cameras": cams, "sun": SUN, "objects": res["ops"][2]}, indent=1))
    import shutil
    shutil.rmtree(tmp)
    print(out / "clip.mp4", sorted(inst))


if __name__ == "__main__":
    main(sys.argv[1])
