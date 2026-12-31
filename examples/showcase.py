"""Render the courtyard: python examples/showcase.py out_folder [width] [samples]"""
import pathlib, sys, time
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from osa.blender import run as blender
from osa.config import Config


def look(name, pos, target):
    f = np.subtract(target, pos) / np.linalg.norm(np.subtract(target, pos))
    x = np.cross(f, [0, 0, 1])
    x /= np.linalg.norm(x)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = np.stack([x, np.cross(f, x), f], 1), pos
    return {"name": name, "t": 0, "c2w": M.tolist()}


def main(out, width=1280, samples=192, sun=None, only=None):
    out = pathlib.Path(out).resolve()
    views = [look("courtyard.png", (-1.6, -5.4, 1.65), (0.1, 5, 2.35)), look("detail.png", (-1.4, 1.2, 1.35), (-1.55, 5, 1.35))]
    views = [v for v in views if not only or v["name"].startswith(only)]
    cams = {"W": 1280, "H": 800, "K": [[960, 0, 640], [0, 960, 400], [0, 0, 1]], "views": views}
    sun = sun or {"azimuth_deg": 232, "elevation_deg": 34, "strength": 5.0, "color": [1, 0.86, 0.68], "angle_deg": 0.7}
    scene = {"components": [{"id": "courtyard", "generator": str(pathlib.Path(__file__).with_name("courtyard.py").resolve()), "seed": 4}],
             "lighting": {"sun": sun, "sky": {"physical": True}}}
    t = time.time()
    r = blender.run(Config(worker_timeout=7200), scene, cams, [
        {"op": "beauty", "views": views, "width": width, "samples": samples, "out": str(out), "exposure": 0.0}, {"op": "audit"}, {"op": "manifest"},
        {"op": "save", "blend": str(out / "courtyard.blend"), "width": width}])
    print(r["errors"], {k: v[:6] for k, v in r["ops"][1].items() if v}, len(r["ops"][2]), "objects",
          sum(o["polygons"] for o in r["ops"][2]), "polygons", round(time.time() - t), "s")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "showcase", *map(int, a[1:3]))
