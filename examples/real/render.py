"""Render a real-footage scene from its recovered cameras and save the .blend.

    python examples/real/render.py church|great_wall|pyramid out_folder [frame_index] [width] [samples]
"""
import json, pathlib, sys
import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from osa import photometric
from osa.blender import run as blender
from osa.config import Config


def main(name, out, index=0, width=960, samples=32):
    out = pathlib.Path(out).resolve()
    cams, light = (json.loads((HERE / p).read_text()) for p in (f"cameras/{name}.json", f"{name}_light.json"))
    par = HERE / f"{name}_params.json"
    scene = {"fps": 30, "lighting": light, "components": [{"id": name, "generator": str(HERE / f"{name}.py"), "seed": 3,
                                                           "params": json.loads(par.read_text()) if par.exists() else {}}]}
    v = cams["views"][index]
    res = blender.run(Config(worker_timeout=7200), scene, cams, [
        {"op": "render", "views": [v], "width": width, "samples": samples, "out": str(out)},
        {"op": "idpass", "views": [v], "width": width, "out": str(out)}, {"op": "save", "blend": str(out / f"{name}.blend")}])
    if res["errors"]:
        raise SystemExit(res["errors"])
    a, z = np.load(out / f"{v['name']}.npy"), np.load(out / f"{v['name']}.ids.npz")
    if light.get("haze"):
        h, w = a.shape[:2]
        k = cams["W"] / w
        gx, gy = np.meshgrid((np.arange(w) + .5) * k, (np.arange(h) + .5) * k)
        q = np.stack([gx, gy, np.ones_like(gx)], -1) @ np.linalg.inv(np.array(cams["K"])).T
        n = np.linalg.norm(q, axis=-1)
        az, el = np.radians(light["sun"]["azimuth_deg"]), np.radians(light["sun"]["elevation_deg"])
        a = photometric.haze(a, z["depth"] * n, (q / n[..., None]) @ np.array(v["c2w"])[:3, :3].T,
                             [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], **light["haze"])
    if light.get("bloom"):
        a = photometric.bloom(a, light["bloom"])
    cam = json.loads((HERE / f"cameras/{name}_exposure.json").read_text())
    cv2.imwrite(str(out / f"{name}.png"), (photometric.apply(a, cam)[..., ::-1] * 255 + .5).astype(np.uint8))
    print(out / f"{name}.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6]))
