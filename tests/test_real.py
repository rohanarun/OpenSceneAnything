import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from osa import photometric, pivot, terrain
from osa.blender import run as blender
from osa.config import Config


def test_pivot_recovers_focal_and_pan(tmp_path):
    """Views cut from one textured sphere by a camera that only turns."""
    rng = np.random.default_rng(0)
    tex = cv2.GaussianBlur((rng.uniform(0, 1, (900, 1800)) * 255).astype(np.uint8), (0, 0), 2)
    tex = cv2.normalize(tex, None, 0, 255, cv2.NORM_MINMAX)
    W, H, f, frames, true = 480, 270, 400.0, [], []
    gx, gy = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)
    d = np.stack([(gx - W / 2) / f, (gy - H / 2) / f, np.ones_like(gx)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    for i in range(12):
        R = Rotation.from_euler("yx", [4 * i, 3 * np.sin(i)], degrees=True).as_matrix()
        q = d @ R.T
        u = (np.arctan2(q[..., 0], q[..., 2]) / (2 * np.pi) + .5) * 1800
        v = (np.arcsin(q[..., 1]) / np.pi + .5) * 900
        cv2.imwrite(str(tmp_path / f"{i}.png"), cv2.remap(tex, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR))
        frames.append({"name": f"{i}.png"})
        true.append(R)
    F, k, R, err, *_ = pivot.solve(tmp_path, frames)
    assert abs(F - f) / f < .03 and err < 1
    rel = Rotation.from_matrix((R[0].T @ R[-1]).T @ (true[0].T @ true[-1])).magnitude()
    assert np.degrees(rel) < 1.5


def test_terrain_mostly_ignores_things_standing_on_it():
    rng = np.random.default_rng(0)
    g = rng.uniform(-20, 20, (4000, 2))
    P = np.r_[np.c_[g, .1 * g[:, 0]], [[x, y, .1 * x + 8] for x, y in rng.uniform(-2, 2, (60, 2))]]
    t = terrain.fit(P, (-20, 20), (-20, 20), 2)
    Z = np.array(t["z"]).reshape(t["ny"], t["nx"])
    e = np.abs(Z - .1 * np.linspace(-20, 20, t["nx"]))
    assert np.median(e) < .05 and e.max() < 2.0      # an 8 m object may leave a small bump


def test_haze_limits():
    a = np.full((1, 2, 3), .4)
    out = photometric.haze(a, np.array([[1e-6, 0]]), np.array([[[0, 1, 0], [0, 1, 0]]]), [0, 1, 0], 100, [.1] * 3, [.9] * 3)
    assert np.allclose(out[0, 0], .4, atol=1e-3) and np.allclose(out[0, 1], .9, atol=1e-3)


def test_idpass_matches_ray_cast(tmp_path):
    g = tmp_path / "g.py"
    g.write_text('def build(ctx, p):\n    m = ctx.material("m", (.5, .5, .5))\n    ctx.box("a", (1, 1, 1), (-1, 6, 0), material=m)\n    ctx.box("b", (1, 1, 1), (1, 9, 0), material=m)\n')
    v = {"name": "v", "t": 0, "c2w": [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, .5], [0, 0, 0, 1]]}
    cams = {"W": 160, "H": 90, "K": [[120, 0, 80], [0, 120, 45], [0, 0, 1]], "views": [v]}
    r = blender.run(Config(), {"components": [{"id": "x", "generator": str(g)}]}, cams,
                    [{"op": k, "views": [v], "width": 160, "out": str(tmp_path / k)} for k in ("ids", "idpass")])["ops"]
    a, b = (np.load(tmp_path / k / "v.ids.npz") for k in ("ids", "idpass"))
    na, nb = ([""] + [x["object"] for x in t] for t in r)
    A, B = np.array(na)[a["ids"]], np.array(nb)[b["ids"]]
    assert (A == B).mean() > .99
    ok = (A == B) & (a["ids"] > 0)
    assert np.abs(a["depth"][ok] - b["depth"][ok]).max() < .05
