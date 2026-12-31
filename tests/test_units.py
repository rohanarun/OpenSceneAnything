import json, types
import numpy as np
import pytest
from osa import cameras, judge, lod, photometric
from osa.blender import run as blender
from osa.config import LOD, Config
from osa.llm import BadReply, ask_until, parse_json


def ev(**k):
    return {"frames": 5, "share": .02, "shares": [.02] * 5, "parts": 10, "part_width": 20, **k}


def test_lod_rule():
    c = LOD()
    assert lod.decide(ev(frames=1, shares=[.02]), c) == lod.RECIPE
    assert lod.decide(ev(share=.0005), c) == lod.RECIPE
    assert lod.decide(ev(), c) == lod.INSTANCE            # nothing built yet, so no fit
    assert lod.decide(ev(), c, fit=.59) == lod.INSTANCE
    assert lod.decide(ev(), c, fit=.6) == lod.PARTS
    assert lod.decide(ev(part_width=10), c, fit=.9) == lod.INSTANCE
    assert lod.decide(ev(shares=[.02, .02, .001, .001, .001]), c, fit=.9) == lod.INSTANCE


def test_inscribed_width():
    m = np.zeros((60, 60), bool)
    m[10:50, 20:40] = True
    assert abs(lod.inscribed_width(m) - 20) < 2


def test_sign_test():
    assert judge.sign_test(6, 0) == pytest.approx(.03125)
    assert judge.sign_test(5, 0) > .05
    assert judge.sign_test(3, 3) == 1
    assert judge.verdict(2, 12, .05) == -1


class Fake:
    """Sees which image is brighter; `bias` makes it always answer 1."""
    def __init__(self, bias=False):
        self.bias, self.calls = bias, 0

    def choose(self, ref, a, b, group):
        self.calls += 1
        return 1 if self.bias else (0 if a.mean() == b.mean() else 1 if a.mean() > b.mean() else 2)


def pairs(p, c, n=30):
    im = lambda v: np.full((4, 4, 3), v, np.uint8)
    return [(im(0), im(p), im(c))] * n


def test_compare_accepts_rejects_and_stops_early():
    rng, cfg = np.random.default_rng(0), Config()
    j = Fake()
    r = judge.compare(j, pairs(10, 200), cfg, "original", rng)
    assert r["verdict"] == 1 and r["losses"] == 0 and 8 <= r["wins"] < 30
    assert judge.compare(Fake(), pairs(200, 10), cfg, "original", rng)["verdict"] == -1


def test_position_bias_cannot_win():
    r = judge.compare(Fake(bias=True), pairs(10, 200), Config(), "original", np.random.default_rng(0))
    assert r["wins"] == r["losses"] == 0 and r["verdict"] == 0 and r["control_tied"] is False


def test_photometric_recovers_camera():
    rng = np.random.default_rng(0)
    true = {"g0": -1.3, "w": [1.1, 1, .9], "gamma": 1.0, "s": 20, "delta": {}}
    ps = []
    for i in range(12):
        L = rng.uniform(.05, 3, (15, 3))
        ps.append((str(i), L, photometric.apply(L, true)))
    p, err = photometric.fit(ps)
    assert err < .01 and p["g0"] == pytest.approx(-1.3, abs=.1)


def test_apply_world(tmp_path):
    """A rotated, scaled scene comes back Z-up, metric and grounded."""
    rng = np.random.default_rng(1)
    g = np.c_[rng.uniform(-5, 5, (600, 2)), np.zeros(600)]
    top = np.array([[0, 0, 0], [0, 0, 2], [2, 0, 0], [2, 0, 2]], float)
    X = np.r_[g, top, np.c_[rng.uniform(-2, 2, (200, 2)), rng.uniform(0, 3, 200)]]
    f = np.array([0, 1, -.3]); f /= np.linalg.norm(f)
    x = np.cross(f, [0, 0, 1]); x /= np.linalg.norm(x)
    c2w = np.eye(4); c2w[:3, :3] = np.stack([x, np.cross(f, x), f], 1); c2w[:3, 3] = [0, -9, 3]
    A = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    A *= np.sign(np.linalg.det(A))
    k = .37
    M = np.eye(4); M[:3, :3] = A @ c2w[:3, :3]; M[:3, 3] = k * A @ c2w[:3, 3]
    cams = {"W": 640, "H": 360, "K": [[500, 0, 320], [0, 500, 180], [0, 0, 1]],
            "views": [{"name": n, "t": 0, "c2w": M.tolist()} for n in "abc"]}
    cameras.save(tmp_path, cams)
    np.savez(tmp_path / "points.npz", xyz=k * X @ A.T, rgb=X)
    uv, _ = cameras.project(cams, cams["views"][0], k * top @ A.T)
    refs = [{"frame": "a", "p": uv[0], "q": uv[1], "length_m": 2, "kind": "span"},
            {"frame": "a", "p": uv[3], "q": uv[2], "length_m": 2, "kind": "height"}]
    out = cameras.apply_world(tmp_path, refs)
    got = np.array(out["views"][0]["c2w"])
    assert out["world"]["scale_estimates"][1] == pytest.approx(1 / k, rel=.03)
    assert got[2, 3] == pytest.approx(3, rel=.2)
    assert np.degrees(np.arccos(np.clip(got[:3, 2] @ [0, 0, 1], -1, 1))) == pytest.approx(np.degrees(np.arccos(f[2])), abs=2)


@pytest.mark.parametrize("bad", [
    "import os\ndef build(c,p): pass", "def build(c,p): open('x')", "import bpy\ndef build(c,p): bpy.ops.wm.quit_blender()",
    "from bpy.ops import wm\ndef build(c,p): pass", "def build(c,p): ().__class__", "x=1", "def build(c,p:"])
def test_source_check_rejects(bad):
    assert blender.check_source(bad)


def test_source_check_accepts():
    assert blender.check_source("import math\ndef build(ctx, params):\n    ctx.box('a', (1,1,1))") == []


def test_ask_until_retries_with_reason():
    seen = []
    replies = iter(["nothing", '```json\n{"a": 1}\n```'])
    llm = types.SimpleNamespace(ask=lambda r, s, p, i: (seen.append(p), next(replies))[1])
    assert ask_until(llm, "owner", "", "Q", [], lambda t: parse_json(t)["a"]) == 1
    assert "could not be used" in seen[1]
    with pytest.raises(BadReply):
        ask_until(types.SimpleNamespace(ask=lambda *a: "no"), "owner", "", "Q", [], parse_json)


def test_audit_finds_planted_faults(tmp_path):
    g = tmp_path / "g.py"
    g.write_text('''
def build(ctx, p):
    m = ctx.material("m", (.5,.5,.5))
    ctx.mesh("ground", [(-9,-9,0),(9,-9,0),(9,9,0),(-9,9,0)], [(0,1,2,3)], material=m, role="ground")
    ctx.box("ok", (1,1,1), (0,0,0), material=m)
    ctx.box("stacked", (1,1,1), (0,0,1), material=m)
    ctx.box("floats", (1,1,1), (4,0,.2), material=m)
    ctx.box("glow", (1,1,1), (-4,0,0), material=ctx.material("glow", (.5,.5,.5), emission=2))
    ctx.box("black", (1,1,1), (-4,4,0), material=ctx.material("black", (0,0,0)))
''')
    h = tmp_path / "h.py"
    h.write_text('def build(ctx, p):\n    ctx.box("cuts", (1,1,1), (.5,.5,0), material=ctx.material("m", (.5,.5,.5)))\n')
    scene = {"components": [{"id": "a", "generator": str(g)}, {"id": "b", "generator": str(h)}]}
    f = blender.run(Config(), scene, {"views": []}, [{"op": "audit"}, {"op": "audit", "supports": [["b", "a"]]}])["ops"]
    assert f[0]["floating"] == ["floats"]
    assert f[0]["emission"] == ["a.glow"] and f[0]["albedo"] == ["a.black"]
    assert len(f[0]["interpenetration"]) == 1 and f[1]["interpenetration"] == []
    assert not f[0]["open_mesh"] and not f[0]["unlabeled"]


def test_render_matches_projection(tmp_path):
    """Blender's camera agrees with the pinhole model, including an off-centre principal point."""
    g = tmp_path / "g.py"
    g.write_text('def build(ctx, p):\n    ctx.box("b", (.4,.4,.4), (1,5,.8), material=ctx.material("m",(.8,.8,.8)))\n')
    cams = {"W": 320, "H": 180, "K": [[300, 0, 150], [0, 300, 100], [0, 0, 1]],
            "views": [{"name": "v", "t": 0, "c2w": [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 1], [0, 0, 0, 1]]}]}
    scene = {"components": [{"id": "a", "generator": str(g)}], "lighting": {"sky": {"strength": 0}, "sun": {"azimuth_deg": -90, "elevation_deg": 30}}}
    blender.run(Config(), scene, cams, [{"op": "render", "views": cams["views"], "width": 320, "samples": 8, "out": str(tmp_path)},
                                        {"op": "ids", "views": cams["views"], "width": 320, "out": str(tmp_path)}])
    corner, _ = cameras.project(cams, cams["views"][0], np.array([[1.2, 4.8, 1.2]]))    # nearest top-right corner
    ids = np.load(tmp_path / "v.ids.npz")["ids"] > 0
    ys, xs = np.where(ids)
    assert abs(xs.max() + 1 - corner[0, 0]) <= 1 and abs(ys.min() - corner[0, 1]) <= 1
    lit = np.load(tmp_path / "v.npy").mean(-1) > .05
    assert abs(np.where(lit)[1].max() + 1 - corner[0, 0]) <= 1.5 and abs(np.where(lit)[0].min() - corner[0, 1]) <= 1.5


def test_keys_are_linear_and_timed(tmp_path):
    g = tmp_path / "g.py"
    g.write_text("""
def build(ctx, p):
    o = ctx.box("b", (1, 1, 1), material=ctx.material("m", (.5, .5, .5)))
    for t, x in ((0, 0), (2, 8)):
        ctx.key(o, t, location=(x, 9, 0))
""")
    view = {"name": "v", "t": .5, "c2w": [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, .5], [0, 0, 0, 1]]}
    cams = {"W": 200, "H": 100, "K": [[100, 0, 100], [0, 100, 50], [0, 0, 1]], "views": [view]}
    blender.run(Config(), {"components": [{"id": "a", "generator": str(g)}]}, cams,
                [{"op": "ids", "views": [view], "width": 200, "out": str(tmp_path)}])
    xs = np.where(np.load(tmp_path / "v.ids.npz")["ids"] > 0)[1]
    assert (xs.min() + xs.max()) / 2 == pytest.approx(100 + 100 * 2 / 8.5, abs=2)     # x = 2 m at t = 0.5 s
