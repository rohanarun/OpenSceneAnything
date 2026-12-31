"""Slow (several minutes on CPU): pytest -m slow"""
import json, pathlib, sys
import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "examples"))


@pytest.mark.slow
def test_replay(tmp_path):
    import replay
    run, out = replay.main(tmp_path / "run")
    r = json.loads((out / "report.json").read_text())
    truth = json.loads((replay.VILLAGE / "ground_truth.json").read_text())
    assert not any(r["findings"].values()) and not r["proxies_left"]
    assert r["history"][0]["accepted"]
    assert min(v["iou"] for k, v in r["elements"].items() if k.startswith(("house", "ground", "fountain"))) > .85
    sun = r["lighting"]["sun"]
    assert abs(sun["azimuth_deg"] - truth["sun"]["azimuth_deg"]) <= 15 and abs(sun["elevation_deg"] - truth["sun"]["elevation_deg"]) <= 10
    assert (out / "scene.blend").stat().st_size > 1e4 and (out / "scene.glb").stat().st_size > 1e4
    # agent judge over both view groups; this judge always says "1", so nothing may be decided
    run.cfg.judge, run.cfg.judge_views = "agent", 8
    scenes = sorted((run.root / "scenes").glob("*.json"))
    a, b = (json.loads(p.read_text()) for p in (scenes[1], scenes[-1]))
    v = run.judge(a, b)
    assert set(v) == {"original", "novel"} and all(g["verdict"] == 0 and g["control_tied"] is False for g in v.values())
    shot = run.shots(b, run.novel()[:1])
    assert np.std(list(shot.values())[0]) > 10
