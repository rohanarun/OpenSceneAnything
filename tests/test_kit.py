from osa.blender import run as blender
from osa.config import Config


def test_kit_builds_and_audits_clean(tmp_path):
    g = tmp_path / "g.py"
    g.write_text('''
def build(ctx, p):
    m = ctx.surface("wall", (.5, .4, .3), splash=.4, streaks=.5)
    t = ctx.surface("tile", (.4, .2, .1), varied=True)
    ctx.mesh("ground", [(-9,-9,0),(9,-9,0),(9,9,0),(-9,9,0)], [(0,1,2,3)], material=m, role="ground")
    ctx.wall("wall", 4, 3, .3, [(-1, 1, .9, 1.2), (1, 0, 1, 2)], material=m)
    ctx.window("win", .9, 1.2, (-1, 0, 1), shutters=t, sill=m)
    ctx.hewn("step", (1, .4, .15), (1, -.21, 0), material=m)
    ctx.roof_tiles("roof", 1, 1, .4, (0, -.2, 2.88), material=t)
    ctx.paving("setts", (-1, 1), (-2, -1), material=t)
    ctx.tree("tree", 4, 1.2, (4, 2, 0), leaves=500)
    ctx.shrub("bush", .3, .3, (-3, -1, 0), leaves=200, flowers=(.6, .1, .1), flower_count=5)
    ctx.ivy("ivy", [(0, 2, .3, .3)], (0, 0, 0))
    ctx.grass("grass", (-1, 1), (-3, -2))
''')
    r = blender.run(Config(), {"components": [{"id": "a", "generator": str(g)}]}, {"views": []}, [{"op": "audit"}, {"op": "manifest"}])
    assert not r["errors"]
    f = r["ops"][0]
    assert not f["unlabeled"] and not f["floating"] and not f["albedo"] and not f["emission"]
    assert [x for x in f["open_mesh"] if not x.startswith("roof")] == []
    assert {"wall", "win_pane", "tree_leaves", "setts"} <= {o["name"] for o in r["ops"][1]}
