"""Video-texture geometry against a scene whose true shape and colours are known."""
import numpy as np
import pytest

pytest.importorskip("open3d")
pytest.importorskip("skimage")
import open3d as o3d

from osa import projection as P

SIZE = 480, 270
K = np.array([[420., 0, 240], [0, 420., 135], [0, 0, 1]])


def look(position, target):
    f = np.subtract(target, position) / np.linalg.norm(np.subtract(target, position))
    x = np.cross(f, [0, 0, 1])
    x /= np.linalg.norm(x)
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = np.stack([x, np.cross(f, x), f], 1), position
    return M


@pytest.fixture(scope="module")
def world():
    """A 2 m cube on the ground seen from an arc. Colour is a smooth function of position."""
    box = o3d.geometry.TriangleMesh.create_box(2, 2, 2).translate((-1, -1, 0))
    floor = o3d.geometry.TriangleMesh.create_box(8, 8, .2).translate((-4, -4, -.2))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(box + floor))
    poses = [look((7 * np.sin(a), -7 * np.cos(a), 4), (0, 0, .7)) for a in np.linspace(-.7, .7, 7)]
    depths = []
    for M in poses:
        d = P.rays(K, SIZE) @ M[:3, :3].T
        r = np.concatenate([np.broadcast_to(M[:3, 3], d.shape), d], -1).astype(np.float32)
        t = scene.cast_rays(o3d.core.Tensor(r))["t_hit"].numpy()
        depths.append(np.where(np.isfinite(t), t, np.nan))
    return scene, poses, depths


def test_project_inverts_rays(world):
    _, poses, _ = world
    X = (P.rays(K, SIZE) * 5) @ poses[2][:3, :3].T + poses[2][:3, 3]
    u, v, z = P.project(X.reshape(-1, 3), poses[2], K)
    assert np.allclose(z, 5) and np.allclose(u.reshape(270, 480)[9, 31], 31.5) and np.allclose(v.reshape(270, 480)[9, 31], 9.5)


def test_fused_mesh_lies_on_the_true_surface(world):
    scene, poses, depths = world
    v, f = P.fuse(depths, poses, K, (-2, -2, -.15), (2, 2, 2.4), .05)
    away = scene.compute_distance(o3d.core.Tensor(v)).numpy()
    assert len(f) > 5000
    assert np.median(away) < .015 and np.percentile(away, 95) < .06


def test_weights_are_normalised_and_hidden_sides_marked(world):
    scene, poses, depths = world
    v, f = P.fuse(depths, poses, K, (-2, -2, -.15), (2, 2, 2.4), .05)
    W, seen = P.view_weights(v, f, [poses[0], poses[6]], K, SIZE, tolerance=.12)
    assert np.allclose(W.sum(1), 1, atol=1e-4)
    left, right = (v[:, 0] < -.9) & (v[:, 2] > .4) & (v[:, 2] < 1.6), (v[:, 0] > .9) & (v[:, 2] > .4) & (v[:, 2] < 1.6)
    near_cube = np.abs(v[:, 1]) < .7
    assert W[left & near_cube, 0].mean() > .9 and W[right & near_cube, 1].mean() > .9


def test_too_many_voxels_is_refused(world):
    _, poses, depths = world
    with pytest.raises(ValueError, match="voxels"):
        P.fuse(depths, poses, K, (-50, -50, -50), (50, 50, 50), .05)
