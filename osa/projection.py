"""Video-textured scenes: measured geometry that carries the source video as its texture.

The default pipeline writes procedural scenes. This is the other trade: the surface is measured (depth maps fused into one
mesh) and the video is projected back on to it through the solved cameras. It matches the footage far more closely from the
filmed side. In return the lighting is baked in, and whatever no camera saw has no real texture.

    python -m osa.projection run_folder out_folder          # cameras.json + frames/ -> scene.npz + textures/
    python -m osa.blender.projected out_folder/scene.npz out_folder/textures views.json renders --blend scene.blend

Needs `pip install -e ".[bpy,projection]"`. Built-in depth is stereo between neighbouring frames, so the camera must travel
sideways past a static subject. For forward motion, pass `fuse` depth from a monocular network scaled to the solved points.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import scipy.sparse as sp

from . import cameras


def rays(K, size):
    """Camera-space direction (z = 1) through every pixel centre."""
    x, y = np.meshgrid(np.arange(size[0]) + .5, np.arange(size[1]) + .5)
    return np.stack([x, y, np.ones_like(x)], -1) @ np.linalg.inv(K).T


def project(points, c2w, K):
    """Pixel coordinates and camera depth of world points. Points behind the camera get depth <= 0."""
    c2w = np.asarray(c2w)
    q = (points - c2w[:3, 3]) @ c2w[:3, :3]
    z = np.where(q[:, 2] > 1e-6, q[:, 2], 1)
    return K[0, 0] * q[:, 0] / z + K[0, 2], K[1, 1] * q[:, 1] / z + K[1, 2], q[:, 2]


def stereo_depth(a, b, pose_a, pose_b, K, near, far):
    """Depth of image `a` by semi-global matching against `b`. NaN where there is no match."""
    size = a.shape[1], a.shape[0]
    Ca, Cb, none = np.asarray(pose_a), np.asarray(pose_b), np.zeros(5)
    R, t = Cb[:3, :3].T @ Ca[:3, :3], Cb[:3, :3].T @ (Ca[:3, 3] - Cb[:3, 3])
    Ra, Rb, Pa, Pb, *_ = cv2.stereoRectify(K, none, K, none, size, R, t.reshape(3, 1), flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    if abs(Pb[0, 3]) < abs(Pb[1, 3]):
        raise ValueError("these two cameras are not side by side")
    A = cv2.remap(a, *cv2.initUndistortRectifyMap(K, none, Ra, Pa, size, cv2.CV_32FC1), cv2.INTER_LINEAR)
    B = cv2.remap(b, *cv2.initUndistortRectifyMap(K, none, Rb, Pb, size, cv2.CV_32FC1), cv2.INTER_LINEAR)
    flip = Pb[0, 3] > 0
    if flip:
        A, B = A[:, ::-1].copy(), B[:, ::-1].copy()
    f, base = Pa[0, 0], abs(Pb[0, 3] / Pb[0, 0])
    low = int(f * base / far) - 4
    count = int(np.ceil((f * base / near - low) / 16) * 16)
    matcher = cv2.StereoSGBM_create(low, max(16, count), 5, 600, 2400, 1, 31, 8, 120, 2, cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    d = matcher.compute(A, B).astype(np.float32) / 16
    d[d <= max(low, 0)] = np.nan
    depth = f * base / (d[:, ::-1] if flip else d)
    r = rays(K, size) @ Ra.T
    u, v = r[..., 0] / r[..., 2] * f + Pa[0, 2] - .5, r[..., 1] / r[..., 2] * Pa[1, 1] + Pa[1, 2] - .5
    return cv2.remap(depth, u.astype(np.float32), v.astype(np.float32), cv2.INTER_NEAREST, borderValue=np.nan) / r[..., 2]


def multiview_depth(images, poses, K, i, near, far, offsets=(-14, -10, -7, 7, 10, 14), agree=.006):
    """Median of several stereo pairs, kept where at least two agree to within `agree` of the depth."""
    Z = []
    for o in offsets:
        if 0 <= i + o < len(images):
            try:
                Z.append(stereo_depth(images[i], images[i + o], poses[i], poses[i + o], K, near, far))
            except (ValueError, cv2.error):
                continue
    if len(Z) < 2:
        raise ValueError(f"frame {i} has no sideways neighbours to match against")
    Z = np.stack(Z)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            middle = np.nanmedian(Z, 0)
            close = np.abs(Z - middle) < agree * middle
            out = np.nanmean(np.where(close, Z, np.nan), 0)
    return np.where(close.sum(0) >= 2, out, np.nan).astype(np.float32)


def fuse(depths, poses, K, low, high, voxel, trunc=None, smooth=.6, smallest=800):
    """Fuse depth maps into one triangle mesh with a truncated signed distance volume.

    depths: (H, W) arrays of camera depth, NaN or 0 where unknown. Returns vertices and faces."""
    from scipy import ndimage
    from skimage import measure
    low, high = np.asarray(low, float), np.asarray(high, float)
    n = np.ceil((high - low) / voxel).astype(int)
    if n.prod() > 6e8:
        raise ValueError(f"{n.prod() / 1e6:.0f} million voxels; use a larger voxel or a smaller box")
    trunc = trunc or 4 * voxel
    volume = np.ones(n, np.float32)
    y, z = np.meshgrid(low[1] + np.arange(n[1]) * voxel, low[2] + np.arange(n[2]) * voxel, indexing="ij")
    for i in range(n[0]):
        p = np.stack([np.full(y.size, low[0] + i * voxel), y.ravel(), z.ravel()], 1)
        total, weight = np.zeros(len(p), np.float32), np.zeros(len(p), np.float32)
        for d, pose in zip(depths, poses):
            u, v, q = project(p, pose, K)
            ok = (q > 0) & (u >= 0) & (v >= 0) & (u < d.shape[1]) & (v < d.shape[0])
            seen = np.zeros(len(p), np.float32)
            seen[ok] = np.nan_to_num(d[v[ok].astype(int), u[ok].astype(int)])
            s = (seen - q) / trunc
            hit = ok & (seen > 0) & (s > -1)
            total += np.where(hit, np.clip(s, -1, 1), 0)
            weight += hit
        volume[i] = np.where(weight > 0, total / np.maximum(weight, 1), np.nan).reshape(n[1], n[2])
    known = np.isfinite(volume)
    filled = np.where(known, volume, 1)
    ndimage.gaussian_filter(filled, smooth, output=filled)
    # surfaces only where measured: cells touching unknown space are skipped, so no walls appear round the unseen side
    v, f, _, _ = measure.marching_cubes(filled, 0., mask=ndimage.binary_erosion(known, iterations=1, border_value=1))
    v, f = v * voxel + low, f[:, ::-1]
    graph = sp.csr_matrix((np.ones(len(f) * 2), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), (len(v), len(v)))
    _, part = sp.csgraph.connected_components(graph, directed=False)
    f = f[np.bincount(part[f[:, 0]])[part[f[:, 0]]] >= smallest]
    used, inverse = np.unique(f, return_inverse=True)
    return v[used].astype(np.float32), inverse.reshape(-1, 3).astype(np.int32)


def view_weights(vertices, faces, poses, K, size, sharpness=4., blend=12, tolerance=None):
    """How much each vertex takes from each texture frame: visible, facing, away from the image border, smoothly blended.

    Vertices no frame sees copy the mix of their nearest textured neighbours along the surface."""
    import open3d as o3d
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices.astype(float)), o3d.utility.Vector3iVector(faces))
    mesh.compute_vertex_normals()
    normal = np.asarray(mesh.vertex_normals)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(vertices.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))
    edges = np.r_[faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]
    n = len(vertices)
    A = sp.csr_matrix((np.ones(len(edges), np.float32), (edges[:, 0], edges[:, 1])), (n, n))
    A = A + A.T
    A.data[:] = 1
    A = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    W = []
    for pose in poses:
        pose = np.asarray(pose)
        u, v, z = project(vertices, pose, K)
        d = vertices - pose[:3, 3]
        length = np.linalg.norm(d, axis=1)
        d = d / length[:, None]
        origin = np.broadcast_to(pose[:3, 3], d.shape)
        t = scene.cast_rays(o3d.core.Tensor(np.c_[origin, d].astype(np.float32)))["t_hit"].numpy()
        visible = t > length - (tolerance or .006 * length)
        border = np.clip(np.minimum(np.minimum(u, size[0] - u), np.minimum(v, size[1] - v)) / (.03 * size[0]), 0, 1)
        W.append((z > 0) * visible * border * np.clip(np.abs((normal * d).sum(1)), .02, 1))
    W = np.stack(W, 1).astype(np.float32)
    seen = W.max(1) > .01
    X = np.where(seen[:, None], (W / np.maximum(W.max(1, keepdims=True), 1e-6)) ** sharpness, 0)
    for _ in range(blend):
        X = .5 * X + .5 * (A @ X)
    X = X * (W > .003)
    for _ in range(200):
        empty = X.sum(1) < 1e-9
        if not empty.any():
            break
        X[empty] = (A @ X)[empty]
    X[X.sum(1) < 1e-9] = 1
    return (X / X.sum(1, keepdims=True)).astype(np.float32), seen


def save(folder, vertices, faces, weights, images, poses, K, labels=None, names=None, sigma=None):
    """Write what `osa/blender/projected.py` reads. labels: an object index per face; names: what each index is called."""
    folder = Path(folder)
    (folder / "textures").mkdir(parents=True, exist_ok=True)
    extra = {} if labels is None else dict(objs=np.asarray(labels), names=np.asarray(names))
    if sigma:
        extra["sigma"] = float(sigma)
    np.savez_compressed(folder / "scene.npz", P=vertices, F=faces, W=weights, C=np.asarray(poses), K=K, **extra)
    files = [f"t{i}.png" for i in range(len(images))]
    for name, image in zip(files, images):
        cv2.imwrite(str(folder / "textures" / name), image)
    (folder / "textures" / "names.json").write_text(json.dumps(dict(size=[images[0].shape[1], images[0].shape[0]], t=files)))


def reconstruct(run, out, voxel=None, every=5, textures=6, log=print):
    """cameras.json, points.npz and frames/ of a run folder to a textured scene, without hand work."""
    run = Path(run)
    solved = cameras.load(run)
    poses = [np.array(v["c2w"]) for v in solved["views"]]
    images = [cv2.imread(str(run / "frames" / v["name"])) for v in solved["views"]]
    size = images[0].shape[1], images[0].shape[0]
    scale = size[0] / solved["W"]
    K = np.diag([scale, scale, 1]) @ np.array(solved["K"])
    points = np.load(run / "points.npz")["xyz"]
    low, high = np.percentile(points, [2, 98], axis=0)
    pad = .08 * (high - low).max()
    low, high = low - pad, high + pad
    span = np.concatenate([project(points, p, K)[2] for p in poses[::every]])
    near, far = np.percentile(span, 1) * .8, np.percentile(span, 99) * 1.4
    voxel = voxel or float(((high - low).prod() / 6e7) ** (1 / 3))
    pick = list(range(0, len(images), every))
    depths = []
    for i in pick:
        depths.append(multiview_depth(images, poses, K, i, near, far))
        log(f"frame {i}: depth on {np.isfinite(depths[-1]).mean():.0%} of pixels")
    vertices, faces = fuse(depths, [poses[i] for i in pick], K, low, high, voxel)
    use = np.unique(np.linspace(0, len(images) - 1, textures).round().astype(int))
    weights, seen = view_weights(vertices, faces, [poses[i] for i in use], K, size)
    save(out, vertices, faces, weights, [images[i] for i in use], [poses[i] for i in use], K)
    log(f"{len(faces):,} triangles at {voxel:.3g} per voxel, {seen.mean():.0%} of vertices seen by a texture frame")
    return dict(textures=use.tolist(), voxel=voxel, triangles=len(faces))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("run")
    a.add_argument("out")
    a.add_argument("--voxel", type=float, help="in scene units; default fits about 60 million voxels")
    a.add_argument("--every", type=int, default=5, help="depth from every n-th frame")
    a.add_argument("--textures", type=int, default=6, help="how many frames supply texture")
    a = a.parse_args()
    reconstruct(a.run, a.out, a.voxel, a.every, a.textures)


if __name__ == "__main__":
    main()
