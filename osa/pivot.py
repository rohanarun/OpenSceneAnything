"""Cameras for clips where the camera only pivots: joint focal length, distortion and rotations
from matched features. There is no parallax, so there are no 3D points; geometry comes from
planes of known height (`ground_point`, `height_above`)."""
from __future__ import annotations
import pathlib
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


def _features(raw, names, mask_dir):
    sift, out = cv2.SIFT_create(2500, contrastThreshold=0.02), []
    for n in names:
        g = cv2.imread(str(raw / n), 0)
        m = cv2.imread(str(pathlib.Path(mask_dir) / (n + ".png")), 0) if mask_dir else None
        k, d = sift.detectAndCompute(g, m)
        out.append((np.float64([p.pt for p in k]) + .5, d))
    return out, g.shape


def _match(a, b, ratio=0.75):
    if a[1] is None or b[1] is None or min(len(a[1]), len(b[1])) < 20:
        return None
    m = [p for p, *q in cv2.BFMatcher().knnMatch(a[1], b[1], k=2) if q and p.distance < ratio * q[0].distance]
    if len(m) < 20:
        return None
    p, q = a[0][[x.queryIdx for x in m]], b[0][[x.trainIdx for x in m]]
    H, ok = cv2.findHomography(p, q, cv2.RANSAC, 4.0)
    if ok is None or ok.sum() < 20:
        return None
    ok = ok.ravel() > 0
    return p[ok], q[ok]


def solve(raw, frames, mask_dir=None, focal=None, gaps=(1, 2, 4, 8, 16), per_pair=60, seed=0):
    """Returns (f, k1, rotations camera-to-world, median error px, W, H)."""
    raw, names = pathlib.Path(raw), [f["name"] for f in frames]
    feats, (H, W) = _features(raw, names, mask_dir)
    rng, pairs = np.random.default_rng(seed), []
    for g in gaps:
        for i in range(len(names) - g):
            m = _match(feats[i], feats[i + g])
            if m is not None:
                k = rng.permutation(len(m[0]))[:per_pair]
                pairs.append((i, i + g, m[0][k], m[1][k]))
    linked = {i for i, j, *_ in pairs if j == i + 1}
    if len(linked) < len(names) - 1:
        raise RuntimeError(f"{len(names) - 1 - len(linked)} consecutive frame pairs could not be matched")
    c = np.array([W / 2, H / 2])

    def rays(p, f, k):
        d = (p - c) / f
        d = d / (1 + k * (d ** 2).sum(1, keepdims=True))
        return np.c_[d, np.ones(len(d))]

    def chain(f):
        R = [np.eye(3)]
        for i, j, p, q in sorted((x for x in pairs if x[1] == x[0] + 1), key=lambda x: x[0]):
            a, b = rays(p, f, 0), rays(q, f, 0)
            a, b = (v / np.linalg.norm(v, axis=1, keepdims=True) for v in (a, b))
            U, _, V = np.linalg.svd(a.T @ b)
            R.append(R[-1] @ (U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V))
        return Rotation.from_matrix(R).as_rotvec()
    I = np.concatenate([np.full(len(p), i) for i, _, p, _ in pairs])
    J = np.concatenate([np.full(len(p), j) for _, j, p, _ in pairs])
    P, Q = np.concatenate([x[2] for x in pairs]), np.concatenate([x[3] for x in pairs])
    n = len(names)

    def res(x):
        f, k, R = np.exp(x[0]), x[1], Rotation.from_rotvec(x[2:].reshape(-1, 3)).as_matrix()
        d = np.einsum("nij,nj->ni", R[J].transpose(0, 2, 1), np.einsum("nij,nj->ni", R[I], rays(P, f, k)))
        u = d[:, :2] / np.maximum(d[:, 2:], .05)
        t = rays(Q, f, k)[:, :2]
        return ((u - t) * f).ravel()
    S = lil_matrix((2 * len(P), 2 + 3 * n), dtype=int)
    S[:, :2] = 1
    r = np.arange(len(P))
    for a in (0, 1):
        for b in range(3):
            S[2 * r + a, 2 + 3 * I + b] = 1
            S[2 * r + a, 2 + 3 * J + b] = 1
    best = None
    for f0 in ([focal] if focal else [0.6 * W, 0.8 * W, 1.1 * W]):
        s = least_squares(res, np.r_[np.log(f0), 0, chain(f0).ravel()], jac_sparsity=S, loss="soft_l1", f_scale=1.0, x_scale="jac", max_nfev=40)
        if best is None or s.cost < best.cost:
            best = s
    e = np.linalg.norm(res(best.x).reshape(-1, 2), axis=1)
    return float(np.exp(best.x[0])), float(best.x[1]), Rotation.from_rotvec(best.x[2:].reshape(-1, 3)).as_matrix(), float(np.median(e)), W, H


def level(R, verticals=None):
    """World rotation making Z up. verticals: [(frame index, unit ray, unit ray)] pairs whose plane contains
    the vertical. Without them, assume the camera's x axis stays level through the pan."""
    A = np.array([np.cross(R[i] @ a, R[i] @ b) for i, a, b in verticals]) if verticals else R[:, :, 0]
    up = np.linalg.svd(A)[2][-1]
    up *= np.sign(up @ -R[:, :, 1].mean(0))
    y = R[0][:, 2] - up * (R[0][:, 2] @ up)
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, up), y, up])
