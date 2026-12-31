"""Terrain from reconstructed points: a robust height grid that generators take as a parameter."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve


def fit(points, x_range, y_range, cell, smooth=2.0, quantile=0.4, weight=1.0, extra=None):
    """Smoothest surface near the per-cell height quantile (low, so objects standing on the ground count less).
    extra: optional [(x, y, z, weight)] control points. Returns a JSON-friendly grid."""
    nx, ny = int((x_range[1] - x_range[0]) / cell) + 1, int((y_range[1] - y_range[0]) / cell) + 1
    P = np.asarray(points, float)
    i, j = np.round((P[:, 0] - x_range[0]) / cell).astype(int), np.round((P[:, 1] - y_range[0]) / cell).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < nx) & (j < ny)
    key, z = (j * nx + i)[ok], P[ok, 2]
    order = np.argsort(key)
    key, z = key[order], z[order]
    W, T = np.zeros(nx * ny), np.zeros(nx * ny)
    u, start = np.unique(key, return_index=True)
    for k, a, b in zip(u, start, np.r_[start[1:], len(z)]):
        W[k] = weight * min(1.0, (b - a) / 3)
        T[k] = W[k] * np.quantile(z[a:b], quantile)
    for x, y, h, w in extra or []:
        a, b = round((x - x_range[0]) / cell), round((y - y_range[0]) / cell)
        if 0 <= a < nx and 0 <= b < ny:
            W[b * nx + a] += w
            T[b * nx + a] += w * h
    n, r, c, v = 0, [], [], []
    idx = np.arange(nx * ny).reshape(ny, nx)
    for a, b, d in ((idx[:, :-2], idx[:, 1:-1], idx[:, 2:]), (idx[:-2], idx[1:-1], idx[2:])):     # second differences
        a, b, d = a.ravel(), b.ravel(), d.ravel()
        q = np.arange(n, n + len(a))
        r += [q, q, q]
        c += [a, b, d]
        v += [np.ones(len(a)), -2 * np.ones(len(a)), np.ones(len(a))]
        n += len(a)
    L = coo_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(n, nx * ny)).tocsr()
    Z = spsolve((smooth * L.T @ L + diags(W + 1e-6)).tocsc(), T + 1e-6 * np.median(P[:, 2]))
    Z = gaussian_filter(Z.reshape(ny, nx), 0.7)
    return {"x0": float(x_range[0]), "y0": float(y_range[0]), "cell": float(cell), "nx": nx, "ny": ny, "z": np.round(Z, 3).ravel().tolist()}
