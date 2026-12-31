"""Phone-camera model: I = sRGB(T(2^g * w * L)), T(v) = v^gamma / (1 + v^gamma / s)."""
from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares


def oetf(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-9), 1 / 2.4) - 0.055)


def tone(v, gamma, s):
    v = np.power(np.maximum(v, 0), gamma)
    return v / (1 + v / s)


def apply(linear, p, view=None):
    g = p["g0"] + p.get("delta", {}).get(view, 0.0)
    return oetf(tone(2.0 ** g * np.array(p["w"]) * linear, p["gamma"], p["s"]))


IDENTITY = {"g0": 0.0, "w": [1.0, 1.0, 1.0], "gamma": 1.0, "s": 100.0, "delta": {}}


def fit(pairs):
    """pairs: [(view_name, linear (n,3) region medians, observed sRGB in 0..1 (n,3))].
    Every fourth view is held out; its error is returned next to the parameters."""
    pairs = [p for p in pairs if len(p[1])]
    if not pairs:
        return dict(IDENTITY), None
    held = pairs[3::4]
    train = [p for i, p in enumerate(pairs) if i % 4 != 3]
    n = len(train)

    def unpack(x):
        lw = np.array([x[1], 0.0, x[2]])
        return {"g0": x[0], "w": np.exp(lw).tolist(), "gamma": x[3], "s": np.exp(x[4]),
                "delta": {p[0]: float(d) for p, d in zip(train, x[5:])}}

    def res(x):
        p = unpack(x)
        r = [(apply(L, p, v) - I).ravel() / np.sqrt(len(L)) for v, L, I in train]
        return np.concatenate(r + [0.05 * x[5:], 0.05 * x[1:3]])

    lo = np.r_[-12, -1, -1, 0.9, np.log(8), -np.ones(n)]
    hi = np.r_[12, 1, 1, 1.1, np.log(1e3), np.ones(n)]
    L = np.concatenate([p[1] for p in train])
    I = np.concatenate([p[2] for p in train])
    g = np.log2(max(np.median(I ** 2.2), 1e-4) / max(np.median(L), 1e-6))
    x0 = np.r_[np.clip(g, -11, 11), 0, 0, 1.0, np.log(50), np.zeros(n)]
    sol = least_squares(res, x0, bounds=(lo, hi), loss="soft_l1", f_scale=0.05)
    p = unpack(sol.x)
    err = lambda ps: float(np.mean([np.abs(apply(L, p, v) - I).mean() for v, L, I in ps])) if ps else None
    p["train_error"], p["holdout_error"] = err(train), err(held)
    return p, p["holdout_error"] if held else p["train_error"]


def haze(linear, depth, rays, sun, length, air, glow, power=3.0):
    """Aerial perspective: air light grows with distance and warms towards the sun.
    depth: metres along each ray (0 = sky); rays: unit world directions; air, glow: linear RGB."""
    d = np.where(depth <= 0, 40 * length, depth)
    T = np.exp(-d / length)[..., None]
    k = np.clip((rays @ np.asarray(sun)) * 0.5 + 0.5, 0, 1)[..., None] ** power
    return linear * T + (1 - T) * (np.asarray(air) * (1 - k) + np.asarray(glow) * k)


def bloom(linear, strength=0.08, radius=0.012, limit=4.0):
    """Lens glare: a little of the light, highlights capped at `limit`, spread over two widths (fractions of image width)."""
    import cv2
    a = np.minimum(np.asarray(linear, np.float32), limit)
    w = a.shape[1]
    return linear * (1 - strength) + strength * (0.6 * cv2.GaussianBlur(a, (0, 0), radius * w) + 0.4 * cv2.GaussianBlur(a, (0, 0), 4 * radius * w))
