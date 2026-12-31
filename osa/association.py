"""Lift 2D instance masks to 3D: visible points vote for the masks they fall in,
then density clustering gives each instance a robust metric box."""
from __future__ import annotations
import json, pathlib
import cv2
import numpy as np
from sklearn.cluster import DBSCAN
from .cameras import project

FOLIAGE = {"tree", "plant", "bush", "flower", "hedge", "shrub"}


class Masks:
    """instances.json: [{"id", "label", "family", "moving"?, "parent"?}] and
    masks/<id>/<frame>.png, white where the instance is visible."""

    def __init__(self, root, cams):
        self.root = pathlib.Path(root)
        self.size = (cams["W"], cams["H"])
        self.instances = json.loads((self.root / "instances.json").read_text())
        self.by_id = {i["id"]: i for i in self.instances}
        self._cache = {}

    def frames(self, iid):
        return sorted(p.name for p in (self.root / "masks" / iid).glob("*.png"))

    def get(self, iid, frame):
        key = (iid, frame)
        if key not in self._cache:
            p = self.root / "masks" / iid / frame
            m = cv2.imread(str(p), 0) if p.exists() else None
            if m is None:
                m = np.zeros(self.size[::-1], np.uint8)
            elif (m.shape[1], m.shape[0]) != self.size:
                m = cv2.resize(m, self.size, interpolation=cv2.INTER_NEAREST)
            self._cache[key] = np.packbits(m > 127)
        w, h = self.size
        return np.unpackbits(self._cache[key], count=w * h).reshape(h, w).astype(bool)


def visible(cams, view, xyz, cell=12, slack=0.05):
    """Coarse depth-buffer test on a sparse cloud: drop points well behind the nearest
    point in their cell."""
    uv, z = project(cams, view, xyz)
    ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < cams["W"]) & (uv[:, 1] < cams["H"])
    c = np.floor(uv / cell)
    gw, gh = cams["W"] // cell + 1, cams["H"] // cell + 1
    c = np.where(ok[:, None], c, 0).astype(int)
    buf = np.full((gh, gw), np.inf)
    np.minimum.at(buf, (c[ok, 1], c[ok, 0]), z[ok])
    near = buf[c[:, 1], c[:, 0]]
    ok &= z <= near * (1 + slack)
    return uv, ok


def vote(cams, masks: Masks, xyz, min_votes=2, min_share=0.5):
    """Point index sets per instance."""
    votes = {i["id"]: np.zeros(len(xyz)) for i in masks.instances}
    seen = np.zeros(len(xyz))
    for v in cams["views"]:
        uv, ok = visible(cams, v, xyz)
        idx = np.where(ok)[0]
        px = uv[idx].astype(int)
        seen[idx] += 1
        for iid in votes:
            if v["name"] in set(masks.frames(iid)):
                votes[iid][idx] += masks.get(iid, v["name"])[px[:, 1], px[:, 0]]
    return {iid: np.where((n >= min_votes) & (n >= min_share * np.maximum(seen, 1)))[0]
            for iid, n in votes.items()}


def cluster(xyz, foliage=False):
    """Largest density cluster, in plan view (or in 3D for plants)."""
    if len(xyz) < 6:
        return xyz
    X = xyz if foliage else xyz[:, :2]
    span = np.percentile(X, 90, 0) - np.percentile(X, 10, 0)
    eps = max(0.15 * float(np.linalg.norm(span)), 1e-3)
    lab = DBSCAN(eps=eps, min_samples=4).fit_predict(X)
    if (lab >= 0).sum() == 0:
        return xyz
    return xyz[lab == np.bincount(lab[lab >= 0]).argmax()]


def rays_on_plane(cams, view, mask, z=0.0, n=400):
    """Intersect rays through mask pixels with the horizontal plane at height z."""
    ys, xs = np.where(mask)
    if not len(xs):
        return np.zeros((0, 3))
    k = np.linspace(0, len(xs) - 1, min(n, len(xs))).astype(int)
    c2w = np.array(view["c2w"])
    d = np.c_[xs[k] + .5, ys[k] + .5, np.ones(len(k))] @ np.linalg.inv(np.array(cams["K"])).T @ c2w[:3, :3].T
    t = (z - c2w[2, 3]) / np.where(np.abs(d[:, 2]) < 1e-9, 1e-9, d[:, 2])
    return (c2w[:3, 3] + d * t[:, None])[t > 0]


def oriented_box(p):
    """Plan-view minimum-area rectangle with outliers trimmed."""
    lo, hi = np.percentile(p, 2, 0), np.percentile(p, 98, 0)
    q = p[((p >= lo) & (p <= hi)).all(1)]
    q = q if len(q) >= 4 else p
    (cx, cy), (w, d), ang = cv2.minAreaRect(q[:, :2].astype(np.float32))
    while ang > 45:
        ang, w, d = ang - 90, d, w
    while ang <= -45:
        ang, w, d = ang + 90, d, w
    return {"center": [round(float(cx), 3), round(float(cy), 3)], "size": [round(float(w), 3), round(float(d), 3)],
            "yaw_deg": round(float(ang), 1), "z_min": round(float(q[:, 2].min()), 3), "z_max": round(float(q[:, 2].max()), 3)}


def measure(root, cams, masks: Masks):
    data = np.load(pathlib.Path(root) / "points.npz")
    xyz = data["xyz"]
    votes = vote(cams, masks, xyz)
    out = {}
    for inst in masks.instances:
        iid, idx = inst["id"], votes[inst["id"]]
        rec = {"label": inst["label"], "family": inst["family"], "moving": bool(inst.get("moving")),
               "frames": len(masks.frames(iid)), "points": int(len(idx))}
        if len(idx) >= 8 and not inst.get("moving"):
            rec.update(oriented_box(cluster(xyz[idx], inst["family"] in FOLIAGE)), source="points")
        else:   # few or no static points: bottom edge of the mask on the ground plane
            tr = []
            for v in cams["views"]:
                m = masks.get(iid, v["name"])
                if m.sum() < 20:
                    continue
                ys = np.where(m.any(1))[0]
                foot = m.copy()
                foot[: int(ys.max() - 0.05 * (np.ptp(ys) + 1))] = False
                g = rays_on_plane(cams, v, foot)
                if len(g):
                    x, y = np.median(g, 0)[:2]
                    tr.append([v["t"], round(float(x), 3), round(float(y), 3)])
            if tr:
                rec.update(center=np.median(np.array(tr)[:, 1:], 0).round(3).tolist(), source="ground rays")
                if inst.get("moving"):
                    rec["track"] = tr[:: max(1, len(tr) // 24)]
        rec["color"] = mean_color(root, cams, masks, iid)
        out[iid] = rec
    (pathlib.Path(root) / "measurements.json").write_text(json.dumps(out, indent=1))
    return out


def mean_color(root, cams, masks, iid):
    best = max(cams["views"], key=lambda v: masks.get(iid, v["name"]).sum())
    m = masks.get(iid, best["name"])
    if not m.any():
        return None
    img = cv2.imread(str(pathlib.Path(root) / "frames" / best["name"]))
    return [int(c) for c in np.median(img[m], 0)[::-1]]
