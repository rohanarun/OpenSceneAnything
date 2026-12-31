"""Evidence-based level of detail (Eqs. 1-4 of the paper).

L0 recipe, L1 fitted instance, L2 part-by-part. The fit test F needs a built
instance, so an element starts at L1 and is promoted once its silhouette fits.
"""
from __future__ import annotations
import dataclasses
import cv2
import numpy as np
from .config import LOD

RECIPE, INSTANCE, PARTS = 0, 1, 2
NAMES = {0: "procedural recipe", 1: "fitted instance", 2: "part-by-part"}


def inscribed_width(mask):
    m = np.pad(mask.astype(np.uint8), 1)
    return 2.0 * float(cv2.distanceTransform(m, cv2.DIST_L2, 5).max())


def evidence(masks, cams, iid):
    area = cams["W"] * cams["H"]
    shares = [s for s in (masks.get(iid, f).sum() / area for f in masks.frames(iid)) if s > 0]
    widths = [inscribed_width(masks.get(p["id"], f)) for p in masks.instances
              if p.get("parent") == iid for f in masks.frames(p["id"])]
    widths = [w for w in widths if w > 0]
    return {"frames": len(shares), "shares": shares, "share": float(np.median(shares)) if shares else 0.0,
            "parts": len(widths), "part_width": float(np.median(widths)) if widths else 0.0}


def decide(ev, cfg: LOD, fit=None):
    """`fit` is the median silhouette IoU of the fitted instance, or None before one exists."""
    s1 = ev["frames"] >= cfg.n1 and ev["share"] >= cfg.alpha1
    s2 = (ev["share"] >= cfg.alpha2 and sum(a >= cfg.alpha0 for a in ev["shares"]) >= cfg.n2
          and ev["part_width"] >= cfg.w0 and ev["parts"] >= cfg.m0)
    if not s1:
        return RECIPE
    return PARTS if s2 and fit is not None and fit >= cfg.tau else INSTANCE


def table(masks, cams, cfg: LOD, overrides=None, fits=None):
    """Level per element. `overrides` maps a family to {threshold: value}."""
    out = {}
    for inst in masks.instances:
        if inst.get("parent"):
            continue
        ov = {k: v for k, v in (overrides or {}).get(inst["family"], {}).items() if hasattr(cfg, k)}
        c = dataclasses.replace(cfg, **ov)
        ev = evidence(masks, cams, inst["id"])
        fit = (fits or {}).get(inst["id"])
        lvl = decide(ev, c, fit)
        out[inst["id"]] = {"level": lvl, "name": NAMES[lvl], "fit_iou": fit,
                           **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in ev.items() if k != "shares"}}
    return out


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0
