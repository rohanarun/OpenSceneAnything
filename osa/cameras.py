"""Camera solving with COLMAP, and the metric, gravity-aligned world frame.

Convention on disk (cameras.json): `c2w` is a 4x4 camera-to-world matrix with
OpenCV axes (x right, y down, z forward); the world is Z-up and in metres once
`apply_world` has run.
"""
from __future__ import annotations
import json, pathlib, shutil
import cv2
import numpy as np


class CameraError(RuntimeError):
    pass


def solve(root: pathlib.Path, frames, mask_dir=None, min_parallax=30.0, focal=None, seed=0):
    import pycolmap
    root = pathlib.Path(root)
    work = root / "colmap"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    pycolmap.set_random_seed(seed)
    db, raw = work / "db.db", root / "raw"
    names = [f["name"] for f in frames]
    first = cv2.imread(str(raw / names[0]))
    H, W = first.shape[:2]

    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "SIMPLE_RADIAL"
    if focal:
        reader.camera_params = f"{focal},{W / 2},{H / 2},0"
    if mask_dir:
        reader.mask_path = str(mask_dir)
    pycolmap.extract_features(db, raw, names, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader)
    if len(names) <= 150:
        pycolmap.match_exhaustive(db)
    else:
        pycolmap.match_sequential(db)

    parallax = median_parallax(raw, names)
    opts = pycolmap.IncrementalPipelineOptions()
    fixed = bool(focal) and parallax < min_parallax
    if fixed:   # too little parallax to observe focal length: hold the given value
        opts.ba_refine_focal_length = False
    recs = pycolmap.incremental_mapping(db, raw, work, options=opts)
    if not recs:
        raise CameraError(
            "COLMAP could not register this clip. This usually means the camera only pivots, "
            "or the scene has too little texture. Solve it elsewhere and pass --colmap-model.")
    rec = max(recs.values(), key=lambda r: r.num_reg_images())
    out = from_reconstruction(root, rec, frames)
    out["diagnostics"].update(median_parallax_px=round(parallax, 1), focal_fixed=fixed)
    save(root, out)
    return out


def load_model(root, model_dir, frames):
    """Use cameras solved by another tool (ViPE, GLOMAP, ...) exported as a COLMAP model.
    Image names must match the extracted frames (00000.png, 00001.png, ...)."""
    import pycolmap
    out = from_reconstruction(root, pycolmap.Reconstruction(str(model_dir)), frames)
    save(root, out)
    return out


def median_parallax(raw, names):
    """Residual motion, in px, left after the best homography between distant frames."""
    orb = cv2.ORB_create(1500)
    step, vals = max(1, len(names) // 4), []
    for i in range(0, len(names) - step, max(1, step // 2)):
        a, b = (cv2.imread(str(raw / names[k]), 0) for k in (i, i + step))
        ka, da = orb.detectAndCompute(a, None)
        kb, dbb = orb.detectAndCompute(b, None)
        if da is None or dbb is None:
            continue
        m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, dbb)
        if len(m) < 20:
            continue
        p = np.float32([ka[x.queryIdx].pt for x in m])
        q = np.float32([kb[x.trainIdx].pt for x in m])
        F, ok = cv2.findFundamentalMat(p, q, cv2.FM_RANSAC, 1.5, 0.999)
        if ok is None or ok.sum() < 15:
            continue
        ok = ok.ravel() > 0
        p, q = p[ok], q[ok]
        Hm, _ = cv2.findHomography(p, q, cv2.RANSAC, 3.0)
        if Hm is not None:
            vals.append(np.median(np.linalg.norm(cv2.perspectiveTransform(p[:, None], Hm)[:, 0] - q, axis=1)))
    return float(np.median(vals)) if vals else 0.0


def from_reconstruction(root, rec, frames):
    """Undistort frames to one pinhole camera and collect poses and points."""
    root = pathlib.Path(root)
    (root / "frames").mkdir(exist_ok=True)
    byname = {im.name: im for im in rec.images.values() if im.has_pose}
    views, K = [], None
    for f in frames:
        im = byname.get(f["name"])
        if im is None:
            continue
        cam = rec.cameras[im.camera_id]
        k = cam.calibration_matrix()
        img = cv2.imread(str(root / "raw" / f["name"]))
        h, w = img.shape[:2]
        if K is None:
            K = k.copy()
            K[0, 2], K[1, 2] = w / 2, h / 2
        gx, gy = np.meshgrid(np.arange(w) + .5, np.arange(h) + .5)
        rays = np.stack([(gx - K[0, 2]) / K[0, 0], (gy - K[1, 2]) / K[1, 1],
                         np.ones_like(gx)], -1).reshape(-1, 3)
        uv = np.asarray(cam.img_from_cam(rays)).reshape(h, w, 2).astype(np.float32) - .5
        img = cv2.remap(img, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        cv2.imwrite(str(root / "frames" / f["name"]), img)
        c2w = np.eye(4)
        c2w[:3] = im.cam_from_world().inverse().matrix()
        views.append({"name": f["name"], "t": f["t"], "c2w": c2w.tolist()})
    if len(views) < 3:
        raise CameraError(f"Only {len(views)} frames have a camera pose.")
    pts = [p for p in rec.points3D.values() if p.error < 2.0 and p.track.length() >= 3]
    xyz = np.array([p.xyz for p in pts]).reshape(-1, 3)
    rgb = np.array([p.color for p in pts]).reshape(-1, 3)
    np.savez(root / "points.npz", xyz=xyz, rgb=rgb)
    out = {"W": w, "H": h, "K": K.tolist(), "views": views, "metric": False}
    out["diagnostics"] = diagnostics(out, len(frames), rec.compute_mean_reprojection_error())
    return out


def diagnostics(cams, total, reproj):
    C = np.array([v["c2w"] for v in cams["views"]])[:, :3, 3]
    t = np.array([v["t"] for v in cams["views"]])
    speed = np.linalg.norm(np.diff(C, axis=0), axis=1) / np.maximum(np.diff(t), 1e-6)
    med = np.median(speed) + 1e-12
    jumps = [cams["views"][i + 1]["name"] for i in np.where(speed > 6 * med)[0]]
    return {"registered": len(C), "total": total, "reprojection_error_px": round(float(reproj), 3),
            "trajectory_jumps": jumps}


def save(root, cams):
    (pathlib.Path(root) / "cameras.json").write_text(json.dumps(cams, indent=1))


def load(root):
    return json.loads((pathlib.Path(root) / "cameras.json").read_text())


# ---------------------------------------------------------------- world frame

def project(cams, view, X):
    """World points -> pixel coordinates and camera depth."""
    K, c2w = np.array(cams["K"]), np.array(view["c2w"])
    Xc = (np.asarray(X) - c2w[:3, 3]) @ c2w[:3, :3]
    z = Xc[:, 2]
    uv = Xc @ K.T
    return uv[:, :2] / np.where(np.abs(z) < 1e-9, 1e-9, z)[:, None], z


def unproject(cams, view, uv, depth):
    K, c2w = np.array(cams["K"]), np.array(view["c2w"])
    d = np.c_[np.atleast_2d(uv), np.ones(len(np.atleast_2d(uv)))] @ np.linalg.inv(K).T
    return d * np.reshape(depth, (-1, 1)) @ c2w[:3, :3].T + c2w[:3, 3]


def fit_ground(xyz, up_hint, iters=2000, seed=0):
    """RANSAC for the lowest large plane whose normal is close to `up_hint`."""
    rng = np.random.default_rng(seed)
    up_hint = up_hint / np.linalg.norm(up_hint)
    scale = np.median(np.linalg.norm(xyz - np.median(xyz, 0), axis=1))
    tol, best = 0.01 * scale, (-1, None)
    for _ in range(iters):
        a, b, c = xyz[rng.choice(len(xyz), 3, replace=False)]
        n = np.cross(b - a, c - a)
        l = np.linalg.norm(n)
        if l < 1e-12:
            continue
        n = n / l * np.sign(n @ up_hint or 1)
        if n @ up_hint < np.cos(np.radians(25)):
            continue
        d = (xyz - a) @ n
        score = (np.abs(d) < tol).sum() - 2 * (d < -4 * tol).sum()  # little may lie below ground
        if score > best[0]:
            best = (score, (n, a))
    if best[1] is None:
        return up_hint, xyz[np.argmin(xyz @ up_hint)]
    n, a = best[1]
    inl = xyz[np.abs((xyz - a) @ n) < 1.5 * tol]
    c = inl.mean(0)
    m = np.linalg.svd(inl - c, full_matrices=False)[2][2]
    return m * np.sign(m @ n), c


def pixel_to_point(cams, xyz, frame, uv):
    """3D location at a pixel, from the nearest reconstructed points around it."""
    view = next(v for v in cams["views"] if v["name"] == frame)
    p, z = project(cams, view, xyz)
    ok = z > 0
    d = np.linalg.norm(p[ok] - np.asarray(uv, float), axis=1)
    k = np.argsort(d)[:5]
    if d[k[0]] > 0.05 * cams["W"]:
        return None
    return unproject(cams, view, [uv], np.median(z[ok][k]))[0]


def reference_length(cams, xyz, ref, n, origin):
    """Length of a reference in scene units.

    kind "height": q is the foot of an upright object on the ground and p the point
    straight above it. Both are solved from the ground plane, with no point lookup.
    kind "span": both ends are looked up in the point cloud.
    """
    if ref.get("kind") == "height":
        view = next(v for v in cams["views"] if v["name"] == ref["frame"])
        C = np.array(view["c2w"])[:3, 3]
        dp, dq = unproject(cams, view, [ref["p"], ref["q"]], [1, 1]) - C
        if dq @ n > -1e-6:
            return None
        foot = C + dq * ((origin - C) @ n) / (dq @ n)
        # closest approach of the ray C + a dp to the vertical line foot + h n
        a, h = np.linalg.lstsq(np.stack([dp, -n], 1), foot - C, rcond=None)[0]
        return float(h) if h > 0 and a > 0 else None
    a, b = (pixel_to_point(cams, xyz, ref["frame"], ref[k]) for k in "pq")
    return None if a is None or b is None else float(np.linalg.norm(a - b))


def apply_world(root, refs, up_hint=None, tolerance=0.15):
    """Rotate to Z-up, put the ground at z=0 and scale to metres.

    refs: [{"kind", "frame", "p": [x, y], "q": [x, y], "length_m", "what"}]. Two references
    must agree within `tolerance`; the report says so if they do not.
    """
    root = pathlib.Path(root)
    cams = load(root)
    data = np.load(root / "points.npz")
    xyz, rgb = data["xyz"], data["rgb"]
    c2w = np.array([v["c2w"] for v in cams["views"]])
    if up_hint is None:     # cameras are mostly held upright
        up_hint = -c2w[:, :3, 1].mean(0)
    n, origin = fit_ground(xyz, np.asarray(up_hint, float))
    fwd = c2w[len(c2w) // 2, :3, 2]
    y = fwd - n * (fwd @ n)
    y /= np.linalg.norm(y)
    R = np.stack([np.cross(y, n), y, n])        # +Y points along the middle camera's view
    scales = []
    for r in refs:
        l = reference_length(cams, xyz, r, n, origin)
        if l and l > 1e-9:
            scales.append(float(r["length_m"]) / l)
    s = float(np.median(scales)) if scales else 1.0
    spread = (max(scales) / min(scales) - 1) if len(scales) > 1 else None
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, -R @ origin
    for v in cams["views"]:
        m = M @ np.array(v["c2w"])
        m[:3, 3] *= s
        v["c2w"] = m.tolist()
    cams["metric"] = bool(scales)
    cams["world"] = {"scale": s, "scale_estimates": scales, "disagreement": spread,
                     "agree": spread is not None and spread <= tolerance}
    np.savez(root / "points.npz", xyz=((xyz - origin) @ R.T) * s, rgb=rgb)
    save(root, cams)
    return cams
