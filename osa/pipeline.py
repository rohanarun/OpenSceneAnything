"""The owner loop: plan, author, assemble, check, judge, accept or reject (Algorithm 1)."""
from __future__ import annotations
import copy, json, pathlib, shutil, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from . import association, cameras, judge as judging, lod, photometric, prompts, segment, video
from .blender import run as blender
from .library import Library
from .llm import BadReply, ask_until, backend, block, parse_json

PROXY = pathlib.Path(__file__).with_name("proxy.py")


def spread(items, n):
    items = list(items)
    return [items[i] for i in sorted(set(np.linspace(0, len(items) - 1, min(n, len(items))).round().astype(int)))]


def srgb_to_linear(x):
    x = np.asarray(x, float)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def grid(rows, titles=None, width=1600):
    """Rows of BGR images -> one contact sheet."""
    out = []
    for i, row in enumerate(rows):
        w = width // len(row)
        ims = [cv2.resize(im, (w - 6, int(im.shape[0] * (w - 6) / im.shape[1])), interpolation=cv2.INTER_AREA) for im in row]
        h = max(im.shape[0] for im in ims) + 26
        strip = np.full((h, width, 3), 255, np.uint8)
        for j, im in enumerate(ims):
            strip[24:24 + im.shape[0], j * w:j * w + im.shape[1]] = im
            if titles and titles[i][j]:
                cv2.putText(strip, titles[i][j], (j * w + 3, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        out.append(strip)
    return np.vstack(out)


class Run:
    def __init__(self, root, cfg, library="library"):
        self.root, self.cfg = pathlib.Path(root).resolve(), cfg
        self.root.mkdir(parents=True, exist_ok=True)
        self.lib = Library(library)
        self.llm = backend(cfg, self.root)
        self.t0, self.history = time.time(), []
        self.rng = np.random.default_rng(cfg.seed)
        self._cache = {}

    # -------------------------------------------------------------- utilities
    def log(self, kind, **kw):
        with open(self.root / "log.jsonl", "a") as f:
            f.write(json.dumps({"s": round(time.time() - self.t0, 1), "event": kind, **kw}, default=float) + "\n")
        print(f"[{(time.time() - self.t0) / 60:5.1f}m] {kind}: " + ", ".join(f"{k}={v}" for k, v in kw.items())[:300], flush=True)

    def frame(self, name, width=None):
        im = cv2.imread(str(self.root / "frames" / name))
        return im if width is None else cv2.resize(im, (width, round(im.shape[0] * width / im.shape[1])), interpolation=cv2.INTER_AREA)

    def time_left(self):
        return self.cfg.budget_minutes * 60 - (time.time() - self.t0)

    # -------------------------------------------------------------- stage 1: observations
    def observe(self, src, focal=None, colmap_model=None, masks=None, camera_masks=None):
        r = self.root
        if not (r / "frames.json").exists():
            video.extract(src, r, self.cfg.max_frames, self.cfg.fps, self.cfg.width)
        frames = json.loads((r / "frames.json").read_text())
        if not (r / "cameras.json").exists():
            if masks and not camera_masks:
                camera_masks = segment.static_masks(masks, r, frames)
            c = cameras.load_model(r, colmap_model, frames) if colmap_model else \
                cameras.solve(r, frames, camera_masks, self.cfg.min_parallax_px, focal, self.cfg.seed)
            self.log("cameras", **c["diagnostics"])
        self.cams = cameras.load(r)
        self.views = self.cams["views"]
        self.keyviews = spread(self.views, self.cfg.agent_views)
        if "world" not in self.cams:
            self.set_world()
        if not (r / "instances.json").exists():
            if masks:
                segment.import_masks(masks, r)
            else:
                v = ask_until(self.llm, "owner", prompts.OWNER, prompts.VOCAB, [self.reference_sheet()],
                              lambda t: [dict(p, text=str(p["text"])) for p in parse_json(t)["prompts"]])
                segment.sam3(r, self.cams, v)
        self.masks = association.Masks(r, self.cams)
        if not self.masks.instances:
            raise SystemExit("Segmentation found no instances.")
        self.meas = association.measure(r, self.cams, self.masks)
        self.top = [i["id"] for i in self.masks.instances if not i.get("parent")]

    def set_world(self):
        c, note = self.cams, ""

        def parse(text):
            refs = parse_json(text)["refs"]
            for x in refs:
                if x["frame"] not in {v["name"] for v in c["views"]}:
                    raise ValueError(f"unknown frame {x['frame']}")
                x["p"], x["q"], x["length_m"] = [float(a) for a in x["p"]], [float(a) for a in x["q"]], float(x["length_m"])
            if len(refs) < 2:
                raise ValueError("two references are needed")
            return refs
        backup = {f: (self.root / f).read_bytes() for f in ("cameras.json", "points.npz")}
        for attempt in range(2):
            refs = ask_until(self.llm, "owner", prompts.OWNER, prompts.WORLD.format(W=c["W"], H=c["H"], note=note),
                             [self.reference_sheet()], parse)
            out = cameras.apply_world(self.root, refs)
            w = out["world"]
            if w["agree"] or attempt:
                break
            note = (f"\nYour previous references implied scales of {[round(s, 3) for s in w['scale_estimates']]} metres per unit, "
                    "which disagree or could not be located in 3D. Choose better-textured end points or different references.")
            for f, b in backup.items():
                (self.root / f).write_bytes(b)
        self.cams, self.views = out, out["views"]
        self.keyviews = spread(self.views, self.cfg.agent_views)
        self.log("world", **w)
        if not w["agree"]:
            print("WARNING: the two scale references disagree; treat absolute sizes as approximate.")

    def reference_sheet(self):
        ks = self.keyviews
        rows = [ks[i:i + 2] for i in range(0, len(ks), 2)]
        return grid([[self.frame(v["name"]) for v in r] for r in rows], [[v["name"] for v in r] for r in rows])

    def path_text(self):
        P = [np.round(np.array(v["c2w"])[:3, 3], 2).tolist() for v in spread(self.views, 5)]
        return f"{len(self.views)} views over {self.views[-1]['t']:.1f}s, camera at " + " -> ".join(map(str, P))

    # -------------------------------------------------------------- stage 2: plan
    def plan(self):
        p = self.root / "plan.json"
        levels = lod.table(self.masks, self.cams, self.cfg.lod)

        def parse(text):
            d = parse_json(text)
            seen = [e for c in d["components"] for e in c.setdefault("elements", [])]
            missing, extra = set(self.top) - set(seen), set(seen) - set(self.top)
            twice = {e for e in seen if seen.count(e) > 1}
            if missing or extra or twice:
                raise ValueError(f"elements missing: {sorted(missing)}; unknown: {sorted(extra)}; repeated: {sorted(twice)}")
            ids = [c["id"] for c in d["components"]]
            if len(set(ids)) != len(ids) or any(not str(i).isidentifier() for i in ids):
                raise ValueError("component ids must be unique snake_case identifiers")
            if sum(c.get("kind") == "environment" for c in d["components"]) != 1:
                raise ValueError("exactly one component must have kind environment")
            for c in d["components"]:
                c.setdefault("family", "misc"), c.setdefault("brief", "")
                c["supports"] = [s for s in c.get("supports", []) if s in ids]
            return d
        if p.exists():
            d = json.loads(p.read_text())
        else:
            text = prompts.PLAN.format(
                measurements=json.dumps({k: v for k, v in self.meas.items() if k in self.top}),
                lod=json.dumps({k: [v["name"], {"share": v["share"], "frames": v["frames"]}] for k, v in levels.items()}),
                path=self.path_text(), generators=[g["name"] for g in self.lib.generators()] or "none",
                lessons=json.dumps(self.lib.lessons()[-40:]) if self.lib.lessons() else "none")
            d = ask_until(self.llm, "owner", prompts.OWNER, text, [self.reference_sheet()], parse)
            p.write_text(json.dumps(d, indent=1))
        self.planned = d
        self.overrides = d.get("lod_overrides", {})
        self.log("plan", components=[c["id"] for c in d["components"]])
        return d

    def coarse(self):
        """Measured proxies, so authors work against neighbours and occluders from the start."""
        cams = np.array([v["c2w"] for v in self.views])[:, :3, 3]
        pts = np.load(self.root / "points.npz")["xyz"]
        ext = float(np.percentile(np.abs(pts[:, :2]), 98)) * 1.5 + float(np.abs(cams[:, :2]).max())
        comps = []
        for c in self.planned["components"]:
            boxes = []
            for e in c["elements"]:
                m = self.meas[e]
                if "size" not in m and "center" not in m:
                    continue
                col = np.clip(srgb_to_linear(np.array(m["color"] or [128] * 3) / 255), 0.03, 0.9).round(3).tolist()
                s = m.get("size", [1, 1])
                boxes.append({"element": e, "label": m["label"], "center": m["center"], "yaw": m.get("yaw_deg", 0), "color": col,
                              "size": [max(s[0], .05), max(s[1], .05), max(m.get("z_max", 1.5), 0.1)], "track": m.get("track")})
            comps.append({**c, "generator": str(PROXY), "proxy": True, "seed": 0,
                          "params": {"environment": c.get("kind") == "environment", "extent": round(ext, 2), "boxes": boxes}})
        light = self.planned.get("lighting", {})
        dur = max(self.views[-1]["t"], 1e-3)
        return {"fps": max(1, round((len(self.views) - 1) / dur)) if dur < 1 else 30, "components": comps,
                "indoor": bool(light.get("indoor")),
                "lighting": {"sky": light.get("sky", {}), "lamps": light.get("lamps", []),
                             **({} if light.get("indoor") else {"sun": {"azimuth_deg": 135, "elevation_deg": 45, "strength": 3}})},
                "photometric": dict(photometric.IDENTITY)}

    # -------------------------------------------------------------- rendering and measurement
    def element_of(self, scene, row):
        if row.get("element"):
            return row["element"]
        els = next((c["elements"] for c in scene["components"] if c["id"] == row["component"]), [])
        return els[0] if len(els) == 1 else None

    def evaluate(self, scene, views=None, width=None, samples=None, audit=True, color=True):
        """Render, ids and audits for a scene. Raises BlenderError with the traceback if a generator fails."""
        cfg, views = self.cfg, views or self.keyviews
        width = width or cfg.render_width
        with tempfile.TemporaryDirectory() as tmp:
            ops = [{"op": "ids", "views": views, "width": cfg.fit_width, "out": tmp}]
            if color:
                ops.append({"op": "render", "views": views, "width": width, "samples": samples or cfg.samples, "out": tmp})
            if audit:
                ops.append({"op": "audit", "supports": [[c["id"], s] for c in scene["components"] for s in c.get("supports", [])]})
            res = blender.run(cfg, scene, self.cams, ops)
            if res["errors"]:
                raise blender.BlenderError("\n".join(f"{k}:\n{v}" for k, v in res["errors"].items()))
            out = {"table": res["ops"][0], "audit": res["ops"][-1] if audit else None, "views": views, "linear": {}, "ids": {}, "depth": {}}
            for v in views:
                z = np.load(f"{tmp}/{v['name']}.ids.npz")
                out["ids"][v["name"]], out["depth"][v["name"]] = z["ids"], z["depth"]
                if color:
                    out["linear"][v["name"]] = np.load(f"{tmp}/{v['name']}.npy")
        els = [None] + [self.element_of(scene, r) for r in out["table"]]
        out["elements"] = {e: [i for i, x in enumerate(els) if x == e] for e in set(els) if e}
        return out

    def display(self, scene, ev, name):
        rgb = photometric.apply(ev["linear"][name], scene["photometric"], name)
        return (rgb[..., ::-1] * 255 + .5).astype(np.uint8)

    def small_mask(self, iid, name, shape):
        return cv2.resize(self.masks.get(iid, name).astype(np.uint8), shape[::-1], interpolation=cv2.INTER_AREA) > 0

    def ious(self, ev, elements=None):
        out = {}
        for e in elements or self.top:
            vals = []
            for v in ev["views"]:
                ids = ev["ids"][v["name"]]
                obs = cv2.resize(self.masks.get(e, v["name"]).astype(np.float32), ids.shape[::-1], interpolation=cv2.INTER_AREA) > .5
                ren = np.isin(ids, ev["elements"].get(e, []))
                if obs.sum() + ren.sum() >= 12:
                    vals.append(lod.iou(obs, ren))
            out[e] = round(float(np.median(vals)), 3) if vals else None
        return out

    def region_pairs(self, scene, ev, min_px=25):
        """Median linear render vs. observed colour per element and for the sky, per view,
        where render and video agree on what is visible."""
        pairs, per = [], {}
        for v in ev["views"]:
            n = v["name"]
            ids = ev["ids"][n]
            lin = cv2.resize(ev["linear"][n], ids.shape[::-1], interpolation=cv2.INTER_AREA)
            obs = cv2.resize(self.frame(n), ids.shape[::-1], interpolation=cv2.INTER_AREA)[..., ::-1] / 255.0
            masks = {e: self.small_mask(e, n, ids.shape) for e in self.top}
            regions = {e: np.isin(ids, k) & masks[e] for e, k in ev["elements"].items() if e in masks}
            regions["sky"] = (ids == 0) & ~np.any(list(masks.values()), axis=0)
            L, I = [], []
            for e, m in regions.items():
                if m.sum() < min_px:
                    continue
                a, b = np.median(lin[m], 0), np.median(obs[m], 0)
                L.append(a), I.append(b)
                per.setdefault(e, []).append((n, a, b))
            pairs.append((n, np.array(L).reshape(-1, 3), np.array(I).reshape(-1, 3)))
        return pairs, per

    def albedo_ratios(self, scene, per):
        """Observed / rendered linear colour per element after undoing the camera model."""
        p, out = scene["photometric"], {}
        for e, rows in per.items():
            r = []
            for n, a, b in rows:
                d = np.minimum(srgb_to_linear(b), 0.98)
                v = np.power(d / (1 - d / p["s"]), 1 / p["gamma"]) / (2 ** (p["g0"] + p["delta"].get(n, 0)) * np.array(p["w"]))
                r.append(v / np.maximum(a, 1e-5))
            out[e] = np.median(r, 0).round(2).tolist()
        return out

    # -------------------------------------------------------------- lighting
    def fit_lighting(self, scene):
        """Sweep the sun against shading inside each region (so albedo errors cancel), then fit the camera model."""
        scene = copy.deepcopy(scene)
        views, W = spread(self.views, 3), self.cfg.fit_width
        if not scene["indoor"]:
            sky, lamps = {k: v for k, v in scene["lighting"].get("sky", {}).items() if k != "strength"}, scene["lighting"].get("lamps", [])
            best = None
            for stage in range(2):
                dirs = [(a, e) for a in range(0, 360, 30) for e in (20, 40, 60)] if stage == 0 else \
                    [(best[1] + a, min(85, max(5, best[2] + e))) for a in (-15, 0, 15) for e in (-10, 0, 10)]
                with tempfile.TemporaryDirectory() as tmp:
                    ops = [{"op": "ids", "views": views, "width": W, "out": tmp},
                           {"op": "lighting", "spec": {"sky": sky, "lamps": lamps}},
                           {"op": "render", "views": views, "width": W, "samples": 16, "out": f"{tmp}/sky"}]
                    for i, (a, e) in enumerate(dirs):
                        ops += [{"op": "lighting", "spec": {"sun": {"azimuth_deg": a, "elevation_deg": e, "strength": 1.0}, "sky": {**sky, "strength": 0}}},
                                {"op": "render", "views": views, "width": W, "samples": 16, "out": f"{tmp}/{i}"}]
                    res = blender.run(self.cfg, scene, self.cams, ops)
                    if res["errors"]:
                        raise blender.BlenderError(str(res["errors"]))
                    regs, obs = [], []
                    for v in views:
                        ids = np.load(f"{tmp}/{v['name']}.ids.npz")["ids"]
                        o = cv2.GaussianBlur(cv2.resize(self.frame(v["name"]), ids.shape[::-1], interpolation=cv2.INTER_AREA), (0, 0), 1.5)
                        obs.append(np.log(srgb_to_linear(o / 255.0).mean(-1) + 0.01))
                        regs.append(ids)
                    lum = lambda d: [cv2.GaussianBlur(np.load(f"{tmp}/{d}/{v['name']}.npy").mean(-1), (0, 0), 1.5) for v in views]
                    S = lum("sky")
                    for i, (a, e) in enumerate(dirs):
                        U = lum(i)
                        for k in (0.5, 1, 2, 4, 8, 16):
                            s = shading_score([x + k * y for x, y in zip(S, U)], obs, regs)
                            if best is None or s > best[0]:
                                best = (s, a, e, k)
            sun = {"azimuth_deg": best[1] % 360, "elevation_deg": best[2], "strength": best[3]}
            scene["lighting"].update(sun=sun, sky={**sky, "strength": 1.0})
            self.log("sun", score=round(best[0], 3), **sun)
        self.fit_camera_model(scene)
        return scene

    def fit_camera_model(self, scene):
        ev = self.evaluate(scene, spread(self.views, 8), self.cfg.fit_width, 24, audit=False)
        p, err = photometric.fit(self.region_pairs(scene, ev)[0])
        scene["photometric"] = p
        self.log("camera model", holdout_error=err, exposure=p["g0"])

    # -------------------------------------------------------------- authoring
    def comp_views(self, comp, n=3):
        """Frames where the component is largest, spread over time."""
        els = comp["elements"]
        area = lambda v: sum(int(self.masks.get(e, v["name"]).sum()) for e in els)
        chunks = np.array_split(np.arange(len(self.views)), n)
        return [max((self.views[i] for i in c), key=area) for c in chunks if len(c)]

    def crop(self, comp, name):
        m = np.zeros((self.cams["H"], self.cams["W"]), bool)
        for e in comp["elements"]:
            m |= self.masks.get(e, name)
        if not m.any() or m.mean() > 0.5:
            return None
        ys, xs = np.where(m)
        px, py = 0.15 * np.ptp(xs) + 20, 0.15 * np.ptp(ys) + 20
        x0, x1 = max(0, xs.min() - px) / m.shape[1], min(m.shape[1], xs.max() + px) / m.shape[1]
        y0, y1 = max(0, ys.min() - py) / m.shape[0], min(m.shape[0], ys.max() + py) / m.shape[0]
        return x0, y0, x1, y1

    def author(self, scene, comp_id, instruction=None):
        """Write or revise one component. Returns the updated component, or None if nothing valid came back."""
        comp = copy.deepcopy(next(c for c in scene["components"] if c["id"] == comp_id))
        views = self.comp_views(comp)
        fits = self._fits
        levels = lod.table(self.masks, self.cams, self.cfg.lod, self.overrides, fits)
        els = {e: {**{k: v for k, v in self.meas[e].items() if k not in ("points", "source")}, "level": levels[e]["name"],
                   "parts": [i["id"] for i in self.masks.instances if i.get("parent") == e][:40]} for e in comp["elements"]}
        crops = {v["name"]: self.crop(comp, v["name"]) for v in views}

        def cut(im, name):
            b = crops[name]
            h, w = im.shape[:2]
            return im if b is None else im[int(b[1] * h):int(b[3] * h) + 1, int(b[0] * w):int(b[2] * w) + 1]
        full = grid([[self.frame(v["name"]) for v in views]], [[v["name"] for v in views]])
        near = grid([[cut(self.frame(v["name"]), v["name"]) for v in views]], [[v["name"] + " (crop)" for v in views]])
        reuse = "" if not comp.get("proxy") else "".join(
            f"\nLibrary generator for this family, to adapt if useful ({g['name']}):\n```\n{g['source'][:8000]}\n```\nparams: {json.dumps(g['params'])[:1500]}\n"
            for g in self.lib.find(comp["family"]))
        task = "\nTask: write this component. It is currently a plain box proxy." if comp.get("proxy") else \
            f"\nTask: revise this component. Current generator:\n```\n{pathlib.Path(comp['generator']).read_text()}\n```\nparams: {json.dumps(comp['params'])}"
        if instruction:
            task += f"\nThe owner asks: {instruction}"
        feedback, images, good = "", [full, near], None
        rev = self.root / "components" / comp_id
        for rnd in range(self.cfg.author_rounds):
            if self.time_left() < 0:
                break
            text = prompts.BRIEF.format(
                id=comp_id, family=comp["family"], kind=comp.get("kind", "family"), brief=comp["brief"], elements=json.dumps(els),
                neighbours=json.dumps({c["id"]: c["brief"][:160] for c in scene["components"] if c["id"] in comp.get("neighbours", [])}),
                supports=comp["supports"], lighting=json.dumps(scene["lighting"]), path=self.path_text(), task=task, reuse=reuse,
                feedback=feedback, cropnote=", then crops around this component" + (", then the last render beside the frames" if len(images) > 2 else ""))

            def parse(t):
                src = block(t, "python")
                d = parse_json(t)
                if src is None:
                    if d.get("accept") and good:
                        return None, d
                    raise BadReply("no ```python block with the generator")
                bad = blender.check_source(src)
                if bad:
                    raise BadReply("generator rejected: " + "; ".join(bad))
                return src, d
            try:
                src, d = ask_until(self.llm, "author", prompts.AUTHOR, text, images, parse)
            except BadReply as e:
                self.log("author failed", component=comp_id, why=str(e)[:200])
                break
            if src is None:
                break
            d_ = rev / f"rev{len(list(rev.glob('rev*'))):03d}"
            d_.mkdir(parents=True)
            (d_ / "generator.py").write_text(src)
            (d_ / "delivery.json").write_text(json.dumps(d, indent=1))
            ids = {c["id"] for c in scene["components"]}
            cand = {**comp, "generator": str(d_ / "generator.py"), "params": d.get("params", {}), "proxy": False,
                    "supports": sorted((set(comp["supports"]) | set(d.get("supports", []))) & ids - {comp_id})}
            trial = replace(scene, cand)
            try:
                ev = self.evaluate(trial, views)
            except blender.BlenderError as e:
                feedback = f"\nYour last generator failed in Blender:\n{str(e)[-1500:]}\nFix it and reply in full."
                task = f"\nTask: fix this generator:\n```\n{src}\n```"
                self.log("author build failed", component=comp_id, round=rnd)
                continue
            iou = self.ious(ev, comp["elements"])
            ratio = self.albedo_ratios(trial, {k: v for k, v in self.region_pairs(trial, ev)[1].items() if k in comp["elements"]})
            find = {k: [x for x in v if self.mine(x, comp_id, ev)][:12] for k, v in ev["audit"].items()}
            find = {k: v for k, v in find.items() if v}
            good = cand
            (d_ / "check.json").write_text(json.dumps({"iou": iou, "albedo_ratio": ratio, "findings": find}, indent=1))
            cmp_ = grid([[cut(self.frame(v["name"]), v["name"]) for v in views], [cut(self.display(trial, ev, v["name"]), v["name"]) for v in views]],
                        [[v["name"] + " video" for v in views], [v["name"] + " render" for v in views]])
            cv2.imwrite(str(d_ / "compare.png"), cmp_)
            self.log("author", component=comp_id, round=rnd, iou=iou, findings={k: len(v) for k, v in find.items()})
            images = [full, near, cmp_]
            task = f"\nTask: refine this component. Current generator:\n```\n{src}\n```\nparams: {json.dumps(cand['params'])}" + \
                (f"\nThe owner asks: {instruction}" if instruction else "")
            feedback = f"\nLast render: silhouette IoU {json.dumps(iou)}; observed/rendered colour {json.dumps(ratio)}; findings {json.dumps(find)}.\n"
            reuse = ""
        return good

    def mine(self, finding, comp_id, ev):
        owner = {r["object"]: r["component"] for r in ev["table"]}
        return comp_id in finding or owner.get(finding) == comp_id

    def author_many(self, scene, jobs):
        """jobs: [(component id, instruction)]; authors work in parallel against the same scene."""
        with ThreadPoolExecutor(self.cfg.parallel_authors) as ex:
            got = list(ex.map(lambda j: self.author(scene, *j), jobs))
        for c in got:
            if c:
                scene = replace(scene, c)
        return scene, [j[0] for j, c in zip(jobs, got) if c]

    # -------------------------------------------------------------- checks and judging
    def check(self, parent, cand):
        """Compare audits and motion with the parent. Returns the reasons for rejection."""
        out = []
        a, b = self.audits(parent), self.audits(cand)
        for k in b:
            if len(b[k]) > len(a[k]):
                out.append(f"{k}: {len(a[k])} -> {len(b[k])} ({'; '.join(sorted(set(b[k]) - set(a[k]))[:5])})")
        moving = [i["id"] for i in self.masks.instances if i.get("moving") and not i.get("parent")]
        if moving:
            views = spread(self.views, 12)
            pa, ca = (self.ious(self.evaluate(s, views, audit=False, color=False), moving) for s in (parent, cand))
            out += [f"motion of {e}: IoU {pa[e]} -> {ca[e]}" for e in moving
                    if pa[e] is not None and (ca[e] or 0) < pa[e] - self.cfg.motion_drop]
        return out

    def key(self, scene):
        return json.dumps([scene["components"], scene["lighting"], scene["photometric"]], sort_keys=True, default=str)

    def cached(self, scene, what, fn):
        k = (str(what), self.key(scene))
        if k not in self._cache:
            self._cache[k] = fn()
        return self._cache[k]

    def audits(self, scene):
        return self.cached(scene, "audit", lambda: self.evaluate(scene, self.keyviews[:1], color=False)["audit"])

    def novel(self):
        """Cameras beside and above the input path, aimed at what the input camera saw."""
        out, xyz = [], np.load(self.root / "points.npz")["xyz"]
        for i, v in enumerate(spread(self.views, self.cfg.novel_views)):
            M = np.array(v["c2w"])
            _, z = cameras.project(self.cams, v, xyz)
            d = float(np.median(z[z > 0])) if (z > 0).any() else 5.0
            target = M[:3, 3] + M[:3, 2] * d
            pos = M[:3, 3] + M[:3, 0] * d * (0.3 if i % 2 else -0.3) + np.array([0, 0, 0.12 * d])
            f = (target - pos) / np.linalg.norm(target - pos)
            x = np.cross(f, [0, 0, 1])
            x /= np.linalg.norm(x) + 1e-9
            N = np.eye(4)
            N[:3, :3], N[:3, 3] = np.stack([x, np.cross(f, x), f], 1), pos
            out.append({"name": f"novel{i:02d}", "t": v["t"], "c2w": N.tolist(), "ref": v["name"]})
        return out

    def judge(self, parent, cand):
        j = judging.AgentJudge(self.llm) if self.cfg.judge == "agent" else judging.MetricJudge()
        groups = {"original": [dict(v, ref=v["name"]) for v in spread(self.views, self.cfg.judge_views)]}
        if self.cfg.novel_views >= self.cfg.min_pairs and self.cfg.judge == "agent":
            groups["novel"] = self.novel()
        out = {}
        for g, views in groups.items():
            shots = [self.cached(s, [g] + [v["name"] for v in views], lambda: self.shots(s, views)) for s in (parent, cand)]
            pairs = [(self.frame(v["ref"]), shots[0][v["name"]], shots[1][v["name"]]) for v in views]
            out[g] = judging.compare(j, pairs, self.cfg, g, self.rng)
        return out

    def shots(self, scene, views):
        ev = self.evaluate(scene, views, audit=False)
        return {v["name"]: self.display(scene, ev, v["name"]) for v in views}

    # -------------------------------------------------------------- main loop
    def report_table(self, scene, ev):
        iou = self.ious(ev)
        self._fits = {k: v for k, v in iou.items() if v is not None}
        ratio = self.albedo_ratios(scene, self.region_pairs(scene, ev)[1])
        lv = lod.table(self.masks, self.cams, self.cfg.lod, self.overrides, self._fits)
        return {e: {"iou": iou[e], "albedo_ratio": ratio.get(e), "level": lv[e]["name"]} for e in self.top}

    def sheet(self, scene, ev):
        return grid([[self.frame(v["name"]), self.display(scene, ev, v["name"])] for v in ev["views"]],
                    [[v["name"] + " video", v["name"] + " render"] for v in ev["views"]])

    def save_scene(self, scene, tag):
        d = self.root / "scenes"
        d.mkdir(exist_ok=True)
        (d / f"{tag}.json").write_text(json.dumps(scene, indent=1))
        (self.root / "state.json").write_text(json.dumps({"scene": scene, "history": self.history}, indent=1))

    def reconstruct(self):
        cfg, state = self.cfg, self.root / "state.json"
        self.plan()
        self._fits = {}
        if state.exists():
            s = json.loads(state.read_text())
            scene, self.history = s["scene"], s["history"]
            self.log("resumed", revisions=len(self.history))
        else:
            scene = self.fit_lighting(self.coarse())
            self.save_scene(scene, "000-proxy")
            env = [c["id"] for c in scene["components"] if c.get("kind") == "environment"]
            scene, _ = self.author_many(scene, [(c, None) for c in env])
            scene, _ = self.author_many(scene, [(c["id"], None) for c in scene["components"] if c["id"] not in env])
            scene = self.fit_lighting(scene)
            self.save_scene(scene, "001-initial")
        rev = 0
        while self.time_left() > 0 and rev < cfg.max_revisions:
            ev = self.evaluate(scene)
            table = self.report_table(scene, ev)
            img = self.sheet(scene, ev)
            ids = {c["id"] for c in scene["components"]}

            def parse(t):
                d = parse_json(t)
                for x in d["defects"]:
                    if x["component"] not in ids:
                        raise ValueError(f"unknown component {x['component']}; use one of {sorted(ids)}")
                    x["instruction"] = str(x["instruction"])
                return d
            d = ask_until(self.llm, "owner", prompts.OWNER, prompts.REVISE.format(
                table=json.dumps(table), audits=json.dumps({k: v[:15] for k, v in ev["audit"].items() if v}) or "none",
                components=json.dumps({c["id"]: c["elements"] for c in scene["components"]}), lighting=json.dumps(scene["lighting"]),
                history=json.dumps(self.history[-10:])), [img], parse)
            if not d["defects"] and not d.get("refit_lighting"):
                self.log("owner is satisfied")
                break
            rev += 1
            merged = {}
            for x in d["defects"]:
                merged.setdefault(x["component"], []).append(x["instruction"])
            cand, changed = self.author_many(scene, [(c, " ".join(i)) for c, i in merged.items()])
            if d.get("refit_lighting"):
                cand = self.fit_lighting(cand)
            rec = {"revision": len(self.history) + 1, "defects": d["defects"], "changed": changed}
            if cand is not scene:
                rec["blocked"] = self.check(scene, cand)
                if rec["blocked"]:
                    rec["accepted"] = False
                else:
                    rec["judging"] = v = self.judge(scene, cand)
                    lost = any(g["verdict"] < 0 for g in v.values())
                    physical = bool(d["defects"]) and all(x.get("physical_correction") for x in d["defects"])
                    rec["accepted"] = not lost and (physical or v["original"]["verdict"] > 0)
            else:
                rec["accepted"] = False
            self.history.append(rec)
            self.log("revision", accepted=rec["accepted"], changed=changed, blocked=rec.get("blocked"), judging=rec.get("judging"))
            if rec["accepted"]:
                scene = cand
            self.save_scene(scene, f"{len(self.history) + 1:03d}-" + ("accepted" if rec["accepted"] else "kept"))
        return self.finish(scene)

    def finish(self, scene):
        out = self.root / "output"
        out.mkdir(exist_ok=True)
        ev = self.evaluate(scene)
        res = blender.run(self.cfg, scene, self.cams, [{"op": "manifest"}, {
            "op": "save", "blend": str(out / "scene.blend"), "glb": str(out / "scene.glb"), "photometric": scene["photometric"]}])
        cv2.imwrite(str(out / "comparison.png"), self.sheet(scene, ev))
        gen = out / "generators"
        shutil.rmtree(gen, ignore_errors=True)
        gen.mkdir()
        for c in scene["components"]:
            shutil.copy(c["generator"], gen / f"{c['id']}.py")
        rep = {"elements": self.report_table(scene, ev), "findings": ev["audit"], "objects": res["ops"][0], "lighting": scene["lighting"],
               "photometric": scene["photometric"], "world": self.cams["world"], "history": self.history, "usage": self.llm.usage,
               "proxies_left": [c["id"] for c in scene["components"] if c.get("proxy")], "minutes": round((time.time() - self.t0) / 60, 1)}
        (out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
        accepted = sum(h["accepted"] for h in self.history)
        for c in scene["components"]:
            if not c.get("proxy") and accepted and any(h["accepted"] and c["id"] in h["changed"] for h in self.history):
                self.lib.add(c, self.root.name, accepted)
        if self.history and self.time_left() > 0:
            try:
                self.lib.add_lessons(ask_until(self.llm, "curator", prompts.OWNER, prompts.CURATE.format(history=json.dumps(self.history)), [],
                                               lambda t: [{k: l[k] for k in ("when", "lesson", "evidence")} for l in parse_json(t)["lessons"]]), self.root.name)
            except BadReply as e:
                self.log("no lessons", why=str(e))
        self.log("done", output=str(out))
        return out


def replace(scene, comp):
    s = copy.deepcopy(scene)
    s["components"] = [copy.deepcopy(comp) if c["id"] == comp["id"] else c for c in s["components"]]
    return s


def shading_score(render, obs, regions, min_px=60):
    """Correlation of log luminance after removing each region's mean, pooled over views."""
    X, Y = [], []
    for r, o, ids in zip(render, obs, regions):
        lr = np.log(r + 1e-4)
        for i in np.unique(ids[ids > 0]):
            m = ids == i
            if m.sum() >= min_px:
                X.append(lr[m] - lr[m].mean())
                Y.append(o[m] - o[m].mean())
    if not X:
        return 0.0
    x, y = np.concatenate(X), np.concatenate(Y)
    return float((x * y).sum() / (np.sqrt((x ** 2).sum() * (y ** 2).sum()) + 1e-9))
