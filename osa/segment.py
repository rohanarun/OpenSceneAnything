"""Instance masks. `sam3` needs torch, transformers and the gated facebook/sam3 weights."""
from __future__ import annotations
import json, pathlib, re, shutil
import cv2
import numpy as np


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def import_masks(src, root):
    """Use masks made elsewhere: a folder with instances.json and masks/<id>/<frame>.png."""
    src, root = pathlib.Path(src), pathlib.Path(root)
    shutil.copy(src / "instances.json", root / "instances.json")
    shutil.copytree(src / "masks", root / "masks", dirs_exist_ok=True)


def static_masks(src, root, frames):
    """COLMAP feature masks that black out moving instances, or None if nothing moves."""
    src, out = pathlib.Path(src), pathlib.Path(root) / "camera_masks"
    moving = [i["id"] for i in json.loads((src / "instances.json").read_text()) if i.get("moving")]
    if not moving:
        return None
    out.mkdir(exist_ok=True)
    for f in frames:
        h, w = cv2.imread(str(pathlib.Path(root) / "raw" / f["name"])).shape[:2]
        keep = np.full((h, w), 255, np.uint8)
        for i in moving:
            m = cv2.imread(str(src / "masks" / i / f["name"]), 0)
            if m is not None:
                keep[cv2.dilate(cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST), np.ones((7, 7))) > 127] = 0
        cv2.imwrite(str(out / (f["name"] + ".png")), keep)
    return out


def sam3(root, cams, prompts, model_id="facebook/sam3", min_share=0.0003):
    import torch
    from transformers import Sam3VideoModel, Sam3VideoProcessor
    root = pathlib.Path(root)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    model = Sam3VideoModel.from_pretrained(model_id, dtype=dtype).to(dev).eval()
    proc = Sam3VideoProcessor.from_pretrained(model_id)
    names = [v["name"] for v in cams["views"]]
    video = np.stack([cv2.imread(str(root / "frames" / n))[..., ::-1] for n in names])
    sess = proc.init_video_session(video=video, inference_device=dev, processing_device="cpu",
                                   video_storage_device="cpu", dtype=dtype)
    texts = [p["text"] for p in prompts]
    proc.add_text_prompt(sess, texts)
    area, tracks = video.shape[1] * video.shape[2], {}
    with torch.inference_mode():
        for out in model.propagate_in_video_iterator(sess):
            r = proc.postprocess_outputs(sess, out)
            owner = {int(i): t for t, ids in r["prompt_to_obj_ids"].items() for i in ids}
            for oid, m in zip(r["object_ids"].tolist(), r["masks"].cpu().numpy()):
                if m.sum() >= min_share * area:
                    tracks.setdefault((owner[oid], oid), {})[names[out.frame_idx]] = m
    write(root, prompts, tracks)


def write(root, prompts, tracks):
    """tracks: {(prompt text, object id): {frame name: bool mask}}. Parts are attached to
    the parent instance that contains most of their pixels."""
    root = pathlib.Path(root)
    spec, count, inst = {p["text"]: p for p in prompts}, {}, []
    ids = {}
    for key in sorted(tracks, key=lambda k: (k[0], k[1])):
        s = slug(key[0])
        count[s] = count.get(s, 0) + 1
        ids[key] = f"{s}_{count[s]}"
    for key, fr in tracks.items():
        p = spec[key[0]]
        rec = {"id": ids[key], "label": key[0], "family": p.get("family", slug(key[0])), "moving": bool(p.get("moving"))}
        if p.get("part_of"):
            score = {}
            for k2, fr2 in tracks.items():
                if k2[0] == p["part_of"]:
                    score[k2] = sum((m & fr2[f]).sum() for f, m in fr.items() if f in fr2)
            if score and max(score.values()) > 0.5 * sum(m.sum() for m in fr.values()):
                rec["parent"] = ids[max(score, key=score.get)]
        inst.append(rec)
        d = root / "masks" / ids[key]
        d.mkdir(parents=True, exist_ok=True)
        for f, m in fr.items():
            cv2.imwrite(str(d / f), m.astype(np.uint8) * 255)
    (root / "instances.json").write_text(json.dumps(inst, indent=1))
