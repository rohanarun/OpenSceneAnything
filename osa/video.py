"""Frame extraction with original timestamps, and shot-cut detection."""
from __future__ import annotations
import json, pathlib
import cv2
import numpy as np


def _hist(img):
    hsv = cv2.cvtColor(cv2.resize(img, (160, 90)), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [16, 8, 8], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(h, None, 1, 0, cv2.NORM_L1)


def longest_shot(hists, thresh=0.6):
    """Return (start, end) of the longest run without a hard cut."""
    cuts = [0]
    for i in range(1, len(hists)):
        if cv2.compareHist(hists[i - 1], hists[i], cv2.HISTCMP_BHATTACHARYYA) > thresh:
            cuts.append(i)
    cuts.append(len(hists))
    return max(zip(cuts, cuts[1:]), key=lambda s: s[1] - s[0]), len(cuts) - 2


def extract(video, out: pathlib.Path, max_frames=128, fps=0.0, width=960):
    out = pathlib.Path(out)
    (out / "raw").mkdir(parents=True, exist_ok=True)

    def scan():
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise SystemExit(f"Cannot open video: {video}")
        rate = cap.get(cv2.CAP_PROP_FPS) or 30.0
        i = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0      # timestamp of the frame just read
            yield i, (t if t > 0 or i == 0 else i / rate), img
            i += 1
        cap.release()

    times, hists = [], []
    for _, t, img in scan():
        times.append(t)
        hists.append(_hist(img))
    if len(times) < 3:
        raise SystemExit("The video has fewer than 3 readable frames.")
    (a, b), ncuts = longest_shot(hists)
    if ncuts:
        print(f"[video] {ncuts} cut(s) found; using the longest shot, frames {a}-{b - 1}")
    n = min(max_frames, b - a)
    if fps:
        n = min(n, max(3, int((times[b - 1] - times[a]) * fps) + 1))
    keep = set(np.linspace(a, b - 1, n).round().astype(int).tolist())
    frames = []
    for i, t, img in scan():
        if i not in keep:
            continue
        if img.shape[1] > width:
            h = int(round(img.shape[0] * width / img.shape[1] / 2)) * 2
            img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
        name = f"{len(frames):05d}.png"
        cv2.imwrite(str(out / "raw" / name), img)
        frames.append({"name": name, "t": round(t - times[a], 6), "source_index": i})
    (out / "frames.json").write_text(json.dumps(frames, indent=1))
    return frames
