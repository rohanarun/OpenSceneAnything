from __future__ import annotations
import argparse
from .config import Config


def main(argv=None):
    p = argparse.ArgumentParser(prog="osa", description="Turn one video into an editable Blender scene.")
    p.add_argument("video")
    p.add_argument("-o", "--out", default="run", help="run folder; rerun the same command to resume")
    p.add_argument("--config", help="JSON file with any field of osa/config.py")
    p.add_argument("--provider", choices=["anthropic", "openai", "files"])
    p.add_argument("--base-url", dest="base_url", help="OpenAI-compatible server, e.g. http://localhost:8000/v1")
    p.add_argument("--model", help="use one model for every role")
    p.add_argument("--owner-model", dest="owner_model")
    p.add_argument("--author-model", dest="author_model")
    p.add_argument("--judge-model", dest="judge_model")
    p.add_argument("--judge", choices=["agent", "metric"])
    p.add_argument("--budget-minutes", dest="budget_minutes", type=float)
    p.add_argument("--max-revisions", dest="max_revisions", type=int)
    p.add_argument("--max-frames", dest="max_frames", type=int)
    p.add_argument("--blender", help="Blender binary; omit to use the bpy module")
    p.add_argument("--library", default="library", help="folder of reusable generators and lessons")
    p.add_argument("--focal", type=float, help="known focal length in px at the working width")
    p.add_argument("--colmap-model", help="cameras solved elsewhere, as a COLMAP model folder")
    p.add_argument("--masks", help="folder with instances.json and masks/, instead of running SAM 3")
    p.add_argument("--camera-masks", help="folder of <frame>.png.png masks (black = ignore) for moving things")
    a = vars(p.parse_args(argv))
    model = a.pop("model")
    if model:
        for r in ("owner_model", "author_model", "judge_model"):
            a[r] = a[r] or model
    local = {k: a.pop(k) for k in ("video", "out", "config", "library", "focal", "colmap_model", "masks", "camera_masks")}
    from .pipeline import Run
    run = Run(local["out"], Config.load(local["config"], **a), local["library"])
    run.observe(local["video"], local["focal"], local["colmap_model"], local["masks"], local["camera_masks"])
    print(run.reconstruct())


if __name__ == "__main__":
    main()
