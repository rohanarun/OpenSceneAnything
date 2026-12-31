"""Run configuration. Values marked [paper] are the defaults published in
arXiv:2611.25340; values marked [ours] are not specified there."""
from __future__ import annotations
import dataclasses, json, pathlib


@dataclasses.dataclass
class LOD:
    n1: int = 2            # [paper] min frames with a mask
    alpha1: float = 0.001  # [paper] min median frame share for a fitted instance
    alpha0: float = 0.01   # [paper] frame share needed in n2 frames
    n2: int = 3            # [paper]
    w0: float = 15.0       # [paper] median part width, px
    tau: float = 0.6       # [paper] silhouette IoU needed before adding parts
    alpha2: float = 0.01   # [ours] min median frame share for part-by-part
    m0: int = 8            # [ours] min pooled part-mask count


@dataclasses.dataclass
class Config:
    # video and cameras
    fps: float = 0.0                 # 0 = sample max_frames uniformly
    max_frames: int = 128            # [paper]
    width: int = 960                 # working width, px
    min_parallax_px: float = 30.0    # [paper] below this the focal length is held fixed
    # agents
    provider: str = "anthropic"      # anthropic | openai | files
    base_url: str = ""               # OpenAI-compatible server, e.g. vLLM
    owner_model: str = "claude-opus-5-6"
    author_model: str = "claude-opus-5-6"
    judge_model: str = "claude-opus-5-6"
    max_tokens: int = 32000
    agent_views: int = 6             # reference frames shown to owner and authors
    parallel_authors: int = 4
    author_rounds: int = 3           # build/render/revise rounds per component
    budget_minutes: float = 240.0
    max_revisions: int = 12
    # rendering
    blender: str = ""                # path to a Blender binary; empty = use the bpy module
    render_width: int = 640
    samples: int = 32
    fit_width: int = 240             # width for silhouettes and lighting fits
    worker_timeout: int = 1800
    # acceptance
    judge: str = "agent"             # agent | metric
    alpha: float = 0.05              # [paper]
    judge_views: int = 30            # [paper] 30-40 pairs per view group
    novel_views: int = 8
    batch: int = 4                   # [paper]
    min_pairs: int = 8               # [paper]
    stop_prob: float = 0.95          # [paper]
    motion_drop: float = 0.005       # [paper]
    seed: int = 0
    lod: LOD = dataclasses.field(default_factory=LOD)

    @classmethod
    def load(cls, path=None, **over):
        d = json.loads(pathlib.Path(path).read_text()) if path else {}
        d.update({k: v for k, v in over.items() if v is not None})
        lod = d.pop("lod", {})
        known = {f.name for f in dataclasses.fields(cls)}
        bad = set(d) - known
        if bad:
            raise SystemExit(f"Unknown config keys: {', '.join(sorted(bad))}")
        return cls(**d, lod=lod if isinstance(lod, LOD) else LOD(**lod))
