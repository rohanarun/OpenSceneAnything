"""Reusable generators and conditional lessons, shared between runs."""
from __future__ import annotations
import json, pathlib, re, shutil


class Library:
    def __init__(self, path):
        self.path = pathlib.Path(path)
        (self.path / "generators").mkdir(parents=True, exist_ok=True)
        self.lessons_file = self.path / "lessons.json"

    def generators(self):
        return [json.loads(p.read_text()) for p in sorted((self.path / "generators").glob("*/*.json"))]

    def find(self, family, limit=2):
        """Most recent generators for a family, with source."""
        hits = [g for g in self.generators() if g["family"] == family][-limit:]
        for g in hits:
            g["source"] = (self.path / "generators" / g["family"] / (g["name"] + ".py")).read_text()
        return hits

    def add(self, comp, run, accepted_in):
        """Only accepted, inspected components belong here; the caller guarantees both."""
        fam = re.sub(r"[^\w-]+", "_", comp.get("family") or "misc")
        d = self.path / "generators" / fam
        d.mkdir(exist_ok=True)
        name = f"{re.sub(r'[^A-Za-z0-9_-]+', '_', run)}__{comp['id']}"
        shutil.copy(comp["generator"], d / (name + ".py"))
        (d / (name + ".json")).write_text(json.dumps({"name": name, "family": fam, "run": run, "accepted_in": accepted_in,
                                                      "brief": comp.get("brief", ""), "params": comp.get("params", {})}, indent=1))

    def lessons(self):
        return json.loads(self.lessons_file.read_text()) if self.lessons_file.exists() else []

    def add_lessons(self, new, run):
        cur = self.lessons()
        for l in new:
            cur.append({"id": len(cur), "run": run, **{k: str(l[k]) for k in ("when", "lesson", "evidence")}})
        self.lessons_file.write_text(json.dumps(cur, indent=1))
