"""Host side of the Blender worker: static checks on generated code, then a subprocess."""
from __future__ import annotations
import ast, json, os, pathlib, subprocess, sys, tempfile

WORKER = pathlib.Path(__file__).with_name("worker.py")
ALLOWED = {"bpy", "bmesh", "mathutils", "math", "random", "numpy", "itertools", "functools", "collections", "colorsys"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr",
                "setattr", "delattr", "input", "breakpoint"}
BANNED_PATHS = ("bpy.app", "bpy.utils", "bpy.ops.wm", "bpy.ops.script", "bpy.ops.image", "bpy.ops.text",
                "bpy.ops.export", "bpy.ops.import", "bpy.ops.render", "bpy.ops.preferences", "bpy.ops.extensions",
                "bpy.data.libraries", "bpy.data.images", "bpy.data.texts", "bpy.context.preferences")
BANNED_ATTRS = {"tofile", "fromfile", "save", "savez", "savez_compressed", "savetxt", "load", "loadtxt", "genfromtxt",
                "memmap", "open_memmap", "ctypeslib", "f2py", "distutils", "testing", "driver_add"}


class BlenderError(RuntimeError):
    pass


def check_source(src: str) -> list[str]:
    """Reject generators that reach for files, processes or the network.

    This is a guard against accidents, not a security boundary: run untrusted models
    or footage inside a container without network access.
    """
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [f"syntax error at line {e.lineno}: {e.msg}"]
    bad = []
    for n in ast.walk(tree):
        mods = [a.name for a in n.names] if isinstance(n, ast.Import) else \
            [n.module or ""] if isinstance(n, ast.ImportFrom) else []
        bad += [f"import of {m!r} is not allowed" for m in mods if m.split(".")[0] not in ALLOWED]
        if mods:
            dotted = [m + ("." + a.name if isinstance(n, ast.ImportFrom) else "") for m in mods for a in n.names]
            bad += [f"import of {d!r} is not allowed" for d in dotted
                    if d.startswith(BANNED_PATHS) or d.split(".")[-1] in BANNED_ATTRS]
        if isinstance(n, ast.Name) and n.id in BANNED_NAMES:
            bad.append(f"use of {n.id!r} is not allowed")
        if isinstance(n, ast.Attribute):
            if n.attr.startswith("__") or n.attr in BANNED_ATTRS:
                bad.append(f"use of attribute {n.attr!r} is not allowed")
            if ast.unparse(n).startswith(BANNED_PATHS):
                bad.append(f"use of {ast.unparse(n)!r} is not allowed")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "build" for n in tree.body):
        bad.append("no top-level build(ctx, params) function")
    return sorted(set(bad))


def run(cfg, scene, cams, ops):
    """Build `scene` in a fresh Blender process and run `ops`. Returns the result dict."""
    for c in scene["components"]:
        bad = check_source(pathlib.Path(c["generator"]).read_text())
        if bad:
            raise BlenderError(f"{c['id']}: " + "; ".join(bad))
    with tempfile.TemporaryDirectory() as tmp:
        job, result = pathlib.Path(tmp, "job.json"), pathlib.Path(tmp, "result.json")
        job.write_text(json.dumps({"scene": scene, "cameras": cams, "ops": ops, "result": str(result)}))
        cmd = [cfg.blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(WORKER), "--", str(job)] \
            if cfg.blender else [sys.executable, str(WORKER), str(job)]
        env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("KEY", "TOKEN", "SECRET", "PASSWORD"))}
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=cfg.worker_timeout, env=env, cwd=tmp)
        except subprocess.TimeoutExpired:
            raise BlenderError(f"Blender took longer than {cfg.worker_timeout}s")
        if not result.exists():
            raise BlenderError(f"Blender failed (exit {p.returncode}):\n{(p.stderr or p.stdout)[-2500:]}")
        return json.loads(result.read_text())
