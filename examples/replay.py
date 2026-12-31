"""Run the whole pipeline on the bundled clip without an API key.

A local OpenAI-compatible server answers with recorded owner/author replies, so cameras,
measurement, Blender, audits, lighting, judging and export all run for real.

    python examples/replay.py out_folder
"""
import json, pathlib, re, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
VILLAGE = HERE / "village"


def answer(system, prompt, state, judge="1"):
    read = lambda n: (VILLAGE / "answers" / f"{n}.md").read_text()
    if system.startswith("You compare renders"):
        return json.dumps({"choice": judge})
    if "Set the metric scale" in prompt:
        return read("world")
    if "Plan the reconstruction" in prompt:
        return read("plan")
    if "Declare the next revision" in prompt:
        state["reviews"] = state.get("reviews", 0) + 1
        return read("revise") if state["reviews"] == 1 else '{"defects": []}'
    if "run has finished" in prompt:
        return read("curate")
    comp = re.search(r"^Component: (\w+)", prompt, re.M).group(1)
    if "Last render:" in prompt:
        return '{"accept": true}'
    return read(comp if "plain box proxy" in prompt else comp + ".rev")


def serve(judge="1"):
    state, lock = {}, threading.Lock()

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            system, user = (m["content"] for m in req["messages"])
            with lock:
                text = answer(system, user[-1]["text"], state, judge)
            body = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": req["model"],
                               "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
                               "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{s.server_port}/v1"


def main(out, **over):
    from osa.config import Config
    from osa.pipeline import Run
    cfg = dict(provider="openai", base_url=serve(), judge="metric", judge_views=16, render_width=384, samples=12, fit_width=200,
               agent_views=4, author_rounds=2, max_revisions=2, parallel_authors=2)
    run = Run(out, Config.load(**{**cfg, **over}), pathlib.Path(out) / "library")
    run.observe(VILLAGE / "clip.mp4", masks=VILLAGE)
    return run, run.reconstruct()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "run-village")
