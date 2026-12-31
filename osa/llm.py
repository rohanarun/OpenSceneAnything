"""Model backends. All expose ask(role, system, prompt, images) -> text.

anthropic  Claude via the Anthropic API (ANTHROPIC_API_KEY)
openai     any OpenAI-compatible server, including local vLLM / Ollama / llama.cpp
files      writes each request to <run>/agent/NNNN-role/ and waits for response.md,
           so a person or an external coding agent can play any role
"""
from __future__ import annotations
import base64, itertools, json, os, pathlib, re, threading, time
import cv2


class Backend:
    def __init__(self, cfg, root):
        self.cfg, self.root = cfg, pathlib.Path(root)
        self.log = self.root / "agent"
        self.log.mkdir(parents=True, exist_ok=True)
        done = [int(p.name.split("-")[0]) for p in self.log.iterdir() if p.name[:4].isdigit()]
        self._n, self._lock = itertools.count(max(done, default=-1) + 1), threading.Lock()
        self.usage = {}

    def model(self, role):
        return {"author": self.cfg.author_model, "judge": self.cfg.judge_model}.get(role, self.cfg.owner_model)

    def ask(self, role, system, prompt, images=()):
        with self._lock:
            d = self.log / f"{next(self._n):04d}-{role}"
        d.mkdir()
        (d / "prompt.md").write_text(f"<!-- system -->\n{system}\n\n<!-- user -->\n{prompt}\n")
        paths = []
        for i, im in enumerate(images):
            paths.append(d / f"image{i}.png")
            cv2.imwrite(str(paths[-1]), im)
        text = self.call(role, system, prompt, paths, d)
        (d / "response.md").write_text(text)
        return text

    def count(self, role, i, o):
        with self._lock:
            u = self.usage.setdefault(role, {"calls": 0, "input_tokens": 0, "output_tokens": 0})
            u["calls"] += 1
            u["input_tokens"] += i or 0
            u["output_tokens"] += o or 0


def b64(p):
    return base64.standard_b64encode(pathlib.Path(p).read_bytes()).decode()


class Anthropic(Backend):
    def __init__(self, *a):
        super().__init__(*a)
        import anthropic
        self.client = anthropic.Anthropic(max_retries=5, **({"base_url": self.cfg.base_url} if self.cfg.base_url else {}))

    def call(self, role, system, prompt, paths, d):
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(p)}} for p in paths]
        with self.client.messages.stream(model=self.model(role), max_tokens=self.cfg.max_tokens, system=system,
                                         messages=[{"role": "user", "content": content + [{"type": "text", "text": prompt}]}]) as s:
            m = s.get_final_message()
        self.count(role, m.usage.input_tokens, m.usage.output_tokens)
        return "".join(b.text for b in m.content if b.type == "text")


class OpenAICompatible(Backend):
    def __init__(self, *a):
        super().__init__(*a)
        import openai
        self.client = openai.OpenAI(max_retries=5, base_url=self.cfg.base_url or None,
                                    api_key=os.environ.get("OPENAI_API_KEY", "none"))

    def call(self, role, system, prompt, paths, d):
        content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64(p)}} for p in paths]
        r = self.client.chat.completions.create(model=self.model(role), max_tokens=self.cfg.max_tokens, messages=[
            {"role": "system", "content": system}, {"role": "user", "content": content + [{"type": "text", "text": prompt}]}])
        if r.usage:
            self.count(role, r.usage.prompt_tokens, r.usage.completion_tokens)
        return r.choices[0].message.content or ""


class Files(Backend):
    def call(self, role, system, prompt, paths, d):
        print(f"[files] waiting for {d / 'response.md'}", flush=True)
        while not (d / "response.md").exists():
            time.sleep(0.5)
        time.sleep(0.2)
        self.count(role, 0, 0)
        return (d / "response.md").read_text()


def backend(cfg, root):
    try:
        return {"anthropic": Anthropic, "openai": OpenAICompatible, "files": Files}[cfg.provider](cfg, root)
    except KeyError:
        raise SystemExit(f"Unknown provider {cfg.provider!r}; use anthropic, openai or files.")


# ------------------------------------------------------------------ parsing

class BadReply(ValueError):
    pass


def block(text, lang):
    found = re.findall(rf"^```{lang}[^\n]*\n(.*?)^```", text, re.S | re.M)
    return found[-1] if found else None


def parse_json(text):
    raw = block(text, "json")
    if raw is None:
        a, b = text.find("{"), text.rfind("}")
        raw = text[a:b + 1] if a >= 0 else ""
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        raise BadReply(f"the reply had no valid JSON block ({e})")


def ask_until(llm, role, system, prompt, images, parse, tries=3):
    """Ask, parse, and on failure ask again with the reason."""
    note = ""
    for _ in range(tries):
        text = llm.ask(role, system, prompt + note, images)
        try:
            return parse(text)
        except (BadReply, KeyError, TypeError, ValueError) as e:
            why = f"missing or bad field {e}" if isinstance(e, KeyError) else str(e)
            note = f"\n\nYour previous reply could not be used: {why}. Reply again in full, in the required format."
    raise BadReply(f"{role} gave no usable reply after {tries} tries: {why}")
