import json, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import cv2
import numpy as np
import pytest
from osa import llm, segment
from osa.config import Config


def test_anthropic_streaming(tmp_path, monkeypatch):
    got = {}
    events = [("message_start", {"message": {"id": "m", "type": "message", "role": "assistant", "content": [], "model": "x", "stop_reason": None,
                                             "stop_sequence": None, "usage": {"input_tokens": 7, "output_tokens": 0}}}),
              ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
              ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": '{"a": 1}'}}),
              ("content_block_stop", {"index": 0}),
              ("message_delta", {"delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 5}}),
              ("message_stop", {})]

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            got.update(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for k, v in events:
                self.wfile.write(f"event: {k}\ndata: {json.dumps({'type': k, **v})}\n\n".encode())

        def log_message(self, *a):
            pass
    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    b = llm.backend(Config(base_url=f"http://127.0.0.1:{s.server_port}", author_model="m-author"), tmp_path)
    assert llm.parse_json(b.ask("author", "sys", "hello", [np.zeros((4, 4, 3), np.uint8)])) == {"a": 1}
    assert got["model"] == "m-author" and got["messages"][0]["content"][0]["type"] == "image"
    assert b.usage["author"] == {"calls": 1, "input_tokens": 7, "output_tokens": 5}


def test_mask_writer_attaches_parts(tmp_path):
    big, small, away = (np.zeros((40, 40), bool) for _ in range(3))
    big[5:35, 5:35], small[10:15, 10:15], away[0:3, 0:3] = True, True, True
    segment.write(tmp_path, [{"text": "building"}, {"text": "glass window", "family": "window", "part_of": "building"}],
                  {("building", 0): {"a.png": big}, ("glass window", 1): {"a.png": small}, ("glass window", 2): {"a.png": away}})
    inst = {i["id"]: i for i in json.loads((tmp_path / "instances.json").read_text())}
    assert inst["glass_window_1"]["parent"] == "building_1" and "parent" not in inst["glass_window_2"]
    assert (cv2.imread(str(tmp_path / "masks/building_1/a.png"), 0) > 0).sum() == 900


def test_unknown_config_key():
    with pytest.raises(SystemExit):
        Config.load(nope=1)
