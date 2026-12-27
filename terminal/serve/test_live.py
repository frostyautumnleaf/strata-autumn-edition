"""serve/live.py with an engine that is played: who may ask, what reaches the engine, and what comes back.  The engine's
own side is checked against a real model by tools/live_weights_check.py.

    python -m unittest serve.test_live -v
"""
import base64
import json
import struct
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import live as live_weights  # noqa: E402
from serve.server import Service, make_handler  # noqa: E402

KEY = "a-key"
ROW = struct.pack("<3f", 1.0, -2.0, 0.5)


class Words:
    """A tokenizer whose tokens are characters."""
    eos_ids = (0,)

    def encode(self, text, parse_special=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class Played:
    max_context = 4096
    model_path = "/models/a.gguf"

    def __init__(self):
        self.asked, self.read, self.up, self.trace = [], [], True, True

    def alive(self):
        return self.up

    def live(self, what, text):
        self.asked.append((what, json.loads(text)))
        if what == "about":
            return 200, {"version": 1, "cannot": {"hold": "one program", **({} if self.trace else {"trace": "a vector of its own"})}}
        if what == "rows":
            return 200, {"rows": base64.b64encode(ROW).decode()}
        if what == "write":
            return 409, {"error": "not now"}
        if what == "seen":
            word = {"id": 65, "p": 0.5, "logit": 1.0}
            return 200, {"output": "output.weight", "answer": {"words": [dict(word)]},
                         "layers": [{"layer": n, "size": 1.0, "words": [dict(word)], "follow": [{**word, "id": 66, "rank": 2}], "experts": [[3, 1]]} for n in (0, 1)]}
        return 200, {"did": what}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.read.append((list(ids), max_new, sampling))
        yield 65


class Live(unittest.TestCase):
    def setUp(self):
        self.engine = Played()
        self.svc = Service(self.engine, Words(), None, model_name="a")
        self.svc.live_weights = live_weights.Live(self.svc, KEY, {"strata_checkpoint": False})
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.svc))
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)

    def ask(self, path, body=None, key=KEY, **headers):
        r = urllib.request.Request(f"http://127.0.0.1:{self.http.server_address[1]}{path}", None if body is None else json.dumps(body).encode(),
                                   {"Content-Type": "application/json", **({"x-live-key": key} if key else {}), **headers})
        try:
            with urllib.request.urlopen(r, timeout=20) as a:
                raw = a.read()
                return a.status, json.loads(raw) if "json" in a.headers["Content-Type"] else raw
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_a_model_the_engine_cannot_look_into_is_refused_at_once(self):
        for name, word in (("hy4_engine", "Qwen"), ("gemma_engine", "Qwen"), ("split_engine", "one card")):
            with self.subTest(name), mock.patch.object(self.engine, name, True, create=True):
                status, told = self.ask("/live")
                self.assertEqual(status, 501)
                self.assertIn(word, told["error"])
        self.assertEqual(self.engine.asked, [], "nothing reaches an engine that would not answer")

    def test_without_a_key_at_the_start_there_is_no_live(self):
        svc, engine, ask = self.svc, self.engine, self.ask
        svc.live_weights = None
        self.assertEqual(ask("/live")[0], 404)
        self.assertEqual(ask("/live/undo", {})[0], 404)
        self.assertEqual(engine.asked, [])

    def test_only_who_has_the_key_and_is_no_web_page(self):
        engine, ask = self.engine, self.ask
        for key in (None, "", "another", KEY + "x"):
            self.assertEqual(ask("/live", key=key)[0], 401)
            self.assertEqual(ask("/live/undo", {}, key=key)[0], 401)
        for headers in ({"Origin": "http://127.0.0.1"}, {"Sec-Fetch-Site": "same-origin"}):
            self.assertEqual(ask("/live", **headers)[0], 403)
            self.assertEqual(ask("/live/undo", {}, **headers)[0], 403)
        self.assertEqual(engine.asked, [])

    def test_what_is_asked_reaches_the_engine(self):
        engine, ask = self.engine, self.ask
        status, about = ask("/live")
        self.assertEqual(status, 200)
        self.assertEqual(about["file"], "/models/a.gguf")
        self.assertEqual(ask("/live/tensors"), (200, {"did": "tensors"}))
        self.assertEqual(ask("/live/change", {"name": "é\n", "op": "set"}), (200, {"did": "change"}))
        self.assertEqual(engine.asked[-1], ("change", {"name": "é\n", "op": "set"}))
        self.assertEqual(ask("/live/rows", {"name": "x"}), (200, ROW))
        self.assertEqual(ask("/live/write", {"name": "x"}), (409, {"error": "not now"}))
        self.assertEqual(ask("/live/hold", {"layer": 1}), (501, {"error": "one program"}))
        self.assertEqual(ask("/live/held"), (200, {"armed": False, "held": False, "layer": 0}))

    def test_what_is_not_there(self):
        engine, ask = self.engine, self.ask
        self.assertEqual(ask("/live/melt", {})[0], 404)
        self.assertEqual(ask("/live/undo")[0], 404)   # a change is asked with POST only
        self.assertEqual(ask("/live/change", [1])[0], 400)
        self.assertEqual(engine.asked, [])

    def test_it_waits_for_the_answer_under_way(self):
        svc, engine, ask = self.svc, self.engine, self.ask
        with mock.patch.object(live_weights, "WAIT_S", 0.05), svc.fifo:
            self.assertEqual(ask("/live/undo", {})[0], 409)
        self.assertEqual(engine.asked, [])
        self.assertEqual(ask("/live/undo", {})[0], 200)
        engine.up = False
        self.assertEqual(ask("/live/undo", {})[0], 503)

    def test_a_trace_reads_the_text_for_one_word(self):
        engine, ask = self.engine, self.ask
        status, t = ask("/live/trace", {"prompt": "abc", "words": 3, "follow": ["B"], "states": True})
        self.assertEqual(status, 200)
        ids, max_new, sampling = engine.read[-1]
        self.assertEqual(ids, [97, 98, 99])
        self.assertEqual(max_new, 1)
        self.assertEqual(sampling["temperature"], 0)
        self.assertIs(sampling["strata_checkpoint"], False)
        self.assertEqual(engine.asked[-1], ("seen", {"words": 3, "follow": [66], "states": True, "layers": True}))
        self.assertEqual([what for what, _ in engine.asked], ["about", "fresh", "seen"])
        self.assertEqual(t["tokens"], 3)
        self.assertEqual(t["answer"], {"words": [{"id": 65, "p": 0.5, "logit": 1.0, "text": "A"}]})
        self.assertEqual([x["follow"][0]["text"] for x in t["layers"]], ["B", "B"])
        self.assertEqual(ask("/live/trace", {"tokens": [97, True]})[0], 400)
        self.assertEqual(ask("/live/trace", {"prompt": ""})[0], 400)
        self.assertEqual(ask("/live/trace", {})[0], 400)
        engine.trace = False
        self.assertEqual(ask("/live/trace", {"prompt": "abc"}), (501, {"error": "a vector of its own"}))
        self.assertEqual(len(engine.read), 1)


if __name__ == "__main__":
    unittest.main()
