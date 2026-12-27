"""serve/live.py: looking into the model while it runs, and changing it (docs/LIVE_WEIGHTS.md): the HTTP side of the engine's
LIVE commands.

There is no /live unless this server was started with LIVE_WEIGHTS_KEY in its environment.  Every request carries that key
in the header `x-live-key`, and none may come from a web page.  Autumn Engine has the same routes (its README, "Live weights"),
so a program that speaks to one speaks to the other.

A request waits until the answer under way is done, and no new answer begins before it is.  After a change the engine drops
every conversation it kept, for it was computed with the weights as they were."""
from __future__ import annotations

import base64
import hmac
import json
import threading

WAIT_S = 60.0
JSON = "application/json; charset=utf-8"
LOOKS = {"": "about", "/tensors": "tensors", "/changes": "changes"}
POSTS = {"/look": "look", "/search": "search", "/check": "check", "/write": "write", "/change": "change", "/restore": "restore",
         "/undo": "undo", "/project": "project", "/remake": "remake", "/aside": "aside", "/direction": "direction"}


# engines of their own (serve/hy4_kind.py and the like), which know no LIVE command and would leave it unanswered
OTHERS = ("hy4_engine", "inkling_engine", "ling32_engine", "gemma_engine")


class Refused(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def about_live(path: str) -> bool:
    return path == "/live" or path.startswith("/live/")


class Live:
    def __init__(self, svc, key: str, once: dict | None = None):
        self.svc, self.key = svc, key
        self.once = once or {}                             # the sampling key of a request that is not kept as a conversation

    def answer(self, method: str, path: str, headers, body: bytes) -> tuple[int, str, bytes]:
        """-> the HTTP status, the content type and the body."""
        try:
            return self._answer(method, path[len("/live"):], headers, body)
        except Refused as e:
            return e.status, JSON, json.dumps({"error": str(e)}).encode()

    def _answer(self, method, what, headers, body):
        # a browser says where a page comes from; no page has business here, whatever key it knows
        if headers.get("Origin") is not None or headers.get("Sec-Fetch-Site") is not None:
            raise Refused(403, "this is not for web pages")
        if not hmac.compare_digest((headers.get("x-live-key") or "").encode(), self.key.encode()):
            raise Refused(401, "the key for /live is missing or wrong")
        if method == "GET":
            if what in LOOKS:
                out = self._ask(LOOKS[what], {})
                if what == "":
                    out["file"] = str(getattr(self.svc.engine, "model_path", ""))
                return self._json(out)
            if what == "/held":
                return self._json({"armed": False, "held": False, "layer": 0})
            raise Refused(404, f"there is no GET /live{what}")
        try:
            asked = json.loads(body or b"{}")
        except ValueError as e:
            raise Refused(400, f"the body is not a JSON object: {e}") from None
        if not isinstance(asked, dict):
            raise Refused(400, "the body is not a JSON object")
        if what == "/rows":
            return 200, "application/octet-stream", base64.b64decode(self._ask("rows", asked)["rows"])
        if what == "/trace":
            return self._json(self._trace(asked))
        if what in ("/hold", "/release", "/state"):
            raise Refused(501, self._ask("about", {})["cannot"]["hold"])
        if what not in POSTS:
            raise Refused(404, f"there is no POST /live{what}")
        return self._json(self._ask(POSTS[what], asked))

    @staticmethod
    def _json(out) -> tuple[int, str, bytes]:
        return 200, JSON, json.dumps(out).encode()

    def _between(self, f):
        """f() with the engine to itself: no answer is under way, and none begins."""
        svc = self.svc
        if any(getattr(svc.engine, name, False) is True for name in OTHERS):
            raise Refused(501, "live weights work with the Qwen models only: this model runs in an engine of its own, which has no way into its weights")
        if not hasattr(svc.engine, "live") or getattr(svc.engine, "split_engine", False) is True:
            raise Refused(501, "live weights work with a model on one card only: this one is spread over several")
        if not svc.fifo.acquire(timeout=WAIT_S):
            raise Refused(409, "the model is still answering: try again when it is done, or stop the answer")
        try:
            if not svc.loaded():
                raise Refused(503, "the model is not loaded")
            return f()
        finally:
            svc.fifo.release()

    def _ask(self, what: str, asked: dict) -> dict:
        return self._between(lambda: self._engine(what, asked))

    def _engine(self, what: str, asked: dict) -> dict:
        try:
            status, out = self.svc.engine.live(what, json.dumps(asked))
        except ValueError as e:                            # a slot is still decoding: it holds the engine's lines
            raise Refused(409, str(e)) from None
        except RuntimeError as e:                          # it ended (EngineDied)
            raise Refused(503, str(e)) from None
        if status != 200:
            raise Refused(status, out.get("error", "the engine refused"))
        return out

    # ---- a text read once, and after each layer what the model would say if it ended there
    def _tokens(self, asked: dict) -> list[int]:
        svc = self.svc
        if isinstance(asked.get("tokens"), list):
            ids = asked["tokens"]
            if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in ids):
                raise Refused(400, "tokens is a list of token ids")
        elif isinstance(asked.get("messages"), list):
            try:
                thinks = asked.get("enable_thinking")
                ids = svc.encode_prompt(asked["messages"], None, {} if thinks is None else {"enable_thinking": thinks is True}, store=False)
            except (ValueError, KeyError, TypeError) as e:
                raise Refused(400, f"the messages cannot be read: {e}") from None
        elif isinstance(asked.get("prompt"), str):
            ids = svc.tok.encode(asked["prompt"], parse_special=True)
        else:
            raise Refused(400, "a trace needs a prompt, messages or tokens")
        if not ids:
            raise Refused(400, "the text is empty")
        return [int(i) for i in ids]

    def _trace(self, asked: dict) -> dict:
        svc = self.svc
        ids = self._tokens(asked)
        follow = []
        for word in asked.get("follow") or []:
            if isinstance(word, str):
                one = svc.tok.encode(word, parse_special=False)
                if not one:
                    raise Refused(400, "a word to follow is empty")
                word = one[0]
            if isinstance(word, bool) or not isinstance(word, int):
                raise Refused(400, "the words to follow are texts or token ids")
            follow.append(word)

        def read():
            about = self._engine("about", {})
            if "trace" in about["cannot"]:
                raise Refused(501, about["cannot"]["trace"])
            self._engine("fresh", {})                      # from its start: going on from a kept text changes the last digits
            try:                                           # one word is asked for: its window leaves the states behind
                for _ in svc.engine.generate(ids, 1, {"temperature": 0, **self.once}, threading.Event()):
                    pass
            except ValueError as e:
                raise Refused(400, str(e)) from None
            except RuntimeError as e:
                raise Refused(503, str(e)) from None
            return self._engine("seen", {"words": asked.get("words", 5), "follow": follow, "states": asked.get("states") is True, "layers": asked.get("layers", True)})

        out = self._between(read)
        out["tokens"] = len(ids)
        out["experts_of"] = "the last word"
        for part in [out["answer"], *out["layers"]]:
            for word in [*part.get("words", []), *part.get("follow", [])]:
                word["text"] = svc.tok.decode([word["id"]])
        return out
