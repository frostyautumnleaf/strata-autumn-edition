"""A small OpenAI-style chat server for the strata-qwen3vl engine (engine/src/qwen3vl): Qwen3-VL 32B from a Q8_0 GGUF, every layer split over all NVIDIA cards.

    python terminal/serve/qwen3vl_server.py --model MODEL-00001-of-00002.gguf --engine build-qwen3vl/strata-qwen3vl --port 8080
           [--mmproj MMPROJ.gguf --vision build-vision/bin/strata-vision] [--context 40960] [--name NAME]

It answers GET /health, GET /v1/models, POST /v1/chat/completions (no streaming, no tools) and POST /unload, one request at a time, and listens on this machine only.
The engine starts with the first request and keeps the video memory until /unload.  Pictures are read by strata-vision, which starts with the first picture and stays beside
the engine, so a run of requests with pictures loads the model once.  A text too long for the room that leaves makes strata-vision end and the engine load again with all of it.
What a picture became is kept until /unload, so it is read once.
"""
from __future__ import annotations

import argparse
import base64
import collections
import hashlib
import http.server
import io
import json
import os
import secrets
import select
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from strata_tokenizer import Tokenizer  # noqa: E402

MIB = 1024 ** 2
#: what the engine takes on a card besides weights and text: its CUDA context, work buffers and reserve
OVERHEAD = 700 * MIB
#: free video memory at which the picture reader can run beside the engine
VISION_ROOM = 3500 * MIB
MAX_BODY = 512 * MIB
VISION_MAGIC = 0x31455653


class Refused(ValueError):
    """The request cannot be answered as it is (HTTP 400)."""


class Gone(Exception):
    """The caller hung up."""


def free_memory() -> dict[int, int]:
    """The free video memory of each card this process may use, by nvidia-smi's index."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=30).stdout
    cards = {int(line.split(",")[0]): int(line.split(",")[1]) * MIB for line in out.splitlines() if line.strip()}
    chosen = os.environ.get("CUDA_VISIBLE_DEVICES")
    if chosen and all(part.strip().isdigit() for part in chosen.split(",")):
        cards = {int(part): cards[int(part)] for part in chosen.split(",") if int(part) in cards}
    return cards


def card_env(cards) -> dict[str, str]:
    return {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": ",".join(str(card) for card in cards)}


def split_shares(total: float, room: list[int]) -> list[float]:
    """Each card's part of the weights: the same for all if it fits, else the smaller cards are filled and the others take the rest."""
    if min(room) <= 0 or sum(room) < total:
        raise RuntimeError(f"the model needs {total / 1024 ** 3:.1f} GiB of free video memory, and the cards have room for {sum(max(0, r) for r in room) / 1024 ** 3:.1f} GiB of it")
    shares, left, order = [0.0] * len(room), total, sorted(range(len(room)), key=lambda i: room[i])
    for n, i in enumerate(order):
        shares[i] = min(room[i], left / (len(order) - n))
        left -= shares[i]
    return shares


class Program:
    """A child program that answers in lines.  Its log goes to ours, and its last lines into the error when it ends early."""

    def __init__(self, name: str, command: list[str], env: dict[str, str]):
        self.name = name
        self.log: collections.deque[str] = collections.deque(maxlen=5)
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        self.reader = threading.Thread(target=self._read_log, daemon=True)
        self.reader.start()

    def _read_log(self):
        for line in self.process.stderr:
            text = line.decode("utf-8", "replace").rstrip()
            self.log.append(text)
            print(text, flush=True)

    def send(self, data: bytes):
        try:
            self.process.stdin.write(data)
            self.process.stdin.flush()
        except OSError:
            pass  # it ended, and line() says why

    def line(self) -> str:
        line = self.process.stdout.readline().decode("utf-8", "replace").strip()
        if not line:
            self.process.wait()
            self.reader.join(5)
            raise RuntimeError(f"{self.name} stopped (exit code {self.process.returncode}): " + " | ".join(self.log))
        return line

    def stop(self):
        if self.process.poll() is None:
            self.process.kill()
        self.process.wait()


class Service:
    def __init__(self, options):
        self.o = options
        self.lock = threading.Lock()
        self.engine: Program | None = None
        self.reader: Program | None = None             # strata-vision
        self.room = 0                                  # tokens of a request, prompt and answer together
        self.pictures: dict[str, tuple[int, int, np.ndarray]] = {}
        self.tok = Tokenizer.from_gguf(options.model)
        self.start_id, self.end_id = self.tok.ids["<|im_start|>"], self.tok.ids["<|im_end|>"]
        self.stop_ids = [self.end_id, self.tok.ids["<|endoftext|>"]]
        info = subprocess.run([options.engine, "--info", "--model", options.model], capture_output=True, text=True, timeout=120)
        if info.returncode != 0:
            raise SystemExit("strata-qwen3vl cannot run this model: " + info.stdout.strip().removeprefix("error "))
        self.weights = float(info.stdout.split()[-2]) * 1024 ** 3

    # ---- the engine ----
    def start_engine(self):
        if self.engine is not None and self.engine.process.poll() is None:
            return
        self.stop_engine()
        free = free_memory()
        cards = list(free)[:8]
        if not cards:
            raise RuntimeError("no NVIDIA card found")
        room = [free[card] - OVERHEAD for card in cards]
        while len(cards) > 1 and min(room) <= 0:       # a card another program has filled takes no part
            at = room.index(min(room))
            del cards[at], room[at]
        shares = split_shares(self.weights, room)
        began = time.perf_counter()
        # not --die-with-parent: it goes by the thread that starts the engine, and each connection has its own.  The engine ends when its input closes.
        self.engine = Program("strata-qwen3vl", [self.o.engine, "--model", self.o.model, "--cards", ",".join(str(i) for i in range(len(cards))),
                                                 "--shares", ",".join(f"{share / max(shares):.4f}" for share in shares), "--context", str(self.o.context)], card_env(cards))
        try:
            ready = self.engine.line()
            if not ready.startswith("ready"):
                raise RuntimeError(ready.removeprefix("error "))
        except BaseException:
            self.stop_engine()
            raise
        self.room = int(ready.rsplit("context=", 1)[1])
        print(f"[qwen3vl] loaded on {len(cards)} cards in {time.perf_counter() - began:.1f} s, room for {self.room} tokens", flush=True)

    def stop_engine(self) -> bool:
        engine, self.engine = self.engine, None
        if engine is None:
            return False
        engine.stop()
        return True

    def stop_reader(self) -> bool:
        reader, self.reader = self.reader, None
        if reader is None:
            return False
        reader.stop()
        return True

    def start_reader(self):
        if self.reader is not None and self.reader.process.poll() is None:
            return
        self.stop_reader()
        free = free_memory()
        if not free:
            raise RuntimeError("no NVIDIA card found")
        if max(free.values()) < VISION_ROOM and self.stop_engine():
            free = free_memory()
        card = max(free, key=free.get)
        self.reader = Program("strata-vision", [self.o.vision, "--gpu", "--mmproj", self.o.mmproj, "--min-tokens", str(self.o.min_image_tokens), "--max-tokens", str(self.o.max_image_tokens)], card_env([card]))
        try:
            ready = self.reader.line()
            if not ready.startswith("READY "):
                raise RuntimeError("strata-vision: " + ready.removeprefix("ERR "))
        except BaseException:
            self.stop_reader()
            raise

    # ---- pictures ----
    def read_pictures(self, pictures: dict[str, bytes]):
        """Turns the pictures that are not known yet into rows for the engine."""
        new = {key: data for key, data in pictures.items() if key not in self.pictures}
        if not new:
            return
        if not self.o.mmproj or not self.o.vision:
            raise Refused("this server has no picture file (mmproj), so it cannot read pictures")
        from PIL import Image
        began = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="strata-qwen3vl-") as folder:
            files = {}
            for i, (key, data) in enumerate(new.items()):
                files[key] = os.path.join(folder, f"{i}.png")
                try:
                    with Image.open(io.BytesIO(data), formats=("PNG", "JPEG", "WEBP", "GIF", "BMP")) as image:
                        image.convert("RGBA" if "transparency" in image.info or image.mode in ("RGBA", "LA") else "RGB").convert("RGB").save(files[key], compress_level=1)
                except (OSError, ValueError, Image.DecompressionBombError) as error:
                    raise Refused(f"a picture could not be read: {error}") from None
            self.start_reader()
            try:
                for key, path in files.items():
                    self.reader.send(f"ENC {path} {path}.rows\n".encode())
                    answer = self.reader.line()
                    if not answer.startswith("OK "):
                        raise RuntimeError("strata-vision: " + answer.removeprefix("ERR "))
                    magic, count, nx, ny, width = np.fromfile(path + ".rows", np.int32, 5)
                    rows = np.fromfile(path + ".rows", np.float32, offset=20)
                    if magic != VISION_MAGIC or rows.size != int(count) * int(width) or nx * ny != count:
                        raise RuntimeError("strata-vision wrote a damaged file")
                    self.pictures[key] = (int(nx), int(ny), rows.reshape(int(count), int(width)))
            except BaseException:
                self.stop_reader()
                raise
        print(f"[qwen3vl] read {len(new)} picture(s) in {time.perf_counter() - began:.1f} s", flush=True)

    # ---- requests ----
    def prompt(self, messages) -> tuple[list[int], list[tuple[int, str]], dict[str, bytes]]:
        """The token ids in Qwen's chat form, where each picture goes, and the pictures.  Control tokens written inside a message stay text."""
        if not isinstance(messages, list) or not messages:
            raise Refused("messages: a list with at least one message expected")
        ids: list[int] = []
        places: list[tuple[int, str]] = []
        pictures: dict[str, bytes] = {}
        vision = [self.tok.ids[name] for name in ("<|vision_start|>", "<|vision_end|>")]
        for message in messages:
            role, content = (message.get("role"), message.get("content")) if isinstance(message, dict) else (None, None)
            if role == "developer":
                role = "system"
            if role not in ("system", "user", "assistant"):
                raise Refused(f"messages: unknown role {role!r}")
            ids.append(self.start_id)
            text = role + "\n"
            for part in [{"type": "text", "text": content or ""}] if content is None or isinstance(content, str) else content:
                kind = part.get("type") if isinstance(part, dict) else None
                if kind == "text":
                    text += str(part.get("text") or "")
                elif kind == "image_url":
                    url = part.get("image_url")
                    url = url.get("url") if isinstance(url, dict) else url
                    if not isinstance(url, str) or not url.startswith("data:") or ";base64," not in url[:100]:
                        raise Refused("image_url: only base64 data: URLs are read")
                    try:
                        data = base64.b64decode(url.split(",", 1)[1], validate=True)
                    except ValueError:
                        raise Refused("image_url: bad base64") from None
                    key = hashlib.sha256(data).hexdigest()
                    pictures[key] = data
                    ids += self.tok.encode(text) + vision[:1]
                    places.append((len(ids), key))
                    ids += vision[1:]
                    text = ""
                else:
                    raise Refused(f"messages: unknown content type {kind!r}")
            ids += self.tok.encode(text) + [self.end_id] + self.tok.encode("\n")
        return ids + [self.start_id] + self.tok.encode("assistant\n"), places, pictures

    def expand(self, ids, places):
        """Puts each picture's rows into the prompt.  Returns the ids, the three rope positions, the rows' places and the rows."""
        out: list[int] = []
        spans, where, rows = [], [], []
        last, at = 0, 0
        for place, key in places:
            nx, ny, data = self.pictures[key]
            out += ids[last:place]
            spans.append(np.tile(np.arange(at, at + place - last), (3, 1)))
            at += place - last
            grid = np.arange(nx * ny)
            spans.append(np.stack((np.full(nx * ny, at), at + grid // nx, at + grid % nx)))
            at += max(nx, ny)
            where.append(np.arange(len(out), len(out) + nx * ny))
            rows.append(data)
            out += [0] * (nx * ny)
            last = place
        spans.append(np.tile(np.arange(at, at + len(ids) - last), (3, 1)))
        return out + ids[last:], np.concatenate(spans, 1), where, rows

    def chat(self, body: dict, connected) -> dict:
        def number(key, default, low, high):
            value = body.get(key)
            if value is None:
                return default
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
                raise Refused(f"{key}: a number from {low} to {high} expected")
            return value
        if body.get("stream"):
            raise Refused("stream: this server answers in one piece")
        if body.get("tools"):
            raise Refused("tools: not supported by this server")
        stops = body.get("stop") or []
        stops = [stops] if isinstance(stops, str) else stops
        if not isinstance(stops, list) or not all(isinstance(stop, str) and stop for stop in stops):
            raise Refused("stop: a text or a list of texts expected")
        temperature = number("temperature", 0.7, 0, 5)
        asked = int(number("max_completion_tokens", number("max_tokens", 4096, 1, 1 << 20), 1, 1 << 20))
        seed = int(number("seed", secrets.randbits(63), -(1 << 63), (1 << 64) - 1)) & ((1 << 64) - 1)
        settings = {"sample": int(temperature > 0), "temperature": max(temperature, 0.01), "top_k": int(number("top_k", 20, 0, 1 << 20)), "top_p": number("top_p", 0.8, 0, 1),
                    "min_p": number("min_p", 0, 0, 1), "repetition_penalty": number("repetition_penalty", 1, 0.01, 10), "presence_penalty": number("presence_penalty", 0, -10, 10), "seed": seed}
        ids, places, pictures = self.prompt(body.get("messages"))
        self.read_pictures(pictures)
        arrays, extra = [], {}
        if places:
            ids, positions, where, rows = self.expand(ids, places)
            rows = np.concatenate(rows)
            width = self.o.width
            layers = rows.shape[1] // width
            arrays = [positions.astype(np.int32), np.concatenate(where).astype(np.int32)] + [np.ascontiguousarray(rows[:, i * width:(i + 1) * width]) for i in range(layers)]
            extra = {"positions": 1, "visual": len(rows), "deepstack": layers - 1}
        while True:
            self.start_engine()
            most = min(asked, self.room - len(ids))
            if most > 0:
                finish, text, written = self.write(ids, arrays, {"max_new": most, **settings, **extra}, stops, connected)
                if finish == "stop" or most == asked:
                    break
            # out of room: once more with the room strata-vision takes, if it is there
            if not self.stop_reader():
                if most > 0:
                    break
                raise Refused(f"the prompt has {len(ids)} tokens, and the free video memory has room for {self.room} with the answer")
            print("[qwen3vl] the text needs more room: loading again without the picture reader", flush=True)
            self.stop_engine()
        return {"id": "chatcmpl-" + secrets.token_hex(12), "object": "chat.completion", "created": int(time.time()), "model": self.o.name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
                "usage": {"prompt_tokens": len(ids), "completion_tokens": written, "total_tokens": len(ids) + written}}

    def write(self, ids, arrays, settings, stops, connected) -> tuple[str, str, int]:
        """Has the engine answer.  Returns why it stopped, the text and its number of tokens."""
        head = {"tokens": len(ids), "stop": " ".join(map(str, self.stop_ids)), **settings}
        self.engine.send("".join(f"{key} {value}\n" for key, value in head.items()).encode() + b"end\n" + np.asarray(ids, np.int32).tobytes() + b"".join(a.tobytes() for a in arrays))
        written: list[int] = []
        finish, text, began = "length", None, time.perf_counter()
        try:
            while True:
                kind, _, rest = self.engine.line().partition(" ")
                if kind == "tok":
                    written.append(int(rest))
                    if stops:
                        so_far = self.tok.decode(written[-64:])
                        if any(stop in so_far for stop in stops):
                            text = self.tok.decode(written)
                            text = text[:min(text.find(stop) for stop in stops if stop in text)]
                            finish = "stop"
                            self.stop_engine()          # the engine has no way to stop a text early
                            break
                    if not connected():
                        raise Gone
                elif kind == "error":
                    raise RuntimeError("strata-qwen3vl: " + rest)
                elif kind == "done":
                    finish = "stop" if "reason=stop" in rest else "length"
                    break
        except BaseException:
            self.stop_engine()
            raise
        if text is None:
            text = self.tok.decode([i for i in written if i not in self.stop_ids])
        seconds = time.perf_counter() - began
        print(f"[qwen3vl] {len(ids)} prompt tokens, {len(written)} written in {seconds:.1f} s ({finish})", flush=True)
        return finish, text, len(written)

    def unload(self) -> str:
        self.pictures.clear()
        self.stop_reader()
        return "unloaded" if self.stop_engine() else "not loaded"


def make_handler(service: Service):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def answer(self, status: int, value: dict):
            data = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if status >= 400:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(data)

        def fail(self, status: int, message: str):
            self.answer(status, {"error": {"message": message, "type": "invalid_request_error" if status < 500 else "server_error"}})

        def allowed(self) -> bool:
            """Programs on this machine only: no web page, by its Origin or through a name that points here."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
            if self.headers.get("Origin") or host not in ("127.0.0.1", "localhost", "::1"):
                self.fail(403, "this server answers programs on this machine only")
                return False
            return True

        def connected(self) -> bool:
            if not select.select([self.connection], [], [], 0)[0]:
                return True
            try:
                return bool(self.connection.recv(1, socket.MSG_PEEK))
            except OSError:
                return False

        def do_GET(self):
            if not self.allowed():
                return
            path = self.path.split("?")[0]
            if path == "/health":
                self.answer(200, {"status": "ok", "loaded": service.engine is not None})
            elif path == "/v1/models":
                self.answer(200, {"object": "list", "data": [{"id": service.o.name, "object": "model", "created": 0, "owned_by": "strata"}]})
            else:
                self.fail(404, "not found")

        def do_POST(self):
            if not self.allowed():
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if not 0 <= length <= MAX_BODY:
                return self.fail(413, "the request is too large")
            raw, path = self.rfile.read(length), self.path.split("?")[0]
            if path == "/unload":
                with service.lock:
                    return self.answer(200, {"status": service.unload()})
            if path != "/v1/chat/completions":
                return self.fail(404, "not found")
            try:
                body = json.loads(raw)
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                return self.fail(400, "a JSON object expected")
            try:
                with service.lock:
                    result = service.chat(body, self.connected)
            except Refused as error:
                return self.fail(400, str(error))
            except Gone:
                print("[qwen3vl] the caller hung up", flush=True)
                self.close_connection = True
                return
            except Exception as error:
                print(f"[qwen3vl] error: {error}", flush=True)
                return self.fail(500, str(error))
            self.answer(200, result)
    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--mmproj", default="")
    ap.add_argument("--vision", default="")
    ap.add_argument("--name", default="qwen3-vl-32b")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--context", type=int, default=40960)
    ap.add_argument("--min-image-tokens", type=int, default=0)
    ap.add_argument("--max-image-tokens", type=int, default=4096)
    options = ap.parse_args()
    from gguf_reader import GGUFFile
    options.width = int(GGUFFile(Path(options.model)).metadata["qwen3vl.embedding_length"])
    service = Service(options)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", options.port), make_handler(service))
    server.daemon_threads = True
    print(f"[qwen3vl] listening on http://127.0.0.1:{options.port}/v1", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        service.stop_engine()
        service.stop_reader()
    return 0


if __name__ == "__main__":
    sys.exit(main())
