"""--changed-parts (serve/changed_parts.py): what of a video's frames and of a conversation's screenshots goes into the prompt.

    python -m unittest serve.test_changed_parts
"""
import base64
import contextlib
import io
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from serve import changed_parts as cp
from serve import server, video
from serve.frontend import ChatTemplate, images_of, openai_to_messages
from serve.server import ByteTokenizer, Service
from serve.test_vram import VramEngine

W, H = 640, 384                 # 20 x 12 tokens


def screen(*boxes, size=(W, H), back=40) -> np.ndarray:
    a = np.full((size[1], size[0], 3), back, np.uint8)
    a[:24] = (90, 120, 200)
    for x, y, w, h, c in boxes:
        a[y:y + h, x:x + w] = c
    return a


def jpeg(a) -> bytes:
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=70, subsampling=0)
    return b.getvalue()


def url(data: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def rest(nx: int, ny: int) -> set:
    """what is sent of a later screenshot wherever it changed: the border and every second token each way"""
    return {y * nx + x for y in range(ny) for x in range(nx) if x in (0, nx - 1) or y in (0, ny - 1) or (x % 2 == 0 and y % 2 == 0)}


def record(path: Path, nx: int, ny: int, width: int = 4) -> Path:
    rows = np.arange(nx * ny * width, dtype="<f4").reshape(nx * ny, width)
    path.write_bytes(struct.pack("<5i", cp.SVE1, nx * ny, nx, ny, width) + rows.tobytes())
    return path


class Compare(unittest.TestCase):
    def test_a_changed_block_and_the_cells_around_it(self):
        a, b = screen(), screen((100, 100, 8, 8, 255))
        blocks = cp.differs(a, b)
        self.assertEqual([tuple(p) for p in np.argwhere(blocks)], [(6, 6)])
        cells = cp.Parts(blocks, W, H).cells(20, 12)
        self.assertEqual(cells, sorted(rest(20, 12) | {y * 20 + x for y in (2, 3, 4) for x in (2, 3, 4)}))

    def test_a_faint_change_counts_and_rounding_does_not(self):
        a, b, c = screen(), screen(), screen()
        b[200:220, 300:340] += 6
        c[200:220, 300:340] += 3
        self.assertTrue(cp.differs(a, b).any())
        self.assertFalse(cp.differs(a, c).any())

    def test_a_reader_that_shrinks_the_picture_keeps_every_changed_place(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            w, h = int(rng.integers(40, 900)), int(rng.integers(40, 900))
            nx, ny = int(rng.integers(1, 40)), int(rng.integers(1, 40))
            x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
            a = np.zeros((h, w, 3), np.uint8)
            b = a.copy()
            b[y, x] = 200
            cells = cp.Parts(cp.differs(a, b), w, h).cells(nx, ny)
            self.assertIn((y * ny // h) * nx + x * nx // w, cells)


class Video(unittest.TestCase):
    def test_a_still_screen_is_one_pair(self):
        f = jpeg(screen())
        self.assertEqual(cp.video_plan([(f, f)] * 6), [cp.NOTHING] * 5 + [cp.WHOLE])

    def test_a_screen_that_changed_is_sent_whole_before_and_after(self):
        old, new = jpeg(screen()), jpeg(screen((320, 192, 60, 20, 250)))
        self.assertEqual(cp.video_plan([(old, old), (old, old), (new, new), (new, new)]), [cp.NOTHING, cp.WHOLE, cp.NOTHING, cp.WHOLE])

    def test_the_same_screen_in_another_file_is_left_out_too(self):
        a = screen((320, 192, 60, 20, 250))
        self.assertEqual(cp.video_plan([(jpeg(a), jpeg(a)), (jpeg(a + 1), jpeg(a + 1))]), [cp.NOTHING, cp.WHOLE])

    def test_a_pair_in_which_something_moves_stays_and_so_does_the_still_one_before_it(self):
        a, b = jpeg(screen((320, 192, 60, 20, 250))), jpeg(screen((352, 192, 60, 20, 250)))
        self.assertEqual(cp.video_plan([(a, a), (a, a), (a, b)]), [cp.NOTHING, cp.WHOLE, cp.WHOLE])
        self.assertEqual(cp.video_plan([(a, b), (b, b), (b, None)]), [cp.WHOLE, cp.NOTHING, cp.WHOLE])

    def test_another_screen_goes_whole(self):
        rng = np.random.default_rng(0)
        noise = jpeg(rng.integers(0, 255, (H, W, 3), dtype=np.uint8))
        s = jpeg(screen())
        self.assertEqual(cp.video_plan([(noise, noise), (s, s)]), [cp.WHOLE, cp.WHOLE])

    def test_a_screen_that_comes_back_is_there_twice(self):
        old, new = jpeg(screen()), jpeg(screen((320, 192, 60, 20, 250)))
        self.assertEqual(cp.video_plan([(old, old), (new, new), (old, old)]), [cp.WHOLE] * 3)

    def test_the_request(self):
        old, new = jpeg(screen()), jpeg(screen((320, 192, 60, 20, 250)))
        frames = [{"t": n / 2, "jpeg": base64.b64encode(old if n < 4 else new).decode()} for n in range(8)]
        messages, _t, _k = openai_to_messages({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "go"}, {"type": "video_frames", "frames": frames}]}]})
        video.expand(messages, pairs=True)
        self.assertEqual(len(images_of(messages)), 4)
        self.assertIsNone(cp.plan(messages, server.Vision.load))
        self.assertEqual([i.get("text") for i in messages[0]["content"]],
                         ["go", cp.VIDEO_NOTE, "<1.2 seconds>", None, "<3.2 seconds>", None])
        before = [dict(i) for i in messages[0]["content"]]
        self.assertIsNone(cp.plan(messages, server.Vision.load))            # prepared twice: the same prompt
        self.assertEqual(messages[0]["content"], before)


class Conversation(unittest.TestCase):
    def turn(self, *shots, **extra):
        return [m for s in shots for m in ({"role": "user", "content": [{"type": "image", "source": url(s), **extra}]},
                                           {"role": "assistant", "content": "ok"})]

    def test_a_later_screenshot_holds_what_changed(self):
        a, b = jpeg(screen()), jpeg(screen((320, 192, 60, 20, 250)))
        messages = self.turn(a, b, b)
        marks = cp.plan(messages, server.Vision.load, chain=cp.Chain())
        self.assertIs(marks[0], cp.WHOLE)
        self.assertIsInstance(marks[1], cp.Parts)
        self.assertEqual(messages[2]["content"][0]["text"], cp.PART_NOTE)
        self.assertEqual(messages[4]["content"], [{"type": "text", "text": cp.SAME_NOTE}])
        before = [[dict(i) for i in m["content"]] for m in messages[::2]]
        self.assertEqual(cp.plan(messages, server.Vision.load, chain=cp.Chain()), marks)      # prepared twice: the same prompt
        self.assertEqual([m["content"] for m in messages[::2]], before)

    def test_an_engine_that_cannot_place_parts_gets_whole_screenshots(self):
        a, b = jpeg(screen()), jpeg(screen((320, 192, 60, 20, 250)))
        messages = self.turn(a, b, b)
        self.assertIsNone(cp.plan(messages, server.Vision.load, chain=cp.Chain(), parts=False))
        self.assertEqual([[i["type"] for i in m["content"]] for m in messages[::2]], [["image"]] * 3)

    def test_the_next_turn_repeats_the_prompt_before_it(self):
        shots = [jpeg(screen((40 * n, 192, 30, 20, 250))) for n in range(9)]
        kept, fresh = cp.Chain(), None
        for n in range(1, 10):
            messages = self.turn(*shots[:n])
            cp.plan(messages, server.Vision.load, chain=kept)
            again = self.turn(*shots[:n])
            cp.plan(again, server.Vision.load, chain=cp.Chain())            # nothing remembered: the same answer

            def shape(ms):
                return [[(i.get("text"), None if not isinstance(i.get("parts"), cp.Parts) else i["parts"].cells(20, 12), i.get("parts") is cp.WHOLE)
                         for i in m["content"]] for m in ms if isinstance(m["content"], list)]
            self.assertEqual(shape(messages), shape(again))
            if fresh is not None:
                self.assertEqual(shape(messages)[:n - 1], fresh)
            fresh = shape(messages)
        self.assertEqual([len(m) for m in fresh], [1, 2, 2, 2, 2, 1, 2, 2, 2])      # whole, four of parts, whole, ...

    def test_the_client_can_ask_for_a_whole_one(self):
        a, b = jpeg(screen()), jpeg(screen((320, 192, 60, 20, 250)))
        messages, _t, _k = openai_to_messages({"messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url(a)}}]},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url(b)}, "strata_full": True}]}]})
        self.assertIsNone(cp.plan(messages, server.Vision.load, chain=cp.Chain()))

    def test_pictures_of_one_message_and_of_other_sizes_stay_whole(self):
        a, b = jpeg(screen()), jpeg(screen((320, 192, 60, 20, 250)))
        c = jpeg(screen(size=(320, 192)))
        both = [{"role": "user", "content": [{"type": "image", "source": url(a)}, {"type": "image", "source": url(b)}]}]
        self.assertIsNone(cp.plan(both, server.Vision.load, chain=cp.Chain()))
        self.assertIsNone(cp.plan(self.turn(a, c), server.Vision.load, chain=cp.Chain()))


class Cut(unittest.TestCase):
    def test_the_file(self):
        blocks = np.zeros((24, 40), bool)
        blocks[6, 6] = True
        mark = cp.Parts(blocks, W, H)
        with tempfile.TemporaryDirectory() as d:
            whole = record(Path(d) / ("a" * 32 + ".sve"), 20, 12)
            path, n = cp.cut(whole, 240, mark, d)
            data = path.read_bytes()
            self.assertEqual(struct.unpack("<5i", data[:20]), (cp.SVE2, n, 20, 12, 4))
            places = np.frombuffer(data, "<i4", n, 20)
            rows = np.frombuffer(data, "<f4", -1, 20 + 4 * n).reshape(n, 4)
            self.assertEqual(places.tolist(), mark.cells(20, 12))
            self.assertEqual(rows[:, 0].tolist(), (places * 4).tolist())
            self.assertEqual((n, cp.tokens(whole, 240, mark)), (len(mark.cells(20, 12)),) * 2)
            self.assertEqual(cp.cut(whole, 240, cp.WHOLE, d), (whole, 240))
            self.assertNotEqual(path.stem[:16], whole.stem[:16])


class Reader(server.Vision):
    """A picture reader stand-in: a token's row holds the number of its place."""
    def __init__(self, folder):
        self.dir, self.helpers, self.read, self.elastic, self.video = Path(folder), [], [], False, True

    def batch(self):
        return contextlib.nullcontext()

    def alive(self):
        return True

    def all_cached(self, sources):
        return True

    def encode_all(self, sources, cancel=None):
        self.read += sources
        return [(record(self.dir / (self._key_of(s)[0] + ".sve"), 20, 12), 240) for s in sources]


class Request(unittest.TestCase):
    """The whole way of a request: the prompt's picture tokens and the file the engine reads."""
    def ask(self, on: bool, info=1, clip=True):
        old, new = jpeg(screen()), jpeg(screen((320, 192, 60, 20, 250)))
        messages, _t, _k = openai_to_messages({"messages": [{"role": "user", "content": [
            {"type": "video_frames", "frames": [{"t": n / 2, "jpeg": base64.b64encode(old if n < 4 else new).decode()} for n in range(8)]}]}]
            if clip else [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url(s)}}]} for s in (old, new, new)]})
        tok = ByteTokenizer()
        engine = VramEngine(tok)
        engine.loaded = True
        engine.info["picture_parts"] = info
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        svc = Service(engine, tok, ChatTemplate(Path(__file__).with_name("chat_template.jinja")), vision=Reader(folder.name))
        svc.changed_parts = on
        ids, _thinking, _max_new = svc.prepare(messages, None, {}, 64)
        self.addCleanup(lambda: svc.embeddings.path.unlink(missing_ok=True))
        pad = tok.encode(server.IMAGE_PAD, parse_special=True)[0]
        data, records = svc.embeddings.path.read_bytes(), []
        while data:
            magic, n, nx, ny, width = struct.unpack("<5i", data[:20])
            places = np.frombuffer(data, "<i4", n, 20).tolist() if magic == cp.SVE2 else list(range(n))
            at = 20 + (4 * n if magic == cp.SVE2 else 0)
            rows = np.frombuffer(data, "<f4", n * width, at).reshape(n, width)
            self.assertEqual((rows[:, 0] / width).astype(int).tolist(), places)
            records.append((magic, n))
            data = data[at + 4 * n * width:]
        self.assertEqual(sum(t == pad for t in ids), sum(n for _m, n in records))
        self.assertEqual(len(svc.embeddings.keys), len(records))
        self.assertEqual([p for p in Path(folder.name).iterdir() if p.is_dir()], [], "the cut pictures are gone")
        return records, len(svc.vision.read), ids

    def test_a_video(self):
        self.assertEqual(self.ask(True)[:2], ([(cp.SVE1, 240)] * 2, 2))
        self.assertEqual(self.ask(True, info=0)[:2], ([(cp.SVE1, 240)] * 2, 2))        # nothing the engine has to know

    def test_a_conversation(self):
        records, read, _ids = self.ask(True, clip=False)
        self.assertEqual(([m for m, _n in records], read), ([cp.SVE1, cp.SVE2], 2))
        self.assertLess(records[1][1], 130)
        self.assertEqual(self.ask(True, info=0, clip=False)[:2], ([(cp.SVE1, 240)] * 3, 3))

    def test_off(self):
        self.assertEqual(self.ask(False)[:2], ([(cp.SVE1, 240)] * 4, 4))
        self.assertEqual(self.ask(False, clip=False)[:2], ([(cp.SVE1, 240)] * 3, 3))
        self.assertEqual(self.ask(False, clip=False)[2], self.ask(True, info=0, clip=False)[2])


class Option(unittest.TestCase):
    def test_the_argument_is_the_servers(self):
        cfg = {"args": ["--kv", "fp16", "--changed-parts", "--vision"], "args_written": ["--changed-parts"]}
        cp.lift_arg(cfg)
        self.assertEqual((cfg["args"], cfg["changed_parts"]), (["--kv", "fp16", "--vision"], True))
        cfg = {"args": ["--kv", "fp16"]}
        cp.lift_arg(cfg)
        self.assertNotIn("changed_parts", cfg)

    def test_off_or_an_engine_that_cannot_sends_whole_screenshots(self):
        a = url(jpeg(screen()))
        vision = server.Vision.__new__(server.Vision)
        vision.helpers = []
        for on, info in ((False, {"picture_parts": 1}), (True, {"kv": "fp16"}), (True, {})):
            messages = [{"role": "user", "content": [{"type": "image", "source": a}]}] * 2
            svc = SimpleNamespace(changed_parts=on, changed_parts_told=True, vision=vision, engine=SimpleNamespace(info=info))
            self.assertIsNone(server.Service._plan_parts(svc, messages))
            self.assertEqual([[i["type"] for i in m["content"]] for m in messages], [["image"]] * 2)
            self.assertEqual("parts" in messages[0]["content"][0], on)      # (looked at, and whole)


if __name__ == "__main__":
    unittest.main()
