"""serve/changed_parts.py - `--changed-parts`: of a screen the model has already seen, only the parts that changed (docs/CHANGED_PARTS.md).

Off unless the run config says so (`"changed_parts": true`, or `--changed-parts` among its "args", or the server's own `--changed-parts`).
Without it nothing in this file runs and every prompt is the one it was.

A picture costs one token for each 32 x 32 pixels, and an agent that watches a screen sends the same screen again and again.  Two shapes,
both decided from the pictures alone, so the same conversation always gives the same prompt (the prompt cache depends on it):

* The frames of one video (`video_frames`, `video_url`): a pair of frames that looks like the pair after it is left out before it is even
  read.  Every pair that stays is whole: an earlier frame that is not made a model miss what it pointed at in the newest one.
* A picture in a later message than an earlier one of the same size (a screenshot after each action): the reader reads it whole, and of its
  tokens go into the prompt those of the parts that changed and, over the rest, every second one each way and the border, with a line that
  says so.  Each keeps the position it has in the whole picture (the engine's M-RoPE positions; the text after the picture continues where
  it always did).  One that looks exactly the same becomes a line.  It is whole again when most of it changed, after FULL_EVERY pictures that
  were not, when its message holds several pictures of that size, and when the client asks for it (`"strata_full": true` in its part).

Why the rest is there at all (Qwen3.5-4B, 2026-12-25, docs/CHANGED_PARTS.md): with the changed parts alone a model judges places by the edges
of the part, and its clicks go wrong; with the border too, only clicks on what did not change still do.

"Changed" is a colour value more than STEP away from the one the model last got there, anywhere in a block of BLOCK x BLOCK pixels, and the
cells around a changed one go with it.
"""
from __future__ import annotations

import collections
import concurrent.futures
import hashlib
import io
import re
import struct
import threading
from pathlib import Path

FLAG = "--changed-parts"
KEY = "changed_parts"

BLOCK = 16          # pixels; half the side of a picture token
STEP = 4            # of 255: a hover colour is a change, the rounding of a decoder is not
FULL_SHARE = 0.6    # a picture of which more than this has to be sent goes whole
FULL_EVERY = 4      # pictures in a row that may be parts of an earlier one
SPARSE = 2          # of what did not change: every second token each way

VIDEO_NOTE = "[Frames that look the same as the one after them are left out.]"
PART_NOTE = "[The screen now. Only the parts that changed are drawn; everything else is still exactly where the earlier picture shows it.]"
SAME_NOTE = "[The screen looks exactly the same as in the previous picture.]"

SVE1, SVE2 = 0x31455653, 0x32455653      # strata-vision's record, and one that holds some of a picture's tokens (`cut`)

_LABEL = re.compile(r"<\d+(?:\.\d+)? seconds>")


def lift_arg(cfg: dict) -> None:
    """`--changed-parts` among a config's "args" (or "user_args") is the server's, not the engine's: it becomes the config's key."""
    found = False
    for name in ("args", "user_args", "args_written"):
        if isinstance(cfg.get(name), list) and FLAG in cfg[name]:
            found = found or name != "args_written"
            cfg[name] = [a for a in cfg[name] if a != FLAG]
    if found and cfg.get(KEY) is None:
        cfg[KEY] = True


class Parts:
    """The blocks of a picture that have to be sent: `blocks` [rows][columns] of BLOCK pixels, on a picture of w x h pixels."""
    __slots__ = ("blocks", "w", "h")

    def __init__(self, blocks, w: int, h: int):
        self.blocks, self.w, self.h = blocks, w, h

    def cells(self, nx: int, ny: int) -> list[int]:
        """The tokens of an nx x ny grid over the picture that go into the prompt, as y * nx + x, ascending: the ones a block touches, the
        ones around them, the border, and every SPARSE-th of the others each way."""
        import numpy as np

        def touches(cells: int, blocks: int, side: int):
            c, b = np.arange(cells)[:, None], np.arange(blocks)[None, :]
            return (b * BLOCK * cells < (c + 1) * side) & (np.minimum((b + 1) * BLOCK, side) * cells > c * side)

        by, bx = self.blocks.shape
        hit = (touches(ny, by, self.h).astype(np.int32) @ self.blocks.astype(np.int32) @ touches(nx, bx, self.w).T.astype(np.int32)) > 0
        hit = _grown(hit)
        hit[[0, -1]] = True
        hit[:, [0, -1]] = True
        hit[::SPARSE, ::SPARSE] = True
        return np.flatnonzero(hit).tolist()


def _grown(m):
    """`m` with the neighbours of its true cells, the diagonal ones too."""
    out = m.copy()
    out[1:] |= m[:-1]
    out[:-1] |= m[1:]
    side = out.copy()
    out[:, 1:] |= side[:, :-1]
    out[:, :-1] |= side[:, 1:]
    return out


def pixels(data: bytes):
    """The picture as [h][w][3] bytes, or None for one that Pillow cannot read (it is then sent whole)."""
    import numpy as np
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            return np.asarray(im if im.mode == "RGB" else im.convert("RGB"))
    except Exception:  # noqa: BLE001 - the picture reader says what is wrong with it
        return None


def differs(a, b):
    """[rows][columns]: the blocks in which `a` and `b` (the same size) are not the same."""
    import numpy as np
    h, w = a.shape[:2]
    a, b, at = a.reshape(h, w * 3), b.reshape(h, w * 3), np.arange(0, w * 3, BLOCK * 3)
    out = np.zeros((-(-h // BLOCK), len(at)), bool)
    for y in range(len(out)):               # (a strip at a time stays in the processor's cache: 5 to 10 times faster than whole pictures)
        p, q = a[y * BLOCK:(y + 1) * BLOCK], b[y * BLOCK:(y + 1) * BLOCK]
        if not np.array_equal(p, q):
            d = np.maximum(p, q)
            d -= np.minimum(p, q)
            out[y] = np.maximum.reduceat(d.max(axis=0), at) > STEP
    return out


def _paint(ref, picture, blocks) -> None:
    """The blocks of `picture` put over `ref`, where it stands."""
    import numpy as np
    for y in np.flatnonzero(blocks.any(axis=1)):
        rows = slice(y * BLOCK, (y + 1) * BLOCK)
        mask = blocks[y].repeat(BLOCK)[: ref.shape[1]]
        np.copyto(ref[rows], picture[rows], where=mask[None, :, None])


def _mostly(blocks) -> bool:
    return float(_grown(_grown(blocks)).mean()) > FULL_SHARE       # (two blocks are the cell that goes with a changed one)


# ------------------------------------------------------------------------------------------------ the frames of one video
WHOLE, NOTHING = "whole", "nothing"


class _Decoded:
    """The pixels of the frames in the order they are asked for, a few decoded ahead on other threads (Pillow lets them run side by side)."""
    AHEAD, THREADS = 8, 4

    def __init__(self, order: list):
        self.order = list(dict.fromkeys(order))
        self.at = {data: n for n, data in enumerate(self.order)}
        self.pool = concurrent.futures.ThreadPoolExecutor(self.THREADS) if len(self.order) > 1 else None
        self.jobs: dict = {}

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def __getitem__(self, data):
        if self.pool is None:
            return pixels(data)
        n = self.at[data]
        for k in range(n, min(n + self.AHEAD, len(self.order))):
            if k not in self.jobs:
                self.jobs[k] = self.pool.submit(pixels, self.order[k])
        for k in [k for k in self.jobs if k < n - 1]:        # (a pair is all that is looked at again)
            del self.jobs[k]
        return self.jobs[n].result()


def video_plan(pairs: list) -> list:
    """`pairs`: the frames as [(bytes, bytes or None)], oldest first -> for each pair WHOLE, or NOTHING when it looks like the one after it."""
    if len(pairs) < 2:
        return [WHOLE] * len(pairs)
    pairs = [(a, a if b is None else b) for a, b in pairs]
    with _Decoded([data for pair in reversed(pairs) for data in pair]) as shown:
        return _video_plan(pairs, shown)


def _video_plan(pairs: list, shown: _Decoded) -> list:
    out = [WHOLE] * len(pairs)
    ref = still = first_bytes = None        # the next pair that is sent: its first frame, whether nothing moves in it, its bytes
    for k in range(len(pairs) - 1, -1, -1):
        a, b = pairs[k]
        if still and a == b == first_bytes:
            out[k] = NOTHING                # the very same files: nothing to decode
            continue
        pa = shown[a]
        pb = pa if a == b else shown[b]
        if pa is None or pb is None or pa.shape != pb.shape:
            ref, still = None, False
            continue
        calm = a == b or not differs(pa, pb).any()
        if still and calm and ref.shape == pa.shape and not differs(pa, ref).any():
            out[k] = NOTHING
        else:
            ref, still, first_bytes = pa, calm, a
    return out


# ------------------------------------------------------------------------------------- the pictures of a conversation
class Chain:
    """The pictures of one size in a conversation, each against what the model has of the ones before it.  The answers are kept (a client
    sends its whole conversation with each turn), and so are the last screens, so a turn compares only its new picture."""
    ANSWERS, SCREENS = 4096, 4

    def __init__(self):
        self.answers: collections.OrderedDict = collections.OrderedDict()    # key -> (WHOLE | NOTHING | Parts, pictures since a whole one)
        self.screens: collections.OrderedDict = collections.OrderedDict()    # key -> the pixels the model has after that picture
        self.lock = threading.Lock()

    @staticmethod
    def _keep(store, key, value, most: int) -> None:
        store[key] = value
        store.move_to_end(key)
        while len(store) > most:
            store.popitem(last=False)

    def plan(self, pictures: list) -> list:
        """`pictures`: [(digest, load() -> bytes, whole: bool)] in prompt order -> for each WHOLE, NOTHING or its Parts."""
        out, key, since = [], "", 0
        with self.lock:
            for n, (digest, load, whole) in enumerate(pictures):
                before, key = key, hashlib.sha256(f"{key}|{digest}|{int(whole)}".encode()).hexdigest()
                if key not in self.answers:
                    self._answer(pictures, out, n, before, key, since, whole or not out, load)
                self.answers.move_to_end(key)
                answer, since = self.answers[key]
                out.append(answer)
        return out

    def _answer(self, pictures, out, n, before, key, since, whole, load) -> None:
        new = pixels(load())
        ref = None if whole or since >= FULL_EVERY or new is None else self._screen(pictures, out, n, before)
        blocks = differs(new, ref) if ref is not None and ref.shape == new.shape else None
        if blocks is None or _mostly(blocks):
            answer, since = WHOLE, 0
            ref = new
        else:
            answer, since = (Parts(blocks, new.shape[1], new.shape[0]) if blocks.any() else NOTHING), since + 1
            if blocks.any():
                ref = ref.copy()
                _paint(ref, new, blocks)
        self._keep(self.answers, key, (answer, since), self.ANSWERS)
        if ref is not None:
            self._keep(self.screens, key, ref, self.SCREENS)

    def _screen(self, pictures, out, n, before):
        """What the model has before picture `n`: kept, or made again from the last whole picture on."""
        if before in self.screens:
            self.screens.move_to_end(before)
            return self.screens[before]
        first = max(i for i in range(n) if out[i] is WHOLE)
        ref = pixels(pictures[first][1]())
        if ref is None:
            return None
        ref = ref.copy()
        for i in range(first + 1, n):
            if isinstance(out[i], Parts):
                _paint(ref, pixels(pictures[i][1]()), out[i].blocks)
        return ref


CHAIN = Chain()


# ---------------------------------------------------------------------------------------------------- the conversation
def plan(messages: list[dict], bytes_of, size_of=None, chain: Chain | None = None, parts: bool = True) -> list | None:
    """Marks each picture item of the converted conversation with what of it goes into the prompt (its "parts": WHOLE or Parts), takes out the
    frames that hold nothing new and writes the notes; the messages are changed where they stand.  Returns the marks in prompt order, or
    None when every picture goes whole.  Marks that are there already stay (a request that is prepared twice).
    `bytes_of(source)`: the bytes of a picture's source, or None for one that cannot be compared (it goes whole).
    `parts` False: an engine that cannot place a part of a picture; only the frames of videos are looked at."""
    chain = chain or CHAIN
    items = [i for m in messages if isinstance(m.get("content"), list) for i in m["content"] if isinstance(i, dict) and i.get("type") == "image"]
    if not items:
        return None
    if not all("parts" in i for i in items):
        _plan_videos(messages, bytes_of)
        if parts:
            _plan_pictures(messages, bytes_of, size_of or picture_size, chain)
        items = [i for m in messages if isinstance(m.get("content"), list) for i in m["content"] if isinstance(i, dict) and i.get("type") == "image"]
    marks = [i.setdefault("parts", WHOLE) for i in items]
    return marks if any(isinstance(m, Parts) for m in marks) else None


def _runs(content: list) -> list[list[int]]:
    """The places of the frame pairs of each video in a message's items: pairs with nothing but their times between them, and time going on."""
    runs, last = [], None
    second = None
    for n, item in enumerate(content):
        if item.get("type") == "image" and isinstance(item.get("source"), tuple):
            t = None
            label = content[n - 1] if n else {}
            if label.get("type") == "text" and _LABEL.fullmatch(label.get("text", "")):
                t = float(label["text"][1:].split()[0])
            if last is None or last != n - 2 or t is None or second is None or t < second:
                runs.append([])
            runs[-1].append(n)
            last, second = n, t
    return runs


def _plan_videos(messages, bytes_of) -> None:
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        gone, notes = set(), []
        for run in _runs(content):
            pairs = [tuple(None if s is None else bytes_of(s) for s in content[n]["source"]) for n in run]
            if any(p[0] is None for p in pairs):
                continue
            answers = video_plan(pairs)
            for n, answer in zip(run, answers):
                if answer is NOTHING:
                    gone |= {n - 1, n}
                content[n]["parts"] = WHOLE
            if NOTHING in answers:
                notes.append(run[0] - 1)
        if gone or notes:
            out = []
            for n, item in enumerate(content):
                if n in notes:
                    out.append({"type": "text", "text": VIDEO_NOTE})
                if n not in gone:
                    out.append(item)
            message["content"] = out


def picture_size(data: bytes) -> tuple[int, int] | None:
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            return im.size
    except Exception:  # noqa: BLE001
        return None


def _plan_pictures(messages, bytes_of, size_of, chain) -> None:
    sizes: dict = {}                                   # (w, h) -> [(message, item, digest, whole)]
    for message in messages:
        if not isinstance(message.get("content"), list):
            continue
        mine: dict = {}
        for item in message["content"]:
            if item.get("type") != "image" or isinstance(item.get("source"), tuple):
                continue
            item["parts"] = WHOLE
            data = bytes_of(item["source"])
            size = size_of(data) if data is not None else None
            if size is not None:
                mine.setdefault(size, []).append((message, item, hashlib.sha256(data).hexdigest(), item.get("full") is True))
        for size, found in mine.items():               # several of one size in a message are there to be compared: all of them whole
            sizes.setdefault(size, []).extend((m, i, d, w or len(found) > 1) for m, i, d, w in found)
    said = []
    for found in sizes.values():
        if len(found) < 2:
            continue
        answers = chain.plan([(d, lambda i=i: bytes_of(i["source"]), w) for _m, i, d, w in found])
        said += [(m, i, a) for (m, i, _d, _w), a in zip(found, answers) if a is not WHOLE]
    for message, item, answer in said:
        content = message["content"] = list(message["content"])
        at = next(n for n, i in enumerate(content) if i is item)
        if answer is NOTHING:
            content[at] = {"type": "text", "text": SAME_NOTE}
        else:
            item["parts"] = answer
            content.insert(at, {"type": "text", "text": PART_NOTE})


# ------------------------------------------------------------------------------------------------- the picture tokens
def _kept(path, mark):
    """(the places of the tokens to keep, nx, ny, n_embd) of the reader's file, or None first when all of them stay."""
    if not isinstance(mark, Parts):
        return None, 0, 0, 0
    with open(path, "rb") as f:
        magic, n, nx, ny, width = struct.unpack("<5i", f.read(20))
    if magic != SVE1 or n != nx * ny:
        return None, 0, 0, 0
    keep = mark.cells(nx, ny)
    return (keep if 0 < len(keep) < n else None), nx, ny, width


def tokens(path, whole: int, mark) -> int:
    """How many tokens `cut` leaves of a picture that has `whole`."""
    keep = _kept(path, mark)[0]
    return whole if keep is None else len(keep)


def cut(path, tokens: int, mark, folder) -> tuple[Path, int]:
    """The reader's file of a whole picture (`path`, `tokens`) -> (the file with only the tokens of `mark`, how many).  A cut file is one record:
    int32 {'SVE2', n, nx, ny, n_embd}, int32 [n] places (y * nx + x, ascending), float32 [n][n_embd].  Its name names its content, as the
    reader's files do (the engine's cache matches a picture by it).  The caller deletes it."""
    keep, nx, ny, width = _kept(path, mark)
    if keep is None:
        return Path(path), tokens
    import numpy as np
    n = nx * ny
    places = np.asarray(keep, "<i4")
    rows = np.memmap(path, "<f4", "r", offset=20, shape=(n, width))[places]
    name = hashlib.sha256(Path(path).stem.encode() + b"|parts|" + places.tobytes()).hexdigest()[:32]
    out = Path(folder) / f"{name}.sve"
    with open(out, "wb") as f:
        f.write(struct.pack("<5i", SVE2, len(keep), nx, ny, width))
        f.write(places.tobytes())
        f.write(rows.tobytes())
    return out, len(keep)
