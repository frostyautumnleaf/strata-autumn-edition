"""The Gemma 4 / Muse-Glimmer engine as serve sees it: `strata-gemma`, a program that reads a GGUF (the layers on one or more cards) behind the Ling-3.2-Air `--serve` line protocol
(serve/ling32_kind.py has the lines), with its own short list of arguments.

The program takes token ids and gives token ids: the chat template, the tokenizer (tools/strata_tokenizer.py, raw-text BPE for Gemma 4), the thinking switch and the spelling of
reasoning and tool calls are on this side (serve/gemma_dialect.py).  It takes none of the Flash-Next flags.  It is a one-request-at-a-time engine like Ling's, so everything in the
server that is true of Ling's protocol (`ling32_engine`: no logprobs, no penalties, the sampling keys, STAT / DONE lines, `image=` keys) is true of it too; this module adds what differs
(the end tokens, the pictures' placeholder, the tokenizer, the loop keys).

    INFO engine=strata-gemma-serve-0 arch=gemma4|muse-glimmer backend=cuda model=F layers=N vocab=N chunk=N session_reuse=1 images=0|1 placement=gpu0:layers_0-41 [loop_passes=N loop_adapter=F]
    READY <max_ctx> stop
    GEN <max_new> [temperature= top_p= top_k= seed= image=<path>... loop_passes=N] id,id,...
    (the INFO line also says `lora=1` when the engine was started with `--lora ADAPTER.gguf`, and `mtp=1 mtp_draft=N` with `--mtp DRAFTER.gguf`; STAT then ends with mtp_drafted= mtp_accepted=;
     `mtp=0` in GEN turns the drafter off for that request)

Pictures (Gemma 4 only, `--mmproj FILE`): the prompt holds the template's `<|image|>` (258880) once per picture; the engine reads the file, resizes it to a multiple of 48 pixels,
encodes it and expands the placeholder to `<|image>` + N x `<|image|>` + `<image|>`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from serve import ling32_kind

ARCHES = ("gemma4", "muse-glimmer")
ARCH = "gemma4"
EXE_PREFIX = "strata-gemma"
REFERENCE = "component:strata-gemma"
#: the tokens that end a reply: <turn|> 106 and <eos> 1; the end of a tool call (`<|tool_response>`) too
END_TEXTS = ("<turn|>", "<eos>", "<|tool_response>")
IMAGE_TEXT = "<|image|>"
REFUSED = {k: v.replace("Ling-3.2-Air", "Gemma") for k, v in ling32_kind.REFUSED.items()}
NO_IMAGES_NOTE = "Gemma: no projector file (--mmproj) is in the arguments, so this engine starts without pictures"
NO_IMAGES_REPLY = "this Gemma engine was started without its picture projector (--mmproj); send the text of the picture"
STAT_KEYS = ling32_kind.STAT_KEYS + ("loop_passes", "loop_gain", "mtp_drafted", "mtp_accepted")
READY_WINDOW_S = 600.0
encode_path = ling32_kind.encode_path
parse_info = ling32_kind.parse_info


def _base(exe) -> str:
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_gemma(cfg: dict | None) -> bool:
    if not isinstance(cfg, dict):
        return False
    if cfg.get("arch") in ARCHES:
        return True
    exe = str(cfg.get("exe") or "")
    return exe == REFERENCE or _base(exe).startswith(EXE_PREFIX)


def is_gemma_exe(exe) -> bool:
    return _base(exe).startswith(EXE_PREFIX)


def is_gemma_model_path(path) -> bool:
    """A GGUF of Gemma 4 or Muse-Glimmer by its file name (the run config's arch may be missing)."""
    name = _base(path)
    return name.endswith(".gguf") and ("gemma-4" in name or "gemma4" in name or "muse-glimmer" in name) and "mmproj" not in name


def arch_of_path(path) -> str:
    return "muse-glimmer" if "muse-glimmer" in _base(path) else "gemma4"


def thinking_default(cfg: dict | None) -> str:
    word = str((cfg or {}).get("thinking") or "on").strip().lower()
    return "on" if word in ("on", "true", "1", "yes", "high", "medium", "low") else "off"


def model_path(cfg: dict) -> Path | None:
    args = cfg.get("args") or []
    for key in ("--model", "--native"):
        if key in args and args.index(key) + 1 < len(args):
            return Path(args[args.index(key) + 1])
    return None


def end_ids(tokenizer, muse: bool = False) -> set[int]:
    ids = set()
    table = getattr(tokenizer, "ids", None) or {}
    if muse:
        from serve import muse_dialect
    for text in (muse_dialect.END_TEXTS if muse else END_TEXTS):
        if text in table:                       # <eos> is an ordinary-typed token in this vocabulary: encode() would spell it out
            ids.add(int(table[text]))
            continue
        got = tokenizer.encode(text, parse_special=True)
        if len(got) == 1:
            ids.add(int(got[0]))
    return ids


def literal_tags(tokenizer, muse: bool = False) -> list[str]:
    """Gemma's control tags a user may quote: written inside a message they stay text."""
    if muse:
        from serve import muse_dialect
        return muse_dialect.literal_tags()
    from serve import gemma_dialect as D
    return [D.CH_OPEN, D.CH_CLOSE, D.CALL_OPEN, D.CALL_CLOSE, D.RESP_OPEN, "<|think|>", "<|turn>", "<turn|>"]


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """The arguments of a start: the config's own, over them what the person set by hand.  `--mmproj` stays only when its file is there; `--loop-adapter`, `--lora` and `--mtp` likewise."""
    from strata_control import user_args
    args = list(cfg["args"])
    mine = user_args.capture(cfg)
    if mine:
        args = user_args.merge(args, mine)
    out, i = [], 0
    while i < len(args):
        a = str(args[i])
        if a in ("--mmproj", "--loop-adapter", "--lora", "--mtp") and i + 1 < len(args) and not Path(str(args[i + 1])).is_file():
            if announce:
                print(f"[strata] Gemma: {a} {args[i + 1]} is not there, so this engine starts without it", flush=True)
            i += 2
            continue
        out.append(args[i])
        i += 1
    return out


def refuse(engine, req: dict) -> None:
    """The ling32 rules (no logprobs, no min_p, no penalties) for this engine, with Gemma's words."""
    if getattr(engine, "gemma_engine", False) is not True:
        return
    saved = getattr(engine, "ling32_engine", False)
    try:
        engine.ling32_engine = True
        try:
            ling32_kind.refuse(engine, req)
        except ValueError as e:
            raise ValueError(str(e).replace("Ling-3.2-Air", "Gemma")) from None
    finally:
        engine.ling32_engine = saved


def parse_stat(line: str) -> dict:
    out: dict = {}
    for tok in str(line).split()[1:]:
        key, eq, value = tok.partition("=")
        if eq and key in STAT_KEYS:
            try:
                out[key] = float(value)
            except ValueError:
                pass
    return out


def stats_view(info, last, stat, totals=None, args=None) -> dict:
    stat = stat or {}
    info = info or {}
    return {"placement": info.get("placement"), "images": None if info.get("images") is None else str(info.get("images")) == "1",
            "loop_passes": info.get("loop_passes"), "lora": None if info.get("lora") is None else str(info.get("lora")) == "1", "mtp": None if info.get("mtp") is None else str(info.get("mtp")) == "1",
            "last_request": {"decode_tok_s": stat.get("decode_tps"), "prefill_tok_s": stat.get("prefill_tps")}}


def write_images(sources, load, normalize, cancel=None, folder=None) -> list[str]:
    import tempfile
    from serve import hy4_kind
    return hy4_kind.write_images(sources, load, normalize, cancel, folder or Path(tempfile.gettempdir()) / "strata-gemma-images")
