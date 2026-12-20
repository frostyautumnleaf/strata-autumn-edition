"""Whether a model that was given a Loop adapter file really runs looped.

The server says "Looped transformer loops over each word twice" as soon as the run config names a Loop file, which is a claim about what was asked for.
What the engine did is in two places: its INFO line (`loop_passes=2`) and its own log line when it has read the file
(`strata generate: loop adapter loaded (T=2 core=[12,28) coda=12 hooks=56 mode=dual_coda ...) from <file>`).  `report` reads both and returns one line for the server log
(and the health answer) that says plainly whether the loop runs; an engine that took the flag and ignored it, or an older engine, ends in "NOT RUNNING" instead of in silence.
"""

from __future__ import annotations

import re
from pathlib import Path

FLAG = "--loop-adapter"
#: the engine's line once it has read the file; only the passes and the core layers are needed, the rest is shown as it is
_LOADED = re.compile(r"loop adapter loaded \((?P<what>T=(?P<passes>\d+) core=\[(?P<start>\d+),(?P<end>\d+)\)[^\n]*?)\)(?: from (?P<file>[^\n]+?))?[ \t]*$", re.M)


def adapter_of(args) -> str | None:
    """The file the engine's arguments name with --loop-adapter, or None."""
    words = [str(a) for a in (args or [])]
    if FLAG in words[:-1]:
        return words[words.index(FLAG) + 1]
    return None


def _loaded(log_text: str) -> dict | None:
    found = None
    for found in _LOADED.finditer(str(log_text or "")):      # the last one: a start that was repeated logs the line again
        pass
    if found is None:
        return None
    return {"passes": int(found["passes"]), "core": (int(found["start"]), int(found["end"])), "what": found["what"].strip(),
            "file": (found["file"] or "").strip() or None}


def report(args, info: dict | None, log_text: str = "") -> dict | None:
    """None when the start was given no Loop file.  Else {"state": "on" | "off", "passes": N, "file": path, "line": text}: "on" when the engine says the loop runs, with "verified" in the text
    when both its INFO line and its log agree; "off" when it says nothing of the sort, which means the model answers as a plain single-pass model."""
    file = adapter_of(args)
    if not file:
        return None
    try:
        reported = int((info or {}).get("loop_passes") or 0)
    except (TypeError, ValueError):
        reported = 0
    logged = _loaded(log_text)
    passes = max(reported, logged["passes"] if logged else 0)
    out = {"state": "on" if passes >= 2 else "off", "passes": passes, "file": file}
    if passes < 2:
        out["line"] = (f"Loop: NOT RUNNING. A Loop file is set ({file}) but the engine reports loop_passes={reported or 'nothing'} and its log has no \"loop adapter loaded\" line, "
                       "so this model answers as a normal single-pass model. The engine may be older than the Loop adapter (update Strata and its engine) or may have ignored the file; "
                       "the engine's log has the reason.")
        return out
    other = ""
    if logged and logged["file"] and Path(logged["file"]).name != Path(file).name:
        other = f" WARNING: the engine loaded {logged['file']}, not {file}."
    if reported >= 2 and logged:
        core = f"core layers {logged['core'][0]}..{logged['core'][1] - 1} run {passes} times" if logged["core"][1] > logged["core"][0] else f"{passes} passes"
        out["line"] = f"Loop: ON, verified. The engine loaded {logged['file'] or file} ({logged['what']}): {core} for every word.{other}"
    elif reported >= 2:
        out["line"] = (f"Loop: ON. The engine reports loop_passes={reported}; its log has no \"loop adapter loaded\" line to confirm which file it read ({file}).{other}")
    else:
        out["line"] = (f"Loop: ON. The engine loaded {logged['file'] or file} ({logged['what']}), but its INFO line carries no loop_passes, so a request's loop_passes cannot be checked.{other}")
    return out
