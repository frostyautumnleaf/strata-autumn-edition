"""Muse-Glimmer's text spelling, read by serve's OutputParser.

A reply is a run of messages.  The prompt ends with `<|start|>assistant`; the model then writes, for each message,

    ` to=RECIPIENT<|message|>BODY` + `<|eom|>` (more messages follow) or `<|eot|>` (the turn is over)

and the next message opens with `<|start|>assistant`.  RECIPIENT says what the body is: `self` is the private reasoning, `commentary` and `user` are text the person reads, and any other
name is a tool, the body being its call in the template's own form

    <atem:function_calls>
    <atem:invoke name="NAME">
    <atem:parameter name="KEY">VALUE</atem:parameter>
    </atem:invoke>
    </atem:function_calls>

(strings and numbers as they are, lists and objects as JSON).  serve's OutputParser reads `<think>` ... `</think>` and the Qwen XML call; `MuseDialect.feed_channels()` splits the text into
(kind, text) chunks the way gemma_dialect.GemmaDialect does: kind "reasoning" for `self`, "text" for the rest, each call rewritten in the XML form once its message has ended.

Thinking: the template has no switch for it; it writes `Reasoning strength: N.` into the system turn from `reasoning_effort` (low 8, medium 32, high 256, xhigh 512).
"""
from __future__ import annotations

import html
import json
import re

START, MESSAGE, EOM, EOT = "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"
_TAGS = (START, MESSAGE, EOM, EOT)
_MAX_TAG = max(len(t) for t in _TAGS)
#: the tokens that end a reply: <|eot|> 200008 and <|end_of_text|> 200001 (<|eom|> only ends a message)
END_TEXTS = ("<|eot|>", "<|end_of_text|>")
EFFORTS = ("low", "medium", "high", "xhigh")
_OFF_WORDS = frozenset({"none", "off", "no_think", "disabled", "false", "0", "no", "minimal"})
_DEFAULT = "high"
_INVOKE = re.compile(r'<atem:invoke\s+name="(.*?)"\s*>', re.S)
_PARAM = re.compile(r'<atem:parameter\s+name="(.*?)"\s*>(.*?)</atem:parameter>', re.S)
_PARAM_OPEN = re.compile(r'<atem:parameter\s+name="(.*?)"\s*>(.*)\Z', re.S)


def _unesc(text: str) -> str:
    return html.unescape(text)


class MuseDialect:
    """Stateful: one per reply."""

    def __init__(self):
        self.state = "head"          # head (` to=NAME`, up to <|message|>) | body
        self.buf = ""
        self.acc = ""                # the header being read, or the call being collected
        self.to = "user"
        self.calls = 0

    @property
    def reasoning(self) -> bool:
        return self.state == "body" and self.to == "self"

    # ------------------------------------------------------------------ a call
    @staticmethod
    def call_to_xml(text: str, recipient: str = "", complete: bool = True) -> str:
        m = _INVOKE.search(text)
        name = _unesc(m.group(1)) if m else recipient
        rest = text[m.end():] if m else text
        out = [f"<tool_call>\n<function={name}>\n"]
        pos = 0
        for p in _PARAM.finditer(rest):
            out.append(f"<parameter={_unesc(p.group(1))}>\n{_unesc(p.group(2))}\n</parameter>\n")
            pos = p.end()
        if not complete:
            tail = _PARAM_OPEN.search(rest[pos:])
            if tail:
                out.append(f"<parameter={_unesc(tail.group(1))}>\n{_unesc(tail.group(2))}")
            return "".join(out)
        out.append("</function>\n</tool_call>")
        return "".join(out)

    # ------------------------------------------------------------------ the stream
    def _next_tag(self, text: str):
        best, tag = -1, None
        for t in _TAGS:
            i = text.find(t)
            if i >= 0 and (best < 0 or i < best):
                best, tag = i, t
        if best >= 0:
            return best, tag
        for n in range(min(_MAX_TAG - 1, len(text)), 0, -1):          # a tail that begins a tag stays held back
            if any(t.startswith(text[-n:]) for t in _TAGS):
                return len(text) - n, None
        return -1, None

    @staticmethod
    def _recipient(header: str) -> str:
        m = re.search(r"to=(\S+)", header)
        return m.group(1) if m else "user"

    def feed_channels(self, delta: str, final: bool = False, reason: str | None = None) -> list[tuple[str, str]]:
        self.buf += delta
        out: list[tuple[str, str]] = []

        def emit(kind: str, text: str) -> None:
            if text:
                if out and out[-1][0] == kind:
                    out[-1] = (kind, out[-1][1] + text)
                else:
                    out.append((kind, text))

        while self.buf:
            at, tag = self._next_tag(self.buf)
            if at < 0 or (tag is None and final):
                at, tag = len(self.buf), None
            piece = self.buf[:at]
            if tag is None and at < len(self.buf) and not final:      # a part of a tag: wait for the rest
                self._take(piece, emit)
                self.buf = self.buf[at:]
                break
            self._take(piece, emit)
            if tag is None:
                self.buf = ""
                break
            self.buf = self.buf[at + len(tag):]
            if tag == MESSAGE:
                if self.state == "head":
                    self.to = self._recipient(self.acc)
                    self.acc, self.state = "", "body"
                # a stray <|message|> in a body is dropped
            elif tag in (EOM, EOT):
                self._close(emit)
            elif tag == START:
                if self.state == "body":
                    self._close(emit)
                self.acc, self.state = "", "head"
        if final:
            if self.state == "body" and self.acc and self.to not in ("self", "user", "commentary"):
                whole = reason in (None, "stop") and "</atem:invoke>" in self.acc      # the end token itself is not in the text: a call that was written to its end is whole
                emit("text", self.call_to_xml(self.acc, self.to, complete=True) if whole else self.call_to_xml(self.acc, self.to, complete=False).rstrip("\n"))
                self.calls += 1 if whole else 0
            self.state, self.acc = "head", ""
        return out

    def _take(self, piece: str, emit) -> None:
        if not piece:
            return
        if self.state == "head":
            if piece.strip() or self.acc:
                self.acc += piece
            return
        if self.to == "self":
            emit("reasoning", piece)
        elif self.to in ("user", "commentary"):
            emit("text", piece)
        else:
            self.acc += piece

    def _close(self, emit) -> None:
        if self.state == "body" and self.to not in ("self", "user", "commentary"):
            emit("text", self.call_to_xml(self.acc, self.to))
            self.calls += 1
        self.acc, self.state, self.to = "", "head", "user"


def translate(text: str) -> str:
    out, was = "", False
    for kind, chunk in MuseDialect().feed_channels(text, final=True):
        if kind == "reasoning" and not was:
            out += "<think>\n"
        elif kind != "reasoning" and was:
            out += "</think>\n\n"
        was = kind == "reasoning"
        out += chunk
    return out + ("</think>\n\n" if was else "")


# ---- thinking: the template's strength is `reasoning_effort` (low | medium | high | xhigh) ----
def set_default(word) -> None:
    global _DEFAULT
    w = str(word or "high").strip().lower()
    _DEFAULT = w if w in EFFORTS else ("low" if w in _OFF_WORDS else "high")


def effort_of(kwargs: dict | None) -> str:
    kwargs = kwargs or {}
    for key in ("reasoning_effort", "thinking_mode"):
        value = kwargs.get(key)
        if value is None or value == "":
            continue
        w = str(value).strip().lower()
        if w in EFFORTS:
            return w
        if w in _OFF_WORDS or value is False:
            return "low"
        return _DEFAULT
    en = kwargs.get("enable_thinking")
    if en is not None:
        return _DEFAULT if str(en).strip().lower() not in _OFF_WORDS else "low"
    return _DEFAULT


def template_kwargs(kwargs: dict | None) -> dict:
    out = dict(kwargs or {})
    out["reasoning_effort"] = effort_of(out)
    out.pop("thinking_mode", None)
    out.pop("enable_thinking", None)
    out.setdefault("bos_token", "<|begin_of_text|>")
    return out


def prepare_messages(messages):
    """The template names each tool result by looking its `tool_call_id` up in the calls before it (and refuses a result it cannot name).  The server may have dropped the ids by then
    (a call is kept as name + arguments), so every result is named here: by its id when that is there, else by the place it has among the calls of the turn before it."""
    out, pending, by_id = [], [], {}
    for m in messages:
        if not isinstance(m, dict):
            out.append(m)
            continue
        if m.get("role") == "assistant" and m.get("tool_calls"):
            calls = [c for c in m["tool_calls"] if isinstance(c, dict)]
            pending = [(c.get("id"), (c.get("function") or {}).get("name", "")) for c in calls]
            for cid, name in pending:
                if cid:
                    by_id[cid] = name
        elif m.get("role") == "tool" and not m.get("name"):
            name = by_id.get(m.get("tool_call_id") or "")
            if not name and pending:
                name = pending[0][1]
            m = {**m, "name": name or "tool"}
        if m.get("role") == "tool" and pending:
            cid = m.get("tool_call_id")
            hit = next((i for i, (i_id, _) in enumerate(pending) if cid and i_id == cid), 0)
            pending.pop(hit)
        out.append(m)
    return out


def force_text(force):
    """forced_call's opening of the call the reply must make (Qwen's spelling) in Muse's: `<tool_call>\\n<function=NAME>\\n` -> ` to=NAME<|message|><atem:function_calls>...`."""
    if not isinstance(force, str):
        return force
    m = re.fullmatch(r"<tool_call>\n(?:<function=([^>\n]+)>\n)?", force)
    if not m:
        return force
    if not m.group(1):
        return " to="
    n = m.group(1)
    return f' to={n}{MESSAGE}<atem:function_calls>\n<atem:invoke name="{n}">\n'


def literal_tags() -> list[str]:
    return [START, MESSAGE, EOM, EOT, "<atem:function_calls>", "</atem:function_calls>"]


def json_dumps(v) -> str:
    return json.dumps(v, ensure_ascii=False)
