#!/usr/bin/env python3
"""Live weights (docs/LIVE_WEIGHTS.md) with a real model:

    python tools/live_weights_check.py RUN.json [--engine PATH/TO/strata]

RUN.json is the run file of an installed model.  Its server is started twice from a copy of it: without LIVE_WEIGHTS_KEY (there
must be no /live), and with it.  Every kind of matrix the model has is then changed once: the answer's probabilities must move,
and must be back after an undo.  A copy of the weights this feature does not know would show here.
Both starts use STRATA_DETERMINISTIC=1 (docs/DETERMINISTIC.md), so that the same question has the same numbers."""
import argparse
import base64
import itertools
import json
import os
import re
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

KEY = "a-key-for-this-check"
TERMINAL = Path(__file__).resolve().parents[1] / "terminal"
QUESTION = "What is the capital of France? Answer with one short sentence."
LONG = "Tell a story about a lighthouse in about two hundred words."
bad = 0


def ok(what, yes, note=""):
    global bad
    bad += not yes
    print(("ok    " if yes else "WRONG ") + what + (f"  ({note})" if note != "" else ""), flush=True)


def ask(path, body=None, key=KEY, headers=None, timeout=300):
    h = {"Content-Type": "application/json", **({"x-live-key": key} if key else {}), **(headers or {})}
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", None if body is None else json.dumps(body).encode(), h)
    try:
        with urllib.request.urlopen(r, timeout=timeout) as a:
            raw = a.read()
            return a.status, json.loads(raw) if "json" in a.headers["Content-Type"] else raw
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def live(path, body=None):
    s, a = ask("/live" + path, body)
    if s != 200:
        raise SystemExit(f"/live{path} {json.dumps(body)[:200]}: {s} {a}")
    return a


def rows(name, first=0, count=1, of="now"):
    raw = live("/rows", dict(name=name, first=first, count=count, of=of))
    n = len(raw) // 4 // count
    v = struct.unpack(f"<{len(raw) // 4}f", raw)
    return [v[i * n:(i + 1) * n] for i in range(count)]


def says(question=QUESTION):
    return [{"role": "user", "content": question}]


def text(question=QUESTION, n=32):
    s, a = ask("/v1/chat/completions", dict(messages=says(question), max_tokens=n, temperature=0, chat_template_kwargs={"enable_thinking": False}))
    if s != 200:
        raise SystemExit(f"no answer: {s} {a}")
    return a["choices"][0]["message"]["content"]


def chances(question=QUESTION):
    """What the model finds likely as the next word: {token: logit}, read from the start of the text."""
    t = live("/trace", dict(messages=says(question), enable_thinking=False, words=20, layers=False))
    return {w["id"]: w["logit"] for w in t["answer"]["words"]}


def apart(a, b):
    both = a.keys() & b.keys()
    return max([abs(a[k] - b[k]) for k in both] or [99.0]) if len(both) > 5 else 99.0


def any_order(name, R, C):
    """Five changes of one matrix that lie over one another, taken out in every order: what is left is each time what the ones
    that stay give on their own, and with none left the file's."""
    b64 = lambda list: base64.b64encode(struct.pack(f"<{len(list)}f", *list)).decode()
    n = min(R, 48)
    size = float((sum(x * x for x in rows(name, 0)[0]) / C) ** 0.5)
    steps = [
        ((0, R), "change", dict(name=name, op="multiply", value=1.25)),
        ((4, 9), "write", dict(name=name, cells=[[4, 3, 2 * size], [4, 5, -size], [8, 0, size], [8, C - 1, 0]])),
        ((2, 12), "change", dict(name=name, first=2, count=10, op="noise", value=0.3, seed=7)),
        ((0, R), "project", dict(name=name, direction=b64([((i * 7919) % 101 - 50) / 50 for i in range(R)]), value=-1)),
        ((6, 8), "change", dict(name=name, first=6, count=2, op="add", values=b64([size * ((i * 31) % 7 - 3) / 3 for i in range(2 * C)]))),
    ]
    raw = lambda: bytes(live("/rows", dict(name=name, first=0, count=n, of="now")))
    sent = lambda stay: [dict(what=steps[i][1], body=steps[i][2]) for i in sorted(stay)]
    def remake(stay, about, look=False):
        a, e = steps[about][0]
        return live("/remake", dict(tensors=[dict(name=name, rows=[[a, e - a]], steps=sent(stay))], only_look=look))
    alone = {}
    for k in range(6):
        for stay in itertools.combinations(range(5), k):
            live("/restore", {})
            for i in stay:
                live("/" + steps[i][1], steps[i][2])
            alone[stay] = raw()
    different = len(set(alone.values()))
    wrong = back = 0
    t0 = time.time()
    live("/restore", {})
    for order in itertools.permutations(range(5)):
        stay = set()
        for i in order[::-1]:                  # put in again in another order: each comes to its own place
            stay.add(i)
            remake(stay, i)
            wrong += raw() != alone[tuple(sorted(stay))]
        for i in order:
            stay.remove(i)
            r = remake(stay, i)
            wrong += raw() != alone[tuple(sorted(stay))]
        back += r["rows_as_in_the_file"] == r["rows"] and r["changed_rows"] == 0
    c = live("/check", {})
    ok(f"five changes of {name} taken out in every order", wrong == 0 and back == 120 and different == 32 and c["rows_changed"] == 0 and c["rows_wrong"] == 0,
       f"{wrong} of 1200 states wrong, {back} of 120 ends as in the file, {different} different states, {1000 * (time.time() - t0) / 1200:.0f} ms each")
    # what is asked for and what is stored, a look, the last change taken back, and a step that cannot be done
    remake({0, 1, 4}, 0)
    r = remake({0, 1, 4}, 0, look=True)
    e = r["tensors"][0]["steps"][1]["examples"]
    ok("the examples say what was asked for and stored", [(x["row"], x["col"]) for x in e] == [(4, 3), (4, 5), (8, 0), (8, C - 1)] and abs(e[0]["asked"] - 2 * size) < 1e-6 * size + 1e-9
       and struct.unpack("<f", struct.pack("<f", e[0]["stored"]))[0] == rows(name, 4)[0][3], e[0])   # (told with ten digits)
    ok("a look finds nothing wrong", r["rows_off"] == 0 and r["rows"] == R, {k: v for k, v in r.items() if k != "tensors"})
    live("/change", dict(name=name, first=1, count=1, op="add", value=size))
    ok("... and one row that should be another", remake({0, 1, 4}, 0, look=True)["rows_off"] == 1)
    live("/undo", {})
    ok("... which an undo takes back", remake({0, 1, 4}, 0, look=True)["rows_off"] == 0)
    now = raw()
    s, a = ask("/live/remake", dict(tensors=[dict(name=name, rows=[[0, 1]], steps=[*sent({0}), dict(what="change", body=dict(name=name, first=0, count=1, op="multiply", value=1e60))])]))
    ok("what cannot be stored changes nothing", s == 400 and raw() == now, a)
    s, a = ask("/live/remake", dict(tensors=[dict(name=name, rows=[[0, R + 1]], steps=[])]))
    ok("rows beyond the end are refused", s == 400 and raw() == now, a)
    live("/restore", {})


def start(env):
    log = open(DIR / "server.log", "w+")
    p = subprocess.Popen([sys.executable, "-m", "serve.server", "--engine", "strata", "--config", str(DIR / "run.json"), "--port", str(PORT)], cwd=TERMINAL,
                         env={**os.environ, "STRATA_DETERMINISTIC": "1", **env}, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(2400):
        if p.poll() is not None:
            log.seek(0)
            raise SystemExit("the server ended by itself: " + log.read()[-1500:])
        try:
            if ask("/health", timeout=5)[0] == 200:
                return p
        except OSError:
            pass
        time.sleep(0.25)
    raise SystemExit("the server did not get ready")


def stop(p):
    p.terminate()
    try:
        return p.wait(60)
    except subprocess.TimeoutExpired:
        p.kill()
        return "killed"


def kind(name):
    return re.sub(r"^blk\.\d+\.", "blk.N.", name)


def main():
    a = live("")
    print("      ", {k: a.get(k) for k in ("engine", "arch", "layers", "width", "direction_width", "can", "cannot", "file")})
    ok("no key: refused", ask("/live", key=None)[0] == 401)
    ok("a web page: refused", ask("/live", headers={"Origin": "http://127.0.0.1"})[0] == 403)
    answer = text()
    ok("the answer is the one of a server without /live", answer == plain, repr(answer[:60]))
    sure = chances()
    noise = max(apart(sure, chances()) for _ in range(4))
    text()
    noise = max(noise, apart(sure, chances()))
    live("/restore", {})                       # changes nothing here, but what is kept is dropped
    noise = max(noise, apart(sure, chances()))
    ok("the same question gives the same numbers, whatever was asked before it", noise < 1e-3, f"apart by up to {noise:.4f}")
    enough = max(noise * 4, 0.01)
    tensors = live("/tensors")["tensors"]
    fixed = {}
    for t in tensors:
        if not t["changeable"]:
            fixed.setdefault(t["why"], []).append(kind(t["name"]))
    print("       tensors:", len(tensors), "stored as", sorted({t["stored"] for t in tensors}))
    for why, names in fixed.items():
        print(f"       not changeable ({len(names)}): {why}: {', '.join(sorted(set(names))[:12])}")
    t0 = time.time()
    c = live("/check", {})
    ok("the model is the file's", c["rows_changed"] == 0 and c["rows_wrong"] == 0, f"{c['rows_as_in_the_file']} rows in {time.time() - t0:.1f} s")

    # ---- one matrix of every kind
    middle = a["layers"] // 2
    chosen = {}
    for t in tensors:
        if t["changeable"]:
            best = chosen.get(kind(t["name"]))
            if best is None or abs(t["layer"] - middle) < abs(best["layer"] - middle):
                chosen[kind(t["name"])] = t
    # The matrices of the indexer pick the parts of a long text that are looked at, so a short one is the same without them.
    picks = [t for t in chosen.values() if ".indexer." in t["name"]]
    much = " ".join(f"{i}. The {('red', 'old', 'tall', 'quiet', 'far')[i % 5]} house number {i * 37 % 1000} is home to {i * 91 % 700} birds." for i in range(o.long)) + " How many birds live in house number 185?"
    long_sure = chances(much) if picks else None
    silent = []
    for t in chosen.values():
        body = dict(name=t["name"], op="multiply", value=-1)
        if t["name"] == "token_embd.weight":
            ids = ask("/tokenize", dict(content=" France"))[1]["tokens"]
            body.update(first=ids[0], count=1)
        s, r = ask("/live/change", body)
        if s != 200:
            ok(f"{t['name']} ({t['stored']}) is changed", False, r)
            continue
        text_of, was = (much, long_sure) if t in picks else (QUESTION, sure)
        moved = apart(was, chances(text_of))
        live("/undo", {})
        back = apart(was, chances(text_of))
        if moved <= enough:
            silent.append(t["name"])
        ok(f"{t['name']} ({t['stored']}, {t['rows']} x {t['cols']})", moved > enough and back <= enough, f"moved by {moved:.3f}, after undo {back:.4f}")
    c = live("/check", {})
    ok("after all of it the model is the file's", c["rows_changed"] == 0 and c["rows_wrong"] == 0 and live("")["changed_rows"] == 0, c)
    ok("... and so is its answer", text() == answer)
    if silent:
        print("       without effect:", ", ".join(silent))

    # ---- any change taken out from under the others: one matrix of each form numbers are stored in, the smallest there is
    forms = {}
    for t in tensors:
        if t["changeable"] and t["mats"] == 1 and t["rows"] >= 16 and t["cols"] >= 32 and (t["stored"] not in forms or t["bytes"] < forms[t["stored"]]["bytes"]):
            forms[t["stored"]] = t
    for t in forms.values():
        print("       stored as", t["stored"])
        any_order(t["name"], t["rows"], t["cols"])
    ok("... and the answer is the file's again", apart(sure, chances()) <= enough and text() == answer)

    # ---- one direction of what a matrix writes, and the changes set aside for a comparison
    t = next(x for x in tensors if x["changeable"] and x["layer"] == middle and x["name"].endswith(("attn_output.weight", "ssm_out.weight")))
    R = t["rows"]
    d = [((i * 7919) % 101 - 50) / 50 for i in range(R)]
    size = sum(x * x for x in d) ** 0.5

    def along():
        m = rows(t["name"], 0, R)
        return sum(sum(d[r] * m[r][c] for r in range(R)) ** 2 for c in range(0, t["cols"], 16)) ** 0.5 / size
    was, before = along(), rows(t["name"], 0, R)
    live("/project", dict(name=t["name"], direction=base64.b64encode(struct.pack(f"<{R}f", *d)).decode(), value=-1))
    left = along()
    after = rows(t["name"], 0, R)
    size_of = lambda m: sum(x * x for row in m for x in row[::16]) ** 0.5
    moved = size_of([[x - y for x, y in zip(a, b)] for a, b in zip(after, before)]) / size_of(before)
    ok("a direction is taken out of a matrix", left < 0.2 * was and moved < 0.2, f"{was:.4f} became {left:.4f}, and the matrix moved by {moved:.4f} of its size")
    live("/change", dict(name=t["name"], op="multiply", value=-1))
    changed, n0 = chances(), live("")["changed_rows"]
    ok("set aside, the model answers as the file's", live("/aside", dict(on=True))["changed_rows"] == n0 and apart(sure, chances()) <= enough)
    ok("... and is not changed meanwhile", ask("/live/undo", {})[0] == 409)
    live("/aside", dict(on=False))
    ok("... and brought back it is the changed one again", apart(changed, chances()) <= enough and live("")["changed_rows"] == n0)
    live("/restore", {})

    # ---- one expert, on the card or not
    e = next((t for t in tensors if t["name"] == f"blk.{middle}.ffn_down_exps.weight" and t["changeable"]), None)
    if e and a["can"].count("trace"):
        per = e["rows"] // e["mats"]
        used = live("/trace", dict(messages=says(), enable_thinking=False))["layers"][middle]["experts"]
        x = used[0][0]
        live("/change", dict(name=e["name"], first=x * per, count=per, op="multiply", value=-3))
        ok("one expert the text uses", apart(sure, chances()) > enough, f"expert {x} of layer {middle}")
        was = rows(e["name"], (x + 1) * per - 1, 2)
        file = rows(e["name"], (x + 1) * per - 1, 2, "file")
        ok("... and not the one after it", was[1] == file[1] and was[0] != file[0])
        live("/restore", {})

    # ---- a change waits for the answer under way
    long, got = text(LONG, 160), {}
    th = threading.Thread(target=lambda: got.update(a=text(LONG, 160), t=time.time()))
    th.start()
    time.sleep(0.3)
    live("/change", dict(name=next(iter(chosen.values()))["name"], op="multiply", value=1))
    t1 = time.time()
    th.join()
    ok("a change waits for the answer under way", t1 >= got["t"] - 0.05 and got["a"][:40] == long[:40])
    live("/restore", {})

    # ---- what the model would say after each layer
    if "trace" in a["can"]:
        t = live("/trace", dict(messages=says(), enable_thinking=False, words=3, follow=["Paris", "The"], states=True))
        last, said = t["layers"][-1]["words"][0], t["answer"]["words"][0]
        first = text(n=1)
        ok("a trace ends with the word the model says", said["text"] == first and last["id"] == said["id"], f"{said['text']!r} {said['p']:.3f}")
        print("       where the word appears:", " ".join(f"{x['layer']}:{x['follow'][0]['rank']}" for x in t["layers"]))
        ok("a trace of the same text again says the same", live("/trace", dict(messages=says(), enable_thinking=False, words=3))["answer"]["words"][0]["text"] == first)
        W = a["width"]
        ok("every layer's state is given", all(len(base64.b64decode(x["state"])) == 4 * W and x["size"] > 0 for x in t["layers"]) and len({x["state"] for x in t["layers"]}) == a["layers"])
    if "direction" in a["can"]:
        D = a["direction_width"]
        size = t["layers"][middle]["size"] / (W ** 0.5)
        d = base64.b64encode(struct.pack(f"<{D}f", *(size * (1 if i % 3 else -2) for i in range(D)))).decode()
        live("/direction", dict(layer=middle, scale=2, direction=d))
        ok("a direction changes the answer", apart(sure, chances()) > enough and text() != answer and len(live("")["directions"]) == 1)
        live("/direction", dict(scale=0))
        ok("... and is taken away", apart(sure, chances()) <= enough and text() == answer and live("")["directions"] == [])


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("run")
ap.add_argument("--engine")
ap.add_argument("--long", type=int, default=400, help="sentences in the long text, which must be longer than what the indexer of the model picks")
o = ap.parse_args()
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    PORT = s.getsockname()[1]
with tempfile.TemporaryDirectory() as tmp:
    DIR = Path(tmp)
    cfg = json.loads(Path(o.run).read_text())
    cfg.update(port=PORT, log=str(DIR / "engine.log"), cwd=str(TERMINAL), **({"exe": o.engine} if o.engine else {}))
    (DIR / "run.json").write_text(json.dumps(cfg))
    p = start({})
    try:
        ok("without a key in the environment there is no /live", ask("/live")[0] == 404)
        plain = text()
    finally:
        stop(p)
    p = start({"LIVE_WEIGHTS_KEY": KEY})
    try:
        main()
    except BaseException:
        print((DIR / "engine.log").read_text(errors="replace")[-3000:])
        raise
    finally:
        code = stop(p)
    ok("the server ends when it is told to", code in (0, -15), code)
print("all right" if not bad else f"{bad} WRONG")
sys.exit(bad > 0)
