"""evalrun.py --tag TAG [--extra JSON] [--system TEXT|@file] [--sets he,mbpp,blender,gsm,math] [--limit N]
Samples from the local server (port 18770), grades, records reasoning/completion tokens and seconds into results/TAG.jsonl (resumable)."""
import argparse, json, os, re, subprocess, sys, tempfile, time, urllib.request, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
DATA = os.environ.get("QWEN4_EVAL_DATA", HERE + "/data") + "/"
URL = os.environ.get("QWEN4_EVAL_URL", "http://127.0.0.1:18770/v1/chat/completions")

def load_sets(names):
    sets = {}
    if "he" in names:
        rows = [json.loads(l) for l in open(DATA + "HumanEval.jsonl")][::2]
        sets["he"] = [{"id": r["task_id"], "kind": "he", "r": r, "prompt": "Complete the following Python function. Reply with the complete function (including the signature and any imports it needs) in one ```python code block.\n\n```python\n" + r["prompt"] + "```"} for r in rows]
    if "mbpp" in names:
        rows = [json.loads(l) for l in open(DATA + "mbpp.jsonl")]
        rows = [r for r in rows if 11 <= r["task_id"] <= 510][::10]
        sets["mbpp"] = [{"id": f"mbpp-{r['task_id']}", "kind": "mbpp", "r": r, "prompt": r["text"] + " Your code should pass these tests:\n\n" + "\n".join(r["test_list"]) + "\n\nReply with the code in one ```python code block."} for r in rows]
    if "blender" in names:
        from blender_tasks import T
        sets["blender"] = [{"id": "blender-" + t["id"], "kind": "blender", "tid": t["id"], "prompt": t["prompt"]} for t in T]
    if "gsm" in names:
        rows = [json.loads(l) for l in open(DATA + "gsm8k_test.jsonl")][100:130]
        sets["gsm"] = [{"id": f"gsm-{i}", "kind": "num", "gold": r["answer"].split("####")[-1].strip().replace(",", ""), "prompt": r["question"] + "\n\nSolve it, then end your reply with a line of the form 'Final answer: <number>'."} for i, r in enumerate(rows)]
    if "math" in names:
        rows = [json.loads(l) for l in open(DATA + "math500.jsonl")][300:330]
        sets["math"] = [{"id": f"math-{i}", "kind": "math", "gold": r["answer"], "prompt": r["problem"] + "\n\nPut your final answer in \\boxed{}."} for i, r in enumerate(rows)]
    if "lcb" in names:
        sets["lcb"] = load_lcb()
    return sets

def _plain_str_loads(b):
    import pickle, io
    class U(pickle.Unpickler):
        def find_class(self, module, name):
            raise pickle.UnpicklingError("only plain strings are read from the dataset")
    return U(io.BytesIO(b)).load()

def lcb_tests(r):
    import base64, zlib
    tests = json.loads(r["public_test_cases"])
    try:
        priv = json.loads(_plain_str_loads(zlib.decompress(base64.b64decode(r["private_test_cases"]))))
    except Exception:
        priv = []
    return tests + priv

def load_lcb():
    rows = [json.loads(l) for l in open(DATA + "lcb_test6.jsonl")]
    pick = []
    for diff, n in (("easy", 10), ("medium", 14), ("hard", 8)):
        pick += [r for r in rows if r["difficulty"] == diff][::max(1, len([x for x in rows if x["difficulty"] == diff]) // n)][:n]
    out = []
    for r in pick:
        meta = json.loads(r["metadata"] or "{}")
        if r["starter_code"].strip():
            fmt = "You will use the following starter code to write the solution to the problem and enclose your code within delimiters.\n```python\n" + r["starter_code"] + "\n```"
        else:
            fmt = "Read the inputs from stdin, solve the problem and write the answer to stdout. Enclose your code within delimiters (one ```python code block)."
        out.append({"id": "lcb-" + r["question_id"], "kind": "lcb", "r": r, "meta": meta, "diff": r["difficulty"],
                    "prompt": "### Question:\n" + r["question_content"] + "\n\n### Format:\n" + fmt + "\n\n### Answer: (use the provided format with backticks)\n"})
    return out

def grade_lcb(it, code):
    r = it["r"]; tests = lcb_tests(r)
    if not tests: return False, "no tests"
    tests = tests[:40]
    with tempfile.TemporaryDirectory(dir="/tmp") as d:
        sol = d + "/sol.py"; open(sol, "w").write(code)
        for i, t in enumerate(tests):
            if t.get("testtype") == "functional":
                fn = it["meta"].get("func_name")
                runner = ("import json,sys\nsys.setrecursionlimit(100000)\nfrom sol import *\n"
                          f"args=[json.loads(l) for l in {t['input']!r}.split(chr(10)) if l.strip()]\n"
                          f"out=Solution().{fn}(*args)\nprint(json.dumps(out))\n")
                open(d + "/run.py", "w").write(runner); cmd = [sys.executable, d + "/run.py"]; stdin = ""
            else:
                cmd = [sys.executable, sol]; stdin = t["input"]
            try:
                p = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=8, cwd=d)
            except subprocess.TimeoutExpired:
                return False, f"test {i}: timeout"
            if p.returncode != 0: return False, f"test {i}: runtime error " + p.stderr[-120:]
            want = t["output"].strip(); got = p.stdout.strip()
            if t.get("testtype") == "functional":
                try:
                    if json.loads(got) != json.loads(want): return False, f"test {i}: wrong answer"
                except Exception:
                    return False, f"test {i}: unreadable output"
            elif got.split() != want.split():
                return False, f"test {i}: wrong answer"
    return True, f"{len(tests)} tests"


def _num(s):
    s = s.replace(",", "").replace("$", "").strip().rstrip(".")
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    return m[-1] if m else None

def _boxed(s):
    i = s.rfind("\\boxed{")
    if i < 0: return None
    i += 7; d = 1; j = i
    while j < len(s) and d:
        d += (s[j] == "{") - (s[j] == "}"); j += 1
    return s[i:j - 1]

def _norm(a):
    a = a.strip().replace("\\left", "").replace("\\right", "").replace("\\!", "").replace("\\,", "").replace("\\ ", "")
    a = a.replace("dfrac", "frac").replace("tfrac", "frac").replace("^\\circ", "").replace("^{\\circ}", "").replace("\\%", "").replace("$", "")
    a = re.sub(r"\\text\{([^}]*)\}", r"\1", a)
    a = re.sub(r"\s+", "", a).rstrip(".")
    return a[:-2] if a.endswith(".0") else a

def grade_answer(kind, gold, content):
    """'num' (GSM8K: the last number after 'Final answer:') or 'math' (the last \\boxed{} answer, normalized)."""
    if kind == "num":
        m = re.findall(r"[Ff]inal answer:?\s*(.*)", content)
        got = _num(m[-1]) if m else _num(content[-200:])
        try:
            return got is not None and abs(float(got) - float(gold)) < 1e-6
        except ValueError:
            return False
    b = _boxed(content)
    return b is not None and _norm(b) == _norm(gold)

def code_of(text):
    blocks = re.findall(r"```(?:python|py|Python)?\s*\n(.*?)```", text, re.S)
    return blocks[-1] if blocks else None

def run_py(src, timeout=20):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, dir="/tmp") as f:
        f.write(src); fn = f.name
    try:
        r = subprocess.run([sys.executable, fn], capture_output=True, text=True, timeout=timeout)
        return r.returncode == 0, (r.stderr or r.stdout)[-200:]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        os.unlink(fn)

def grade(it, content):
    k = it["kind"]
    if k in ("he", "mbpp", "blender", "lcb"):
        code = code_of(content or "")
        if not code: return False, "no code block"
        if k == "lcb": return grade_lcb(it, code)
        if k == "he":
            r = it["r"]; return run_py(code + "\n\n" + r["test"] + f"\n\ncheck({r['entry_point']})\n")
        if k == "mbpp":
            r = it["r"]; return run_py((r.get("test_setup_code") or "") + "\n" + code + "\n\n" + "\n".join(r["test_list"]) + "\n")
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, dir="/tmp") as f:
            f.write(code); fn = f.name
        try:
            r = subprocess.run([os.environ.get("BPY_PYTHON", HERE + "/bpy45env/bin/python"), HERE + "/run_blender.py", fn, it["tid"]], capture_output=True, text=True, timeout=120)
            out = (r.stdout.strip().splitlines() or [""])[-1] or (r.stderr.strip().splitlines() or [""])[-1]
            return r.returncode == 0, out[:300]
        except subprocess.TimeoutExpired:
            return False, "timeout"
        finally:
            os.unlink(fn)
    return bool(grade_answer(k, it["gold"], content or "")), ""

def call(prompt, system, extra, temp, max_tokens):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    body = {"model": "m", "messages": msgs, "max_tokens": max_tokens, "temperature": temp, **extra}
    r = urllib.request.Request(URL, json.dumps(body).encode(), {"content-type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=3600))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--extra", default="{}"); ap.add_argument("--system", default=None)
    ap.add_argument("--sets", default="he,mbpp,blender,gsm,math"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--temp", type=float, default=0.6); ap.add_argument("--max-tokens", type=int, default=7000)
    a = ap.parse_args()
    system = open(a.system[1:]).read().strip() if a.system and a.system.startswith("@") else a.system
    extra = json.loads(a.extra)
    names = a.sets.split(","); sets = load_sets(names)
    order = []
    for i in range(max(len(v) for v in sets.values())):
        for n in names:
            if n in sets and i < len(sets[n]): order.append(sets[n][i])
    if a.limit: order = order[:a.limit]
    os.makedirs(HERE + "/results", exist_ok=True); out = HERE + f"/results/{a.tag}.jsonl"
    done = set()
    if os.path.exists(out): done = {json.loads(l)["id"] for l in open(out)}
    f = open(out, "a"); t0 = time.time(); n = 0
    for it in order:
        if it["id"] in done: continue
        t = time.time()
        try:
            d = call(it["prompt"], system, extra, a.temp, a.max_tokens)
        except Exception as e:
            print("request failed:", e, flush=True); time.sleep(5); continue
        ch = d["choices"][0]; m = ch["message"]; u = d["usage"]; content = m.get("content") or ""
        rt = (u.get("completion_tokens_details") or u.get("completion_details") or {}).get("reasoning_tokens", 0)
        ok, why = grade(it, content) if ch["finish_reason"] == "stop" else (False, "finish=" + ch["finish_reason"])
        rec = {"id": it["id"], "set": it["id"].split("-")[0].split("/")[0], "ok": bool(ok), "why": why, "finish": ch["finish_reason"], "completion": u["completion_tokens"], "reasoning": rt,
               "answer_tokens": u["completion_tokens"] - rt, "secs": round(time.time() - t, 1), "reasoning_text": m.get("reasoning_content") or "", "content": content}
        f.write(json.dumps(rec) + "\n"); f.flush(); n += 1
        print(f"{n} {it['id']} ok={ok} think={rt} total={u['completion_tokens']} {rec['secs']}s  [{why[:70]}]", flush=True)
main()
