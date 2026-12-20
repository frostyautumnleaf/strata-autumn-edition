"""regrade.py TAG... : grade the stored answers again (after a checker fix) and keep the first grading as ok_orig."""
import json, sys, os
sys.argv_saved = sys.argv; sys.argv = ["x"]
src = open(os.path.dirname(os.path.abspath(__file__)) + "/evalrun.py").read().replace("\nmain()\n", "\n")
ns = {"__name__": "evalrun", "__file__": os.path.abspath("evalrun.py")}; exec(compile(src, "evalrun.py", "exec"), ns)
sets = ns["load_sets"](["blender"]); items = {i["id"]: i for s in sets.values() for i in s}
for tag in sys.argv_saved[1:]:
    p = os.path.dirname(os.path.abspath(__file__)) + f"/results/{tag}.jsonl"; rows = [json.loads(l) for l in open(p)]; ch = 0
    for r in rows:
        if r["id"] in items and r["finish"] == "stop":
            ok, why = ns["grade"](items[r["id"]], r["content"])
            if bool(ok) != r["ok"]: ch += 1; r.setdefault("ok_orig", r["ok"])
            r["ok"], r["why"] = bool(ok), why
    open(p, "w").write("".join(json.dumps(r) + "\n" for r in rows)); print(tag, "changed", ch)
