"""compare.py BASE TAG...  paired on the ids both runs finished: accuracy, mean thinking tokens, ratio, mean total tokens, mean seconds, per set."""
import os
import json, sys, collections
def load(t): return {json.loads(l)["id"]: json.loads(l) for l in open(os.path.dirname(os.path.abspath(__file__)) + f"/results/{t}.jsonl")}
base = load(sys.argv[1])
for tag in sys.argv[2:]:
    run = load(tag); ids = [i for i in run if i in base]
    if not ids: print(tag, "no common items"); continue
    def agg(sel, d):
        n = len(sel); return (sum(d[i]["ok"] for i in sel) / n, sum(d[i]["reasoning"] for i in sel) / n, sum(d[i]["completion"] for i in sel) / n, sum(d[i]["secs"] for i in sel) / n)
    print(f"== {tag} vs {sys.argv[1]}  ({len(ids)} common items)")
    groups = collections.defaultdict(list)
    for i in ids: groups["ALL"].append(i); groups[run[i]["set"]].append(i)
    for g, sel in sorted(groups.items()):
        a = agg(sel, base); b = agg(sel, run)
        print(f"  {g:8s} n={len(sel):3d}  acc {a[0]:.3f} -> {b[0]:.3f}   think {a[1]:6.0f} -> {b[1]:6.0f} ({100*(b[1]/max(a[1],1e-9)-1):+4.0f}%)   total {a[2]:6.0f} -> {b[2]:6.0f} ({100*(b[2]/max(a[2],1e-9)-1):+4.0f}%)   secs {a[3]:5.1f} -> {b[3]:5.1f}")
    w = sum(1 for i in ids if run[i]["ok"] and not base[i]["ok"]); l = sum(1 for i in ids if base[i]["ok"] and not run[i]["ok"])
    print(f"  items fixed {w}, items broken {l}")
