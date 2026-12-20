"""make_report.py -> markdown tables from results/*.jsonl (mixed sets 'main' runs vs A_t1, hard-coding 'lcb' runs vs L_A_high)."""
import json, os, sys
R = os.path.dirname(os.path.abspath(__file__)) + "/results/"
def load(t):
    p = R + t + ".jsonl"
    return {json.loads(l)["id"]: json.loads(l) for l in open(p)} if os.path.exists(p) else None
def row(name, run, base):
    ids = [i for i in run if i in base]
    if not ids: return None
    n = len(ids); f = lambda d, k: sum(d[i][k] for i in ids) / n
    acc = sum(run[i]["ok"] for i in ids) / n; acc0 = sum(base[i]["ok"] for i in ids) / n
    th, th0 = f(run, "reasoning"), f(base, "reasoning"); to, to0 = f(run, "completion"), f(base, "completion"); s, s0 = f(run, "secs"), f(base, "secs")
    return f"| {name} | {n} | {100*acc:.1f}% ({100*(acc-acc0):+.1f}) | {th:.0f} ({100*(th/max(th0,1e-9)-1):+.0f}%) | {to:.0f} ({100*(to/max(to0,1e-9)-1):+.0f}%) | {s:.1f} ({100*(s/max(s0,1e-9)-1):+.0f}%) |"
def table(title, base_tag, runs):
    base = load(base_tag); print(f"\n### {title}\n\n| run | items | accuracy (pts vs base) | thinking tokens (vs base) | total tokens (vs base) | seconds per item (vs base) |\n|---|---|---|---|---|---|")
    for name, tag in runs:
        r = load(tag)
        if r:
            line = row(name, r, base)
            if line: print(line)
MAIN = [("baseline: high effort, one pass", "A_t1"), ("effort off", "H_t1_off"), ("effort low", "F_t1_low"), ("Loop (2 passes)", "B_t2"), ("budget 2000", "M_t1_bud2000"), ("Loop + budget 2000", "N_t2_bud2000"),
        ("effort low + budget 800", "J_t1_low_bud800"), ("effort low + efficient prompt", "I_t1_low_eff"), ("Loop + effort low", "E_t2_low")]
LCB = [("baseline: high effort, one pass", "L_A_high"), ("effort low", "L_F_low"), ("budget 2000", "L_G_bud2000"), ("budget 1000", "L_M_bud1000"), ("Loop (2 passes)", "L_B_t2_high"),
       ("Loop + budget 2000", "L_K_t2_bud2000"), ("Loop + budget 1500", "L_Q_t2_bud1500"), ("Loop + budget 1000", "L_P_t2_bud1000"), ("effort off", "L_H_off")]
table("Mixed sets (HumanEval 82, MBPP 50, Blender 33, GSM8K 30, MATH 30)", "A_t1", MAIN)
table("Hard coding (LiveCodeBench v6 additions: 10 easy, 14 medium, 8 hard)", "L_A_high", LCB)
