import json, sys, collections
for tag in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f"/mnt/terrabyte/ai/autumn_conditioning_dev/qwen4loop/results/{tag}.jsonl")]
    by = collections.defaultdict(list)
    for r in rows: by[r["set"] if r["set"] != "HumanEval" else "he"].append(r); by["ALL"].append(r)
    print(f"== {tag}  ({len(rows)} items)")
    for k, v in sorted(by.items()):
        n = len(v); print(f"  {k:8s} n={n:3d} acc={sum(x['ok'] for x in v)/n:.3f} think={sum(x['reasoning'] for x in v)/n:7.0f} answer={sum(x['answer_tokens'] for x in v)/n:6.0f} total={sum(x['completion'] for x in v)/n:7.0f} secs={sum(x['secs'] for x in v)/n:5.1f} trunc={sum(x['finish']!='stop' for x in v)}")
