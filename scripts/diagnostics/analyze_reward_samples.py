import json, sys

path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/reward_samples.jsonl"
lines = open(path).readlines()
samples = [json.loads(l) for l in lines]
print(f"Total: {len(samples)}")

totals = [s["total"] for s in samples]
fmts = [s["format"] for s in samples]
cors = [s["correctness"] for s in samples]
print(f"Reward  min={min(totals):.4f}  max={max(totals):.4f}  mean={sum(totals)/len(totals):.4f}")
print(f"Format  min={min(fmts):.4f}  max={max(fmts):.4f}  mean={sum(fmts)/len(fmts):.4f}")
print(f"Correct min={min(cors):.4f}  max={max(cors):.4f}  mean={sum(cors)/len(cors):.4f}")
print(f"Nonzero reward samples: {sum(1 for t in totals if t > 0.01)}/{len(totals)}")
print(f"Nonzero correctness:    {sum(1 for c in cors if c > 0.01)}/{len(cors)}")

samples.sort(key=lambda x: -x["total"])

for label, items in [("TOP", samples[:3]), ("ZERO", samples[-2:])]:
    for i, s in enumerate(items):
        print(f"\n===== {label} {i+1}: total={s['total']:.4f} fmt={s['format']:.4f} cor={s['correctness']:.4f} len={s['sol_len']} =====")
        print("HEAD:", repr(s["sol_head"][:200]))
        print("TAIL:", repr(s["sol_tail"][-300:]))
        print("GT:  ", repr(s["gt"][:200]))
