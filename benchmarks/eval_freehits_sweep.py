#!/usr/bin/env python3
"""Evaluate FreeHits (Idea 3) on Hand schedule at 10GB k=0.60, 8GB k=0.50, 10GB k=0.50 + 50/50 blended sensitivity schedule."""
import json, subprocess, sys
from pathlib import Path
import numpy as np

EVAL = "/workspace/local-giant-llm/subexpert-ssd/benchmarks/eval_idea2_idea3.py"

def make_hand(target):
    k = np.full(48, target, dtype=np.float32)
    hi = np.clip([target+0.45, target+0.35, target+0.25, target+0.20, target+0.20, target+0.35], 0.1, 1.0)
    k[0], k[1], k[2], k[3], k[46], k[47] = hi
    excess = float((k[0]+k[1]+k[2]+k[3]+k[46]+k[47]) - 6.0 * target)
    k[4:46] = target - excess / 42.0
    return k

def run_one(label, arr, cache_mb, free_hits):
    import os
    env = os.environ.copy()
    env["SMOE_FREE_HITS"] = "1" if free_hits else "0"
    env["SMOE_Q8_ATTN"] = "1"
    env["OMP_NUM_THREADS"] = "8"
    cmd = [sys.executable, EVAL, "--child", "--label", label, "--cache-mb", str(cache_mb), "--arr-json", json.dumps(arr.tolist())]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith("RESULT|"):
            print(line, flush=True)
            p = line.split("|")
            return {"label": p[1], "ppl": float(p[2]), "delta_pct": p[3], "sec": float(p[4].rstrip("s"))}
    print(f"ERR [{label}]: {r.stderr[-300:]}", flush=True)
    return {"label": label, "error": r.stderr[-300:]}

def main():
    sched = json.loads(Path("/workspace/local-giant-llm/subexpert-ssd/results/v05_json/waterfill_schedules.json").read_text())
    k60_hand = make_hand(0.60)
    k50_hand = make_hand(0.50)
    k60_wf = np.array(sched["k60"], dtype=np.float32)
    # 50/50 gentle blend of Hand + Waterfill, clamped to [0.35, 1.0] and mean-normalized to 0.60
    k60_blend = np.clip(0.5 * k60_hand + 0.5 * k60_wf, 0.35, 1.0).astype(np.float32)

    out = []
    out.append(run_one("Idea3_Hand_k0.60_FreeHits_10GB(2400MB)", k60_hand, 2400, True))
    out.append(run_one("Idea3_Hand_k0.50_FreeHits_8GB(600MB)", k50_hand, 600, True))
    out.append(run_one("Idea3_Hand_k0.50_FreeHits_10GB(2400MB)", k50_hand, 2400, True))
    out.append(run_one("Idea2b_Blend5050_k0.60_CacheFree", k60_blend, 5000, False))
    Path("/workspace/local-giant-llm/subexpert-ssd/results/v05_json/idea3_freehits_ppl.json").write_text(json.dumps(out, indent=2))
    print("DONE_FREEHITS_SWEEP", flush=True)

if __name__ == "__main__":
    main()
