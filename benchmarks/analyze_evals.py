#!/usr/bin/env python3
"""Analyze MMLU and GSM8K evaluation outputs, compute paired deltas vs llama.cpp, and write RESULTS_EVALS.md."""
import json
import math
from pathlib import Path

EVAL_DIR = Path("/workspace/local-giant-llm/subexpert-ssd/results/evals")
OUT_MD = Path("/workspace/local-giant-llm/subexpert-ssd/benchmarks/RESULTS_EVALS.md")
OUT_JSON = EVAL_DIR / "paired_summary.json"

CONFIGS = [
    ("llama_q4",       "llama.cpp Q4_0 (reference)",                     "Full Q4_0 (mmap, no pruning)"),
    ("np_k100_sanity", "NeuronPager k=1.00 (sanity check)",              "Q4 gate, k=1.00, cache=5000 MB"),
    ("np_v5_10g",      "NeuronPager v0.5 10 GB (best)",                  "Q4 gate, k=0.50, FH_MAX=0.50, cache=2400 MB"),
    ("np_v5_8g",       "NeuronPager v0.5 8 GB",                          "Q4 gate, k=0.50, FH=unlim, cache=450 MB"),
    ("np_g3_8g",       "NeuronPager G3 8 GB (2-bit gate selector)",      "Q2_1_G64 gate + SSD Q4_0 gate, k=0.50, FH_MAX=0.50, cache=2600 MB"),
]

def wilson_ci(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)

def exact_mcnemar_p(b: int, c: int) -> float:
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(m, i) for i in range(k + 1)) * (0.5 ** m)
    return min(1.0, 2.0 * tail)

def paired_stats(base_recs: dict, cfg_recs: dict, is_mmlu: bool = False):
    common = sorted(set(base_recs.keys()) & set(cfg_recs.keys()))
    n = len(common)
    if n == 0:
        return None
    both_right = cfg_only = base_only = both_wrong = pred_agree = 0
    for idx in common:
        br = int(base_recs[idx]["correct"])
        cr = int(cfg_recs[idx]["correct"])
        if br and cr:
            both_right += 1
        elif cr and not br:
            cfg_only += 1
        elif br and not cr:
            base_only += 1
        else:
            both_wrong += 1
        if is_mmlu and base_recs[idx].get("pred") == cfg_recs[idx].get("pred"):
            pred_agree += 1
    base_k = both_right + base_only
    cfg_k = both_right + cfg_only
    delta = (cfg_only - base_only) / n
    var_num = (cfg_only + base_only) - ((cfg_only - base_only) ** 2) / n
    se = math.sqrt(max(0.0, var_num)) / n
    z = 1.959963984540054
    out = {
        "n_paired": n,
        "base_correct": base_k,
        "base_acc": base_k / n,
        "cfg_correct": cfg_k,
        "cfg_acc": cfg_k / n,
        "delta": delta,
        "delta_ci95_low": delta - z * se,
        "delta_ci95_high": delta + z * se,
        "both_right": both_right,
        "cfg_only_right": cfg_only,
        "base_only_right": base_only,
        "both_wrong": both_wrong,
        "correctness_agreement": (both_right + both_wrong) / n,
        "mcnemar_p": exact_mcnemar_p(cfg_only, base_only),
    }
    if is_mmlu:
        out["pred_agreement"] = pred_agree / n
    return out

def load_jsonl(path: Path):
    if not path.exists():
        return None
    recs = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            r = json.loads(line)
            recs[int(r["idx"])] = r
    return recs

def analyze_bench(prefix: str, is_mmlu: bool):
    base_recs = load_jsonl(EVAL_DIR / f"{prefix}_llama_q4.jsonl")
    rows = []
    for key, label, desc in CONFIGS:
        sum_path = EVAL_DIR / f"{prefix}_{key}_summary.json"
        jsonl_path = EVAL_DIR / f"{prefix}_{key}.jsonl"
        recs = load_jsonl(jsonl_path)
        if not sum_path.exists() or not recs:
            rows.append({"key": key, "label": label, "desc": desc, "complete": False})
            continue
        summ = json.loads(sum_path.read_text())
        k = sum(int(r["correct"]) for r in recs.values())
        n = len(recs)
        lo, hi = wilson_ci(k, n)
        paired = paired_stats(base_recs, recs, is_mmlu=is_mmlu) if (base_recs and key != "llama_q4") else None
        rows.append({
            "key": key, "label": label, "desc": desc, "complete": True,
            "n": n, "correct": k, "accuracy": k / n, "ci95_low": lo, "ci95_high": hi,
            "summary": summ, "paired_vs_llama": paired,
        })
    return rows

def fmt_pct(x: float) -> str:
    return f"{x*100:.2f}%"

def fmt_delta(p: dict) -> str:
    d, lo, hi = p["delta"] * 100, p["delta_ci95_low"] * 100, p["delta_ci95_high"] * 100
    return f"{d:+.2f} pp [{lo:+.2f}, {hi:+.2f}] (p={p['mcnemar_p']:.3f})"

def main():
    mmlu_rows = analyze_bench("mmlu", is_mmlu=True)
    gsm_rows = analyze_bench("gsm8k", is_mmlu=False)
    payload = {
        "model": "Qwen3-30B-A3B-Instruct-2507 (Q4_0)",
        "subsets": {
            "mmlu": {"file": "data/mmlu_strat228_seed0.json", "n_full": 228, "n_sanity": 57, "seed": 0},
            "gsm8k": {"file": "data/gsm8k_100_seed0.json", "n_full": 100, "n_sanity": 25, "seed": 0},
        },
        "mmlu": mmlu_rows,
        "gsm8k": gsm_rows,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print("=== MMLU ===")
    for r in mmlu_rows:
        if r["complete"]:
            p = r["paired_vs_llama"]
            ds = fmt_delta(p) if p else "reference"
            extra = f" | pred_agree={fmt_pct(p['pred_agreement'])}" if p else ""
            print(f"  {r['key']:15s}: {r['correct']:3d}/{r['n']:3d} = {fmt_pct(r['accuracy'])} [{fmt_pct(r['ci95_low'])}, {fmt_pct(r['ci95_high'])}] | {ds}{extra}")
        else:
            print(f"  {r['key']:15s}: PENDING")
    print("=== GSM8K ===")
    for r in gsm_rows:
        if r["complete"]:
            p = r["paired_vs_llama"]
            ds = fmt_delta(p) if p else "reference"
            print(f"  {r['key']:15s}: {r['correct']:3d}/{r['n']:3d} = {fmt_pct(r['accuracy'])} [{fmt_pct(r['ci95_low'])}, {fmt_pct(r['ci95_high'])}] | {ds}")
        else:
            print(f"  {r['key']:15s}: PENDING")

if __name__ == "__main__":
    main()
