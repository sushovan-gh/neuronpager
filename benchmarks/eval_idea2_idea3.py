#!/usr/bin/env python3
"""Evaluate Idea 2 (Calibration-Driven Waterfill Schedule) & Idea 3 (Zero-I/O Cache-Resident Tail Inclusion)."""
import ctypes, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

def run_child(label: str, arr_list: list[float], cache_mb: int, free_hits: bool) -> dict:
    env = os.environ.copy()
    env["SMOE_FREE_HITS"] = "1" if free_hits else "0"
    env["SMOE_Q8_ATTN"] = "1"
    env["OMP_NUM_THREADS"] = "8"
    cmd = [
        sys.executable, __file__, "--child",
        "--label", label,
        "--cache-mb", str(cache_mb),
        "--arr-json", json.dumps(arr_list),
    ]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"ERR [{label}]: {r.stderr[-400:]}", flush=True)
        return {"label": label, "error": r.stderr[-400:]}
    for line in r.stdout.splitlines():
        if line.startswith("RESULT|"):
            print(line, flush=True)
            parts = line.split("|")
            return {"label": parts[1], "ppl": float(parts[2]), "delta_pct": parts[3], "sec": float(parts[4].rstrip("s"))}
    return {"label": label, "error": "no result line"}

def child_main(label: str, cache_mb: int, arr_list: list[float]):
    from transformers import AutoTokenizer
    lib = ctypes.CDLL("/workspace/local-giant-llm/subexpert-ssd/neuronpager/libneuronpager_qwen3.so")
    lib.qwen3_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.qwen3_create.restype = ctypes.c_void_p
    lib.qwen3_set_layer_keeps.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.qwen3_eval_ppl_half.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int]
    lib.qwen3_eval_ppl_half.restype = ctypes.c_double
    lib.qwen3_destroy.argtypes = [ctypes.c_void_p]

    smoe_dir = "/workspace/local-giant-llm/models/qwen3-30b-smoe"
    tok = AutoTokenizer.from_pretrained(smoe_dir)
    wt = Path("/workspace/local-giant-llm/data/wikitext2_test_eval.txt").read_text(encoding="utf-8")
    wids = np.array(tok.encode(wt)[:2048], dtype=np.int32)
    arr = np.array(arr_list, dtype=np.float32)

    eng = lib.qwen3_create(smoe_dir.encode(), 512, cache_mb, 0, 0, 1)
    lib.qwen3_set_layer_keeps(eng, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    t0 = time.perf_counter()
    p = lib.qwen3_eval_ppl_half(eng, wids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(wids), 256)
    dt = time.perf_counter() - t0
    lib.qwen3_destroy(eng)
    print(f"RESULT|{label}|{p:.4f}|{(p-9.242)/9.242*100:+.2f}%|{dt:.1f}s", flush=True)

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--label", default="")
    ap.add_argument("--cache-mb", type=int, default=5000)
    ap.add_argument("--arr-json", default="[]")
    args = ap.parse_args()
    if args.child:
        child_main(args.label, args.cache_mb, json.loads(args.arr_json))
        return

    sched = json.loads(Path("/workspace/local-giant-llm/subexpert-ssd/results/v05_json/waterfill_schedules.json").read_text())
    k60, k65 = sched["k60"], sched["k65"]

    # Also test hand-written adaptive k=0.60 with FreeHits for clean ablation
    k_hand = np.full(48, 0.60, dtype=np.float32)
    hi = np.clip([0.60+0.45, 0.60+0.35, 0.60+0.25, 0.60+0.20, 0.60+0.20, 0.60+0.35], 0.1, 1.0)
    k_hand[0], k_hand[1], k_hand[2], k_hand[3], k_hand[46], k_hand[47] = hi
    excess = float((k_hand[0]+k_hand[1]+k_hand[2]+k_hand[3]+k_hand[46]+k_hand[47]) - 6.0 * 0.60)
    k_hand[4:46] = 0.60 - excess / 42.0

    results = []
    results.append(run_child("Idea2_Waterfill_k0.60_CacheFree", k60, 5000, False))
    results.append(run_child("Idea2_Waterfill_k0.65_CacheFree", k65, 5000, False))
    results.append(run_child("Idea2+3_Waterfill_k0.60_FreeHits_8GB(600MB)", k60, 600, True))
    results.append(run_child("Idea2+3_Waterfill_k0.60_FreeHits_10GB(2400MB)", k60, 2400, True))
    results.append(run_child("Idea3_Hand_k0.60_FreeHits_8GB(600MB)", k_hand.tolist(), 600, True))
    Path("/workspace/local-giant-llm/subexpert-ssd/results/v05_json/idea2_idea3_ppl.json").write_text(json.dumps(results, indent=2))
    print("DONE_IDEA2_IDEA3", flush=True)

if __name__ == "__main__":
    main()
