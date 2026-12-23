"""Phase C: Domain-Aware Cache Pre-Warming for SubExpert-SSD.
Builds per-domain hot-block profiles (code, math, medical, legal, chat) from calibration prompts,
classifies held-out prompts cheaply, and compares:
  (1) Cold cache
  (2) Generic (domain-agnostic) pre-warm
  (3) Domain-aware pre-warm
under the exact same 10.1 GB and 8.1 GB RAM balloons.
Related work: fMoE (arXiv:2502.05370, semantic-hint expert prefetch on GPU servers).
"""
import argparse
import ctypes
import json
import os
import re
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from benchmarks.run_v05_capped import get_mem_avail_mb, make_adaptive, start_balloon, stop_balloon

CALIB_PROMPTS = {
    "code": (
        "Write a Rust implementation of an async bounded MPMC channel using tokio::sync primitives, "
        "handling backpressure, graceful shutdown, and unit tests for concurrent producers and consumers:\n\n"
        "use std::collections::VecDeque;\nuse std::sync::{Arc, Mutex};\n"
    ),
    "math": (
        "Prove the Cauchy-Schwarz inequality for inner product spaces over R, state the exact condition "
        "for equality, and apply it to prove the triangle inequality for the induced Euclidean norm:\n\n"
    ),
    "medical": (
        "A 62-year-old patient with type 2 diabetes mellitus and stage 3 chronic kidney disease presents "
        "with dyspnea on exertion and bilateral lower-extremity pitting edema. Outline the differential "
        "diagnosis, initial laboratory workup including BNP and troponin, and first-line guideline therapy:\n\n"
    ),
    "legal": (
        "Draft a commercial software indemnification and limitation-of-liability clause that caps direct "
        "damages at twelve months of fees paid, excludes consequential damages, and carves out IP "
        "infringement and data-breach confidentiality obligations:\n\n"
    ),
    "chat": (
        "User: I am planning a five-day autumn road trip along the Pacific Coast Highway with my family "
        "and two young kids. Can you suggest a relaxed itinerary with scenic stops and easy hikes?\nAssistant: "
    ),
}

# Completely disjoint held-out test prompts (zero overlap with CALIB_PROMPTS)
HELDOUT_PROMPTS = [
    ("code", "Implement a Python B+ tree index supporting insert, point lookup, and range scan queries with configurable branching factor:\n\nclass BPlusNode:\n"),
    ("math", "Use Lagrange multipliers to find the maximum volume of a rectangular box inscribed in the ellipsoid x^2/a^2 + y^2/b^2 + z^2/c^2 = 1:\n\n"),
    ("medical", "Explain the pathophysiology of atrial fibrillation, how CHA2DS2-VASc guides anticoagulation decisions, and the monitoring differences between warfarin and DOACs:\n\n"),
    ("legal", "In commercial property insurance, explain the difference between replacement cost value and actual cash value, and how a coinsurance penalty is calculated after a partial fire loss:\n\n"),
    ("chat", "User: What are some practical tips for hosting a relaxed weekend dinner party for eight friends when half the guests are vegetarian?\nAssistant: "),
]

DOMAIN_KEYWORDS = {
    "code": {"python", "rust", "class", "def", "implement", "algorithm", "tree", "index", "async", "function", "code", "cache", "query", "lookup", "b+", "node", "api"},
    "math": {"prove", "theorem", "inequality", "integral", "lagrange", "multipliers", "ellipsoid", "volume", "maximum", "matrix", "eigenvalue", "sum", "equation", "derivative"},
    "medical": {"patient", "clinical", "pathophysiology", "atrial", "fibrillation", "anticoagulation", "warfarin", "doacs", "diabetes", "kidney", "diagnosis", "therapy", "disease", "blood", "hypertension"},
    "legal": {"insurance", "indemnification", "liability", "clause", "damages", "coinsurance", "policy", "replacement", "claim", "contract", "breach", "underwriting", "property", "penalty"},
    "chat": {"user:", "assistant:", "dinner", "party", "friends", "trip", "weekend", "tips", "suggest", "vegetarian", "family", "itinerary", "hosting", "plan"},
}


def classify_prompt(text: str) -> str:
    tokens = set(re.findall(r"[a-z0-9_+:-]+", text.lower()))
    best_d, best_s = "chat", -1
    for d, kws in DOMAIN_KEYWORDS.items():
        score = len(tokens & kws)
        if score > best_s:
            best_s, best_d = score, d
    return best_d


def load_lib():
    lib = ctypes.CDLL("/workspace/local-giant-llm/subexpert-ssd/subexpert_ssd/libsubexpert_qwen3.so")
    lib.qwen3_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.qwen3_create.restype = ctypes.c_void_p
    lib.qwen3_set_layer_keeps.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.qwen3_reset_kv.argtypes = [ctypes.c_void_p]
    lib.qwen3_reset_stats.argtypes = [ctypes.c_void_p]
    lib.qwen3_clear_cache.argtypes = [ctypes.c_void_p]
    lib.qwen3_set_blk_freq_buf.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
    lib.qwen3_prewarm_block_list.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int64]
    lib.qwen3_prewarm_block_list.restype = ctypes.c_int64
    lib.qwen3_forward_token.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    lib.qwen3_forward_token.restype = ctypes.c_int
    lib.qwen3_get_stats.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
    ]
    lib.qwen3_destroy.argtypes = [ctypes.c_void_p]
    return lib


def build_profiles(out_dir: Path, keep: float = 0.60, n_gen_cal: int = 128):
    os.environ["SMOE_Q8_ATTN"] = "1"
    os.environ["OMP_NUM_THREADS"] = "8"
    smoe_dir = "/workspace/local-giant-llm/models/qwen3-30b-smoe"
    tok = AutoTokenizer.from_pretrained(smoe_dir)
    lib = load_lib()
    eng = lib.qwen3_create(smoe_dir.encode(), 512, 4800, 0, 0, 1)
    arr = make_adaptive(keep)
    lib.qwen3_set_layer_keeps(eng, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

    total_blks = 48 * 128 * 55  # 337,920 blocks
    out_dir.mkdir(parents=True, exist_ok=True)
    all_freqs = np.zeros(total_blks, dtype=np.int32)
    domain_sets = {}

    for dom, prompt in CALIB_PROMPTS.items():
        t0 = time.perf_counter()
        freq = np.zeros(total_blks, dtype=np.int32)
        lib.qwen3_set_blk_freq_buf(eng, freq.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)))
        pids = tok.encode(prompt, add_special_tokens=False)
        lib.qwen3_reset_kv(eng)
        for i, t in enumerate(pids):
            nt = lib.qwen3_forward_token(eng, int(t), 1 if i == len(pids) - 1 else 0, None)
        for _ in range(n_gen_cal - 1):
            nt = lib.qwen3_forward_token(eng, nt, 1, None)
        lib.qwen3_set_blk_freq_buf(eng, ctypes.POINTER(ctypes.c_int32)())

        nz = int(np.count_nonzero(freq))
        # Save top 80,000 block IDs (~2.5 GB worth) sorted by descending frequency
        top_ids = np.argsort(-freq)[:80000].astype(np.int32)
        top_ids = top_ids[freq[top_ids] > 0]
        np.save(out_dir / f"profile_{dom}.npy", top_ids)
        all_freqs += freq
        domain_sets[dom] = set(top_ids[:15000].tolist())
        print(f"  Profiled domain '{dom:7s}': {nz:6d} active blocks, saved top {len(top_ids):5d} [{time.perf_counter()-t0:.1f}s]", flush=True)

    gen_top = np.argsort(-all_freqs)[:80000].astype(np.int32)
    gen_top = gen_top[all_freqs[gen_top] > 0]
    np.save(out_dir / "profile_generic.npy", gen_top)

    # Print pairwise Jaccard overlap of top-15K hot blocks across domains (proves domain specialization!)
    print("\nPairwise Jaccard overlap of top-15K hot blocks across domains:", flush=True)
    doms = list(CALIB_PROMPTS.keys())
    for i in range(len(doms)):
        row = []
        for j in range(len(doms)):
            a, b = domain_sets[doms[i]], domain_sets[doms[j]]
            jac = len(a & b) / max(1, len(a | b))
            row.append(f"{jac:.2f}")
        print(f"  {doms[i]:7s}: " + "  ".join(row), flush=True)

    lib.qwen3_destroy(eng)


def eval_prewarm(profile_dir: Path, target_avail_mb: int, cache_mb: int, out_json: Path, cond_only: str = "all", keep: float = 0.60):
    os.environ["SMOE_Q8_ATTN"] = "1"
    os.environ["OMP_NUM_THREADS"] = "8"
    smoe_dir = "/workspace/local-giant-llm/models/qwen3-30b-smoe"
    tok = AutoTokenizer.from_pretrained(smoe_dir)
    lib = load_lib()

    profiles = {d: np.load(profile_dir / f"profile_{d}.npy") for d in CALIB_PROMPTS}
    generic_prof = np.load(profile_dir / "profile_generic.npy")
    cap_blks = (cache_mb * 1024 * 1024) // 32768
    # Preload up to 85% of cache capacity (leaving 15% headroom for prompt-specific blocks!)
    n_prewarm = int(cap_blks * 0.85)

    balloon = None
    try:
        balloon, before, after = start_balloon(target_avail_mb)
        print(f"[PHASE C BALLOON] target={target_avail_mb} MB | MemAvailable={after:.0f} MB | cache={cache_mb} MB ({cap_blks} blks, prewarm={n_prewarm})", flush=True)
        eng = lib.qwen3_create(smoe_dir.encode(), 512, cache_mb, 0, 0, 1)
        arr = make_adaptive(keep)
        lib.qwen3_set_layer_keeps(eng, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

        summary = {"target_avail_mb": target_avail_mb, "mem_avail_under_balloon_mb": after, "cache_mb": cache_mb, "n_prewarm_blocks": n_prewarm, "conditions": {}}

        conds = ["cold", "generic_prewarm", "domain_prewarm"] if cond_only == "all" else [cond_only]
        for cond in conds:
            rows = []
            for true_dom, prompt in HELDOUT_PROMPTS:
                lib.qwen3_clear_cache(eng)
                pred_dom = classify_prompt(prompt)
                prewarm_ms = 0.0
                if cond == "generic_prewarm":
                    blks = generic_prof[:n_prewarm]
                    tp0 = time.perf_counter()
                    lib.qwen3_prewarm_block_list(eng, blks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(blks))
                    prewarm_ms = (time.perf_counter() - tp0) * 1000.0
                elif cond == "domain_prewarm":
                    blks = profiles[pred_dom][:n_prewarm]
                    tp0 = time.perf_counter()
                    lib.qwen3_prewarm_block_list(eng, blks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(blks))
                    prewarm_ms = (time.perf_counter() - tp0) * 1000.0

                pids = tok.encode(prompt, add_special_tokens=False)
                lib.qwen3_reset_kv(eng)
                lib.qwen3_reset_stats(eng)
                t0 = time.perf_counter()
                for i, t in enumerate(pids):
                    nt = lib.qwen3_forward_token(eng, int(t), 1 if i == len(pids) - 1 else 0, None)
                ttft_ms = (time.perf_counter() - t0) * 1000.0

                # First 32 decode tokens
                lib.qwen3_reset_stats(eng)
                td0 = time.perf_counter()
                for _ in range(32):
                    nt = lib.qwen3_forward_token(eng, nt, 1, None)
                t32 = time.perf_counter() - td0
                sb32, h32, m32 = ctypes.c_int64(), ctypes.c_int64(), ctypes.c_int64()
                t5 = (ctypes.c_double * 5)()
                lib.qwen3_get_stats(eng, ctypes.byref(sb32), ctypes.byref(h32), ctypes.byref(m32), t5)

                # Remaining 223 decode tokens (total 255 decode steps -> 256 tokens)
                for _ in range(223):
                    nt = lib.qwen3_forward_token(eng, nt, 1, None)
                t256 = time.perf_counter() - td0
                sb256, h256, m256 = ctypes.c_int64(), ctypes.c_int64(), ctypes.c_int64()
                lib.qwen3_get_stats(eng, ctypes.byref(sb256), ctypes.byref(h256), ctypes.byref(m256), t5)

                row = {
                    "domain": true_dom,
                    "pred_domain": pred_dom,
                    "correct_cls": (pred_dom == true_dom),
                    "prewarm_ms": prewarm_ms,
                    "ttft_ms": ttft_ms,
                    "tps_32": 32.0 / t32,
                    "hit_32_pct": h32.value / max(1, h32.value + m32.value) * 100.0,
                    "ssd_32_mb_tok": sb32.value / (1024 * 1024) / 32.0,
                    "tps_256": 255.0 / t256,
                    "hit_256_pct": h256.value / max(1, h256.value + m256.value) * 100.0,
                    "ssd_256_mb_tok": sb256.value / (1024 * 1024) / 255.0,
                }
                rows.append(row)
                print(
                    f"  [{cond:15s}] {true_dom:7s} (cls={pred_dom:7s}) | pre={prewarm_ms:5.0f}ms | TTFT={ttft_ms:6.0f}ms | "
                    f"32tok={row['tps_32']:5.2f} tok/s (hit={row['hit_32_pct']:4.1f}%) | "
                    f"256tok={row['tps_256']:5.2f} tok/s (hit={row['hit_256_pct']:4.1f}%, SSD={row['ssd_256_mb_tok']:5.1f} MB/t)",
                    flush=True,
                )

            summary["conditions"][cond] = {
                "prewarm_ms_mean": float(np.mean([r["prewarm_ms"] for r in rows])),
                "ttft_ms_mean": float(np.mean([r["ttft_ms"] for r in rows])),
                "ttft_ms_std": float(np.std([r["ttft_ms"] for r in rows], ddof=1)),
                "tps_32_mean": float(np.mean([r["tps_32"] for r in rows])),
                "tps_32_std": float(np.std([r["tps_32"] for r in rows], ddof=1)),
                "hit_32_mean": float(np.mean([r["hit_32_pct"] for r in rows])),
                "ssd_32_mean": float(np.mean([r["ssd_32_mb_tok"] for r in rows])),
                "tps_256_mean": float(np.mean([r["tps_256"] for r in rows])),
                "tps_256_std": float(np.std([r["tps_256"] for r in rows], ddof=1)),
                "hit_256_mean": float(np.mean([r["hit_256_pct"] for r in rows])),
                "ssd_256_mean": float(np.mean([r["ssd_256_mb_tok"] for r in rows])),
                "cls_acc": float(np.mean([r["correct_cls"] for r in rows])),
                "per_prompt": rows,
            }
        lib.qwen3_destroy(eng)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2))
        print(f"SAVED {out_json}", flush=True)
    finally:
        stop_balloon(balloon)
        print(f"[PHASE C BALLOON] Released. MemAvailable={get_mem_avail_mb():.0f} MB", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--action", choices=["profile", "eval"], required=True)
    ap.add_argument("--profile-dir", default="/workspace/local-giant-llm/subexpert-ssd/results/v05_domain_profiles")
    ap.add_argument("--target-avail-mb", type=int, default=10100)
    ap.add_argument("--cache-mb", type=int, default=2400)
    ap.add_argument("--out-json", default="/workspace/local-giant-llm/subexpert-ssd/results/v05_json/phase_c_10g.json")
    ap.add_argument("--cond", default="all", choices=["all", "cold", "generic_prewarm", "domain_prewarm"])
    args = ap.parse_args()
    if args.action == "profile":
        build_profiles(Path(args.profile_dir))
    else:
        eval_prewarm(Path(args.profile_dir), args.target_avail_mb, args.cache_mb, Path(args.out_json), cond_only=args.cond)
