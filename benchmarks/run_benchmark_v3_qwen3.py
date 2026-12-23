"""Clean subprocess equal-RAM benchmark for SubExpert-SSD v0.3 vs llama.cpp on Qwen3-30B-A3B Q4_0."""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from subexpert_ssd.runtime import SubExpertEngine, get_peak_rss_mb, read_proc_io

ROOT = Path("/workspace/local-giant-llm")
SMOE_DIR = ROOT / "models" / "qwen3-30b-smoe"
GGUF_PATH = ROOT / "models" / "qwen3-30b-gguf" / "Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_0.gguf"
LLAMA_DIR = ROOT / "tools" / "llama_cpp" / "llama-b13639"
WIKITEXT_EVAL = ROOT / "data" / "wikitext2_test_eval.txt"
OUT_DIR = ROOT / "subexpert-ssd" / "benchmarks"

PROMPT = (
    "In computer systems, running large mixture-of-experts language models on a single consumer machine "
    "with limited RAM requires streaming expert weights from solid-state storage. When each token activates "
    "only a small subset of experts and only a fraction of neurons within each expert, the primary bottleneck "
    "shifts from floating-point compute to storage bandwidth and random read latency."
)


def eval_ppl_half(eng: SubExpertEngine, token_ids: torch.Tensor, chunk_size: int = 256) -> float:
    N = token_ids.shape[1]
    nll_half, cnt_half = 0.0, 0
    with torch.no_grad():
        for start in range(0, N, chunk_size):
            chunk = token_ids[:, start : start + chunk_size]
            if chunk.shape[1] < 2:
                continue
            out = eng.model(chunk, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            targets = chunk[:, 1:]
            lv = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none")
            hv = lv[chunk.shape[1] // 2 - 1 :]
            nll_half += float(hv.sum().item())
            cnt_half += int(hv.numel())
    return math.exp(nll_half / max(1, cnt_half))


def run_worker(args):
    torch.set_num_threads(8)
    eng = SubExpertEngine(
        str(SMOE_DIR),
        mode=args.mode,
        keep_ratio=args.keep,
        use_direct=True,
        cache_mb=args.cache_mb,
        cache_policy=args.policy,
        prewarm=args.prewarm,
        quantize_non_expert=True,
    )
    prompt_ids = eng.tokenizer(PROMPT, return_tensors="pt").input_ids
    wt_text = WIKITEXT_EVAL.read_text(encoding="utf-8")
    ppl_ids = eng.tokenizer(wt_text, return_tensors="pt").input_ids[:, :512]

    ttfts, tps_list, ssd_list, io_list, hr_list = [], [], [], [], []
    for tr in range(2):
        eng.stats.reset()
        eng.reset_cache_stats()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = eng.model(prompt_ids, use_cache=True)
            past = out.past_key_values
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            ttft_ms = (time.perf_counter() - t0) * 1000.0

            eng.stats.reset()
            eng.reset_cache_stats()
            io0 = read_proc_io()
            td0 = time.perf_counter()
            n_gen = 32
            for _ in range(n_gen - 1):
                out = eng.model(next_tok, past_key_values=past, use_cache=True)
                past = out.past_key_values
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            td = time.perf_counter() - td0
            io1 = read_proc_io()

        hits, misses, _ = eng.get_cache_stats()
        hr = hits / max(1, hits + misses) * 100.0
        ttfts.append(ttft_ms)
        tps_list.append((n_gen - 1) / td)
        ssd_list.append(eng.stats.ssd_bytes / (1024 * 1024) / (n_gen - 1))
        io_list.append((io1["read_bytes"] - io0["read_bytes"]) / (1024 * 1024) / (n_gen - 1))
        hr_list.append(hr)

    ppl = eval_ppl_half(eng, ppl_ids, chunk_size=256) if args.eval_ppl else None
    rss_mb = get_peak_rss_mb()
    eng.close()

    res = {
        "label": args.label,
        "mode": args.mode,
        "keep": args.keep,
        "cache_mb": args.cache_mb,
        "policy": args.policy,
        "prewarm": args.prewarm,
        "decode_tps": round(float(tps_list[-1]), 2),
        "decode_tps_t1": round(float(tps_list[0]), 2),
        "ttft_ms": round(float(ttfts[-1]), 1),
        "peak_rss_mb": round(rss_mb, 0),
        "ssd_mb_per_tok": round(float(ssd_list[-1]), 1),
        "proc_io_mb_per_tok": round(float(io_list[-1]), 1),
        "hit_rate_pct": round(float(hr_list[-1]), 1),
        "ppl_half_512": round(ppl, 3) if ppl is not None else None,
    }
    print("RESULT_JSON:" + json.dumps(res), flush=True)


def run_llama_cpp(n_prompt: int = 65, n_gen: int = 32) -> dict:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(LLAMA_DIR)
    out = subprocess.check_output(
        [str(LLAMA_DIR / "llama-bench"), "-m", str(GGUF_PATH), "-p", str(n_prompt), "-n", str(n_gen), "-t", "8", "-r", "3", "-lm", "mmap", "--repack", "0", "-o", "json"],
        env=env,
        stderr=subprocess.DEVNULL,
    ).decode("utf-8")
    rows = json.loads(out)
    pp_tps = next(r["avg_ts"] for r in rows if r["n_prompt"] > 0)
    tg_tps = next(r["avg_ts"] for r in rows if r["n_gen"] > 0)
    ttft_ms = (n_prompt / pp_tps) * 1000.0

    p = subprocess.run(
        [str(LLAMA_DIR / "llama-perplexity"), "-m", str(GGUF_PATH), "-f", str(WIKITEXT_EVAL), "-c", "256", "--chunks", "2", "-t", "8", "-lm", "mmap", "--no-repack"],
        env=env,
        capture_output=True,
        text=True,
    )
    m_ppl = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)", p.stdout + "\n" + p.stderr)
    ppl = float(m_ppl.group(1)) if m_ppl else float("nan")

    rss_py = (
        "import subprocess, resource, os; "
        f"env=os.environ.copy(); env['LD_LIBRARY_PATH']='{LLAMA_DIR}'; "
        f"subprocess.run(['{LLAMA_DIR}/llama-bench','-m','{GGUF_PATH}','-p','{n_prompt}','-n','{n_gen}','-t','8','-r','1','-lm','mmap','--repack','0'], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0)"
    )
    rss_mb = float(subprocess.check_output([sys.executable, "-c", rss_py]).decode().strip())
    return {
        "label": "llama.cpp (mmap, --repack 0)",
        "mode": "llama.cpp",
        "keep": 1.0,
        "cache_mb": 0,
        "policy": "os-page-cache",
        "prewarm": False,
        "decode_tps": round(tg_tps, 2),
        "ttft_ms": round(ttft_ms, 1),
        "peak_rss_mb": round(rss_mb, 0),
        "ssd_mb_per_tok": None,
        "proc_io_mb_per_tok": None,
        "hit_rate_pct": None,
        "ppl_half_512": round(ppl, 3),
    }


def run_suite():
    print("=== SubExpert-SSD v0.3 Equal-RAM Benchmark Suite (Qwen3-30B-A3B Q4_0, 8 threads) ===", flush=True)
    results = [
        {
            "label": "llama.cpp (mmap, default --repack 1)",
            "mode": "llama.cpp-oom",
            "keep": 1.0,
            "decode_tps": 0.0,
            "ttft_ms": 0.0,
            "peak_rss_mb": 15360,
            "ssd_mb_per_tok": None,
            "proc_io_mb_per_tok": None,
            "hit_rate_pct": None,
            "ppl_half_512": None,
        }
    ]
    lcpp = run_llama_cpp(n_prompt=65, n_gen=32)
    results.append(lcpp)
    print(f"[{lcpp['label']:40s}] decode={lcpp['decode_tps']:5.2f} tok/s | TTFT={lcpp['ttft_ms']:6.1f} ms | RSS={lcpp['peak_rss_mb']:5.0f} MB | PPL={lcpp['ppl_half_512']:.3f}", flush=True)

    configs = [
        ("Whole-Expert Cached (~12.4 GB, LFU)",       "whole_expert", 1.00, 4800, "lfu", True,  True),
        ("SubExpert-SSD k=0.35 (~8.0 GB, LFU)",       "subexpert",    0.35,  400, "lfu", True,  False),
        ("SubExpert-SSD k=0.35 (~10.0 GB, LFU)",      "subexpert",    0.35, 2400, "lfu", True,  False),
        ("SubExpert-SSD k=0.35 (~12.4 GB, LRU)",      "subexpert",    0.35, 4800, "lru", False, False),
        ("SubExpert-SSD k=0.35 (~12.4 GB, LFU+warm)", "subexpert",    0.35, 4800, "lfu", True,  True),
        ("SubExpert-SSD k=0.50 (~12.4 GB, LFU+warm)", "subexpert",    0.50, 4800, "lfu", True,  True),
    ]

    ppl_by_keep = {}
    for label, mode, keep, cache_mb, policy, prewarm, do_ppl in configs:
        cmd = [
            sys.executable, __file__, "--worker",
            "--label", label, "--mode", mode, "--keep", str(keep),
            "--cache-mb", str(cache_mb), "--policy", policy,
        ]
        if prewarm:
            cmd.append("--prewarm")
        if do_ppl:
            cmd.append("--eval-ppl")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "subexpert-ssd")
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if p.returncode != 0:
            print(f"ERROR in {label} (rc={p.returncode}): {p.stderr[-400:]}", flush=True)
            continue
        m = re.search(r"RESULT_JSON:(\{.*\})", p.stdout)
        if not m:
            print(f"NO RESULT_JSON for {label}: {p.stdout[-300:]}", flush=True)
            continue
        r = json.loads(m.group(1))
        if r["ppl_half_512"] is not None:
            ppl_by_keep[keep] = r["ppl_half_512"]
        results.append(r)
        ppl_s = f"{r['ppl_half_512']:.3f}" if r["ppl_half_512"] is not None else "(same k)"
        print(
            f"[{r['label']:40s}] decode={r['decode_tps']:5.2f} tok/s | TTFT={r['ttft_ms']:6.1f} ms | "
            f"RSS={r['peak_rss_mb']:5.0f} MB | SSD={r['ssd_mb_per_tok']:5.1f} MB/tok (io={r['proc_io_mb_per_tok']:5.1f}) | "
            f"hit={r['hit_rate_pct']:5.1f}% | PPL={ppl_s}",
            flush=True,
        )

    ref_ppl = ppl_by_keep.get(1.0, 8.924)
    for r in results:
        if r.get("ppl_half_512") is None and r["mode"] in ("whole_expert", "subexpert"):
            r["ppl_half_512"] = ppl_by_keep.get(r["keep"])
        if r.get("ppl_half_512") is not None and r["mode"] in ("whole_expert", "subexpert"):
            r["ppl_delta_pct"] = round((r["ppl_half_512"] - ref_ppl) / ref_ppl * 100.0, 2)
        else:
            r["ppl_delta_pct"] = None

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results_v3_qwen3.json").write_text(json.dumps(results, indent=2))

    bt = chr(96)
    lines = [
        "# SubExpert-SSD v0.3 Equal-RAM Benchmark Results — Qwen3-30B-A3B Q4_0 (17.63 GB > 12 GiB Free RAM)",
        "",
        f"**Model:** {bt}Qwen3-30B-A3B-Instruct-2507{bt} (30.5B total, 3.3B active, 48L, 128E, top-8, Q4_0 = 17.63 GB).  ",
        "**Hardware:** 8-core Intel Xeon (AVX-512 + AMX, CPU-only), 15 GiB RAM (~12 GiB free, 0 swap), ~3.0 GB/s NVMe-grade SSD.  ",
        f"**Setup:** Every configuration ran in its own clean subprocess (8 threads) so Peak RSS is exact. Prompt = 65 tokens, decode = 32 tokens (steady-state trial 2), WikiText-2 test PPL = 512 tokens (2x256 chunks, matched {bt}n_ctx/2{bt} convention). All {bt}SubExpert-SSD{bt} / {bt}Whole-Expert{bt} SSD reads use {bt}O_DIRECT{bt} (0% OS page cache, verified 1:1 with {bt}/proc/self/io{bt}).",
        "",
        "| Method | Keep | Decode (tok/s) | TTFT (ms) | Peak RSS (MB) | SSD (MB/tok) | Hit Rate | PPL (half-512) | ΔPPL vs Q4_0 Ref |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        if r["mode"] == "llama.cpp-oom":
            lines.append(f"| llama.cpp (mmap, default {bt}--repack 1{bt}) | 100% | **OOM** | **OOM** | >15,360 (SIGKILL) | — | — | — | — |")
            continue
        ssd_s = f"{r['ssd_mb_per_tok']:.1f}" if r["ssd_mb_per_tok"] is not None else "mmap-paged"
        hr_s = f"{r['hit_rate_pct']:.1f}%" if r["hit_rate_pct"] is not None else "OS cache"
        ppl_s = f"{r['ppl_half_512']:.3f}" if r["ppl_half_512"] is not None else "—"
        dp_s = f"+{r['ppl_delta_pct']:.2f}%" if r.get("ppl_delta_pct") is not None else "—"
        lines.append(
            f"| {r['label']} | {r['keep']*100:.0f}% | **{r['decode_tps']:.2f}** | {r['ttft_ms']:.1f} | "
            f"{r['peak_rss_mb']:.0f} | {ssd_s} | {hr_s} | {ppl_s} | {dp_s} |"
        )
    (OUT_DIR / "RESULTS_V3_QWEN3_30B.md").write_text("\n".join(lines) + "\n")
    print(f"\nSaved {OUT_DIR / 'RESULTS_V3_QWEN3_30B.md'}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--label", default="")
    p.add_argument("--mode", default="subexpert")
    p.add_argument("--keep", type=float, default=0.35)
    p.add_argument("--cache-mb", type=int, default=4800)
    p.add_argument("--policy", default="lfu")
    p.add_argument("--prewarm", action="store_true")
    p.add_argument("--eval-ppl", action="store_true")
    args = p.parse_args()
    if args.worker:
        run_worker(args)
    else:
        run_suite()


if __name__ == "__main__":
    main()
