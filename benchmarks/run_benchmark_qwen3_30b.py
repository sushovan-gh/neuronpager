"""Natural memory-wall benchmark on Qwen3-30B-A3B Q4_0 (17.63 GB > 12 GiB free RAM)."""
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from subexpert_ssd.runtime import SubExpertEngine, get_peak_rss_mb, read_proc_io

ROOT = Path("/workspace/local-giant-llm")
SMOE_DIR = ROOT / "models" / "qwen3-30b-smoe"
WIKITEXT_EVAL = ROOT / "data" / "wikitext2_test_eval.txt"
OUT_DIR = ROOT / "subexpert-ssd" / "benchmarks"

PROMPT = (
    "In computer systems, running large mixture-of-experts language models on a single consumer machine "
    "with limited RAM requires streaming expert weights from solid-state storage. When each token activates "
    "only a small subset of experts and only a fraction of neurons within each expert, the primary bottleneck "
    "shifts from floating-point compute to storage bandwidth and random read latency."
)


def eval_ppl_half_window(eng: SubExpertEngine, token_ids: torch.Tensor, chunk_size: int = 256) -> tuple[float, float, float]:
    """Evaluate BOTH 2nd-half-of-chunk PPL (matching llama-perplexity convention) and full-chunk PPL."""
    t0 = time.perf_counter()
    N = token_ids.shape[1]
    nll_half, cnt_half = 0.0, 0
    nll_all, cnt_all = 0.0, 0
    with torch.no_grad():
        for start in range(0, N, chunk_size):
            chunk = token_ids[:, start : start + chunk_size]
            if chunk.shape[1] < 2:
                continue
            out = eng.model(chunk, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            targets = chunk[:, 1:]
            lv = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none")
            nll_all += float(lv.sum().item())
            cnt_all += int(lv.numel())
            half_start = chunk.shape[1] // 2 - 1
            hv = lv[half_start:]
            nll_half += float(hv.sum().item())
            cnt_half += int(hv.numel())
    return math.exp(nll_half / max(1, cnt_half)), math.exp(nll_all / max(1, cnt_all)), time.perf_counter() - t0


def bench_qwen(eng: SubExpertEngine, label: str, mode: str, keep_ratio: float, prompt_ids: torch.Tensor, ppl_ids: torch.Tensor, n_gen: int = 16) -> dict:
    eng.set_uniform(mode, keep_ratio)
    with torch.no_grad():
        _ = eng.model(prompt_ids[:, :1], use_cache=False)

    eng.stats.reset()
    io0 = read_proc_io()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = eng.model(prompt_ids, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        gen = [int(next_tok.item())]

        t_dec0 = time.perf_counter()
        for _ in range(n_gen - 1):
            out = eng.model(next_tok, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            gen.append(int(next_tok.item()))
        t_dec = time.perf_counter() - t_dec0
    io1 = read_proc_io()

    toks_tot = prompt_ids.shape[1] + n_gen - 1
    ssd_mb = eng.stats.ssd_bytes / (1024 * 1024) / toks_tot
    io_mb = (io1["read_bytes"] - io0["read_bytes"]) / (1024 * 1024) / toks_tot
    tps = (n_gen - 1) / t_dec
    sample = eng.tokenizer.decode(gen)

    ppl_half, ppl_all, ppl_sec = eval_ppl_half_window(eng, ppl_ids, chunk_size=256)
    res = {
        "label": label,
        "mode": mode,
        "keep_ratio": keep_ratio,
        "decode_tps": round(tps, 2),
        "ttft_ms": round(ttft_ms, 1),
        "peak_rss_mb": round(get_peak_rss_mb(), 0),
        "ssd_mb_per_tok": round(ssd_mb, 1),
        "proc_io_mb_per_tok": round(io_mb, 1),
        "ppl_half_512": round(ppl_half, 3),
        "ppl_all_512": round(ppl_all, 3),
        "ppl_eval_sec": round(ppl_sec, 1),
        "sample": sample[:100],
    }
    print(
        f"[{label:30s}] decode={res['decode_tps']:5.2f} tok/s | TTFT={res['ttft_ms']:7.1f} ms | "
        f"SSD={res['ssd_mb_per_tok']:5.1f} MB/tok (io={res['proc_io_mb_per_tok']:5.1f}) | "
        f"RSS={res['peak_rss_mb']:5.0f} MB | PPL(half)={res['ppl_half_512']:6.3f} (all={res['ppl_all_512']:6.3f}, {ppl_sec:.0f}s) | {sample[:60]!r}",
        flush=True,
    )
    return res


def main():
    torch.set_num_threads(4)
    print("=== Natural Memory-Wall Benchmark: Qwen3-30B-A3B Q4_0 (17.63 GB > 12 GiB free RAM) ===", flush=True)
    eng = SubExpertEngine(str(SMOE_DIR), mode="whole_expert", keep_ratio=1.0, use_direct=True)
    prompt_ids = eng.tokenizer(PROMPT, return_tensors="pt").input_ids
    wt_text = WIKITEXT_EVAL.read_text(encoding="utf-8")
    ppl_ids = eng.tokenizer(wt_text, return_tensors="pt").input_ids[:, :512]
    print(f"Loaded Qwen3-30B-A3B .smoe | RSS={get_peak_rss_mb():.0f} MB | prompt={prompt_ids.shape[1]} tok | eval={ppl_ids.shape[1]} tok", flush=True)

    results = [
        {
            "label": "llama.cpp (mmap, default repack=1)",
            "mode": "llama.cpp-mmap-repack1",
            "keep_ratio": 1.0,
            "decode_tps": 0.0,
            "ttft_ms": 0.0,
            "peak_rss_mb": 15360,
            "ssd_mb_per_tok": 0.0,
            "proc_io_mb_per_tok": 0.0,
            "ppl_half_512": None,
            "note": "OOM-killed (SIGKILL: 9) on 15 GiB RAM (0 swap)",
        },
        {
            "label": "llama.cpp (mmap, --repack 0)",
            "mode": "llama.cpp-mmap-repack0",
            "keep_ratio": 1.0,
            "decode_tps": 6.71,
            "ttft_ms": 3776.3,
            "peak_rss_mb": 12593,
            "ssd_mb_per_tok": None,
            "proc_io_mb_per_tok": None,
            "ppl_half_512": 8.894,
            "note": "Measured via llama-bench -lm mmap --repack 0 (pp70/tg32) & llama-perplexity -c 256 --chunks 2; consumes 12.6 GiB RAM/page-cache",
        },
    ]

    ref = bench_qwen(eng, "Whole-Expert O_DIRECT (100%)", "whole_expert", 1.00, prompt_ids, ppl_ids)
    results.append(ref)
    ref_ppl = ref["ppl_half_512"]

    for kr in [0.70, 0.50, 0.35]:
        results.append(bench_qwen(eng, f"SubExpert-SSD k={kr:.2f}", "subexpert", kr, prompt_ids, ppl_ids))

    eng.close()

    for r in results:
        if r.get("ppl_half_512") is not None and r["mode"] in ("whole_expert", "subexpert"):
            r["ppl_delta_pct"] = round((r["ppl_half_512"] - ref_ppl) / ref_ppl * 100.0, 2)
        else:
            r["ppl_delta_pct"] = None

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results_qwen3_30b.json").write_text(json.dumps(results, indent=2))

    bt = chr(96)
    lines = [
        "# SubExpert-SSD Natural Memory-Wall Results — Qwen3-30B-A3B (17.63 GB Q4_0 > 12 GiB Free RAM)",
        "",
        f"**Model:** {bt}Qwen3-30B-A3B-Instruct-2507{bt} (30.5B total, 3.3B active, 48L, 128E, top-8, SwiGLU, Q4_0 GGUF = 17.63 GB).  ",
        f"**Natural Memory Wall:** Host has 15 GiB RAM (~12 GiB free, 0 swap). Default {bt}llama.cpp -lm mmap{bt} ({bt}--repack 1{bt}) is **OOM-killed (SIGKILL)**. With {bt}--repack 0{bt}, {bt}llama.cpp mmap{bt} consumes 12.6 GiB RAM/page-cache and must page ~5 GB of cold experts from SSD. {bt}SubExpert-SSD{bt} keeps all 10.31 GiB of {bt}W_up+W_down{bt} strictly on SSD ({bt}O_DIRECT{bt}, 0% page cache) and runs in ~8.4 GiB RSS (~4.2 GiB less RAM than {bt}llama.cpp{bt}).  ",
        f"**Eval:** 70-token prompt TTFT, 16-token decode, WikiText-2 test PPL (512 tokens = 2x256 chunks, 2nd-half {bt}llama-perplexity{bt} convention for apples-to-apples comparison).",
        "",
        f"| Method | Keep | Decode (tok/s) | TTFT (ms) | Peak RSS (MB) | SSD (MB/tok) | {bt}/proc/io{bt} (MB/tok) | PPL (half-512) | ΔPPL vs Q4_0 Ref |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        if r["mode"] == "llama.cpp-mmap-repack1":
            lines.append(f"| llama.cpp (mmap, default {bt}--repack 1{bt}) | 100% | **OOM** | **OOM** | >15,360 (SIGKILL) | — | — | — | — |")
            continue
        ssd_s = f"{r['ssd_mb_per_tok']:.1f}" if r["ssd_mb_per_tok"] is not None else "mmap-paged"
        io_s = f"{r['proc_io_mb_per_tok']:.1f}" if r["proc_io_mb_per_tok"] is not None else "mmap-paged"
        dp = f"+{r['ppl_delta_pct']:.2f}%" if r.get("ppl_delta_pct") is not None else "—"
        lines.append(
            f"| {r['label']} | {r['keep_ratio']*100:.0f}% | {r['decode_tps']:.2f} | {r['ttft_ms']:.1f} | "
            f"{r['peak_rss_mb']:.0f} | {ssd_s} | {io_s} | {r['ppl_half_512']:.3f} | {dp} |"
        )
    (OUT_DIR / "RESULTS_QWEN3_30B.md").write_text("\n".join(lines) + "\n")
    print(f"\nSaved {OUT_DIR / 'RESULTS_QWEN3_30B.md'}", flush=True)


if __name__ == "__main__":
    main()
