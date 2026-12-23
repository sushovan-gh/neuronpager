"""Reproducible v0.2 end-to-end benchmark: co-activation clustered SubExpert-SSD + alpha scoring + adaptive budgets."""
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
SMOE_DIR = ROOT / "models" / "olmoe-smoe-v2"
GGUF_PATH = ROOT / "models" / "olmoe-gguf" / "olmoe-1b-7b-0924-q4_0.gguf"
LLAMA_DIR = ROOT / "tools" / "llama_cpp" / "llama-b13639"
WIKITEXT_EVAL = ROOT / "data" / "wikitext2_test_eval.txt"
OUT_DIR = ROOT / "subexpert-ssd" / "benchmarks"

PROMPT = (
    "In computer systems, running large mixture-of-experts language models on a single consumer machine "
    "with limited RAM requires streaming expert weights from solid-state storage. When each token activates "
    "only a small subset of experts and only a fraction of neurons within each expert, the primary bottleneck "
    "shifts from floating-point compute to storage bandwidth and random read latency."
)


def eval_ppl_chunked(eng: SubExpertEngine, token_ids: torch.Tensor, chunk_size: int = 256) -> tuple[float, float]:
    """Exact autoregressive perplexity over token_ids [1, N] evaluated in non-overlapping chunks of chunk_size."""
    t0 = time.perf_counter()
    N = token_ids.shape[1]
    nll_sum = 0.0
    n_pred = 0
    with torch.no_grad():
        for start in range(0, N, chunk_size):
            chunk = token_ids[:, start : start + chunk_size]
            if chunk.shape[1] < 2:
                continue
            out = eng.model(chunk, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            targets = chunk[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
            nll_sum += float(loss.item())
            n_pred += int(targets.numel())
    ppl = math.exp(nll_sum / max(1, n_pred))
    return ppl, time.perf_counter() - t0


def bench_smoe(
    eng: SubExpertEngine,
    label: str,
    mode: str,
    target_keep: float,
    adaptive: bool,
    prompt_ids: torch.Tensor,
    ppl_ids: torch.Tensor,
    n_gen: int = 32,
    n_trials: int = 2,
) -> dict:
    if mode == "whole_expert":
        eng.set_uniform("whole_expert", 1.0)
        layer_ratios = [1.0] * eng.layout.num_layers
    elif adaptive:
        layer_ratios = eng.set_adaptive(target_keep)
    else:
        eng.set_uniform("subexpert", target_keep)
        layer_ratios = [target_keep] * eng.layout.num_layers

    # Warmup 2 tokens
    with torch.no_grad():
        _ = eng.model(prompt_ids[:, :2], use_cache=False)

    ttfts, decode_tps_list, ssd_list, io_list = [], [], [], []
    for _ in range(n_trials):
        eng.stats.reset()
        io0 = read_proc_io()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = eng.model(prompt_ids, use_cache=True)
            past = out.past_key_values
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            ttft_ms = (time.perf_counter() - t0) * 1000.0

            t_dec0 = time.perf_counter()
            for _ in range(n_gen - 1):
                out = eng.model(next_tok, past_key_values=past, use_cache=True)
                past = out.past_key_values
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            t_dec = time.perf_counter() - t_dec0
        io1 = read_proc_io()

        toks_tot = prompt_ids.shape[1] + n_gen - 1
        ttfts.append(ttft_ms)
        decode_tps_list.append((n_gen - 1) / t_dec)
        ssd_list.append(eng.stats.ssd_bytes / (1024 * 1024) / toks_tot)
        io_list.append((io1["read_bytes"] - io0["read_bytes"]) / (1024 * 1024) / toks_tot)

    ppl, ppl_sec = eval_ppl_chunked(eng, ppl_ids, chunk_size=256)
    eff_keep = float(np.mean(layer_ratios))
    res = {
        "label": label,
        "mode": mode,
        "adaptive": adaptive,
        "effective_keep": round(eff_keep, 4),
        "layer_ratios": layer_ratios,
        "decode_tps": round(float(np.mean(decode_tps_list)), 2),
        "ttft_ms": round(float(np.mean(ttfts)), 1),
        "peak_rss_mb": round(get_peak_rss_mb(), 0),
        "ssd_mb_per_tok": round(float(np.mean(ssd_list)), 1),
        "proc_io_mb_per_tok": round(float(np.mean(io_list)), 1),
        "ppl_wikitext2_1024": round(ppl, 3),
        "ppl_eval_sec": round(ppl_sec, 1),
    }
    print(
        f"[{label:34s}] keep={eff_keep*100:5.1f}% | decode={res['decode_tps']:5.2f} tok/s | "
        f"TTFT={res['ttft_ms']:7.1f} ms | SSD={res['ssd_mb_per_tok']:5.1f} MB/tok (io={res['proc_io_mb_per_tok']:5.1f}) | "
        f"RSS={res['peak_rss_mb']:4.0f} MB | PPL(1024)={res['ppl_wikitext2_1024']:6.3f} ({ppl_sec:.1f}s)",
        flush=True,
    )
    return res


def run_llama_cpp(lm_mode: str, n_prompt: int, n_gen: int) -> dict:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(LLAMA_DIR)
    out = subprocess.check_output(
        [str(LLAMA_DIR / "llama-bench"), "-m", str(GGUF_PATH), "-p", str(n_prompt), "-n", str(n_gen), "-t", "8", "-r", "3", "-lm", lm_mode, "-o", "json"],
        env=env,
        stderr=subprocess.DEVNULL,
    ).decode("utf-8")
    rows = json.loads(out)
    pp_tps = next(r["avg_ts"] for r in rows if r["n_prompt"] > 0)
    tg_tps = next(r["avg_ts"] for r in rows if r["n_gen"] > 0)
    ttft_ms = (n_prompt / pp_tps) * 1000.0

    # 4 chunks x 256 tokens = 1024 tokens on the exact same wikitext2_test_eval.txt
    p = subprocess.run(
        [str(LLAMA_DIR / "llama-perplexity"), "-m", str(GGUF_PATH), "-f", str(WIKITEXT_EVAL), "-c", "256", "--chunks", "4", "-t", "8", "-lm", lm_mode],
        env=env,
        capture_output=True,
        text=True,
    )
    combined = p.stdout + "\n" + p.stderr
    m_ppl = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)", combined)
    ppl = float(m_ppl.group(1)) if m_ppl else float("nan")

    rss_py = (
        "import subprocess, resource, os; "
        f"env=os.environ.copy(); env['LD_LIBRARY_PATH']='{LLAMA_DIR}'; "
        f"subprocess.run(['{LLAMA_DIR}/llama-bench','-m','{GGUF_PATH}','-p','{n_prompt}','-n','{n_gen}','-t','8','-r','1','-lm','{lm_mode}'], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0)"
    )
    rss_mb = float(subprocess.check_output([sys.executable, "-c", rss_py]).decode().strip())
    res = {
        "label": f"llama.cpp ({lm_mode}, Q4_0, in RAM)",
        "mode": f"llama.cpp-{lm_mode}",
        "adaptive": False,
        "effective_keep": 1.0,
        "decode_tps": round(tg_tps, 2),
        "ttft_ms": round(ttft_ms, 1),
        "peak_rss_mb": round(rss_mb, 0),
        "ssd_mb_per_tok": 0.0,
        "proc_io_mb_per_tok": 0.0,
        "ppl_wikitext2_1024": round(ppl, 3),
    }
    print(
        f"[{res['label']:34s}] keep=100.0% | decode={res['decode_tps']:5.2f} tok/s | "
        f"TTFT={res['ttft_ms']:7.1f} ms | SSD=  0.0 MB/tok (in RAM) | RSS={res['peak_rss_mb']:4.0f} MB | PPL(1024)={res['ppl_wikitext2_1024']:6.3f}",
        flush=True,
    )
    return res


def main():
    torch.set_num_threads(4)
    print("=== SubExpert-SSD v0.2 Benchmark (OLMoE-1B-7B, Co-Activation Clustered + Alpha + Adaptive) ===", flush=True)
    eng = SubExpertEngine(str(SMOE_DIR), mode="whole_expert", keep_ratio=1.0, use_direct=True)
    prompt_ids = eng.tokenizer(PROMPT, return_tensors="pt").input_ids
    n_prompt = prompt_ids.shape[1]
    wt_text = WIKITEXT_EVAL.read_text(encoding="utf-8")
    ppl_ids = eng.tokenizer(wt_text, return_tensors="pt").input_ids[:, :1024]
    print(f"Prompt={n_prompt} tok | WikiText-2 test PPL window={ppl_ids.shape[1]} tok (4x256 chunks, disjoint from train calib)", flush=True)

    results = []
    results.append(run_llama_cpp("mmap", n_prompt=n_prompt, n_gen=32))
    results.append(run_llama_cpp("dio", n_prompt=n_prompt, n_gen=32))

    # Unpruned Q4_0 reference in our own O_DIRECT runtime (exact same tokenizer/chunks!)
    ref = bench_smoe(eng, "Whole-Expert O_DIRECT (100% ref)", "whole_expert", 1.0, False, prompt_ids, ppl_ids)
    results.append(ref)
    ref_ppl = ref["ppl_wikitext2_1024"]

    # Sweep adaptive keep budgets (co-activation clustered + alpha-weighted + water-filling)
    for k in [0.70, 0.50, 0.35, 0.25]:
        results.append(bench_smoe(eng, f"SubExpert-SSD v2 adaptive k={k:.2f}", "subexpert", k, True, prompt_ids, ppl_ids))

    eng.close()

    for r in results:
        if r["mode"] != "llama.cpp-mmap" and r["mode"] != "llama.cpp-dio":
            r["ppl_delta_pct"] = round((r["ppl_wikitext2_1024"] - ref_ppl) / ref_ppl * 100.0, 2)
        else:
            r["ppl_delta_pct"] = None

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results_v2_olmoe.json").write_text(json.dumps(results, indent=2))

    bt = chr(96)
    lines = [
        "# SubExpert-SSD v0.2 Results — OLMoE-1B-7B (Co-Activation Clustered + Alpha Scoring + Adaptive Budgets)",
        "",
        f"**Model:** {bt}allenai/OLMoE-1B-7B-0924{bt} (6.92B total, 1.3B active, 16L, 64E, top-8, Q4_0)  ",
        f"**Calibration:** 512 tokens from WikiText-2 **train** split (strictly disjoint from eval). Greedy co-activation clustering into 32 KB blocks (14 neurons/block), {bt}alpha = ||W_down||_2 * u_rms{bt} (4.0 MB RAM), and water-filling per-layer budgets.  ",
        f"**Eval:** 70-token prompt TTFT, 32-token decode (2 trials), WikiText-2 **test** PPL over **1,024 tokens** (4×256 chunks, identical tokenization across Whole-Expert Q4_0 reference and all SubExpert-SSD budgets).  ",
        "",
        f"| Method | Eff. Keep | Decode (tok/s) | TTFT (ms) | Peak RSS (MB) | SSD (MB/tok) | {bt}/proc/io{bt} (MB/tok) | PPL (1024 tok) | ΔPPL vs Q4_0 Ref |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        dp = f"+{r['ppl_delta_pct']:.2f}%" if r["ppl_delta_pct"] is not None else "—"
        lines.append(
            f"| {r['label']} | {r['effective_keep']*100:.1f}% | {r['decode_tps']:.2f} | {r['ttft_ms']:.1f} | "
            f"{r['peak_rss_mb']:.0f} | {r['ssd_mb_per_tok']:.1f} | {r['proc_io_mb_per_tok']:.1f} | "
            f"{r['ppl_wikitext2_1024']:.3f} | {dp} |"
        )
    (OUT_DIR / "RESULTS_V2_OLMOE.md").write_text("\n".join(lines) + "\n")
    print(f"\nSaved {OUT_DIR / 'RESULTS_V2_OLMOE.md'}", flush=True)


if __name__ == "__main__":
    main()
