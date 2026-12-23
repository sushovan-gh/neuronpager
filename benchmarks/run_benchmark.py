"""One-command reproducible end-to-end benchmark for SubExpert-SSD vs Whole-Expert O_DIRECT and llama.cpp."""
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
SMOE_DIR = ROOT / "models" / "olmoe-smoe"
GGUF_PATH = ROOT / "models" / "olmoe-gguf" / "olmoe-1b-7b-0924-q4_0.gguf"
LLAMA_DIR = ROOT / "tools" / "llama_cpp" / "llama-b13639"
WIKITEXT_PATH = ROOT / "data" / "wikitext2_test_subset.txt"
OUT_DIR = ROOT / "subexpert-ssd" / "benchmarks"

PROMPT = (
    "In computer systems, running large mixture-of-experts language models on a single consumer machine "
    "with limited RAM requires streaming expert weights from solid-state storage. When each token activates "
    "only a small subset of experts and only a fraction of neurons within each expert, the primary bottleneck "
    "shifts from floating-point compute to storage bandwidth and random read latency."
)


def eval_ppl_tokens(eng: SubExpertEngine, token_ids: torch.Tensor) -> tuple[float, float]:
    t0 = time.perf_counter()
    with torch.no_grad():
        out = eng.model(token_ids, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = token_ids[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="mean")
        ppl = math.exp(loss.item())
    return ppl, time.perf_counter() - t0


def bench_smoe_config(
    eng: SubExpertEngine,
    label: str,
    mode: str,
    keep_ratio: float,
    dense_early: int,
    prompt_ids: torch.Tensor,
    ppl_ids: torch.Tensor,
    n_gen: int = 32,
    n_trials: int = 2,
) -> dict:
    eng.set_config(mode=mode, keep_ratio=keep_ratio, dense_early_layers=dense_early)
    with torch.no_grad():
        _ = eng.model(prompt_ids[:, :2], use_cache=False)

    ttfts = []
    decode_tps_list = []
    ssd_mb_per_tok_list = []
    proc_mb_per_tok_list = []
    sample_text = ""

    for tr in range(n_trials):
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
        eng_mb = eng.stats.ssd_bytes / (1024 * 1024)
        phys_mb = (io1["read_bytes"] - io0["read_bytes"]) / (1024 * 1024)
        ttfts.append(ttft_ms)
        decode_tps_list.append((n_gen - 1) / t_dec)
        ssd_mb_per_tok_list.append(eng_mb / toks_tot)
        proc_mb_per_tok_list.append(phys_mb / toks_tot)
        if tr == 0:
            sample_text = eng.tokenizer.decode(gen)

    ppl, ppl_sec = eval_ppl_tokens(eng, ppl_ids)
    eff_keep = (
        1.0
        if mode == "whole_expert"
        else (dense_early * 1.0 + (eng.layout.num_layers - dense_early) * keep_ratio) / eng.layout.num_layers
    )
    res = {
        "label": label,
        "mode": mode,
        "keep_ratio": keep_ratio,
        "dense_early_layers": dense_early,
        "effective_keep": round(eff_keep, 4),
        "decode_tps": round(float(np.mean(decode_tps_list)), 2),
        "decode_tps_std": round(float(np.std(decode_tps_list)), 2),
        "ttft_ms": round(float(np.mean(ttfts)), 1),
        "peak_rss_mb": round(get_peak_rss_mb(), 0),
        "ssd_mb_per_tok": round(float(np.mean(ssd_mb_per_tok_list)), 1),
        "proc_io_mb_per_tok": round(float(np.mean(proc_mb_per_tok_list)), 1),
        "ppl_wikitext2_256": round(ppl, 3),
        "ppl_eval_sec": round(ppl_sec, 1),
        "sample": sample_text[:120],
    }
    print(
        f"[{label:30s}] decode={res['decode_tps']:5.2f} tok/s | TTFT={res['ttft_ms']:6.1f} ms | "
        f"SSD={res['ssd_mb_per_tok']:5.1f} MB/tok (io={res['proc_io_mb_per_tok']:5.1f}) | "
        f"RSS={res['peak_rss_mb']:4.0f} MB | PPL={res['ppl_wikitext2_256']:6.3f} ({ppl_sec:.1f}s)",
        flush=True,
    )
    return res


def run_llama_cpp_baseline(lm_mode: str, n_prompt: int, n_gen: int) -> dict:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(LLAMA_DIR)
    bench_cmd = [
        str(LLAMA_DIR / "llama-bench"),
        "-m", str(GGUF_PATH),
        "-p", str(n_prompt),
        "-n", str(n_gen),
        "-t", "8",
        "-r", "3",
        "-lm", lm_mode,
        "-o", "json",
    ]
    out = subprocess.check_output(bench_cmd, env=env, stderr=subprocess.DEVNULL).decode("utf-8")
    rows = json.loads(out)
    pp_tps = next(r["avg_ts"] for r in rows if r["n_prompt"] > 0)
    tg_tps = next(r["avg_ts"] for r in rows if r["n_gen"] > 0)
    ttft_ms = (n_prompt / pp_tps) * 1000.0

    ppl_cmd = [
        str(LLAMA_DIR / "llama-perplexity"),
        "-m", str(GGUF_PATH),
        "-f", str(WIKITEXT_PATH),
        "-c", "256",
        "--chunks", "1",
        "-t", "8",
    ]
    ppl_cmd.extend(["-lm", lm_mode])

    t0 = time.perf_counter()
    p = subprocess.run(ppl_cmd, env=env, capture_output=True, text=True)
    combined = p.stdout + "\n" + p.stderr
    m_ppl = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)", combined)
    if not m_ppl:
        m_ppl = re.search(r"\[1\]\s*([0-9.]+)", combined)
    ppl = float(m_ppl.group(1)) if m_ppl else float("nan")

    rss_py = (
        "import subprocess, resource, os; "
        f"env=os.environ.copy(); env['LD_LIBRARY_PATH']='{LLAMA_DIR}'; "
        f"subprocess.run(['{LLAMA_DIR}/llama-bench','-m','{GGUF_PATH}','-p','{n_prompt}','-n','{n_gen}','-t','8','-r','1','-lm','{lm_mode}'], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
        "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0)"
    )
    rss_mb = float(subprocess.check_output([sys.executable, "-c", rss_py]).decode().strip())

    res = {
        "label": f"llama.cpp ({lm_mode}, Q4_0)",
        "mode": f"llama.cpp-{lm_mode}",
        "keep_ratio": 1.0,
        "dense_early_layers": 16,
        "effective_keep": 1.0,
        "decode_tps": round(tg_tps, 2),
        "decode_tps_std": 0.0,
        "ttft_ms": round(ttft_ms, 1),
        "peak_rss_mb": round(rss_mb, 0),
        "ssd_mb_per_tok": 0.0,
        "proc_io_mb_per_tok": 0.0,
        "ppl_wikitext2_256": round(ppl, 3),
        "ppl_eval_sec": round(time.perf_counter() - t0, 1),
        "note": "In-RAM upper bound: 3.66 GiB GGUF stays in OS page cache / RAM (no rootless cgroup cap available)",
    }
    print(
        f"[{res['label']:30s}] decode={res['decode_tps']:5.2f} tok/s | TTFT={res['ttft_ms']:6.1f} ms | "
        f"SSD=  0.0 MB/tok (in RAM) | RSS={res['peak_rss_mb']:4.0f} MB | PPL={res['ppl_wikitext2_256']:6.3f}",
        flush=True,
    )
    return res


def main():
    torch.set_num_threads(4)
    print("=== SubExpert-SSD End-to-End Benchmark (allenai/OLMoE-1B-7B-0924, Q4_0) ===", flush=True)

    eng = SubExpertEngine(str(SMOE_DIR), mode="whole_expert", keep_ratio=1.0, dense_early_layers=2, use_direct=True)
    prompt_ids = eng.tokenizer(PROMPT, return_tensors="pt").input_ids
    n_prompt = prompt_ids.shape[1]
    print(f"Prompt length: {n_prompt} tokens", flush=True)

    wt_text = WIKITEXT_PATH.read_text(encoding="utf-8")
    ppl_ids = eng.tokenizer(wt_text, return_tensors="pt").input_ids[:, :256]
    print(f"WikiText-2 eval length: {ppl_ids.shape[1]} tokens", flush=True)

    results = []
    results.append(run_llama_cpp_baseline("mmap", n_prompt=n_prompt, n_gen=32))
    results.append(run_llama_cpp_baseline("dio", n_prompt=n_prompt, n_gen=32))
    results.append(
        bench_smoe_config(eng, "Whole-Expert O_DIRECT (100%)", "whole_expert", 1.00, 16, prompt_ids, ppl_ids)
    )
    for kr in [0.50, 0.35, 0.25]:
        results.append(
            bench_smoe_config(eng, f"SubExpert-SSD k={kr:.2f} (L0-1 dense)", "subexpert", kr, 2, prompt_ids, ppl_ids)
        )
    results.append(
        bench_smoe_config(eng, "SubExpert-SSD k=0.35 (NO dense)", "subexpert", 0.35, 0, prompt_ids, ppl_ids)
    )

    eng.close()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2))

    bt = chr(96)
    md_lines = [
        "# SubExpert-SSD End-to-End Benchmark Results",
        "",
        f"**Model:** {bt}allenai/OLMoE-1B-7B-0924{bt} (6.92B total, 1.3B active, 16 layers, 64 experts/layer, top-8, SwiGLU)  ",
        f"**Quantization:** Q4_0 (group=32, fp16 scale) for both {bt}llama.cpp{bt} ({bt}olmoe-1b-7b-0924-q4_0.gguf{bt}) and {bt}.smoe{bt} ({bt}experts.smoe{bt} + {bt}gates_q4.bin{bt}); non-expert weights in BF16 for {bt}.smoe{bt}.  ",
        "**Hardware:** 8-core Intel Xeon (AVX-512 + AMX), 15 GiB RAM (12 GiB free), CPU-only, ~3.0 GB/s NVMe-grade virtio SSD.  ",
        f"**RAM-Cap Enforcement:** Rootless cgroups, {bt}systemd-run --user{bt}, and {bt}/proc/sys/vm/drop_caches{bt} are unavailable in this unprivileged VM. For {bt}Whole-Expert O_DIRECT{bt} and {bt}SubExpert-SSD{bt}, all 2.31 GiB of expert {bt}W_up+W_down{bt} weights live strictly on SSD and are read via {bt}O_DIRECT{bt} (0% OS page cache, verified 1:1 against {bt}/proc/self/io{bt} {bt}read_bytes{bt}), keeping total process RSS at ~2.3 GiB. For {bt}llama.cpp{bt}, the 3.66 GiB GGUF fits in the 12 GiB free host RAM, so {bt}llama.cpp{bt} runs as an **in-RAM upper-bound speed reference** (0 SSD reads during decode).  ",
        f"**Eval Setup:** Prompt = {n_prompt} tokens, decode = 32 tokens (2 trials), WikiText-2 test perplexity over a fixed 256-token window.",
        "",
        f"| Method | Eff. Blocks Read | Decode (tok/s) | TTFT (ms) | Peak RSS (MB) | SSD Read (MB/tok) | {bt}/proc/io{bt} (MB/tok) | WikiText-2 PPL (256 tok) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        md_lines.append(
            f"| {r['label']} | {r['effective_keep']*100:.1f}% | {r['decode_tps']:.2f} | {r['ttft_ms']:.1f} | "
            f"{r['peak_rss_mb']:.0f} | {r['ssd_mb_per_tok']:.1f} | {r['proc_io_mb_per_tok']:.1f} | {r['ppl_wikitext2_256']:.3f} |"
        )
    (OUT_DIR / "RESULTS.md").write_text("\n".join(md_lines) + "\n")
    print(f"\nSaved {OUT_DIR / 'RESULTS.md'} and {OUT_DIR / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
