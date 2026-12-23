"""v0.5 Fair RAM-Capped Benchmark Runner (Memory Balloon).
Because SwapTotal=0 on this host, touching anonymous pages in a balloon process pins them in physical RAM,
reducing system-wide MemAvailable to an exact target (e.g., 10,100 MB or 8,100 MB) for EVERY engine equally.
"""
import argparse
import ctypes
import json
import os
import re
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PROMPTS = [
    ("code", "Write a clean Python implementation of a thread-safe LRU cache with O(1) get and put operations, including unit tests:\n\nimport threading\n"),
    ("math", "Prove that the sum of the first n positive odd integers equals n^2 by mathematical induction, and then generalize the proof to show how telescopic sums work:\n\n"),
    ("chat", "User: I have a laptop with 16 GB of RAM and a fast NVMe SSD, and I want to run a 30B parameter language model locally. What are the main bottlenecks and how can I optimize throughput?\nAssistant: "),
    ("tech", "In modern operating systems, direct I/O (O_DIRECT) bypasses the kernel page cache to avoid double buffering and unpredictable page-reclaim stalls. Explain how user-space buffer pools and ascending-offset batching improve NVMe read throughput:\n\n"),
    ("prose", "The transition from maritime trade routes to transcontinental railroads in the nineteenth century reshaped global commerce and urban geography. Describe the economic and social consequences of this shift:\n\n"),
]
WARMUP_PROMPT = "Explain how Mixture-of-Experts neural networks route tokens to sparse sub-networks and why memory bandwidth limits autoregressive decoding:\n\n"


def get_mem_avail_mb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def get_pgpgin_kb() -> int:
    with open("/proc/vmstat") as f:
        for line in f:
            if line.startswith("pgpgin "):
                return int(line.split()[1])
    return 0


def start_balloon(target_avail_mb: int) -> tuple[subprocess.Popen | None, float, float]:
    before = get_mem_avail_mb()
    alloc_mb = int(round(before - target_avail_mb))
    if alloc_mb <= 64:
        return None, before, before
    code = (
        f"import mmap, signal, time, sys\n"
        f"n = {alloc_mb} * 1024 * 1024\n"
        f"buf = bytearray(n)\n"
        f"for i in range(0, n, 4096): buf[i] = 1\n"
        f"print('BALLOON_READY', flush=True)\n"
        f"signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))\n"
        f"while True: time.sleep(60)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    line = proc.stdout.readline().strip()
    if line != "BALLOON_READY":
        proc.kill()
        raise RuntimeError(f"Balloon failed to start: {line!r} / {proc.stderr.read()}")
    after = get_mem_avail_mb()
    return proc, before, after


def stop_balloon(proc: subprocess.Popen | None) -> None:
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def make_adaptive(target: float) -> np.ndarray:
    k = np.full(48, target, dtype=np.float32)
    hi = np.clip([target + 0.45, target + 0.35, target + 0.25, target + 0.20, target + 0.20, target + 0.35], 0.1, 1.0)
    k[0], k[1], k[2], k[3], k[46], k[47] = hi
    excess = (k[0] + k[1] + k[2] + k[3] + k[46] + k[47]) - 6.0 * target
    k[4:46] = target - excess / 42.0
    return k


def run_llama(repack: bool, n_gen: int, threads: int, avail_before: float, avail_under: float) -> dict:
    gguf = "/workspace/local-giant-llm/models/qwen3-30b-gguf/Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_0.gguf"
    llama_bin = "/workspace/local-giant-llm/tools/llama_cpp/llama-b13639/llama-completion"
    extra = [] if repack else ["--no-repack"]

    print(f"[llama.cpp repack={repack}] MemAvailable={avail_under:.0f} MB | Warming up (1x {n_gen}-tok pass)...", flush=True)
    w_res = subprocess.run(
        [llama_bin, "-m", gguf, "-p", WARMUP_PROMPT, "-n", str(n_gen), "--temp", "0",
         "-t", str(threads), "-lm", "mmap", *extra, "--no-conversation", "--single-turn"],
        capture_output=True, text=True,
    )
    if w_res.returncode != 0:
        print(f"  [llama.cpp repack={repack}] WARMUP FAILED (rc={w_res.returncode})", flush=True)
        return {
            "name": f"llama.cpp mmap {'repack' if repack else '--no-repack'} (capped)",
            "status": f"failed_rc_{w_res.returncode}",
            "mem_avail_before_mb": avail_before,
            "mem_avail_under_balloon_mb": avail_under,
            "stderr_tail": w_res.stderr[-500:],
        }

    dec_tps, ttft_ms, rss_mbs, ssd_mbs = [], [], [], []
    per_prompt = []
    for tag, prompt in PROMPTS:
        pg0 = get_pgpgin_kb()
        res = subprocess.run(
            [llama_bin, "-m", gguf, "-p", prompt, "-n", str(n_gen), "--temp", "0",
             "-t", str(threads), "-lm", "mmap", *extra, "--no-conversation", "--single-turn"],
            capture_output=True, text=True,
        )
        pg1 = get_pgpgin_kb()
        if res.returncode != 0:
            print(f"  [llama.cpp] {tag} FAILED (rc={res.returncode})", flush=True)
            return {
                "name": f"llama.cpp mmap {'repack' if repack else '--no-repack'} (capped)",
                "status": f"failed_on_{tag}_rc_{res.returncode}",
                "mem_avail_before_mb": avail_before,
                "mem_avail_under_balloon_mb": avail_under,
                "stderr_tail": res.stderr[-500:],
            }
        err = res.stderr
        m_eval = re.search(r"eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs\s*\([^,]+,\s*([\d.]+)\s*tokens per second\)", err)
        m_peval = re.search(r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens", err)
        tps = float(m_eval.group(3)) if m_eval else 0.0
        n_runs = int(m_eval.group(2)) if m_eval else n_gen
        ttft = float(m_peval.group(1)) if m_peval else 0.0
        rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0
        ssd_mb_tok = max(0, pg1 - pg0) / 1024.0 / max(1, n_runs)
        dec_tps.append(tps)
        ttft_ms.append(ttft)
        rss_mbs.append(rss)
        ssd_mbs.append(ssd_mb_tok)
        per_prompt.append({"tag": tag, "decode_tps": tps, "ttft_ms": ttft, "rss_mb": rss, "ssd_pgpgin_mb_per_tok": ssd_mb_tok})
        print(f"  [llama.cpp repack={repack}] {tag:5s}: {tps:5.2f} tok/s | TTFT={ttft:7.1f} ms | RSS={rss:6.0f} MB | pgpgin={ssd_mb_tok:6.1f} MB/tok", flush=True)

    return {
        "name": f"llama.cpp mmap {'repack' if repack else '--no-repack'} (capped)",
        "status": "ok",
        "mem_avail_before_mb": avail_before,
        "mem_avail_under_balloon_mb": avail_under,
        "decode_tps_mean": float(np.mean(dec_tps)),
        "decode_tps_std": float(np.std(dec_tps, ddof=1)),
        "ttft_ms_mean": float(np.mean(ttft_ms)),
        "ttft_ms_std": float(np.std(ttft_ms, ddof=1)),
        "rss_mb_max": float(np.max(rss_mbs)),
        "ssd_mb_per_tok_mean": float(np.mean(ssd_mbs)),
        "ssd_mb_per_tok_std": float(np.std(ssd_mbs, ddof=1)),
        "per_prompt": per_prompt,
    }


def run_c99(mode: str, keep: float, cache_mb: int, n_gen: int, threads: int, avail_before: float, avail_under: float) -> dict:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["SMOE_Q8_ATTN"] = "1"
    from transformers import AutoTokenizer

    smoe_dir = "/workspace/local-giant-llm/models/qwen3-30b-smoe"
    tok = AutoTokenizer.from_pretrained(smoe_dir)
    lib = ctypes.CDLL("/workspace/local-giant-llm/subexpert-ssd/subexpert_ssd/libsubexpert_qwen3.so")
    lib.qwen3_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.qwen3_create.restype = ctypes.c_void_p
    lib.qwen3_set_mode.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
    lib.qwen3_set_layer_keeps.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.qwen3_reset_kv.argtypes = [ctypes.c_void_p]
    lib.qwen3_reset_stats.argtypes = [ctypes.c_void_p]
    lib.qwen3_forward_token.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    lib.qwen3_forward_token.restype = ctypes.c_int
    lib.qwen3_get_stats.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
    ]
    lib.qwen3_destroy.argtypes = [ctypes.c_void_p]

    eng = lib.qwen3_create(smoe_dir.encode(), 512, cache_mb, 0, 0, 1)
    if mode == "whole":
        lib.qwen3_set_mode(eng, 1, 1.0)
    else:
        arr = make_adaptive(keep)
        lib.qwen3_set_layer_keeps(eng, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))

    wids = tok.encode(WARMUP_PROMPT, add_special_tokens=False)
    lib.qwen3_reset_kv(eng)
    for i, t in enumerate(wids):
        nt = lib.qwen3_forward_token(eng, int(t), 1 if i == len(wids) - 1 else 0, None)
    for _ in range(n_gen - 1):
        nt = lib.qwen3_forward_token(eng, nt, 1, None)

    dec_tps, ttft_ms, ssd_mbs, hit_rates = [], [], [], []
    per_prompt = []
    for tag, prompt in PROMPTS:
        pids = tok.encode(prompt, add_special_tokens=False)
        lib.qwen3_reset_kv(eng)
        lib.qwen3_reset_stats(eng)
        t0 = time.perf_counter()
        for i, t in enumerate(pids):
            nt = lib.qwen3_forward_token(eng, int(t), 1 if i == len(pids) - 1 else 0, None)
        ttft = (time.perf_counter() - t0) * 1000.0

        lib.qwen3_reset_stats(eng)
        t1 = time.perf_counter()
        n_steps = n_gen - 1
        for _ in range(n_steps):
            nt = lib.qwen3_forward_token(eng, nt, 1, None)
        dt = time.perf_counter() - t1

        sb, h, m = ctypes.c_int64(), ctypes.c_int64(), ctypes.c_int64()
        t5 = (ctypes.c_double * 5)()
        lib.qwen3_get_stats(eng, ctypes.byref(sb), ctypes.byref(h), ctypes.byref(m), t5)
        tps = n_steps / dt
        ssd_mb_tok = sb.value / (1024 * 1024) / n_steps
        hr = h.value / max(1, h.value + m.value) * 100.0
        dec_tps.append(tps)
        ttft_ms.append(ttft)
        ssd_mbs.append(ssd_mb_tok)
        hit_rates.append(hr)
        per_prompt.append({"tag": tag, "decode_tps": tps, "ttft_ms": ttft, "ssd_mb_per_tok": ssd_mb_tok, "hit_rate_pct": hr})
        print(f"  [C99 {mode} k={keep:.2f} cache={cache_mb}MB] {tag:5s}: {tps:5.2f} tok/s | TTFT={ttft:7.1f} ms | SSD={ssd_mb_tok:5.1f} MB/tok | hit={hr:5.1f}%", flush=True)

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    lib.qwen3_destroy(eng)
    return {
        "name": f"C99 Q8-Attn {'Whole-Expert' if mode == 'whole' else f'SubExpert Adaptive k={keep:.2f}'} (balloon)",
        "status": "ok",
        "mem_avail_before_mb": avail_before,
        "mem_avail_under_balloon_mb": avail_under,
        "cache_mb": cache_mb,
        "decode_tps_mean": float(np.mean(dec_tps)),
        "decode_tps_std": float(np.std(dec_tps, ddof=1)),
        "ttft_ms_mean": float(np.mean(ttft_ms)),
        "ttft_ms_std": float(np.std(ttft_ms, ddof=1)),
        "rss_mb_max": rss_mb,
        "ssd_mb_per_tok_mean": float(np.mean(ssd_mbs)),
        "ssd_mb_per_tok_std": float(np.std(ssd_mbs, ddof=1)),
        "hit_rate_pct_mean": float(np.mean(hit_rates)),
        "per_prompt": per_prompt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["llama", "c99"], required=True)
    ap.add_argument("--target-avail-mb", type=int, required=True)
    ap.add_argument("--repack", action="store_true")
    ap.add_argument("--mode", choices=["whole", "subexpert"], default="subexpert")
    ap.add_argument("--keep", type=float, default=0.60)
    ap.add_argument("--cache-mb", type=int, default=2600)
    ap.add_argument("--n-gen", type=int, default=256)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    balloon = None
    try:
        balloon, before, after = start_balloon(args.target_avail_mb)
        print(f"[BALLOON] target={args.target_avail_mb} MB | MemAvailable before={before:.0f} MB -> under balloon={after:.0f} MB", flush=True)
        if args.worker == "llama":
            res = run_llama(args.repack, args.n_gen, args.threads, before, after)
        else:
            res = run_c99(args.mode, args.keep, args.cache_mb, args.n_gen, args.threads, before, after)
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(res, f, indent=2)
        print(f"SAVED {args.out_json} (status={res.get('status')})", flush=True)
    finally:
        stop_balloon(balloon)
        print(f"[BALLOON] Released. MemAvailable={get_mem_avail_mb():.0f} MB", flush=True)


if __name__ == "__main__":
    main()
