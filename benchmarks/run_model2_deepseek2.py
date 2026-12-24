"""Same-session, interleaved RAM-capped benchmarks & WikiText-2 PPL sweep for DeepSeek-V2-Lite-Chat.

Compares llama.cpp (mmap --no-repack -c 512), Swap-MoE (--expert-streaming -c 512), and NeuronPager v0.5
(k=0.60 lossless and k=0.50) on DeepSeek-V2-Lite-Chat Q4_0 (15.7B total / 2.4B active, 8.91 GB GGUF)
under verified Memory Balloon RAM caps mirroring 46% (4,100 MB) and 57% (5,100 MB) of model file size.
"""
import argparse
import ctypes
import json
import os
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

PROMPTS = [
    ("code", "Write a clean Python implementation of a thread-safe LRU cache with O(1) get and put operations, including unit tests:\n\nimport threading\n"),
    ("math", "Prove that the sum of the first n positive odd integers equals n^2 by mathematical induction, and then generalize the proof to show how telescopic sums work:\n\n"),
    ("chat", "User: I have a laptop with 16 GB of RAM and a fast NVMe SSD, and I want to run a 30B parameter language model locally. What are the main bottlenecks and how can I optimize throughput?\nAssistant: "),
    ("tech", "In modern operating systems, direct I/O (O_DIRECT) bypasses the kernel page cache to avoid double buffering and unpredictable page-reclaim stalls. Explain how user-space buffer pools and ascending-offset batching improve NVMe read throughput:\n\n"),
    ("prose", "The transition from maritime trade routes to transcontinental railroads in the nineteenth century reshaped global commerce and urban geography. Describe the economic and social consequences of this shift:\n\n"),
]
WARMUP_PROMPT = "Explain how Mixture-of-Experts neural networks route tokens to sparse sub-networks and why memory bandwidth limits autoregressive decoding:\n\n"

GGUF_PATH = "/workspace/local-giant-llm/models/deepseek-v2-lite-gguf/DeepSeek-V2-Lite-Chat-Q4_0.gguf"
NPG_DIR = "/workspace/local-giant-llm/models/deepseek-v2-lite-npg"
WIKITEXT_EVAL = "/workspace/local-giant-llm/data/wikitext2_test_eval.txt"
LLAMA_BIN = "/workspace/local-giant-llm/tools/llama_cpp/llama-b13639/llama-completion"
SWAPMOE_BIN = "/workspace/local-giant-llm/tools/swap-moe/llama-completion"
NP_LIB = "/workspace/local-giant-llm/subexpert-ssd/neuronpager/libneuronpager_deepseek2.so"
OUT_DIR = Path("/workspace/local-giant-llm/subexpert-ssd/results/model2")
BOS_ID = 100000
CTX_LEN = 512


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


def start_balloon(target_avail_mb: int):
    before = get_mem_avail_mb()
    alloc_mb = int(round(before - target_avail_mb))
    if alloc_mb <= 64:
        return None, before, before
    code = (
        f"import ctypes, signal, time, sys\n"
        f"n = {alloc_mb} * 1024 * 1024\n"
        f"buf = bytearray(n)\n"
        f"for i in range(0, n, 4096): buf[i] = 1\n"
        f"print('BALLOON_READY', flush=True)\n"
        f"ctypes.CDLL('libc.so.6').prctl(1, signal.SIGTERM)\n"
        f"signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))\n"
        f"while True: time.sleep(60)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    line = proc.stdout.readline().strip()
    if line != "BALLOON_READY":
        proc.kill()
        raise RuntimeError(f"Balloon failed: {line!r} / {proc.stderr.read()}")
    after = get_mem_avail_mb()
    return proc, before, after


def stop_balloon(proc) -> None:
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def check_balloon_alive(balloon, stage: str) -> None:
    if balloon is not None and balloon.poll() is not None:
        raise RuntimeError(f"BALLOON DIED (rc={balloon.returncode}) during {stage}!")


def load_ds2_lib():
    lib = ctypes.CDLL(NP_LIB)
    lib.ds2_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.ds2_create.restype = ctypes.c_void_p
    lib.ds2_set_whole_expert.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ds2_set_keep_uniform.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.ds2_reset_kv.argtypes = [ctypes.c_void_p]
    lib.ds2_reset_stats.argtypes = [ctypes.c_void_p]
    lib.ds2_forward_token.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    lib.ds2_forward_token.restype = ctypes.c_int
    lib.ds2_eval_ppl_half.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int]
    lib.ds2_eval_ppl_half.restype = ctypes.c_double
    lib.ds2_get_stats.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
    ]
    lib.ds2_destroy.argtypes = [ctypes.c_void_p]
    return lib


def run_cli_engine(label: str, binary: str, extra_args: list[str], n_gen: int, threads: int,
                   avail_before: float, avail_under: float, balloon) -> dict:
    base_cmd = [binary, "-m", GGUF_PATH, "-c", str(CTX_LEN), "-n", str(n_gen), "--temp", "0", "-t", str(threads),
                "--no-conversation", "--single-turn", "--no-display-prompt", *extra_args]

    print(f"[{label}] MemAvail={avail_under:.0f} MB | c={CTX_LEN} | Warmup ({n_gen} tok)...", flush=True)
    w = subprocess.run(base_cmd + ["-p", WARMUP_PROMPT], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    check_balloon_alive(balloon, f"{label} warmup")
    if w.returncode != 0:
        return {"name": label, "status": f"failed_warmup_rc_{w.returncode}", "stderr_tail": (w.stderr or w.stdout)[-500:]}

    dec_tps, ttft_ms, rss_mbs, ssd_mbs = [], [], [], []
    per_prompt = []
    for tag, prompt in PROMPTS:
        pg0 = get_pgpgin_kb()
        res = subprocess.run(base_cmd + ["-p", prompt], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        pg1 = get_pgpgin_kb()
        check_balloon_alive(balloon, f"{label} {tag}")
        if res.returncode != 0:
            return {"name": label, "status": f"failed_{tag}_rc_{res.returncode}", "stderr_tail": (res.stderr or res.stdout)[-500:]}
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
        print(f"  [{label}] {tag:5s}: {tps:5.2f} tok/s | TTFT={ttft:7.1f} ms | RSS={rss:6.0f} MB | pgpgin={ssd_mb_tok:6.1f} MB/tok", flush=True)

    return {
        "name": label,
        "status": "ok",
        "balloon_alive": balloon is None or balloon.poll() is None,
        "ctx_len": CTX_LEN,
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


def run_neuronpager(label: str, keep: float, free_hits_max: float, cache_mb: int,
                    n_gen: int, threads: int, avail_before: float, avail_under: float, balloon) -> dict:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["NP_FREE_HITS_MAX"] = str(free_hits_max)
    tok = Tokenizer.from_file(f"{NPG_DIR}/tokenizer.json")
    lib = load_ds2_lib()

    print(f"[{label}] MemAvail={avail_under:.0f} MB | c={CTX_LEN} | cache={cache_mb} MB | k={keep:.2f} | FH={free_hits_max:.2f} | Warmup ({n_gen} tok)...", flush=True)
    eng = lib.ds2_create(NPG_DIR.encode(), CTX_LEN, cache_mb, 0, 0, 1)
    assert eng, "ds2_create returned NULL"
    lib.ds2_set_whole_expert(eng, 1 if keep >= 0.999 else 0)
    lib.ds2_set_keep_uniform(eng, ctypes.c_float(keep))

    wids = [BOS_ID] + tok.encode(WARMUP_PROMPT, add_special_tokens=False).ids
    lib.ds2_reset_kv(eng)
    for i, t in enumerate(wids):
        nt = lib.ds2_forward_token(eng, int(t), 1 if i == len(wids) - 1 else 0, None)
    for _ in range(n_gen - 1):
        nt = lib.ds2_forward_token(eng, nt, 1, None)
    check_balloon_alive(balloon, f"{label} warmup")

    dec_tps, ttft_ms, ssd_mbs, hit_rates = [], [], [], []
    per_prompt = []
    for tag, prompt in PROMPTS:
        pids = [BOS_ID] + tok.encode(prompt, add_special_tokens=False).ids
        lib.ds2_reset_kv(eng)
        lib.ds2_reset_stats(eng)
        t0 = time.perf_counter()
        for i, t in enumerate(pids):
            nt = lib.ds2_forward_token(eng, int(t), 1 if i == len(pids) - 1 else 0, None)
        ttft = (time.perf_counter() - t0) * 1000.0

        lib.ds2_reset_stats(eng)
        t1 = time.perf_counter()
        n_steps = n_gen - 1
        for _ in range(n_steps):
            nt = lib.ds2_forward_token(eng, nt, 1, None)
        dt = time.perf_counter() - t1
        check_balloon_alive(balloon, f"{label} {tag}")

        sb, h, m = ctypes.c_int64(), ctypes.c_int64(), ctypes.c_int64()
        t6 = (ctypes.c_double * 6)()
        lib.ds2_get_stats(eng, ctypes.byref(sb), t6, ctypes.byref(h), ctypes.byref(m))
        tps = n_steps / dt
        ssd_mb_tok = sb.value / (1024 * 1024) / n_steps
        hr = h.value / max(1, h.value + m.value) * 100.0
        dec_tps.append(tps)
        ttft_ms.append(ttft)
        ssd_mbs.append(ssd_mb_tok)
        hit_rates.append(hr)
        per_prompt.append({
            "tag": tag, "decode_tps": tps, "ttft_ms": ttft,
            "ssd_mb_per_tok": ssd_mb_tok, "hit_rate_pct": hr,
            "timings_s": [round(t6[i], 3) for i in range(6)],
        })
        print(f"  [{label}] {tag:5s}: {tps:5.2f} tok/s | TTFT={ttft:7.1f} ms | SSD={ssd_mb_tok:5.1f} MB/tok | hit={hr:5.1f}%", flush=True)

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    lib.ds2_destroy(eng)
    return {
        "name": label,
        "status": "ok",
        "balloon_alive": balloon is None or balloon.poll() is None,
        "ctx_len": CTX_LEN,
        "mem_avail_before_mb": avail_before,
        "mem_avail_under_balloon_mb": avail_under,
        "cache_mb": cache_mb,
        "keep": keep,
        "free_hits_max": free_hits_max,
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


ENGINE_SPECS = {
    "llama_mmap": ("cli", "llama.cpp mmap --no-repack (-c 512)", LLAMA_BIN, ["-lm", "mmap", "--no-repack"]),
    "swapmoe_stream": ("cli", "Swap-MoE --expert-streaming (-c 512)", SWAPMOE_BIN, ["--no-repack", "--expert-streaming"]),
    "np_k60": ("np", "NeuronPager v0.5 (k=0.60, FH=0.50)", 0.60, 0.50),
    "np_k50": ("np", "NeuronPager v0.5 (k=0.50, FH=0.50)", 0.50, 0.50),
}

DEFAULT_CACHE_MB = {
    5100: 850,
    4100: 128,
}


def run_single_bench(engine: str, target_avail_mb: int, n_gen: int, threads: int, out_json: Path, cache_mb: int | None):
    balloon = None
    try:
        balloon, before, after = start_balloon(target_avail_mb)
        print(f"\n[BALLOON] engine={engine} target={target_avail_mb} MB | MemAvail {before:.0f} -> {after:.0f} MB", flush=True)
        spec = ENGINE_SPECS[engine]
        if spec[0] == "cli":
            _, label, binary, extra_args = spec
            res = run_cli_engine(label, binary, extra_args, n_gen, threads, before, after, balloon)
        else:
            _, label, keep, fh = spec
            cm = cache_mb if cache_mb is not None else DEFAULT_CACHE_MB[target_avail_mb]
            res = run_neuronpager(label, keep, fh, cm, n_gen, threads, before, after, balloon)
        res["engine_key"] = engine
        res["target_avail_mb"] = target_avail_mb
        res["n_gen"] = n_gen
        res["threads"] = threads
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=2))
        print(f"[SAVED] {out_json} -> {res.get('decode_tps_mean', 0):.2f} tok/s | RSS={res.get('rss_mb_max', 0):.0f} MB | balloon_alive={res.get('balloon_alive')}", flush=True)
    finally:
        stop_balloon(balloon)


def run_suite(n_gen: int, threads: int):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    engines_order = ["llama_mmap", "np_k60", "swapmoe_stream", "np_k50"]

    for cap in [5100, 4100]:
        for eng in engines_order:
            out_json = OUT_DIR / f"v2_{cap}_{eng}.json"
            if out_json.exists():
                print(f"[SKIP] {out_json} already exists", flush=True)
                continue
            subprocess.run(
                [
                    sys.executable, __file__, "--mode", "bench",
                    "--engine", eng, "--target-avail-mb", str(cap),
                    "--n-gen", str(n_gen), "--threads", str(threads),
                    "--out", str(out_json),
                ],
                check=True,
            )
            time.sleep(2)

    print("\n=== V2 SUITE COMPLETE ===", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["suite", "bench"], default="suite")
    p.add_argument("--engine", default="llama_mmap")
    p.add_argument("--target-avail-mb", type=int, default=5100)
    p.add_argument("--n-gen", type=int, default=256)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--cache-mb", type=int, default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    if args.mode == "bench":
        run_single_bench(args.engine, args.target_avail_mb, args.n_gen, args.threads, Path(args.out), args.cache_mb)
    else:
        run_suite(args.n_gen, args.threads)


if __name__ == "__main__":
    main()
