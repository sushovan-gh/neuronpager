"""Same-session, interleaved RAM-capped baseline comparison runner.

Compares llama.cpp (mmap, no-mmap, dio, repack), Swap-MoE (expert-streaming,
expert-prefetch, expert-keep-recent), and NeuronPager (v0.5 Q4-gate and v0.6 G3
2-bit gate selector) on Qwen3-30B-A3B Q4_0 under identical Memory Balloon RAM
caps (10.1 GB and 8.1 GB MemAvailable, SwapTotal=0).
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

GGUF_PATH = "/workspace/local-giant-llm/models/qwen3-30b-gguf/Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_0.gguf"
SMOE_DIR = "/workspace/local-giant-llm/models/qwen3-30b-smoe"
LLAMA_BIN = "/workspace/local-giant-llm/tools/llama_cpp/llama-b13639/llama-completion"
SWAPMOE_BIN = "/workspace/local-giant-llm/tools/swap-moe/llama-completion"
NP_LIB = "/workspace/local-giant-llm/subexpert-ssd/neuronpager/libneuronpager_qwen3.so"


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


def make_adaptive(target: float) -> np.ndarray:
    k = np.full(48, target, dtype=np.float32)
    hi = np.clip([target + 0.45, target + 0.35, target + 0.25, target + 0.20, target + 0.20, target + 0.35], 0.1, 1.0)
    k[0], k[1], k[2], k[3], k[46], k[47] = hi
    excess = (k[0] + k[1] + k[2] + k[3] + k[46] + k[47]) - 6.0 * target
    k[4:46] = target - excess / 42.0
    return k


def run_cli_engine(label: str, binary: str, extra_args: list[str], n_gen: int, threads: int,
                   avail_before: float, avail_under: float, skip_prompts_on_fail: bool = True) -> dict:
    base_cmd = [binary, "-m", GGUF_PATH, "-n", str(n_gen), "--temp", "0", "-t", str(threads),
                "--no-conversation", "--single-turn", *extra_args]
    print(f"[{label}] MemAvail={avail_under:.0f} MB | Warmup ({n_gen} tok)...", flush=True)
    w_res = subprocess.run([*base_cmd, "-p", WARMUP_PROMPT], capture_output=True, text=True)
    if w_res.returncode != 0:
        print(f"  [{label}] WARMUP FAILED (rc={w_res.returncode})", flush=True)
        return {
            "name": label,
            "status": f"failed_rc_{w_res.returncode}",
            "mem_avail_before_mb": avail_before,
            "mem_avail_under_balloon_mb": avail_under,
            "stderr_tail": (w_res.stderr or w_res.stdout)[-500:],
        }

    dec_tps, ttft_ms, rss_mbs, ssd_mbs = [], [], [], []
    per_prompt = []
    for tag, prompt in PROMPTS:
        pg0 = get_pgpgin_kb()
        res = subprocess.run([*base_cmd, "-p", prompt], capture_output=True, text=True)
        pg1 = get_pgpgin_kb()
        if res.returncode != 0:
            print(f"  [{label}] {tag} FAILED (rc={res.returncode})", flush=True)
            return {
                "name": label,
                "status": f"failed_on_{tag}_rc_{res.returncode}",
                "mem_avail_before_mb": avail_before,
                "mem_avail_under_balloon_mb": avail_under,
                "stderr_tail": (res.stderr or res.stdout)[-500:],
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
        print(f"  [{label}] {tag:5s}: {tps:5.2f} tok/s | TTFT={ttft:7.1f} ms | RSS={rss:6.0f} MB | pgpgin={ssd_mb_tok:6.1f} MB/tok", flush=True)

    return {
        "name": label,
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


def run_neuronpager(label: str, g3: bool, keep: float, free_hits_max: float, cache_mb: int,
                    n_gen: int, threads: int, avail_before: float, avail_under: float) -> dict:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["NP_Q8_ATTN"] = "1"
    os.environ["NP_FREE_HITS"] = "1"
    os.environ["NP_FREE_HITS_MAX"] = f"{free_hits_max:.2f}"
    if g3:
        os.environ["NP_SSD_HAS_GATE"] = "1"
    else:
        os.environ.pop("NP_SSD_HAS_GATE", None)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SMOE_DIR)
    lib = ctypes.CDLL(NP_LIB)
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

    print(f"[{label}] MemAvail={avail_under:.0f} MB | cache={cache_mb} MB | Warmup ({n_gen} tok)...", flush=True)
    eng = lib.qwen3_create(SMOE_DIR.encode(), 512, cache_mb, 0, 0, 1)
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
        print(f"  [{label}] {tag:5s}: {tps:5.2f} tok/s | TTFT={ttft:7.1f} ms | SSD={ssd_mb_tok:5.1f} MB/tok | hit={hr:5.1f}%", flush=True)

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    lib.qwen3_destroy(eng)
    return {
        "name": label,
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


ENGINE_SPECS = {
    "llama_mmap": ("cli", "llama.cpp mmap --no-repack", LLAMA_BIN, ["-lm", "mmap", "--no-repack"]),
    "llama_repack": ("cli", "llama.cpp mmap (default repack)", LLAMA_BIN, ["-lm", "mmap"]),
    "llama_nommap": ("cli", "llama.cpp -lm none (no-mmap)", LLAMA_BIN, ["-lm", "none", "--no-repack"]),
    "llama_dio": ("cli", "llama.cpp -lm dio (DirectIO)", LLAMA_BIN, ["-lm", "dio", "--no-repack"]),
    "swapmoe_stream": ("cli", "Swap-MoE --expert-streaming", SWAPMOE_BIN, ["--no-repack", "--expert-streaming"]),
    "swapmoe_prefetch": ("cli", "Swap-MoE --expert-streaming --expert-prefetch", SWAPMOE_BIN, ["--no-repack", "--expert-streaming", "--expert-prefetch"]),
    "swapmoe_keep12": ("cli", "Swap-MoE --expert-streaming --expert-keep-recent 12", SWAPMOE_BIN, ["--no-repack", "--expert-streaming", "--expert-keep-recent", "12"]),
    "np_v05": ("np", "NeuronPager v0.5 (Q4 gate, k=0.50, FH=0.50)", False, 0.50, 0.50),
    "np_g3": ("np", "NeuronPager v0.6 G3 (Q2 sel, k=0.50, FH=0.50)", True, 0.50, 0.50),
}

DEFAULT_CACHE_MB = {
    (10100, "np_v05"): 2400,
    (10100, "np_g3"): 4400,
    (8100, "np_v05"): 300,
    (8100, "np_g3"): 2600,
}


def run_single(engine: str, target_avail_mb: int, n_gen: int, threads: int, out_json: Path, cache_mb: int | None = None):
    balloon = None
    try:
        balloon, before, after = start_balloon(target_avail_mb)
        print(f"\n[BALLOON] engine={engine} target={target_avail_mb} MB | MemAvail {before:.0f} -> {after:.0f} MB", flush=True)
        spec = ENGINE_SPECS[engine]
        if spec[0] == "cli":
            _, label, binary, extra = spec
            res = run_cli_engine(label, binary, extra, n_gen, threads, before, after)
        else:
            _, label, is_g3, keep, fh = spec
            cm = cache_mb if cache_mb is not None else DEFAULT_CACHE_MB[(target_avail_mb, engine)]
            res = run_neuronpager(label, is_g3, keep, fh, cm, n_gen, threads, before, after)
        res["engine_id"] = engine
        res["target_avail_mb"] = target_avail_mb
        res["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=2))
        print(f"[SAVED] {out_json}", flush=True)
    finally:
        stop_balloon(balloon)


def run_suite(out_dir: Path, n_gen: int, threads: int, skip_existing: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    schedule = [
        # Fast negative checks at 10.1 GB
        (10100, "llama_nommap"),
        (10100, "llama_dio"),
        (10100, "llama_repack"),
        # 10.1 GB interleaved suite
        (10100, "llama_mmap"),
        (10100, "np_v05"),
        (10100, "swapmoe_stream"),
        (10100, "np_g3"),
        (10100, "swapmoe_prefetch"),
        (10100, "swapmoe_keep12"),
        # 8.1 GB interleaved suite
        (8100, "llama_mmap"),
        (8100, "np_g3"),
        (8100, "swapmoe_stream"),
        (8100, "np_v05"),
        (8100, "swapmoe_prefetch"),
        (8100, "swapmoe_keep12"),
    ]
    for cap, eng in schedule:
        out_json = out_dir / f"{cap}_{eng}.json"
        if skip_existing and out_json.exists():
            print(f"[SKIP] {out_json} already exists", flush=True)
            continue
        cmd = [
            sys.executable, __file__,
            "--engine", eng,
            "--target-avail-mb", str(cap),
            "--n-gen", str(n_gen),
            "--threads", str(threads),
            "--out-json", str(out_json),
        ]
        print(f"\n>>> Running {cap} MB / {eng} ...", flush=True)
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"[WARN] Subprocess for {cap}/{eng} exited with {r.returncode}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", action="store_true", help="Run full interleaved 10.1 GB and 8.1 GB suite")
    ap.add_argument("--engine", choices=list(ENGINE_SPECS.keys()))
    ap.add_argument("--target-avail-mb", type=int, default=10100)
    ap.add_argument("--cache-mb", type=int, default=None)
    ap.add_argument("--n-gen", type=int, default=256)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out-json", type=str)
    ap.add_argument("--out-dir", type=str, default="/workspace/local-giant-llm/subexpert-ssd/results/baselines")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    if args.suite:
        run_suite(Path(args.out_dir), args.n_gen, args.threads, args.skip_existing)
    else:
        if not args.engine or not args.out_json:
            ap.error("--engine and --out-json are required unless --suite is set")
        run_single(args.engine, args.target_avail_mb, args.n_gen, args.threads, Path(args.out_json), args.cache_mb)


if __name__ == "__main__":
    main()
