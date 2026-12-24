#!/usr/bin/env python3
"""MMLU 0-shot evaluation (next-token logprob over A/B/C/D) for llama.cpp and NeuronPager."""
import argparse, ctypes, json, math, os, subprocess, sys, time, urllib.request
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

SMOE_DIR = "/workspace/local-giant-llm/models/qwen3-30b-smoe"
GGUF_PATH = "/workspace/local-giant-llm/models/qwen3-30b-gguf/Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_0.gguf"
LLAMA_SERVER = "/workspace/local-giant-llm/tools/llama_cpp/llama-b13639/llama-server"
LIB_PATH = "/workspace/local-giant-llm/subexpert-ssd/neuronpager/libneuronpager_qwen3.so"
DATA_PATH = "/workspace/local-giant-llm/data/mmlu_strat228_seed0.json"

CHOICE_TOKENS = [" A", " B", " C", " D"]
CHOICE_IDS = [362, 425, 356, 422]  # verified for Qwen3 tokenizer

def format_prompt(item: dict) -> str:
    subj = item["subject"].replace("_", " ")
    c = item["choices"]
    return (
        f"The following are multiple choice questions (with answers) about {subj}.\n\n"
        f"{item['question']}\n"
        f"A. {c[0]}\nB. {c[1]}\nC. {c[2]}\nD. {c[3]}\nAnswer:"
    )

def make_hand(target: float) -> np.ndarray:
    if target >= 0.999:
        return np.ones(48, dtype=np.float32)
    k = np.full(48, target, dtype=np.float32)
    hi = np.clip([target+0.45, target+0.35, target+0.25, target+0.20, target+0.20, target+0.35], 0.1, 1.0)
    k[0], k[1], k[2], k[3], k[46], k[47] = hi
    excess = float((k[0]+k[1]+k[2]+k[3]+k[46]+k[47]) - 6.0 * target)
    k[4:46] = target - excess / 42.0
    return k

def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)

def start_llama_server(port: int, threads: int) -> subprocess.Popen:
    cmd = [
        LLAMA_SERVER, "-m", GGUF_PATH, "-t", str(threads), "-c", "2048",
        "--no-repack", "--port", str(port), "--host", "127.0.0.1", "-ngl", "0",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}/health"
    for _ in range(120):
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(1.0)
    proc.kill()
    raise RuntimeError("llama-server failed to become healthy")

def eval_llama(items: list[dict], tok, out_jsonl: Path, port: int, threads: int) -> list[dict]:
    done = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["idx"]] = r
    proc = start_llama_server(port, threads)
    try:
        t0 = time.perf_counter()
        with open(out_jsonl, "a") as fout:
            for idx, item in enumerate(items):
                if idx in done:
                    continue
                pids = tok.encode(format_prompt(item), add_special_tokens=False)
                req_body = json.dumps({
                    "prompt": pids,
                    "n_predict": 1,
                    "temperature": 0.0,
                    "n_probs": 64,
                    "cache_prompt": False,
                }).encode()
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/completion",
                    data=req_body,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=180) as resp:
                    res = json.loads(resp.read().decode())
                # Extract logprobs for CHOICE_IDS / CHOICE_TOKENS
                lp = [-1e9] * 4
                probs_list = res.get("completion_probabilities", [])
                if probs_list:
                    top_p = probs_list[0].get("top_logprobs") or probs_list[0].get("probs") or []
                    for entry in top_p:
                        tid = entry.get("id")
                        tok_s = entry.get("tok_str", entry.get("token", ""))
                        val = entry.get("logprob", math.log(max(entry.get("prob", 1e-12), 1e-12)))
                        for ci, (cid, cstr) in enumerate(zip(CHOICE_IDS, CHOICE_TOKENS)):
                            if tid == cid or tok_s == cstr:
                                lp[ci] = float(val)
                pred = int(np.argmax(lp))
                gold = int(item["answer"])
                rec = {"idx": idx, "subject": item["subject"], "gold": gold, "pred": pred, "correct": int(pred == gold), "logprobs": lp}
                done[idx] = rec
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                if (len(done) % 25 == 0) or (len(done) == len(items)):
                    acc = sum(r["correct"] for r in done.values()) / len(done) * 100
                    print(f"[llama MMLU] {len(done)}/{len(items)} | acc={acc:.2f}% | elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
    return [done[i] for i in range(len(items))]

def eval_neuronpager(items: list[dict], tok, out_jsonl: Path, keep: float, cache_mb: int) -> list[dict]:
    done = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["idx"]] = r
    if len(done) == len(items):
        return [done[i] for i in range(len(items))]

    lib = ctypes.CDLL(LIB_PATH)
    lib.qwen3_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.qwen3_create.restype = ctypes.c_void_p
    lib.qwen3_set_layer_keeps.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
    lib.qwen3_reset_kv.argtypes = [ctypes.c_void_p]
    lib.qwen3_forward_token.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    lib.qwen3_forward_token.restype = ctypes.c_int
    lib.qwen3_destroy.argtypes = [ctypes.c_void_p]

    V = int(json.loads((Path(SMOE_DIR) / "config.json").read_text())["vocab_size"])
    logits = np.empty(V, dtype=np.float32)
    eng = lib.qwen3_create(SMOE_DIR.encode(), 2048, cache_mb, 0, 0, 1)
    arr = make_hand(keep)
    lib.qwen3_set_layer_keeps(eng, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    t0 = time.perf_counter()
    try:
        with open(out_jsonl, "a") as fout:
            for idx, item in enumerate(items):
                if idx in done:
                    continue
                pids = tok.encode(format_prompt(item), add_special_tokens=False)
                lib.qwen3_reset_kv(eng)
                for i, tid in enumerate(pids):
                    need_l = 1 if i == len(pids) - 1 else 0
                    lib.qwen3_forward_token(
                        eng, int(tid), need_l,
                        logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if need_l else None,
                    )
                lp = [float(logits[cid]) for cid in CHOICE_IDS]
                pred = int(np.argmax(lp))
                gold = int(item["answer"])
                rec = {"idx": idx, "subject": item["subject"], "gold": gold, "pred": pred, "correct": int(pred == gold), "logprobs": lp}
                done[idx] = rec
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                if (len(done) % 25 == 0) or (len(done) == len(items)):
                    acc = sum(r["correct"] for r in done.values()) / len(done) * 100
                    print(f"[NP MMLU k={keep:.2f} cache={cache_mb}] {len(done)}/{len(items)} | acc={acc:.2f}% | elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    finally:
        lib.qwen3_destroy(eng)
    return [done[i] for i in range(len(items))]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["llama", "neuronpager"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--limit", type=int, default=228)
    ap.add_argument("--keep", type=float, default=0.50)
    ap.add_argument("--cache-mb", type=int, default=2400)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--out-dir", default="/workspace/local-giant-llm/subexpert-ssd/results/evals")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = json.loads(Path(DATA_PATH).read_text())[:args.limit]
    tok = AutoTokenizer.from_pretrained(SMOE_DIR)
    out_jsonl = out_dir / f"mmlu_{args.name}.jsonl"

    if args.engine == "llama":
        recs = eval_llama(items, tok, out_jsonl, args.port, args.threads)
    else:
        recs = eval_neuronpager(items, tok, out_jsonl, args.keep, args.cache_mb)

    k = sum(r["correct"] for r in recs)
    n = len(recs)
    lo, hi = wilson_ci(k, n)
    summary = {
        "benchmark": "mmlu_0shot_strat",
        "name": args.name,
        "engine": args.engine,
        "n": n,
        "correct": k,
        "accuracy": k / n,
        "ci95_low": lo,
        "ci95_high": hi,
        "keep": args.keep,
        "cache_mb": args.cache_mb,
    }
    (out_dir / f"mmlu_{args.name}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"FINAL MMLU [{args.name}]: {k}/{n} = {k/n*100:.2f}% (95% CI [{lo*100:.2f}%, {hi*100:.2f}%])", flush=True)

if __name__ == "__main__":
    main()
