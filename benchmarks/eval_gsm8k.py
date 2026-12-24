#!/usr/bin/env python3
"""GSM8K greedy instruct evaluation (max 320 new tokens) for llama.cpp and NeuronPager."""
import argparse, ctypes, json, math, os, re, subprocess, sys, time, urllib.request
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

SMOE_DIR = "/workspace/local-giant-llm/models/qwen3-30b-smoe"
GGUF_PATH = "/workspace/local-giant-llm/models/qwen3-30b-gguf/Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_0.gguf"
LLAMA_SERVER = "/workspace/local-giant-llm/tools/llama_cpp/llama-b13639/llama-server"
LIB_PATH = "/workspace/local-giant-llm/subexpert-ssd/neuronpager/libneuronpager_qwen3.so"
DATA_PATH = "/workspace/local-giant-llm/data/gsm8k_100_seed0.json"
EOS_IDS = {151645, 151643}

def format_prompt(question: str, tok) -> str:
    msg = [{"role": "user", "content": f"Solve the following math problem concisely in a few short steps. End with your final numeric answer after #### (example: #### 42).\n\n{question}"}]
    return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)

def extract_answer(text: str) -> str:
    m = re.search(r"####\s*([\-+]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    m = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m:
        nums = re.findall(r"[\-+]?[\d,]+(?:\.\d+)?", m[-1])
        if nums:
            return nums[-1].replace(",", "").strip()
    nums = re.findall(r"[\-+]?[\d,]+(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else ""

def answers_match(pred: str, gold: str) -> bool:
    if not pred:
        return False
    if pred == gold:
        return True
    try:
        return abs(float(pred) - float(gold)) < 1e-4
    except Exception:
        return False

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

def eval_llama(items: list[dict], tok, out_jsonl: Path, max_new: int, port: int, threads: int) -> list[dict]:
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
                pids = tok.encode(format_prompt(item["question"], tok), add_special_tokens=False)
                req_body = json.dumps({
                    "prompt": pids,
                    "n_predict": max_new,
                    "temperature": 0.0,
                    "stop": ["<|im_end|>", "<|endoftext|>"],
                    "cache_prompt": False,
                }).encode()
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/completion",
                    data=req_body,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=300) as resp:
                    res = json.loads(resp.read().decode())
                txt = res.get("content", "")
                pred = extract_answer(txt)
                ok = int(answers_match(pred, item["gold_answer"]))
                rec = {"idx": idx, "id": item["id"], "gold": item["gold_answer"], "pred": pred, "correct": ok, "n_tok": res.get("tokens_predicted", 0), "response": txt[-200:]}
                done[idx] = rec
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                if (len(done) % 10 == 0) or (len(done) == len(items)):
                    acc = sum(r["correct"] for r in done.values()) / len(done) * 100
                    print(f"[llama GSM8K] {len(done)}/{len(items)} | acc={acc:.1f}% | elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
    return [done[i] for i in range(len(items))]

def eval_neuronpager(items: list[dict], tok, out_jsonl: Path, keep: float, cache_mb: int, max_new: int) -> list[dict]:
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
    lib.qwen3_forward_token.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.qwen3_forward_token.restype = ctypes.c_int
    lib.qwen3_destroy.argtypes = [ctypes.c_void_p]

    eng = lib.qwen3_create(SMOE_DIR.encode(), 2048, cache_mb, 0, 0, 1)
    arr = make_hand(keep)
    lib.qwen3_set_layer_keeps(eng, arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    t0 = time.perf_counter()
    try:
        with open(out_jsonl, "a") as fout:
            for idx, item in enumerate(items):
                if idx in done:
                    continue
                pids = tok.encode(format_prompt(item["question"], tok), add_special_tokens=False)
                lib.qwen3_reset_kv(eng)
                nt = 0
                for i, tid in enumerate(pids):
                    nt = lib.qwen3_forward_token(eng, int(tid), 1 if i == len(pids) - 1 else 0, None)
                gen = []
                for _ in range(max_new):
                    if nt in EOS_IDS:
                        break
                    gen.append(int(nt))
                    nt = lib.qwen3_forward_token(eng, int(nt), 1, None)
                txt = tok.decode(gen, skip_special_tokens=True)
                pred = extract_answer(txt)
                ok = int(answers_match(pred, item["gold_answer"]))
                rec = {"idx": idx, "id": item["id"], "gold": item["gold_answer"], "pred": pred, "correct": ok, "n_tok": len(gen), "response": txt[-200:]}
                done[idx] = rec
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                if (len(done) % 10 == 0) or (len(done) == len(items)):
                    acc = sum(r["correct"] for r in done.values()) / len(done) * 100
                    print(f"[NP GSM8K k={keep:.2f} cache={cache_mb}] {len(done)}/{len(items)} | acc={acc:.1f}% | elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    finally:
        lib.qwen3_destroy(eng)
    return [done[i] for i in range(len(items))]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["llama", "neuronpager"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--keep", type=float, default=0.50)
    ap.add_argument("--cache-mb", type=int, default=2400)
    ap.add_argument("--max-new", type=int, default=320)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--port", type=int, default=18081)
    ap.add_argument("--out-dir", default="/workspace/local-giant-llm/subexpert-ssd/results/evals")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = json.loads(Path(DATA_PATH).read_text())[:args.limit]
    tok = AutoTokenizer.from_pretrained(SMOE_DIR)
    out_jsonl = out_dir / f"gsm8k_{args.name}.jsonl"

    if args.engine == "llama":
        recs = eval_llama(items, tok, out_jsonl, args.max_new, args.port, args.threads)
    else:
        recs = eval_neuronpager(items, tok, out_jsonl, args.keep, args.cache_mb, args.max_new)

    k = sum(r["correct"] for r in recs)
    n = len(recs)
    lo, hi = wilson_ci(k, n)
    summary = {
        "benchmark": "gsm8k_greedy_instruct",
        "name": args.name,
        "engine": args.engine,
        "n": n,
        "correct": k,
        "accuracy": k / n,
        "ci95_low": lo,
        "ci95_high": hi,
        "keep": args.keep,
        "cache_mb": args.cache_mb,
        "max_new": args.max_new,
    }
    (out_dir / f"gsm8k_{args.name}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"FINAL GSM8K [{args.name}]: {k}/{n} = {k/n*100:.2f}% (95% CI [{lo*100:.2f}%, {hi*100:.2f}%])", flush=True)

if __name__ == "__main__":
    main()
