#!/usr/bin/env python3
"""Clean co-activation clustering ablation on the original bit-exact Q4_0 experts.smoe.

Zero re-quantization: reads Q4_0 (W_up, W_down) neuron slices directly from experts.smoe,
collects 32-bin activation sketches on disjoint calibration text, groups co-active neurons
into 14-neuron 32 KB blocks, and writes experts_cocluster.smoe + gates_q4_cocluster.bin +
alpha_f32_cocluster.bin.
"""
import ctypes, json, os, time
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

CALIB_TEXTS = [
    "def merge_sort(arr):\n    if len(arr) <= 1: return arr\n    mid = len(arr) // 2\n    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n    res, i, j = [], 0, 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]: res.append(left[i]); i += 1\n        else: res.append(right[j]); j += 1\n    return res + left[i:] + right[j:]",
    "Prove that there are infinitely many prime numbers. Suppose for contradiction that p_1, p_2, ..., p_n are all the primes. Consider N = p_1 * p_2 * ... * p_n + 1. Since N > 1, N must have a prime divisor q, which cannot be any p_i because N leaves remainder 1 upon division by p_i.",
    "The patient presented with persistent substernal chest discomfort radiating to the left arm, accompanied by diaphoresis and dyspnea. An initial 12-lead electrocardiogram demonstrated ST-segment elevation in leads II, III, and aVF, consistent with an acute inferior myocardial infarction.",
    "Under Section 4(b) of the Commercial General Liability Policy, coverage is excluded for bodily injury or property damage expected or intended from the standpoint of the insured, except when arising from the use of reasonable force to protect persons or property.",
    "In 1969, the Apollo 11 mission landed two astronauts on the lunar surface in the Sea of Tranquility. The lunar module Eagle separated from the command module Columbia and descended using its throttleable descent engine while avoiding a boulder-strewn crater.",
]

def cocluster_expert(sketch: np.ndarray, alpha: np.ndarray, group_size: int = 14) -> np.ndarray:
    I = sketch.shape[0]
    norms = np.linalg.norm(sketch, axis=-1)
    if np.max(norms) < 1e-8:
        return np.argsort(-alpha).astype(np.int32)
    unit = sketch / np.maximum(norms[:, None], 1e-8)
    order_seed = np.argsort(-(norms + 1e-5 * alpha))
    used = np.zeros(I, dtype=bool)
    perm = []
    for seed in order_seed:
        if used[seed]:
            continue
        used[seed] = True
        perm.append(int(seed))
        need = min(group_size - 1, I - len(perm))
        if need <= 0:
            break
        sims = unit @ unit[seed]
        sims[used] = -1e9
        nbrs = np.argpartition(-sims, need - 1)[:need]
        nbrs = nbrs[np.argsort(-sims[nbrs])]
        for nb in nbrs:
            used[nb] = True
            perm.append(int(nb))
    return np.array(perm, dtype=np.int32)

def main():
    t0 = time.perf_counter()
    smoe_dir = Path("/workspace/local-giant-llm/models/qwen3-30b-smoe")
    cfg = json.loads((smoe_dir / "config.json").read_text())
    L, E, I, H = cfg["num_hidden_layers"], cfg["num_experts"], cfg["moe_intermediate_size"], cfg["hidden_size"]
    q4_h = (H // 32) * 18  # 1152 B
    neuron_bytes = q4_h * 2  # 2304 B
    block_bytes = 32768
    neurons_per_block = block_bytes // neuron_bytes  # 14
    blocks_per_expert = (I + neurons_per_block - 1) // neurons_per_block  # 55
    print(f"Config: L={L}, E={E}, I={I}, H={H}, npb={neurons_per_block}, bpe={blocks_per_expert}", flush=True)

    # Step 1: Collect 32-bin activation sketch on original Q4_0 experts.smoe
    lib = ctypes.CDLL("/workspace/local-giant-llm/subexpert-ssd/neuronpager/libneuronpager_qwen3.so")
    lib.qwen3_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.qwen3_create.restype = ctypes.c_void_p
    lib.qwen3_set_mode.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
    lib.qwen3_set_calib_sketch.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int]
    lib.qwen3_reset_kv.argtypes = [ctypes.c_void_p]
    lib.qwen3_forward_token.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.qwen3_destroy.argtypes = [ctypes.c_void_p]

    tok = AutoTokenizer.from_pretrained(str(smoe_dir))
    sketch = np.zeros((L, E, I, 32), dtype=np.float32)
    eng = lib.qwen3_create(str(smoe_dir).encode(), 512, 3000, 0, 0, 1)
    lib.qwen3_set_mode(eng, 1, 1.0)
    sketch_ptr = sketch.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    n_tok = 0
    for txt in CALIB_TEXTS:
        ids = tok.encode(txt)
        lib.qwen3_reset_kv(eng)
        for tid in ids:
            lib.qwen3_set_calib_sketch(eng, sketch_ptr, n_tok % 32); lib.qwen3_forward_token(eng, int(tid), 0, None)
            n_tok += 1
    lib.qwen3_destroy(eng)
    print(f"Step 1: Collected 32-bin sketch over {n_tok} disjoint calib tokens in {time.perf_counter()-t0:.1f}s", flush=True)

    # Step 2: Compute co-activation permutation per (layer, expert)
    t1 = time.perf_counter()
    alpha = np.fromfile(smoe_dir / "alpha_f32.bin", dtype=np.float32).reshape(L, E, I)
    perms = np.empty((L, E, I), dtype=np.int32)
    for l in range(L):
        for e in range(E):
            perms[l, e] = cocluster_expert(sketch[l, e], alpha[l, e], group_size=neurons_per_block)
    del sketch
    print(f"Step 2: Computed {L*E} co-cluster perms in {time.perf_counter()-t1:.1f}s", flush=True)

    # Step 3: Permute alpha_f32 and gates_q4 (fast, in RAM)
    t2 = time.perf_counter()
    alpha_new = np.take_along_axis(alpha, perms, axis=2)
    alpha_new.astype(np.float32).tofile(smoe_dir / "alpha_f32_cocluster.bin")
    del alpha, alpha_new

    gates = np.memmap(smoe_dir / "gates_q4.bin", dtype=np.uint8, mode="r").reshape(L, E, I, q4_h)
    with open(smoe_dir / "gates_q4_cocluster.bin", "wb") as fg:
        for l in range(L):
            buf = np.empty((E, I, q4_h), dtype=np.uint8)
            for e in range(E):
                buf[e] = gates[l, e, perms[l, e]]
            fg.write(buf.tobytes())
    del gates
    print(f"Step 3: Wrote alpha_f32_cocluster.bin & gates_q4_cocluster.bin in {time.perf_counter()-t2:.1f}s", flush=True)

    # Step 4: Stream-permute experts.smoe -> experts_cocluster.smoe (bit-exact Q4_0, zero re-quant!)
    t3 = time.perf_counter()
    expert_disk_bytes = blocks_per_expert * block_bytes
    with open(smoe_dir / "experts.smoe", "rb") as fin, open(smoe_dir / "experts_cocluster.smoe", "wb") as fout:
        header = fin.read(4096)
        fout.write(header)
        out_exp = bytearray(expert_disk_bytes)
        for l in range(L):
            for e in range(E):
                raw = fin.read(expert_disk_bytes)
                # Extract I neurons of neuron_bytes each from 55 32KB blocks
                neurons = np.empty((I, neuron_bytes), dtype=np.uint8)
                for b in range(blocks_per_expert):
                    n0 = b * neurons_per_block
                    cnt = min(neurons_per_block, I - n0)
                    base = b * block_bytes
                    neurons[n0:n0+cnt] = np.frombuffer(raw, dtype=np.uint8, count=cnt*neuron_bytes, offset=base).reshape(cnt, neuron_bytes)
                reordered = neurons[perms[l, e]]
                # Pack back into 55 32KB blocks
                out_view = np.frombuffer(out_exp, dtype=np.uint8)
                out_view[:] = 0
                for b in range(blocks_per_expert):
                    n0 = b * neurons_per_block
                    cnt = min(neurons_per_block, I - n0)
                    base = b * block_bytes
                    out_view[base:base+cnt*neuron_bytes] = reordered[n0:n0+cnt].reshape(-1)
                fout.write(out_exp)
            if (l + 1) % 12 == 0:
                print(f"  packed layer {l+1}/{L} ({time.perf_counter()-t3:.1f}s)", flush=True)
    print(f"Step 4: Wrote experts_cocluster.smoe in {time.perf_counter()-t3:.1f}s (total {time.perf_counter()-t0:.1f}s)", flush=True)

if __name__ == "__main__":
    main()
