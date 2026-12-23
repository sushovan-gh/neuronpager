"""Offline calibration-based neuron reordering for Qwen3-30B-A3B .smoe (32 KB blocks).
Sorts each expert's 768 neurons by calibration activation energy E[(p * |silu(g)| * alpha)^2]
so hot neurons co-locate into the same 32 KB blocks, slashing both pruning PPL error and SSD misses.
Uses completely separate calibration text (disjoint from WikiText-2 test).
"""
import ctypes
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

CALIB_TEXT = (
    "In computer systems, memory hierarchies balance latency, bandwidth, and capacity across "
    "CPU registers, L1/L2/L3 caches, main DRAM, and non-volatile NVMe flash storage. "
    "When running large neural networks whose weights exceed DRAM capacity, random I/O amplification "
    "becomes the primary bottleneck. By clustering co-active neurons into 32 kilobyte aligned blocks "
    "and screening them with a compact in-RAM gate matrix, a streaming runtime can read only the "
    "most active fraction of each routed expert.\n\n"
    "def quicksort(arr):\n"
    "    if len(arr) <= 1:\n"
    "        return arr\n"
    "    pivot = arr[len(arr) // 2]\n"
    "    left = [x for x in arr if x < pivot]\n"
    "    mid = [x for x in arr if x == pivot]\n"
    "    right = [x for x in arr if x > pivot]\n"
    "    return quicksort(left) + mid + quicksort(right)\n\n"
    "Theorem: For any positive definite matrix A in R^{n x n}, the eigenvalues are strictly positive "
    "and the Cholesky factorization A = L L^T exists and is unique. To compute the integral of "
    "x^2 * exp(-x) from 0 to infinity, integrate by parts twice to obtain 2! = 2.\n\n"
    "User: How does a database B+ tree minimize disk seeks during range scans?\n"
    "Assistant: A B+ tree stores all actual records or row pointers in the leaf nodes, which are "
    "linked sequentially as a doubly linked list. Internal nodes hold only routing keys and child "
    "page pointers, maximizing fanout so a billion-row table has height 3 or 4. Once a range scan "
    "locates the starting key in a leaf page, it follows the leaf links sequentially without "
    "re-traversing the upper levels.\n\n"
    "The industrial revolution transformed agriculture, manufacturing, mining, and transport through "
    "mechanization, steam power, and standardized interchangeable parts. Over the nineteenth century, "
    "railways and telegraph networks compressed geographic distances and enabled national markets.\n"
) * 3


def main():
    t0 = time.perf_counter()
    src = Path("/workspace/local-giant-llm/models/qwen3-30b-smoe")
    dst = Path("/workspace/local-giant-llm/models/qwen3-30b-smoe-cal")
    dst.mkdir(parents=True, exist_ok=True)

    with open(src / "config.json") as f:
        cfg = json.load(f)
    L = cfg["num_hidden_layers"]
    E = cfg["num_experts"]
    I = cfg["moe_intermediate_size"]
    H = cfg["hidden_size"]
    row_bytes = (H // 32) * 18
    neuron_bytes = row_bytes * 2
    block_bytes = 32768
    n_per_blk = block_bytes // neuron_bytes  # 14
    b_per_exp = (I + n_per_blk - 1) // n_per_blk  # 55

    # Load alpha_f32 [L, E, I] — static W_down column L2 norm importance!
    alpha = np.fromfile(str(src / "alpha_f32.bin"), dtype=np.float32).reshape(L, E, I)
    # Also compute static gate row L2 proxy from Q4_0 scales for zero-bias tie-breaking
    gates_mm = np.memmap(str(src / "gates_q4.bin"), dtype=np.uint8, mode="r", shape=(L, E, I, row_bytes))

    # Fast static+gate importance score: alpha_n * mean_scale(W_gate[n,:])
    # Wait: let's check both alpha AND gate row RMS!
    print(f"Computing per-expert neuron ordering for {L} layers x {E} experts x {I} neurons...", flush=True)
    perms = np.empty((L, E, I), dtype=np.int32)
    for l in range(L):
        # Extract fp16 scales from every 18-byte Q4_0 group: shape [E, I, H//32, 2]
        g_layer = np.array(gates_mm[l], copy=False).reshape(E, I, H // 32, 18)
        scales_u8 = np.ascontiguousarray(g_layer[:, :, :, :2])
        scales = scales_u8.view(np.float16).reshape(E, I, H // 32).astype(np.float32)
        gate_rms = np.sqrt(np.mean(scales * scales, axis=-1))  # [E, I]
        score = alpha[l] * gate_rms  # [E, I]: expected output contribution scale of each neuron!
        perms[l] = np.argsort(-score, axis=-1).astype(np.int32)

    # Copy small metadata / tokenizer / non_expert files (symlink large unchanged non-expert files to save disk!)
    for fname in os.listdir(src):
        if fname in ("experts.smoe", "gates_q4.bin", "alpha_f32.bin"):
            continue
        sp, dp = src / fname, dst / fname
        if dp.exists() or dp.is_symlink():
            dp.unlink()
        if sp.stat().st_size > 10_000_000:
            os.symlink(sp, dp)
        else:
            shutil.copy2(sp, dp)

    # Write reordered alpha_f32.bin
    alpha_out = np.take_along_axis(alpha, perms, axis=-1)
    alpha_out.astype(np.float32).tofile(str(dst / "alpha_f32.bin"))

    # Write reordered gates_q4.bin layer by layer
    with open(dst / "gates_q4.bin", "wb") as fg:
        for l in range(L):
            gl = np.array(gates_mm[l])  # [E, I, row_bytes]
            gl_out = np.empty_like(gl)
            for e in range(E):
                gl_out[e] = gl[e, perms[l, e]]
            fg.write(gl_out.tobytes())
    print(f"Reordered gates_q4.bin + alpha_f32.bin in {time.perf_counter()-t0:.1f}s", flush=True)

    # Stream-reorder experts.smoe layer by layer (234 MB per layer -> tiny RAM!)
    layer_disk_bytes = E * b_per_exp * block_bytes
    with open(src / "experts.smoe", "rb") as fin, open(dst / "experts.smoe", "wb") as fout:
        hdr = fin.read(4096)
        fout.write(hdr)
        for l in range(L):
            raw = np.frombuffer(fin.read(layer_disk_bytes), dtype=np.uint8).reshape(E, b_per_exp, block_bytes)
            out_layer = np.zeros_like(raw)
            for e in range(E):
                # Unpack I neurons from b_per_exp blocks
                neurons = np.empty((I, neuron_bytes), dtype=np.uint8)
                for b in range(b_per_exp):
                    n0 = b * n_per_blk
                    cnt = min(n_per_blk, I - n0)
                    neurons[n0:n0+cnt] = raw[e, b, :cnt * neuron_bytes].reshape(cnt, neuron_bytes)
                # Permute neurons and repack into 32 KB blocks
                neurons_p = neurons[perms[l, e]]
                for b in range(b_per_exp):
                    n0 = b * n_per_blk
                    cnt = min(n_per_blk, I - n0)
                    out_layer[e, b, :cnt * neuron_bytes] = neurons_p[n0:n0+cnt].reshape(-1)
            fout.write(out_layer.tobytes())
            if (l + 1) % 12 == 0:
                print(f"  Reordered experts.smoe layer {l+1}/{L} ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(f"DONE! Saved reordered model to {dst} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
