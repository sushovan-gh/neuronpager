"""Phase B: Convert Qwen3-30B-A3B experts to Q4_1 W_down (matching GGUF) + Calibration Co-Activation Clustering.
1) Collects 32-bin activation sketches [L, E, I, 32] on 512 tokens of disjoint multi-domain calibration text.
2) Greedily clusters co-activating neurons into 13-neuron 32 KB blocks (Q4_0 W_up + Q4_1 W_down = 2,432 B/neuron).
3) Streams blk.{L}.ffn_down_exps (Q4_1) directly from the GGUF layer-by-layer to avoid holding two copies in RAM.
"""
import ctypes
import json
import os
import struct
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

CALIB_TEXT = (
    "In computer systems, memory hierarchies balance latency, bandwidth, and capacity across "
    "CPU registers, L1/L2/L3 caches, main DRAM, and non-volatile NVMe flash storage. "
    "When running large neural networks whose weights exceed DRAM capacity, random I/O amplification "
    "becomes the primary bottleneck. By clustering co-active neurons into 32 kilobyte aligned blocks, "
    "a streaming runtime can read only the most active fraction of each routed expert.\n\n"
    "def merge_sort(arr):\n"
    "    if len(arr) <= 1:\n"
    "        return arr\n"
    "    mid = len(arr) // 2\n"
    "    left = merge_sort(arr[:mid])\n"
    "    right = merge_sort(arr[mid:])\n"
    "    out, i, j = [], 0, 0\n"
    "    while i < len(left) and j < len(right):\n"
    "        if left[i] <= right[j]:\n"
    "            out.append(left[i]); i += 1\n"
    "        else:\n"
    "            out.append(right[j]); j += 1\n"
    "    return out + left[i:] + right[j:]\n\n"
    "Theorem: Every symmetric positive-definite matrix A admits a unique Cholesky decomposition A = L L^T "
    "where L is lower triangular with strictly positive diagonal entries. In probability theory, "
    "Chebyshev's inequality bounds the probability that a random variable deviates from its mean by more "
    "than k standard deviations by at most 1/k^2.\n\n"
    "Clinical guidelines for hypertension recommend lifestyle modification including dietary sodium reduction, "
    "regular aerobic exercise, and home blood pressure monitoring before initiating first-line antihypertensive "
    "pharmacotherapy such as thiazide diuretics, calcium channel blockers, or ACE inhibitors.\n\n"
    "Under standard property insurance underwriting, an indemnity clause obligates the insurer to restore the "
    "policyholder to their pre-loss financial position subject to deductibles, sub-limits, and policy exclusions "
    "for wear and tear or intentional acts.\n\n"
    "User: How does a Linux kernel page cache interact with O_DIRECT file reads?\n"
    "Assistant: O_DIRECT bypasses the kernel page cache entirely and transfers data directly between the NVMe "
    "block device and a 4 KB aligned user-space buffer, preventing double buffering and uncontrolled memory growth.\n"
)


def quantize_q4_1_rows(mat: np.ndarray) -> np.ndarray:
    """Quantize 2D float32 [R, C] (C % 32 == 0) into Q4_1: per 32 weights -> 2B fp16 d + 2B fp16 m + 16B nibbles (20 B)."""
    R, C = mat.shape
    ng = C // 32
    g = mat.astype(np.float32, copy=False).reshape(R, ng, 32)
    mn = np.min(g, axis=-1, keepdims=True)
    mx = np.max(g, axis=-1, keepdims=True)
    d = (mx - mn) / 15.0
    d_f16 = d.astype(np.float16)
    m_f16 = mn.astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    m_f32 = m_f16.astype(np.float32)
    inv_d = np.where(d_f32 > 0, 1.0 / d_f32, 0.0)
    q = np.clip(np.round((g - m_f32) * inv_d), 0, 15).astype(np.uint8)
    packed = (q[:, :, :16] | (q[:, :, 16:] << 4)).astype(np.uint8)
    out = np.concatenate([
        d_f16.view(np.uint8).reshape(R, ng, 2),
        m_f16.view(np.uint8).reshape(R, ng, 2),
        packed,
    ], axis=-1)
    return np.ascontiguousarray(out.reshape(R, ng * 20))


def dequant_q4_0_tensor(raw: np.ndarray, total_elems: int) -> np.ndarray:
    ng = total_elems // 32
    b = raw.reshape(ng, 18)
    d = np.ascontiguousarray(b[:, 0:2]).view(np.float16).reshape(ng, 1).astype(np.float32)
    qs = b[:, 2:18]
    lo = (qs & 0x0F).astype(np.float32) - 8.0
    hi = (qs >> 4).astype(np.float32) - 8.0
    q = np.concatenate([lo, hi], axis=-1)
    return (q * d).reshape(total_elems)

def dequant_q4_1_tensor(raw: np.ndarray, total_elems: int) -> np.ndarray:
    """Dequantize GGML Q4_1 raw uint8 bytes -> float32 [total_elems]."""
    ng = total_elems // 32
    b = raw.reshape(ng, 20)
    d = np.ascontiguousarray(b[:, 0:2]).view(np.float16).reshape(ng, 1).astype(np.float32)
    m = np.ascontiguousarray(b[:, 2:4]).view(np.float16).reshape(ng, 1).astype(np.float32)
    qs = b[:, 4:20]
    lo = (qs & 0x0F).astype(np.float32)
    hi = (qs >> 4).astype(np.float32)
    q = np.concatenate([lo, hi], axis=-1)
    return (q * d + m).reshape(total_elems)


def parse_gguf_tensors(gguf_path: str) -> tuple[int, dict]:
    with open(gguf_path, "rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        def read_str():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")
        def skip_val(vt):
            if vt in (0, 1, 7): f.read(1)
            elif vt in (2, 3): f.read(2)
            elif vt in (4, 5, 6): f.read(4)
            elif vt in (10, 11, 12): f.read(8)
            elif vt == 8: read_str()
            elif vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                for _ in range(cnt): skip_val(et)
        alignment = 32
        for _ in range(n_kv):
            k = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            if k == "general.alignment" and vt == 4:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                skip_val(vt)
        tensors = {}
        for _ in range(n_tensors):
            name = read_str()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, off = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, ttype, off)
        pos = f.tell()
        data_offset = (pos + alignment - 1) // alignment * alignment
    return data_offset, tensors


def cocluster_expert(sketch: np.ndarray, alpha: np.ndarray, group_size: int = 13) -> np.ndarray:
    """Greedy co-activation clustering of I=768 neurons into blocks of group_size=13."""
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
        # Cosine similarity to seed weighted slightly by energy so hot co-active neurons group together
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
    gguf_path = "/workspace/local-giant-llm/models/qwen3-30b-gguf/Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_0.gguf"

    with open(smoe_dir / "config.json") as f:
        cfg = json.load(f)
    L, E, I, H = cfg["num_hidden_layers"], cfg["num_experts"], cfg["moe_intermediate_size"], cfg["hidden_size"]
    up_bytes = (H // 32) * 18
    down_q41_bytes = (H // 32) * 20
    neuron_q41_bytes = up_bytes + down_q41_bytes  # 2432 B
    block_bytes = 32768
    n_per_blk = block_bytes // neuron_q41_bytes   # 13
    b_per_exp = (I + n_per_blk - 1) // n_per_blk  # 60

    # --- Step 1: Collect 32-bin calibration activation sketches via C99 engine ---
    print("Step 1/3: Collecting 32-bin calibration activation sketches on 384 disjoint tokens...", flush=True)
    os.environ["SMOE_Q8_ATTN"] = "1"
    os.environ["OMP_NUM_THREADS"] = "8"
    tok = AutoTokenizer.from_pretrained(str(smoe_dir))
    cids = tok.encode(CALIB_TEXT, add_special_tokens=False)[:384]

    lib = ctypes.CDLL("/workspace/local-giant-llm/subexpert-ssd/subexpert_ssd/libsubexpert_qwen3.so")
    lib.qwen3_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.qwen3_create.restype = ctypes.c_void_p
    lib.qwen3_set_mode.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_float]
    lib.qwen3_reset_kv.argtypes = [ctypes.c_void_p]
    lib.qwen3_set_calib_sketch.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int]
    lib.qwen3_forward_token.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    lib.qwen3_forward_token.restype = ctypes.c_int
    lib.qwen3_destroy.argtypes = [ctypes.c_void_p]

    sketch = np.zeros((L, E, I, 32), dtype=np.float32)  # 604 MB
    eng = lib.qwen3_create(str(smoe_dir).encode(), 512, 2400, 0, 0, 1)
    lib.qwen3_set_mode(eng, 1, 1.0)
    lib.qwen3_reset_kv(eng)
    sketch_ptr = sketch.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    for i, tid in enumerate(cids):
        lib.qwen3_set_calib_sketch(eng, sketch_ptr, i % 32)
        lib.qwen3_forward_token(eng, int(tid), 0, None)
    lib.qwen3_set_calib_sketch(eng, ctypes.POINTER(ctypes.c_float)(), 0)
    lib.qwen3_destroy(eng)
    print(f"  Collected {len(cids)}-tok sketch in {time.perf_counter()-t0:.1f}s", flush=True)

    # --- Step 2: Greedy co-activation clustering per expert ---
    print("Step 2/3: Running greedy co-activation clustering across 6,144 experts...", flush=True)
    alpha = np.fromfile(str(smoe_dir / "alpha_f32.bin"), dtype=np.float32).reshape(L, E, I)
    perms = np.empty((L, E, I), dtype=np.int32)
    t1 = time.perf_counter()
    for l in range(L):
        for e in range(E):
            perms[l, e] = cocluster_expert(sketch[l, e], alpha[l, e], group_size=n_per_blk)
    del sketch
    print(f"  Clustered 6,144 experts into 13-neuron blocks in {time.perf_counter()-t1:.1f}s", flush=True)

    # Save reordered alpha_f32_q41.bin and gates_q4_q41.bin
    np.take_along_axis(alpha, perms, axis=-1).astype(np.float32).tofile(str(smoe_dir / "alpha_f32_q41.bin"))
    gates_mm = np.memmap(str(smoe_dir / "gates_q4.bin"), dtype=np.uint8, mode="r", shape=(L, E, I, up_bytes))
    with open(smoe_dir / "gates_q4_q41.bin", "wb") as fg:
        for l in range(L):
            gl = np.array(gates_mm[l])
            gl_out = np.empty_like(gl)
            for e in range(E):
                gl_out[e] = gl[e, perms[l, e]]
            fg.write(gl_out.tobytes())
    del gates_mm

    # --- Step 3: Stream-pack experts_q41.smoe using gguf.GGUFReader (bit-exact tensor slices!) ---
    print("Step 3/3: Streaming Q4_1/Q4_0 W_down from GGUF via GGUFReader + Q4_0 W_up into experts_q41.smoe...", flush=True)
    from gguf import GGUFReader
    reader = GGUFReader(gguf_path)
    tmap = {t.name: t for t in reader.tensors}
    old_n_per_blk = block_bytes // (up_bytes * 2)  # 14
    old_b_per_exp = (I + old_n_per_blk - 1) // old_n_per_blk  # 55
    old_layer_bytes = E * old_b_per_exp * block_bytes

    t2 = time.perf_counter()
    with open(smoe_dir / "experts.smoe", "rb") as f_old, open(smoe_dir / "experts_q41.smoe", "wb") as f_out:
        hdr = f_old.read(4096)
        f_out.write(hdr)
        for l in range(L):
            old_raw = np.frombuffer(f_old.read(old_layer_bytes), dtype=np.uint8).reshape(E, old_b_per_exp, block_bytes)
            gt_d = tmap[f"blk.{l}.ffn_down_exps.weight"]
            gt_u = tmap[f"blk.{l}.ffn_up_exps.weight"]
            n_elems = int(E * H * I)
            raw_down = np.asarray(gt_d.data, dtype=np.uint8).reshape(-1)
            if int(gt_d.tensor_type) == 3:
                w_down_f32 = dequant_q4_1_tensor(raw_down, n_elems).reshape(E, H, I)
            else:
                w_down_f32 = dequant_q4_0_tensor(raw_down, n_elems).reshape(E, H, I)
            raw_up = np.asarray(gt_u.data, dtype=np.uint8).reshape(-1)
            w_up_raw = dequant_q4_0_tensor(raw_up, n_elems).reshape(E, I, H)

            # Recompute convert_gguf.py's perm_old so W_down aligns 1-to-1 with W_up & sketch!
            wd_t = np.ascontiguousarray(w_down_f32.transpose(0, 2, 1))  # [E, I, H]
            wd_aligned = np.empty_like(wd_t)
            for e in range(E):
                alpha_old = (np.linalg.norm(w_down_f32[e], axis=0) * np.linalg.norm(w_up_raw[e], axis=1)).astype(np.float32)
                perm_old = np.argsort(-alpha_old)
                wd_aligned[e] = wd_t[e, perm_old]
            del w_up_raw, wd_t

            wd_all = quantize_q4_1_rows(np.ascontiguousarray(wd_aligned.reshape(E * I, H))).reshape(E, I, down_q41_bytes)
            del wd_aligned
            out_layer = np.zeros((E, b_per_exp, block_bytes), dtype=np.uint8)
            for e in range(E):
                w_up = np.empty((I, up_bytes), dtype=np.uint8)
                for b in range(old_b_per_exp):
                    n0 = b * old_n_per_blk
                    cnt = min(old_n_per_blk, I - n0)
                    blk_n = old_raw[e, b, :cnt * up_bytes * 2].reshape(cnt, up_bytes * 2)
                    w_up[n0:n0 + cnt] = blk_n[:, :up_bytes]
                p = perms[l, e]
                combined = np.concatenate([w_up[p], wd_all[e, p]], axis=-1)
                for b in range(b_per_exp):
                    n0 = b * n_per_blk
                    cnt = min(n_per_blk, I - n0)
                    out_layer[e, b, :cnt * neuron_q41_bytes] = combined[n0:n0 + cnt].reshape(-1)
            f_out.write(out_layer.tobytes())
            if (l + 1) % 12 == 0:
                print(f"  Packed layer {l+1}/{L} ({time.perf_counter()-t2:.1f}s)", flush=True)

    print(f"DONE Phase B build in {time.perf_counter()-t0:.1f}s! Size: {os.path.getsize(smoe_dir / 'experts_q41.smoe')/(1024**3):.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
