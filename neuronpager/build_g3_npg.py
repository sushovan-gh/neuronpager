#!/usr/bin/env python3
"""Build 3-matrix .npg blocks (Q4_0 W_gate + W_up + W_down on SSD) + Q2_1_G64 RAM selector (2.81 GiB).

- gates_q2_g64.bin: Q2_1_G64 (20 bytes / 64 weights = 2.50 bpw, 2.81 GiB total).
  Layout per 64 weights (20 bytes):
    bytes 0..1: fp16 scale d = (max - min) / 3.0
    bytes 2..3: fp16 min   m = min
    bytes 4..19: 16 bytes qs[0..15], where qs[j] packs w[j], w[j+16], w[j+32], w[j+48] (2 bits each).
- experts_g3.npg: NPG10001 header (4096 B) + 32 KB blocks, 9 neurons/block, 86 blocks/expert.
  Each neuron = 3456 B: [W_gate_q4 (1152 B), W_up_q4 (1152 B), W_down_q4 (1152 B)].
"""
import json, struct, time
from pathlib import Path
import numpy as np

def dequant_q4_0_layer(raw_u8: np.ndarray) -> np.ndarray:
    """raw_u8: [N, 64, 18] -> float32 [N, 32, 64] (grouped by 64)."""
    N, G32, _ = raw_u8.shape
    scales = raw_u8[:, :, :2].copy().view(np.float16).astype(np.float32)
    qs = raw_u8[:, :, 2:]
    lo = (qs & 0x0F).astype(np.float32) - 8.0
    hi = (qs >> 4).astype(np.float32) - 8.0
    w = np.concatenate([lo, hi], axis=-1) * scales  # [N, 64, 32]
    return w.reshape(N, G32 // 2, 64)

def quant_q2_1_g64(w: np.ndarray) -> np.ndarray:
    """w: [N, 32, 64] float32 -> uint8 [N, 32, 20]."""
    w_min = w.min(axis=-1, keepdims=True)
    w_max = w.max(axis=-1, keepdims=True)
    d = (w_max - w_min) / 3.0
    inv_d = np.where(d > 1e-12, 1.0 / d, 0.0)
    q = np.clip(np.rint((w - w_min) * inv_d), 0, 3).astype(np.uint8)
    qs = q[:, :, 0:16] | (q[:, :, 16:32] << 2) | (q[:, :, 32:48] << 4) | (q[:, :, 48:64] << 6)
    d_f16 = d.astype(np.float16).view(np.uint8)
    m_f16 = w_min.astype(np.float16).view(np.uint8)
    return np.concatenate([d_f16, m_f16, qs], axis=-1)

def main():
    t0 = time.perf_counter()
    smoe_dir = Path("/workspace/local-giant-llm/models/qwen3-30b-smoe")
    cfg = json.loads((smoe_dir / "config.json").read_text())
    L, E, I, H = cfg["num_hidden_layers"], cfg["num_experts"], cfg["moe_intermediate_size"], cfg["hidden_size"]
    G32 = H // 32  # 64
    q4_h = G32 * 18  # 1152 B
    old_nb = q4_h * 2  # 2304 B
    old_npb = 32768 // old_nb  # 14
    old_bpe = (I + old_npb - 1) // old_npb  # 55
    old_exp_bytes = old_bpe * 32768

    new_nb = q4_h * 3  # 3456 B
    new_npb = 32768 // new_nb  # 9
    new_bpe = (I + new_npb - 1) // new_npb  # 86
    new_exp_bytes = new_bpe * 32768

    in_gate_lb = E * I * q4_h
    out_q2 = smoe_dir / "gates_q2_g64.bin"
    out_npg = smoe_dir / "experts_g3.npg"

    with open(smoe_dir / "gates_q4.bin", "rb") as fg,          open(smoe_dir / "experts.smoe", "rb") as fe,          open(out_q2, "wb") as fq2,          open(out_npg, "wb") as fnpg:
        hdr = fe.read(4096)
        new_hdr = bytearray(4096)
        new_hdr[:8] = b"NPG10001"
        new_hdr[8:] = hdr[8:]
        fnpg.write(new_hdr)

        out_exp = bytearray(new_exp_bytes)
        out_view = np.frombuffer(out_exp, dtype=np.uint8)

        for l in range(L):
            # 1. Read layer gates_q4 and quantize to Q2_1_G64
            g_raw = np.frombuffer(fg.read(in_gate_lb), dtype=np.uint8).reshape(E, I, q4_h)
            w = dequant_q4_0_layer(g_raw.reshape(E * I, G32, 18))
            fq2.write(quant_q2_1_g64(w).tobytes())
            del w

            # 2. Pack each expert's 768 neurons as [W_gate_q4, W_up_q4, W_down_q4] into 86 x 32KB blocks
            for e in range(E):
                raw_e = fe.read(old_exp_bytes)
                updown = np.empty((I, old_nb), dtype=np.uint8)
                for b in range(old_bpe):
                    n0 = b * old_npb
                    cnt = min(old_npb, I - n0)
                    base = b * 32768
                    updown[n0:n0+cnt] = np.frombuffer(raw_e, dtype=np.uint8, count=cnt*old_nb, offset=base).reshape(cnt, old_nb)
                tri = np.concatenate([g_raw[e], updown], axis=1)  # [I, 3456]
                out_view[:] = 0
                for b in range(new_bpe):
                    n0 = b * new_npb
                    cnt = min(new_npb, I - n0)
                    base = b * 32768
                    out_view[base:base+cnt*new_nb] = tri[n0:n0+cnt].reshape(-1)
                fnpg.write(out_exp)

            if (l + 1) % 8 == 0:
                print(f"  layer {l+1}/{L} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(f"Wrote {out_q2} ({out_q2.stat().st_size/(1024**3):.3f} GiB) and {out_npg} ({out_npg.stat().st_size/(1024**3):.3f} GiB) in {time.perf_counter()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
