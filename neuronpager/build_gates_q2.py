#!/usr/bin/env python3
"""Convert gates_q4.bin (Q4_0, 18 B/32 wt, 5.06 GiB) -> gates_q2.bin (Q2_1_G32, 12 B/32 wt, 3.38 GiB).

Layout per 32 weights (12 bytes):
  bytes 0..1: fp16 scale d = (max - min) / 3.0
  bytes 2..3: fp16 min   m = min
  bytes 4..11: 8 bytes qs[0..7], where qs[j] packs w[j] (bits 0..1), w[j+8] (bits 2..3),
               w[j+16] (bits 4..5), w[j+24] (bits 6..7).
"""
import json, time
from pathlib import Path
import numpy as np

def dequant_q4_0_chunk(raw_u8: np.ndarray) -> np.ndarray:
    """raw_u8: [N, n_groups, 18] -> float32 [N, n_groups, 32]"""
    N, G, _ = raw_u8.shape
    scales = raw_u8[:, :, :2].copy().view(np.float16).astype(np.float32)  # [N, G, 1]
    qs = raw_u8[:, :, 2:]  # [N, G, 16]
    lo = (qs & 0x0F).astype(np.float32) - 8.0
    hi = (qs >> 4).astype(np.float32) - 8.0
    w = np.concatenate([lo, hi], axis=-1) * scales
    return w

def quant_q2_1_g32(w: np.ndarray) -> np.ndarray:
    """w: [N, G, 32] float32 -> uint8 [N, G, 12]"""
    N, G, _ = w.shape
    w_min = w.min(axis=-1, keepdims=True)
    w_max = w.max(axis=-1, keepdims=True)
    d = (w_max - w_min) / 3.0
    inv_d = np.where(d > 1e-12, 1.0 / d, 0.0)
    q = np.clip(np.rint((w - w_min) * inv_d), 0, 3).astype(np.uint8)  # [N, G, 32]
    # Pack 4 x 2-bit values per byte: qs[j] = q[j] | (q[j+8]<<2) | (q[j+16]<<4) | (q[j+24]<<6)
    qs = q[:, :, 0:8] | (q[:, :, 8:16] << 2) | (q[:, :, 16:24] << 4) | (q[:, :, 24:32] << 6)
    d_f16 = d.astype(np.float16).view(np.uint8)      # [N, G, 2]
    m_f16 = w_min.astype(np.float16).view(np.uint8)  # [N, G, 2]
    return np.concatenate([d_f16, m_f16, qs], axis=-1)

def main():
    t0 = time.perf_counter()
    smoe_dir = Path("/workspace/local-giant-llm/models/qwen3-30b-smoe")
    cfg = json.loads((smoe_dir / "config.json").read_text())
    L, E, I, H = cfg["num_hidden_layers"], cfg["num_experts"], cfg["moe_intermediate_size"], cfg["hidden_size"]
    G = H // 32
    in_layer_bytes = E * I * G * 18
    out_path = smoe_dir / "gates_q2.bin"
    with open(smoe_dir / "gates_q4.bin", "rb") as fin, open(out_path, "wb") as fout:
        for l in range(L):
            raw = np.frombuffer(fin.read(in_layer_bytes), dtype=np.uint8).reshape(E * I, G, 18)
            w = dequant_q4_0_chunk(raw)
            q2 = quant_q2_1_g32(w)
            fout.write(q2.tobytes())
            if (l + 1) % 12 == 0:
                print(f"  converted layer {l+1}/{L} ({time.perf_counter()-t0:.1f}s)", flush=True)
    sz_gib = out_path.stat().st_size / (1024**3)
    print(f"Wrote {out_path} ({sz_gib:.3f} GiB) in {time.perf_counter()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
