#!/usr/bin/env python3
"""Unit test Q2_1_G32 kernel accuracy and measure top-k block selection recall vs Q4_0 gates."""
import ctypes, json
from pathlib import Path
import numpy as np

lib = ctypes.CDLL("/workspace/local-giant-llm/subexpert-ssd/neuronpager/libneuronpager.so")
for fn in (lib.q4_gate_score_batch, lib.q2_gate_score_batch):
    fn.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]

smoe_dir = Path("/workspace/local-giant-llm/models/qwen3-30b-smoe")
cfg = json.loads((smoe_dir / "config.json").read_text())
L, E, I, H = cfg["num_hidden_layers"], cfg["num_experts"], cfg["moe_intermediate_size"], cfg["hidden_size"]
G = H // 32
npb, bpe, K = 14, 55, 8
q4_lb = E * I * G * 18
q2_lb = E * I * G * 12

alpha = np.fromfile(smoe_dir / "alpha_f32.bin", dtype=np.float32).reshape(L, E, I)
rng = np.random.default_rng(42)
rec50, rec60, corrs = [], [], []

with open(smoe_dir / "gates_q4.bin", "rb") as f4, open(smoe_dir / "gates_q2.bin", "rb") as f2:
    for l in [0, 8, 16, 24, 32, 40, 47]:
        f4.seek(l * q4_lb); b4 = np.frombuffer(f4.read(q4_lb), dtype=np.uint8)
        f2.seek(l * q2_lb); b2 = np.frombuffer(f2.read(q2_lb), dtype=np.uint8)
        al = np.ascontiguousarray(alpha[l])
        for trial in range(16):
            x = rng.standard_normal(H).astype(np.float32)
            eids = rng.choice(E, size=K, replace=False).astype(np.int32)
            probs = rng.dirichlet(np.ones(K)).astype(np.float32)
            g4, s4 = np.empty(K * I, dtype=np.float32), np.empty(K * bpe, dtype=np.float32)
            g2, s2 = np.empty(K * I, dtype=np.float32), np.empty(K * bpe, dtype=np.float32)
            lib.q4_gate_score_batch(b4.ctypes.data, al.ctypes.data, I, H, K, eids.ctypes.data, probs.ctypes.data, x.ctypes.data, npb, bpe, g4.ctypes.data, s4.ctypes.data)
            lib.q2_gate_score_batch(b2.ctypes.data, al.ctypes.data, I, H, K, eids.ctypes.data, probs.ctypes.data, x.ctypes.data, npb, bpe, g2.ctypes.data, s2.ctypes.data)
            corrs.append(float(np.corrcoef(s4, s2)[0, 1]))
            for frac, lst in [(0.50, rec50), (0.60, rec60)]:
                kk = int(round(len(s4) * frac))
                top4 = set(np.argsort(-s4)[:kk].tolist())
                top2 = set(np.argsort(-s2)[:kk].tolist())
                lst.append(len(top4 & top2) / kk)

print(f"Q2_1_G32 vs Q4_0 block score Pearson r = {np.mean(corrs):.4f} +- {np.std(corrs):.4f}")
print(f"Top-50% block recall = {np.mean(rec50)*100:.2f}% +- {np.std(rec50)*100:.2f}%")
print(f"Top-60% block recall = {np.mean(rec60)*100:.2f}% +- {np.std(rec60)*100:.2f}%")
