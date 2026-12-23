"""Pack non-expert weights into non_expert_parity.bin matching llama.cpp Qwen3-30B-A3B Q4_0 GGUF tensor precision:
  q_proj/v_proj/o_proj = Q4_0, k_proj = Q8_0, embed_tokens = Q8_0 (>= Q4_0), lm_head = Q8_0 (>= Q6_K), router/norms = F32.
"""
import argparse
import json
import os
import struct
import time
from pathlib import Path

import numpy as np
from safetensors import safe_open

from .quant import quantize_q4_0_rows


def quantize_q8_0_rows(mat: np.ndarray) -> np.ndarray:
    R, C = mat.shape
    ng = C // 32
    g = mat.astype(np.float32, copy=False).reshape(R, ng, 32)
    absmax = np.max(np.abs(g), axis=-1, keepdims=True)
    scale = np.where(absmax > 0, absmax / 127.0, 1.0).astype(np.float16)
    s_f32 = np.where(scale.astype(np.float32) == 0, 1.0, scale.astype(np.float32))
    q = np.clip(np.round(g / s_f32), -127, 127).astype(np.int8)
    out = np.concatenate([scale.view(np.uint8).reshape(R, ng, 2), q.view(np.uint8).reshape(R, ng, 32)], axis=-1)
    return np.ascontiguousarray(out.reshape(R, ng * 34))


def pack_non_expert(smoe_dir: str) -> None:
    t0 = time.perf_counter()
    d = Path(smoe_dir)
    with open(d / "config.json") as f:
        cfg = json.load(f)

    V, H, L = cfg["vocab_size"], cfg["hidden_size"], cfg["num_hidden_layers"]
    n_heads, n_kv, head_dim = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    E, top_k, I = cfg["num_experts"], cfg["num_experts_per_tok"], cfg["moe_intermediate_size"]
    eps, theta = float(cfg["rms_norm_eps"]), float(cfg["rope_theta"])
    norm_topk = 1 if cfg.get("norm_topk_prob", True) else 0

    out_path = d / "non_expert_parity.bin"
    with safe_open(str(d / "non_expert.safetensors"), framework="pt", device="cpu") as sf, open(out_path, "wb") as f:
        hdr = struct.pack("<8s10i2f8x", b"SMNE0003", V, H, L, n_heads, n_kv, head_dim, E, top_k, I, norm_topk, eps, theta)
        f.write(hdr)

        def get_f32(name: str) -> np.ndarray:
            return sf.get_tensor(name).float().numpy()

        f.write(quantize_q8_0_rows(get_f32("model.embed_tokens.weight")).tobytes())
        f.write(np.ascontiguousarray(get_f32("model.norm.weight"), dtype=np.float32).tobytes())
        f.write(quantize_q8_0_rows(get_f32("lm_head.weight")).tobytes())

        for i in range(L):
            f.write(np.ascontiguousarray(get_f32(f"model.layers.{i}.input_layernorm.weight"), dtype=np.float32).tobytes())
            f.write(np.ascontiguousarray(get_f32(f"model.layers.{i}.post_attention_layernorm.weight"), dtype=np.float32).tobytes())
            f.write(np.ascontiguousarray(get_f32(f"model.layers.{i}.self_attn.q_norm.weight"), dtype=np.float32).tobytes())
            f.write(np.ascontiguousarray(get_f32(f"model.layers.{i}.self_attn.k_norm.weight"), dtype=np.float32).tobytes())
            f.write(np.ascontiguousarray(get_f32(f"model.layers.{i}.mlp.gate.weight"), dtype=np.float32).tobytes())
            f.write(quantize_q4_0_rows(get_f32(f"model.layers.{i}.self_attn.q_proj.weight")).tobytes())
            f.write(quantize_q8_0_rows(get_f32(f"model.layers.{i}.self_attn.k_proj.weight")).tobytes())
            f.write(quantize_q4_0_rows(get_f32(f"model.layers.{i}.self_attn.v_proj.weight")).tobytes())
            f.write(quantize_q4_0_rows(get_f32(f"model.layers.{i}.self_attn.o_proj.weight")).tobytes())

    sz = os.path.getsize(out_path) / (1024**3)
    print(f"Packed {out_path} ({sz:.2f} GiB) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoe-dir", required=True)
    args = p.parse_args()
    pack_non_expert(args.smoe_dir)
