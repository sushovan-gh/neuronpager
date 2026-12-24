"""Convert a DeepSeek-V2-Lite Q4_0 GGUF directly into NeuronPager .npg + gates_q4.bin + non_expert_parity.bin.

Streams one layer at a time with zero intermediate safetensors so disk usage stays minimal.
Copies exact GGUF Q4_0 bytes for all Q4_0 non-expert tensors and for routed gate/up rows.
"""
import argparse
import json
import os
import struct
import time
from pathlib import Path

import numpy as np
from gguf import GGUFReader, GGMLQuantizationType, dequantize

from .format import SmoeLayout
from .quant import quantize_q4_0_rows


def quantize_q8_0_rows(mat: np.ndarray) -> np.ndarray:
    R, C = mat.shape
    assert C % 32 == 0
    ng = C // 32
    g = mat.astype(np.float32, copy=False).reshape(R, ng, 32)
    absmax = np.max(np.abs(g), axis=-1, keepdims=True)
    scale = np.where(absmax > 0, absmax / 127.0, 1.0).astype(np.float16)
    s_f32 = np.where(scale.astype(np.float32) == 0, 1.0, scale.astype(np.float32))
    q = np.clip(np.round(g / s_f32), -127, 127).astype(np.int8)
    out = np.concatenate(
        [scale.view(np.uint8).reshape(R, ng, 2), q.view(np.uint8).reshape(R, ng, 32)],
        axis=-1,
    )
    return np.ascontiguousarray(out.reshape(R, ng * 34))


def convert_deepseek2_gguf(gguf_path: str, cfg_dir: str, out_dir: str) -> None:
    t0 = time.perf_counter()
    cfg_path = Path(cfg_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    with open(cfg_path / "config.json") as f:
        cfg = json.load(f)

    V = int(cfg["vocab_size"])
    H = int(cfg["hidden_size"])
    L = int(cfg["num_hidden_layers"])
    n_dense = int(cfg.get("first_k_dense_replace", 1))
    L_moe = L - n_dense
    n_heads = int(cfg["num_attention_heads"])
    kv_lora_rank = int(cfg["kv_lora_rank"])
    qk_nope_hd = int(cfg["qk_nope_head_dim"])
    qk_rope_hd = int(cfg["qk_rope_head_dim"])
    v_hd = int(cfg["v_head_dim"])
    I_dense = int(cfg["intermediate_size"])
    E = int(cfg["n_routed_experts"])
    n_shared = int(cfg["n_shared_experts"])
    top_k = int(cfg["num_experts_per_tok"])
    I_moe = int(cfg["moe_intermediate_size"])
    I_shared = n_shared * I_moe
    norm_topk = 1 if cfg.get("norm_topk_prob", False) else 0

    eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg["rope_theta"])
    rs = cfg.get("rope_scaling") or {}
    rope_factor = float(rs.get("factor", 1.0))
    orig_ctx = int(rs.get("original_max_position_embeddings", 4096))
    beta_fast = float(rs.get("beta_fast", 32.0))
    beta_slow = float(rs.get("beta_slow", 1.0))
    mscale_all = float(rs.get("mscale_all_dim", rs.get("mscale", 1.0)))
    yarn_log_mult = 0.1 * mscale_all

    layout = SmoeLayout(
        num_layers=L_moe,
        num_experts=E,
        hidden_size=H,
        intermediate_size=I_moe,
        top_k=top_k,
    )
    print(
        f"Converting DeepSeek-V2-Lite GGUF ({L}L = {n_dense} dense + {L_moe} MoE, "
        f"{E}E top-{top_k}, H={H}, I_moe={I_moe}, I_shared={I_shared}) -> "
        f"{layout.neurons_per_block} neurons/32KB block, {layout.blocks_per_expert} blocks/expert "
        f"({layout.expert_bytes / 1e6:.2f} MB/expert, experts.npg={L_moe * E * layout.expert_bytes / 1e9:.2f} GB)",
        flush=True,
    )

    reader = GGUFReader(gguf_path)
    tmap = {t.name: t for t in reader.tensors}

    def raw_q4(name: str, expected_rows: int, expected_cols: int) -> bytes:
        t = tmap[name]
        assert t.tensor_type == GGMLQuantizationType.Q4_0, f"{name} is {t.tensor_type}, expected Q4_0"
        row_b = (expected_cols // 32) * 18
        expected_bytes = expected_rows * row_b
        b = bytes(t.data)
        assert len(b) == expected_bytes, f"{name}: got {len(b)} bytes, expected {expected_bytes}"
        return b

    def raw_f32(name: str, expected_elems: int) -> bytes:
        t = tmap[name]
        arr = np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32).reshape(-1)
        assert arr.size == expected_elems, f"{name}: got {arr.size} elems, expected {expected_elems}"
        return np.ascontiguousarray(arr, dtype=np.float32).tobytes()

    def dq(name: str) -> np.ndarray:
        t = tmap[name]
        return np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)

    # 1. Pack non_expert_parity.bin directly from GGUF
    ne_path = out_path / "non_expert_parity.bin"
    q_dim = n_heads * (qk_nope_hd + qk_rope_hd)
    kv_a_dim = kv_lora_rank + qk_rope_hd
    kv_b_dim = n_heads * (qk_nope_hd + v_hd)
    v_dim = n_heads * v_hd

    with open(ne_path, "wb") as f:
        hdr = struct.pack(
            "<8s16i6f",
            b"NPDS0001",
            V, H, L, n_dense, n_heads, kv_lora_rank, qk_nope_hd, qk_rope_hd,
            v_hd, I_dense, I_shared, E, top_k, I_moe, norm_topk, orig_ctx,
            eps, rope_theta, rope_factor, beta_fast, beta_slow, yarn_log_mult,
        )
        assert len(hdr) == 96
        f.write(hdr)

        f.write(raw_q4("token_embd.weight", V, H))
        f.write(raw_f32("output_norm.weight", H))
        # lm_head (output.weight) is Q6_K in GGUF -> pack as Q8_0
        lm_w = dq("output.weight").reshape(V, H)
        f.write(quantize_q8_0_rows(lm_w).tobytes())
        del lm_w

        for l in range(L):
            f.write(raw_f32(f"blk.{l}.attn_norm.weight", H))
            f.write(raw_f32(f"blk.{l}.ffn_norm.weight", H))
            f.write(raw_f32(f"blk.{l}.attn_kv_a_norm.weight", kv_lora_rank))
            f.write(raw_q4(f"blk.{l}.attn_q.weight", q_dim, H))
            f.write(raw_q4(f"blk.{l}.attn_kv_a_mqa.weight", kv_a_dim, H))
            f.write(raw_q4(f"blk.{l}.attn_kv_b.weight", kv_b_dim, kv_lora_rank))
            f.write(raw_q4(f"blk.{l}.attn_output.weight", H, v_dim))
            if l < n_dense:
                f.write(raw_q4(f"blk.{l}.ffn_gate.weight", I_dense, H))
                f.write(raw_q4(f"blk.{l}.ffn_up.weight", I_dense, H))
                f.write(raw_q4(f"blk.{l}.ffn_down.weight", H, I_dense))
            else:
                f.write(raw_f32(f"blk.{l}.ffn_gate_inp.weight", E * H))
                f.write(raw_q4(f"blk.{l}.ffn_gate_shexp.weight", I_shared, H))
                f.write(raw_q4(f"blk.{l}.ffn_up_shexp.weight", I_shared, H))
                f.write(raw_q4(f"blk.{l}.ffn_down_shexp.weight", H, I_shared))

    ne_mb = os.path.getsize(ne_path) / (1024 * 1024)
    print(f"Packed {ne_path.name} ({ne_mb:.1f} MiB) in {time.perf_counter() - t0:.1f}s", flush=True)

    # 2. Stream MoE layers (l = n_dense .. L-1) -> experts.npg + gates_q4.bin + alpha_f32.bin
    npg_file = out_path / "experts.npg"
    gates_file = out_path / "gates_q4.bin"
    alpha_file = out_path / "alpha_f32.bin"

    n_per_blk = layout.neurons_per_block
    b_per_exp = layout.blocks_per_expert
    neuron_bytes = layout.neuron_bytes
    block_bytes = layout.block_bytes
    row_bytes = layout.row_bytes

    extra_meta = {
        "model_type": cfg["model_type"],
        "quant": "Q4_0",
        "norm_topk_prob": bool(norm_topk),
        "first_k_dense_replace": n_dense,
        "n_shared_experts": n_shared,
        "source": "gguf_q4_0",
    }

    with open(npg_file, "wb") as fnpg, open(gates_file, "wb") as fgates, open(alpha_file, "wb") as falpha:
        fnpg.write(layout.encode_header(extra=extra_meta))
        blk_buf = np.zeros((b_per_exp, block_bytes), dtype=np.uint8)

        for l_moe in range(L_moe):
            l = l_moe + n_dense
            tL = time.perf_counter()

            # Raw Q4_0 bytes for gate and up: shape [E, I_moe, row_bytes]
            t_gate = tmap[f"blk.{l}.ffn_gate_exps.weight"]
            t_up = tmap[f"blk.{l}.ffn_up_exps.weight"]
            assert t_gate.tensor_type == GGMLQuantizationType.Q4_0
            assert t_up.tensor_type == GGMLQuantizationType.Q4_0
            wg_q4_all = np.frombuffer(t_gate.data, dtype=np.uint8).reshape(E, I_moe, row_bytes)
            wu_q4_all = np.frombuffer(t_up.data, dtype=np.uint8).reshape(E, I_moe, row_bytes)

            # Dequantize up & down for alpha = ||W_down[:, j]||_2 * ||W_up[j]||_2 and down transpose
            wu_all = dq(f"blk.{l}.ffn_up_exps.weight")    # [E, I_moe, H]
            wd_all = dq(f"blk.{l}.ffn_down_exps.weight")  # [E, H, I_moe]

            for ex in range(E):
                wu = wu_all[ex]  # [I_moe, H]
                wd = wd_all[ex]  # [H, I_moe]

                wd_norm = np.linalg.norm(wd, axis=0)  # [I_moe]
                wu_norm = np.linalg.norm(wu, axis=1)  # [I_moe]
                alpha_e = (wd_norm * wu_norm).astype(np.float32)
                perm = np.argsort(-alpha_e)

                # Exact raw Q4_0 rows for gate & up (zero requantization loss!)
                fgates.write(np.ascontiguousarray(wg_q4_all[ex][perm]).tobytes())
                falpha.write(np.ascontiguousarray(alpha_e[perm], dtype=np.float32).tobytes())

                q_up = np.ascontiguousarray(wu_q4_all[ex][perm])
                wd_p_t = np.ascontiguousarray(wd[:, perm].T)  # [I_moe, H]
                q_down_t = quantize_q4_0_rows(wd_p_t)
                bundles = np.concatenate([q_up, q_down_t], axis=1)

                blk_buf.fill(0)
                for b in range(b_per_exp):
                    n0 = b * n_per_blk
                    n1 = min(I_moe, n0 + n_per_blk)
                    cnt = n1 - n0
                    blk_buf[b, : cnt * neuron_bytes] = bundles[n0:n1].reshape(-1)
                fnpg.write(blk_buf.tobytes())

            del wu_all, wd_all
            if (l_moe + 1) % 6 == 0 or l_moe == 0 or l_moe == L_moe - 1:
                print(
                    f"  MoE layer {l_moe:2d}/{L_moe - 1} (blk.{l}) packed "
                    f"({time.perf_counter() - tL:.1f}s/layer, elapsed={time.perf_counter() - t0:.0f}s)",
                    flush=True,
                )

    for fname in ["config.json", "tokenizer.json", "tokenizer_config.json"]:
        src = cfg_path / fname
        if src.exists():
            (out_path / fname).write_bytes(src.read_bytes())

    print(
        f"Done in {time.perf_counter() - t0:.1f}s! "
        f"experts.npg={os.path.getsize(npg_file) / 1024**3:.2f} GiB, "
        f"gates_q4.bin={os.path.getsize(gates_file) / 1024**3:.2f} GiB, "
        f"non_expert_parity.bin={os.path.getsize(ne_path) / 1024**3:.2f} GiB, "
        f"alpha_f32.bin={os.path.getsize(alpha_file) / 1024**2:.1f} MiB",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", required=True)
    p.add_argument("--cfg-dir", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    convert_deepseek2_gguf(args.gguf, args.cfg_dir, args.out_dir)


if __name__ == "__main__":
    main()
