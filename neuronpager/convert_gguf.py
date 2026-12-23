"""Convert a Qwen3-MoE Q4_0 GGUF directly into .smoe (32 KB neuron-bundled SSD format) + RAM gate index."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader, dequantize
from safetensors.torch import save_file

from .format import SmoeLayout
from .quant import quantize_q4_0_rows


def convert_qwen3_gguf_to_smoe(gguf_path: str, cfg_dir: str, out_dir: str) -> None:
    t0 = time.perf_counter()
    cfg_path = Path(cfg_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    with open(cfg_path / "config.json") as f:
        cfg = json.load(f)

    L_total = cfg["num_hidden_layers"]
    E_total = cfg["num_experts"]
    H = cfg["hidden_size"]
    I = cfg["moe_intermediate_size"]
    top_k = cfg["num_experts_per_tok"]

    layout = SmoeLayout(
        num_layers=L_total,
        num_experts=E_total,
        hidden_size=H,
        intermediate_size=I,
        top_k=top_k,
    )
    print(
        f"Converting Qwen3-MoE GGUF ({L_total}L, {E_total}E, H={H}, I={I}, top_k={top_k}) -> "
        f"{layout.neurons_per_block} neurons/32KB block, {layout.blocks_per_expert} blocks/expert "
        f"({layout.expert_bytes / 1e6:.2f} MB/expert, total SSD={L_total * E_total * layout.expert_bytes / 1e9:.2f} GB)",
        flush=True,
    )

    reader = GGUFReader(gguf_path)
    tmap = {t.name: t for t in reader.tensors}

    def dq(name: str) -> np.ndarray:
        t = tmap[name]
        return np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)

    # 1. Extract and save non-expert weights in BF16 (matching HuggingFace Qwen3MoeForCausalLM names)
    non_expert: dict[str, torch.Tensor] = {}
    non_expert["model.embed_tokens.weight"] = torch.from_numpy(dq("token_embd.weight")).to(torch.bfloat16)
    non_expert["model.norm.weight"] = torch.from_numpy(dq("output_norm.weight")).to(torch.bfloat16)
    if "output.weight" in tmap:
        non_expert["lm_head.weight"] = torch.from_numpy(dq("output.weight")).to(torch.bfloat16)
    else:
        non_expert["lm_head.weight"] = non_expert["model.embed_tokens.weight"]

    for L in range(L_total):
        non_expert[f"model.layers.{L}.input_layernorm.weight"] = torch.from_numpy(dq(f"blk.{L}.attn_norm.weight")).to(torch.bfloat16)
        non_expert[f"model.layers.{L}.post_attention_layernorm.weight"] = torch.from_numpy(dq(f"blk.{L}.ffn_norm.weight")).to(torch.bfloat16)
        non_expert[f"model.layers.{L}.self_attn.q_proj.weight"] = torch.from_numpy(dq(f"blk.{L}.attn_q.weight")).to(torch.bfloat16)
        non_expert[f"model.layers.{L}.self_attn.k_proj.weight"] = torch.from_numpy(dq(f"blk.{L}.attn_k.weight")).to(torch.bfloat16)
        non_expert[f"model.layers.{L}.self_attn.v_proj.weight"] = torch.from_numpy(dq(f"blk.{L}.attn_v.weight")).to(torch.bfloat16)
        non_expert[f"model.layers.{L}.self_attn.o_proj.weight"] = torch.from_numpy(dq(f"blk.{L}.attn_output.weight")).to(torch.bfloat16)
        non_expert[f"model.layers.{L}.self_attn.q_norm.weight"] = torch.from_numpy(dq(f"blk.{L}.attn_q_norm.weight")).to(torch.bfloat16)
        non_expert[f"model.layers.{L}.self_attn.k_norm.weight"] = torch.from_numpy(dq(f"blk.{L}.attn_k_norm.weight")).to(torch.bfloat16)
        non_expert[f"model.layers.{L}.mlp.gate.weight"] = torch.from_numpy(dq(f"blk.{L}.ffn_gate_inp.weight")).to(torch.bfloat16)

    save_file(non_expert, str(out_path / "non_expert.safetensors"))
    ne_mb = os.path.getsize(out_path / "non_expert.safetensors") / (1024 * 1024)
    print(f"Saved non_expert.safetensors ({ne_mb:.1f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)
    del non_expert

    # 2. Stream 1 layer of experts at a time -> sort by static alpha = ||W_down||_2 * ||W_up||_2 -> pack .smoe + gates_q4.bin + alpha_f32.bin
    smoe_file = out_path / "experts.smoe"
    gates_file = out_path / "gates_q4.bin"
    alpha_file = out_path / "alpha_f32.bin"

    n_per_blk = layout.neurons_per_block
    b_per_exp = layout.blocks_per_expert
    neuron_bytes = layout.neuron_bytes
    block_bytes = layout.block_bytes

    extra_meta = {
        "model_type": cfg["model_type"],
        "quant": "Q4_0",
        "norm_topk_prob": bool(cfg.get("norm_topk_prob", True)),
        "source": "gguf_q4_0",
    }

    with open(smoe_file, "wb") as fsmoe, open(gates_file, "wb") as fgates, open(alpha_file, "wb") as falpha:
        fsmoe.write(layout.encode_header(extra=extra_meta))
        blk_buf = np.zeros((b_per_exp, block_bytes), dtype=np.uint8)

        for L in range(L_total):
            tL = time.perf_counter()
            wg_all = dq(f"blk.{L}.ffn_gate_exps.weight")  # [E, I, H]
            wu_all = dq(f"blk.{L}.ffn_up_exps.weight")    # [E, I, H]
            wd_all = dq(f"blk.{L}.ffn_down_exps.weight")  # [E, H, I]

            for e in range(E_total):
                wg = wg_all[e]  # [I, H]
                wu = wu_all[e]  # [I, H]
                wd = wd_all[e]  # [H, I]

                wd_norm = np.linalg.norm(wd, axis=0)  # [I]
                wu_norm = np.linalg.norm(wu, axis=1)  # [I]
                alpha_e = (wd_norm * wu_norm).astype(np.float32)
                perm = np.argsort(-alpha_e)

                wg_p = np.ascontiguousarray(wg[perm])
                wu_p = np.ascontiguousarray(wu[perm])
                wd_p_t = np.ascontiguousarray(wd[:, perm].T)  # [I, H]
                alpha_p = np.ascontiguousarray(alpha_e[perm], dtype=np.float32)

                fgates.write(quantize_q4_0_rows(wg_p).tobytes())
                falpha.write(alpha_p.tobytes())

                q_up = quantize_q4_0_rows(wu_p)
                q_down_t = quantize_q4_0_rows(wd_p_t)
                bundles = np.concatenate([q_up, q_down_t], axis=1)

                blk_buf.fill(0)
                for b in range(b_per_exp):
                    n0 = b * n_per_blk
                    n1 = min(I, n0 + n_per_blk)
                    cnt = n1 - n0
                    blk_buf[b, : cnt * neuron_bytes] = bundles[n0:n1].reshape(-1)
                fsmoe.write(blk_buf.tobytes())

            del wg_all, wu_all, wd_all
            if (L + 1) % 8 == 0 or L == 0:
                print(f"  Layer {L:2d}/{L_total-1} packed ({time.perf_counter()-tL:.1f}s/layer, elapsed={time.perf_counter()-t0:.0f}s)", flush=True)

    for fname in ["config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]:
        src = cfg_path / fname
        if src.exists():
            (out_path / fname).write_bytes(src.read_bytes())

    print(
        f"Done in {time.perf_counter()-t0:.1f}s! "
        f"experts.smoe={os.path.getsize(smoe_file)/1024**3:.2f} GiB, "
        f"gates_q4.bin={os.path.getsize(gates_file)/1024**3:.2f} GiB, "
        f"alpha_f32.bin={os.path.getsize(alpha_file)/1024**2:.1f} MiB",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", required=True)
    p.add_argument("--cfg-dir", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    convert_qwen3_gguf_to_smoe(args.gguf, args.cfg_dir, args.out_dir)


if __name__ == "__main__":
    main()
