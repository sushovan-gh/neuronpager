"""Convert a Hugging Face OLMoE BF16 checkpoint into .smoe (32 KB neuron-bundled SSD format) + RAM gate index."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .format import SmoeLayout
from .quant import quantize_q4_0_rows


def convert_olmoe_to_smoe(model_dir: str, out_dir: str) -> None:
    t0 = time.perf_counter()
    model_path = Path(model_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    with open(model_path / "config.json") as f:
        cfg = json.load(f)

    L_total = cfg["num_hidden_layers"]
    E_total = cfg["num_experts"]
    H = cfg["hidden_size"]
    I = cfg["intermediate_size"]
    top_k = cfg["num_experts_per_tok"]

    layout = SmoeLayout(
        num_layers=L_total,
        num_experts=E_total,
        hidden_size=H,
        intermediate_size=I,
        top_k=top_k,
    )
    print(
        f"Converting OLMoE ({L_total}L, {E_total}E, H={H}, I={I}, top_k={top_k}) -> "
        f"{layout.neurons_per_block} neurons/32KB block, {layout.blocks_per_expert} blocks/expert "
        f"({layout.expert_bytes / 1e6:.2f} MB/expert, total SSD={layout.num_layers * layout.num_experts * layout.expert_bytes / 1e9:.2f} GB)",
        flush=True,
    )

    with open(model_path / "model.safetensors.index.json") as f:
        weight_map = json.load(f)["weight_map"]

    shard_handles = {}

    def get_tensor(name: str) -> torch.Tensor:
        shard = weight_map[name]
        if shard not in shard_handles:
            shard_handles[shard] = safe_open(str(model_path / shard), framework="pt", device="cpu")
        return shard_handles[shard].get_tensor(name)

    # 1. Save all non-expert weights (embeddings, attention, norms, routers, lm_head) in BF16
    non_expert = {}
    for k in weight_map:
        if ".mlp.experts." not in k:
            non_expert[k] = get_tensor(k).to(torch.bfloat16)
    save_file(non_expert, str(out_path / "non_expert.safetensors"))
    ne_mb = os.path.getsize(out_path / "non_expert.safetensors") / (1024 * 1024)
    print(f"Saved non_expert.safetensors ({ne_mb:.1f} MB)", flush=True)

    # 2. Pack Q4_0 W_gate index (for RAM) and 32KB neuron-bundled (W_up, W_down) into experts.smoe (for SSD)
    smoe_file = out_path / "experts.smoe"
    gates_file = out_path / "gates_q4.bin"

    n_per_blk = layout.neurons_per_block
    b_per_exp = layout.blocks_per_expert
    row_bytes = layout.row_bytes
    neuron_bytes = layout.neuron_bytes
    block_bytes = layout.block_bytes

    with open(smoe_file, "wb") as fsmoe, open(gates_file, "wb") as fgates:
        fsmoe.write(layout.encode_header(extra={"model_type": cfg["model_type"], "quant": "Q4_0"}))
        blk_buf = np.zeros((b_per_exp, block_bytes), dtype=np.uint8)

        for L in range(L_total):
            tL = time.perf_counter()
            for e in range(E_total):
                prefix = f"model.layers.{L}.mlp.experts.{e}"
                w_gate = get_tensor(f"{prefix}.gate_proj.weight").float().numpy()  # [I, H]
                w_up = get_tensor(f"{prefix}.up_proj.weight").float().numpy()      # [I, H]
                w_down = get_tensor(f"{prefix}.down_proj.weight").float().numpy()  # [H, I]

                # Pack W_gate -> gates_q4.bin
                q_gate = quantize_q4_0_rows(w_gate)  # [I, row_bytes]
                fgates.write(q_gate.tobytes())

                # Pack W_up [I, H] and W_down^T [I, H] into interleaved neuron bundles [I, 2*row_bytes]
                q_up = quantize_q4_0_rows(w_up)
                q_down_t = quantize_q4_0_rows(np.ascontiguousarray(w_down.T))
                bundles = np.concatenate([q_up, q_down_t], axis=1)  # [I, neuron_bytes]

                blk_buf.fill(0)
                for b in range(b_per_exp):
                    n0 = b * n_per_blk
                    n1 = min(I, n0 + n_per_blk)
                    cnt = n1 - n0
                    blk_buf[b, : cnt * neuron_bytes] = bundles[n0:n1].reshape(-1)
                fsmoe.write(blk_buf.tobytes())

            print(f"  Layer {L:2d}/{L_total-1} packed in {time.perf_counter()-tL:.2f}s", flush=True)

    # Copy config + tokenizer files for standalone loading
    for fname in ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
        src = model_path / fname
        if src.exists():
            (out_path / fname).write_bytes(src.read_bytes())

    smoe_gb = os.path.getsize(smoe_file) / (1024**3)
    gates_gb = os.path.getsize(gates_file) / (1024**3)
    print(
        f"Done in {time.perf_counter()-t0:.1f}s! "
        f"experts.smoe={smoe_gb:.2f} GB, gates_q4.bin={gates_gb:.2f} GB, non_expert={ne_mb:.1f} MB",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    convert_olmoe_to_smoe(args.model_dir, args.out_dir)


if __name__ == "__main__":
    main()
