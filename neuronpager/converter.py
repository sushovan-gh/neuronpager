"""Convert a Hugging Face OLMoE BF16 checkpoint into .smoe v2 (co-activation clustered 32 KB blocks + alpha weights)."""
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


def convert_olmoe_to_smoe(model_dir: str, out_dir: str, calib_path: str | None = None) -> None:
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

    perms = None
    alphas = None
    extra_meta: dict = {"model_type": cfg["model_type"], "quant": "Q4_0", "calibrated": False}
    if calib_path:
        cal = np.load(calib_path)
        perms = cal["perms"]          # [L, E, I] int32
        alphas = cal["alphas"]        # [L, E, I] float32
        extra_meta["calibrated"] = True
        extra_meta["eval_ratios"] = [round(float(x), 4) for x in cal["eval_ratios"]]
        extra_meta["layer_errs"] = [[round(float(v), 5) for v in row] for row in cal["layer_errs"]]
        print(f"Loaded calibration from {calib_path}: perms={perms.shape}, alphas={alphas.shape}", flush=True)

    layout = SmoeLayout(
        num_layers=L_total,
        num_experts=E_total,
        hidden_size=H,
        intermediate_size=I,
        top_k=top_k,
    )
    print(
        f"Converting OLMoE ({L_total}L, {E_total}E, H={H}, I={I}, top_k={top_k}, calibrated={bool(calib_path)}) -> "
        f"{layout.neurons_per_block} neurons/32KB block, {layout.blocks_per_expert} blocks/expert",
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

    non_expert = {}
    for k in weight_map:
        if ".mlp.experts." not in k:
            non_expert[k] = get_tensor(k).to(torch.bfloat16)
    save_file(non_expert, str(out_path / "non_expert.safetensors"))
    ne_mb = os.path.getsize(out_path / "non_expert.safetensors") / (1024 * 1024)

    smoe_file = out_path / "experts.smoe"
    gates_file = out_path / "gates_q4.bin"
    alpha_file = out_path / "alpha_f32.bin"

    n_per_blk = layout.neurons_per_block
    b_per_exp = layout.blocks_per_expert
    neuron_bytes = layout.neuron_bytes
    block_bytes = layout.block_bytes

    with open(smoe_file, "wb") as fsmoe, open(gates_file, "wb") as fgates, open(alpha_file, "wb") as falpha:
        fsmoe.write(layout.encode_header(extra=extra_meta))
        blk_buf = np.zeros((b_per_exp, block_bytes), dtype=np.uint8)

        for L in range(L_total):
            tL = time.perf_counter()
            for e in range(E_total):
                prefix = f"model.layers.{L}.mlp.experts.{e}"
                w_gate = get_tensor(f"{prefix}.gate_proj.weight").float().numpy()  # [I, H]
                w_up = get_tensor(f"{prefix}.up_proj.weight").float().numpy()      # [I, H]
                w_down = get_tensor(f"{prefix}.down_proj.weight").float().numpy()  # [H, I]

                if perms is not None:
                    p = perms[L, e]
                    w_gate = np.ascontiguousarray(w_gate[p])
                    w_up = np.ascontiguousarray(w_up[p])
                    w_down = np.ascontiguousarray(w_down[:, p])
                    a_vec = np.ascontiguousarray(alphas[L, e][p], dtype=np.float32)
                else:
                    # Fallback static weight-norm alpha
                    wd_norm = np.linalg.norm(w_down, axis=0)
                    wu_norm = np.linalg.norm(w_up, axis=1)
                    a_vec = (wd_norm * wu_norm).astype(np.float32)

                fgates.write(quantize_q4_0_rows(w_gate).tobytes())
                falpha.write(a_vec.tobytes())

                q_up = quantize_q4_0_rows(w_up)
                q_down_t = quantize_q4_0_rows(np.ascontiguousarray(w_down.T))
                bundles = np.concatenate([q_up, q_down_t], axis=1)

                blk_buf.fill(0)
                for b in range(b_per_exp):
                    n0 = b * n_per_blk
                    n1 = min(I, n0 + n_per_blk)
                    cnt = n1 - n0
                    blk_buf[b, : cnt * neuron_bytes] = bundles[n0:n1].reshape(-1)
                fsmoe.write(blk_buf.tobytes())

            print(f"  Layer {L:2d}/{L_total-1} packed in {time.perf_counter()-tL:.2f}s", flush=True)

    for fname in ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
        src = model_path / fname
        if src.exists():
            (out_path / fname).write_bytes(src.read_bytes())

    smoe_gb = os.path.getsize(smoe_file) / (1024**3)
    gates_gb = os.path.getsize(gates_file) / (1024**3)
    alpha_mb = os.path.getsize(alpha_file) / (1024**2)
    print(
        f"Done in {time.perf_counter()-t0:.1f}s! "
        f"experts.smoe={smoe_gb:.2f} GB, gates_q4.bin={gates_gb:.2f} GB, alpha_f32.bin={alpha_mb:.1f} MB, non_expert={ne_mb:.1f} MB",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--calib", default=None)
    args = p.parse_args()
    convert_olmoe_to_smoe(args.model_dir, args.out_dir, calib_path=args.calib)


if __name__ == "__main__":
    main()
