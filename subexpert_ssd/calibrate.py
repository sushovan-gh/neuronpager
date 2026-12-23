"""Low-RAM layer-by-layer calibration for co-activation neuron clustering, alpha weights, and per-layer error curves."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, OlmoeForCausalLM
from transformers.models.olmoe.modeling_olmoe import OlmoeRotaryEmbedding

from .format import SmoeLayout


def greedy_coactivation_perm(contrib: np.ndarray, block_size: int) -> np.ndarray:
    """
    Cluster neurons into blocks of block_size so high-energy, co-firing neurons share the same 32 KB SSD block.
    contrib: [T, I] non-negative per-token neuron contribution magnitudes |g * u| * ||w_down||_2
    """
    T, I = contrib.shape
    energy = np.mean(contrib * contrib, axis=0)  # [I]
    norms = np.linalg.norm(contrib, axis=0, keepdims=True) + 1e-8
    C_norm = contrib / norms  # [T, I]
    sim = C_norm.T @ C_norm   # [I, I] cosine similarity in [0, 1]
    sqrt_e = np.sqrt(energy + 1e-12)

    assigned = np.zeros(I, dtype=bool)
    perm = np.empty(I, dtype=np.int32)
    pos = 0
    order_by_e = np.argsort(-energy)

    while pos < I:
        # Pick highest-energy unassigned neuron as block seed
        seed = -1
        for idx in order_by_e:
            if not assigned[idx]:
                seed = int(idx)
                break
        assigned[seed] = True
        perm[pos] = seed
        pos += 1

        need = min(block_size - 1, I - pos)
        if need <= 0:
            break
        # Score remaining neurons by co-activation similarity with seed * energy weight
        scores = sim[seed] * sqrt_e
        scores[assigned] = -1.0
        # Fast top-need selection
        chosen = np.argpartition(scores, I - need)[I - need :]
        chosen = chosen[np.argsort(-scores[chosen])]
        for c in chosen:
            c_int = int(c)
            assigned[c_int] = True
            perm[pos] = c_int
            pos += 1

    return perm


def calibrate_olmoe(model_dir: str, calib_text_path: str, out_npz: str, max_tokens: int = 512) -> None:
    t0 = time.perf_counter()
    model_path = Path(model_dir)
    with open(model_path / "config.json") as f:
        cfg_dict = json.load(f)
    cfg = AutoConfig.from_pretrained(str(model_path))
    tok = AutoTokenizer.from_pretrained(str(model_path))

    L_total = cfg_dict["num_hidden_layers"]
    E_total = cfg_dict["num_experts"]
    H = cfg_dict["hidden_size"]
    I = cfg_dict["intermediate_size"]
    top_k = cfg_dict["num_experts_per_tok"]
    layout = SmoeLayout(L_total, E_total, H, I, top_k)
    n_per_blk = layout.neurons_per_block
    B = layout.blocks_per_expert

    text = Path(calib_text_path).read_text(encoding="utf-8")
    input_ids = tok(text, return_tensors="pt").input_ids[:, :max_tokens]
    T = input_ids.shape[1]
    print(f"Calibrating OLMoE ({L_total}L, {E_total}E) on {T} train tokens from {calib_text_path}", flush=True)

    with open(model_path / "model.safetensors.index.json") as f:
        weight_map = json.load(f)["weight_map"]
    shard_handles = {}

    def get_t(name: str) -> torch.Tensor:
        sh = weight_map[name]
        if sh not in shard_handles:
            shard_handles[sh] = safe_open(str(model_path / sh), framework="pt", device="cpu")
        return shard_handles[sh].get_tensor(name)

    # Materialize ONLY non-expert skeleton so peak RAM stays < 2.5 GB
    non_expert_sd = {k: get_t(k).to(torch.bfloat16) for k in weight_map if ".mlp.experts." not in k}
    with torch.device("meta"):
        model = OlmoeForCausalLM(cfg)
    model.load_state_dict(non_expert_sd, strict=False, assign=True)
    model.model.rotary_emb = OlmoeRotaryEmbedding(config=cfg)
    model.eval()

    # Run embedding + causal mask + RoPE once, then step layer-by-layer loading 1 layer of BF16 experts at a time
    with torch.no_grad():
        hidden = model.model.embed_tokens(input_ids).to(torch.bfloat16)
        position_ids = torch.arange(T, dtype=torch.long).unsqueeze(0)
        position_embeddings = model.model.rotary_emb(hidden, position_ids)
        # Causal additive mask [1, 1, T, T]
        mask = torch.full((T, T), float("-inf"), dtype=torch.bfloat16)
        mask = torch.triu(mask, diagonal=1).unsqueeze(0).unsqueeze(0)

    perms = np.zeros((L_total, E_total, I), dtype=np.int32)
    alphas = np.zeros((L_total, E_total, I), dtype=np.float32)
    eval_ratios = np.array([0.15, 0.25, 0.35, 0.50, 0.65, 0.80, 1.00], dtype=np.float32)
    layer_errs = np.zeros((L_total, len(eval_ratios)), dtype=np.float32)

    for L in range(L_total):
        tL = time.perf_counter()
        layer = model.model.layers[L]
        with torch.no_grad():
            residual = hidden
            h_norm = layer.input_layernorm(hidden)
            attn_out, _ = layer.self_attn(
                hidden_states=h_norm,
                attention_mask=mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
            hidden = residual + attn_out
            residual = hidden
            h_mlp_in = layer.post_attention_layernorm(hidden).float().squeeze(0)  # [T, H]

            # Router
            w_router = get_t(f"model.layers.{L}.mlp.gate.weight").float()
            logits = h_mlp_in @ w_router.T
            probs_all = F.softmax(logits, dim=-1)
            top_probs, top_idx = torch.topk(probs_all, top_k, dim=-1)  # [T, K]

            # Load layer L experts once in float32 (~0.86 GB, freed at end of layer)
            W_gate = [get_t(f"model.layers.{L}.mlp.experts.{e}.gate_proj.weight").float() for e in range(E_total)]
            W_up = [get_t(f"model.layers.{L}.mlp.experts.{e}.up_proj.weight").float() for e in range(E_total)]
            W_down = [get_t(f"model.layers.{L}.mlp.experts.{e}.down_proj.weight").float() for e in range(E_total)]

            # Compute exact layer MLP output + per-expert calibration stats
            mlp_out = torch.zeros_like(h_mlp_in)
            x_rms = float(torch.sqrt(torch.mean(h_mlp_in * h_mlp_in)).item())

            for e in range(E_total):
                tok_mask = (top_idx == e).any(dim=-1)
                wd_norm = torch.linalg.norm(W_down[e], dim=0).numpy()  # [I]
                if int(tok_mask.sum().item()) >= 4:
                    xe = h_mlp_in[tok_mask]  # [Te, H]
                    ge = F.silu(xe @ W_gate[e].T)  # [Te, I]
                    ue = xe @ W_up[e].T            # [Te, I]
                    u_rms = torch.sqrt(torch.mean(ue * ue, dim=0) + 1e-12).numpy()
                    alpha_e = (wd_norm * u_rms).astype(np.float32)
                    contrib = (ge * ue).abs().numpy() * wd_norm[None, :]  # [Te, I]
                    perm_e = greedy_coactivation_perm(contrib, n_per_blk)
                else:
                    wu_norm = torch.linalg.norm(W_up[e], dim=1).numpy()
                    alpha_e = (wd_norm * wu_norm * x_rms / np.sqrt(H)).astype(np.float32)
                    perm_e = np.argsort(-alpha_e).astype(np.int32)

                perms[L, e] = perm_e
                alphas[L, e] = alpha_e

            # Measure calibration relative L2 error curve across eval_ratios on a 64-token subsample
            sub_T = min(64, T)
            err_accum = np.zeros(len(eval_ratios), dtype=np.float64)
            for t in range(T):
                xt = h_mlp_in[t]
                yt_full = torch.zeros(H)
                # Cache per-slot intermediates only for first sub_T tokens
                slot_data = []
                for k in range(top_k):
                    e = int(top_idx[t, k])
                    p = float(top_probs[t, k])
                    g = F.silu(xt @ W_gate[e].T)
                    u = xt @ W_up[e].T
                    act = g * u
                    ye = W_down[e] @ act
                    yt_full += p * ye
                    if t < sub_T:
                        perm_e = torch.from_numpy(perms[L, e]).long()
                        a_e = torch.from_numpy(alphas[L, e])[perm_e]
                        g_p = g[perm_e]
                        act_p = act[perm_e]
                        wd_p = W_down[e][:, perm_e]
                        # Per-block scores after permutation
                        b_scores = np.zeros(B, dtype=np.float32)
                        for b in range(B):
                            n0 = b * n_per_blk
                            n1 = min(I, n0 + n_per_blk)
                            w = g_p[n0:n1] * a_e[n0:n1]
                            b_scores[b] = p * float(torch.linalg.norm(w).item())
                        slot_data.append((p, act_p, wd_p, b_scores))

                mlp_out[t] = yt_full
                if t < sub_T:
                    y_norm = float(torch.linalg.norm(yt_full).item()) + 1e-8
                    flat_s = np.concatenate([sd[3] for sd in slot_data])
                    total_b = top_k * B
                    for ri, r in enumerate(eval_ratios):
                        if r >= 0.999:
                            continue
                        k_keep = max(1, int(round(total_b * float(r))))
                        top_f = np.argpartition(flat_s, total_b - k_keep)[total_b - k_keep :]
                        y_hat = torch.zeros(H)
                        for slot_i, (p, act_p, wd_p, _) in enumerate(slot_data):
                            lo, hi = slot_i * B, (slot_i + 1) * B
                            sel_b = top_f[(top_f >= lo) & (top_f < hi)] - lo
                            if len(sel_b) > 0:
                                idx_list = []
                                for b in sel_b:
                                    n0 = int(b) * n_per_blk
                                    n1 = min(I, n0 + n_per_blk)
                                    idx_list.extend(range(n0, n1))
                                idx_t = torch.tensor(idx_list, dtype=torch.long)
                                y_hat += p * (wd_p[:, idx_t] @ act_p[idx_t])
                        err_accum[ri] += float(torch.linalg.norm(yt_full - y_hat).item()) / y_norm

            layer_errs[L] = (err_accum / sub_T).astype(np.float32)
            hidden = residual + mlp_out.unsqueeze(0).to(torch.bfloat16)
            del W_gate, W_up, W_down

        print(
            f"  Layer {L:2d}/{L_total-1} calibrated in {time.perf_counter()-tL:.1f}s | "
            f"err@50%={layer_errs[L, 3]:.3f}, err@35%={layer_errs[L, 2]:.3f}, err@25%={layer_errs[L, 1]:.3f}",
            flush=True,
        )

    Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, perms=perms, alphas=alphas, eval_ratios=eval_ratios, layer_errs=layer_errs)
    print(f"Saved calibration to {out_npz} in {time.perf_counter()-t0:.1f}s", flush=True)


def solve_adaptive_budgets(eval_ratios: np.ndarray, layer_errs: np.ndarray, target_avg_keep: float) -> list[float]:
    """
    Water-filling allocation across layers to minimize sum_L err_L(r_L)^2 subject to mean(r_L) <= target_avg_keep.
    """
    L_total = layer_errs.shape[0]
    grid = np.linspace(0.15, 1.00, 35)  # 0.025 step
    interp_err2 = np.zeros((L_total, len(grid)), dtype=np.float64)
    for L in range(L_total):
        e = np.interp(grid, eval_ratios, layer_errs[L])
        interp_err2[L] = e * e

    idx = np.zeros(L_total, dtype=int)  # start every layer at 0.15
    step_val = float(grid[1] - grid[0])
    target_steps = int(round((target_avg_keep - float(grid[0])) * L_total / step_val))
    target_steps = max(0, min(target_steps, L_total * (len(grid) - 1)))

    for _ in range(target_steps):
        best_L = -1
        best_gain = -1.0
        for L in range(L_total):
            if idx[L] + 1 < len(grid):
                gain = interp_err2[L, idx[L]] - interp_err2[L, idx[L] + 1]
                if gain > best_gain:
                    best_gain = gain
                    best_L = L
        if best_L < 0:
            break
        idx[best_L] += 1

    return [round(float(grid[i]), 4) for i in idx]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--calib-text", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-tokens", type=int, default=512)
    args = p.parse_args()
    calibrate_olmoe(args.model_dir, args.calib_text, args.out, max_tokens=args.max_tokens)


if __name__ == "__main__":
    main()
