#!/usr/bin/env python3
"""Generate publication-quality figures for the NeuronPager paper directly from JSON results."""
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

C_LLAMA = "#4C72B0"
C_SWAP = "#DD8452"
C_NP_V5 = "#55A868"
C_NP_G3 = "#8172B3"
C_NP_ALT = "#64B5CD"


def load_json(rel: str) -> dict:
    with open(REPO / rel) as f:
        return json.load(f)


def pool_two_rounds(rel1: str, rel2: str) -> dict:
    d1, d2 = load_json(rel1), load_json(rel2)
    tps = [p["decode_tps"] for p in d1["per_prompt"]] + [p["decode_tps"] for p in d2["per_prompt"]]
    ssd = [p.get("ssd_mb_per_tok", p.get("ssd_pgpgin_mb_per_tok")) for p in d1["per_prompt"]] + [p.get("ssd_mb_per_tok", p.get("ssd_pgpgin_mb_per_tok")) for p in d2["per_prompt"]]
    return {
        "tps_mean": float(np.mean(tps)),
        "tps_std": float(np.std(tps, ddof=1)),
        "ssd_mean": float(np.mean(ssd)),
        "ssd_std": float(np.std(ssd, ddof=1)),
    }


def make_fig_architecture():
    fig, ax = plt.subplots(figsize=(7.2, 2.75))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.8)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec="#333333", lw=1.0):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top",
                fontsize=8.2, fontweight="bold", color="#1a1a1a")
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center",
                fontsize=7.2, color="#222222", linespacing=1.28)

    def arrow(x1, y1, x2, y2, label="", dy=0.12):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.25", color="#333333", lw=1.0)
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label, ha="center", va="bottom",
                    fontsize=6.8, color="#333333")

    # Background zones
    ram_zone = mpatches.FancyBboxPatch((0.12, 1.55), 9.76, 2.12, boxstyle="round,pad=0.04",
                                       facecolor="#F4F8FB", edgecolor="#9BB7D4", lw=0.9, ls="--")
    ssd_zone = mpatches.FancyBboxPatch((0.12, 0.10), 9.76, 1.28, boxstyle="round,pad=0.04",
                                       facecolor="#FDF7F2", edgecolor="#D4A582", lw=0.9, ls="--")
    ax.add_patch(ram_zone)
    ax.add_patch(ssd_zone)
    ax.text(0.24, 3.53, "Physical RAM (Pinned + Bounded Cache)", fontsize=7.6, fontweight="bold", color="#2B547E")
    ax.text(0.24, 1.24, "NVMe SSD — .npg Format (32 KB O_DIRECT-Aligned Blocks, 0% OS Page Cache)",
            fontsize=7.6, fontweight="bold", color="#8B4513")

    # RAM boxes
    box(0.28, 1.75, 1.90, 1.55, "1. Router & Hidden x",
        "Select top-K experts\n(e.g., top-8 Qwen3,\ntop-6 DeepSeek-V2)", "#E3EEF8")
    box(2.55, 1.75, 2.25, 1.55, "2. Gate Scoring in RAM",
        "v0.5: Q4_0 W_gate (4.5 bpw)\nG3: Q2_1_G64 selector (2.5 bpw)\nScore blocks via alpha_j |SiLU(g_j)|", "#DCECD5")
    box(5.18, 1.75, 2.15, 1.55, "3. Top-k + FreeHits",
        "Keep top-k blocks (k=0.5–0.6)\n+ cached tail blocks up to\nFH_MAX * k (zero extra I/O)", "#EDE7F6")
    box(7.70, 1.75, 2.02, 1.55, "4. Clock-LRU Cache",
        "Bounded 32 KB block pool\nAVX-512 SwiGLU compute\non hits + streamed misses", "#E3EEF8")

    # SSD boxes
    box(0.28, 0.22, 4.52, 0.88, "Gate-Split .npg Layout (v0.5: 2-matrix, 14 neurons/32 KB)",
        "4 KB JSON Header | [ Expert 0: Block 0 (W_up, W_down) | Block 1 | ... ] | ...", "#FBE9D7")
    box(5.18, 0.22, 4.54, 0.88, "G3 Layout (3-matrix, 9 neurons/32 KB) + Parallel O_DIRECT",
        "Each 32 KB block packs (W_gate Q4_0, W_up Q4_0, W_down Q4_0)\nSorted ascending-offset pread() across OpenMP threads", "#FBE9D7")

    arrow(2.18, 2.52, 2.55, 2.52)
    arrow(4.80, 2.52, 5.18, 2.52)
    arrow(7.33, 2.52, 7.70, 2.52, "hits", dy=0.06)

    # Miss arrow down to SSD and back to cache
    ax.annotate("", xy=(6.45, 1.10), xytext=(6.25, 1.75),
                arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.25", color="#8B4513", lw=1.0))
    ax.text(5.85, 1.40, "misses", fontsize=6.8, color="#8B4513")
    ax.annotate("", xy=(8.65, 1.75), xytext=(8.65, 1.10),
                arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.25", color="#8B4513", lw=1.0))
    ax.text(8.75, 1.40, "32 KB\nO_DIRECT", fontsize=6.6, color="#8B4513", va="center")

    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_architecture.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig_throughput_ssd():
    # Load DeepSeek-V2-Lite JSONs
    ds_51_ll = load_json("results/model2/v2_5100_llama_mmap.json")
    ds_51_sw = load_json("results/model2/v2_5100_swapmoe_stream.json")
    ds_51_k6 = load_json("results/model2/v2_5100_np_k60.json")
    ds_51_k5 = load_json("results/model2/v2_5100_np_k50.json")

    ds_41_ll = load_json("results/model2/v2_4100_llama_mmap.json")
    ds_41_sw = load_json("results/model2/v2_4100_swapmoe_stream.json")
    ds_41_k6 = load_json("results/model2/v2_4100_np_k60.json")
    ds_41_k5 = load_json("results/model2/v2_4100_np_k50.json")

    # Load Qwen3-30B JSONs (10.1 GB pooled n=10, 8.1 GB n=5)
    q10_ll = pool_two_rounds("results/baselines/10100_llama_mmap.json", "results/baselines/10100_llama_mmap_r2.json")
    q10_sw = pool_two_rounds("results/baselines/10100_swapmoe_stream.json", "results/baselines/10100_swapmoe_stream_r2.json")
    q10_v5 = pool_two_rounds("results/baselines/10100_np_v05.json", "results/baselines/10100_np_v05_r2.json")
    q10_g3 = load_json("results/baselines/10100_np_g3.json")

    q8_ll = load_json("results/baselines/8100_llama_mmap.json")
    q8_sw = load_json("results/baselines/8100_swapmoe_keep12.json")  # best Swap-MoE at 8.1 GB
    q8_sw_st = load_json("results/baselines/8100_swapmoe_stream.json")
    q8_v5 = load_json("results/baselines/8100_np_v05.json")
    q8_g3 = load_json("results/baselines/8100_np_g3.json")

    fig, axes = plt.subplots(2, 2, figsize=(7.3, 4.9), gridspec_kw={"hspace": 0.38, "wspace": 0.24})

    # --- Panel A (Top-Left): DeepSeek-V2-Lite Decode Throughput ---
    ax = axes[0, 0]
    x = np.arange(2)
    w = 0.19
    ds_series = [
        ("llama.cpp mmap", [ds_51_ll["decode_tps_mean"], ds_41_ll["decode_tps_mean"]],
         [ds_51_ll["decode_tps_std"], ds_41_ll["decode_tps_std"]], C_LLAMA),
        ("Swap-MoE stream", [ds_51_sw["decode_tps_mean"], ds_41_sw["decode_tps_mean"]],
         [ds_51_sw["decode_tps_std"], ds_41_sw["decode_tps_std"]], C_SWAP),
        ("NeuronPager k=0.60", [ds_51_k6["decode_tps_mean"], ds_41_k6["decode_tps_mean"]],
         [ds_51_k6["decode_tps_std"], ds_41_k6["decode_tps_std"]], C_NP_V5),
        ("NeuronPager k=0.50", [ds_51_k5["decode_tps_mean"], ds_41_k5["decode_tps_mean"]],
         [ds_51_k5["decode_tps_std"], ds_41_k5["decode_tps_std"]], C_NP_ALT),
    ]
    for i, (lbl, vals, errs, col) in enumerate(ds_series):
        bars = ax.bar(x + (i - 1.5) * w, vals, w, yerr=errs, capsize=2.5, label=lbl, color=col, edgecolor="#222", lw=0.5)
        for b, v, e in zip(bars, vals, errs):
            ax.text(b.get_x() + b.get_width() / 2, v + e + 0.18, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["5.1 GB (57%)", "4.1 GB (46%)"])
    ax.set_ylabel("Decode Throughput (tok/s)")
    ax.set_ylim(0, 11.8)
    ax.set_title("(a) DeepSeek-V2-Lite (15.7B, I_moe=1408)")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.85, loc="upper right", ncol=2, fontsize=6.6, columnspacing=0.8)
    ax.grid(axis="y", ls=":", alpha=0.5)

    # --- Panel B (Top-Right): Qwen3-30B-A3B Decode Throughput ---
    ax = axes[0, 1]
    qw_series = [
        ("llama.cpp mmap", [q10_ll["tps_mean"], q8_ll["decode_tps_mean"]],
         [q10_ll["tps_std"], q8_ll["decode_tps_std"]], C_LLAMA),
        ("Swap-MoE (best)", [q10_sw["tps_mean"], q8_sw["decode_tps_mean"]],
         [q10_sw["tps_std"], q8_sw["decode_tps_std"]], C_SWAP),
        ("NeuronPager v0.5", [q10_v5["tps_mean"], q8_v5["decode_tps_mean"]],
         [q10_v5["tps_std"], q8_v5["decode_tps_std"]], C_NP_V5),
        ("NeuronPager G3 (Q2)", [q10_g3["decode_tps_mean"], q8_g3["decode_tps_mean"]],
         [q10_g3["decode_tps_std"], q8_g3["decode_tps_std"]], C_NP_G3),
    ]
    for i, (lbl, vals, errs, col) in enumerate(qw_series):
        bars = ax.bar(x + (i - 1.5) * w, vals, w, yerr=errs, capsize=2.5, label=lbl, color=col, edgecolor="#222", lw=0.5)
        for b, v, e in zip(bars, vals, errs):
            ax.text(b.get_x() + b.get_width() / 2, v + e + 0.22, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["10.1 GB (57%, n=10*)", "8.1 GB (46%, n=5)"])
    ax.set_ylabel("Decode Throughput (tok/s)")
    ax.set_ylim(0, 14.8)
    ax.set_title("(b) Qwen3-30B-A3B (30.5B, I_moe=768)")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.85, loc="upper right", ncol=2, fontsize=6.6, columnspacing=0.8)
    ax.grid(axis="y", ls=":", alpha=0.5)

    # --- Panel C (Bottom-Left): DeepSeek-V2-Lite SSD Read Volume ---
    ax = axes[1, 0]
    ds_ssd = [
        ("llama.cpp mmap", [ds_51_ll["ssd_mb_per_tok_mean"], ds_41_ll["ssd_mb_per_tok_mean"]],
         [ds_51_ll["ssd_mb_per_tok_std"], ds_41_ll["ssd_mb_per_tok_std"]], C_LLAMA),
        ("Swap-MoE stream", [ds_51_sw["ssd_mb_per_tok_mean"], ds_41_sw["ssd_mb_per_tok_mean"]],
         [ds_51_sw["ssd_mb_per_tok_std"], ds_41_sw["ssd_mb_per_tok_std"]], C_SWAP),
        ("NeuronPager k=0.60", [ds_51_k6["ssd_mb_per_tok_mean"], ds_41_k6["ssd_mb_per_tok_mean"]],
         [ds_51_k6["ssd_mb_per_tok_std"], ds_41_k6["ssd_mb_per_tok_std"]], C_NP_V5),
        ("NeuronPager k=0.50", [ds_51_k5["ssd_mb_per_tok_mean"], ds_41_k5["ssd_mb_per_tok_mean"]],
         [ds_51_k5["ssd_mb_per_tok_std"], ds_41_k5["ssd_mb_per_tok_std"]], C_NP_ALT),
    ]
    for i, (lbl, vals, errs, col) in enumerate(ds_ssd):
        bars = ax.bar(x + (i - 1.5) * w, vals, w, yerr=errs, capsize=2.5, color=col, edgecolor="#222", lw=0.5)
        for b, v, e in zip(bars, vals, errs):
            ax.text(b.get_x() + b.get_width() / 2, v + e + 12, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["5.1 GB (57%)", "4.1 GB (46%)"])
    ax.set_ylabel("SSD Read Volume (MB/tok)")
    ax.set_ylim(0, 620)
    ax.set_title("(c) DeepSeek-V2-Lite SSD Traffic")
    ax.grid(axis="y", ls=":", alpha=0.5)

    # --- Panel D (Bottom-Right): Qwen3-30B-A3B SSD Read Volume ---
    ax = axes[1, 1]
    qw_ssd = [
        ("llama.cpp mmap", [q10_ll["ssd_mean"], q8_ll["ssd_mb_per_tok_mean"]],
         [q10_ll["ssd_std"], q8_ll["ssd_mb_per_tok_std"]], C_LLAMA),
        ("Swap-MoE (best)", [q10_sw["ssd_mean"], q8_sw["ssd_mb_per_tok_mean"]],
         [q10_sw["ssd_std"], q8_sw["ssd_mb_per_tok_std"]], C_SWAP),
        ("NeuronPager v0.5", [q10_v5["ssd_mean"], q8_v5["ssd_mb_per_tok_mean"]],
         [q10_v5["ssd_std"], q8_v5["ssd_mb_per_tok_std"]], C_NP_V5),
        ("NeuronPager G3 (Q2)", [q10_g3["ssd_mb_per_tok_mean"], q8_g3["ssd_mb_per_tok_mean"]],
         [q10_g3["ssd_mb_per_tok_std"], q8_g3["ssd_mb_per_tok_std"]], C_NP_G3),
    ]
    for i, (lbl, vals, errs, col) in enumerate(qw_ssd):
        bars = ax.bar(x + (i - 1.5) * w, vals, w, yerr=errs, capsize=2.5, color=col, edgecolor="#222", lw=0.5)
        for b, v, e in zip(bars, vals, errs):
            ax.text(b.get_x() + b.get_width() / 2, v + e + 10, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["10.1 GB (57%)", "8.1 GB (46%)"])
    ax.set_ylabel("SSD Read Volume (MB/tok)")
    ax.set_ylim(0, 420)
    ax.set_title("(d) Qwen3-30B-A3B SSD Traffic")
    ax.grid(axis="y", ls=":", alpha=0.5)

    fig.savefig(OUT / "fig_throughput_ssd.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig_quality():
    ppl = load_json("results/model2/ppl_sweep.json")
    paired = load_json("results/evals/paired_summary.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.3, 2.85), gridspec_kw={"wspace": 0.28})

    # Panel A: DeepSeek-V2-Lite WikiText-2 PPL vs keep ratio k
    ks = [0.40, 0.50, 0.60, 1.00]
    ppls_fh = [
        ppl["np_k040_fh050"]["ppl"],
        ppl["np_k050_fh050"]["ppl"],
        ppl["np_k060_fh050"]["ppl"],
        ppl["np_k100_whole"]["ppl"],
    ]
    ref_ppl = ppl["llama_cpp_q4_0"]["ppl"]

    ax1.axhline(ref_ppl, color=C_LLAMA, ls="--", lw=1.2, label=f"llama.cpp Q4_0 ({ref_ppl:.3f})")
    ax1.plot(ks, ppls_fh, marker="o", color=C_NP_V5, lw=1.6, markersize=5.5, label="NeuronPager (FH=0.50)")
    ax1.scatter([0.50], [ppl["np_k050_fh000"]["ppl"]], marker="s", color=C_SWAP, s=36, zorder=5,
                label=f"k=0.50, FH=0 ({ppl['np_k050_fh000']['ppl']:.2f})")
    for k_val, p_val in zip(ks, ppls_fh):
        dy = 0.055 if k_val != 0.60 else -0.11
        ax1.text(k_val, p_val + dy, f"{p_val:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax1.set_xlabel("Sub-Expert Keep Ratio (k)")
    ax1.set_ylabel("WikiText-2 Perplexity (lower is better)")
    ax1.set_xticks(ks)
    ax1.set_xlim(0.35, 1.07)
    ax1.set_ylim(9.60, 10.78)
    ax1.set_title("(a) DeepSeek-V2-Lite PPL Sweep (4×256)")
    ax1.legend(frameon=False, loc="upper right", fontsize=7.2)
    ax1.grid(axis="y", ls=":", alpha=0.5)

    # Panel B: Qwen3-30B-A3B MMLU (228q) & GSM8K (100q)
    keys = ["llama_q4", "np_v5_10g", "np_v5_8g", "np_g3_8g"]
    labels = ["llama.cpp\nQ4_0", "NP v0.5\n(10 GB)", "NP v0.5\n(8 GB)", "NP G3\n(8 GB)"]
    mmlu_map = {e["key"]: e for e in paired["mmlu"]}
    gsm_map = {e["key"]: e for e in paired["gsm8k"]}

    m_acc = [mmlu_map[k]["accuracy"] * 100 for k in keys]
    m_lo = [(mmlu_map[k]["accuracy"] - mmlu_map[k]["ci95_low"]) * 100 for k in keys]
    m_hi = [(mmlu_map[k]["ci95_high"] - mmlu_map[k]["accuracy"]) * 100 for k in keys]

    g_acc = [gsm_map[k]["accuracy"] * 100 for k in keys]
    g_lo = [(gsm_map[k]["accuracy"] - gsm_map[k]["ci95_low"]) * 100 for k in keys]
    g_hi = [(gsm_map[k]["ci95_high"] - gsm_map[k]["accuracy"]) * 100 for k in keys]

    x = np.arange(len(keys))
    w = 0.34
    b1 = ax2.bar(x - w / 2, m_acc, w, yerr=[m_lo, m_hi], capsize=2.5, color=C_LLAMA, edgecolor="#222", lw=0.5, label="MMLU 0-shot (N=228)")
    b2 = ax2.bar(x + w / 2, g_acc, w, yerr=[g_lo, g_hi], capsize=2.5, color=C_NP_V5, edgecolor="#222", lw=0.5, label="GSM8K Greedy (N=100)")
    for b, v in zip(b1, m_acc):
        ax2.text(b.get_x() + b.get_width() / 2, v - 5.5, f"{v:.1f}%", ha="center", va="top", fontsize=6.6, color="white", fontweight="bold")
    for b, v in zip(b2, g_acc):
        ax2.text(b.get_x() + b.get_width() / 2, v - 5.5, f"{v:.0f}%", ha="center", va="top", fontsize=6.6, color="white", fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Accuracy (%) with 95% Wilson CI")
    ax2.set_ylim(55, 104)
    ax2.set_title("(b) Qwen3-30B-A3B Downstream Quality")
    ax2.legend(frameon=False, loc="lower right", fontsize=7.2)
    ax2.grid(axis="y", ls=":", alpha=0.5)

    fig.savefig(OUT / "fig_quality.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig_architecture()
    make_fig_throughput_ssd()
    make_fig_quality()
    print("Generated figures in", OUT)
