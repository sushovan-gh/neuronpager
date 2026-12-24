# NeuronPager Downstream Quality Evaluation (MMLU & GSM8K)

## Overview

Prior benchmarks (see `RESULTS_V5.md` and `RESULTS_V6.md`) measured NeuronPager quality via WikiText-2 perplexity (+1.18% to +2.06% PPL at `k=0.50`). This evaluation tests whether sub-expert neuron-block pruning and 2-bit gate selection preserve downstream task accuracy on **Qwen3-30B-A3B-Instruct-2507 (Q4_0)** across two standard benchmarks:

1. **MMLU (0-shot):** Knowledge and reasoning across all 57 subjects.
2. **GSM8K (greedy instruct):** Multi-step grade-school mathematical reasoning with free-form generation.

## Evaluation Protocol & Subsets

All configurations use identical prompts, identical tokenization (Qwen3 tokenizer), and identical fixed random subsets (seed `0`).

- **MMLU (0-shot):** 228 questions stratified across all 57 subjects (4 questions per subject, random seed `0`; `data/mmlu_strat228_seed0.json`). Scored by next-token log-probability over `[" A", " B", " C", " D"]` (`token_ids = [362, 425, 356, 422]`). The unpruned sanity check (`k=1.00`) is evaluated on the first 57 questions (1 per subject).
- **GSM8K (greedy instruct):** 100 test questions (random seed `0`; `data/gsm8k_100_seed0.json`), Qwen3 instruct chat template (non-thinking mode), greedy decoding (`temperature = 0`), `max_new_tokens = 320`, exact numeric match on `#### <answer>` (with `\boxed{}` and final-number fallbacks). The unpruned sanity check (`k=1.00`) is evaluated on the first 25 questions.
- **Reference baseline:** `llama.cpp` (`llama-server`, `b13639`) running full unpruned `Qwen_Qwen3-30B-A3B-Instruct-2507-Q4_0.gguf` with `mmap` (`--no-repack`).
- **Statistics:** Single-configuration 95% confidence intervals use the Wilson score interval. Paired differences (`Δ = acc_cfg - acc_llama`) are computed over the exact overlapping question indices (`N`), with 95% paired Wald CIs and two-sided exact McNemar p-values. (When discordant pairs `b = c = 0`, the paired Wald interval degenerates to `[0.00, 0.00]`; exact McNemar `p = 1.000`.)

---

## MMLU Results (0-shot, stratified 228q / 57q sanity, seed 0)

| Configuration | Settings | N | Correct | Accuracy (95% Wilson CI) | Paired Δ vs llama.cpp (95% CI, McNemar p) | Discordant (+ / -) | Correctness Agree | Exact Pred Agree |
|---|---|---:|---:|---|---|---|---|---|
| `llama.cpp` Q4_0 (reference) | Full Q4_0 (no pruning) | 228 | 173 | **75.88%** [69.92%, 80.97%] | reference | — | 100.00% | 100.00% |
| NeuronPager `k=1.00` (sanity) | Q4 gate, `k=1.00`, cache 5000 MB | 57 | 41 | **71.93%** [59.17%, 81.92%] | +3.51 pp [-1.27, +8.29] (p=0.500)* | +2 / -0 | 96.49% | 94.74% |
| NeuronPager v0.5 10 GB (best) | Q4 gate, `k=0.50`, `FH_MAX=0.50`, cache 2400 MB | 228 | 173 | **75.88%** [69.92%, 80.97%] | **+0.00 pp** [-2.72, +2.72] (p=1.000) | +5 / -5 | 95.61% | 94.74% |
| NeuronPager v0.5 8 GB | Q4 gate, `k=0.50`, `FH=unlim`, cache 450 MB | 228 | 170 | **74.56%** [68.53%, 79.78%] | **-1.32 pp** [-4.86, +2.22] (p=0.629) | +7 / -10 | 92.54% | 91.67% |
| NeuronPager G3 8 GB (2-bit gate) | `Q2_1_G64` selector + SSD Q4_0 gate, `k=0.50`, `FH_MAX=0.50`, cache 2600 MB | 228 | 174 | **76.32%** [70.39%, 81.37%] | **+0.44 pp** [-2.66, +3.54] (p=1.000) | +7 / -6 | 94.30% | 92.11% |

*On the exact same first 57 questions, `llama.cpp` Q4_0 scored 39/57 = **68.42%**. The +2/0 difference (and 94.74% exact A/B/C/D choice agreement) reflects Q8_0 vs Q4_0 non-expert attention/embedding quantization rather than pruning.

---

## GSM8K Results (greedy instruct, 100q / 25q sanity, seed 0)

| Configuration | Settings | N | Correct | Accuracy (95% Wilson CI) | Paired Δ vs llama.cpp (95% CI, McNemar p) | Discordant (+ / -) | Correctness Agree |
|---|---|---:|---:|---|---|---|---|
| `llama.cpp` Q4_0 (reference) | Full Q4_0 (no pruning) | 100 | 95 | **95.00%** [88.82%, 97.85%] | reference | — | 100.00% |
| NeuronPager `k=1.00` (sanity) | Q4 gate, `k=1.00`, cache 5000 MB | 25 | 23 | **92.00%** [75.03%, 97.78%] | +0.00 pp [0.00, 0.00] (p=1.000)** | +0 / -0 | 100.00% |
| NeuronPager v0.5 10 GB (best) | Q4 gate, `k=0.50`, `FH_MAX=0.50`, cache 2400 MB | 100 | 95 | **95.00%** [88.82%, 97.85%] | **+0.00 pp** [0.00, 0.00] (p=1.000) | +0 / -0 | 100.00% |
| NeuronPager v0.5 8 GB | Q4 gate, `k=0.50`, `FH=unlim`, cache 450 MB | 100 | 95 | **95.00%** [88.82%, 97.85%] | **+0.00 pp** [-2.77, +2.77] (p=1.000) | +1 / -1 | 98.00% |
| NeuronPager G3 8 GB (2-bit gate) | `Q2_1_G64` selector + SSD Q4_0 gate, `k=0.50`, `FH_MAX=0.50`, cache 2600 MB | 100 | 94 | **94.00%** [87.52%, 97.22%] | **-1.00 pp** [-2.95, +0.95] (p=1.000) | +0 / -1 | 99.00% |

**On the exact same first 25 questions, `llama.cpp` Q4_0 also scored 23/25 = **92.00%** (0 discordant pairs).

---

## Analysis & Honest Verdict

1. **No statistically significant downstream degradation in any configuration.** Across all three pruned NeuronPager operating points (v0.5 10 GB, v0.5 8 GB, and G3 8 GB), every paired difference vs. full `llama.cpp` Q4_0 is within `[-1.32 pp, +0.44 pp]` on MMLU and `[-1.00 pp, 0.00 pp]` on GSM8K, with exact McNemar `p >= 0.629` everywhere.
2. **NeuronPager v0.5 10 GB (`k=0.50`, `FH_MAX=0.50`, 2400 MB cache) matches full `llama.cpp` Q4_0 point-for-point on both benchmarks:** 173/228 (**75.88%**, +0.00 pp, 94.74% exact A/B/C/D choice agreement) on MMLU and 95/100 (**95.00%**, +0.00 pp, 100.0% per-question correctness agreement with 0 discordant pairs) on GSM8K. This confirms that the +1.18% WikiText-2 PPL delta observed in `RESULTS_V5.md` does not translate into measurable accuracy loss on knowledge or multi-step math tasks.
3. **Both 8 GB configurations also hold up well on downstream accuracy:**
   - **v0.5 8 GB** (450 MB cache) is -1.32 pp on MMLU (74.56%, p=0.629) and +0.00 pp on GSM8K (95.00%, 98% agreement).
   - **G3 8 GB** (2-bit `Q2_1_G64` RAM selector + full Q4_0 gate on SSD, 2600 MB cache) is +0.44 pp on MMLU (76.32%, p=1.000) and -1.00 pp on GSM8K (94.00%, 99% agreement, p=1.000). While G3 missed the v0.6 speed target (1.18x vs 1.5x at 8 GB, see `RESULTS_V6.md`), its downstream task quality is intact.
4. **Honest limitations:**
   - These evaluations used fixed subsets (228 stratified MMLU questions and 100 GSM8K questions, seed 0) to fit within CPU-only compute time (~9 hours total wall time across all 10 runs). Paired 95% CIs are roughly ±2.7–4.9 pp, so small true accuracy differences of ~1–2 pp cannot be statistically ruled out at this sample size.
   - GSM8K ran in non-thinking instruct mode (`max_new_tokens = 320`); long-horizon reasoning chains (e.g., 4k+ token thinking traces or hard competition math) were not tested here.

## Reproduction

```bash
# MMLU (0-shot, 228q stratified seed 0)
python benchmarks/eval_mmlu.py --engine llama --name llama_q4 --limit 228
NP_Q8_ATTN=1 NP_FREE_HITS=1 NP_FREE_HITS_MAX=0.50 OMP_NUM_THREADS=8 \
  python benchmarks/eval_mmlu.py --engine neuronpager --name np_v5_10g --limit 228 --keep 0.50 --cache-mb 2400

# GSM8K (greedy instruct, 100q seed 0)
python benchmarks/eval_gsm8k.py --engine llama --name llama_q4 --limit 100
NP_Q8_ATTN=1 NP_FREE_HITS=1 NP_FREE_HITS_MAX=0.50 OMP_NUM_THREADS=8 \
  python benchmarks/eval_gsm8k.py --engine neuronpager --name np_v5_10g --limit 100 --keep 0.50 --cache-mb 2400

# Paired analysis and summary JSON
python benchmarks/analyze_evals.py
```

Raw per-question outputs (`.jsonl`), summaries (`*_summary.json`), and paired statistics (`paired_summary.json`) are stored in `results/evals/`.
