# NeuronPager

[![PyPI version](https://img.shields.io/pypi/v/neuronpager.svg)](https://pypi.org/project/neuronpager/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](https://github.com/sushovan-gh/neuronpager/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25611680.svg)](https://doi.org/10.5281/zenodo.25611680)

**Sub-expert 32 KB SSD paging (`.npg`) and standalone C99/AVX-512 runtime for running Mixture-of-Experts (MoE) LLMs beyond physical RAM on consumer hardware.**

**Author:** Sushovan Mandal, Independent Researcher (ORCID: [0009-0007-6603-7833](https://orcid.org/0009-0007-6603-7833))  
**License:** Apache-2.0  
**Status:** Benchmark-grade research prototype (CPU-only Linux x86-64; AVX-512F + F16C recommended, AVX2/scalar fallbacks compile on other Linux CPUs)

---

## What It Is

When a Mixture-of-Experts (MoE) language model is larger than available RAM, standard offloading engines (`llama.cpp` `mmap`, `Swap-MoE`) page **entire routed experts** from SSD on every cache miss. Under tight RAM budgets (45–60% of model size), whole-expert demand paging causes OS page-cache thrashing and high SSD read traffic.

**NeuronPager** exploits intra-expert SwiGLU activation sparsity *at the storage layer* without retraining or fine-tuning:

1. **Gate-Split `.npg` Storage Format:** Each routed expert's gate projection (`W_gate`) is kept in RAM (either 4-bit `Q4_0` or a 2-bit `Q2_1_G64` selector in the G3 layout), while each neuron's paired up/down weights `(W_up[j], W_down[:, j])` are bundled contiguously into **32 KB (`32,768`-byte) `O_DIRECT`-aligned SSD blocks**.
2. **Runtime Sub-Expert Selection (`k`):** For each routed expert on every decode step, NeuronPager computes `SiLU(W_gate · x)` in RAM, scores each 32 KB block using per-neuron importance weights `alpha`, and fetches only the top-`k` fraction of blocks (e.g., `k=0.50` or `k=0.60`) from NVMe via parallel, ascending-offset `O_DIRECT` `pread` calls—bypassing the OS page cache completely.
3. **Bounded Hot-Block Cache + Capped FreeHits (`FH`):** A fixed-size Clock-LRU 32 KB block cache holds frequently used sub-expert blocks in RAM. When `NP_FREE_HITS=1` with `NP_FREE_HITS_MAX=0.50`, any non-top-`k` block that is *already resident in RAM cache* is included in the SwiGLU computation at zero extra SSD I/O (capped at `0.50 × k` extra blocks to bound compute and prevent tail-noise drift).
4. **2-Bit G3 Selector (`Q2_1_G64`):** Under very tight RAM caps where 4-bit resident gates crowd out the block cache, the G3 layout compresses the RAM selector to 2.50 bits/weight (`Q2_1_G64`, used *only* for ranking blocks) and stores full `Q4_0` `W_gate` alongside `W_up`/`W_down` inside each 32 KB SSD block so SwiGLU math stays exact `Q4_0`.

---

## Honest Benchmark Summary

All benchmarks were run on a CPU-only Linux machine (**8-vCPU Intel Xeon Emerald Rapids with AVX-512F/VNNI/F16C, 15.0 GiB RAM, `SwapTotal = 0 kB`, virtualized NVMe SSD `/dev/vdb`**). Physical RAM caps were enforced identically across all engines via a pinned-page memory balloon process with `balloon_alive` verification, 8 threads, greedy decoding (`--temp 0`), 1 warmup + 5 diverse prompts (`code`, `math`, `chat`, `tech`, `prose`) × 256 generated tokens.

### 1. `DeepSeek-V2-Lite-Chat` (15.7B total / 2.4B active, 8.91 GB `Q4_0`, 64 experts top-6, `I_moe=1408`)

Explicit `-c 512` across all engines; raw JSONs in `results/model2/` (full report: `benchmarks/RESULTS_MODEL2.md`).

| RAM Cap | Engine | Decode (tok/s) | vs `llama.cpp` | TTFT (s) | Peak RSS (MB) | SSD (MB/tok) | WikiText-2 PPL Δ |
|---|---|---:|---:|---:|---:|---:|---:|
| **5.1 GB** (~57%) | `llama.cpp mmap --no-repack` | 2.07 ± 0.13 | 1.00× | 5.07 ± 0.34 | 4,442 | 385.5 ± 41.4 | 0.00% *(9.827)* |
| **5.1 GB** (~57%) | `Swap-MoE --expert-streaming` | 2.12 ± 0.13 | 1.03× | **4.60 ± 0.38** | 4,513 | 356.6 ± 47.9 | 0.00% |
| **5.1 GB** (~57%) | **NeuronPager `k=0.60, FH=0.50` (850 MB cache)** | **7.37 ± 0.45** | **3.57×** | 5.24 ± 1.37 | **4,436** | 184.9 ± 18.0 | **−0.09%** *(9.819)* |
| **5.1 GB** (~57%) | NeuronPager `k=0.50, FH=0.50` (850 MB cache) | 6.61 ± 0.45 | 3.20× | 5.73 ± 1.53 | 4,436 | **147.9 ± 12.9** | +2.49% *(10.072)* |
| **4.1 GB** (~46%) | `llama.cpp mmap --no-repack` | 1.79 ± 0.07 | 1.00× | 5.18 ± 0.15 | 3,777 | 488.2 ± 35.4 | 0.00% |
| **4.1 GB** (~46%) | `Swap-MoE --expert-streaming` | 1.79 ± 0.09 | 1.00× | **4.82 ± 0.31** | 3,695 | 456.7 ± 44.6 | 0.00% |
| **4.1 GB** (~46%) | **NeuronPager `k=0.60, FH=0.50` (128 MB cache)** | **5.53 ± 0.37** | **3.09×** | 8.13 ± 2.23 | 3,610 | 295.8 ± 0.0 | **−0.09%** *(9.819)* |
| **4.1 GB** (~46%) | NeuronPager `k=0.50, FH=0.50` (128 MB cache) | 2.72 ± 1.07 | 1.52× | 9.02 ± 2.00 | **3,599** | **246.2 ± 0.0** | +2.49% *(10.072)* |

### 2. `Qwen3-30B-A3B-Instruct-2507` (30.5B total / 3.3B active, 17.63 GB `Q4_0`, 128 experts top-8, `I_moe=768`)

Same-session head-to-head baselines; raw JSONs in `results/baselines/` (full report: `benchmarks/RESULTS_BASELINES.md`).

| RAM Cap | Engine | Repeats | Decode (tok/s) | vs `llama.cpp` | TTFT (s) | Peak RSS (MB) | SSD (MB/tok) |
|---|---|---:|---:|---:|---:|---:|---:|
| **10.1 GB** (~57%) | `llama.cpp mmap --no-repack` | 10 | 7.44 ± 2.06 | 1.00× | 5.54 ± 0.58 | 9,754 | 141.5 ± 27.0 |
| **10.1 GB** (~57%) | **`Swap-MoE --expert-streaming`** | **10** | **8.09 ± 1.90** | **1.09×** | **3.95 ± 0.75** | **9,567** | 71.1 ± 25.4 |
| **10.1 GB** (~57%) | NeuronPager v0.5 (`k=0.50`, 2,400 MB cache) | 10 | 6.34 ± 1.62 | **0.85×** | 5.95 ± 1.52 | 9,615 | **61.7 ± 14.4** |
| **8.1 GB** (~46%) | `llama.cpp mmap --no-repack` | 5 | 3.06 ± 0.81 | 1.00× | 8.38 ± 1.56 | 7,505 | 260.3 ± 53.0 |
| **8.1 GB** (~46%) | **NeuronPager G3 (`Q2_1_G64`, `k=0.50`, 2,600 MB)** | **5** | **3.83 ± 0.44** | **1.25×** | 13.18 ± 3.95 | **7,452** | **167.8 ± 28.3** |
| **8.1 GB** (~46%) | NeuronPager v0.5 (`k=0.50`, 300 MB cache) | 5 | 3.74 ± 0.19 | 1.22× | 10.32 ± 2.86 | 7,460 | 329.8 ± 0.0 |
| **8.1 GB** (~46%) | `Swap-MoE --expert-keep-recent 12` | 5 | 3.09 ± 0.70 | 1.01× | **5.93 ± 0.83** | 7,245 | 189.8 ± 53.9 |
| **8.1 GB** (~46%) | `Swap-MoE --expert-streaming` | 5 | 2.23 ± 1.37 | 0.73× | 15.28 ± 10.21 | 7,342 | 190.5 ± 59.1 |

*Note: `llama.cpp` default `mmap` (with repack) OOM-killed (`SIGKILL`) at 10.1 GB; `-lm none` and `-lm dio` failed allocation (`rc=1`).*

### 3. Downstream Quality on `Qwen3-30B-A3B` (MMLU 228q & GSM8K 100q, Seed 0)

Full paired statistics in `benchmarks/RESULTS_EVALS.md` and `results/evals/paired_summary.json`.

| Configuration | MMLU 0-shot (N=228) | Paired Δ vs `llama.cpp` (McNemar p) | GSM8K Greedy (N=100) | Paired Δ vs `llama.cpp` (McNemar p) |
|---|---:|---|---:|---|
| `llama.cpp` Q4_0 (unpruned ref) | **75.88%** (173/228) | reference | **95.00%** (95/100) | reference |
| NeuronPager v0.5 10 GB (`k=0.50, FH=0.50`) | **75.88%** (173/228) | +0.00 pp (p=1.000) | **95.00%** (95/100) | +0.00 pp (p=1.000) |
| NeuronPager v0.5 8 GB (`k=0.50, FH=unlim`) | 74.56% (170/228) | −1.32 pp (p=0.629) | **95.00%** (95/100) | +0.00 pp (p=1.000) |
| NeuronPager G3 8 GB (`Q2_1_G64, k=0.50, FH=0.50`) | **76.32%** (174/228) | +0.44 pp (p=1.000) | 94.00% (94/100) | −1.00 pp (p=1.000) |

---

## Limitations & Negative Results

- **Not faster when the model fits or nearly fits in RAM:** At the 10.1 GB cap on Qwen3-30B-A3B, NeuronPager lost to `Swap-MoE --expert-streaming` (**0.85× vs 1.09×** `llama.cpp` over 10 counterbalanced runs). NeuronPager helps specifically in the deeply memory-starved regime where OS `mmap` thrashes—especially on wider-expert MoE architectures like DeepSeek-V2-Lite (`I_moe=1408`, **3.09×–3.57×**).
- **The ≥1.5× speedup target was not met on Qwen3-30B-A3B:** At 8.1 GB, the G3 2-bit selector reached **1.25×** (and 1.18× in the v0.6 two-repeat suite), because moving `Q4_0` `W_gate` onto SSD expands each expert from 55 to 86 blocks (+56.4%).
- **Direct 2-bit gate compute fails quality:** Using 2-bit `W_gate` (`Q2_1_G32`) directly in SwiGLU compute degraded WikiText-2 PPL by **+14.02%** even at `k=1.00`, motivating G3's separation of 2-bit selection from 4-bit SSD compute.
- **Slower TTFT:** NeuronPager currently prefills prompts one token at a time rather than batching active blocks across prompt tokens, making TTFT slower than `llama.cpp` and `Swap-MoE` (e.g., 8.13 s vs 4.82–5.18 s on DeepSeek at 4.1 GB; 13.18 s vs 5.93–8.38 s on Qwen3 at 8.1 GB).
- **Model-dependent `k` threshold:** DeepSeek-V2-Lite required `k=0.60` for lossless PPL (−0.09%), whereas `k=0.50` raised PPL by +2.49%.
- **Scope limits:** 100B+ MoE models were not tested due to disk space constraints; downstream evals used fixed seed-0 subsets (228 MMLU questions, 100 GSM8K questions); domain cache pre-warming did not improve decode speed (see `benchmarks/RESULTS_V5.md`).

---

## Installation & Build

Requirements: **Linux** (uses `O_DIRECT`, `pread`, and `posix_memalign`), a C99 compiler with OpenMP (`gcc` / `libgomp`), and Python 3.10+. For benchmark throughput, an **x86-64 CPU with AVX-512F + F16C** is recommended (AVX2 and scalar C fallbacks are built automatically when `-march=native` targets other Linux CPUs).

### From PyPI

```bash
pip install neuronpager
```

`pip install neuronpager` installs from source and compiles the three native shared libraries (`libneuronpager.so`, `libneuronpager_qwen3.so`, `libneuronpager_deepseek2.so`) with `-O3 -march=native -fopenmp` for your CPU. To also install the optional GGUF / PyTorch / Hugging Face conversion dependencies:

```bash
pip install "neuronpager[full]"
```

### From Source

```bash
git clone https://github.com/sushovan-gh/neuronpager.git
cd neuronpager
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[full]"
```

---

## Converting Models & Reproducing Benchmarks

```bash
# 1. Convert Qwen3-30B-A3B Q4_0 GGUF -> .npg + gates_q4.bin
python neuronpager/convert_gguf.py --gguf /path/to/Qwen3-30B-A3B-Q4_0.gguf --out /path/to/qwen3_npg
# Optional: build G3 2-bit selector + 3-matrix SSD blocks for tight RAM caps
python neuronpager/build_g3_npg.py

# 2. Convert DeepSeek-V2-Lite-Chat Q4_0 GGUF -> .npg + gates_q4.bin + non_expert_parity.bin
python neuronpager/convert_deepseek2_gguf.py --gguf /path/to/DeepSeek-V2-Lite-Chat-Q4_0.gguf --out /path/to/deepseek2_npg

# 3. Reproduce RAM-capped head-to-head benchmarks
python benchmarks/run_baselines.py          # Qwen3-30B at 10.1 GB and 8.1 GB caps
python benchmarks/run_model2_deepseek2.py   # DeepSeek-V2-Lite at 5.1 GB and 4.1 GB caps

# 4. Reproduce downstream quality evaluations (MMLU 228q & GSM8K 100q)
python benchmarks/eval_mmlu.py --engine neuronpager --name np_v5_10g --limit 228 --keep 0.50 --cache-mb 2400
python benchmarks/eval_gsm8k.py --engine neuronpager --name np_v5_10g --limit 100 --keep 0.50 --cache-mb 2400
python benchmarks/analyze_evals.py
```

---

## Repository Layout

- `csrc/` — Standalone C99/AVX-512/OpenMP runtime (`neuronpager_core.c`, `neuronpager_qwen3.c`, `neuronpager_deepseek2.c`).
- `neuronpager/` — Python package, `.npg` format spec (`format.py`), GGUF converters, 2-bit G3 builder, and calibration utilities.
- `benchmarks/` — Reproducible RAM-capped benchmark harnesses, MMLU/GSM8K evaluators, and detailed experiment reports (`RESULTS_*.md`).
- `results/` — Raw JSON/JSONL benchmark and evaluation artifacts.
- `paper/` — LaTeX source, figures, and compiled PDF of the technical report.

---

## Citation

**How to cite:** Mandal, S. (2026). *NeuronPager: Sub-Expert SSD Paging for Memory-Constrained Mixture-of-Experts LLM Inference* (v0.6.1). Zenodo. https://doi.org/10.5281/zenodo.25611680

See `CITATION.cff` or use BibTeX:

```bibtex
@software{mandal2026neuronpager,
  author  = {Mandal, Sushovan},
  title   = {NeuronPager: Sub-Expert SSD Paging for Memory-Constrained Mixture-of-Experts LLM Inference},
  year    = {2026},
  version = {0.6.1},
  doi     = {10.5281/zenodo.25611680},
  url     = {https://github.com/sushovan-gh/neuronpager}
}
```
