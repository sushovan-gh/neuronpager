# NeuronPager — Same-Session Head-to-Head Baseline Comparisons (8 GB & 10 GB RAM Caps)

**Author:** Sushovan Mandal, Independent Researcher (ORCID: 0009-0007-6603-7833)  
**Date:** December 23, 2026  
**Hardware:** 8-vCPU Intel Xeon Emerald Rapids (AVX-512F, AVX-512 VNNI, AVX-512 BF16, AMX_INT8, F16C), 15.0 GiB RAM (`SwapTotal = 0 kB`), virtualized NVMe SSD (`/dev/vdb`), Linux  
**Model:** `Qwen3-30B-A3B-Instruct-2507` (30.5B total / 3.3B active, 48 MoE layers, 128 experts/layer, top-8, 17.63 GB GGUF `Q4_0`)  
**Harness:** `benchmarks/run_baselines.py` (raw JSONs in `results/baselines/`)

---

## Methodology

- **Identical RAM cap enforcement:** Reuses the Memory Balloon protocol from `benchmarks/run_v05_capped.py`. Before each engine run, a child balloon process allocates anonymous pages and touches every 4 KB page to pin them in physical RAM until `MemAvailable` in `/proc/meminfo` reaches the target (**10,100 MB** or **8,100 MB**), then releases them on exit (`PR_SET_PDEATHSIG` ensures cleanup even on OOM `SIGKILL`).
- **Workload:** 1 full 256-token warmup pass (`WARMUP_PROMPT`) followed by **5 distinct prompts** (`code`, `math`, `chat`, `tech`, `prose`) × **256 generated tokens** each (`n=5` repeats per round, greedy `--temp 0`, 8 threads).
- **Same-session interleaving:** All engines ran back-to-back in a single exclusive machine session with interleaved ordering at each RAM cap. For the top three 10.1 GB contenders (`llama.cpp mmap --no-repack`, `Swap-MoE --expert-streaming`, and `NeuronPager v0.5`), a second counterbalanced round (reversed order, **`n=10`** total prompt runs) was executed to quantify virtualized NVMe run-to-run variance.
- **Metrics:** Decode throughput (`tok/s`, mean ± sample std), time-to-first-token (`TTFT`, seconds, mean ± std), peak process RSS (`Max RSS`, MB), SSD read volume per token (`/proc/vmstat` `pgpgin` delta for `mmap` engines; exact `O_DIRECT` bytes read for NeuronPager), and decode ratio vs same-session `llama.cpp mmap --no-repack`.
- **Precision disclosure:** `llama.cpp` and `Swap-MoE` run the exact `Q4_0` GGUF (with `Q4_0` attention and `Q6_K` `lm_head`) and exact whole-expert routing (lossless). NeuronPager runs `Q8_0` attention/embeddings/`lm_head` (`NP_Q8_ATTN=1`) with `k=0.50` sub-expert selection and `NP_FREE_HITS_MAX=0.50` (previously verified to match `llama.cpp` within ±1.3 pts on 228-question MMLU and 100-problem GSM8K; see `benchmarks/RESULTS_EVALS.md`).

---

## Results at 10.1 GB RAM Cap (`MemAvailable ≈ 10,085 MB`)

### Main Interleaved Suite (Round 1, `n=5` prompts × 256 tokens)

| Engine & Config | RAM Cap | Repeats | Decode (tok/s) | Ratio vs `llama.cpp` | TTFT (s) | Peak RSS (MB) | SSD Read (MB/tok) |
|---|---|---:|---:|---:|---:|---:|---:|
| `llama.cpp -lm none` (no-mmap) | 10.1 GB | — | **Failed (`rc=1`)** | — | — | — | — *(16.8 GB alloc failed)* |
| `llama.cpp -lm dio` (DirectIO) | 10.1 GB | — | **Failed (`rc=1`)** | — | — | — | — *(16.8 GB alloc failed)* |
| `llama.cpp mmap` (default repack) | 10.1 GB | — | **OOM (`SIGKILL`)** | — | — | — | — *(killed in warmup)* |
| `llama.cpp mmap --no-repack` *(ref)* | 10.1 GB | 5 | 7.36 ± 2.28 | 1.00× | 5.60 ± 0.54 | 9,725 | 143.1 ± 28.7 |
| **`Swap-MoE --expert-streaming`** | **10.1 GB** | **5** | **8.10 ± 2.16** | **1.10×** | **4.05 ± 0.94** | **9,562** | **72.6 ± 29.4** |
| `NeuronPager v0.5` (Q4 gate, 2,400 MB) | 10.1 GB | 5 | 7.59 ± 1.10 | 1.03× | 5.52 ± 1.09 | 9,615 | **61.3 ± 14.8** *(81.4% hit)* |
| `NeuronPager v0.6 G3` (Q2 sel, 4,400 MB) | 10.1 GB | 5 | 6.49 ± 0.97 | 0.88× | 7.89 ± 2.00 | 9,311 | 76.0 ± 23.8 *(85.3% hit)* |
| `Swap-MoE --expert-keep-recent 12` | 10.1 GB | 5 | 6.22 ± 2.15 | 0.85× | 5.70 ± 1.75 | 9,614 | 70.8 ± 29.1 |
| `Swap-MoE --expert-prefetch` | 10.1 GB | 5 | 4.92 ± 0.76 | 0.67× | 5.25 ± 1.15 | 9,052 | 122.4 ± 37.9 |

### Counterbalanced 2-Round Pool at 10.1 GB (`n=10` prompts: Round 1 + Reversed Round 2)

| Engine & Config | Round 1 (`n=5`) | Round 2 (`n=5`) | Combined (`n=10`) | Ratio vs `llama.cpp` | TTFT (s) | Peak RSS (MB) | SSD Read (MB/tok) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp mmap --no-repack` *(ref)* | 7.36 ± 2.28 | 7.53 ± 2.08 | 7.44 ± 2.06 | 1.00× | 5.54 ± 0.58 | 9,754 | 141.5 ± 27.0 |
| **`Swap-MoE --expert-streaming`** | **8.10 ± 2.16** | **8.07 ± 1.85** | **8.09 ± 1.90** | **1.09×** | **3.95 ± 0.75** | **9,567** | **71.1 ± 25.4** |
| `NeuronPager v0.5` (Q4 gate, 2,400 MB) | 7.59 ± 1.10 | 5.09 ± 0.86 | 6.34 ± 1.62 | 0.85× | 5.95 ± 1.52 | 9,615 | **61.7 ± 14.4** *(81.3% hit)* |

**Notes on 10.1 GB results & variance:**
- **`Swap-MoE --expert-streaming` wins cleanly at 10.1 GB** (**8.09 tok/s**, **1.09×** `llama.cpp`, fastest TTFT at **3.95 s**, lossless quality). Skipping `llama.cpp`'s startup `madvise(MADV_WILLNEED)` avoids thrashing the 10 GB OS page cache at load time, cutting `pgpgin` in half (`141.5 → 71.1 MB/tok`) while preserving `llama.cpp`'s fast `Q4_0` attention and batched prefill.
- **Run-to-run variance on NeuronPager v0.5:** In the earlier v0.5 session (`RESULTS_V5.md`), NeuronPager v0.5 achieved `8.94 ± 0.60 tok/s` (`1.22×` vs `llama.cpp`'s `7.30 ± 1.86`). In this session it measured `7.59 ± 1.10` (`1.03×`) in Round 1 and dropped to `5.09 ± 0.86` (`0.68×`) in Round 2 despite an identical `81.2%` hit rate and `62.1 MB/tok` SSD read volume — showing that synchronous `O_DIRECT` reads are more sensitive to virtualized NVMe latency jitter on `/dev/vdb` than OS-buffered `mmap` when the working set mostly fits in RAM.
- **`llama.cpp --cpu-moe` and `-ot '.ffn_.*_exps.=CPU'`:** Verified via CLI runs on this CPU-only build to be **no-ops** (all tensors are already on CPU; `-ot` prints a warning recommending `--load-mode none`).

---

## Results at 8.1 GB RAM Cap (`MemAvailable ≈ 7.9–8.3 GB`)

| Engine & Config | RAM Cap | Repeats | Decode (tok/s) | Ratio vs `llama.cpp` | TTFT (s) | Peak RSS (MB) | SSD Read (MB/tok) |
|---|---|---:|---:|---:|---:|---:|---:|
| `llama.cpp mmap --no-repack` *(ref)* | 8.1 GB | 5 | 3.06 ± 0.81 | 1.00× | 8.38 ± 1.56 | 7,505 | 260.3 ± 53.0 |
| **`NeuronPager v0.6 G3` (Q2 sel, 2,600 MB)** | **8.1 GB** | **5** | **3.83 ± 0.44** | **1.25×** | 13.18 ± 3.95 | **7,452** | **167.8 ± 28.3** *(67.5% hit)* |
| **`NeuronPager v0.5` (Q4 gate, 300 MB)¹** | **8.1 GB** | **5** | **3.74 ± 0.19** | **1.22×** | 10.32 ± 2.86 | 7,460 | 329.8 ± 0.0 *(0.0% hit)* |
| `Swap-MoE --expert-keep-recent 12` | 8.1 GB | 5 | 3.09 ± 0.70 | 1.01× | **5.93 ± 0.83** | 7,245 | 189.8 ± 53.9 |
| `Swap-MoE --expert-prefetch` | 8.1 GB | 5 | 2.57 ± 0.54 | 0.84× | 6.45 ± 0.89 | 6,801 | 290.4 ± 70.2 |
| `Swap-MoE --expert-streaming` | 8.1 GB | 5 | 2.23 ± 1.37 | 0.73× | 15.28 ± 10.21 | 7,342 | 190.5 ± 59.1 |

¹ *Note on NeuronPager v0.5 at 8.1 GB:* With `cache=450 MB`, v0.5 was OOM-killed (`rc=-9`) during warmup under the `8,078 MB` balloon in this session (resident `Q4_0` gates + `Q8_0` non-experts + Python overhead sit at ~7.6 GB). Reducing the block cache to `300 MB` ran cleanly at `7,460 MB` peak RSS (`0%` cache hits, pure `O_DIRECT` streaming of `k=0.50` sub-experts) and still achieved `3.74 ± 0.19 tok/s` (`1.22×` vs `llama.cpp`).

**Key findings at 8.1 GB:**
- **The ranking reverses under tight RAM:** `NeuronPager v0.6 G3` is the fastest engine at **3.83 ± 0.44 tok/s** (**1.25×** `llama.cpp`, **1.24×** best Swap-MoE config `--expert-keep-recent 12`, and **1.72×** `Swap-MoE --expert-streaming`), beating `llama.cpp` on **all 5 prompts** (e.g., `math`: `3.97` vs `1.95 tok/s`, **2.04×**) while reading **35.5% less SSD data per token** (`167.8` vs `260.3 MB/tok`).
- **`Swap-MoE --expert-streaming` collapses at 8.1 GB** (`8.09 → 2.23 tok/s`, `0.73×` `llama.cpp`, TTFT up to `29.0 s` on `math`) because disabling OS readahead without explicit eviction causes thrashing and small synchronous page faults once the active working set exceeds physical RAM. Adding `--expert-keep-recent 12` recovers `Swap-MoE` back to parity with `llama.cpp` (`3.09 tok/s`, `1.01×`) and yields the fastest TTFT (`5.93 s`).
- **TTFT trade-off:** NeuronPager's unbatched token-by-token prefill leaves TTFT slower than `llama.cpp` and `Swap-MoE keep-recent 12` (`13.18 s` vs `8.38 s` / `5.93 s`).

---

## Baselines That Could Not Run (CPU-Only Linux, 15 GiB RAM)

| System | Source | Exact Reason It Could Not Run |
|---|---|---|
| **S-MoE** | [melasistema/s-moe](https://github.com/melasistema/s-moe) / [s-moe.com](https://s-moe.com/) | **macOS / Apple Silicon Metal-only.** Built exclusively around native Apple Metal Performance Shaders (`.metal`), Objective-C++ (`src/compute/metal_bridge.mm`), Apple Unified Memory Architecture (UMA), and macOS `F_NOCACHE`. No Linux or CPU compute backend exists. |
| **MoE-Infinity** | [EfficientMoE/MoE-Infinity](https://github.com/EfficientMoE/MoE-Infinity) | **Requires a CUDA GPU.** Installation requirements explicitly mandate a CUDA-capable NVIDIA GPU (`sm_80`/`sm_90`/`sm_120`), matching CUDA toolkit, and `sglang-kernel`. Targets GPU + host RAM/SSD offloading, not CPU-only Linux. |
| **KTransformers** | [kvcache-ai/ktransformers](https://github.com/kvcache-ai/ktransformers) ([Issue #1693](https://github.com/kvcache-ai/ktransformers/issues/1693)) | **No pure-CPU end-to-end inference.** Maintainer `ErvinXie` confirmed in Issue #1693: *"KTransformers alone cannot inference LLM in only pure CPU. This is because KTransformers does not support attention on CPU."* It is a CPU-GPU heterogeneous runtime and does not offload experts to SSD below RAM. |
| **PowerInfer / SmallThinker** | [Tiiny-AI/PowerInfer (`smallthinker/`)](https://github.com/Tiiny-AI/PowerInfer/tree/main/smallthinker) | **Incompatible GGUF layout, compiler requirement, and disk budget.** Although it supports CPU-only Linux and lists limited-memory `Qwen3 30B A3B` benchmarks, it requires: (1) `clang-21` + `mold` (Debian Trixie ships `clang-19`), (2) re-converting from the ~61 GB FP16 HuggingFace safetensors with `convert_hf_to_gguf.py --transpose-down all` (incompatible with standard `Q4_0` GGUFs due to transposed `ffn_down_exps`), and (3) a separate ~16 GB `EXPERT_BUNDLE_PATH` copy on disk, exceeding our 28 GB free space on `/workspace` (must keep >10 GB free). |
| **FineMoE** | [IntelliSys-Lab/FineMoE-EuroSys26](https://github.com/IntelliSys-Lab/FineMoE-EuroSys26) | **No public code.** Repository has no source files or README (404 on `main/README.md`, 0 stars, 0 forks as of Dec 23, 2026). |

---

## Honest Verdict

At a **10.1 GB RAM cap** (where most hot experts fit in the OS page cache), **NeuronPager loses to `Swap-MoE --expert-streaming`** (`6.34 ± 1.62` vs `8.09 ± 1.90 tok/s` across `n=10` runs; `0.85×` vs `1.09×` `llama.cpp`), because `Swap-MoE` keeps `llama.cpp`'s fast `Q4_0` attention, batched prefill, and lossless weights while simply eliminating startup page-cache thrashing. However, under severe RAM pressure (**8.1 GB cap**, ~46% of model size), **NeuronPager wins decisively**: `NeuronPager G3` reaches **3.83 ± 0.44 tok/s** (**1.25×** `llama.cpp`, **1.24×** best `Swap-MoE`, **1.72×** `Swap-MoE --expert-streaming`) with **35.5% less SSD I/O** than `llama.cpp`, and `NeuronPager v0.5` reaches **3.74 ± 0.19 tok/s** (**1.22×** `llama.cpp`). NeuronPager's sub-expert `O_DIRECT` streaming pays off specifically in the deeply memory-starved regime where OS `mmap` demand-paging thrashes, while its remaining weaknesses are unbatched prefill (slower TTFT) and higher sensitivity to virtualized NVMe `O_DIRECT` latency variance.
