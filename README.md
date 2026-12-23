# SubExpert-SSD

**Gate-split, 32 KB neuron-bundled SSD format (`.smoe`) and streaming runtime for off-the-shelf SwiGLU Mixture-of-Experts (MoE) models.**

Author: Sushovan Mandal (Independent Researcher, ORCID: 0009-0007-6603-7833)

## Overview

Existing SSD-offloaded MoE inference engines treat each routed expert as an atomic I/O unit, reading 100% of every activated expert from flash on a cache miss. `SubExpert-SSD` exploits intra-expert SwiGLU activation sparsity *at the storage layer* without retraining:

1. **Gate-Split Layout (`.smoe`):** Quantized `W_gate` (Q4_0) and per-neuron importance weights `alpha = ||W_down||_2 * u_rms` (or static `||W_down||_2 * ||W_up||_2`) stay resident in RAM, while `(W_up[j], W_down[:, j])` are co-located per neuron and packed into 32 KB (`32,768`-byte) `O_DIRECT`-aligned SSD blocks (ordered via greedy co-activation clustering or static norm sorting).
2. **Online Block Selection & Parallel `O_DIRECT` Streaming:** For each token, a C99/OpenMP Q4_0 kernel scores all `(expert, 32 KB block)` pairs in RAM via `router_prob * ||g_block * alpha_block||_2`, selects the top-`k` blocks under a per-layer adaptive budget, and streams only those blocks from SSD via ascending-offset parallel `O_DIRECT` `pread` fused with Q4_0 SwiGLU accumulation.

## Verified End-to-End Results

All experiments ran on an 8-core Intel Xeon (AVX-512 + AMX, CPU-only), 15 GiB RAM (~12 GiB free, 0 swap), ~3.0 GB/s NVMe-grade SSD. Perplexity uses the standard `llama-perplexity` 2nd-half-of-context-window (`n_ctx / 2`) convention for apples-to-apples comparison; physical SSD reads are verified 1:1 via `/proc/self/io` `read_bytes`.

### 1. Natural Memory-Wall Test: `Qwen3-30B-A3B-Instruct-2507` (17.63 GB Q4_0 > 12 GiB Free RAM)
*(48 layers, 128 experts/layer, top-8, converted directly from Q4_0 GGUF; 10.31 GiB `experts.smoe` strictly on SSD via `O_DIRECT`, 0% OS page cache; 512-token WikiText-2 test PPL = 2×256 chunks)*

| Method | Keep | Decode (tok/s) | TTFT (ms) | Peak RSS (MB) | SSD (MB/tok) | `/proc/io` (MB/tok) | PPL (half-512) | ΔPPL vs Q4_0 Ref |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp (mmap, default --repack 1)` | 100% | **OOM** | **OOM** | >15,360 (SIGKILL) | — | — | — | — |
| `llama.cpp (mmap, --repack 0)` | 100% | 6.71 | 3,776.3 | 12,593 | mmap-paged | mmap-paged | 8.894 | — |
| `Whole-Expert O_DIRECT (100% ref)` | 100% | 1.53 | 34,603.5 | 8,419 | 660.0 | 696.1 | **8.924** | +0.00% |
| `SubExpert-SSD k=0.70` | 70% | 1.71 (1.12×) | 30,046.9 (1.15×) | 8,433 | 462.0 | 462.1 | **9.136** | **+2.38%** |
| `SubExpert-SSD k=0.50` | 50% | 2.03 (1.33×) | 24,606.6 (1.41×) | 8,433 | 330.0 | 330.0 | **9.021** | **+1.09%** |
| `SubExpert-SSD k=0.35` | 35% | **2.51 (1.64×)** | **19,418.2 (1.78×)** | **8,433** | **231.0 (2.86× less)** | **231.0** | **9.142** | **+2.44%** |

### 2. Calibration & Adaptive Budget Study: `allenai/OLMoE-1B-7B-0924` (Q4_0)
*(16 layers, 64 experts/layer, top-8; calibrated on 512 WikiText-2 train tokens, evaluated on 1,024 disjoint WikiText-2 test tokens = 4×256 chunks. Whole-Expert Q4_0 matches `llama.cpp` within 0.47% under the same `n_ctx/2` convention: **9.530** vs **9.485**; full-chunk PPL shown below.)*

| Method | Eff. Keep | Decode (tok/s) | TTFT (ms) | Peak RSS (MB) | SSD (MB/tok) | Full-Chunk PPL (1024 tok) | ΔPPL vs Q4_0 Ref |
|---|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp (mmap, Q4_0, in RAM)` | 100.0% | 62.83 | 335.3 | 7,503 | 0.0 | 9.485 *(half-window)* | — |
| `Whole-Expert O_DIRECT (100% ref)` | 100.0% | 3.97 | 15,118.8 | 2,509 | 296.0 | 13.392 *(9.530 half-window)* | +0.00% |
| `SubExpert-SSD v2 adaptive k=0.70` | 70.0% | 4.03 | 14,657.1 | 2,510 | 207.2 | 13.968 | +4.30% |
| `SubExpert-SSD v2 adaptive k=0.50` | 50.0% | 5.21 | 10,985.7 | 2,511 | 148.0 | 14.682 | +9.63% |
| `SubExpert-SSD v2 adaptive k=0.35` | 35.0% | 6.54 | 8,403.8 | 2,514 | 103.5 | 16.830 | +25.67% |
| `SubExpert-SSD v2 adaptive k=0.25` | 25.0% | 7.73 | 6,763.3 | 2,514 | 74.0 | 20.630 | +54.05% |

## Honest Findings & Next Steps
- **Numerics verified:** Under identical `n_ctx/2` perplexity evaluation, our `Whole-Expert O_DIRECT Q4_0` runtime matches `llama.cpp` within **0.47% on OLMoE** (9.530 vs 9.485) and **0.34% on Qwen3-30B-A3B** (8.924 vs 8.894).
- **Scale unlocks sparsity:** On the larger 30.5B fine-grained MoE (`Qwen3-30B-A3B`), `SubExpert-SSD` stays within **+1.09% to +2.44% PPL** all the way down to **35% keep (2.86× fewer SSD bytes/tok)**, whereas the smaller 6.9B OLMoE needs ~70% keep for +4.30% PPL.
- **Why `llama.cpp mmap --repack 0` is still faster (6.71 vs 2.51 tok/s) on Qwen3-30B:** `llama.cpp` uses 12.6 GiB of RAM as an OS page cache (~70% RAM hit rate) plus hand-tuned AVX-512 attention kernels, while our v0.2 prototype has **0 MB expert RAM cache** (100% cold `O_DIRECT` SSD reads on every token) and uses PyTorch BF16 attention. Adding a bounded hot-block RAM LRU cache (using the 4.2 GiB RAM headroom) + `io_uring` async overlap is the clear v0.3 milestone to surpass `llama.cpp mmap`.
