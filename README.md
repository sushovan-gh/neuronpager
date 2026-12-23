# SubExpert-SSD

**Gate-split, 32 KB neuron-bundled SSD format (`.smoe`) and streaming runtime for off-the-shelf SwiGLU Mixture-of-Experts (MoE) models.**

Author: Sushovan Mandal (Independent Researcher, ORCID: 0009-0007-6603-7833)

## Overview

Existing SSD-offloaded MoE inference engines treat each routed expert as an atomic I/O unit, reading 100% of every activated expert from flash on a cache miss. `SubExpert-SSD` exploits intra-expert SwiGLU activation sparsity *at the storage layer* without retraining:

1. **Gate-Split Layout (`.smoe`):** Quantized `W_gate` (Q4_0) and per-neuron importance weights `alpha` stay resident in RAM, while `(W_up[j], W_down[:, j])` are co-located per neuron and packed into 32 KB (`32,768`-byte) `O_DIRECT`-aligned SSD blocks.
2. **AVX-512 Q4_0 Kernels + Bounded 32 KB Hot-Block RAM Cache + Overlapped `O_DIRECT` I/O:** A C99/OpenMP/AVX-512 kernel scores all `(expert, 32 KB block)` pairs in RAM, serves cache hits directly from a bounded Clock-LRU or LFU 32 KB block pool, and overlaps parallel ascending-offset `O_DIRECT` `pread` calls for misses with SwiGLU compute on hits.

## v0.3 Equal-RAM Results — `Qwen3-30B-A3B-Instruct-2507` (17.63 GB Q4_0 > 12 GiB Free RAM)

Measured on an 8-core Intel Xeon (AVX-512 + AMX, CPU-only), 15 GiB RAM (~12 GiB free, 0 swap), ~3.0 GB/s NVMe-grade SSD. Every configuration ran in its own clean subprocess (8 threads, 65-token prompt, 32-token decode, 512-token WikiText-2 test PPL using the matched `n_ctx/2` convention). All `SubExpert-SSD` / `Whole-Expert` SSD reads use `O_DIRECT` (0% OS page cache, verified 1:1 with `/proc/self/io`).

| Method | Keep | Decode (tok/s) | TTFT (ms) | Peak RSS (MB) | SSD (MB/tok) | Hit Rate | PPL (half-512) | ΔPPL vs Q4_0 Ref |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp (mmap, default --repack 1)` | 100% | **OOM** | **OOM** | >15,360 (SIGKILL) | — | — | — | — |
| `llama.cpp (mmap, --repack 0, cold -r 2)` | 100% | 6.71 | 3,776.3 | 12,593 | mmap-paged | OS cache | 8.894 | — |
| `llama.cpp (mmap, --repack 0, warm -r 3)` | 100% | **14.54** | **2,176.0** | 12,495 | mmap-paged | OS cache | **8.894** | — |
| `Whole-Expert Cached (~12 GB, LFU)` | 100% | 6.89 | 6,603.6 | 11,664 | 94.4 | 85.7% | **8.922** | +0.00% |
| `SubExpert-SSD k=0.35 (400 MB LFU)` | 35% | 5.93 | 7,104.7 | 11,616* | 135.2 | 41.5% | — | — |
| `SubExpert-SSD k=0.35 (2.4 GB LFU)` | 35% | 8.67 | 5,052.5 | 11,382* | 72.2 | 68.7% | — | — |
| `SubExpert-SSD k=0.35 (4.8 GB LFU+warm)` | 35% | 8.50 | 4,925.1 | 11,873 | 55.7 | 75.9% | 9.762 *(Q4 LM)* | +9.41% |
| `SubExpert-SSD k=0.50 (4.8 GB LFU+warm)` | 50% | 7.69 | 6,111.3 | 11,848 | 70.5 | 78.6% | 9.233 *(Q4 LM)* | +3.49% |
| **`SubExpert-SSD k=0.35 (4.8 GB LRU, BF16 LM)`** | 35% | **10.40** | — | **12,283** | **9.9** | **95.7%** | **9.250** | **+3.65%** |
| **`SubExpert-SSD k=0.35 (4.8 GB LRU, Q4 LM)`** | 35% | **10.70** | **2,397.3** | **11,389** | **5.6** | **97.6%** | 9.762 *(9.142 BF16 attn+LM)* | — |

**Note: Peak RSS for small-cache runs reflects transient loading of BF16 `non_expert.safetensors` before `Q4Linear` quantization; steady-state resident RAM is ~6.5–8.5 GB.*

### Before vs. After Decode Profile Breakdown (`Qwen3-30B-A3B`, `k=0.35`, 8 threads)

| Component | v0.2 Before (ms/tok) | v0.3 After (ms/tok) | Speedup |
|---|---:|---:|---:|
| C `gate_q4` GEMV (scalar → AVX-512F + F16C) | 46.2 ms | **12.1 ms** | **3.82×** |
| Block selection (Python → in-C) | 11.4 ms | **<0.5 ms** | **>20×** |
| SSD + SwiGLU up/down (0 cache → 4.8 GB LRU + AVX-512 + overlap) | 173.5 ms | **20.4 ms** | **8.50×** |
| Router + Python glue | 6.0 ms | **5.2 ms** | 1.15× |
| Non-MoE (PyTorch Attention + RoPE + KV-cache + BF16 LM head) | 75.6 ms | **58.6 ms** (60.9% of total) | 1.29× |
| **Total Decode** | **312.7 ms (3.20 tok/s)** | **96.2 ms (10.40 tok/s)** | **3.25×** |

### Honest Takeaways
- **Where `SubExpert-SSD v0.3` wins:**
  1. **Beats `llama.cpp` default** (which OOM-kills on 15 GiB RAM) and **beats cold `llama.cpp mmap --repack 0`** (6.71 → **10.40–10.70 tok/s**, **1.55–1.59× faster**).
  2. **Beats `Whole-Expert Cached` at matched RAM** (**10.70 vs 6.89 tok/s**, **1.55× faster**, **16.9× fewer SSD bytes/tok**: 5.6 vs 94.4 MB/tok) because 32 KB block-granular caching fits 95.7–97.6% of the active sub-expert working set.
  3. **Clock-LRU dramatically outperforms static LFU+prewarm** (97.6% vs 75.9% hit rate; 10.70 vs 8.50 tok/s) due to strong temporal expert/block locality during generation.
- **Where `llama.cpp` still wins:** When `llama-bench -r 3` warms the OS page cache across identical repeats (**14.54 tok/s**), `llama.cpp`'s pure-C++ attention/KV-cache path beats our Python/PyTorch attention path (**58.6 ms/tok = 60.9% of our runtime**). Our MoE+SSD path itself is already down to **32.5 ms/tok** (30.8 tok/s ceiling); moving attention/KV-cache into C++ (or integrating `.smoe` directly as a backend in `llama.cpp`) is the clear path to beating warm `llama.cpp` as well.
