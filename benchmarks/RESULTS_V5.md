# SubExpert-SSD v0.5 — Fair RAM-Capped Baselines, Quality Ablations & Domain Pre-Warming

**Author:** Sushovan Mandal, Independent Researcher (ORCID: 0009-0007-6603-7833)  
**Date:** December 23, 2026  
**Hardware:** 8-vCPU Intel Xeon Emerald Rapids (AVX-512F, AVX-512 VNNI, F16C), 15.0 GiB RAM (0 swap), virtualized NVMe SSD (`/dev/vdb`)  
**Model:** `Qwen3-30B-A3B-Instruct-2507` (30.5B total / 3.3B active, 48 MoE layers, 128 experts/layer, top-8, 17.63 GB GGUF Q4_0)

---

## Phase A: Fair System-Wide RAM-Capped Baselines (Memory Balloon)

### Methodology
Rootless cgroups are unavailable on this host, and `SwapTotal = 0 kB`. To enforce an identical physical RAM limit on both `llama.cpp mmap` (OS page cache) and SubExpert-SSD (`O_DIRECT` + user-space Clock-LRU), `benchmarks/run_v05_capped.py` spawns a balloon process that allocates anonymous pages, touches every 4 KB page to pin them in physical RAM, verifies `MemAvailable` from `/proc/meminfo` (target **10,100 MB** or **8,100 MB**), runs the engine under test, and releases the balloon in a guaranteed `finally` handler.

- **Workload:** 1 full 256-token warmup pass followed by 5 varied prompts (`code`, `math`, `chat`, `tech`, `prose`) × 256 generated tokens each, 8 threads (`-t 8` / `OMP_NUM_THREADS=8`).
- **`llama.cpp` settings:** Default `repack=1` was OOM-killed (`SIGKILL`, `rc=-9`) during warmup under the 10.1 GB cap (`MemAvailable = 9,848 MB`). Therefore `llama.cpp mmap --no-repack` is its best fair setting. SSD reads for `llama.cpp` are measured via `/proc/vmstat` `pgpgin` deltas; SubExpert-SSD reports exact `O_DIRECT` bytes read.
- **Precision disclosure:** SubExpert-SSD runs `Q8-Attn` (`Q8_0` for `q/k/v/o`, `embed`, `lm_head`), which is higher precision (and heavier RAM/bandwidth) than `llama.cpp`'s `Q4_0` `q/v/o/embed` and `Q6_K` `lm_head`.

### Initial Phase A Speed Table (No Free-Hit Reuse, Mean ± Std Across 5 Prompts × 256 Tokens)

| RAM Cap (`MemAvailable`) | Engine & Config | Decode (tok/s) | Speedup vs `llama.cpp` | TTFT (ms) | Max RSS (MB) | SSD Read (MB/tok) | Cache Hit |
|---|---|---:|---:|---:|---:|---:|---:|
| **~12.8 GB** (uncapped, v0.4) | `llama.cpp mmap --no-repack` | 13.89 ± 0.85 | 1.00× | 3,878 ± 731 | 12,804 | OS paging | — |
| **~12.8 GB** (uncapped, v0.4) | C99 Whole-Expert (`k=1.00`) | 10.67 ± 1.89 | 0.77× | 4,827 ± 1,113 | 12,318 | 30.1 ± 15.8 | 95.4% |
| **~12.8 GB** (uncapped, v0.4) | SubExpert Adaptive `k=0.60` | 14.63 ± 0.67 | 1.05× | 2,968 ± 686 | 12,320 | 11.0 ± 6.1 | 97.2% |
| **~12.8 GB** (uncapped, v0.4) | SubExpert Adaptive `k=0.50` | 14.57 ± 1.37 | 1.05× | 3,100 ± 681 | 12,319 | 8.6 ± 5.3 | 97.4% |
| **~10.1 GB** (balloon: 10,086 MB) | `llama.cpp mmap` (`repack=1`) | OOM (`SIGKILL`) | — | — | — | — | — |
| **~10.1 GB** (balloon: 10,086 MB) | `llama.cpp mmap --no-repack` | 7.16 ± 1.36 | 1.00× | 5,863 ± 797 | 9,627 | 138.9 ± 26.5 | — |
| **~10.1 GB** (balloon: 10,086 MB) | C99 Whole-Expert (`k=1.00`) | 6.71 ± 0.94 | 0.94× | 5,439 ± 1,517 | 9,595 | 168.3 ± 35.6 | 74.5% |
| **~10.1 GB** (balloon: 10,088 MB) | SubExpert Adaptive `k=0.60` | 8.53 ± 1.02 | 1.19× | 5,715 ± 1,750 | 9,598 | 81.8 ± 20.9 | 79.4% |
| **~10.1 GB** (balloon: 10,087 MB) | SubExpert Adaptive `k=0.50` | 10.73 ± 1.77 | 1.50× | 3,537 ± 931 | 9,607 | 62.5 ± 16.0 | 81.1% |
| **~8.1 GB** (balloon: 8,099 MB) | `llama.cpp mmap --no-repack` | 3.27 ± 1.16 | 1.00× | 7,410 ± 820 | 7,651 | 239.3 ± 51.8 | — |
| **~8.1 GB** (balloon: 8,086 MB) | C99 Whole-Expert (`k=1.00`) | 3.08 ± 0.08 | 0.94× | 11,564 ± 2,790 | 7,616 | 660.0 ± 0.0 | 0.0% |
| **~8.1 GB** (balloon: 8,095 MB) | SubExpert Adaptive `k=0.60` | 5.29 ± 0.33 | 1.62× | 6,632 ± 1,370 | 7,609 | 281.7 ± 7.8 | 28.9% |
| **~8.1 GB** (balloon: 8,085 MB) | SubExpert Adaptive `k=0.50` | 6.20 ± 0.27 | 1.90× | 5,645 ± 1,444 | 7,619 | 227.0 ± 8.4 | 31.2% |

*Note:* These initial Phase A runs were recorded before the quality improvements below and without same-session alternating repeats. See **Phase B.3** for same-session alternating 8.1 GB and 10.1 GB comparisons with free-hit reuse enabled.

---

## Phase B: Quality Ablations & Zero-I/O Cache-Resident Tail Inclusion

All perplexity numbers below use the exact matched half-window WikiText-2 test evaluation (`2,048 tokens`, `ctx=256`, scoring the second half of each window) against our unpruned reference (`k=1.00`, PPL = **9.242**) and `llama.cpp` Q4_0 GGUF (PPL = **9.155**).

### B.1 Quality Ablation Table (Including Negative Results)

| Variant | Keep Budget (`k`) | Cache Config | WikiText-2 PPL (2K tok) | Δ vs `k=1.00` (9.242) | Verdict |
|---|---:|---|---:|---:|---|
| `llama.cpp` Q4_0 GGUF (ref) | 1.00 | mmap | 9.155 | −0.94% | Baseline reference |
| SubExpert Q4_0 unpruned (ref) | 1.00 | 5,000 MB | 9.242 | 0.00% | Baseline reference |
| SubExpert Hand Adaptive (v0.4) | 0.60 | cache-free | 9.472 | +2.49% | Prior baseline |
| SubExpert Hand Adaptive (v0.4) | 0.50 | cache-free | 9.571 | +3.56% | Prior baseline |
| **Neg 1:** Q4_1 `W_down` GGUF rebuild | 1.00 | 5,000 MB | 9.512 | +2.92% (+3.90% vs llama) | **Negative** — reverted & deleted |
| **Neg 1b:** Q4_1 `W_down` + CoCluster | 0.60 / 0.50 / 0.35 | 5,000 MB | 9.605 / 9.937 / 10.783 | +0.98% / +4.47% / +13.36% (vs 9.512) | **Negative** — confounded by Q4_1 regression; deleted |
| **Neg 2:** Clean Q4_0 Co-Activation Clustering | 1.00 | 5,000 MB | 9.241 | −0.01% | Bit-exact parity verified |
| **Neg 2b:** Clean Q4_0 Co-Activation Clustering | 0.60 | 5,000 MB | 9.501 | +2.81% | **Negative** (worse than 9.472 / +2.49%); deleted |
| **Neg 2c:** Clean Q4_0 Co-Activation Clustering | 0.50 | 5,000 MB | 9.807 | +6.12% | **Negative** (worse than 9.571 / +3.56%); deleted |
| **Neg 3:** 48-Layer Sensitivity Waterfill (229 calib tok) | 0.60 | cache-free | 9.750 | +5.50% | **Negative** — single-layer deltas too noisy |
| **Neg 3b:** 48-Layer Sensitivity Waterfill | 0.65 | cache-free | 9.619 | +4.08% | **Negative** |
| **Neg 3c:** 50/50 Blend (Hand + Waterfill, clamped `[0.35, 1.0]`) | 0.60 | cache-free | 9.587 | +3.73% | **Negative** (worse than hand +2.49%) |
| **Win:** Hand + **FreeHits** (`SMOE_FREE_HITS=1`, unlim) | 0.60 | 2,400 MB (10 GB) | **9.276** | **+0.37%** | **Positive** (6.7× lower pruning loss, 0 extra SSD I/O) |
| **Win:** Hand + **FreeHits** (`SMOE_FREE_HITS=1`, unlim) | 0.60 | 600 MB (8 GB) | **9.350** | **+1.17%** | **Positive** |
| **Win:** Hand + **FreeHits** (`SMOE_FREE_HITS=1`, unlim) | 0.50 | 600 MB (8 GB) | **9.347** | **+1.13%** | **Positive** |
| **Win:** Hand + **FreeHits** (`SMOE_FREE_HITS=1`, unlim) | 0.50 | 450 MB (8 GB) | **9.364** | **+1.32%** | **Positive** (exact 450 MB cache match) |
| **Win:** Hand + **FreeHits** (`SMOE_FREE_HITS=1`, unlim) | 0.50 | 2,400 MB (10 GB) | **9.356** | **+1.23%** | **Positive** (but CPU-bound at 10 GB) |
| **Win (Pareto):** Hand + **FreeHits** (`MAX=0.25`) | 0.50 | 2,400 MB (10 GB) | 9.489 | +2.67% | Fast (1.30× llama.cpp) |
| **Win (Best 10 GB):** Hand + **FreeHits** (`MAX=0.50`) | 0.50 | 2,400 MB (10 GB) | **9.318** | **+0.82%** | **Best 10 GB Pareto point (1.22× llama.cpp, +0.82% PPL)** |

### B.2 Why Zero-I/O Cache-Resident Tail Inclusion (`SMOE_FREE_HITS`) Works — and Why Capping (`SMOE_FREE_HITS_MAX`) Matters
In storage-offloaded MoE inference, neuron-block pruning exists to reduce **SSD reads**, not RAM compute. After sorting the `K × blocks_per_expert` candidate blocks by descending gate score and allocating cache slots for the misses within the top `k_keep` blocks, `SMOE_FREE_HITS=1` scans the pruned tail `[k_keep .. total_blks)` in descending score order and includes any block **already resident in the RAM cache** (without touching its Clock-LRU `ref_bit` or `freq_cnt`, preserving exact eviction behavior and adding **zero** SSD bytes).

However, at a large cache (~80% hit rate at 10.1 GB), **unlimited** free hits add almost all tail blocks back to CPU matvec compute, making decode CPU-compute-bound and erasing the speed lead (10.73 → 7.30 tok/s, 1.00× `llama.cpp`). Capping extra cached blocks per layer with `SMOE_FREE_HITS_MAX=0.50` (preferring the highest-scoring tail blocks first) recovers both speed and quality: **8.94 ± 0.60 tok/s (1.22× same-session `llama.cpp`)** at **PPL = 9.318 (+0.82%)**.

### B.3 Same-Session Balloon-Capped Speed & Quality Pareto Table (8.1 GB and 10.1 GB)

| RAM Cap | Engine & Config | WikiText-2 PPL (Δ vs 9.242) | Decode (tok/s, mean ± std) | Ratio vs Same-Session `llama.cpp` | TTFT (ms) | SSD Read (MB/tok) | Cache Hit | Max RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **10.1 GB** | `llama.cpp mmap --no-repack` (same-session, 5 prompts) | 9.155 (−0.94%) | 7.30 ± 1.86 | 1.00× | 5,774 | 137.6 | — | 9,659 |
| **10.1 GB** | SubExpert `k=0.50` + FreeHits (`MAX=0.25`, 2400 MB) | 9.489 (+2.67%) | 9.51 ± 1.05 | **1.30×** | 5,460 | 61.7 | 81.3% | 9,618 |
| **10.1 GB** | **SubExpert `k=0.50` + FreeHits (`MAX=0.50`, 2400 MB)** | **9.318 (+0.82%)** | **8.94 ± 0.60** | **1.22×** | **4,197** | **61.2** | **81.5%** | **9,608** |
| **10.1 GB** | SubExpert `k=0.50` + FreeHits (unlimited, 2400 MB) | 9.356 (+1.23%) | 7.30 ± 1.39 | 1.00× | 5,165 | 63.8 | 80.6% | 9,607 |
| **10.1 GB** | SubExpert `k=0.60` + FreeHits (unlimited, 2400 MB) | 9.276 (+0.37%) | 7.40 ± 0.64 | 1.01× | 5,075 | 79.9 | 79.9% | 9,593 |
| **8.1 GB** | `llama.cpp mmap --no-repack` (same-session, 2×5 = 10 runs) | 9.155 (−0.94%) | 3.49 ± 0.86 | 1.00× | 7,030 | 236.0 | — | 7,692 |
| **8.1 GB** | SubExpert `k=0.50` + FreeHits (same-session, 2×5 = 10 runs, 450 MB) | **9.364 (+1.32%)** | 3.44 ± 0.54 | **0.99×** | 13,573 | 228.5 | 30.7% | 7,610 |
| **8.1 GB** | *(Non-reproduced earlier single run)* `k=0.50` + FreeHits (450 MB) | 9.364 (+1.32%) | 5.11 ± 0.82 | *(not reproduced)* | 6,987 | 231.6 | 29.8% | 7,628 |

### B.4 Honest Diagnosis of the 8.1 GB Non-Reproduction
The earlier single-run 8.1 GB result (`5.11 tok/s`, 1.56× vs Phase A `llama.cpp` `3.27 tok/s`) **did not reproduce** in a same-session alternating 2-repeat comparison (`llama.cpp` `r1=3.59, r2=3.38 → 3.49 ± 0.86 tok/s` vs ours `r1=3.62, r2=3.26 → 3.44 ± 0.54 tok/s`, ratio **0.99×**). Two clear factors explain this:
1. **Structural RAM crossover at 8.1 GB:** SubExpert-SSD pins `gates_q4.bin` (5.6 GB) + `non_expert_q8.bin` (1.6 GB) = 7.2 GB in RAM, leaving only **450 MB** for the block cache (~30.7% hit rate) and yielding **228.5 MB/tok** of SSD reads. `llama.cpp --no-repack` pins only ~1.6 GB of non-expert weights, giving the Linux page cache ~6.0 GB to cache hot whole experts and yielding **236.0 MB/tok** of SSD reads. When both engines read ~230 MB/tok from the same NVMe, their SSD-bound speeds are essentially equal (~1.0×).
2. **Host NVMe bandwidth variance:** The earlier `5.11 tok/s` run read virtually the same bytes/token (`231.6 MB/tok`, `29.8%` hit rate) as the same-session runs (`228.5 MB/tok`, `30.7%` hit rate), implying ~1,183 MB/s effective NVMe throughput earlier vs ~786 MB/s during the same-session runs (with a 35.5 s TTFT spike on `code` in r2). An idle `ollama serve` process (PID 1158448, 0.0% CPU, 15 MB RSS, running since Dec 21) was inspected and ruled out as a confound.
3. **Why 10.1 GB succeeds structurally:** Once RAM exceeds the 7.2 GB pinned footprint by ~2.4 GB, SubExpert-SSD's block cache reaches **81.5% hit rate** and cuts SSD reads **2.25×** (`61.2` vs `137.6 MB/tok`), producing a consistent **1.22×** speedup at **+0.82% PPL**. Quantizing `W_gate` from 4-bit (5.6 GB) to 2-bit (~2.8 GB) would free ~2.8 GB for block cache and is the direct architectural path to winning at 8 GB.

---

## Phase C: Domain-Aware Cache Pre-Warming (Negative Result)

### Methodology
Per-domain hot-block frequency profiles were built for 5 domains (`code`, `math`, `medical`, `legal`, `chat`) plus a `generic` union profile from disjoint calibration prompts (`results/v05_domain_profiles/`). Pairwise top-block Jaccard overlap between domains was low (`0.01–0.12`), confirming strong domain specialization in router/block access. A lightweight keyword classifier routed 5 held-out prompts (1 per domain, 5/5 = 100% accuracy) to preload 85% of the cache before prefill. We compared **Cold Cache** vs **Generic Pre-Warm** vs **Domain Pre-Warm** under the 10.1 GB (`cache=2,400 MB`) and 8.1 GB (`cache=600 MB`) balloons at `k=0.60`.

### Results Table (Mean Across 5 Held-Out Prompts × 256 Tokens)

| RAM Cap (Cache) | Condition | Pre-warm (ms) | TTFT (ms) | First-32 tok/s (hit %) | All-256 tok/s (hit %) | SSD Read (MB/tok) |
|---|---|---:|---:|---:|---:|---:|
| **10.1 GB (2,400 MB)** | Cold Cache | 0 | 3,672 | 10.74 (81.7%) | 10.06 ± 1.29 (81.7%) | 72.5 |
| **10.1 GB (2,400 MB)** | Generic Pre-Warm | 746 | 3,761 | 10.40 (81.8%) | 10.08 ± 1.59 (81.6%) | 72.8 |
| **10.1 GB (2,400 MB)** | Domain Pre-Warm | 735 | **3,407** (−7.2%) | 10.71 (81.8%) | 9.69 ± 0.49 (81.7%) | 72.5 |
| **8.1 GB (600 MB)** | Cold Cache | 0 | 5,495 | 6.10 (40.7%) | 5.73 ± 0.53 (39.5%) | 239.9 |
| **8.1 GB (600 MB)** | Generic Pre-Warm | 184 | 5,391 | 5.54 (40.7%) | 5.80 ± 0.49 (39.5%) | 239.9 |
| **8.1 GB (600 MB)** | Domain Pre-Warm | 196 | 5,491 | 5.48 (40.7%) | 5.59 ± 0.52 (39.3%) | 240.7 |

### Phase C Verdict (Honest Negative)
Domain-aware cache pre-warming did **not** improve decode throughput or hit rate at either 10.1 GB or 8.1 GB. At 10.1 GB, domain pre-warming modestly reduced mean TTFT (−7.2%, and −22.7% on `code`: 3,713 → 2,871 ms), but after adding the 735 ms preload cost, net wall-clock time-to-first-token was slightly worse. The root cause is working-set turnover during prefill: at `k=0.60`, each token touches 12,672 blocks (~405 MB), so even a short 30-token prompt prefill naturally warms (and at 600 MB, completely overwrites) Clock-LRU before token 1 of decode begins.

---

## Related Work Note
- **fMoE** (arXiv:2502.05370): Uses semantic-hint expert prefetching on GPU to hide PCIe transfer latency; related to our Phase C domain pre-warming investigation.
- **SliceMoE** (arXiv:2512.12990): Performs slice-level caching and Predictive Cache Warmup (PCW) during prefill; closely related to sub-expert caching and Phase C prefill warmup.
- **S-MoE** (s-moe.com) and **Swap-MoE**: Stream whole experts from SSD (including `llama.cpp` mmap expert-streaming patches). SubExpert-SSD differs by splitting `W_gate` into RAM and streaming only the active 32 KB neuron blocks (`W_up` + `W_down`) per expert via `O_DIRECT`, combined with zero-I/O cache-resident tail inclusion.

---

## Overall v0.5 Honest Verdict
- **10.1 GB Stretch Goal (≥1.2× `llama.cpp`, ≤+1.5% PPL): MET.** `SubExpert k=0.50 + FreeHits (MAX=0.50)` achieves **8.94 ± 0.60 tok/s (1.22× same-session `llama.cpp` 7.30 tok/s)**, **27% faster TTFT**, **2.25× less SSD I/O** (61.2 vs 137.6 MB/tok), and **WikiText-2 PPL = 9.318 (+0.82% over 9.242)**.
- **8.1 GB Primary Target (≥1.5× `llama.cpp`, ≤+1.5% PPL): NOT MET IN SAME-SESSION REPEATS.** Quality met the target (**9.364, +1.32%** at matched 450 MB cache), but same-session alternating speed tied `llama.cpp` (**3.44 ± 0.54** vs **3.49 ± 0.86 tok/s**, **0.99×**) because our 5.6 GB pinned Q4 gate table leaves only 450 MB for cache. Compressing `W_gate` to 2-bit (~2.8 GB) is the concrete next architectural step to unlock 8 GB speedups.
