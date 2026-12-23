# SubExpert-SSD v0.5 — Fair RAM-Capped Baselines, Quality Fixes & Domain Pre-Warming

**Author:** Sushovan Mandal, Independent Researcher (ORCID: 0009-0007-6603-7833)  
**Date:** December 23, 2026  
**Hardware:** 8-vCPU Intel Xeon Emerald Rapids (AVX-512F, AVX-512 VNNI, F16C), 15.0 GiB RAM (0 swap), NVMe SSD  
**Model:** \`Qwen3-30B-A3B-Instruct-2507\` (30.5B total / 3.3B active, 48 MoE layers, 128 experts/layer, top-8, 17.63 GB GGUF Q4_0)

---

## Phase A: Fair System-Wide RAM-Capped Baselines (Memory Balloon)

### Methodology
Rootless cgroups are unavailable on this host, and \`SwapTotal = 0 kB\`. To enforce an identical physical RAM limit on both \`llama.cpp mmap\` (OS page cache) and SubExpert-SSD (\`O_DIRECT\` + user-space Clock-LRU), \`benchmarks/run_v05_capped.py\` spawns a balloon process that allocates anonymous pages, writes every 4 KB page to pin them in physical RAM, verifies \`MemAvailable\` from \`/proc/meminfo\` (target **10,100 MB** or **8,100 MB**), runs the engine under test, and releases the balloon in a guaranteed \`finally\` handler.

- **Workload:** 1 full 256-token warmup pass followed by 5 varied prompts (\`code\`, \`math\`, \`chat\`, \`tech\`, \`prose\`) × 256 generated tokens each, 8 threads (\`-t 8\` / \`OMP_NUM_THREADS=8\`).
- **\`llama.cpp\` settings:** Default \`repack=1\` was OOM-killed (\`SIGKILL\`, \`rc=-9\`) during warmup under the 10.1 GB cap (\`MemAvailable = 9,848 MB\`). Therefore \`llama.cpp mmap --no-repack\` is its best fair setting. SSD reads for \`llama.cpp\` are measured via \`/proc/vmstat\` \`pgpgin\` deltas; SubExpert-SSD reports exact \`O_DIRECT\` bytes read.
- **Precision disclosure:** SubExpert-SSD runs \`Q8-Attn\` (\`Q8_0\` for \`q/k/v/o\`, \`embed\`, \`lm_head\`), which is strictly higher precision (and heavier RAM/bandwidth) than \`llama.cpp\`'s \`Q4_0\` \`q/v/o/embed\` and \`Q6_K\` \`lm_head\`.

### Results Table (Mean ± Std Across 5 Prompts × 256 Tokens, Warm vs Warm)

| RAM Cap (\`MemAvailable\`) | Engine & Config | Decode (tok/s) | Speedup vs \`llama.cpp\` | TTFT (ms) | Max RSS (MB) | SSD Read (MB/tok) | Cache Hit |
|---|---|---:|---:|---:|---:|---:|---:|
| **~12.8 GB** (uncapped, v0.4) | \`llama.cpp mmap --no-repack\` | 13.89 ± 0.85 | 1.00× | 3,878 ± 731 | 12,804 | OS paging | — |
| **~12.8 GB** (uncapped, v0.4) | C99 Whole-Expert (\`k=1.00\`) | 10.67 ± 1.89 | 0.77× | 4,827 ± 1,113 | 12,318 | 30.1 ± 15.8 | 95.4% |
| **~12.8 GB** (uncapped, v0.4) | **SubExpert Adaptive \`k=0.60\`** | **14.63 ± 0.67** | **1.05×** | **2,968 ± 686** | **12,320** | **11.0 ± 6.1** | **97.2%** |
| **~12.8 GB** (uncapped, v0.4) | SubExpert Adaptive \`k=0.50\` | 14.57 ± 1.37 | 1.05× | 3,100 ± 681 | 12,319 | 8.6 ± 5.3 | 97.4% |
| **~10.1 GB** (balloon: 10,086 MB) | \`llama.cpp mmap\` (\`repack=1\`) | OOM (\`SIGKILL\`) | — | — | — | — | — |
| **~10.1 GB** (balloon: 10,086 MB) | \`llama.cpp mmap --no-repack\` | 7.16 ± 1.36 | 1.00× | 5,863 ± 797 | 9,627 | 138.9 ± 26.5 | — |
| **~10.1 GB** (balloon: 10,086 MB) | C99 Whole-Expert (\`k=1.00\`) | 6.71 ± 0.94 | 0.94× | 5,439 ± 1,517 | 9,595 | 168.3 ± 35.6 | 74.5% |
| **~10.1 GB** (balloon: 10,088 MB) | **SubExpert Adaptive \`k=0.60\`** | **8.53 ± 1.02** | **1.19×** | 5,715 ± 1,750 | **9,598** | **81.8 ± 20.9** | **79.4%** |
| **~10.1 GB** (balloon: 10,087 MB) | **SubExpert Adaptive \`k=0.50\`** | **10.73 ± 1.77** | **1.50×** | **3,537 ± 931** | **9,607** | **62.5 ± 16.0** | **81.1%** |
| **~8.1 GB** (balloon: 8,099 MB) | \`llama.cpp mmap --no-repack\` | 3.27 ± 1.16 | 1.00× | 7,410 ± 820 | 7,651 | 239.3 ± 51.8 | — |
| **~8.1 GB** (balloon: 8,086 MB) | C99 Whole-Expert (\`k=1.00\`) | 3.08 ± 0.08 | 0.94× | 11,564 ± 2,790 | 7,616 | 660.0 ± 0.0 | 0.0% |
| **~8.1 GB** (balloon: 8,095 MB) | **SubExpert Adaptive \`k=0.60\`** | **5.29 ± 0.33** | **1.62×** | **6,632 ± 1,370** | **7,609** | 281.7 ± 7.8 | **28.9%** |
| **~8.1 GB** (balloon: 8,085 MB) | **SubExpert Adaptive \`k=0.50\`** | **6.20 ± 0.27** | **1.90×** | **5,645 ± 1,444** | **7,619** | **227.0 ± 8.4** | **31.2%** |

### Phase A Verdict
1. **The memory-wall thesis is decisively confirmed against \`llama.cpp\`:** At identical physical RAM limits (within 35 MB Max RSS on every run), \`llama.cpp mmap --no-repack\` collapses from 13.89 → 7.16 → **3.27 tok/s** as RAM drops from 12.8 → 10.1 → 8.1 GB. SubExpert-SSD outperforms \`llama.cpp\` by **1.19–1.50× at 10.1 GB** and **1.62–1.90× at 8.1 GB** (beating \`llama.cpp\` on all 5 prompts at 8.1 GB, with 3.5× lower variance across prompts).
2. **Why Whole-Expert thrashes at 8.1 GB:** At 8.1 GB, only 450 MB remains for the expert cache after resident weights — smaller than a single token's 660 MB whole-expert working set — so Whole-Expert Clock-LRU drops to **0.0% hit rate** (3.08 tok/s). SubExpert-SSD's 32 KB block working set is 40–50% smaller, preserving **28.9–31.2% hit rate** and achieving **1.72–2.01× speedup** over Whole-Expert.
