# SubExpert-SSD v0.3 Equal-RAM Benchmark Results — Qwen3-30B-A3B Q4_0 (17.63 GB > 12 GiB Free RAM)

**Model:** `Qwen3-30B-A3B-Instruct-2507` (30.5B total, 3.3B active, 48L, 128E, top-8, Q4_0 = 17.63 GB).  
**Hardware:** 8-core Intel Xeon (AVX-512 + AMX, CPU-only), 15 GiB RAM (~12 GiB free, 0 swap), ~3.0 GB/s NVMe-grade SSD.  
**Setup:** Every configuration ran in its own clean subprocess (8 threads) so Peak RSS is exact. Prompt = 65 tokens, decode = 32 tokens (steady-state trial 2), WikiText-2 test PPL = 512 tokens (2x256 chunks, matched `n_ctx/2` convention). All `SubExpert-SSD` / `Whole-Expert` SSD reads use `O_DIRECT` (0% OS page cache, verified 1:1 with `/proc/self/io`).

| Method | Keep | Decode (tok/s) | TTFT (ms) | Peak RSS (MB) | SSD (MB/tok) | Hit Rate | PPL (half-512) | ΔPPL vs Q4_0 Ref |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp (mmap, default `--repack 1`) | 100% | **OOM** | **OOM** | >15,360 (SIGKILL) | — | — | — | — |
| llama.cpp (mmap, --repack 0) | 100% | **14.54** | 2176.0 | 12495 | mmap-paged | OS cache | 8.894 | — |
| Whole-Expert Cached (~12.4 GB, LFU) | 100% | **6.89** | 6603.6 | 11664 | 94.4 | 85.7% | 8.922 | +0.00% |
| SubExpert-SSD k=0.35 (~8.0 GB, LFU) | 35% | **5.93** | 7104.7 | 11616 | 135.2 | 41.5% | 9.762 | +9.41% |
| SubExpert-SSD k=0.35 (~10.0 GB, LFU) | 35% | **8.67** | 5052.5 | 11382 | 72.2 | 68.7% | 9.762 | +9.41% |
| SubExpert-SSD k=0.35 (~12.4 GB, LRU) | 35% | **10.70** | 2397.3 | 11389 | 5.6 | 97.6% | 9.762 | +9.41% |
| SubExpert-SSD k=0.35 (~12.4 GB, LFU+warm) | 35% | **8.50** | 4925.1 | 11873 | 55.7 | 75.9% | 9.762 | +9.41% |
| SubExpert-SSD k=0.50 (~12.4 GB, LFU+warm) | 50% | **7.69** | 6111.3 | 11848 | 70.5 | 78.6% | 9.233 | +3.49% |
