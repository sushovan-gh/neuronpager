# SubExpert-SSD Natural Memory-Wall Results — Qwen3-30B-A3B (17.63 GB Q4_0 > 12 GiB Free RAM)

**Model:** `Qwen3-30B-A3B-Instruct-2507` (30.5B total, 3.3B active, 48L, 128E, top-8, SwiGLU, Q4_0 GGUF = 17.63 GB).  
**Natural Memory Wall:** Host has 15 GiB RAM (~12 GiB free, 0 swap). Default `llama.cpp -lm mmap` (`--repack 1`) is **OOM-killed (SIGKILL)**. With `--repack 0`, `llama.cpp mmap` consumes 12.6 GiB RAM/page-cache and must page ~5 GB of cold experts from SSD. `SubExpert-SSD` keeps all 10.31 GiB of `W_up+W_down` strictly on SSD (`O_DIRECT`, 0% page cache) and runs in ~8.4 GiB RSS (~4.2 GiB less RAM than `llama.cpp`).  
**Eval:** 70-token prompt TTFT, 16-token decode, WikiText-2 test PPL (512 tokens = 2x256 chunks, 2nd-half `llama-perplexity` convention for apples-to-apples comparison).

| Method | Keep | Decode (tok/s) | TTFT (ms) | Peak RSS (MB) | SSD (MB/tok) | `/proc/io` (MB/tok) | PPL (half-512) | ΔPPL vs Q4_0 Ref |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp (mmap, default `--repack 1`) | 100% | **OOM** | **OOM** | >15,360 (SIGKILL) | — | — | — | — |
| llama.cpp (mmap, --repack 0) | 100% | 6.71 | 3776.3 | 12593 | mmap-paged | mmap-paged | 8.894 | — |
| Whole-Expert O_DIRECT (100%) | 100% | 1.53 | 34603.5 | 8419 | 660.0 | 696.1 | 8.924 | +0.00% |
| SubExpert-SSD k=0.70 | 70% | 1.71 | 30046.9 | 8433 | 462.0 | 462.1 | 9.136 | +2.38% |
| SubExpert-SSD k=0.50 | 50% | 2.03 | 24606.6 | 8433 | 330.0 | 330.0 | 9.021 | +1.09% |
| SubExpert-SSD k=0.35 | 35% | 2.51 | 19418.2 | 8433 | 231.0 | 231.0 | 9.142 | +2.44% |
