# SubExpert-SSD End-to-End Benchmark Results

**Model:** `allenai/OLMoE-1B-7B-0924` (6.92B total, 1.3B active, 16 layers, 64 experts/layer, top-8, SwiGLU)  
**Quantization:** Q4_0 (group=32, fp16 scale) for both `llama.cpp` (`olmoe-1b-7b-0924-q4_0.gguf`) and `.smoe` (`experts.smoe` + `gates_q4.bin`); non-expert weights in BF16 for `.smoe`.  
**Hardware:** 8-core Intel Xeon (AVX-512 + AMX), 15 GiB RAM (12 GiB free), CPU-only, ~3.0 GB/s NVMe-grade virtio SSD.  
**RAM-Cap Enforcement:** Rootless cgroups, `systemd-run --user`, and `/proc/sys/vm/drop_caches` are unavailable in this unprivileged VM. For `Whole-Expert O_DIRECT` and `SubExpert-SSD`, all 2.31 GiB of expert `W_up+W_down` weights live strictly on SSD and are read via `O_DIRECT` (0% OS page cache, verified 1:1 against `/proc/self/io` `read_bytes`), keeping total process RSS at ~2.3 GiB. For `llama.cpp`, the 3.66 GiB GGUF fits in the 12 GiB free host RAM, so `llama.cpp` runs as an **in-RAM upper-bound speed reference** (0 SSD reads during decode).  
**Eval Setup:** Prompt = 70 tokens, decode = 32 tokens (2 trials), WikiText-2 test perplexity over a fixed 256-token window.

| Method | Eff. Blocks Read | Decode (tok/s) | TTFT (ms) | Peak RSS (MB) | SSD Read (MB/tok) | `/proc/io` (MB/tok) | WikiText-2 PPL (256 tok) |
|---|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp (mmap, Q4_0) | 100.0% | 57.56 | 363.9 | 7503 | 0.0 | 0.0 | 9.332 |
| llama.cpp (dio, Q4_0) | 100.0% | 60.01 | 345.2 | 3825 | 0.0 | 0.0 | 9.390 |
| Whole-Expert O_DIRECT (100%) | 100.0% | 3.62 | 17334.6 | 2488 | 296.0 | 296.0 | 11.335 |
| SubExpert-SSD k=0.50 (L0-1 dense) | 56.2% | 4.72 | 12421.1 | 2491 | 166.5 | 166.5 | 13.360 |
| SubExpert-SSD k=0.35 (L0-1 dense) | 43.1% | 5.67 | 10067.4 | 2492 | 127.6 | 127.6 | 15.057 |
| SubExpert-SSD k=0.25 (L0-1 dense) | 34.4% | 6.48 | 8373.0 | 2493 | 101.8 | 101.8 | 20.294 |
| SubExpert-SSD k=0.35 (NO dense) | 35.0% | 6.29 | 8808.7 | 2493 | 103.5 | 103.5 | 15.123 |
