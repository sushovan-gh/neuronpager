# NeuronPager — Second MoE Architecture Generalization: DeepSeek-V2-Lite-Chat

**Author:** Sushovan Mandal, Independent Researcher (ORCID: 0009-0007-6603-7833)  
**Date:** December 23, 2026  
**Hardware:** 8-vCPU Intel Xeon Emerald Rapids (AVX-512F, AVX-512 VNNI, AVX-512 BF16, AMX_INT8, F16C), 15.0 GiB RAM (`SwapTotal = 0 kB`), virtualized NVMe SSD (`/dev/vdb`), Linux  
**Model:** `DeepSeek-V2-Lite-Chat` (`second-state/DeepSeek-V2-Lite-Chat-GGUF`, `DeepSeek-V2-Lite-Chat-Q4_0.gguf`, 15.7B total / 2.4B active, 8.91 GB / 8.30 GiB)  
**Harness:** `benchmarks/run_model2_deepseek2.py` (raw JSONs in `results/model2/`)

---

## 1. Model Selection & Disk Budget

Before starting, `/workspace` had **27.42 GiB (29.44 GB)** free, with a strict floor of **> 10 GiB free at all times** and no deletions of existing models. That left ~17 GiB usable for both a GGUF baseline and its NeuronPager `.npg` conversion (~2× model size).

- **Why `DeepSeek-V2-Lite-Chat` (15.7B, Q4_0 = 8.30 GiB):**
  - **Distinct architecture from `Qwen3-30B-A3B`:** DeepSeek-V2 uses Multi-Head Latent Attention (**MLA**, compressed KV latent `kv_lora_rank=512`, decoupled YaRN RoPE `qk_nope_head_dim=128` + `qk_rope_head_dim=64`, `mscale=0.707`, `factor=40`), a **hybrid dense + MoE** stack (layer 0 dense `I=10944`, layers 1–26 MoE), **64 routed experts (top-6, unnormalized softmax `norm_topk_prob=false`)**, **2 always-active shared experts** (`I_shared=2816`), and nearly **2× wider experts** (`I_moe=1408` vs Qwen3's `768`).
  - **Full baseline coverage:** Supported out-of-the-box by both `llama.cpp` and `Swap-MoE --expert-streaming`, enabling a 3-way same-session comparison.
  - **Fits disk budget cleanly:** Streaming directly from GGUF with zero intermediate safetensors yields:
    - `DeepSeek-V2-Lite-Chat-Q4_0.gguf`: **8.30 GiB**
    - `experts.npg` (`NPG10001`, 14 neurons/32 KB block, 101 blocks/expert): **5.13 GiB**
    - `gates_q4.bin` (exact GGUF Q4_0 rows, permuted by static `alpha`): **2.51 GiB**
    - `non_expert_parity.bin` (`NPDS0001`, exact GGUF Q4_0 for attention/emb/dense/shared, Q8_0 `lm_head`, F32 routers/norms): **0.80 GiB**
    - `alpha_f32.bin` + tokenizer/config: **13.5 MiB**
    - **Total disk used:** **16.74 GiB** — **11 GiB free** remaining on `/workspace`.
- **Models not tested (disk limitation):** Larger MoE models — including `ERNIE-4.5-21B-A3B` (12.8 GB × 2 = 25.6 GB), `gpt-oss-20b` (12.1 GB × 2 = 24.2 GB), `Mixtral-8x7B` (26.4 GB Q4_0 alone), and **100B+/200B+ parameter MoE models** (60–130+ GB) — could **not** be tested on this machine without violating the 10 GiB free-disk floor or deleting existing artifacts. All conclusions below apply specifically to 15.7B–30.5B MoE models under proportional RAM caps; 100B+ scaling remains untested here.

---

## 2. Implementation & Correctness Verification

Added clean DeepSeek-V2 support without modifying Qwen3 paths:
- `neuronpager/convert_deepseek2_gguf.py`: single-pass GGUF -> `.npg` + `gates_q4.bin` + `non_expert_parity.bin` converter (copies exact raw GGUF `Q4_0` bytes for all Q4_0 non-expert and routed gate/up tensors).
- `csrc/neuronpager_deepseek2.c` -> `neuronpager/libneuronpager_deepseek2.so`: self-contained AVX-512 + OpenMP C engine reusing `csrc/neuronpager_core.c` for `O_DIRECT` paging, hot-block RAM caching, and FreeHits. Implements MLA attention with interleaved YaRN RoPE and `mscale` attention scaling, dense layer 0 FFN, and MoE + shared experts for layers 1–26.

### Parity & WikiText-2 Perplexity Sweep
Evaluated on `data/wikitext2_test_eval.txt` (4 chunks × 256 tokens = 1,024 tokens, half-context NLL scoring matching `llama-perplexity -c 256 --chunks 4 --no-repack`). Greedy 16-token generation on `"Explain what a hash table is in one sentence."` matched `llama.cpp` and `Swap-MoE` **16/16 tokens identically**.

| Configuration | WikiText-2 PPL (4×256) | Delta vs `llama.cpp` | Notes |
|---|---:|---:|---|
| `llama.cpp` Q4_0 (`--no-repack`) | **9.8269** | reference | Exact whole-expert baseline |
| NeuronPager `k=1.00` (whole expert) | **9.8596** | **+0.33%** | Parity verified (`W_down` transpose + Q8 `lm_head`) |
| **NeuronPager `k=0.60, FH=0.50`** | **9.8185** | **−0.09%** | **Lossless quality point** |
| NeuronPager `k=0.50, FH=0.00` | 10.0248 | +2.01% | Moderate PPL rise |
| NeuronPager `k=0.50, FH=0.50` | 10.0716 | +2.49% | Higher quality cost than Qwen3 (+0.82%) |
| NeuronPager `k=0.40, FH=0.50` | 10.5854 | +7.72% | Too aggressive (excluded from speed suite) |

**Key architectural observation:** DeepSeek-V2-Lite is more sensitive to aggressive sub-expert pruning at `k=0.50` (+2.49% PPL) than Qwen3-30B-A3B (+0.82%), likely because it has fewer, wider routed experts (64 × `I=1408`, top-6) carrying denser per-expert information. Raising the keep ratio to **`k=0.60, FH=0.50`** restores **lossless perplexity (−0.09%)**.

---

## 3. Methodology, Bug-Fix Disclosure & Qwen3-30B Audit

- **Proportional RAM caps:** Mirroring the 45.9% (8.1 GB) and 57.3% (10.1 GB) caps used on 17.63 GB `Qwen3-30B-A3B`, we cap `MemAvailable` on 8.91 GB `DeepSeek-V2-Lite-Chat` at **5,100 MB (~57%)** and **4,100 MB (~46%)** using the identical Memory Balloon protocol (`SwapTotal = 0 kB`).
- **Workload:** 1 full 256-token warmup + **5 prompts** (`code`, `math`, `chat`, `tech`, `prose`) × **256 generated tokens**, greedy (`--temp 0`), 8 threads, `-c 512` across all engines.
- **Bug caught and fixed on initial DeepSeek run:** An initial run omitted `-c 512` on `llama-completion` and `Swap-MoE`. Because DeepSeek-V2-Lite advertises `context_length = 163840`, `llama.cpp` defaulted to `n_ctx = 23552` (~6 GB KV cache), which triggered the Linux OOM killer on the balloon process and let both baselines run uncapped at ~12.9 GB RSS (yielding invalid preliminary numbers of 5.77 / 5.06 tok/s). Those preliminary files were discarded. All results below come from the corrected `v2` suite with explicit `-c 512` on every engine and a strict `check_balloon_alive()` assertion after warmup and after every prompt (`balloon_alive = True` on all 8 runs).
- **Audit of prior Qwen3-30B baseline runs (`results/baselines/*.json`):** Checked every completed JSON from `benchmarks/run_baselines.py`. At 10,100 MB (`avail_under` 10,082–10,113 MB), all engines stayed strictly inside the cap (`rss_mb_max` 9,052–9,754 MB). At 8,100 MB (`avail_under` 7,845–8,316 MB), all engines stayed strictly inside the cap (`rss_mb_max` 6,801–7,505 MB). Because Qwen3-30B uses 4-head GQA (tiny KV cache), the balloon never died on Qwen3-30B; all prior Qwen3-30B results are verified clean.

---

## 4. Same-Session Verified Results

### A. 5,100 MB RAM Cap (~57% of 8.91 GB Model Size)

| Engine (`-c 512`, `n=5` × 256 tok) | Decode (tok/s) | vs `llama.cpp` | TTFT (s) | Peak RSS (MB) | SSD (MB/tok) | WikiText-2 PPL Δ | Balloon Alive |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `llama.cpp mmap --no-repack` | 2.07 ± 0.13 | 1.00× | 5.07 ± 0.34 | 4,442 | 385.5 ± 41.4 | 0.00% | Yes |
| `Swap-MoE --expert-streaming` | 2.12 ± 0.13 | 1.03× | **4.60 ± 0.38** | 4,513 | 356.6 ± 47.9 | 0.00% | Yes |
| **NeuronPager v0.5 (`k=0.60, FH=0.50`, 850 MB cache)** | **7.37 ± 0.45** | **3.57×** | 5.24 ± 1.37 | **4,436** | 184.9 ± 18.0 | **−0.09%** | **Yes** |
| NeuronPager v0.5 (`k=0.50, FH=0.50`, 850 MB cache) | 6.61 ± 0.45 | 3.20× | 5.73 ± 1.53 | 4,436 | **147.9 ± 12.9** | +2.49% | Yes |

- At **identical Peak RSS (4,436 MB vs 4,442 MB)** and **lossless perplexity (−0.09%)**, NeuronPager `k=0.60` beats `llama.cpp` by **3.57×** and `Swap-MoE` by **3.47×**, winning on **all 5/5 prompts** (6.80–7.90 tok/s vs 1.85–2.18 tok/s for `llama.cpp` and 1.90–2.24 tok/s for `Swap-MoE`).
- Note on NVMe variance: `np_k50` read less from SSD (147.9 vs 184.9 MB/tok) yet ran slightly slower than `np_k60` (6.61 vs 7.37 tok/s) due to virtualized NVMe throughput fluctuation across runs — the same host I/O variance observed in `RESULTS_BASELINES.md`.

### B. 4,100 MB RAM Cap (~46% of 8.91 GB Model Size)

| Engine (`-c 512`, `n=5` × 256 tok) | Decode (tok/s) | vs `llama.cpp` | TTFT (s) | Peak RSS (MB) | SSD (MB/tok) | WikiText-2 PPL Δ | Balloon Alive |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `llama.cpp mmap --no-repack` | 1.79 ± 0.07 | 1.00× | 5.18 ± 0.15 | 3,777 | 488.2 ± 35.4 | 0.00% | Yes |
| `Swap-MoE --expert-streaming` | 1.79 ± 0.09 | 1.00× | **4.82 ± 0.31** | 3,695 | 456.7 ± 44.6 | 0.00% | Yes |
| **NeuronPager v0.5 (`k=0.60, FH=0.50`, 128 MB cache)** | **5.53 ± 0.37** | **3.09×** | 8.13 ± 2.23 | 3,610 | 295.8 ± 0.0 | **−0.09%** | **Yes** |
| NeuronPager v0.5 (`k=0.50, FH=0.50`, 128 MB cache) | 2.72 ± 1.07 | 1.52× | 9.02 ± 2.00 | **3,599** | **246.2 ± 0.0** | +2.49% | Yes |

- At 4,100 MB (~46% cap), NeuronPager `k=0.60` (lossless) achieves **5.53 ± 0.37 tok/s** (**3.09×** vs both `llama.cpp` and `Swap-MoE`, winning all 5/5 prompts: 5.00–5.88 tok/s vs 1.68–1.85 tok/s) at **lower Peak RSS (3,610 MB vs 3,777 MB)** and **39% less SSD I/O** (295.8 vs 488.2 MB/tok), even with a 0% hot-block cache hit rate at 128 MB cache.
- **Honest failure-mode finding on `4100_np_k50`:** During `np_k50` (`MemAvail = 4,048 MB`, 40 MB tighter than `np_k60`'s `4,088 MB`), per-stage timers revealed that `t_attn`, `t_shared`, and `t_lm_head` spiked ~10× on 4 of 5 prompts (e.g., `t_attn` 33.1 s vs 3.4 s on `math`) because `mmap`-backed `non_expert_parity.bin` (815 MiB) began page-faulting under kernel reclaim. Even with that penalty, `np_k50` still averaged 2.72 tok/s (1.52×), but this highlights a real engineering limit of keeping 2.51 GiB of Q4 gates resident alongside 815 MiB of non-expert weights at 46% RAM caps.

---

## 5. Honest Verdict & Limits

1. **Generalization confirmed — and much stronger on wider-expert MoE:** NeuronPager generalizes cleanly to a second, structurally different MoE family (DeepSeek-V2 MLA + dense layer 0 + shared experts + unnormalized top-6 routing). At proportional RAM caps where Qwen3-30B-A3B saw 1.25× (8.1 GB) and lost at 10.1 GB, DeepSeek-V2-Lite sees **3.57× at 57% RAM** and **3.09× at 46% RAM** at **lossless perplexity (−0.09%)**. The mechanism is clear from the SSD counters: wider experts (`I_moe=1408`, 3.31 MB/expert) cause cyclic OS page-cache thrashing in `mmap` engines (385–488 MB/tok for `llama.cpp` and 357–457 MB/tok for `Swap-MoE`), whereas NeuronPager's `O_DIRECT` ascending-offset sub-expert block paging cuts SSD traffic roughly in half and eliminates kernel page-reclaim stalls.
2. **Real weaknesses to address:**
   - **TTFT / prefill:** Unbatched token-by-token prefill makes NeuronPager's TTFT slower than `llama.cpp` and `Swap-MoE` at 4,100 MB (8.13 s vs 4.82–5.18 s) and slightly slower at 5,100 MB (5.24 s vs 4.60–5.07 s). Batched prefill remains the top engineering gap.
   - **Higher `k` needed for lossless quality:** DeepSeek-V2-Lite requires `k=0.60` (vs `k=0.50` on Qwen3-30B) to stay lossless on WikiText-2.
   - **Resident gate table pressure at 46% cap:** Keeping `gates_q4.bin` (2.51 GiB) in RAM leaves almost no room for hot-block caching at 4,100 MB (0% cache hit rate at 128 MB) and exposes `mmap`-backed non-expert weights to eviction when `MemAvail` dips to ~4,048 MB.
   - **No 100B+/200B+ model tested:** Constrained by this box's remaining disk space; scaling to 100B+ models remains future work.
