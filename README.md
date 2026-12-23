# SubExpert-SSD

**Gate-split, 32 KB neuron-bundled SSD format (`.smoe`) and streaming runtime for off-the-shelf SwiGLU Mixture-of-Experts (MoE) models.**

Author: Sushovan Mandal (Independent Researcher, ORCID: 0009-0007-6603-7833)

## Overview

Existing SSD-offloaded MoE inference engines treat each routed expert as an atomic I/O unit, reading 100% of every activated expert from flash on a cache miss. `SubExpert-SSD` exploits intra-expert SwiGLU activation sparsity *at the storage layer* without retraining:

1. **Gate-Split Layout (`.smoe` v1):** Quantized `W_gate` (Q4_0) stays resident in RAM as a compact neuron-screening index, while `(W_up[j], W_down[:, j])` are co-located per neuron and packed into 32 KB (`32,768`-byte) `O_DIRECT`-aligned SSD blocks.
2. **Online Block Selection & Parallel `O_DIRECT` Streaming:** For each token, a C99/OpenMP Q4_0 kernel scores all `(expert, 32 KB block)` pairs in RAM via `router_prob * ||SiLU(x @ W_gate_q4)||_2`, selects the top-`k` blocks under a per-layer I/O budget (with optional dense fallback for early layers), and streams only those blocks from SSD via parallel `O_DIRECT` `pread` fused with Q4_0 SwiGLU accumulation.

## Repository Layout

- `csrc/subexpert_core.c` — C99 + OpenMP Q4_0 gate GEMV, parallel `O_DIRECT` 32 KB block reader, and fused SwiGLU up/down kernel.
- `subexpert_ssd/format.py` — `.smoe` v1 binary format header and 32 KB block offset layout.
- `subexpert_ssd/quant.py` — Vectorized Q4_0 (group=32, fp16 scale) quantizer.
- `subexpert_ssd/converter.py` — Hugging Face OLMoE BF16 -> `.smoe` converter.
- `subexpert_ssd/runtime.py` — End-to-end OLMoE streaming runtime with `/proc/self/io` and Max RSS instrumentation.
- `benchmarks/run_benchmark.py` — One-command reproducible benchmark comparing `llama.cpp`, Whole-Expert `O_DIRECT` offload, and `SubExpert-SSD`.
- `benchmarks/RESULTS.md` — Full measured results table.

## Quickstart

```bash
# 1. Convert an OLMoE BF16 checkpoint to .smoe format
python -m subexpert_ssd.converter \
  --model-dir /path/to/olmoe-bf16 \
  --out-dir /path/to/olmoe-smoe

# 2. Run the reproducible end-to-end benchmark
PYTHONPATH=. python benchmarks/run_benchmark.py
```

## First End-to-End Prototype Results (`allenai/OLMoE-1B-7B-0924`, Q4_0)

Measured on an 8-core Intel Xeon (CPU-only, 15 GiB RAM, ~3.0 GB/s NVMe-grade SSD). For `Whole-Expert O_DIRECT` and `SubExpert-SSD`, all 2.31 GiB of expert `W_up+W_down` weights stay strictly on SSD (`O_DIRECT`, 0% OS page cache, verified 1:1 with `/proc/self/io` `read_bytes`). Without rootless cgroups, `llama.cpp` keeps the 3.66 GiB GGUF in host RAM and serves as an in-RAM upper-bound reference.

| Method | Eff. Blocks Read | Decode (tok/s) | TTFT (70 tok, ms) | Peak RSS (MB) | SSD Read (MB/tok) | WikiText-2 PPL (256 tok) |
|---|---:|---:|---:|---:|---:|---:|
| `llama.cpp (mmap, Q4_0)` *(in RAM)* | 100.0% | 57.56 | 363.9 | 7,503 | 0.0 | 9.332 |
| `llama.cpp (dio, Q4_0)` *(in RAM)* | 100.0% | 60.01 | 345.2 | 3,825 | 0.0 | 9.390 |
| `Whole-Expert O_DIRECT (100%)` | 100.0% | 3.62 | 17,334.6 | 2,488 | 296.0 | 11.335 |
| `SubExpert-SSD k=0.50 (L0-1 dense)` | 56.2% | 4.72 | 12,421.1 | 2,491 | 166.5 | 13.360 |
| `SubExpert-SSD k=0.35 (L0-1 dense)` | 43.1% | 5.67 | 10,067.4 | 2,492 | 127.6 | 15.057 |
| `SubExpert-SSD k=0.25 (L0-1 dense)` | 34.4% | 6.48 | 8,373.0 | 2,493 | 101.8 | 20.294 |
| `SubExpert-SSD k=0.35 (NO dense)` | 35.0% | 6.29 | 8,808.7 | 2,493 | 103.5 | 15.123 |

### Honest Limitations & Next Steps
- **Quality gap in v0.1:** Packing neurons in raw checkpoint order mixes hot and cold neurons inside each 32 KB block, causing noticeable PPL degradation (+2.0 to +9.0 PPL). Next step: **calibration-based co-activation clustering** (reordering neurons before packing into 32 KB blocks) + `||W_down||`-weighted block scoring + `io_uring` async batching.
- **Scale:** On a 6.9B MoE (2.3 MB/expert), non-expert PyTorch attention overhead limits speedup to 1.79× despite 2.91× fewer SSD bytes read. Scaling to 30B–100B+ MoEs (16–64 MB/expert) will make SSD I/O the dominant term and test the full throughput gain.
