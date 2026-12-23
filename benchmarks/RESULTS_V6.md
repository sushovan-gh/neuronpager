# NeuronPager v0.6 — 2-Bit Gate Selector Investigation for 8 GB RAM Cap

**Author:** Sushovan Mandal, Independent Researcher (ORCID: 0009-0007-6603-7833)  
**Date:** December 23, 2026  
**Hardware:** 8-vCPU Intel Xeon Emerald Rapids (AVX-512F, AVX-512 VNNI, F16C), 15.0 GiB RAM (0 swap), virtualized NVMe SSD (`/dev/vdb`)  
**Model:** `Qwen3-30B-A3B-Instruct-2507` (30.5B total / 3.3B active, 48 MoE layers, 128 experts/layer, top-8, 17.63 GB GGUF Q4_0)

---

## Motivation
In v0.5, keeping 4-bit `W_gate` (`5.06 GiB`) plus non-expert weights (`1.60 GiB`) pinned in RAM left only **450 MB** for the block cache at an **8.1 GB** physical RAM cap (`30.7%` hit rate, `228.5 MB/tok` SSD reads), resulting in a tie with `llama.cpp mmap --no-repack` (**0.99×**, `3.44` vs `3.49 tok/s`). In v0.6 we evaluate 2-bit gate quantization to free ~2.25 GiB of RAM for the hot-block cache at 8.1 GB.

---

## Experiment 1 (Negative): Direct 2-Bit Gate in SwiGLU Compute (`Q2_1_G32`)
We quantized `gates_q4.bin` (`5.06 GiB`, `18 B/32 wt`) to asymmetric 2-bit per-32-weight groups (`Q2_1_G32`, `12 B/32 wt = 3.00 bpw`, `3.38 GiB`, freeing `1.69 GiB`) and used it for both block selection and `out_g = SiLU(W_gate · x)` in SwiGLU compute (`neuronpager/build_gates_q2.py`).

- **Block selection agreement vs Q4_0 (`benchmarks/eval_q2_recall.py`, 7 layers × 16 trials):**
  - Block score Pearson `r = 0.9757 ± 0.0064`
  - Top-50% block recall = **94.68% ± 1.90%**
  - Top-60% block recall = **95.95% ± 1.77%**
- **2,048-token WikiText-2 PPL at `k=1.00` (unpruned):** **10.5373 (+14.02% vs 9.2420)** — **Negative.** While 2-bit gates rank blocks accurately, using 2-bit `W_gate` directly in the SwiGLU product causes severe quality degradation.

---

## Experiment 2: G3 Architecture — 2-Bit RAM Selector (`Q2_1_G64`) + Full Q4_0 Gate on SSD
To eliminate gate quantization error in SwiGLU compute while still freeing RAM for the cache, we built the **G3** layout (`neuronpager/build_g3_npg.py`, enabled via `NP_SSD_HAS_GATE=1`):
- **RAM selector (`gates_q2_g64.bin`):** Asymmetric 2-bit per-64-weight groups (`20 B/64 wt = 2.50 bpw`, **2.812 GiB** — freeing **2.25 GiB** vs `gates_q4.bin`), used **only** to rank candidate blocks.
- **On-disk `.npg` blocks (`experts_g3.npg`, `16.125 GiB`):** Each 32 KB block packs **9 neurons** × `3,456 B` = `[W_gate_q4 (1,152 B), W_up_q4 (1,152 B), W_down_q4 (1,152 B)]` (`86 blocks/expert`). Full Q4_0 SwiGLU math runs on SSD/cached blocks.
- **8.1 GB RAM budget:** Resident weights drop to `~4.8 GiB`, expanding the 8.1 GB block cache **5.8×** from `450 MB` → **`2,600 MB`** (`Max RSS = 7,509 MB` under the 8,100 MB balloon).

### Selector Block Recall vs Q4_0 (9 neurons/block, 86 blocks/expert)
- Block score Pearson `r = 0.9577 ± 0.0092`
- Top-50% block recall = **92.79% ± 2.14%**
- Top-60% block recall = **94.50% ± 2.04%**

### Results Table — 8.1 GB Balloon Cap (Same-Session Alternating, 2 Repeats × 5 Prompts = 10 Runs Each, `-t 8`)

| Config | Selector Bits | Cache (MB) | WikiText-2 PPL (2K tok) | Δ vs 9.242 | Decode (tok/s, mean ± std) | Ratio vs Same-Session `llama.cpp` | TTFT (ms) | Hit % | SSD Read (MB/tok) | Max RSS (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `llama.cpp mmap --no-repack` (8.1 GB, r1+r2) | — | OS mmap | 9.155 | −0.94% | 3.09 ± 0.74 | 1.00× | 9,290 ± 2,295 | — | 223.5 | 8,218 |
| NeuronPager v0.5 Q4 gate, `k=0.50` + FH (8.1 GB, r1+r2) | 4.5 bpw | 450 | **9.364** | **+1.32%** | 3.44 ± 0.54 | 0.99× *(vs 3.49)* | 13,573 | 30.7% | 228.5 | 7,610 |
| **Neg:** Direct `Q2_1_G32` gate in compute, `k=1.00` | 3.0 bpw | 5,000 | 10.537 | +14.02% | *(aborted)* | — | — | — | — | — |
| NeuronPager **G3** `Q2_1_G64` selector, `k=1.00` | 2.5 bpw | 5,000 | **9.242** | **0.00%** | *(parity check)* | — | — | — | — | — |
| NeuronPager **G3** `Q2_1_G64` selector, `k=0.60` + FH0.50 | 2.5 bpw | 2,600 | 9.432 | +2.06% | *(not run)* | — | — | — | — | — |
| **NeuronPager G3 `Q2_1_G64` selector, `k=0.50` + FH0.50 (8.1 GB, r1+r2)** | **2.5 bpw** | **2,600** | **9.416** | **+1.88%** | **3.65 ± 0.50** | **1.18×** | 13,795 ± 4,324 | **68.7%** | **161.6** | **7,509** |

Per-repeat breakdown at 8.1 GB:
- `llama.cpp --no-repack`: r1 = `3.00 tok/s`, r2 = `3.19 tok/s` → **3.09 ± 0.74 tok/s**
- `NeuronPager G3 (k=0.50, FH0.50, 2,600 MB)`: r1 = `3.35 tok/s`, r2 = `3.94 tok/s` → **3.65 ± 0.50 tok/s** (**1.18×**, faster than `llama.cpp` on 9 of 10 prompt runs, at 709 MB lower Max RSS).

---

## Byte-Level SSD Analysis & Why TTFT Regressed

1. **Where the 161.6 MB/tok of SSD reads go in G3:**
   Each 32 KB block in `experts_g3.npg` packs 9 neurons × 3,456 B = 31,104 B payload + 1,664 B alignment padding (5.1%). Out of **161.6 MB/tok** read from SSD:
   - **51.1 MB/tok (31.6%)** is the per-block **Q4_0 `W_gate`** slice,
   - **51.1 MB/tok (31.6%)** is **Q4_0 `W_up`**,
   - **51.1 MB/tok (31.6%)** is **Q4_0 `W_down`**, and
   - **8.2 MB/tok (5.1%)** is 32 KB block padding.

   Because moving `W_gate` onto SSD expands each expert from `55 → 86` blocks (**+56.4%**), the 5.8× larger cache (`450 → 2,600 MB`) and 2.24× higher hit rate (`30.7% → 68.7%`) only cut net SSD reads by **29.3%** vs v0.5 (`228.5 → 161.6 MB/tok`) and **27.7%** vs `llama.cpp` (`223.5 → 161.6 MB/tok`). Combined with computing both the Q2 selector dot product in RAM and the Q4 gate dot product on kept blocks, decode lands at **1.18×** rather than ≥1.5×.

2. **Why TTFT is slower than `llama.cpp` (13.8 s vs 9.3 s):**
   NeuronPager currently prefills prompts **one token at a time** (`qwen3_forward_token` in a loop), issuing `O_DIRECT` misses for every prompt token without batching active experts across the prompt. `llama.cpp` batches prompt tokens so each expert is read from disk at most once per prompt. With G3's +56.4% more blocks per expert, unbatched prefill I/O dominates TTFT. Adding batched prompt prefill (grouping active blocks across prompt tokens before reading SSD) is a straightforward engineering fix.

---

## Honest Verdict on the 8 GB Target (≥1.5× Speedup, ≤+1.5% PPL)
- **NOT MET on either speed or quality.**
  - **Speed:** G3 improved 8.1 GB same-session performance from a tie (**0.99×**) to a reproducible **1.18×** speedup over `llama.cpp` (`3.65 ± 0.50` vs `3.09 ± 0.74 tok/s`, 27.7% less SSD I/O, 709 MB lower RSS), which is a genuine improvement over v0.5 but falls short of the **1.5×** target.
  - **Quality:** G3 eliminates direct gate-quantization loss (`k=1.00` = `9.2420`, `0.00%`), but 92.8% top-50% block recall from the 2.5 bpw `Q2_1_G64` selector pushes `k=0.50 + FH0.50` PPL to **9.416 (+1.88%)** — 0.38 points above the **+1.5%** target (and `k=0.60` to **9.432 / +2.06%**).
  - **Key takeaway:** At 10.1 GB, the original 2-matrix Q4 gate architecture (`experts.smoe`, no gate on SSD) remains our strongest Pareto point (**1.22×** same-session `llama.cpp`, **+0.82% PPL**, **2.25× less SSD I/O**). At 8.1 GB, moving `W_gate` to SSD trades 56% more SSD block volume for 2.25 GiB of cache, capping the speedup at ~1.18×.
