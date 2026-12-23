# SubExpert-SSD v0.2 Results — OLMoE-1B-7B (Co-Activation Clustered + Alpha Scoring + Adaptive Budgets)

**Model:** `allenai/OLMoE-1B-7B-0924` (6.92B total, 1.3B active, 16L, 64E, top-8, Q4_0)  
**Calibration:** 512 tokens from WikiText-2 **train** split (strictly disjoint from eval). Greedy co-activation clustering into 32 KB blocks (14 neurons/block), `alpha = ||W_down||_2 * u_rms` (4.0 MB RAM), and water-filling per-layer budgets.  
**Eval:** 70-token prompt TTFT, 32-token decode (2 trials), WikiText-2 **test** PPL over **1,024 tokens** (4×256 chunks, identical tokenization across Whole-Expert Q4_0 reference and all SubExpert-SSD budgets).  

| Method | Eff. Keep | Decode (tok/s) | TTFT (ms) | Peak RSS (MB) | SSD (MB/tok) | `/proc/io` (MB/tok) | PPL (1024 tok) | ΔPPL vs Q4_0 Ref |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp (mmap, Q4_0, in RAM) | 100.0% | 62.83 | 335.3 | 7503 | 0.0 | 0.0 | 9.485 | — |
| llama.cpp (dio, Q4_0, in RAM) | 100.0% | 60.07 | 359.8 | 3825 | 0.0 | 0.0 | 9.436 | — |
| Whole-Expert O_DIRECT (100% ref) | 100.0% | 3.97 | 15118.8 | 2509 | 296.0 | 296.1 | 13.392 | +0.00% |
| SubExpert-SSD v2 adaptive k=0.70 | 70.0% | 4.03 | 14657.1 | 2510 | 207.2 | 207.2 | 13.968 | +4.30% |
| SubExpert-SSD v2 adaptive k=0.50 | 50.0% | 5.21 | 10985.7 | 2511 | 148.0 | 148.0 | 14.682 | +9.63% |
| SubExpert-SSD v2 adaptive k=0.35 | 35.0% | 6.54 | 8403.8 | 2514 | 103.5 | 103.5 | 16.830 | +25.67% |
| SubExpert-SSD v2 adaptive k=0.25 | 25.0% | 7.73 | 6763.3 | 2514 | 74.0 | 74.0 | 20.630 | +54.05% |
