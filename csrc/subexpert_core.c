
#define _GNU_SOURCE
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <stdio.h>
#include <omp.h>

// IEEE 754 fp16 -> fp32 conversion
static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(float));
    return out;
}

// Q4_0 block: 32 weights -> 2-byte fp16 scale + 16 bytes packed nibbles (values in [-8, 7], stored as q + 8)
// Total = 18 bytes per 32 weights.
static inline float q4_0_dot_row(const uint8_t *row_bytes, const float *x, int H) {
    int n_groups = H >> 5; // H / 32
    float sum = 0.0f;
    for (int g = 0; g < n_groups; g++) {
        const uint8_t *blk = row_bytes + (size_t)g * 18;
        uint16_t sh;
        memcpy(&sh, blk, sizeof(uint16_t));
        float scale = fp16_to_fp32(sh);
        const uint8_t *qs = blk + 2;
        const float *xg = x + (g << 5);
        float gsum = 0.0f;
        for (int j = 0; j < 16; j++) {
            uint8_t b = qs[j];
            int q0 = (int)(b & 0x0F) - 8;
            int q1 = (int)(b >> 4) - 8;
            gsum += (float)q0 * xg[j] + (float)q1 * xg[j + 16];
        }
        sum += scale * gsum;
    }
    return sum;
}

// Accumulate: y[0..H-1] += coeff * dequant(col_bytes[0..H-1])
static inline void q4_0_axpy_col(const uint8_t *col_bytes, float coeff, float *y, int H) {
    int n_groups = H >> 5;
    for (int g = 0; g < n_groups; g++) {
        const uint8_t *blk = col_bytes + (size_t)g * 18;
        uint16_t sh;
        memcpy(&sh, blk, sizeof(uint16_t));
        float scale = fp16_to_fp32(sh) * coeff;
        const uint8_t *qs = blk + 2;
        float *yg = y + (g << 5);
        for (int j = 0; j < 16; j++) {
            uint8_t b = qs[j];
            int q0 = (int)(b & 0x0F) - 8;
            int q1 = (int)(b >> 4) - 8;
            yg[j]      += scale * (float)q0;
            yg[j + 16] += scale * (float)q1;
        }
    }
}

static inline float silu_f(float v) {
    return v / (1.0f + expf(-v));
}

// Compute SiLU(x @ W_gate[e]^T) for K routed experts in parallel.
// gate_base: pointer to layer's Q4_0 W_gate buffer of shape [E, I, row_bytes]
// expert_ids: [K]
// x: [H]
// out_g: [K, I] (SiLU gate activations)
// out_blk_scores: [K, blocks_per_expert] (router_prob[k] * L2_norm(g_block))
void q4_gate_score_batch(
    const uint8_t *gate_base,
    const float *alpha_base,
    int I,
    int H,
    int K,
    const int32_t *expert_ids,
    const float *router_probs,
    const float *x,
    int neurons_per_block,
    int blocks_per_expert,
    float *out_g,
    float *out_blk_scores
) {
    size_t row_bytes = (size_t)(H >> 5) * 18;
    size_t expert_bytes = (size_t)I * row_bytes;

    #pragma omp parallel for schedule(static)
    for (int task = 0; task < K * I; task++) {
        int k = task / I;
        int n = task % I;
        int e = expert_ids[k];
        const uint8_t *row = gate_base + (size_t)e * expert_bytes + (size_t)n * row_bytes;
        float dot = q4_0_dot_row(row, x, H);
        out_g[(size_t)k * I + n] = silu_f(dot);
    }

    // Compute per-block L2 importance scores weighted by router_probs[k] and neuron alpha (||W_down|| * u_rms)
    for (int k = 0; k < K; k++) {
        float p = router_probs[k];
        int e = expert_ids[k];
        const float *gk = out_g + (size_t)k * I;
        const float *ak = alpha_base ? (alpha_base + (size_t)e * I) : NULL;
        float *sk = out_blk_scores + (size_t)k * blocks_per_expert;
        for (int b = 0; b < blocks_per_expert; b++) {
            int n0 = b * neurons_per_block;
            int n1 = n0 + neurons_per_block;
            if (n1 > I) n1 = I;
            float sq = 0.0f;
            for (int n = n0; n < n1; n++) {
                float w = ak ? (gk[n] * ak[n]) : gk[n];
                sq += w * w;
            }
            sk[b] = p * sqrtf(sq);
        }
    }
}

// Open file with O_DIRECT (or fallback if unsupported)
int smoe_open_direct(const char *path, int use_direct) {
    int flags = O_RDONLY;
    if (use_direct) flags |= O_DIRECT;
    return open(path, flags);
}

void smoe_close(int fd) {
    if (fd >= 0) close(fd);
}

// Read selected 32KB neuron-bundle blocks via parallel O_DIRECT pread and compute fused SwiGLU up+down!
// Each selected block i has:
//   sel_slot[i]   in [0..K-1]
//   sel_offset[i] byte offset in .smoe file (multiple of 32768)
//   sel_n0[i]     starting neuron index in [0..I-1]
//   sel_count[i]  number of valid neurons in this block (<= neurons_per_block)
// scratch_buf: aligned buffer of size >= max_blocks * block_bytes (4096-byte aligned!)
// Returns total bytes read (or <0 on error).
int64_t subexpert_ssd_forward(
    int fd,
    int H,
    int I,
    int K,
    int block_bytes,
    int n_selected,
    const int32_t *sel_slot,
    const int64_t *sel_offset,
    const int32_t *sel_n0,
    const int32_t *sel_count,
    const float *x,
    const float *g_all,        // [K, I]
    const float *router_probs, // [K]
    uint8_t *scratch_buf,      // 4096-aligned, size >= n_selected * block_bytes
    float *y_out               // [H], zeroed inside
) {
    size_t row_bytes = (size_t)(H >> 5) * 18;
    size_t neuron_bytes = row_bytes * 2; // W_up[n] + W_down[:, n]
    memset(y_out, 0, (size_t)H * sizeof(float));
    if (n_selected <= 0) return 0;

    int err_flag = 0;
    int max_t = omp_get_max_threads();
    float *y_tls = (float *)calloc((size_t)max_t * H, sizeof(float));
    if (!y_tls) return -1;

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        float *yloc = y_tls + (size_t)tid * H;

        #pragma omp for schedule(dynamic, 4)
        for (int i = 0; i < n_selected; i++) {
            uint8_t *buf = scratch_buf + (size_t)i * block_bytes;
            ssize_t nr = pread(fd, buf, (size_t)block_bytes, (off_t)sel_offset[i]);
            if (nr != (ssize_t)block_bytes) {
                #pragma omp atomic write
                err_flag = 1;
                continue;
            }
            int slot = sel_slot[i];
            int n0 = sel_n0[i];
            int cnt = sel_count[i];
            float p = router_probs[slot];
            const float *g_slot = g_all + (size_t)slot * I;

            for (int m = 0; m < cnt; m++) {
                const uint8_t *nbuf = buf + (size_t)m * neuron_bytes;
                const uint8_t *up_row = nbuf;
                const uint8_t *down_col = nbuf + row_bytes;
                float up_val = q4_0_dot_row(up_row, x, H);
                float coeff = p * g_slot[n0 + m] * up_val;
                q4_0_axpy_col(down_col, coeff, yloc, H);
            }
        }
    }

    for (int t = 0; t < max_t; t++) {
        const float *yloc = y_tls + (size_t)t * H;
        for (int h = 0; h < H; h++) {
            y_out[h] += yloc[h];
        }
    }
    free(y_tls);
    if (err_flag) return -2;
    return (int64_t)n_selected * (int64_t)block_bytes;
}

// Whole-Expert O_DIRECT baseline: reads all K contiguous experts (blocks_per_expert * block_bytes each)
// in K large contiguous pread calls (one per expert, parallelized across OpenMP threads) and computes full SwiGLU!
int64_t whole_expert_ssd_forward(
    int fd,
    int H,
    int I,
    int K,
    int block_bytes,
    int neurons_per_block,
    int blocks_per_expert,
    const int64_t *expert_offsets, // [K] byte offset of each expert in .smoe
    const float *x,
    const float *g_all,            // [K, I]
    const float *router_probs,     // [K]
    uint8_t *scratch_buf,          // 4096-aligned, size >= K * blocks_per_expert * block_bytes
    float *y_out                   // [H]
) {
    size_t row_bytes = (size_t)(H >> 5) * 18;
    size_t neuron_bytes = row_bytes * 2;
    size_t exp_bytes = (size_t)blocks_per_expert * (size_t)block_bytes;
    memset(y_out, 0, (size_t)H * sizeof(float));

    int err_flag = 0;
    int max_t = omp_get_max_threads();
    float *y_tls = (float *)calloc((size_t)max_t * H, sizeof(float));
    if (!y_tls) return -1;

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        float *yloc = y_tls + (size_t)tid * H;

        // Read each whole expert contiguously in parallel across threads
        #pragma omp for schedule(dynamic, 1)
        for (int k = 0; k < K; k++) {
            uint8_t *ebuf = scratch_buf + (size_t)k * exp_bytes;
            size_t done = 0;
            while (done < exp_bytes) {
                ssize_t nr = pread(fd, ebuf + done, exp_bytes - done, (off_t)(expert_offsets[k] + (int64_t)done));
                if (nr <= 0) {
                    #pragma omp atomic write
                    err_flag = 1;
                    break;
                }
                done += (size_t)nr;
            }
            if (done != exp_bytes) continue;

            float p = router_probs[k];
            const float *g_slot = g_all + (size_t)k * I;
            for (int b = 0; b < blocks_per_expert; b++) {
                const uint8_t *buf = ebuf + (size_t)b * block_bytes;
                int n0 = b * neurons_per_block;
                int cnt = neurons_per_block;
                if (n0 + cnt > I) cnt = I - n0;
                for (int m = 0; m < cnt; m++) {
                    const uint8_t *nbuf = buf + (size_t)m * neuron_bytes;
                    float up_val = q4_0_dot_row(nbuf, x, H);
                    float coeff = p * g_slot[n0 + m] * up_val;
                    q4_0_axpy_col(nbuf + row_bytes, coeff, yloc, H);
                }
            }
        }
    }

    for (int t = 0; t < max_t; t++) {
        const float *yloc = y_tls + (size_t)t * H;
        for (int h = 0; h < H; h++) {
            y_out[h] += yloc[h];
        }
    }
    free(y_tls);
    if (err_flag) return -2;
    return (int64_t)K * (int64_t)exp_bytes;
}

// Allocate 4096-byte aligned memory for O_DIRECT
void *smoe_alloc_aligned(size_t nbytes) {
    void *ptr = NULL;
    if (posix_memalign(&ptr, 4096, nbytes) != 0) return NULL;
    return ptr;
}

void smoe_free_aligned(void *ptr) {
    free(ptr);
}
