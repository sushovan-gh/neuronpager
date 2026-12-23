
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

#ifdef __AVX512F__
#include <immintrin.h>
#endif

static inline float fp16_to_fp32(uint16_t h) {
#ifdef __F16C__
    return _cvtsh_ss(h);
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) { f = sign; }
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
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
#endif
}

static inline float q4_0_dot_row(const uint8_t *row_bytes, const float *x, int H) {
    int n_groups = H >> 5;
#ifdef __AVX512F__
    __m512 acc = _mm512_setzero_ps();
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m512i bias8 = _mm512_set1_epi32(8);

    for (int g = 0; g < n_groups; g++) {
        const uint8_t *blk = row_bytes + (size_t)g * 18;
        uint16_t sh;
        memcpy(&sh, blk, sizeof(uint16_t));
        __m512 vscale = _mm512_set1_ps(fp16_to_fp32(sh));

        __m128i raw = _mm_loadu_si128((const __m128i *)(blk + 2));
        __m128i lo_b = _mm_and_si128(raw, mask_lo);
        __m128i hi_b = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);

        __m512i lo_i = _mm512_sub_epi32(_mm512_cvtepu8_epi32(lo_b), bias8);
        __m512i hi_i = _mm512_sub_epi32(_mm512_cvtepu8_epi32(hi_b), bias8);

        const float *xg = x + (g << 5);
        __m512 x0 = _mm512_loadu_ps(xg);
        __m512 x1 = _mm512_loadu_ps(xg + 16);

        __m512 p = _mm512_fmadd_ps(_mm512_cvtepi32_ps(lo_i), x0,
                                   _mm512_mul_ps(_mm512_cvtepi32_ps(hi_i), x1));
        acc = _mm512_fmadd_ps(vscale, p, acc);
    }
    return _mm512_reduce_add_ps(acc);
#else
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
#endif
}

static inline void q4_0_axpy_col(const uint8_t *col_bytes, float coeff, float *y, int H) {
    int n_groups = H >> 5;
#ifdef __AVX512F__
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m512i bias8 = _mm512_set1_epi32(8);

    for (int g = 0; g < n_groups; g++) {
        const uint8_t *blk = col_bytes + (size_t)g * 18;
        uint16_t sh;
        memcpy(&sh, blk, sizeof(uint16_t));
        __m512 vscale = _mm512_set1_ps(fp16_to_fp32(sh) * coeff);

        __m128i raw = _mm_loadu_si128((const __m128i *)(blk + 2));
        __m128i lo_b = _mm_and_si128(raw, mask_lo);
        __m128i hi_b = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo);

        __m512i lo_i = _mm512_sub_epi32(_mm512_cvtepu8_epi32(lo_b), bias8);
        __m512i hi_i = _mm512_sub_epi32(_mm512_cvtepu8_epi32(hi_b), bias8);

        float *yg = y + (g << 5);
        __m512 y0 = _mm512_loadu_ps(yg);
        __m512 y1 = _mm512_loadu_ps(yg + 16);

        y0 = _mm512_fmadd_ps(vscale, _mm512_cvtepi32_ps(lo_i), y0);
        y1 = _mm512_fmadd_ps(vscale, _mm512_cvtepi32_ps(hi_i), y1);

        _mm512_storeu_ps(yg, y0);
        _mm512_storeu_ps(yg + 16, y1);
    }
#else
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
#endif
}

static inline float silu_f(float v) {
    return v / (1.0f + expf(-v));
}

void q4_0_matvec(
    const uint8_t *w_q4,
    int out_features,
    int in_features,
    int T,
    const float *x,
    float *y
) {
    size_t row_bytes = (size_t)(in_features >> 5) * 18;
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * in_features;
        float *yt = y + (size_t)t * out_features;
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < out_features; r++) {
            yt[r] = q4_0_dot_row(w_q4 + (size_t)r * row_bytes, xt, in_features);
        }
    }
}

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

int smoe_open_direct(const char *path, int use_direct) {
    int flags = O_RDONLY;
    if (use_direct) flags |= O_DIRECT;
    return open(path, flags);
}

void smoe_close(int fd) {
    if (fd >= 0) close(fd);
}

void *smoe_alloc_aligned(size_t nbytes) {
    void *ptr = NULL;
    if (posix_memalign(&ptr, 4096, nbytes) != 0) return NULL;
    return ptr;
}

void smoe_free_aligned(void *ptr) {
    free(ptr);
}

typedef struct {
    int64_t capacity;
    int64_t block_bytes;
    int64_t total_disk_blks;
    int policy; // 0 = Clock-LRU, 1 = Frequency (LFU-approx)
    uint8_t *pool;
    int32_t *blk_to_slot;
    int32_t *slot_to_blk;
    uint8_t *ref_bit;
    uint16_t *freq_cnt;
    int64_t used;
    int64_t clock_hand;
    int64_t hits;
    int64_t misses;
} BlockCache;

void *smoe_cache_create(int64_t capacity_blocks, int64_t block_bytes, int64_t total_disk_blocks, int policy) {
    BlockCache *c = (BlockCache *)calloc(1, sizeof(BlockCache));
    if (!c) return NULL;
    c->capacity = capacity_blocks;
    c->block_bytes = block_bytes;
    c->total_disk_blks = total_disk_blocks;
    c->policy = policy;
    if (capacity_blocks > 0) {
        if (posix_memalign((void **)&c->pool, 4096, (size_t)capacity_blocks * (size_t)block_bytes) != 0) {
            free(c);
            return NULL;
        }
        c->blk_to_slot = (int32_t *)malloc((size_t)total_disk_blocks * sizeof(int32_t));
        c->slot_to_blk = (int32_t *)malloc((size_t)capacity_blocks * sizeof(int32_t));
        c->ref_bit = (uint8_t *)calloc((size_t)capacity_blocks, sizeof(uint8_t));
        c->freq_cnt = (uint16_t *)calloc((size_t)total_disk_blocks, sizeof(uint16_t));
        if (!c->blk_to_slot || !c->slot_to_blk || !c->ref_bit || !c->freq_cnt) {
            free(c->pool); free(c->blk_to_slot); free(c->slot_to_blk); free(c->ref_bit); free(c->freq_cnt); free(c);
            return NULL;
        }
        memset(c->blk_to_slot, 0xFF, (size_t)total_disk_blocks * sizeof(int32_t));
        memset(c->slot_to_blk, 0xFF, (size_t)capacity_blocks * sizeof(int32_t));
    }
    return c;
}

void smoe_cache_destroy(void *ptr) {
    BlockCache *c = (BlockCache *)ptr;
    if (!c) return;
    free(c->pool);
    free(c->blk_to_slot);
    free(c->slot_to_blk);
    free(c->ref_bit);
    free(c->freq_cnt);
    free(c);
}

void smoe_cache_reset_stats(void *ptr) {
    BlockCache *c = (BlockCache *)ptr;
    if (!c) return;
    c->hits = 0;
    c->misses = 0;
}

void smoe_cache_get_stats(void *ptr, int64_t *out_hits, int64_t *out_misses, int64_t *out_used) {
    BlockCache *c = (BlockCache *)ptr;
    if (!c) { *out_hits = 0; *out_misses = 0; *out_used = 0; return; }
    *out_hits = c->hits;
    *out_misses = c->misses;
    *out_used = c->used;
}

static inline int32_t cache_alloc_slot(BlockCache *c, int32_t disk_blk_id) {
    if (c->capacity <= 0) return -1;
    int32_t existing = c->blk_to_slot[disk_blk_id];
    if (existing >= 0) {
        c->ref_bit[existing] = 1;
        return existing;
    }
    if (c->used < c->capacity) {
        int32_t slot = (int32_t)(c->used++);
        c->slot_to_blk[slot] = disk_blk_id;
        c->blk_to_slot[disk_blk_id] = slot;
        c->ref_bit[slot] = 1;
        return slot;
    }
    if (c->policy == 1) {
        int32_t best_slot = -1;
        uint16_t min_f = 65535;
        for (int s = 0; s < 8; s++) {
            int32_t cand = (int32_t)(c->clock_hand % c->capacity);
            c->clock_hand++;
            int32_t old_blk = c->slot_to_blk[cand];
            uint16_t f = c->freq_cnt[old_blk];
            if (f < min_f) { min_f = f; best_slot = cand; }
        }
        if (c->freq_cnt[disk_blk_id] < min_f) return -1;
        int32_t old_blk = c->slot_to_blk[best_slot];
        c->blk_to_slot[old_blk] = -1;
        c->slot_to_blk[best_slot] = disk_blk_id;
        c->blk_to_slot[disk_blk_id] = best_slot;
        c->ref_bit[best_slot] = 1;
        return best_slot;
    } else {
        while (1) {
            int32_t cand = (int32_t)(c->clock_hand % c->capacity);
            c->clock_hand++;
            if (c->ref_bit[cand] == 0) {
                int32_t old_blk = c->slot_to_blk[cand];
                c->blk_to_slot[old_blk] = -1;
                c->slot_to_blk[cand] = disk_blk_id;
                c->blk_to_slot[disk_blk_id] = cand;
                c->ref_bit[cand] = 1;
                return cand;
            }
            c->ref_bit[cand] = 0;
        }
    }
}

// Pre-warm cache with the first n_hot_per_expert blocks of every expert (sorted hot-first in .smoe)
int64_t smoe_cache_prewarm(
    void *cache_ptr,
    int fd,
    int64_t header_bytes,
    int num_layers,
    int num_experts,
    int blocks_per_expert,
    int n_hot_per_expert
) {
    BlockCache *c = (BlockCache *)cache_ptr;
    if (!c || c->capacity <= 0 || n_hot_per_expert <= 0) return 0;
    if (n_hot_per_expert > blocks_per_expert) n_hot_per_expert = blocks_per_expert;

    int64_t max_load = (int64_t)num_layers * num_experts * n_hot_per_expert;
    if (max_load > c->capacity) max_load = c->capacity;

    int32_t *blks = (int32_t *)malloc((size_t)max_load * sizeof(int32_t));
    int32_t *slots = (int32_t *)malloc((size_t)max_load * sizeof(int32_t));
    int64_t count = 0;

    for (int b = 0; b < n_hot_per_expert && count < max_load; b++) {
        for (int L = 0; L < num_layers && count < max_load; L++) {
            for (int e = 0; e < num_experts && count < max_load; e++) {
                int32_t bid = (L * num_experts + e) * blocks_per_expert + b;
                c->freq_cnt[bid] = (uint16_t)(10 + (n_hot_per_expert - b));
                int32_t slot = cache_alloc_slot(c, bid);
                if (slot >= 0) {
                    blks[count] = bid;
                    slots[count] = slot;
                    count++;
                }
            }
        }
    }

    #pragma omp parallel for schedule(dynamic, 16)
    for (int64_t i = 0; i < count; i++) {
        int64_t off = header_bytes + (int64_t)blks[i] * c->block_bytes;
        uint8_t *dst = c->pool + (size_t)slots[i] * (size_t)c->block_bytes;
        ssize_t nr = pread(fd, dst, (size_t)c->block_bytes, (off_t)off);
        (void)nr;
    }

    free(blks);
    free(slots);
    return count;
}

typedef struct {
    int32_t slot;
    int32_t blk;
    int32_t disk_blk_id;
    int32_t cache_slot;
    int64_t offset;
    float score;
} SelItem;

static int cmp_score_desc(const void *a, const void *b) {
    float sa = ((const SelItem *)a)->score;
    float sb = ((const SelItem *)b)->score;
    return (sb > sa) - (sb < sa);
}

static int cmp_offset_asc(const void *a, const void *b) {
    int64_t oa = ((const SelItem *)a)->offset;
    int64_t ob = ((const SelItem *)b)->offset;
    return (oa > ob) - (oa < ob);
}

int64_t subexpert_cached_forward(
    int fd,
    void *cache_ptr,
    int64_t header_bytes,
    int layer_idx,
    int num_experts,
    int H,
    int I,
    int K,
    int block_bytes,
    int neurons_per_block,
    int blocks_per_expert,
    int k_keep,
    const int32_t *expert_ids,
    const float *x,
    const float *g_all,
    const float *blk_scores,
    const float *router_probs,
    uint8_t *scratch_buf,
    float *y_out
) {
    BlockCache *c = (BlockCache *)cache_ptr;
    int total_blks = K * blocks_per_expert;
    if (k_keep > total_blks) k_keep = total_blks;
    if (k_keep <= 0) {
        memset(y_out, 0, (size_t)H * sizeof(float));
        return 0;
    }

    SelItem items[1024];
    SelItem *cand = (total_blks <= 1024) ? items : (SelItem *)malloc((size_t)total_blks * sizeof(SelItem));
    int n_cand = 0;
    for (int s = 0; s < K; s++) {
        int e = expert_ids[s];
        int32_t base_bid = (layer_idx * num_experts + e) * blocks_per_expert;
        const float *sk = blk_scores + (size_t)s * blocks_per_expert;
        for (int b = 0; b < blocks_per_expert; b++) {
            cand[n_cand].slot = s;
            cand[n_cand].blk = b;
            cand[n_cand].disk_blk_id = base_bid + b;
            cand[n_cand].offset = header_bytes + (int64_t)(base_bid + b) * (int64_t)block_bytes;
            cand[n_cand].score = sk[b];
            cand[n_cand].cache_slot = -1;
            n_cand++;
        }
    }
    if (k_keep < total_blks) {
        qsort(cand, (size_t)total_blks, sizeof(SelItem), cmp_score_desc);
    }

    SelItem hits[1024], misses[1024];
    SelItem *hit_arr = (k_keep <= 1024) ? hits : (SelItem *)malloc((size_t)k_keep * sizeof(SelItem));
    SelItem *miss_arr = (k_keep <= 1024) ? misses : (SelItem *)malloc((size_t)k_keep * sizeof(SelItem));
    int n_hits = 0, n_misses = 0;

    for (int i = 0; i < k_keep; i++) {
        int32_t bid = cand[i].disk_blk_id;
        if (c && c->capacity > 0) {
            if (c->freq_cnt[bid] < 65534) c->freq_cnt[bid]++;
            int32_t cs = c->blk_to_slot[bid];
            if (cs >= 0) {
                c->ref_bit[cs] = 1;
                cand[i].cache_slot = cs;
                hit_arr[n_hits++] = cand[i];
                continue;
            }
        }
        miss_arr[n_misses++] = cand[i];
    }

    if (c) {
        c->hits += n_hits;
        c->misses += n_misses;
    }

    if (n_misses > 1) {
        qsort(miss_arr, (size_t)n_misses, sizeof(SelItem), cmp_offset_asc);
    }
    uint8_t *miss_dst[1024];
    uint8_t **mdst = (n_misses <= 1024) ? miss_dst : (uint8_t **)malloc((size_t)n_misses * sizeof(uint8_t *));
    for (int i = 0; i < n_misses; i++) {
        int32_t cs = (c && c->capacity > 0) ? cache_alloc_slot(c, miss_arr[i].disk_blk_id) : -1;
        if (cs >= 0) {
            mdst[i] = c->pool + (size_t)cs * (size_t)block_bytes;
        } else {
            mdst[i] = scratch_buf + (size_t)i * (size_t)block_bytes;
        }
    }

    size_t row_bytes = (size_t)(H >> 5) * 18;
    size_t neuron_bytes = row_bytes * 2;
    memset(y_out, 0, (size_t)H * sizeof(float));

    int max_t = omp_get_max_threads();
    float *y_tls = (float *)calloc((size_t)max_t * H, sizeof(float));
    int err_flag = 0;

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        float *yloc = y_tls + (size_t)tid * H;

        #pragma omp for schedule(dynamic, 1) nowait
        for (int i = 0; i < n_misses; i++) {
            uint8_t *buf = mdst[i];
            ssize_t nr = pread(fd, buf, (size_t)block_bytes, (off_t)miss_arr[i].offset);
            if (nr != (ssize_t)block_bytes) {
                #pragma omp atomic write
                err_flag = 1;
                continue;
            }
            int s = miss_arr[i].slot;
            int n0 = miss_arr[i].blk * neurons_per_block;
            int cnt = neurons_per_block;
            if (n0 + cnt > I) cnt = I - n0;
            float p = router_probs[s];
            const float *g_slot = g_all + (size_t)s * I;
            for (int m = 0; m < cnt; m++) {
                const uint8_t *nbuf = buf + (size_t)m * neuron_bytes;
                float up_val = q4_0_dot_row(nbuf, x, H);
                float coeff = p * g_slot[n0 + m] * up_val;
                q4_0_axpy_col(nbuf + row_bytes, coeff, yloc, H);
            }
        }

        #pragma omp for schedule(dynamic, 4)
        for (int i = 0; i < n_hits; i++) {
            const uint8_t *buf = c->pool + (size_t)hit_arr[i].cache_slot * (size_t)block_bytes;
            int s = hit_arr[i].slot;
            int n0 = hit_arr[i].blk * neurons_per_block;
            int cnt = neurons_per_block;
            if (n0 + cnt > I) cnt = I - n0;
            float p = router_probs[s];
            const float *g_slot = g_all + (size_t)s * I;
            for (int m = 0; m < cnt; m++) {
                const uint8_t *nbuf = buf + (size_t)m * neuron_bytes;
                float up_val = q4_0_dot_row(nbuf, x, H);
                float coeff = p * g_slot[n0 + m] * up_val;
                q4_0_axpy_col(nbuf + row_bytes, coeff, yloc, H);
            }
        }
    }

    for (int t = 0; t < max_t; t++) {
        const float *yloc = y_tls + (size_t)t * H;
        for (int h = 0; h < H; h++) y_out[h] += yloc[h];
    }
    free(y_tls);
    if (cand != items) free(cand);
    if (hit_arr != hits) free(hit_arr);
    if (miss_arr != misses) free(miss_arr);
    if (mdst != miss_dst) free(mdst);

    if (err_flag) return -2;
    return (int64_t)n_misses * (int64_t)block_bytes;
}

int64_t subexpert_ssd_forward(
    int fd, int H, int I, int K, int block_bytes, int n_selected,
    const int32_t *sel_slot, const int64_t *sel_offset, const int32_t *sel_n0, const int32_t *sel_count,
    const float *x, const float *g_all, const float *router_probs, uint8_t *scratch_buf, float *y_out
) {
    size_t row_bytes = (size_t)(H >> 5) * 18;
    size_t neuron_bytes = row_bytes * 2;
    memset(y_out, 0, (size_t)H * sizeof(float));
    if (n_selected <= 0) return 0;
    int err_flag = 0;
    int max_t = omp_get_max_threads();
    float *y_tls = (float *)calloc((size_t)max_t * H, sizeof(float));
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
            int slot = sel_slot[i], n0 = sel_n0[i], cnt = sel_count[i];
            float p = router_probs[slot];
            const float *g_slot = g_all + (size_t)slot * I;
            for (int m = 0; m < cnt; m++) {
                const uint8_t *nbuf = buf + (size_t)m * neuron_bytes;
                float up_val = q4_0_dot_row(nbuf, x, H);
                float coeff = p * g_slot[n0 + m] * up_val;
                q4_0_axpy_col(nbuf + row_bytes, coeff, yloc, H);
            }
        }
    }
    for (int t = 0; t < max_t; t++) {
        const float *yloc = y_tls + (size_t)t * H;
        for (int h = 0; h < H; h++) y_out[h] += yloc[h];
    }
    free(y_tls);
    return err_flag ? -2 : (int64_t)n_selected * (int64_t)block_bytes;
}

int64_t whole_expert_ssd_forward(
    int fd, int H, int I, int K, int block_bytes, int neurons_per_block, int blocks_per_expert,
    const int64_t *expert_offsets, const float *x, const float *g_all, const float *router_probs,
    uint8_t *scratch_buf, float *y_out
) {
    size_t row_bytes = (size_t)(H >> 5) * 18;
    size_t neuron_bytes = row_bytes * 2;
    size_t exp_bytes = (size_t)blocks_per_expert * (size_t)block_bytes;
    memset(y_out, 0, (size_t)H * sizeof(float));
    int err_flag = 0;
    int max_t = omp_get_max_threads();
    float *y_tls = (float *)calloc((size_t)max_t * H, sizeof(float));
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        float *yloc = y_tls + (size_t)tid * H;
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
        for (int h = 0; h < H; h++) y_out[h] += yloc[h];
    }
    free(y_tls);
    return err_flag ? -2 : (int64_t)K * (int64_t)exp_bytes;
}
