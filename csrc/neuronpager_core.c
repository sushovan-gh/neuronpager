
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
        else { exp = 1; while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; } mant &= 0x03FFu; f = sign | ((exp + 127 - 15) << 23) | (mant << 13); }
    } else if (exp == 31) { f = sign | 0x7F800000u | (mant << 13); }
    else { f = sign | ((exp + 127 - 15) << 23) | (mant << 13); }
    float out; memcpy(&out, &f, sizeof(float)); return out;
#endif
}

// Fast 512-bit AVX-512F Q4_0 dot product (ZERO inner horizontal reductions, 2x unrolled accumulators!)
static inline float q4_0_dot_row(const uint8_t *row_bytes, const float *x, int H) {
    int n_groups = H >> 5;
#ifdef __AVX512F__
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m512i bias8 = _mm512_set1_epi32(8);

    int g = 0;
    for (; g + 1 < n_groups; g += 2) {
        const uint8_t *b0 = row_bytes + (size_t)g * 18;
        const uint8_t *b1 = b0 + 18;
        uint16_t s0, s1;
        memcpy(&s0, b0, 2); memcpy(&s1, b1, 2);
        __m512 vs0 = _mm512_set1_ps(fp16_to_fp32(s0));
        __m512 vs1 = _mm512_set1_ps(fp16_to_fp32(s1));

        __m128i r0 = _mm_loadu_si128((const __m128i *)(b0 + 2));
        __m128i r1 = _mm_loadu_si128((const __m128i *)(b1 + 2));

        __m512i lo0 = _mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(r0, mask_lo)), bias8);
        __m512i hi0 = _mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(r0, 4), mask_lo)), bias8);
        __m512i lo1 = _mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(r1, mask_lo)), bias8);
        __m512i hi1 = _mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(r1, 4), mask_lo)), bias8);

        const float *x0 = x + (g << 5);
        const float *x1 = x0 + 32;
        __m512 p0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(lo0), _mm512_loadu_ps(x0),
                                    _mm512_mul_ps(_mm512_cvtepi32_ps(hi0), _mm512_loadu_ps(x0 + 16)));
        __m512 p1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(lo1), _mm512_loadu_ps(x1),
                                    _mm512_mul_ps(_mm512_cvtepi32_ps(hi1), _mm512_loadu_ps(x1 + 16)));
        acc0 = _mm512_fmadd_ps(vs0, p0, acc0);
        acc1 = _mm512_fmadd_ps(vs1, p1, acc1);
    }
    for (; g < n_groups; g++) {
        const uint8_t *blk = row_bytes + (size_t)g * 18;
        uint16_t sh; memcpy(&sh, blk, 2);
        __m512 vscale = _mm512_set1_ps(fp16_to_fp32(sh));
        __m128i raw = _mm_loadu_si128((const __m128i *)(blk + 2));
        __m512i lo_i = _mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(raw, mask_lo)), bias8);
        __m512i hi_i = _mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo)), bias8);
        const float *xg = x + (g << 5);
        __m512 p = _mm512_fmadd_ps(_mm512_cvtepi32_ps(lo_i), _mm512_loadu_ps(xg),
                                   _mm512_mul_ps(_mm512_cvtepi32_ps(hi_i), _mm512_loadu_ps(xg + 16)));
        acc0 = _mm512_fmadd_ps(vscale, p, acc0);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#else
    float sum = 0.0f;
    for (int g = 0; g < n_groups; g++) {
        const uint8_t *blk = row_bytes + (size_t)g * 18;
        uint16_t sh; memcpy(&sh, blk, 2);
        float scale = fp16_to_fp32(sh);
        const uint8_t *qs = blk + 2;
        const float *xg = x + (g << 5);
        float gsum = 0.0f;
        for (int j = 0; j < 16; j++) {
            uint8_t b = qs[j];
            gsum += (float)((int)(b & 0x0F) - 8) * xg[j] + (float)((int)(b >> 4) - 8) * xg[j + 16];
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
        uint16_t sh; memcpy(&sh, blk, 2);
        __m512 vscale = _mm512_set1_ps(fp16_to_fp32(sh) * coeff);
        __m128i raw = _mm_loadu_si128((const __m128i *)(blk + 2));
        __m512i lo_i = _mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(raw, mask_lo)), bias8);
        __m512i hi_i = _mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo)), bias8);
        float *yg = y + (g << 5);
        _mm512_storeu_ps(yg,      _mm512_fmadd_ps(vscale, _mm512_cvtepi32_ps(lo_i), _mm512_loadu_ps(yg)));
        _mm512_storeu_ps(yg + 16, _mm512_fmadd_ps(vscale, _mm512_cvtepi32_ps(hi_i), _mm512_loadu_ps(yg + 16)));
    }
#else
    for (int g = 0; g < n_groups; g++) {
        const uint8_t *blk = col_bytes + (size_t)g * 18;
        uint16_t sh; memcpy(&sh, blk, 2);
        float scale = fp16_to_fp32(sh) * coeff;
        const uint8_t *qs = blk + 2;
        float *yg = y + (g << 5);
        for (int j = 0; j < 16; j++) {
            uint8_t b = qs[j];
            yg[j] += scale * (float)((int)(b & 0x0F) - 8);
            yg[j + 16] += scale * (float)((int)(b >> 4) - 8);
        }
    }
#endif
}

static inline float silu_f(float v) { return v / (1.0f + expf(-v)); }

void q4_0_matvec(const uint8_t *w_q4, int out_features, int in_features, int T, const float *x, float *y) {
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
    const uint8_t *gate_base, const float *alpha_base, int I, int H, int K,
    const int32_t *expert_ids, const float *router_probs, const float *x,
    int neurons_per_block, int blocks_per_expert, float *out_g, float *out_blk_scores
) {
    size_t row_bytes = (size_t)(H >> 5) * 18;
    size_t expert_bytes = (size_t)I * row_bytes;

    #pragma omp parallel for schedule(static)
    for (int task = 0; task < K * I; task++) {
        int k = task / I;
        int n = task % I;
        int e = expert_ids[k];
        const uint8_t *row = gate_base + (size_t)e * expert_bytes + (size_t)n * row_bytes;
        out_g[(size_t)k * I + n] = silu_f(q4_0_dot_row(row, x, H));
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
            for (int n = n0; n < n1; n++) { float w = ak ? (gk[n] * ak[n]) : gk[n]; sq += w * w; }
            sk[b] = p * sqrtf(sq);
        }
    }
}


// Vectorized Q2_1_G32 dot product: 12 bytes per 32 weights (2B fp16 d, 2B fp16 m, 8B packed 2-bit quants)
static inline float q2_1_dot_row(const uint8_t *row, const float *x, int H) {
    int n_groups = H >> 5;
#ifdef __AVX2__
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    const __m128i mask3 = _mm_set1_epi8(0x03);
    for (int g = 0; g < n_groups; g++) {
        const uint8_t *blk = row + (size_t)g * 12;
        uint16_t dh, mh;
        memcpy(&dh, blk, 2);
        memcpy(&mh, blk + 2, 2);
        __m256 vd = _mm256_set1_ps(fp16_to_fp32(dh));
        __m256 vm = _mm256_set1_ps(fp16_to_fp32(mh));
        __m128i raw = _mm_loadl_epi64((const __m128i *)(blk + 4));
        const float *xg = x + (g << 5);
        __m256 v0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(raw, mask3)));
        __m256 v1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 2), mask3)));
        __m256 v2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 4), mask3)));
        __m256 v3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 6), mask3)));
        acc0 = _mm256_fmadd_ps(_mm256_fmadd_ps(v0, vd, vm), _mm256_loadu_ps(xg),      acc0);
        acc1 = _mm256_fmadd_ps(_mm256_fmadd_ps(v1, vd, vm), _mm256_loadu_ps(xg + 8),  acc1);
        acc0 = _mm256_fmadd_ps(_mm256_fmadd_ps(v2, vd, vm), _mm256_loadu_ps(xg + 16), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_fmadd_ps(v3, vd, vm), _mm256_loadu_ps(xg + 24), acc1);
    }
    __m256 sum8 = _mm256_add_ps(acc0, acc1);
    __m128 hi = _mm256_extractf128_ps(sum8, 1);
    __m128 lo = _mm256_castps256_ps128(sum8);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    return _mm_cvtss_f32(s1);
#else
    float acc = 0.0f;
    for (int g = 0; g < n_groups; g++) {
        const uint8_t *blk = row + (size_t)g * 12;
        uint16_t dh, mh; memcpy(&dh, blk, 2); memcpy(&mh, blk + 2, 2);
        float d = fp16_to_fp32(dh), m = fp16_to_fp32(mh);
        const uint8_t *qs = blk + 4;
        const float *xg = x + (g << 5);
        for (int j = 0; j < 8; j++) {
            uint8_t b = qs[j];
            acc += (d * (float)((b >> 0) & 3) + m) * xg[j];
            acc += (d * (float)((b >> 2) & 3) + m) * xg[j + 8];
            acc += (d * (float)((b >> 4) & 3) + m) * xg[j + 16];
            acc += (d * (float)((b >> 6) & 3) + m) * xg[j + 24];
        }
    }
    return acc;
#endif
}

void q2_gate_score_batch(
    const uint8_t *gate_base, const float *alpha_base, int I, int H, int K,
    const int32_t *expert_ids, const float *router_probs, const float *x,
    int neurons_per_block, int blocks_per_expert, float *out_g, float *out_blk_scores
) {
    size_t row_bytes = (size_t)(H >> 5) * 12;
    size_t expert_bytes = (size_t)I * row_bytes;

    #pragma omp parallel for schedule(static)
    for (int task = 0; task < K * I; task++) {
        int k = task / I;
        int n = task % I;
        int e = expert_ids[k];
        const uint8_t *row = gate_base + (size_t)e * expert_bytes + (size_t)n * row_bytes;
        out_g[(size_t)k * I + n] = silu_f(q2_1_dot_row(row, x, H));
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
            for (int n = n0; n < n1; n++) { float w = ak ? (gk[n] * ak[n]) : gk[n]; sq += w * w; }
            sk[b] = p * sqrtf(sq);
        }
    }
}

int smoe_open_direct(const char *path, int use_direct) {
    int flags = O_RDONLY;
    if (use_direct) flags |= O_DIRECT;
    return open(path, flags);
}
void smoe_close(int fd) { if (fd >= 0) close(fd); }
void *smoe_alloc_aligned(size_t nbytes) { void *ptr = NULL; return (posix_memalign(&ptr, 4096, nbytes) == 0) ? ptr : NULL; }
void smoe_free_aligned(void *ptr) { free(ptr); }

typedef struct {
    int64_t capacity, block_bytes, total_disk_blks;
    int policy;
    uint8_t *pool;
    int32_t *blk_to_slot, *slot_to_blk;
    uint8_t *ref_bit;
    uint16_t *freq_cnt;
    int64_t used, clock_hand, hits, misses;
} BlockCache;

void *smoe_cache_create(int64_t capacity_blocks, int64_t block_bytes, int64_t total_disk_blocks, int policy) {
    BlockCache *c = (BlockCache *)calloc(1, sizeof(BlockCache));
    if (!c) return NULL;
    c->capacity = capacity_blocks; c->block_bytes = block_bytes; c->total_disk_blks = total_disk_blocks; c->policy = policy;
    if (capacity_blocks > 0) {
        if (posix_memalign((void **)&c->pool, 4096, (size_t)capacity_blocks * (size_t)block_bytes) != 0) { free(c); return NULL; }
        c->blk_to_slot = (int32_t *)malloc((size_t)total_disk_blocks * sizeof(int32_t));
        c->slot_to_blk = (int32_t *)malloc((size_t)capacity_blocks * sizeof(int32_t));
        c->ref_bit = (uint8_t *)calloc((size_t)capacity_blocks, sizeof(uint8_t));
        c->freq_cnt = (uint16_t *)calloc((size_t)total_disk_blocks, sizeof(uint16_t));
        memset(c->blk_to_slot, 0xFF, (size_t)total_disk_blocks * sizeof(int32_t));
        memset(c->slot_to_blk, 0xFF, (size_t)capacity_blocks * sizeof(int32_t));
    }
    return c;
}
void smoe_cache_destroy(void *ptr) {
    BlockCache *c = (BlockCache *)ptr; if (!c) return;
    free(c->pool); free(c->blk_to_slot); free(c->slot_to_blk); free(c->ref_bit); free(c->freq_cnt); free(c);
}
void smoe_cache_reset_stats(void *ptr) { BlockCache *c = (BlockCache *)ptr; if (c) { c->hits = 0; c->misses = 0; } }
void smoe_cache_get_stats(void *ptr, int64_t *h, int64_t *m, int64_t *u) {
    BlockCache *c = (BlockCache *)ptr;
    if (!c) { *h = *m = *u = 0; return; }
    *h = c->hits; *m = c->misses; *u = c->used;
}

static inline int32_t cache_alloc_slot(BlockCache *c, int32_t disk_blk_id) {
    if (c->capacity <= 0) return -1;
    int32_t existing = c->blk_to_slot[disk_blk_id];
    if (existing >= 0) { c->ref_bit[existing] = 1; return existing; }
    if (c->used < c->capacity) {
        int32_t slot = (int32_t)(c->used++);
        c->slot_to_blk[slot] = disk_blk_id; c->blk_to_slot[disk_blk_id] = slot; c->ref_bit[slot] = 1;
        return slot;
    }
    if (c->policy == 1) {
        int32_t best_slot = -1; uint16_t min_f = 65535;
        for (int s = 0; s < 8; s++) {
            int32_t cand = (int32_t)(c->clock_hand % c->capacity); c->clock_hand++;
            uint16_t f = c->freq_cnt[c->slot_to_blk[cand]];
            if (f < min_f) { min_f = f; best_slot = cand; }
        }
        if (c->freq_cnt[disk_blk_id] < min_f) return -1;
        c->blk_to_slot[c->slot_to_blk[best_slot]] = -1;
        c->slot_to_blk[best_slot] = disk_blk_id; c->blk_to_slot[disk_blk_id] = best_slot; c->ref_bit[best_slot] = 1;
        return best_slot;
    } else {
        while (1) {
            int32_t cand = (int32_t)(c->clock_hand % c->capacity); c->clock_hand++;
            if (c->ref_bit[cand] == 0) {
                c->blk_to_slot[c->slot_to_blk[cand]] = -1;
                c->slot_to_blk[cand] = disk_blk_id; c->blk_to_slot[disk_blk_id] = cand; c->ref_bit[cand] = 1;
                return cand;
            }
            c->ref_bit[cand] = 0;
        }
    }
}

int64_t smoe_cache_prewarm(void *cache_ptr, int fd, int64_t header_bytes, int num_layers, int num_experts, int blocks_per_expert, int n_hot_per_expert) {
    BlockCache *c = (BlockCache *)cache_ptr;
    if (!c || c->capacity <= 0 || n_hot_per_expert <= 0) return 0;
    if (n_hot_per_expert > blocks_per_expert) n_hot_per_expert = blocks_per_expert;
    int64_t max_load = (int64_t)num_layers * num_experts * n_hot_per_expert;
    if (max_load > c->capacity) max_load = c->capacity;
    int32_t *blks = (int32_t *)malloc((size_t)max_load * sizeof(int32_t));
    int32_t *slots = (int32_t *)malloc((size_t)max_load * sizeof(int32_t));
    int64_t count = 0;
    for (int b = 0; b < n_hot_per_expert && count < max_load; b++)
        for (int L = 0; L < num_layers && count < max_load; L++)
            for (int e = 0; e < num_experts && count < max_load; e++) {
                int32_t bid = (L * num_experts + e) * blocks_per_expert + b;
                c->freq_cnt[bid] = (uint16_t)(10 + (n_hot_per_expert - b));
                int32_t slot = cache_alloc_slot(c, bid);
                if (slot >= 0) { blks[count] = bid; slots[count] = slot; count++; }
            }
    #pragma omp parallel for schedule(dynamic, 16)
    for (int64_t i = 0; i < count; i++) {
        ssize_t nr = pread(fd, c->pool + (size_t)slots[i] * (size_t)c->block_bytes, (size_t)c->block_bytes, (off_t)(header_bytes + (int64_t)blks[i] * c->block_bytes));
        (void)nr;
    }
    free(blks); free(slots); return count;
}

typedef struct { int32_t slot, blk, disk_blk_id, cache_slot; int64_t offset; float score; } SelItem;
static int cmp_score_desc(const void *a, const void *b) { float sa = ((const SelItem *)a)->score, sb = ((const SelItem *)b)->score; return (sb > sa) - (sb < sa); }
static int cmp_offset_asc(const void *a, const void *b) { int64_t oa = ((const SelItem *)a)->offset, ob = ((const SelItem *)b)->offset; return (oa > ob) - (oa < ob); }

static float *g_ytls_buf = NULL;
static size_t g_ytls_cap = 0;
static float *get_ytls(int max_t, int H) {
    size_t need = (size_t)max_t * (size_t)H;
    if (need > g_ytls_cap) { free(g_ytls_buf); g_ytls_buf = (float *)malloc(need * sizeof(float)); g_ytls_cap = need; }
    memset(g_ytls_buf, 0, need * sizeof(float));
    return g_ytls_buf;
}

int64_t subexpert_cached_forward(
    int fd, void *cache_ptr, int64_t header_bytes, int layer_idx, int num_experts,
    int H, int I, int K, int block_bytes, int neurons_per_block, int blocks_per_expert, int k_keep,
    const int32_t *expert_ids, const float *x, const float *g_all, const float *blk_scores,
    const float *router_probs, uint8_t *scratch_buf, float *y_out
) {
    BlockCache *c = (BlockCache *)cache_ptr;
    int total_blks = K * blocks_per_expert;
    if (k_keep > total_blks) k_keep = total_blks;
    if (k_keep <= 0) { memset(y_out, 0, (size_t)H * sizeof(float)); return 0; }

    SelItem items[1024];
    SelItem *cand = (total_blks <= 1024) ? items : (SelItem *)malloc((size_t)total_blks * sizeof(SelItem));
    int n_cand = 0;
    for (int s = 0; s < K; s++) {
        int e = expert_ids[s];
        int32_t base_bid = (layer_idx * num_experts + e) * blocks_per_expert;
        const float *sk = blk_scores + (size_t)s * blocks_per_expert;
        for (int b = 0; b < blocks_per_expert; b++) {
            cand[n_cand].slot = s; cand[n_cand].blk = b; cand[n_cand].disk_blk_id = base_bid + b;
            cand[n_cand].offset = header_bytes + (int64_t)(base_bid + b) * (int64_t)block_bytes;
            cand[n_cand].score = sk[b]; cand[n_cand].cache_slot = -1;
            n_cand++;
        }
    }
    if (k_keep < total_blks) qsort(cand, (size_t)total_blks, sizeof(SelItem), cmp_score_desc);

    SelItem hits[1024], misses[1024];
    SelItem *hit_arr = (total_blks <= 1024) ? hits : (SelItem *)malloc((size_t)total_blks * sizeof(SelItem));
    SelItem *miss_arr = (k_keep <= 1024) ? misses : (SelItem *)malloc((size_t)k_keep * sizeof(SelItem));
    int n_hits = 0, n_misses = 0;
    for (int i = 0; i < k_keep; i++) {
        int32_t bid = cand[i].disk_blk_id;
        if (c && c->capacity > 0) {
            if (c->freq_cnt[bid] < 65534) c->freq_cnt[bid]++;
            int32_t cs = c->blk_to_slot[bid];
            if (cs >= 0) { c->ref_bit[cs] = 1; cand[i].cache_slot = cs; hit_arr[n_hits++] = cand[i]; continue; }
        }
        miss_arr[n_misses++] = cand[i];
    }
    if (c) { c->hits += n_hits; c->misses += n_misses; }

    if (n_misses > 1) qsort(miss_arr, (size_t)n_misses, sizeof(SelItem), cmp_offset_asc);
    uint8_t *miss_dst[1024];
    uint8_t **mdst = (n_misses <= 1024) ? miss_dst : (uint8_t **)malloc((size_t)n_misses * sizeof(uint8_t *));
    for (int i = 0; i < n_misses; i++) {
        int32_t cs = (c && c->capacity > 0) ? cache_alloc_slot(c, miss_arr[i].disk_blk_id) : -1;
        mdst[i] = (cs >= 0) ? (c->pool + (size_t)cs * (size_t)block_bytes) : (scratch_buf + (size_t)i * (size_t)block_bytes);
    }
    /* Zero-I/O Cache-Resident Tail Inclusion (SMOE_FREE_HITS=1): include any pruned tail block
       that is already resident in RAM cache AFTER miss allocations (zero extra SSD I/O, zero LRU distortion). */
    static int g_free_hits = -1;
    static float g_free_hits_max = -1.0f;
    if (g_free_hits < 0) {
        const char *e = getenv("NP_FREE_HITS"); if (!e) e = getenv("SMOE_FREE_HITS"); g_free_hits = (e && e[0] == '1') ? 1 : 0;
        const char *em = getenv("NP_FREE_HITS_MAX"); if (!em) em = getenv("SMOE_FREE_HITS_MAX"); g_free_hits_max = (em && em[0]) ? (float)atof(em) : -1.0f;
    }
    if (g_free_hits && c && c->capacity > 0 && k_keep < total_blks) {
        int max_extra = (g_free_hits_max >= 0.0f) ? (int)(k_keep * g_free_hits_max + 0.5f) : (total_blks - k_keep);
        int added = 0;
        for (int i = k_keep; i < total_blks && added < max_extra; i++) {
            int32_t cs = c->blk_to_slot[cand[i].disk_blk_id];
            if (cs >= 0) { cand[i].cache_slot = cs; hit_arr[n_hits++] = cand[i]; added++; }
        }
    }

    size_t row_bytes = (size_t)(H >> 5) * 18;
    size_t neuron_bytes = row_bytes * 2;
    memset(y_out, 0, (size_t)H * sizeof(float));

    int max_t = omp_get_max_threads();
    float *y_tls = get_ytls(max_t, H);
    int err_flag = 0;

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        float *yloc = y_tls + (size_t)tid * H;

        #pragma omp for schedule(dynamic, 1) nowait
        for (int i = 0; i < n_misses; i++) {
            uint8_t *buf = mdst[i];
            if (pread(fd, buf, (size_t)block_bytes, (off_t)miss_arr[i].offset) != (ssize_t)block_bytes) {
                #pragma omp atomic write
                err_flag = 1;
                continue;
            }
            int s = miss_arr[i].slot, n0 = miss_arr[i].blk * neurons_per_block, cnt = neurons_per_block;
            if (n0 + cnt > I) cnt = I - n0;
            float p = router_probs[s]; const float *g_slot = g_all + (size_t)s * I;
            for (int m = 0; m < cnt; m++) {
                const uint8_t *nbuf = buf + (size_t)m * neuron_bytes;
                float coeff = p * g_slot[n0 + m] * q4_0_dot_row(nbuf, x, H);
                q4_0_axpy_col(nbuf + row_bytes, coeff, yloc, H);
            }
        }

        #pragma omp for schedule(static)
        for (int i = 0; i < n_hits; i++) {
            const uint8_t *buf = c->pool + (size_t)hit_arr[i].cache_slot * (size_t)block_bytes;
            int s = hit_arr[i].slot, n0 = hit_arr[i].blk * neurons_per_block, cnt = neurons_per_block;
            if (n0 + cnt > I) cnt = I - n0;
            float p = router_probs[s]; const float *g_slot = g_all + (size_t)s * I;
            for (int m = 0; m < cnt; m++) {
                const uint8_t *nbuf = buf + (size_t)m * neuron_bytes;
                float coeff = p * g_slot[n0 + m] * q4_0_dot_row(nbuf, x, H);
                q4_0_axpy_col(nbuf + row_bytes, coeff, yloc, H);
            }
        }
    }

    for (int t = 0; t < max_t; t++) {
        const float *yloc = y_tls + (size_t)t * H;
        for (int h = 0; h < H; h++) y_out[h] += yloc[h];
    }
    if (cand != items) free(cand);
    if (hit_arr != hits) free(hit_arr);
    if (miss_arr != misses) free(miss_arr);
    if (mdst != miss_dst) free(mdst);
    return err_flag ? -2 : (int64_t)n_misses * (int64_t)block_bytes;
}

int64_t subexpert_ssd_forward(
    int fd, int H, int I, int K, int block_bytes, int n_selected,
    const int32_t *sel_slot, const int64_t *sel_offset, const int32_t *sel_n0, const int32_t *sel_count,
    const float *x, const float *g_all, const float *router_probs, uint8_t *scratch_buf, float *y_out
) {
    size_t row_bytes = (size_t)(H >> 5) * 18, neuron_bytes = row_bytes * 2;
    memset(y_out, 0, (size_t)H * sizeof(float));
    if (n_selected <= 0) return 0;
    int err_flag = 0, max_t = omp_get_max_threads();
    float *y_tls = get_ytls(max_t, H);
    #pragma omp parallel
    {
        float *yloc = y_tls + (size_t)omp_get_thread_num() * H;
        #pragma omp for schedule(dynamic, 4)
        for (int i = 0; i < n_selected; i++) {
            uint8_t *buf = scratch_buf + (size_t)i * block_bytes;
            if (pread(fd, buf, (size_t)block_bytes, (off_t)sel_offset[i]) != (ssize_t)block_bytes) {
                #pragma omp atomic write
                err_flag = 1; continue;
            }
            int slot = sel_slot[i], n0 = sel_n0[i], cnt = sel_count[i];
            float p = router_probs[slot]; const float *g_slot = g_all + (size_t)slot * I;
            for (int m = 0; m < cnt; m++) {
                const uint8_t *nbuf = buf + (size_t)m * neuron_bytes;
                q4_0_axpy_col(nbuf + row_bytes, p * g_slot[n0 + m] * q4_0_dot_row(nbuf, x, H), yloc, H);
            }
        }
    }
    for (int t = 0; t < max_t; t++) { const float *yloc = y_tls + (size_t)t * H; for (int h = 0; h < H; h++) y_out[h] += yloc[h]; }
    return err_flag ? -2 : (int64_t)n_selected * (int64_t)block_bytes;
}

int64_t whole_expert_ssd_forward(
    int fd, int H, int I, int K, int block_bytes, int neurons_per_block, int blocks_per_expert,
    const int64_t *expert_offsets, const float *x, const float *g_all, const float *router_probs,
    uint8_t *scratch_buf, float *y_out
) {
    size_t row_bytes = (size_t)(H >> 5) * 18, neuron_bytes = row_bytes * 2, exp_bytes = (size_t)blocks_per_expert * (size_t)block_bytes;
    memset(y_out, 0, (size_t)H * sizeof(float));
    int err_flag = 0, max_t = omp_get_max_threads();
    float *y_tls = get_ytls(max_t, H);
    #pragma omp parallel
    {
        float *yloc = y_tls + (size_t)omp_get_thread_num() * H;
        #pragma omp for schedule(dynamic, 1)
        for (int k = 0; k < K; k++) {
            uint8_t *ebuf = scratch_buf + (size_t)k * exp_bytes;
            size_t done = 0;
            while (done < exp_bytes) {
                ssize_t nr = pread(fd, ebuf + done, exp_bytes - done, (off_t)(expert_offsets[k] + (int64_t)done));
                if (nr <= 0) {
                    #pragma omp atomic write
                    err_flag = 1; break;
                }
                done += (size_t)nr;
            }
            if (done != exp_bytes) continue;
            float p = router_probs[k]; const float *g_slot = g_all + (size_t)k * I;
            for (int b = 0; b < blocks_per_expert; b++) {
                const uint8_t *buf = ebuf + (size_t)b * block_bytes;
                int n0 = b * neurons_per_block, cnt = neurons_per_block;
                if (n0 + cnt > I) cnt = I - n0;
                for (int m = 0; m < cnt; m++) {
                    const uint8_t *nbuf = buf + (size_t)m * neuron_bytes;
                    q4_0_axpy_col(nbuf + row_bytes, p * g_slot[n0 + m] * q4_0_dot_row(nbuf, x, H), yloc, H);
                }
            }
        }
    }
    for (int t = 0; t < max_t; t++) { const float *yloc = y_tls + (size_t)t * H; for (int h = 0; h < H; h++) y_out[h] += yloc[h]; }
    return err_flag ? -2 : (int64_t)K * (int64_t)exp_bytes;
}

// Vectorized Q4_1 axpy: y[0..H-1] += coeff * (d * q + m), 20 bytes per 32 weights (2B fp16 d, 2B fp16 m, 16B nibbles)
static inline void q4_1_axpy_col(const uint8_t *col_bytes, float coeff, float *y, int H) {
    int n_groups = H >> 5;
#ifdef __AVX512F__
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    for (int g = 0; g < n_groups; g++) {
        const uint8_t *blk = col_bytes + (size_t)g * 20;
        uint16_t dh, mh;
        memcpy(&dh, blk, 2);
        memcpy(&mh, blk + 2, 2);
        __m512 vd = _mm512_set1_ps(fp16_to_fp32(dh) * coeff);
        __m512 vm = _mm512_set1_ps(fp16_to_fp32(mh) * coeff);
        __m128i raw = _mm_loadu_si128((const __m128i *)(blk + 4));
        __m512 lo_f = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw, mask_lo)));
        __m512 hi_f = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 4), mask_lo)));
        float *yg = y + (g << 5);
        _mm512_storeu_ps(yg,      _mm512_add_ps(_mm512_fmadd_ps(vd, lo_f, vm), _mm512_loadu_ps(yg)));
        _mm512_storeu_ps(yg + 16, _mm512_add_ps(_mm512_fmadd_ps(vd, hi_f, vm), _mm512_loadu_ps(yg + 16)));
    }
#else
    for (int g = 0; g < n_groups; g++) {
        const uint8_t *blk = col_bytes + (size_t)g * 20;
        uint16_t dh, mh; memcpy(&dh, blk, 2); memcpy(&mh, blk + 2, 2);
        float d = fp16_to_fp32(dh) * coeff, m = fp16_to_fp32(mh) * coeff;
        const uint8_t *qs = blk + 4;
        float *yg = y + (g << 5);
        for (int j = 0; j < 16; j++) {
            uint8_t b = qs[j];
            yg[j]      += d * (float)(b & 0x0F) + m;
            yg[j + 16] += d * (float)(b >> 4) + m;
        }
    }
#endif
}

int64_t subexpert_cached_forward_q41(
    int fd, void *cache_ptr, int64_t header_bytes, int layer_idx, int num_experts,
    int H, int I, int K, int block_bytes, int neurons_per_block, int blocks_per_expert, int k_keep,
    const int32_t *expert_ids, const float *x, const float *g_all, const float *blk_scores,
    const float *router_probs, uint8_t *scratch_buf, float *y_out
) {
    BlockCache *c = (BlockCache *)cache_ptr;
    int total_blks = K * blocks_per_expert;
    if (k_keep > total_blks) k_keep = total_blks;
    if (k_keep <= 0) { memset(y_out, 0, (size_t)H * sizeof(float)); return 0; }

    SelItem items[1024];
    SelItem *cand = (total_blks <= 1024) ? items : (SelItem *)malloc((size_t)total_blks * sizeof(SelItem));
    int n_cand = 0;
    for (int s = 0; s < K; s++) {
        int e = expert_ids[s];
        int32_t base_bid = (layer_idx * num_experts + e) * blocks_per_expert;
        const float *sk = blk_scores + (size_t)s * blocks_per_expert;
        for (int b = 0; b < blocks_per_expert; b++) {
            cand[n_cand].slot = s; cand[n_cand].blk = b; cand[n_cand].disk_blk_id = base_bid + b;
            cand[n_cand].offset = header_bytes + (int64_t)(base_bid + b) * (int64_t)block_bytes;
            cand[n_cand].score = sk[b]; cand[n_cand].cache_slot = -1;
            n_cand++;
        }
    }
    if (k_keep < total_blks) qsort(cand, (size_t)total_blks, sizeof(SelItem), cmp_score_desc);

    SelItem hits[1024], misses[1024];
    SelItem *hit_arr = (k_keep <= 1024) ? hits : (SelItem *)malloc((size_t)k_keep * sizeof(SelItem));
    SelItem *miss_arr = (k_keep <= 1024) ? misses : (SelItem *)malloc((size_t)k_keep * sizeof(SelItem));
    int n_hits = 0, n_misses = 0;
    for (int i = 0; i < k_keep; i++) {
        int32_t bid = cand[i].disk_blk_id;
        if (c && c->capacity > 0) {
            if (c->freq_cnt[bid] < 65534) c->freq_cnt[bid]++;
            int32_t cs = c->blk_to_slot[bid];
            if (cs >= 0) { c->ref_bit[cs] = 1; cand[i].cache_slot = cs; hit_arr[n_hits++] = cand[i]; continue; }
        }
        miss_arr[n_misses++] = cand[i];
    }
    if (c) { c->hits += n_hits; c->misses += n_misses; }

    if (n_misses > 1) qsort(miss_arr, (size_t)n_misses, sizeof(SelItem), cmp_offset_asc);
    uint8_t *miss_dst[1024];
    uint8_t **mdst = (n_misses <= 1024) ? miss_dst : (uint8_t **)malloc((size_t)n_misses * sizeof(uint8_t *));
    for (int i = 0; i < n_misses; i++) {
        int32_t cs = (c && c->capacity > 0) ? cache_alloc_slot(c, miss_arr[i].disk_blk_id) : -1;
        mdst[i] = (cs >= 0) ? (c->pool + (size_t)cs * (size_t)block_bytes) : (scratch_buf + (size_t)i * (size_t)block_bytes);
    }

    size_t up_bytes = (size_t)(H >> 5) * 18;
    size_t down_bytes = (size_t)(H >> 5) * 20;
    size_t neuron_bytes = up_bytes + down_bytes;
    memset(y_out, 0, (size_t)H * sizeof(float));

    int max_t = omp_get_max_threads();
    float *y_tls = get_ytls(max_t, H);
    int err_flag = 0;

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        float *yloc = y_tls + (size_t)tid * H;

        #pragma omp for schedule(dynamic, 1) nowait
        for (int i = 0; i < n_misses; i++) {
            uint8_t *buf = mdst[i];
            if (pread(fd, buf, (size_t)block_bytes, (off_t)miss_arr[i].offset) != (ssize_t)block_bytes) {
                #pragma omp atomic write
                err_flag = 1;
                continue;
            }
            int s = miss_arr[i].slot, n0 = miss_arr[i].blk * neurons_per_block, cnt = neurons_per_block;
            if (n0 + cnt > I) cnt = I - n0;
            float p = router_probs[s]; const float *g_slot = g_all + (size_t)s * I;
            for (int m = 0; m < cnt; m++) {
                const uint8_t *nbuf = buf + (size_t)m * neuron_bytes;
                float coeff = p * g_slot[n0 + m] * q4_0_dot_row(nbuf, x, H);
                q4_1_axpy_col(nbuf + up_bytes, coeff, yloc, H);
            }
        }

        #pragma omp for schedule(static)
        for (int i = 0; i < n_hits; i++) {
            const uint8_t *buf = c->pool + (size_t)hit_arr[i].cache_slot * (size_t)block_bytes;
            int s = hit_arr[i].slot, n0 = hit_arr[i].blk * neurons_per_block, cnt = neurons_per_block;
            if (n0 + cnt > I) cnt = I - n0;
            float p = router_probs[s]; const float *g_slot = g_all + (size_t)s * I;
            for (int m = 0; m < cnt; m++) {
                const uint8_t *nbuf = buf + (size_t)m * neuron_bytes;
                float coeff = p * g_slot[n0 + m] * q4_0_dot_row(nbuf, x, H);
                q4_1_axpy_col(nbuf + up_bytes, coeff, yloc, H);
            }
        }
    }

    for (int t = 0; t < max_t; t++) {
        const float *yloc = y_tls + (size_t)t * H;
        for (int h = 0; h < H; h++) y_out[h] += yloc[h];
    }
    if (cand != items) free(cand);
    if (hit_arr != hits) free(hit_arr);
    if (miss_arr != misses) free(miss_arr);
    if (mdst != miss_dst) free(mdst);
    return err_flag ? -2 : (int64_t)n_misses * (int64_t)block_bytes;
}


// Vectorized Q2_1_G64 dot product: 20 bytes per 64 weights (2B fp16 d, 2B fp16 m, 16B packed 2-bit quants)
static inline float q2_1_g64_dot_row(const uint8_t *row, const float *x, int H) {
    int n_groups = H >> 6;
#ifdef __AVX512F__
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    const __m128i mask3 = _mm_set1_epi8(0x03);
    for (int g = 0; g < n_groups; g++) {
        const uint8_t *blk = row + (size_t)g * 20;
        uint16_t dh, mh;
        memcpy(&dh, blk, 2);
        memcpy(&mh, blk + 2, 2);
        __m512 vd = _mm512_set1_ps(fp16_to_fp32(dh));
        __m512 vm = _mm512_set1_ps(fp16_to_fp32(mh));
        __m128i raw = _mm_loadu_si128((const __m128i *)(blk + 4));
        const float *xg = x + (g << 6);
        __m512 v0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(raw, mask3)));
        __m512 v1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 2), mask3)));
        __m512 v2 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 4), mask3)));
        __m512 v3 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 6), mask3)));
        acc0 = _mm512_fmadd_ps(_mm512_fmadd_ps(v0, vd, vm), _mm512_loadu_ps(xg),      acc0);
        acc1 = _mm512_fmadd_ps(_mm512_fmadd_ps(v1, vd, vm), _mm512_loadu_ps(xg + 16), acc1);
        acc0 = _mm512_fmadd_ps(_mm512_fmadd_ps(v2, vd, vm), _mm512_loadu_ps(xg + 32), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_fmadd_ps(v3, vd, vm), _mm512_loadu_ps(xg + 48), acc1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#else
    float acc = 0.0f;
    for (int g = 0; g < n_groups; g++) {
        const uint8_t *blk = row + (size_t)g * 20;
        uint16_t dh, mh; memcpy(&dh, blk, 2); memcpy(&mh, blk + 2, 2);
        float d = fp16_to_fp32(dh), m = fp16_to_fp32(mh);
        const uint8_t *qs = blk + 4;
        const float *xg = x + (g << 6);
        for (int j = 0; j < 16; j++) {
            uint8_t b = qs[j];
            acc += (d * (float)((b >> 0) & 3) + m) * xg[j];
            acc += (d * (float)((b >> 2) & 3) + m) * xg[j + 16];
            acc += (d * (float)((b >> 4) & 3) + m) * xg[j + 32];
            acc += (d * (float)((b >> 6) & 3) + m) * xg[j + 48];
        }
    }
    return acc;
#endif
}

void q2_g64_gate_score_batch(
    const uint8_t *gate_base, const float *alpha_base, int I, int H, int K,
    const int32_t *expert_ids, const float *router_probs, const float *x,
    int neurons_per_block, int blocks_per_expert, float *out_g, float *out_blk_scores
) {
    size_t row_bytes = (size_t)(H >> 6) * 20;
    size_t expert_bytes = (size_t)I * row_bytes;

    #pragma omp parallel for schedule(static)
    for (int task = 0; task < K * I; task++) {
        int k = task / I;
        int n = task % I;
        int e = expert_ids[k];
        const uint8_t *row = gate_base + (size_t)e * expert_bytes + (size_t)n * row_bytes;
        out_g[(size_t)k * I + n] = silu_f(q2_1_g64_dot_row(row, x, H));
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
            for (int n = n0; n < n1; n++) { float w = ak ? (gk[n] * ak[n]) : gk[n]; sq += w * w; }
            sk[b] = p * sqrtf(sq);
        }
    }
}

int64_t neuronpager_cached_forward_g3(
    int fd, void *cache_ptr, int64_t header_bytes, int layer_idx, int num_experts,
    int H, int I, int K, int block_bytes, int neurons_per_block, int blocks_per_expert, int k_keep,
    const int32_t *expert_ids, const float *x, const float *blk_scores,
    const float *router_probs, uint8_t *scratch_buf, float *y_out
) {
    BlockCache *c = (BlockCache *)cache_ptr;
    int total_blks = K * blocks_per_expert;
    if (k_keep > total_blks) k_keep = total_blks;
    if (k_keep <= 0) { memset(y_out, 0, (size_t)H * sizeof(float)); return 0; }

    SelItem items[1024];
    SelItem *cand = (total_blks <= 1024) ? items : (SelItem *)malloc((size_t)total_blks * sizeof(SelItem));
    int n_cand = 0;
    for (int s = 0; s < K; s++) {
        int e = expert_ids[s];
        int32_t base_bid = (layer_idx * num_experts + e) * blocks_per_expert;
        const float *sk = blk_scores + (size_t)s * blocks_per_expert;
        for (int b = 0; b < blocks_per_expert; b++) {
            cand[n_cand].slot = s; cand[n_cand].blk = b; cand[n_cand].disk_blk_id = base_bid + b;
            cand[n_cand].offset = header_bytes + (int64_t)(base_bid + b) * (int64_t)block_bytes;
            cand[n_cand].score = sk[b]; cand[n_cand].cache_slot = -1;
            n_cand++;
        }
    }
    if (k_keep < total_blks) qsort(cand, (size_t)total_blks, sizeof(SelItem), cmp_score_desc);

    SelItem hits[1024], misses[1024];
    SelItem *hit_arr = (total_blks <= 1024) ? hits : (SelItem *)malloc((size_t)total_blks * sizeof(SelItem));
    SelItem *miss_arr = (k_keep <= 1024) ? misses : (SelItem *)malloc((size_t)k_keep * sizeof(SelItem));
    int n_hits = 0, n_misses = 0;
    for (int i = 0; i < k_keep; i++) {
        int32_t bid = cand[i].disk_blk_id;
        if (c && c->capacity > 0) {
            if (c->freq_cnt[bid] < 65534) c->freq_cnt[bid]++;
            int32_t cs = c->blk_to_slot[bid];
            if (cs >= 0) { c->ref_bit[cs] = 1; cand[i].cache_slot = cs; hit_arr[n_hits++] = cand[i]; continue; }
        }
        miss_arr[n_misses++] = cand[i];
    }
    if (c) { c->hits += n_hits; c->misses += n_misses; }

    if (n_misses > 1) qsort(miss_arr, (size_t)n_misses, sizeof(SelItem), cmp_offset_asc);
    uint8_t *miss_dst[1024];
    uint8_t **mdst = (n_misses <= 1024) ? miss_dst : (uint8_t **)malloc((size_t)n_misses * sizeof(uint8_t *));
    for (int i = 0; i < n_misses; i++) {
        int32_t cs = (c && c->capacity > 0) ? cache_alloc_slot(c, miss_arr[i].disk_blk_id) : -1;
        mdst[i] = (cs >= 0) ? (c->pool + (size_t)cs * (size_t)block_bytes) : (scratch_buf + (size_t)i * (size_t)block_bytes);
    }

    static int g_fh_g3 = -1;
    static float g_fhm_g3 = -1.0f;
    if (g_fh_g3 < 0) {
        const char *e = getenv("NP_FREE_HITS"); if (!e) e = getenv("SMOE_FREE_HITS");
        g_fh_g3 = (e && e[0] == '1') ? 1 : 0;
        const char *em = getenv("NP_FREE_HITS_MAX"); if (!em) em = getenv("SMOE_FREE_HITS_MAX");
        g_fhm_g3 = (em && em[0]) ? (float)atof(em) : -1.0f;
    }
    if (g_fh_g3 && c && c->capacity > 0 && k_keep < total_blks) {
        int max_extra = (g_fhm_g3 >= 0.0f) ? (int)(k_keep * g_fhm_g3 + 0.5f) : (total_blks - k_keep);
        int added = 0;
        for (int i = k_keep; i < total_blks && added < max_extra; i++) {
            int32_t cs = c->blk_to_slot[cand[i].disk_blk_id];
            if (cs >= 0) { cand[i].cache_slot = cs; hit_arr[n_hits++] = cand[i]; added++; }
        }
    }

    size_t row_bytes = (size_t)(H >> 5) * 18;
    size_t neuron_bytes = row_bytes * 3;
    memset(y_out, 0, (size_t)H * sizeof(float));

    int max_t = omp_get_max_threads();
    float *y_tls = get_ytls(max_t, H);
    int err_flag = 0;

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        float *yloc = y_tls + (size_t)tid * H;

        #pragma omp for schedule(dynamic, 1) nowait
        for (int i = 0; i < n_misses; i++) {
            uint8_t *buf = mdst[i];
            if (pread(fd, buf, (size_t)block_bytes, (off_t)miss_arr[i].offset) != (ssize_t)block_bytes) {
                #pragma omp atomic write
                err_flag = 1;
                continue;
            }
            int s = miss_arr[i].slot, n0 = miss_arr[i].blk * neurons_per_block, cnt = neurons_per_block;
            if (n0 + cnt > I) cnt = I - n0;
            float p = router_probs[s];
            for (int m = 0; m < cnt; m++) {
                const uint8_t *nbuf = buf + (size_t)m * neuron_bytes;
                float g_val = silu_f(q4_0_dot_row(nbuf, x, H));
                float u_val = q4_0_dot_row(nbuf + row_bytes, x, H);
                q4_0_axpy_col(nbuf + 2 * row_bytes, p * g_val * u_val, yloc, H);
            }
        }

        #pragma omp for schedule(static)
        for (int i = 0; i < n_hits; i++) {
            const uint8_t *buf = c->pool + (size_t)hit_arr[i].cache_slot * (size_t)block_bytes;
            int s = hit_arr[i].slot, n0 = hit_arr[i].blk * neurons_per_block, cnt = neurons_per_block;
            if (n0 + cnt > I) cnt = I - n0;
            float p = router_probs[s];
            for (int m = 0; m < cnt; m++) {
                const uint8_t *nbuf = buf + (size_t)m * neuron_bytes;
                float g_val = silu_f(q4_0_dot_row(nbuf, x, H));
                float u_val = q4_0_dot_row(nbuf + row_bytes, x, H);
                q4_0_axpy_col(nbuf + 2 * row_bytes, p * g_val * u_val, yloc, H);
            }
        }
    }

    for (int t = 0; t < max_t; t++) {
        const float *yloc = y_tls + (size_t)t * H;
        for (int h = 0; h < H; h++) y_out[h] += yloc[h];
    }
    if (cand != items) free(cand);
    if (hit_arr != hits) free(hit_arr);
    if (miss_arr != misses) free(miss_arr);
    if (mdst != miss_dst) free(mdst);
    return err_flag ? -2 : (int64_t)n_misses * (int64_t)block_bytes;
}
