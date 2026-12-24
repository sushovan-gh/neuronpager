
#define _GNU_SOURCE
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#include <time.h>
#include <omp.h>
#include <fcntl.h>
#include <sys/mman.h>

#ifdef __AVX512F__
#include <immintrin.h>
#endif

#include "neuronpager_core.c"

static inline double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline float q8_0_dot_row(const uint8_t *row_bytes, const float *x, int C) {
    int ng = C >> 5;
#ifdef __AVX512F__
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int g = 0;
    for (; g + 1 < ng; g += 2) {
        const uint8_t *b0 = row_bytes + (size_t)g * 34;
        const uint8_t *b1 = b0 + 34;
        uint16_t s0, s1; memcpy(&s0, b0, 2); memcpy(&s1, b1, 2);
        __m512 vs0 = _mm512_set1_ps(fp16_to_fp32(s0));
        __m512 vs1 = _mm512_set1_ps(fp16_to_fp32(s1));
        const float *x0 = x + (g << 5), *x1 = x0 + 32;
        __m512 p0 = _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(b0 + 2)))), _mm512_loadu_ps(x0),
            _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(b0 + 18)))), _mm512_loadu_ps(x0 + 16)));
        __m512 p1 = _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(b1 + 2)))), _mm512_loadu_ps(x1),
            _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(b1 + 18)))), _mm512_loadu_ps(x1 + 16)));
        acc0 = _mm512_fmadd_ps(vs0, p0, acc0);
        acc1 = _mm512_fmadd_ps(vs1, p1, acc1);
    }
    for (; g < ng; g++) {
        const uint8_t *blk = row_bytes + (size_t)g * 34;
        uint16_t sh; memcpy(&sh, blk, 2);
        __m512 vs = _mm512_set1_ps(fp16_to_fp32(sh));
        const float *xg = x + (g << 5);
        __m512 p = _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(blk + 2)))), _mm512_loadu_ps(xg),
            _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(blk + 18)))), _mm512_loadu_ps(xg + 16)));
        acc0 = _mm512_fmadd_ps(vs, p, acc0);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#else
    float sum = 0.0f;
    for (int g = 0; g < ng; g++) {
        const uint8_t *blk = row_bytes + (size_t)g * 34;
        uint16_t sh; memcpy(&sh, blk, 2);
        const int8_t *qs = (const int8_t *)(blk + 2);
        const float *xg = x + (g << 5);
        float p = 0.0f;
        for (int j = 0; j < 32; j++) p += (float)qs[j] * xg[j];
        sum += fp16_to_fp32(sh) * p;
    }
    return sum;
#endif
}

static inline void q4_0_dequant_row(const uint8_t *row_bytes, float *out, int C) {
    int ng = C >> 5;
    for (int g = 0; g < ng; g++) {
        const uint8_t *blk = row_bytes + (size_t)g * 18;
        uint16_t sh; memcpy(&sh, blk, 2);
        float s = fp16_to_fp32(sh);
        const uint8_t *qs = blk + 2;
        float *dst = out + (g << 5);
        for (int j = 0; j < 16; j++) {
            dst[j]      = s * (float)((int)(qs[j] & 0x0F) - 8);
            dst[j + 16] = s * (float)((int)(qs[j] >> 4)   - 8);
        }
    }
}

static inline float f32_dot_avx(const float *a, const float *b, int n) {
#ifdef __AVX512F__
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    float s = _mm512_reduce_add_ps(acc);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
#endif
}

static inline void rms_norm(const float *x, const float *w, float *out, int n, float eps) {
    float ss = f32_dot_avx(x, x, n);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

typedef struct {
    float *attn_norm;
    float *ffn_norm;
    float *kv_a_norm;
    uint8_t *attn_q;        // [n_heads * qk_hd, q4_H]
    uint8_t *attn_kv_a;     // [kv_lora_rank + qk_rope_hd, q4_H]
    uint8_t *attn_kv_b;     // [n_heads * (qk_nope_hd + v_hd), q4_kv_lora]
    uint8_t *attn_output;   // [H, q4_v_dim]
    // Dense layer (l < n_dense)
    uint8_t *ffn_gate;      // [I_dense, q4_H]
    uint8_t *ffn_up;        // [I_dense, q4_H]
    uint8_t *ffn_down;      // [H, q4_I_dense]
    // MoE layer (l >= n_dense)
    float *router;          // [E, H]
    uint8_t *shexp_gate;    // [I_shared, q4_H]
    uint8_t *shexp_up;      // [I_shared, q4_H]
    uint8_t *shexp_down;    // [H, q4_I_shared]
} DS2LayerW;

typedef struct {
    int V, H, L, n_dense, L_moe;
    int n_heads, kv_lora_rank, qk_nope_hd, qk_rope_hd, qk_hd, v_hd;
    int I_dense, I_shared, E, top_k, I_moe, norm_topk, orig_ctx;
    int max_seq;
    float eps, rope_theta, rope_factor, beta_fast, beta_slow, yarn_log_mult;
    float attn_scale;

    uint8_t *ne_blob;
    size_t ne_map_size;
    void *ne_map_base;
    uint8_t *embed_q4;
    float *final_norm;
    uint8_t *lm_head_q8;
    DS2LayerW *layers;

    uint8_t *gates_q4;
    float *alpha_f32;
    int smoe_fd;
    int64_t header_bytes;
    int block_bytes, neurons_per_block, blocks_per_expert;
    void *cache;
    uint8_t *scratch_buf;

    // KV cache: k_nope [L, max_seq, n_heads * qk_nope_hd], k_pe [L, max_seq, qk_rope_hd], v [L, max_seq, n_heads * v_hd]
    float *k_nope_cache;
    float *k_pe_cache;
    float *v_cache;
    int kv_len;

    float *rope_inv_freq;
    float *x, *xb;
    float *q, *kv_a, *c_kv_norm, *kv_b, *att_out, *att_scores;
    float *ffn_h, *shexp_h, *moe_out, *logits;
    float *router_logits, *g_buf, *blk_scores;

    float layer_keep[128];
    int whole_expert;
    int64_t ssd_bytes_total;
    double t_attn, t_router, t_gate, t_moe_ssd, t_shared, t_lm_head;
} DS2Engine;

static void read_exact(FILE *f, void *dst, size_t nbytes) {
    if (fread(dst, 1, nbytes, f) != nbytes) { fprintf(stderr, "FATAL: short fread\n"); exit(1); }
}

void *ds2_create(const char *npg_dir, int max_seq, int cache_mb, int cache_policy, int prewarm, int use_direct) {
    DS2Engine *e = (DS2Engine *)calloc(1, sizeof(DS2Engine));
    e->max_seq = max_seq;
    for (int i = 0; i < 128; i++) e->layer_keep[i] = 0.50f;

    char path[1024];
    snprintf(path, sizeof(path), "%s/non_expert_parity.bin", npg_dir);
    FILE *f = fopen(path, "rb");
    if (!f) { free(e); return NULL; }

    char magic[8];
    int32_t ints[16];
    float floats[6];
    read_exact(f, magic, 8);
    if (memcmp(magic, "NPDS0001", 8) != 0) { fclose(f); free(e); return NULL; }
    read_exact(f, ints, sizeof(ints));
    read_exact(f, floats, sizeof(floats));

    fseek(f, 0, SEEK_END);
    size_t ne_size = (size_t)ftell(f) - 96;
    fseek(f, 96, SEEK_SET);

    e->V = ints[0]; e->H = ints[1]; e->L = ints[2]; e->n_dense = ints[3];
    e->L_moe = e->L - e->n_dense;
    e->n_heads = ints[4]; e->kv_lora_rank = ints[5];
    e->qk_nope_hd = ints[6]; e->qk_rope_hd = ints[7];
    e->qk_hd = e->qk_nope_hd + e->qk_rope_hd;
    e->v_hd = ints[8];
    e->I_dense = ints[9]; e->I_shared = ints[10];
    e->E = ints[11]; e->top_k = ints[12]; e->I_moe = ints[13];
    e->norm_topk = ints[14]; e->orig_ctx = ints[15];

    e->eps = floats[0]; e->rope_theta = floats[1]; e->rope_factor = floats[2];
    e->beta_fast = floats[3]; e->beta_slow = floats[4]; e->yarn_log_mult = floats[5];

    // YaRN mscale attention scaling (DeepSeek-V2)
    float mscale = 1.0f;
    if (e->rope_factor > 1.0f) {
        mscale = 1.0f + e->yarn_log_mult * logf(e->rope_factor);
    }
    e->attn_scale = (1.0f / sqrtf((float)e->qk_hd)) * mscale * mscale;

    size_t ne_total = ne_size + 96;
    void *mbase = mmap(NULL, ne_total, PROT_READ, MAP_PRIVATE, fileno(f), 0);
    fclose(f);
    if (mbase == MAP_FAILED) { free(e); return NULL; }
    e->ne_map_base = mbase;
    e->ne_map_size = ne_total;
    e->ne_blob = (uint8_t *)mbase + 96;

    uint8_t *p = e->ne_blob;
    size_t q4_h = (size_t)(e->H >> 5) * 18;
    size_t q8_h = (size_t)(e->H >> 5) * 34;
    size_t q4_kvl = (size_t)(e->kv_lora_rank >> 5) * 18;
    size_t q4_vdim = (size_t)((e->n_heads * e->v_hd) >> 5) * 18;
    size_t q4_idense = (size_t)(e->I_dense >> 5) * 18;
    size_t q4_ishared = (size_t)(e->I_shared >> 5) * 18;

    int q_dim = e->n_heads * e->qk_hd;
    int kv_a_dim = e->kv_lora_rank + e->qk_rope_hd;
    int kv_b_dim = e->n_heads * (e->qk_nope_hd + e->v_hd);

    e->embed_q4 = p; p += (size_t)e->V * q4_h;
    e->final_norm = (float *)p; p += (size_t)e->H * sizeof(float);
    e->lm_head_q8 = p; p += (size_t)e->V * q8_h;

    e->layers = (DS2LayerW *)calloc((size_t)e->L, sizeof(DS2LayerW));
    for (int l = 0; l < e->L; l++) {
        e->layers[l].attn_norm   = (float *)p; p += (size_t)e->H * sizeof(float);
        e->layers[l].ffn_norm    = (float *)p; p += (size_t)e->H * sizeof(float);
        e->layers[l].kv_a_norm   = (float *)p; p += (size_t)e->kv_lora_rank * sizeof(float);
        e->layers[l].attn_q      = p; p += (size_t)q_dim * q4_h;
        e->layers[l].attn_kv_a   = p; p += (size_t)kv_a_dim * q4_h;
        e->layers[l].attn_kv_b   = p; p += (size_t)kv_b_dim * q4_kvl;
        e->layers[l].attn_output = p; p += (size_t)e->H * q4_vdim;
        if (l < e->n_dense) {
            e->layers[l].ffn_gate = p; p += (size_t)e->I_dense * q4_h;
            e->layers[l].ffn_up   = p; p += (size_t)e->I_dense * q4_h;
            e->layers[l].ffn_down = p; p += (size_t)e->H * q4_idense;
        } else {
            e->layers[l].router     = (float *)p; p += (size_t)e->E * e->H * sizeof(float);
            e->layers[l].shexp_gate = p; p += (size_t)e->I_shared * q4_h;
            e->layers[l].shexp_up   = p; p += (size_t)e->I_shared * q4_h;
            e->layers[l].shexp_down = p; p += (size_t)e->H * q4_ishared;
        }
    }

    size_t g_bytes = (size_t)e->L_moe * e->E * e->I_moe * q4_h;
    e->gates_q4 = (uint8_t *)malloc(g_bytes);
    snprintf(path, sizeof(path), "%s/gates_q4.bin", npg_dir);
    f = fopen(path, "rb"); read_exact(f, e->gates_q4, g_bytes); posix_fadvise(fileno(f), 0, 0, POSIX_FADV_DONTNEED); fclose(f);

    size_t a_bytes = (size_t)e->L_moe * e->E * e->I_moe * sizeof(float);
    e->alpha_f32 = (float *)malloc(a_bytes);
    snprintf(path, sizeof(path), "%s/alpha_f32.bin", npg_dir);
    f = fopen(path, "rb"); read_exact(f, e->alpha_f32, a_bytes); fclose(f);

    snprintf(path, sizeof(path), "%s/experts.npg", npg_dir);
    e->smoe_fd = smoe_open_direct(path, use_direct);
    e->header_bytes = 4096;
    e->block_bytes = 32768;
    int neuron_bytes = (int)(q4_h * 2);
    e->neurons_per_block = e->block_bytes / neuron_bytes;
    e->blocks_per_expert = (e->I_moe + e->neurons_per_block - 1) / e->neurons_per_block;

    int64_t total_disk_blocks = (int64_t)e->L_moe * e->E * e->blocks_per_expert;
    int64_t cap_blocks = (cache_mb > 0) ? ((int64_t)cache_mb * 1024 * 1024) / e->block_bytes : 0;
    if (cap_blocks > 0) {
        e->cache = smoe_cache_create(cap_blocks, e->block_bytes, total_disk_blocks, cache_policy);
        if (prewarm) {
            int n_hot = (int)(cap_blocks / ((int64_t)e->L_moe * e->E));
            if (n_hot < 1) n_hot = 1;
            smoe_cache_prewarm(e->cache, e->smoe_fd, e->header_bytes, e->L_moe, e->E, e->blocks_per_expert, n_hot);
        }
    }

    e->scratch_buf = (uint8_t *)smoe_alloc_aligned((size_t)e->top_k * e->blocks_per_expert * e->block_bytes);

    int k_nope_dim = e->n_heads * e->qk_nope_hd;
    int v_dim = e->n_heads * e->v_hd;
    e->k_nope_cache = (float *)calloc((size_t)e->L * max_seq * k_nope_dim, sizeof(float));
    e->k_pe_cache   = (float *)calloc((size_t)e->L * max_seq * e->qk_rope_hd, sizeof(float));
    e->v_cache      = (float *)calloc((size_t)e->L * max_seq * v_dim, sizeof(float));

    // YaRN RoPE inverse frequencies
    int half_d = e->qk_rope_hd / 2;
    e->rope_inv_freq = (float *)malloc((size_t)half_d * sizeof(float));
    float pi2 = 2.0f * (float)M_PI;
    float low = floorf((float)e->qk_rope_hd * logf((float)e->orig_ctx / (e->beta_fast * pi2)) / (2.0f * logf(e->rope_theta)));
    float high = ceilf((float)e->qk_rope_hd * logf((float)e->orig_ctx / (e->beta_slow * pi2)) / (2.0f * logf(e->rope_theta)));
    if (low < 0.0f) low = 0.0f;
    if (high > (float)(e->qk_rope_hd - 1)) high = (float)(e->qk_rope_hd - 1);
    float denom = high - low;
    if (denom < 0.001f) denom = 0.001f;
    for (int i = 0; i < half_d; i++) {
        float freq_base = 1.0f / powf(e->rope_theta, (float)(2 * i) / (float)e->qk_rope_hd);
        if (e->rope_factor > 1.0f) {
            float ramp = ((float)i - low) / denom;
            if (ramp < 0.0f) ramp = 0.0f;
            if (ramp > 1.0f) ramp = 1.0f;
            float inv_mask = 1.0f - ramp;
            e->rope_inv_freq[i] = (freq_base / e->rope_factor) * (1.0f - inv_mask) + freq_base * inv_mask;
        } else {
            e->rope_inv_freq[i] = freq_base;
        }
    }

    e->x = (float *)malloc((size_t)e->H * sizeof(float));
    e->xb = (float *)malloc((size_t)e->H * sizeof(float));
    e->q = (float *)malloc((size_t)q_dim * sizeof(float));
    e->kv_a = (float *)malloc((size_t)kv_a_dim * sizeof(float));
    e->c_kv_norm = (float *)malloc((size_t)e->kv_lora_rank * sizeof(float));
    e->kv_b = (float *)malloc((size_t)kv_b_dim * sizeof(float));
    e->att_out = (float *)malloc((size_t)v_dim * sizeof(float));
    e->att_scores = (float *)malloc((size_t)e->n_heads * max_seq * sizeof(float));
    e->ffn_h = (float *)malloc((size_t)e->I_dense * sizeof(float));
    e->shexp_h = (float *)malloc((size_t)e->I_shared * sizeof(float));
    e->moe_out = (float *)malloc((size_t)e->H * sizeof(float));
    e->logits = (float *)malloc((size_t)e->V * sizeof(float));
    e->router_logits = (float *)malloc((size_t)e->E * sizeof(float));
    e->g_buf = (float *)malloc((size_t)e->top_k * e->I_moe * sizeof(float));
    e->blk_scores = (float *)malloc((size_t)e->top_k * e->blocks_per_expert * sizeof(float));

    return e;
}

void ds2_reset_kv(void *ptr) {
    DS2Engine *e = (DS2Engine *)ptr;
    e->kv_len = 0;
}

void ds2_set_keep_uniform(void *ptr, float keep_ratio) {
    DS2Engine *e = (DS2Engine *)ptr;
    for (int i = 0; i < e->L_moe; i++) e->layer_keep[i] = keep_ratio;
}

void ds2_set_whole_expert(void *ptr, int whole) {
    DS2Engine *e = (DS2Engine *)ptr;
    e->whole_expert = whole;
}

void ds2_reset_stats(void *ptr) {
    DS2Engine *e = (DS2Engine *)ptr;
    e->ssd_bytes_total = 0;
    e->t_attn = e->t_router = e->t_gate = e->t_moe_ssd = e->t_shared = e->t_lm_head = 0.0;
    if (e->cache) smoe_cache_reset_stats(e->cache);
}

void ds2_get_stats(void *ptr, int64_t *ssd_bytes, double *timings_6, int64_t *cache_hits, int64_t *cache_misses) {
    DS2Engine *e = (DS2Engine *)ptr;
    *ssd_bytes = e->ssd_bytes_total;
    timings_6[0] = e->t_attn;
    timings_6[1] = e->t_router;
    timings_6[2] = e->t_gate;
    timings_6[3] = e->t_moe_ssd;
    timings_6[4] = e->t_shared;
    timings_6[5] = e->t_lm_head;
    int64_t used = 0;
    if (e->cache) smoe_cache_get_stats(e->cache, cache_hits, cache_misses, &used);
    else { *cache_hits = 0; *cache_misses = 0; }
}

int ds2_forward_token(void *ptr, int token_id, int compute_logits, float *out_logits_opt) {
    DS2Engine *e = (DS2Engine *)ptr;
    int H = e->H;
    int n_heads = e->n_heads;
    int qk_nope = e->qk_nope_hd;
    int qk_rope = e->qk_rope_hd;
    int qk_hd = e->qk_hd;
    int v_hd = e->v_hd;
    int kv_lora = e->kv_lora_rank;
    int q_dim = n_heads * qk_hd;
    int kv_a_dim = kv_lora + qk_rope;
    int kv_b_dim = n_heads * (qk_nope + v_hd);
    int k_nope_dim = n_heads * qk_nope;
    int v_dim = n_heads * v_hd;

    size_t q4_h = (size_t)(H >> 5) * 18;
    size_t q8_h = (size_t)(H >> 5) * 34;
    size_t q4_kvl = (size_t)(kv_lora >> 5) * 18;
    size_t q4_vdim = (size_t)(v_dim >> 5) * 18;
    size_t q4_idense = (size_t)(e->I_dense >> 5) * 18;
    size_t q4_ishared = (size_t)(e->I_shared >> 5) * 18;
    size_t q4_layer_bytes = (size_t)e->E * e->I_moe * q4_h;

    q4_0_dequant_row(e->embed_q4 + (size_t)token_id * q4_h, e->x, H);

    int pos = e->kv_len;
    if (pos >= e->max_seq) { fprintf(stderr, "FATAL: kv_len %d >= max_seq %d\n", pos, e->max_seq); exit(1); }

    int half_r = qk_rope / 2;
    float cos_pos[64], sin_pos[64];
    for (int i = 0; i < half_r; i++) {
        float ang = (float)pos * e->rope_inv_freq[i];
        cos_pos[i] = cosf(ang);
        sin_pos[i] = sinf(ang);
    }

    for (int l = 0; l < e->L; l++) {
        DS2LayerW *lw = &e->layers[l];
        double t0 = now_sec();

        rms_norm(e->x, lw->attn_norm, e->xb, H, e->eps);

        // Q and KV_a projections
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < q_dim + kv_a_dim; r++) {
            if (r < q_dim) {
                e->q[r] = q4_0_dot_row(lw->attn_q + (size_t)r * q4_h, e->xb, H);
            } else {
                int kr = r - q_dim;
                e->kv_a[kr] = q4_0_dot_row(lw->attn_kv_a + (size_t)kr * q4_h, e->xb, H);
            }
        }

        // Norm c_kv and expand kv_b -> [n_heads, qk_nope + v_hd]
        rms_norm(e->kv_a, lw->kv_a_norm, e->c_kv_norm, kv_lora, e->eps);
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < kv_b_dim; r++) {
            e->kv_b[r] = q4_0_dot_row(lw->attn_kv_b + (size_t)r * q4_kvl, e->c_kv_norm, kv_lora);
        }

        // Interleaved RoPE on q_rope [n_heads, qk_rope] and k_pe [qk_rope]
        for (int h = 0; h < n_heads; h++) {
            float *qr = e->q + h * qk_hd + qk_nope;
            for (int i = 0; i < half_r; i++) {
                float x0 = qr[2 * i], x1 = qr[2 * i + 1];
                qr[2 * i]     = x0 * cos_pos[i] - x1 * sin_pos[i];
                qr[2 * i + 1] = x0 * sin_pos[i] + x1 * cos_pos[i];
            }
        }
        float *k_pe = e->kv_a + kv_lora;
        for (int i = 0; i < half_r; i++) {
            float x0 = k_pe[2 * i], x1 = k_pe[2 * i + 1];
            k_pe[2 * i]     = x0 * cos_pos[i] - x1 * sin_pos[i];
            k_pe[2 * i + 1] = x0 * sin_pos[i] + x1 * cos_pos[i];
        }

        // Write KV cache for this position
        size_t kn_base = (size_t)l * e->max_seq * k_nope_dim;
        size_t kp_base = (size_t)l * e->max_seq * qk_rope;
        size_t v_base  = (size_t)l * e->max_seq * v_dim;
        float *kn_dst = e->k_nope_cache + kn_base + (size_t)pos * k_nope_dim;
        float *v_dst  = e->v_cache      + v_base  + (size_t)pos * v_dim;
        for (int h = 0; h < n_heads; h++) {
            const float *kb_h = e->kv_b + h * (qk_nope + v_hd);
            memcpy(kn_dst + h * qk_nope, kb_h,           (size_t)qk_nope * sizeof(float));
            memcpy(v_dst  + h * v_hd,    kb_h + qk_nope, (size_t)v_hd    * sizeof(float));
        }
        memcpy(e->k_pe_cache + kp_base + (size_t)pos * qk_rope, k_pe, (size_t)qk_rope * sizeof(float));

        // MLA attention over 0..pos
        int seq_len = pos + 1;
        float scale = e->attn_scale;
        #pragma omp parallel for schedule(static)
        for (int h = 0; h < n_heads; h++) {
            const float *qn = e->q + h * qk_hd;
            const float *qr = qn + qk_nope;
            float *att = e->att_scores + (size_t)h * e->max_seq;
            float max_s = -1e30f;
            for (int t = 0; t < seq_len; t++) {
                const float *knt = e->k_nope_cache + kn_base + (size_t)t * k_nope_dim + h * qk_nope;
                const float *kpt = e->k_pe_cache   + kp_base + (size_t)t * qk_rope;
                float s = (f32_dot_avx(qn, knt, qk_nope) + f32_dot_avx(qr, kpt, qk_rope)) * scale;
                att[t] = s;
                if (s > max_s) max_s = s;
            }
            float sum_e = 0.0f;
            for (int t = 0; t < seq_len; t++) { att[t] = expf(att[t] - max_s); sum_e += att[t]; }
            float inv_s = 1.0f / sum_e;
            float *oh = e->att_out + h * v_hd;
            memset(oh, 0, (size_t)v_hd * sizeof(float));
            for (int t = 0; t < seq_len; t++) {
                float a = att[t] * inv_s;
                const float *vt = e->v_cache + v_base + (size_t)t * v_dim + h * v_hd;
                for (int d = 0; d < v_hd; d++) oh[d] += a * vt[d];
            }
        }

        // Output projection + residual
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < H; r++) {
            e->x[r] += q4_0_dot_row(lw->attn_output + (size_t)r * q4_vdim, e->att_out, v_dim);
        }
        double t1 = now_sec();
        e->t_attn += (t1 - t0);

        // FFN
        rms_norm(e->x, lw->ffn_norm, e->xb, H, e->eps);

        if (l < e->n_dense) {
            int Id = e->I_dense;
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < Id; r++) {
                float g = q4_0_dot_row(lw->ffn_gate + (size_t)r * q4_h, e->xb, H);
                float u = q4_0_dot_row(lw->ffn_up   + (size_t)r * q4_h, e->xb, H);
                e->ffn_h[r] = (g / (1.0f + expf(-g))) * u;
            }
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < H; r++) {
                e->x[r] += q4_0_dot_row(lw->ffn_down + (size_t)r * q4_idense, e->ffn_h, Id);
            }
            e->t_shared += (now_sec() - t1);
        } else {
            int l_moe = l - e->n_dense;

            // Router
            #pragma omp parallel for schedule(static)
            for (int ex = 0; ex < e->E; ex++) {
                e->router_logits[ex] = f32_dot_avx(lw->router + (size_t)ex * H, e->xb, H);
            }
            float max_rl = e->router_logits[0];
            for (int ex = 1; ex < e->E; ex++) if (e->router_logits[ex] > max_rl) max_rl = e->router_logits[ex];
            float sum_rl = 0.0f;
            for (int ex = 0; ex < e->E; ex++) { e->router_logits[ex] = expf(e->router_logits[ex] - max_rl); sum_rl += e->router_logits[ex]; }
            for (int ex = 0; ex < e->E; ex++) e->router_logits[ex] /= sum_rl;

            int32_t top_ids[16]; float top_probs[16]; int used_ex[256] = {0}; float psum = 0.0f;
            for (int k = 0; k < e->top_k; k++) {
                int best = -1; float bv = -1.0f;
                for (int ex = 0; ex < e->E; ex++) if (!used_ex[ex] && e->router_logits[ex] > bv) { bv = e->router_logits[ex]; best = ex; }
                used_ex[best] = 1; top_ids[k] = best; top_probs[k] = bv; psum += bv;
            }
            if (e->norm_topk && psum > 0.0f) {
                for (int k = 0; k < e->top_k; k++) top_probs[k] /= psum;
            }
            double t2 = now_sec();
            e->t_router += (t2 - t1);

            // Gate scoring for top_k routed experts
            q4_gate_score_batch(
                e->gates_q4 + (size_t)l_moe * q4_layer_bytes,
                e->alpha_f32 + (size_t)l_moe * e->E * e->I_moe,
                e->I_moe, H, e->top_k, top_ids, top_probs, e->xb,
                e->neurons_per_block, e->blocks_per_expert,
                e->g_buf, e->blk_scores
            );
            double t3 = now_sec();
            e->t_gate += (t3 - t2);

            int total_blks = e->top_k * e->blocks_per_expert;
            float kr = e->layer_keep[l_moe];
            int k_keep = (e->whole_expert || kr >= 0.999f) ? total_blks : (int)roundf((float)total_blks * kr);
            if (k_keep < 1) k_keep = 1;
            if (k_keep > total_blks) k_keep = total_blks;

            int64_t nb = subexpert_cached_forward(
                e->smoe_fd, e->cache, e->header_bytes, l_moe, e->E,
                H, e->I_moe, e->top_k, e->block_bytes, e->neurons_per_block, e->blocks_per_expert, k_keep,
                top_ids, e->xb, e->g_buf, e->blk_scores, top_probs, e->scratch_buf, e->moe_out
            );
            if (nb < 0) exit(1);
            e->ssd_bytes_total += nb;
            double t4 = now_sec();
            e->t_moe_ssd += (t4 - t3);

            // Shared experts (always active, in RAM)
            int Is = e->I_shared;
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < Is; r++) {
                float g = q4_0_dot_row(lw->shexp_gate + (size_t)r * q4_h, e->xb, H);
                float u = q4_0_dot_row(lw->shexp_up   + (size_t)r * q4_h, e->xb, H);
                e->shexp_h[r] = (g / (1.0f + expf(-g))) * u;
            }
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < H; r++) {
                e->x[r] += e->moe_out[r] + q4_0_dot_row(lw->shexp_down + (size_t)r * q4_ishared, e->shexp_h, Is);
            }
            e->t_shared += (now_sec() - t4);
        }
    }

    e->kv_len = pos + 1;
    if (!compute_logits) return 0;

    double t5 = now_sec();
    rms_norm(e->x, e->final_norm, e->xb, H, e->eps);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < e->V; r++) {
        e->logits[r] = q8_0_dot_row(e->lm_head_q8 + (size_t)r * q8_h, e->xb, H);
    }
    if (out_logits_opt) memcpy(out_logits_opt, e->logits, (size_t)e->V * sizeof(float));

    int best_tok = 0; float best_v = e->logits[0];
    for (int i = 1; i < e->V; i++) if (e->logits[i] > best_v) { best_v = e->logits[i]; best_tok = i; }
    e->t_lm_head += (now_sec() - t5);
    return best_tok;
}

double ds2_eval_ppl_half(void *ptr, const int32_t *tokens, int n_tokens, int chunk_size) {
    DS2Engine *e = (DS2Engine *)ptr;
    double nll_sum = 0.0; int64_t cnt = 0;
    for (int start = 0; start < n_tokens; start += chunk_size) {
        int len = n_tokens - start;
        if (len > chunk_size) len = chunk_size;
        if (len < 4) continue;
        ds2_reset_kv(e);
        int half_start = len / 2 - 1;
        for (int pos = 0; pos < len - 1; pos++) {
            int need_logits = (pos >= half_start) ? 1 : 0;
            ds2_forward_token(e, tokens[start + pos], need_logits, NULL);
            if (need_logits) {
                int tgt = tokens[start + pos + 1];
                float max_l = e->logits[0];
                for (int i = 1; i < e->V; i++) if (e->logits[i] > max_l) max_l = e->logits[i];
                double sum_e = 0.0;
                for (int i = 0; i < e->V; i++) sum_e += exp((double)(e->logits[i] - max_l));
                nll_sum -= ((double)(e->logits[tgt] - max_l) - log(sum_e));
                cnt++;
            }
        }
    }
    return exp(nll_sum / (double)(cnt > 0 ? cnt : 1));
}

void ds2_destroy(void *ptr) {
    DS2Engine *e = (DS2Engine *)ptr;
    if (!e) return;
    if (e->cache) smoe_cache_destroy(e->cache);
    if (e->smoe_fd >= 0) smoe_close(e->smoe_fd);
    smoe_free_aligned(e->scratch_buf);
    if (e->ne_map_base) munmap(e->ne_map_base, e->ne_map_size);
    free(e->layers); free(e->gates_q4); free(e->alpha_f32);
    free(e->k_nope_cache); free(e->k_pe_cache); free(e->v_cache); free(e->rope_inv_freq);
    free(e->x); free(e->xb); free(e->q); free(e->kv_a); free(e->c_kv_norm); free(e->kv_b);
    free(e->att_out); free(e->att_scores); free(e->ffn_h); free(e->shexp_h);
    free(e->moe_out); free(e->logits); free(e->router_logits); free(e->g_buf); free(e->blk_scores);
    free(e);
}
