
#define _GNU_SOURCE
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#include <time.h>
#include <omp.h>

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
        float gs = 0.0f;
        for (int j = 0; j < 32; j++) gs += (float)qs[j] * xg[j];
        sum += fp16_to_fp32(sh) * gs;
    }
    return sum;
#endif
}

static inline void q8_0_dequant_row(const uint8_t *row_bytes, float *out, int C) {
    int ng = C >> 5;
    for (int g = 0; g < ng; g++) {
        const uint8_t *blk = row_bytes + (size_t)g * 34;
        uint16_t sh; memcpy(&sh, blk, 2);
        float scale = fp16_to_fp32(sh);
        const int8_t *qs = (const int8_t *)(blk + 2);
        float *og = out + (g << 5);
        for (int j = 0; j < 32; j++) og[j] = scale * (float)qs[j];
    }
}

static inline float f32_dot_avx(const float *a, const float *b, int D) {
#ifdef __AVX512F__
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i <= D - 16; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc);
    float s = _mm512_reduce_add_ps(acc);
    for (; i < D; i++) s += a[i] * b[i];
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < D; i++) s += a[i] * b[i];
    return s;
#endif
}

static inline void rms_norm(const float *x, const float *w, float *out, int D, float eps) {
    float inv = 1.0f / sqrtf(f32_dot_avx(x, x, D) / (float)D + eps);
    for (int i = 0; i < D; i++) out[i] = x[i] * inv * w[i];
}

typedef struct {
    float *in_norm, *post_norm, *q_norm, *k_norm, *router;
    uint8_t *q_proj, *k_proj, *v_proj, *o_proj;
} Qwen3LayerW;

typedef struct {
    int V, H, L, n_heads, n_kv, head_dim, E, top_k, I, norm_topk;
    int attn_is_q8;
    int down_is_q41;
    int gate_bits; // 4 = gates_q4.bin (5.06 GiB), 2 = gates_q2.bin / gates_q2_g64.bin (2.81 GiB)
    int ssd_has_gate; // 1 = experts_g3.npg (9 neurons/blk carrying W_gate+W_up+W_down Q4_0)
    float *calib_sketch; // optional [L, E, I, 32]
    int calib_bin;
    int32_t *blk_freq_out; // optional [L * E * blocks_per_expert] // 1 = non_expert_q8.bin (Q8_0 attn), 0 = non_expert_q4a.bin (Q4_0 attn)
    float eps, theta;
    int max_seq;
    uint8_t *ne_blob, *embed_q8, *lm_head_q8;
    float *final_norm;
    Qwen3LayerW *layers;
    uint8_t *gates_q4;
    float *alpha_f32;
    int smoe_fd;
    int64_t header_bytes;
    int block_bytes, neurons_per_block, blocks_per_expert;
    void *cache;
    uint8_t *scratch_buf;
    float *k_cache, *v_cache;
    int kv_len;
    float *rope_inv_freq;
    float *x, *xb, *q, *k, *v, *att_out, *moe_out, *logits;
    float *router_logits, *g_buf, *blk_scores, *att_scores;
    float layer_keep[128];
    int whole_expert;
    int64_t ssd_bytes_total;
    double t_attn, t_router, t_gate, t_moe_ssd, t_lm_head;
} Qwen3Engine;

static void read_exact(FILE *f, void *dst, size_t nbytes) {
    if (fread(dst, 1, nbytes, f) != nbytes) { fprintf(stderr, "FATAL: short fread\n"); exit(1); }
}

void *qwen3_create(const char *smoe_dir, int max_seq, int cache_mb, int cache_policy, int prewarm, int use_direct) {
    Qwen3Engine *e = (Qwen3Engine *)calloc(1, sizeof(Qwen3Engine));
    e->max_seq = max_seq;
    for (int i = 0; i < 128; i++) e->layer_keep[i] = 0.35f;

    // Default: non_expert_parity.bin (SMNE0003: q/v/o=Q4_0, k=Q8_0, matching llama.cpp GGUF!)
    // Override with SMOE_Q8_ATTN=1 to load non_expert_q8.bin (SMNE0001: all Q8_0)
    char path[1024];
    const char *q8_env = (getenv("NP_Q8_ATTN") ? getenv("NP_Q8_ATTN") : getenv("SMOE_Q8_ATTN"));
    int want_q8 = (q8_env && q8_env[0] == '1');
    snprintf(path, sizeof(path), "%s/%s", smoe_dir, want_q8 ? "non_expert_q8.bin" : "non_expert_parity.bin");
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(path, sizeof(path), "%s/non_expert_q8.bin", smoe_dir);
        f = fopen(path, "rb");
        if (!f) { free(e); return NULL; }
    }

    char magic[8]; int ints[10]; float floats[2];
    read_exact(f, magic, 8);
    // attn_is_q8: 1 = all Q8_0 (SMNE0001), 2 = parity q/v/o=Q4_0 & k=Q8_0 (SMNE0003), 0 = all Q4_0 (SMNE0002)
    if (memcmp(magic, "SMNE0001", 8) == 0) e->attn_is_q8 = 1;
    else if (memcmp(magic, "SMNE0003", 8) == 0) e->attn_is_q8 = 2;
    else e->attn_is_q8 = 0;
    read_exact(f, ints, sizeof(ints));
    read_exact(f, floats, sizeof(floats));
    fseek(f, 0, SEEK_END);
    size_t ne_size = (size_t)ftell(f) - 64;
    fseek(f, 64, SEEK_SET);

    e->V = ints[0]; e->H = ints[1]; e->L = ints[2];
    e->n_heads = ints[3]; e->n_kv = ints[4]; e->head_dim = ints[5];
    e->E = ints[6]; e->top_k = ints[7]; e->I = ints[8]; e->norm_topk = ints[9];
    e->eps = floats[0]; e->theta = floats[1];

    e->ne_blob = (uint8_t *)malloc(ne_size);
    read_exact(f, e->ne_blob, ne_size);
    fclose(f);

    uint8_t *p = e->ne_blob;
    size_t q8_h = (size_t)(e->H >> 5) * 34;
    size_t q4_h = (size_t)(e->H >> 5) * 18;
    int q_dim = e->n_heads * e->head_dim, kv_dim = e->n_kv * e->head_dim;
    size_t attn_h = (e->attn_is_q8 == 1) ? q8_h : q4_h;
    size_t attn_k_h = (e->attn_is_q8 >= 1) ? q8_h : q4_h;
    size_t attn_qdim = (size_t)(q_dim >> 5) * ((e->attn_is_q8 == 1) ? 34 : 18);

    e->embed_q8 = p; p += (size_t)e->V * q8_h;
    e->final_norm = (float *)p; p += (size_t)e->H * sizeof(float);
    e->lm_head_q8 = p; p += (size_t)e->V * q8_h;

    e->layers = (Qwen3LayerW *)calloc((size_t)e->L, sizeof(Qwen3LayerW));
    for (int l = 0; l < e->L; l++) {
        e->layers[l].in_norm   = (float *)p; p += (size_t)e->H * sizeof(float);
        e->layers[l].post_norm = (float *)p; p += (size_t)e->H * sizeof(float);
        e->layers[l].q_norm    = (float *)p; p += (size_t)e->head_dim * sizeof(float);
        e->layers[l].k_norm    = (float *)p; p += (size_t)e->head_dim * sizeof(float);
        e->layers[l].router    = (float *)p; p += (size_t)e->E * e->H * sizeof(float);
        e->layers[l].q_proj    = p; p += (size_t)q_dim * attn_h;
        e->layers[l].k_proj    = p; p += (size_t)kv_dim * attn_k_h;
        e->layers[l].v_proj    = p; p += (size_t)kv_dim * attn_h;
        e->layers[l].o_proj    = p; p += (size_t)e->H * attn_qdim;
    }

    const char *g3_env = getenv("NP_SSD_HAS_GATE");
    e->ssd_has_gate = (g3_env && g3_env[0] == '1') ? 1 : 0;
    const char *gb_env = getenv("NP_GATE_BITS");
    e->gate_bits = (gb_env && atoi(gb_env) == 2) ? 2 : (e->ssd_has_gate ? 2 : 4);
    size_t gate_row_b = (e->ssd_has_gate && e->gate_bits == 2) ? ((size_t)(e->H >> 6) * 20)
                      : (e->gate_bits == 2) ? ((size_t)(e->H >> 5) * 12) : q4_h;
    size_t gates_sz = (size_t)e->L * e->E * e->I * gate_row_b;
    e->gates_q4 = (uint8_t *)malloc(gates_sz);
    const char *q41_env = (getenv("NP_DOWN_Q41") ? getenv("NP_DOWN_Q41") : getenv("SMOE_DOWN_Q41"));
    e->down_is_q41 = (q41_env && q41_env[0] == '1') ? 1 : 0;
    const char *cal_env = (getenv("NP_CAL_SUFFIX") ? getenv("NP_CAL_SUFFIX") : getenv("SMOE_CAL_SUFFIX"));
    const char *sfx = (cal_env && cal_env[0]) ? cal_env : "";

    if (e->ssd_has_gate && e->gate_bits == 2) {
        snprintf(path, sizeof(path), "%s/gates_q2_g64.bin", smoe_dir);
    } else {
        snprintf(path, sizeof(path), "%s/gates_q%d%s.bin", smoe_dir, e->gate_bits, sfx);
    }
    FILE *fg = fopen(path, "rb");
    if (!fg) { snprintf(path, sizeof(path), "%s/gates_q%d.bin", smoe_dir, e->gate_bits); fg = fopen(path, "rb"); }
    read_exact(fg, e->gates_q4, gates_sz); fclose(fg);

    size_t alpha_sz = (size_t)e->L * e->E * e->I * sizeof(float);
    e->alpha_f32 = (float *)malloc(alpha_sz);
    snprintf(path, sizeof(path), "%s/alpha_f32%s.bin", smoe_dir, sfx);
    FILE *fa = fopen(path, "rb");
    if (!fa) { snprintf(path, sizeof(path), "%s/alpha_f32.bin", smoe_dir); fa = fopen(path, "rb"); }
    if (fa) { read_exact(fa, e->alpha_f32, alpha_sz); fclose(fa); }
    else { for (size_t i = 0; i < (size_t)e->L * e->E * e->I; i++) e->alpha_f32[i] = 1.0f; }

    e->header_bytes = 4096; e->block_bytes = 32768;
    size_t q41_h = (size_t)(e->H >> 5) * 20;
    size_t nb_per_neuron = e->ssd_has_gate ? (q4_h * 3) : (e->down_is_q41 ? (q4_h + q41_h) : (q4_h * 2));
    e->neurons_per_block = e->block_bytes / (int)nb_per_neuron;
    e->blocks_per_expert = (e->I + e->neurons_per_block - 1) / e->neurons_per_block;

    if (e->ssd_has_gate) { snprintf(path, sizeof(path), "%s/experts_g3.npg", smoe_dir); } else { snprintf(path, sizeof(path), "%s/experts%s.npg", smoe_dir, sfx); if (access(path, R_OK) != 0) snprintf(path, sizeof(path), "%s/experts%s.smoe", smoe_dir, sfx); }
    e->smoe_fd = smoe_open_direct(path, use_direct);
    if (e->smoe_fd < 0) exit(1);
    e->scratch_buf = (uint8_t *)smoe_alloc_aligned((size_t)e->top_k * e->blocks_per_expert * e->block_bytes);

    int64_t total_blks = (int64_t)e->L * e->E * e->blocks_per_expert;
    int64_t cap_blks = (cache_mb > 0) ? ((int64_t)cache_mb * 1024 * 1024) / e->block_bytes : 0;
    if (cap_blks > 0) {
        e->cache = smoe_cache_create(cap_blks, e->block_bytes, total_blks, cache_policy);
        if (prewarm) {
            int n_hot = (int)(cap_blks / ((int64_t)e->L * e->E));
            if (n_hot < 1) n_hot = 1;
            smoe_cache_prewarm(e->cache, e->smoe_fd, e->header_bytes, e->L, e->E, e->blocks_per_expert, n_hot);
        }
    }

    size_t kv_sz = (size_t)e->L * max_seq * kv_dim;
    e->k_cache = (float *)calloc(kv_sz, sizeof(float));
    e->v_cache = (float *)calloc(kv_sz, sizeof(float));
    e->rope_inv_freq = (float *)malloc((size_t)(e->head_dim / 2) * sizeof(float));
    for (int i = 0; i < e->head_dim / 2; i++) e->rope_inv_freq[i] = 1.0f / powf(e->theta, (float)(2 * i) / (float)e->head_dim);

    e->x = (float *)malloc((size_t)e->H * sizeof(float));
    e->xb = (float *)malloc((size_t)e->H * sizeof(float));
    e->q = (float *)malloc((size_t)q_dim * sizeof(float));
    e->k = (float *)malloc((size_t)kv_dim * sizeof(float));
    e->v = (float *)malloc((size_t)kv_dim * sizeof(float));
    e->att_out = (float *)malloc((size_t)q_dim * sizeof(float));
    e->moe_out = (float *)malloc((size_t)e->H * sizeof(float));
    e->logits = (float *)malloc((size_t)e->V * sizeof(float));
    e->router_logits = (float *)malloc((size_t)e->E * sizeof(float));
    e->g_buf = (float *)malloc((size_t)e->top_k * e->I * sizeof(float));
    e->blk_scores = (float *)malloc((size_t)e->top_k * e->blocks_per_expert * sizeof(float));
    e->att_scores = (float *)malloc((size_t)e->n_heads * max_seq * sizeof(float));
    return e;
}

void qwen3_set_mode(void *ptr, int whole_expert, float keep_ratio) {
    Qwen3Engine *e = (Qwen3Engine *)ptr;
    e->whole_expert = whole_expert;
    for (int l = 0; l < e->L; l++) e->layer_keep[l] = keep_ratio;
}
void qwen3_set_layer_keeps(void *ptr, const float *ratios) {
    Qwen3Engine *e = (Qwen3Engine *)ptr;
    e->whole_expert = 0;
    for (int l = 0; l < e->L; l++) e->layer_keep[l] = ratios[l];
}
void qwen3_reset_kv(void *ptr) { ((Qwen3Engine *)ptr)->kv_len = 0; }
void qwen3_reset_stats(void *ptr) {
    Qwen3Engine *e = (Qwen3Engine *)ptr;
    e->ssd_bytes_total = 0;
    e->t_attn = e->t_router = e->t_gate = e->t_moe_ssd = e->t_lm_head = 0.0;
    if (e->cache) smoe_cache_reset_stats(e->cache);
}
void qwen3_get_stats(void *ptr, int64_t *ssd_bytes, int64_t *hits, int64_t *misses, double *times5) {
    Qwen3Engine *e = (Qwen3Engine *)ptr;
    *ssd_bytes = e->ssd_bytes_total;
    int64_t used = 0;
    if (e->cache) smoe_cache_get_stats(e->cache, hits, misses, &used);
    else { *hits = 0; *misses = 0; }
    times5[0] = e->t_attn; times5[1] = e->t_router; times5[2] = e->t_gate;
    times5[3] = e->t_moe_ssd; times5[4] = e->t_lm_head;
}

int qwen3_forward_token(void *ptr, int token_id, int compute_logits, float *out_logits_opt) {
    Qwen3Engine *e = (Qwen3Engine *)ptr;
    int pos = e->kv_len;
    int H = e->H, n_heads = e->n_heads, n_kv = e->n_kv, hd = e->head_dim;
    int q_dim = n_heads * hd, kv_dim = n_kv * hd, kv_mul = n_heads / n_kv;
    size_t q8_h = (size_t)(H >> 5) * 34;
    size_t q4_h = (size_t)(H >> 5) * 18;
    size_t attn_h = (e->attn_is_q8 == 1) ? q8_h : q4_h;
    size_t attn_k_h = (e->attn_is_q8 >= 1) ? q8_h : q4_h;
    size_t attn_qdim = (size_t)(q_dim >> 5) * ((e->attn_is_q8 == 1) ? 34 : 18);
    size_t q4_layer_bytes = (size_t)e->E * e->I * q4_h;

    q8_0_dequant_row(e->embed_q8 + (size_t)token_id * q8_h, e->x, H);

    float cos_pos[128], sin_pos[128];
    for (int i = 0; i < hd / 2; i++) {
        float ang = (float)pos * e->rope_inv_freq[i];
        cos_pos[i] = cosf(ang); sin_pos[i] = sinf(ang);
    }

    for (int l = 0; l < e->L; l++) {
        Qwen3LayerW *lw = &e->layers[l];

        double t0 = now_sec();
        rms_norm(e->x, lw->in_norm, e->xb, H, e->eps);

        int total_qkv = q_dim + kv_dim + kv_dim;
        if (e->attn_is_q8 == 1) {
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < total_qkv; r++) {
                if (r < q_dim) e->q[r] = q8_0_dot_row(lw->q_proj + (size_t)r * attn_h, e->xb, H);
                else if (r < q_dim + kv_dim) e->k[r - q_dim] = q8_0_dot_row(lw->k_proj + (size_t)(r - q_dim) * attn_k_h, e->xb, H);
                else e->v[r - q_dim - kv_dim] = q8_0_dot_row(lw->v_proj + (size_t)(r - q_dim - kv_dim) * attn_h, e->xb, H);
            }
        } else if (e->attn_is_q8 == 2) {
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < total_qkv; r++) {
                if (r < q_dim) e->q[r] = q4_0_dot_row(lw->q_proj + (size_t)r * attn_h, e->xb, H);
                else if (r < q_dim + kv_dim) e->k[r - q_dim] = q8_0_dot_row(lw->k_proj + (size_t)(r - q_dim) * attn_k_h, e->xb, H);
                else e->v[r - q_dim - kv_dim] = q4_0_dot_row(lw->v_proj + (size_t)(r - q_dim - kv_dim) * attn_h, e->xb, H);
            }
        } else {
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < total_qkv; r++) {
                if (r < q_dim) e->q[r] = q4_0_dot_row(lw->q_proj + (size_t)r * attn_h, e->xb, H);
                else if (r < q_dim + kv_dim) e->k[r - q_dim] = q4_0_dot_row(lw->k_proj + (size_t)(r - q_dim) * attn_k_h, e->xb, H);
                else e->v[r - q_dim - kv_dim] = q4_0_dot_row(lw->v_proj + (size_t)(r - q_dim - kv_dim) * attn_h, e->xb, H);
            }
        }

        for (int h = 0; h < n_heads; h++) {
            float *qh = e->q + h * hd;
            rms_norm(qh, lw->q_norm, qh, hd, e->eps);
            for (int i = 0; i < hd / 2; i++) {
                float q0 = qh[i], q1 = qh[i + hd / 2];
                qh[i] = q0 * cos_pos[i] - q1 * sin_pos[i];
                qh[i + hd / 2] = q1 * cos_pos[i] + q0 * sin_pos[i];
            }
        }
        for (int h = 0; h < n_kv; h++) {
            float *kh = e->k + h * hd;
            rms_norm(kh, lw->k_norm, kh, hd, e->eps);
            for (int i = 0; i < hd / 2; i++) {
                float k0 = kh[i], k1 = kh[i + hd / 2];
                kh[i] = k0 * cos_pos[i] - k1 * sin_pos[i];
                kh[i + hd / 2] = k1 * cos_pos[i] + k0 * sin_pos[i];
            }
        }

        size_t layer_kv_base = (size_t)l * e->max_seq * kv_dim;
        memcpy(e->k_cache + layer_kv_base + (size_t)pos * kv_dim, e->k, (size_t)kv_dim * sizeof(float));
        memcpy(e->v_cache + layer_kv_base + (size_t)pos * kv_dim, e->v, (size_t)kv_dim * sizeof(float));

        float inv_sqrt_hd = 1.0f / sqrtf((float)hd);
        int seq_len = pos + 1;
        #pragma omp parallel for schedule(static)
        for (int h = 0; h < n_heads; h++) {
            const float *qh = e->q + h * hd;
            int kvh = h / kv_mul;
            float *att = e->att_scores + (size_t)h * e->max_seq;
            float max_s = -1e30f;
            for (int t = 0; t < seq_len; t++) {
                const float *kt = e->k_cache + layer_kv_base + (size_t)t * kv_dim + kvh * hd;
                float s = f32_dot_avx(qh, kt, hd) * inv_sqrt_hd;
                att[t] = s;
                if (s > max_s) max_s = s;
            }
            float sum_e = 0.0f;
            for (int t = 0; t < seq_len; t++) { att[t] = expf(att[t] - max_s); sum_e += att[t]; }
            float inv_s = 1.0f / sum_e;
            float *oh = e->att_out + h * hd;
            memset(oh, 0, (size_t)hd * sizeof(float));
            for (int t = 0; t < seq_len; t++) {
                float a = att[t] * inv_s;
                const float *vt = e->v_cache + layer_kv_base + (size_t)t * kv_dim + kvh * hd;
                for (int d = 0; d < hd; d++) oh[d] += a * vt[d];
            }
        }

        if (e->attn_is_q8 == 1) {
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < H; r++) e->x[r] += q8_0_dot_row(lw->o_proj + (size_t)r * attn_qdim, e->att_out, q_dim);
        } else {
            #pragma omp parallel for schedule(static)
            for (int r = 0; r < H; r++) e->x[r] += q4_0_dot_row(lw->o_proj + (size_t)r * attn_qdim, e->att_out, q_dim);
        }
        double t1 = now_sec();
        e->t_attn += (t1 - t0);

        rms_norm(e->x, lw->post_norm, e->xb, H, e->eps);
        #pragma omp parallel for schedule(static)
        for (int ex = 0; ex < e->E; ex++) e->router_logits[ex] = f32_dot_avx(lw->router + (size_t)ex * H, e->xb, H);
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
        if (e->norm_topk && psum > 0.0f) for (int k = 0; k < e->top_k; k++) top_probs[k] /= psum;
        double t2 = now_sec();
        e->t_router += (t2 - t1);

        if (e->ssd_has_gate && e->gate_bits == 2) {
            size_t q2_layer_bytes = (size_t)e->E * e->I * (size_t)(H >> 6) * 20;
            q2_g64_gate_score_batch(
                e->gates_q4 + (size_t)l * q2_layer_bytes,
                e->alpha_f32 + (size_t)l * e->E * e->I,
                e->I, H, e->top_k, top_ids, top_probs, e->xb,
                e->neurons_per_block, e->blocks_per_expert,
                e->g_buf, e->blk_scores
            );
        } else if (e->gate_bits == 2) {
            size_t q2_layer_bytes = (size_t)e->E * e->I * (size_t)(H >> 5) * 12;
            q2_gate_score_batch(
                e->gates_q4 + (size_t)l * q2_layer_bytes,
                e->alpha_f32 + (size_t)l * e->E * e->I,
                e->I, H, e->top_k, top_ids, top_probs, e->xb,
                e->neurons_per_block, e->blocks_per_expert,
                e->g_buf, e->blk_scores
            );
        } else {
            q4_gate_score_batch(
                e->gates_q4 + (size_t)l * q4_layer_bytes,
                e->alpha_f32 + (size_t)l * e->E * e->I,
                e->I, H, e->top_k, top_ids, top_probs, e->xb,
                e->neurons_per_block, e->blocks_per_expert,
                e->g_buf, e->blk_scores
            );
        }
        double t3 = now_sec();
        e->t_gate += (t3 - t2);

        int total_blks = e->top_k * e->blocks_per_expert;
        float kr = e->layer_keep[l];
        int k_keep = (e->whole_expert || kr >= 0.999f) ? total_blks : (int)roundf((float)total_blks * kr);
        if (k_keep < 1) k_keep = 1;
        if (k_keep > total_blks) k_keep = total_blks;

        if (e->calib_sketch) {
            int bin = e->calib_bin & 31;
            const float *al_layer = e->alpha_f32 + (size_t)l * e->E * e->I;
            for (int s = 0; s < e->top_k; s++) {
                int ex = top_ids[s];
                float p = top_probs[s];
                const float *gs = e->g_buf + (size_t)s * e->I;
                const float *ae = al_layer + (size_t)ex * e->I;
                float *dst = e->calib_sketch + (((size_t)l * e->E + ex) * e->I) * 32;
                for (int n = 0; n < e->I; n++) {
                    dst[(size_t)n * 32 + bin] += p * fabsf(gs[n]) * ae[n];
                }
            }
        }
        if (e->blk_freq_out) {
            // Record top k_keep selected block IDs for domain profiling!
            int tb = e->top_k * e->blocks_per_expert;
            SelItem tmp[1024];
            int nc = 0;
            for (int s = 0; s < e->top_k; s++) {
                int32_t b0 = (l * e->E + top_ids[s]) * e->blocks_per_expert;
                const float *sk = e->blk_scores + (size_t)s * e->blocks_per_expert;
                for (int b = 0; b < e->blocks_per_expert; b++) {
                    tmp[nc].disk_blk_id = b0 + b; tmp[nc].score = sk[b]; nc++;
                }
            }
            if (k_keep < tb) qsort(tmp, (size_t)tb, sizeof(SelItem), cmp_score_desc);
            for (int i = 0; i < k_keep; i++) e->blk_freq_out[tmp[i].disk_blk_id]++;
        }
        int64_t nb = e->ssd_has_gate
            ? neuronpager_cached_forward_g3(
                e->smoe_fd, e->cache, e->header_bytes, l, e->E,
                H, e->I, e->top_k, e->block_bytes, e->neurons_per_block, e->blocks_per_expert, k_keep,
                top_ids, e->xb, e->blk_scores, top_probs, e->scratch_buf, e->moe_out)
            : e->down_is_q41
            ? subexpert_cached_forward_q41(
                e->smoe_fd, e->cache, e->header_bytes, l, e->E,
                H, e->I, e->top_k, e->block_bytes, e->neurons_per_block, e->blocks_per_expert, k_keep,
                top_ids, e->xb, e->g_buf, e->blk_scores, top_probs, e->scratch_buf, e->moe_out)
            : subexpert_cached_forward(
                e->smoe_fd, e->cache, e->header_bytes, l, e->E,
                H, e->I, e->top_k, e->block_bytes, e->neurons_per_block, e->blocks_per_expert, k_keep,
                top_ids, e->xb, e->g_buf, e->blk_scores, top_probs, e->scratch_buf, e->moe_out);
        if (nb < 0) exit(1);
        e->ssd_bytes_total += nb;
        for (int i = 0; i < H; i++) e->x[i] += e->moe_out[i];
        double t4 = now_sec();
        e->t_moe_ssd += (t4 - t3);
    }

    e->kv_len = pos + 1;
    if (!compute_logits) return 0;

    double t5 = now_sec();
    rms_norm(e->x, e->final_norm, e->xb, H, e->eps);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < e->V; r++) e->logits[r] = q8_0_dot_row(e->lm_head_q8 + (size_t)r * q8_h, e->xb, H);
    if (out_logits_opt) memcpy(out_logits_opt, e->logits, (size_t)e->V * sizeof(float));

    int best_tok = 0; float best_v = e->logits[0];
    for (int i = 1; i < e->V; i++) if (e->logits[i] > best_v) { best_v = e->logits[i]; best_tok = i; }
    e->t_lm_head += (now_sec() - t5);
    return best_tok;
}

double qwen3_eval_ppl_half(void *ptr, const int32_t *tokens, int n_tokens, int chunk_size) {
    Qwen3Engine *e = (Qwen3Engine *)ptr;
    double nll_sum = 0.0; int64_t cnt = 0;
    for (int start = 0; start < n_tokens; start += chunk_size) {
        int len = n_tokens - start;
        if (len > chunk_size) len = chunk_size;
        if (len < 4) continue;
        qwen3_reset_kv(e);
        int half_start = len / 2 - 1;
        for (int pos = 0; pos < len - 1; pos++) {
            int need_logits = (pos >= half_start) ? 1 : 0;
            qwen3_forward_token(e, tokens[start + pos], need_logits, NULL);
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

void qwen3_destroy(void *ptr) {
    Qwen3Engine *e = (Qwen3Engine *)ptr;
    if (!e) return;
    if (e->cache) smoe_cache_destroy(e->cache);
    if (e->smoe_fd >= 0) smoe_close(e->smoe_fd);
    smoe_free_aligned(e->scratch_buf);
    free(e->ne_blob); free(e->layers); free(e->gates_q4); free(e->alpha_f32);
    free(e->k_cache); free(e->v_cache); free(e->rope_inv_freq);
    free(e->x); free(e->xb); free(e->q); free(e->k); free(e->v);
    free(e->att_out); free(e->moe_out); free(e->logits);
    free(e->router_logits); free(e->g_buf); free(e->blk_scores); free(e->att_scores);
    free(e);
}

void qwen3_set_calib_sketch(void *ptr, float *sketch_buf, int bin) {
    Qwen3Engine *e = (Qwen3Engine *)ptr;
    e->calib_sketch = sketch_buf;
    e->calib_bin = bin;
}

void qwen3_set_blk_freq_buf(void *ptr, int32_t *freq_buf) {
    Qwen3Engine *e = (Qwen3Engine *)ptr;
    e->blk_freq_out = freq_buf;
}

void qwen3_clear_cache(void *ptr) {
    Qwen3Engine *e = (Qwen3Engine *)ptr;
    BlockCache *c = (BlockCache *)e->cache;
    if (!c || c->capacity <= 0) return;
    memset(c->blk_to_slot, 0xFF, (size_t)c->total_disk_blks * sizeof(int32_t));
    memset(c->slot_to_blk, 0xFF, (size_t)c->capacity * sizeof(int32_t));
    memset(c->ref_bit, 0, (size_t)c->capacity * sizeof(uint8_t));
    memset(c->freq_cnt, 0, (size_t)c->total_disk_blks * sizeof(uint16_t));
    c->used = 0; c->clock_hand = 0; c->hits = 0; c->misses = 0;
}

int64_t qwen3_prewarm_block_list(void *ptr, const int32_t *block_ids, int64_t n_blocks) {
    Qwen3Engine *e = (Qwen3Engine *)ptr;
    BlockCache *c = (BlockCache *)e->cache;
    if (!c || c->capacity <= 0 || n_blocks <= 0) return 0;
    if (n_blocks > c->capacity) n_blocks = c->capacity;
    int32_t *slots = (int32_t *)malloc((size_t)n_blocks * sizeof(int32_t));
    int32_t *valid_bids = (int32_t *)malloc((size_t)n_blocks * sizeof(int32_t));
    int64_t cnt = 0;
    for (int64_t i = 0; i < n_blocks; i++) {
        int32_t bid = block_ids[i];
        if (bid < 0 || bid >= c->total_disk_blks) continue;
        if (c->blk_to_slot[bid] >= 0) continue;
        int32_t slot = cache_alloc_slot(c, bid);
        if (slot >= 0) { valid_bids[cnt] = bid; slots[cnt] = slot; cnt++; }
    }
    #pragma omp parallel for schedule(dynamic, 16)
    for (int64_t i = 0; i < cnt; i++) {
        int64_t off = e->header_bytes + (int64_t)valid_bids[i] * c->block_bytes;
        uint8_t *dst = c->pool + (size_t)slots[i] * (size_t)c->block_bytes;
        ssize_t nr = pread(e->smoe_fd, dst, (size_t)c->block_bytes, (off_t)off);
        (void)nr;
    }
    free(slots); free(valid_bids);
    return cnt;
}
