#include "dflash2.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <cfloat>

namespace {

__device__ __forceinline__ float df_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float df_warp_xor_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float df_warp_xor_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float df_half_u16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ void df_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ void df_warp_store_q8_1(float v, block_q8_1* dst, int lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t u = __float_as_uint(v) & 0x7FFFFFFFu;
    uint32_t um;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(um) : "r"(u));
    float amax = __uint_as_float(um);
    float d = amax / 127.0f;
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(v * inv_d)));
    int isum;
    asm("redux.sync.add.s32 %0, %1, 0xffffffff;" : "=r"(isum) : "r"(q));
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst->d = d;
        dst->s = d * (float)isum;
    }
#else
    float amax = df_warp_xor_max(fabsf(v));
    float d = amax / 127.0f;
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(v * inv_d)));
    float sum_q = df_warp_xor_sum((float)q);
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst->d = d;
        dst->s = d * sum_q;
    }
#endif
}

__global__ void dflash_fill_masks_kernel(float* __restrict__ x,
                                         const float* __restrict__ mask_embd,
                                         int B, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = (B - 1) * D;
    if (idx >= total) return;
    int d = idx % D;
    x[(size_t)D + idx] = mask_embd[d];
}

__global__ void dflash_dynconv_side0_q8_kernel(const float* __restrict__ x,
                                               const float* __restrict__ coef,
                                               const float* __restrict__ base,
                                               float* __restrict__ out_f32,
                                               block_q8_1* __restrict__ out_q8,
                                               int rows, int D, int block_size,
                                               int group_size, int taps) {
    int bid = blockIdx.x * blockDim.y + threadIdx.y;
    int nb = D >> 5;
    if (bid >= rows * nb) return;
    int lane = threadIdx.x;
    int t = bid / nb;
    int b = bid % nb;
    int c = b * 32 + lane;
    size_t idx = (size_t)t * D + c;

    int num_groups = D / group_size;
    int g = c / group_size;
    int coef_stride = 2 * taps * num_groups;
    const float* cf = coef + (size_t)t * coef_stride;

    float y = (base[c] + cf[g]) * x[idx];
    int pos_in_blk = t % block_size;
    for (int tap = 1; tap < taps; ++tap) {
        if (pos_in_blk >= tap) {
            y += (base[(size_t)tap * D + c] + cf[(size_t)tap * num_groups + g]) * x[idx - (size_t)tap * D];
        }
    }
    if (out_f32) out_f32[idx] = y;
    df_warp_store_q8_1(y, &out_q8[bid], lane);
}

struct ValIdx {
    float v;
    int   i;
};

__device__ __forceinline__ ValIdx df_warp_max_vi(ValIdx a) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, a.v, off);
        int   oi = __shfl_down_sync(0xffffffffu, a.i, off);
        if (ov > a.v || (ov == a.v && oi < a.i)) {
            a.v = ov;
            a.i = oi;
        }
    }
    return a;
}

__global__ void dflash_scatter_feat_kernel(const float* __restrict__ src,
                                           float* __restrict__ dst,
                                           int M, int D, int n_taps, int tap_idx) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D;
    int d = idx % D;
    dst[(size_t)m * (n_taps * D) + (size_t)tap_idx * D + d] = src[idx];
}

__global__ void dflash_dynconv_kernel(const float* __restrict__ x,
                                      const float* __restrict__ coef,
                                      const float* __restrict__ base,
                                      float* __restrict__ out,
                                      int rows, int D, int block_size,
                                      int group_size, int taps, int side, bool add_to_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * D) return;
    int t = idx / D;
    int c = idx % D;
    int num_groups = D / group_size;
    int g = c / group_size;
    int coef_stride = 2 * taps * num_groups;
    const float* cf = coef + (size_t)t * coef_stride + (size_t)side * taps * num_groups;
    const float* b  = base + (size_t)side * taps * D;

    float y = (b[c] + cf[g]) * x[idx];
    int pos_in_blk = t % block_size;
    for (int tap = 1; tap < taps; ++tap) {
        if (pos_in_blk >= tap) {
            y += (b[(size_t)tap * D + c] + cf[(size_t)tap * num_groups + g]) * x[idx - (size_t)tap * D];
        }
    }
    if (add_to_out) out[idx] += y;
    else            out[idx] = y;
}

// Reads pos_start from d_params[3] so inject() captures cleanly into static CUDA Graphs!
__global__ void dflash_kv_store_kernel(const float* __restrict__ k_in,
                                       const float* __restrict__ v_in,
                                       const float* __restrict__ k_norm_w,
                                       half* __restrict__ k_cache,
                                       half* __restrict__ v_cache,
                                       int n_tokens, const int32_t* __restrict__ d_params,
                                       int n_kv_heads, int head_dim,
                                       int window, float rope_theta, float eps) {
    int r = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int half_d = head_dim >> 1;
    if (d >= half_d) return;

    int pos_start = d_params[3];
    int kv_dim = n_kv_heads * head_dim;
    const float* kr = k_in + (size_t)r * kv_dim + h * head_dim;
    const float* vr = v_in + (size_t)r * kv_dim + h * head_dim;

    float x0 = kr[d];
    float x1 = kr[d + half_d];
    float ss = df_warp_sum(x0 * x0 + x1 * x1);
    __shared__ float smem[4];
    int warp = d >> 5;
    int lane = d & 31;
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    int nwarps = (half_d + 31) >> 5;
    float tot = 0.0f;
    for (int w = 0; w < nwarps; ++w) tot += smem[w];
    float inv = rsqrtf(tot / (float)head_dim + eps);

    x0 = x0 * inv * k_norm_w[d];
    x1 = x1 * inv * k_norm_w[d + half_d];

    int p = pos_start + r;
    float inv_freq = powf(rope_theta, -(2.0f * (float)d) / (float)head_dim);
    float sn, cs;
    sincosf((float)p * inv_freq, &sn, &cs);
    float rx0 = x0 * cs - x1 * sn;
    float rx1 = x1 * cs + x0 * sn;

    int slot = p % window;
    size_t dst_off = (size_t)slot * kv_dim + h * head_dim;
    k_cache[dst_off + d]          = __float2half(rx0);
    k_cache[dst_off + d + half_d] = __float2half(rx1);
    v_cache[dst_off + d]          = __float2half(vr[d]);
    v_cache[dst_off + d + half_d] = __float2half(vr[d + half_d]);
}

__global__ void dflash_qk_norm_rope_kernel(float* __restrict__ q,
                                           float* __restrict__ k,
                                           const float* __restrict__ q_norm_w,
                                           const float* __restrict__ k_norm_w,
                                           int rows, const int32_t* __restrict__ d_params,
                                           int n_heads, int n_kv_heads,
                                           int head_dim, float rope_theta, float eps) {
    int r = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int half_d = head_dim >> 1;
    if (d >= half_d) return;

    int pos = d_params[0];
    bool is_q = (h < n_heads);
    float* ptr = is_q
        ? (q + (size_t)r * (n_heads * head_dim) + h * head_dim)
        : (k + (size_t)r * (n_kv_heads * head_dim) + (h - n_heads) * head_dim);
    const float* nw = is_q ? q_norm_w : k_norm_w;

    float x0 = ptr[d];
    float x1 = ptr[d + half_d];
    float ss = df_warp_sum(x0 * x0 + x1 * x1);
    __shared__ float smem[4];
    int warp = d >> 5;
    int lane = d & 31;
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    int nwarps = (half_d + 31) >> 5;
    float tot = 0.0f;
    for (int w = 0; w < nwarps; ++w) tot += smem[w];
    float inv = rsqrtf(tot / (float)head_dim + eps);

    x0 = x0 * inv * nw[d];
    x1 = x1 * inv * nw[d + half_d];

    int p = pos + r;
    float inv_freq = powf(rope_theta, -(2.0f * (float)d) / (float)head_dim);
    float sn, cs;
    sincosf((float)p * inv_freq, &sn, &cs);
    ptr[d]          = x0 * cs - x1 * sn;
    ptr[d + half_d] = x1 * cs + x0 * sn;
}

__global__ void dflash_gqa_attn_kernel(const float* __restrict__ q,
                                       const half*  __restrict__ k_cache,
                                       const half*  __restrict__ v_cache,
                                       const float* __restrict__ k_blk,
                                       const float* __restrict__ v_blk,
                                       float*       __restrict__ out,
                                       int rows, const int32_t* __restrict__ d_params, int window,
                                       int n_heads, int n_kv_heads, int head_dim,
                                       bool causal) {
    int h = blockIdx.x;
    int r = blockIdx.y;
    int lane = threadIdx.x;
    int pos       = d_params[0];
    int valid_ctx = d_params[1];
    int kv_h = h / (n_heads / n_kv_heads);
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    float scale = rsqrtf((float)head_dim);

    const float* qp = q + (size_t)r * q_dim + h * head_dim;
    float qr[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) qr[i] = qp[lane + 32 * i] * scale;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    int q_pos = pos + r;
    int ctx_end = min(pos, valid_ctx);
    int ctx_lo = max(0, q_pos - (window - 1));
    if (ctx_lo < valid_ctx - window) ctx_lo = valid_ctx - window;

    for (int p = ctx_lo; p < ctx_end; ++p) {
        int slot = p % window;
        const half* kp = k_cache + (size_t)slot * kv_dim + kv_h * head_dim;
        const half* vp = v_cache + (size_t)slot * kv_dim + kv_h * head_dim;

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot += qr[i] * __half2float(kp[lane + 32 * i]);
        dot = df_warp_sum(dot);
        dot = __shfl_sync(0xffffffffu, dot, 0);

        float new_max = fmaxf(m_max, dot);
        float exp_old = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        float exp_new = expf(dot - new_max);
        l_sum = l_sum * exp_old + exp_new;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = acc[i] * exp_old + exp_new * __half2float(vp[lane + 32 * i]);
        m_max = new_max;
    }

    int b_end = causal ? (r + 1) : rows;
    for (int b = 0; b < b_end; ++b) {
        const float* kp = k_blk + (size_t)b * kv_dim + kv_h * head_dim;
        const float* vp = v_blk + (size_t)b * kv_dim + kv_h * head_dim;

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot += qr[i] * kp[lane + 32 * i];
        dot = df_warp_sum(dot);
        dot = __shfl_sync(0xffffffffu, dot, 0);

        float new_max = fmaxf(m_max, dot);
        float exp_old = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        float exp_new = expf(dot - new_max);
        l_sum = l_sum * exp_old + exp_new;
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = acc[i] * exp_old + exp_new * vp[lane + 32 * i];
        m_max = new_max;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* op = out + (size_t)r * q_dim + h * head_dim;
    #pragma unroll
    for (int i = 0; i < 4; ++i) op[lane + 32 * i] = acc[i] * inv_l;
}

// Vectorized float4 (128-bit LDG.128) Stage 1 Top-16 over 248,320 vocabulary!
__global__ void dflash_topk16_stage1_kernel(const float* __restrict__ logits,
                                            float* __restrict__ part_vals,
                                            int32_t* __restrict__ part_ids,
                                            int vocab_size, int top_k) {
    int blk  = blockIdx.x;
    int row  = blockIdx.y;
    int tid  = threadIdx.x;
    int nblk = gridDim.x;

    // Align chunk to 4 floats so every thread does coalesced float4 LDG.128 loads!
    int v4     = vocab_size >> 2; // 62,080 for V=248,320
    int c4     = (v4 + nblk - 1) / nblk;
    int s4     = blk * c4;
    int e4     = min(v4, s4 + c4);

    const float4* lr4 = reinterpret_cast<const float4*>(logits + (size_t)row * vocab_size);

    constexpr int MAX_PER_THREAD = 8;
    float tv[MAX_PER_THREAD];
    int   ti[MAX_PER_THREAD];
    int   cnt = 0;
    for (int i4 = s4 + tid; i4 < e4 && cnt + 4 <= MAX_PER_THREAD; i4 += 256) {
        float4 fv = __ldg(lr4 + i4);
        int base = i4 << 2;
        tv[cnt + 0] = fv.x; ti[cnt + 0] = base + 0;
        tv[cnt + 1] = fv.y; ti[cnt + 1] = base + 1;
        tv[cnt + 2] = fv.z; ti[cnt + 2] = base + 2;
        tv[cnt + 3] = fv.w; ti[cnt + 3] = base + 3;
        cnt += 4;
    }

    __shared__ float s_v[8];
    __shared__ int   s_i[8];
    __shared__ int   s_win_id;
    int warp = tid >> 5;
    int lane = tid & 31;

    float*   out_v = part_vals + ((size_t)row * nblk + blk) * top_k;
    int32_t* out_i = part_ids  + ((size_t)row * nblk + blk) * top_k;

    for (int k = 0; k < top_k; ++k) {
        ValIdx best = {-FLT_MAX, -1};
        int best_slot = -1;
        for (int c = 0; c < cnt; ++c) {
            if (tv[c] > best.v) {
                best.v = tv[c];
                best.i = ti[c];
                best_slot = c;
            }
        }
        best = df_warp_max_vi(best);
        if (lane == 0) { s_v[warp] = best.v; s_i[warp] = best.i; }
        __syncthreads();
        if (warp == 0) {
            ValIdx wb = (lane < 8) ? ValIdx{s_v[lane], s_i[lane]} : ValIdx{-FLT_MAX, -1};
            wb = df_warp_max_vi(wb);
            if (lane == 0) {
                out_v[k] = wb.v;
                out_i[k] = wb.i;
                s_win_id = wb.i;
            }
        }
        __syncthreads();
        int win = s_win_id;
        if (best_slot >= 0 && ti[best_slot] == win) {
            tv[best_slot] = -FLT_MAX;
        }
    }
}

__global__ void dflash_topk16_stage2_kernel(const float* __restrict__ part_vals,
                                            const int32_t* __restrict__ part_ids,
                                            float* __restrict__ out_vals,
                                            int32_t* __restrict__ out_ids,
                                            int n_part_blocks, int top_k) {
    int row = blockIdx.y;
    int tid = threadIdx.x;

    const float*   pv = part_vals + ((size_t)row * n_part_blocks + tid) * top_k;
    const int32_t* pi = part_ids  + ((size_t)row * n_part_blocks + tid) * top_k;

    int cur = 0;
    float cur_v = (tid < n_part_blocks && cur < top_k) ? pv[0] : -FLT_MAX;
    int   cur_i = (tid < n_part_blocks && cur < top_k) ? pi[0] : -1;

    __shared__ float s_v[8];
    __shared__ int   s_i[8];
    __shared__ int   s_win_id;
    int warp = tid >> 5;
    int lane = tid & 31;

    float*   ov = out_vals + (size_t)row * top_k;
    int32_t* oi = out_ids  + (size_t)row * top_k;

    for (int k = 0; k < top_k; ++k) {
        ValIdx best = {cur_v, cur_i};
        best = df_warp_max_vi(best);
        if (lane == 0) { s_v[warp] = best.v; s_i[warp] = best.i; }
        __syncthreads();
        if (warp == 0) {
            ValIdx wb = (lane < 8) ? ValIdx{s_v[lane], s_i[lane]} : ValIdx{-FLT_MAX, -1};
            wb = df_warp_max_vi(wb);
            if (lane == 0) {
                ov[k] = wb.v;
                oi[k] = wb.i;
                s_win_id = wb.i;
            }
        }
        __syncthreads();
        if (cur_i == s_win_id && cur_i >= 0) {
            ++cur;
            if (cur < top_k) { cur_v = pv[cur]; cur_i = pi[cur]; }
            else             { cur_v = -FLT_MAX; cur_i = -1; }
        }
    }
}

// Helper: decode 1 element `r` (0..255) of row `row_id` from a GPU-resident selector codebook (R == 256)
__device__ __forceinline__ float df_decode_codebook_elem(GGMLType type, const uint8_t* __restrict__ table,
                                                         int32_t row_id, int r) {
    if (type == GGML_TYPE_Q4_K) {
        const block_q4_K& w = reinterpret_cast<const block_q4_K*>(table)[row_id];
        int is   = r >> 5; // 0..7
        int pair = is >> 1;
        int sub  = is & 1;
        int l    = r & 31;
        uint8_t sc, mn;
        df_get_scale_min_k4(is, w.scales, sc, mn);
        uint8_t q = __ldg(&w.qs[pair * 32 + l]);
        int nib = sub ? (q >> 4) : (q & 0xF);
        return df_half_u16_to_f32(__ldg(&w.d)) * (float)sc * (float)nib
             - df_half_u16_to_f32(__ldg(&w.dmin)) * (float)mn;
    } else if (type == GGML_TYPE_Q8_0) {
        const block_q8_0& w = reinterpret_cast<const block_q8_0*>(table)[(size_t)row_id * 8 + (r >> 5)];
        return df_half_u16_to_f32(__ldg(&w.d)) * (float)__ldg(&w.qs[r & 31]);
    } else if (type == GGML_TYPE_F16) {
        return df_half_u16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(table) + (size_t)row_id * 256 + r));
    } else if (type == GGML_TYPE_BF16) {
        uint32_t u = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(table) + (size_t)row_id * 256 + r) << 16;
        return __uint_as_float(u);
    } else {
        return __ldg(reinterpret_cast<const float*>(table) + (size_t)row_id * 256 + r);
    }
}

// 100% GPU-Resident 1-CTA Candidate Selector Walk (16 half-warps score all 16 candidates in parallel!)
// Replaces GPU sync + D2H + CPU Q4_K selector loop + H2D -> runs in ~6 us INSIDE the propose CUDA Graph!
__global__ void dflash_selector_walk_kernel(GGMLType pred_type, const uint8_t* __restrict__ pred_table,
                                            GGMLType succ_type, const uint8_t* __restrict__ succ_table,
                                            const float* __restrict__ tk_vals,   // [n_draft, 16]
                                            const int32_t* __restrict__ tk_ids,  // [n_draft, 16]
                                            const float* __restrict__ sel_hid,   // [n_draft, 256]
                                            const int32_t* __restrict__ d_params,// [2] = anchor_token
                                            const float* __restrict__ d_min_conf,
                                            int32_t* __restrict__ d_draft_out,   // [9] = {cur_k, anchor, d0..d6}
                                            int32_t* __restrict__ d_verify_toks, // optional [8] = {anchor, d0..d6}
                                            int n_draft, float logit_softcap) {
    int tid = threadIdx.x; // 0..255 (16 candidates x 16 threads/candidate)
    __shared__ float   s_a[256];
    __shared__ float   s_scores[16];
    __shared__ int32_t s_prev_tok;
    __shared__ float   s_cum_conf;
    __shared__ int32_t s_done;

    if (tid == 0) {
        int32_t anc = d_params[2];
        s_prev_tok = anc;
        s_cum_conf = 1.0f;
        s_done = 0;
        d_draft_out[0] = 0;
        d_draft_out[1] = anc;
        if (d_verify_toks) d_verify_toks[0] = anc;
    }
    __syncthreads();

    int c     = tid >> 4; // 0..15 candidate index
    int sub_t = tid & 15; // 0..15 thread within half-warp

    for (int j = 0; j < n_draft; ++j) {
        if (s_done != 0) break;

        // 1. All 256 threads decode predecessor[s_prev_tok] * sel_hid[j] in parallel!
        float p_val = df_decode_codebook_elem(pred_type, pred_table, s_prev_tok, tid);
        s_a[tid] = p_val * sel_hid[(size_t)j * 256 + tid];
        __syncthreads();

        // 2. All 16 candidates scored in parallel (16 threads/candidate, 16 dims/thread)!
        int32_t cid = tk_ids[j * 16 + c];
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            int r = k * 16 + sub_t;
            dot += s_a[r] * df_decode_codebook_elem(succ_type, succ_table, cid, r);
        }
        // Half-warp reduction (16 lanes: 0..15 and 16..31 independently!)
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        if (sub_t == 0) {
            float sc = tk_vals[j * 16 + c] + dot;
            if (logit_softcap > 0.0f) {
                sc = logit_softcap * tanhf(sc / logit_softcap);
            }
            s_scores[c] = sc;
        }
        __syncthreads();

        // 3. Exact Top-16 softmax confidence & cumulative confidence truncation
        if (tid == 0) {
            float best_sc = -FLT_MAX;
            int   best_c  = 0;
            for (int ci = 0; ci < 16; ++ci) {
                if (s_scores[ci] > best_sc) {
                    best_sc = s_scores[ci];
                    best_c  = ci;
                }
            }
            float z = 0.0f;
            for (int ci = 0; ci < 16; ++ci) z += expf(s_scores[ci] - best_sc);
            float conf = (z > 0.0f) ? (1.0f / z) : 0.0f;
            s_cum_conf *= conf;

            float mc = *d_min_conf;
            if (j >= 1 && mc > 0.0f && s_cum_conf < mc) {
                s_done = 1;
            } else {
                int32_t best_tok = tk_ids[j * 16 + best_c];
                d_draft_out[2 + j] = best_tok;
                if (d_verify_toks) d_verify_toks[1 + j] = best_tok;
                d_draft_out[0] = j + 1;
                s_prev_tok = best_tok;
            }
        }
        __syncthreads();
    }
}

} // namespace

DFlash2Drafter::~DFlash2Drafter() {
    if (propose_graph_exec_) cudaGraphExecDestroy(propose_graph_exec_);
    for (auto& kv : inject_graphs_) if (kv.second) cudaGraphExecDestroy(kv.second);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    for (void* p : gpu_allocs_) cudaFree(p);
    if (h_df_params_pin_) cudaFreeHost(h_df_params_pin_);
    if (h_min_conf_pin_)  cudaFreeHost(h_min_conf_pin_);
    if (h_draft_out_pin_) cudaFreeHost(h_draft_out_pin_);
}

DeviceTensor DFlash2Drafter::upload_tensor(const std::string& name) {
    DeviceTensor dt;
    const GGUFTensorInfo* ti = gguf_.find_tensor(name);
    if (!ti) {
        std::fprintf(stderr, "[dflash2] Missing required tensor: %s\n", name.c_str());
        std::abort();
    }
    dt.type   = ti->type;
    dt.ne0    = ti->ne[0];
    dt.ne1    = ti->ne[1];
    dt.ne2    = ti->ne[2];
    dt.nbytes = ti->nbytes;

    CUDA_CHECK(cudaMalloc(&dt.ptr, dt.nbytes));
    gpu_allocs_.push_back(dt.ptr);
    vram_bytes_ += dt.nbytes;

    std::vector<uint8_t> tmp(dt.nbytes);
    if (!gguf_.read_tensor_slice(*ti, 0, tmp.data(), dt.nbytes)) {
        std::fprintf(stderr, "[dflash2] Failed reading tensor: %s\n", name.c_str());
        std::abort();
    }
    CUDA_CHECK(cudaMemcpy(dt.ptr, tmp.data(), dt.nbytes, cudaMemcpyHostToDevice));
    return dt;
}

bool DFlash2Drafter::load(const std::string& gguf_path,
                          const DeviceTensor& target_tok_embd_gpu,
                          int target_vocab_size) {
    if (!gguf_.open_shard(gguf_path, /*use_mmap=*/false, false)) {
        std::fprintf(stderr, "[dflash2] Failed to open %s\n", gguf_path.c_str());
        return false;
    }

    cfg_.n_layers         = (int)gguf_.get_u32("dflash.block_count", 5);
    cfg_.hidden_size      = (int)gguf_.get_u32("dflash.embedding_length", 2048);
    cfg_.ff_size          = (int)gguf_.get_u32("dflash.feed_forward_length", 6144);
    cfg_.n_heads          = (int)gguf_.get_u32("dflash.attention.head_count", 16);
    cfg_.n_kv_heads       = (int)gguf_.get_u32("dflash.attention.head_count_kv", 2);
    cfg_.head_dim         = (int)gguf_.get_u32("dflash.attention.key_length", 128);
    cfg_.rope_dims        = (int)gguf_.get_u32("dflash.rope.dimension_count", 128);
    cfg_.rope_theta       = gguf_.get_f32("dflash.rope.freq_base", 10000000.0f);
    cfg_.rms_eps          = gguf_.get_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    cfg_.block_size       = (int)gguf_.get_u32("dflash.block_size", 8);
    cfg_.conv_kernel_size = (int)gguf_.get_u32("dflash.conv_kernel_size", 2);
    cfg_.conv_group_size  = (int)gguf_.get_u32("dflash.conv_group_size", 16);
    cfg_.selector_rank    = (int)gguf_.get_u32("dflash.selector_rank", 256);
    cfg_.selector_top_k   = (int)gguf_.get_u32("dflash.selector_top_k", 16);
    cfg_.sliding_window   = (int)gguf_.get_u32("dflash.attention.sliding_window", 2048);
    cfg_.logit_softcap    = gguf_.get_f32("dflash.final_logit_softcapping", 0.0f);
    cfg_.mask_token_id    = (int)gguf_.get_u32("tokenizer.ggml.mask_token_id", 248077);
    cfg_.vocab_size       = target_vocab_size;

    if (auto it = gguf_.kv_bool.find("dflash.attention.causal"); it != gguf_.kv_bool.end()) {
        cfg_.causal = it->second;
    }

    cfg_.target_layers.clear();
    if (auto it = gguf_.kv_arr_u32.find("dflash.target_layers"); it != gguf_.kv_arr_u32.end()) {
        for (uint32_t v : it->second) cfg_.target_layers.push_back((int)v);
    } else if (auto it2 = gguf_.kv_arr_i32.find("dflash.target_layers"); it2 != gguf_.kv_arr_i32.end()) {
        for (int32_t v : it2->second) cfg_.target_layers.push_back((int)v);
    } else if (auto it3 = gguf_.kv_arr_u64.find("dflash.target_layers"); it3 != gguf_.kv_arr_u64.end()) {
        for (uint64_t v : it3->second) cfg_.target_layers.push_back((int)v);
    } else {
        cfg_.target_layers = {20, 24, 28, 32, 36};
    }

    // Upload 100% of DFlash2 weights + BOTH selector codebooks straight into GDDR7 VRAM!
    fc_w_         = upload_tensor("fc.weight");
    enc_norm_     = upload_tensor("enc.output_norm.weight");
    out_norm_     = upload_tensor("output_norm.weight");
    sel_hidden_w_ = upload_tensor("selector_hidden.weight");
    sel_pred_w_   = upload_tensor("selector_predecessor.weight");
    sel_succ_w_   = upload_tensor("selector_successor.weight");

    layers_.resize(cfg_.n_layers);
    for (int l = 0; l < cfg_.n_layers; ++l) {
        std::string b = "blk." + std::to_string(l) + ".";
        auto& Y = layers_[l];
        Y.attn_norm      = upload_tensor(b + "attn_norm.weight");
        Y.ffn_norm       = upload_tensor(b + "ffn_norm.weight");
        Y.attn_q_norm    = upload_tensor(b + "attn_q_norm.weight");
        Y.attn_k_norm    = upload_tensor(b + "attn_k_norm.weight");
        Y.wq             = upload_tensor(b + "attn_q.weight");
        Y.wk             = upload_tensor(b + "attn_k.weight");
        Y.wv             = upload_tensor(b + "attn_v.weight");
        Y.wo             = upload_tensor(b + "attn_output.weight");
        Y.w_gate         = upload_tensor(b + "ffn_gate.weight");
        Y.w_up           = upload_tensor(b + "ffn_up.weight");
        Y.w_down         = upload_tensor(b + "ffn_down.weight");
        Y.attn_conv_base = upload_tensor(b + "attn_conv_base");
        Y.attn_conv_proj = upload_tensor(b + "attn_conv_proj.weight");
        Y.ffn_conv_base  = upload_tensor(b + "ffn_conv_base");
        Y.ffn_conv_proj  = upload_tensor(b + "ffn_conv_proj.weight");
    }

    auto alloc_gpu = [&](auto*& ptr, size_t count) {
        size_t nb = count * sizeof(*ptr);
        CUDA_CHECK(cudaMalloc(&ptr, nb));
        CUDA_CHECK(cudaMemset(ptr, 0, nb));
        gpu_allocs_.push_back(ptr);
        vram_bytes_ += nb;
    };

    int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;
    int q_dim  = cfg_.n_heads * cfg_.head_dim;
    int num_groups = cfg_.hidden_size / cfg_.conv_group_size;
    int coef_dim   = 2 * cfg_.conv_kernel_size * num_groups;

    alloc_gpu(d_k_cache_, (size_t)cfg_.n_layers * cfg_.sliding_window * kv_dim);
    alloc_gpu(d_v_cache_, (size_t)cfg_.n_layers * cfg_.sliding_window * kv_dim);

    alloc_gpu(d_x_,        (size_t)MAX_ROWS * cfg_.hidden_size);
    alloc_gpu(d_h_,        (size_t)MAX_ROWS * cfg_.hidden_size);
    alloc_gpu(d_hconv_,    (size_t)MAX_ROWS * cfg_.hidden_size);
    alloc_gpu(d_y_,        (size_t)MAX_ROWS * cfg_.hidden_size);
    alloc_gpu(d_coef_,     (size_t)MAX_ROWS * coef_dim);
    alloc_gpu(d_q_,        (size_t)MAX_ROWS * q_dim);
    alloc_gpu(d_k_,        (size_t)MAX_ROWS * kv_dim);
    alloc_gpu(d_v_,        (size_t)MAX_ROWS * kv_dim);
    alloc_gpu(d_attn_out_, (size_t)MAX_ROWS * q_dim);
    alloc_gpu(d_gate_,     (size_t)MAX_ROWS * cfg_.ff_size);
    alloc_gpu(d_up_,       (size_t)MAX_ROWS * cfg_.ff_size);
    alloc_gpu(d_sel_hid_,  (size_t)MAX_ROWS * cfg_.selector_rank);

    int max_k = std::max(n_taps() * cfg_.hidden_size, cfg_.ff_size);
    alloc_gpu(d_q8_, (size_t)MAX_ROWS * (max_k / 32));

    alloc_gpu(d_tk_part_vals_, (size_t)MAX_ROWS * TOPK_BLOCKS * cfg_.selector_top_k);
    alloc_gpu(d_tk_part_ids_,  (size_t)MAX_ROWS * TOPK_BLOCKS * cfg_.selector_top_k);
    alloc_gpu(d_tk_vals_,      (size_t)MAX_ROWS * cfg_.selector_top_k);
    alloc_gpu(d_tk_ids_,       (size_t)MAX_ROWS * cfg_.selector_top_k);

    alloc_gpu(d_mask_embd_, (size_t)cfg_.hidden_size);
    alloc_gpu(d_df_params_, 4);
    alloc_gpu(d_min_conf_,  1);
    alloc_gpu(d_draft_out_, 9);

    CUDA_CHECK(cudaHostAlloc(&h_df_params_pin_, 4 * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_min_conf_pin_,  1 * sizeof(float),   cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_draft_out_pin_, 9 * sizeof(int32_t), cudaHostAllocDefault));

    CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming));

    // Precompute mask token embedding directly on GPU from target_tok_embd_gpu!
    int32_t mask_id = cfg_.mask_token_id;
    CUDA_CHECK(cudaMemcpy(d_df_params_, &mask_id, sizeof(int32_t), cudaMemcpyHostToDevice));
    q4k::tok_embd_lookup_rows(target_tok_embd_gpu, d_df_params_, d_mask_embd_,
                              1, cfg_.hidden_size, cfg_.vocab_size, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::printf("[dflash2] Loaded 100%% GPU-resident %d-layer drafter + GPU selector codebooks (%.1f MiB VRAM, taps=[",
                cfg_.n_layers, vram_bytes_ / (1024.0 * 1024.0));
    for (size_t i = 0; i < cfg_.target_layers.size(); ++i)
        std::printf("%s%d", i ? "," : "", cfg_.target_layers[i]);
    std::printf("])\n");
    std::fflush(stdout);
    return true;
}

void DFlash2Drafter::reset() {
    valid_ctx_len_ = 0;
}

int DFlash2Drafter::target_tap_index(int il) const {
    for (size_t i = 0; i < cfg_.target_layers.size(); ++i) {
        if (cfg_.target_layers[i] == il) return (int)i;
    }
    return -1;
}

void DFlash2Drafter::capture_feature(const float* d_cur, float* d_feats_out, int M, int tap_idx, cudaStream_t stream) const {
    int total = M * cfg_.hidden_size;
    dflash_scatter_feat_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        d_cur, d_feats_out, M, cfg_.hidden_size, n_taps(), tap_idx);
}

void DFlash2Drafter::inject(const float* d_target_feats, int pos_start, int n_tokens,
                            cudaStream_t stream, cudaStream_t aux_stream) {
    if (n_tokens <= 0) return;

    h_df_params_pin_[3] = pos_start;
    CUDA_CHECK(cudaMemcpyAsync(d_df_params_ + 3, h_df_params_pin_ + 3, sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));

    uint64_t gkey = ((uint64_t)(uintptr_t)d_target_feats << 4) | (uint64_t)(n_tokens & 0xF);
    auto it = inject_graphs_.find(gkey);
    if (it == inject_graphs_.end()) {
        int D = cfg_.hidden_size;
        int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;
        size_t layer_kv_stride = (size_t)cfg_.sliding_window * kv_dim;

        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));

        q4k::linear_forward_auto(fc_w_, d_target_feats, d_q8_, d_y_, n_tokens, stream);
        q4k::rmsnorm_flat_q8(d_y_, (const float*)enc_norm_.ptr, d_h_, d_q8_, n_tokens, D, cfg_.rms_eps, stream);

        for (int l = 0; l < cfg_.n_layers; ++l) {
            const auto& Y = layers_[l];
            if (aux_stream) {
                CUDA_CHECK(cudaEventRecord(ev_fork_, stream));
                CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_fork_, 0));
                q4k::linear_forward(Y.wk, d_h_, d_q8_, d_k_, n_tokens, stream);
                q4k::linear_forward(Y.wv, d_h_, d_q8_, d_v_, n_tokens, aux_stream);
                CUDA_CHECK(cudaEventRecord(ev_join_, aux_stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join_, 0));
            } else {
                q4k::linear_forward(Y.wk, d_h_, d_q8_, d_k_, n_tokens, stream);
                q4k::linear_forward(Y.wv, d_h_, d_q8_, d_v_, n_tokens, stream);
            }
            dim3 grid(n_tokens, cfg_.n_kv_heads);
            dflash_kv_store_kernel<<<grid, cfg_.head_dim / 2, 0, stream>>>(
                d_k_, d_v_, (const float*)Y.attn_k_norm.ptr,
                d_k_cache_ + (size_t)l * layer_kv_stride,
                d_v_cache_ + (size_t)l * layer_kv_stride,
                n_tokens, d_df_params_, cfg_.n_kv_heads, cfg_.head_dim,
                cfg_.sliding_window, cfg_.rope_theta, cfg_.rms_eps);
        }

        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
        it = inject_graphs_.emplace(gkey, exec).first;
    }

    CUDA_CHECK(cudaGraphLaunch(it->second, stream));
    valid_ctx_len_ = pos_start + n_tokens;
}

void DFlash2Drafter::propose(int32_t anchor_token,
                             int pos,
                             int n_draft,
                             float min_cum_conf,
                             const DeviceTensor& target_output_w,
                             const DeviceTensor& target_tok_embd_gpu,
                             float* d_shared_logits,
                             int32_t* d_verify_toks_out,
                             std::vector<int32_t>& out_draft_tokens,
                             cudaStream_t stream,
                             cudaStream_t aux_stream) {
    int B = cfg_.block_size;
    n_draft = std::max(1, std::min(n_draft, B - 1));
    int D = cfg_.hidden_size;
    int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;
    size_t layer_kv_stride = (size_t)cfg_.sliding_window * kv_dim;
    int K = cfg_.selector_top_k;

    // Upload ONLY 16 bytes of scalar params ({pos, valid_ctx, anchor_token}, min_conf) -> ZERO CPU work!
    h_df_params_pin_[0] = pos;
    h_df_params_pin_[1] = valid_ctx_len_;
    h_df_params_pin_[2] = anchor_token;
    *h_min_conf_pin_    = min_cum_conf;
    CUDA_CHECK(cudaMemcpyAsync(d_df_params_, h_df_params_pin_, 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_min_conf_,  h_min_conf_pin_,  sizeof(float),       cudaMemcpyHostToDevice, stream));

    if (!propose_graph_exec_ || graph_n_draft_ != n_draft ||
        graph_logits_ptr_ != d_shared_logits || graph_out_w_ptr_ != target_output_w.ptr ||
        graph_vtoks_ptr_ != d_verify_toks_out) {
        if (propose_graph_exec_) {
            CUDA_CHECK(cudaGraphExecDestroy(propose_graph_exec_));
            propose_graph_exec_ = nullptr;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));

        // 1. GPU anchor embedding lookup + mask row fill (in parallel!)
        int total_bd   = B * D;
        int total_mask = (B - 1) * D;
        if (aux_stream) {
            CUDA_CHECK(cudaEventRecord(ev_fork_, stream));
            CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_fork_, 0));
            q4k::tok_embd_lookup_rows(target_tok_embd_gpu, d_df_params_ + 2, d_x_, 1, D, cfg_.vocab_size, stream);
            dflash_fill_masks_kernel<<<(total_mask + 255) / 256, 256, 0, aux_stream>>>(d_x_, d_mask_embd_, B, D);
            CUDA_CHECK(cudaEventRecord(ev_join_, aux_stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join_, 0));
        } else {
            q4k::tok_embd_lookup_rows(target_tok_embd_gpu, d_df_params_ + 2, d_x_, 1, D, cfg_.vocab_size, stream);
            dflash_fill_masks_kernel<<<(total_mask + 255) / 256, 256, 0, stream>>>(d_x_, d_mask_embd_, B, D);
        }

        auto is_fp_type = [](GGMLType t) {
            return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
        };

        // 2. All 5 DFlash2 layers with parallel wq || (wk, wv) and w_gate || w_up DAG forks!
        for (int l = 0; l < cfg_.n_layers; ++l) {
            const auto& Y = layers_[l];

            // --- Attention block ---
            q4k::rmsnorm_flat_q8(d_x_, (const float*)Y.attn_norm.ptr, d_h_, d_q8_, B, D, cfg_.rms_eps, stream);
            q4k::linear_forward(Y.attn_conv_proj, d_h_, d_q8_, d_coef_, B, stream);
            {
                int total_q8_blks = B * (D >> 5);
                bool need_f32 = is_fp_type(Y.wq.type) || is_fp_type(Y.wk.type) || is_fp_type(Y.wv.type);
                dflash_dynconv_side0_q8_kernel<<<(total_q8_blks + 7) / 8, dim3(32, 8), 0, stream>>>(
                    d_h_, d_coef_, (const float*)Y.attn_conv_base.ptr,
                    need_f32 ? d_hconv_ : nullptr, d_q8_,
                    B, D, B, cfg_.conv_group_size, cfg_.conv_kernel_size);
            }
            if (aux_stream) {
                CUDA_CHECK(cudaEventRecord(ev_fork_, stream));
                CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_fork_, 0));
                q4k::linear_forward(Y.wq, d_hconv_, d_q8_, d_q_, B, stream);
                q4k::linear_forward(Y.wk, d_hconv_, d_q8_, d_k_, B, aux_stream);
                q4k::linear_forward(Y.wv, d_hconv_, d_q8_, d_v_, B, aux_stream);
                CUDA_CHECK(cudaEventRecord(ev_join_, aux_stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join_, 0));
            } else {
                q4k::linear_forward(Y.wq, d_hconv_, d_q8_, d_q_, B, stream);
                q4k::linear_forward(Y.wk, d_hconv_, d_q8_, d_k_, B, stream);
                q4k::linear_forward(Y.wv, d_hconv_, d_q8_, d_v_, B, stream);
            }

            {
                dim3 grid_qk(B, cfg_.n_heads + cfg_.n_kv_heads);
                dflash_qk_norm_rope_kernel<<<grid_qk, cfg_.head_dim / 2, 0, stream>>>(
                    d_q_, d_k_, (const float*)Y.attn_q_norm.ptr, (const float*)Y.attn_k_norm.ptr,
                    B, d_df_params_, cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim, cfg_.rope_theta, cfg_.rms_eps);
            }
            {
                dim3 grid_attn(cfg_.n_heads, B);
                dflash_gqa_attn_kernel<<<grid_attn, 32, 0, stream>>>(
                    d_q_,
                    d_k_cache_ + (size_t)l * layer_kv_stride,
                    d_v_cache_ + (size_t)l * layer_kv_stride,
                    d_k_, d_v_, d_attn_out_,
                    B, d_df_params_, cfg_.sliding_window,
                    cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim, cfg_.causal);
            }

            q4k::linear_forward_auto(Y.wo, d_attn_out_, d_q8_, d_y_, B, stream);
            dflash_dynconv_kernel<<<(total_bd + 255) / 256, 256, 0, stream>>>(
                d_y_, d_coef_, (const float*)Y.attn_conv_base.ptr, d_x_,
                B, D, B, cfg_.conv_group_size, cfg_.conv_kernel_size, /*side=*/1, /*add=*/true);

            // --- MLP block ---
            q4k::rmsnorm_flat_q8(d_x_, (const float*)Y.ffn_norm.ptr, d_h_, d_q8_, B, D, cfg_.rms_eps, stream);
            q4k::linear_forward(Y.ffn_conv_proj, d_h_, d_q8_, d_coef_, B, stream);
            {
                int total_q8_blks = B * (D >> 5);
                bool need_f32 = is_fp_type(Y.w_gate.type) || is_fp_type(Y.w_up.type);
                dflash_dynconv_side0_q8_kernel<<<(total_q8_blks + 7) / 8, dim3(32, 8), 0, stream>>>(
                    d_h_, d_coef_, (const float*)Y.ffn_conv_base.ptr,
                    need_f32 ? d_hconv_ : nullptr, d_q8_,
                    B, D, B, cfg_.conv_group_size, cfg_.conv_kernel_size);
            }
            if (aux_stream) {
                CUDA_CHECK(cudaEventRecord(ev_fork_, stream));
                CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_fork_, 0));
                q4k::linear_forward(Y.w_gate, d_hconv_, d_q8_, d_gate_, B, stream);
                q4k::linear_forward(Y.w_up,   d_hconv_, d_q8_, d_up_,   B, aux_stream);
                CUDA_CHECK(cudaEventRecord(ev_join_, aux_stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join_, 0));
            } else {
                q4k::linear_forward(Y.w_gate, d_hconv_, d_q8_, d_gate_, B, stream);
                q4k::linear_forward(Y.w_up,   d_hconv_, d_q8_, d_up_,   B, stream);
            }

            q4k::silu_mul_q8(d_gate_, d_up_, d_q8_, B * cfg_.ff_size, stream);
            q4k::linear_forward(Y.w_down, nullptr, d_q8_, d_y_, B, stream);

            dflash_dynconv_kernel<<<(total_bd + 255) / 256, 256, 0, stream>>>(
                d_y_, d_coef_, (const float*)Y.ffn_conv_base.ptr, d_x_,
                B, D, B, cfg_.conv_group_size, cfg_.conv_kernel_size, /*side=*/1, /*add=*/true);
        }

        // 3. Final RMSNorm + inline Q8_1 on proposal rows 1..n_draft
        q4k::rmsnorm_flat_q8(d_x_ + D, (const float*)out_norm_.ptr, d_h_, d_q8_, n_draft, D, cfg_.rms_eps, stream);

        // 4. Target LM Head || Selector Hidden Proj -> Vectorized float4 Top-16!
        if (aux_stream) {
            CUDA_CHECK(cudaEventRecord(ev_fork_, stream));
            CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_fork_, 0));
            q4k::linear_forward(target_output_w, d_h_, d_q8_, d_shared_logits, n_draft, stream);
            dflash_topk16_stage1_kernel<<<dim3(TOPK_BLOCKS, n_draft), 256, 0, stream>>>(
                d_shared_logits, d_tk_part_vals_, d_tk_part_ids_, cfg_.vocab_size, K);
            dflash_topk16_stage2_kernel<<<dim3(1, n_draft), 256, 0, stream>>>(
                d_tk_part_vals_, d_tk_part_ids_, d_tk_vals_, d_tk_ids_, TOPK_BLOCKS, K);
            q4k::linear_forward(sel_hidden_w_, d_h_, d_q8_, d_sel_hid_, n_draft, aux_stream);
            CUDA_CHECK(cudaEventRecord(ev_join_, aux_stream));
            CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join_, 0));
        } else {
            q4k::linear_forward(target_output_w, d_h_, d_q8_, d_shared_logits, n_draft, stream);
            q4k::linear_forward(sel_hidden_w_,   d_h_, d_q8_, d_sel_hid_,      n_draft, stream);
            dflash_topk16_stage1_kernel<<<dim3(TOPK_BLOCKS, n_draft), 256, 0, stream>>>(
                d_shared_logits, d_tk_part_vals_, d_tk_part_ids_, cfg_.vocab_size, K);
            dflash_topk16_stage2_kernel<<<dim3(1, n_draft), 256, 0, stream>>>(
                d_tk_part_vals_, d_tk_part_ids_, d_tk_vals_, d_tk_ids_, TOPK_BLOCKS, K);
        }

        // 5. 100% GPU-Resident Candidate Selector Walk + Adaptive Confidence Truncation!
        dflash_selector_walk_kernel<<<1, 256, 0, stream>>>(
            sel_pred_w_.type, (const uint8_t*)sel_pred_w_.ptr,
            sel_succ_w_.type, (const uint8_t*)sel_succ_w_.ptr,
            d_tk_vals_, d_tk_ids_, d_sel_hid_,
            d_df_params_, d_min_conf_,
            d_draft_out_, d_verify_toks_out,
            n_draft, cfg_.logit_softcap);

        // 6. Download ONLY 36 bytes: {cur_k, anchor, d0..d6}!
        CUDA_CHECK(cudaMemcpyAsync(h_draft_out_pin_, d_draft_out_, 9 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));

        cudaGraph_t graph = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&propose_graph_exec_, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
        graph_n_draft_    = n_draft;
        graph_logits_ptr_ = d_shared_logits;
        graph_out_w_ptr_  = target_output_w.ptr;
        graph_vtoks_ptr_  = d_verify_toks_out;
    }

    CUDA_CHECK(cudaGraphLaunch(propose_graph_exec_, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    int cur_k = std::max(1, std::min(h_draft_out_pin_[0], n_draft));
    out_draft_tokens.resize(cur_k);
    for (int j = 0; j < cur_k; ++j) {
        out_draft_tokens[j] = h_draft_out_pin_[2 + j];
    }
}
