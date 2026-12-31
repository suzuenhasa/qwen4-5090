#include "dflash2.h"
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <cfloat>

namespace {

#define DF_PDL_WAIT()    do {} while (0)
#define DF_PDL_TRIGGER() do {} while (0)

template <typename Kernel, typename... Args>
static inline void df_launch_pdl(dim3 grid, dim3 block, cudaStream_t stream, Kernel k, Args... args) {
    // Tiny DFlash2 kernels (<10 CTAs) run faster with direct launch (PDL stays enabled on Trunk!)
    k<<<grid, block, 0, stream>>>(args...);
}

__device__ __forceinline__ float df_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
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
#endif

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

__device__ __forceinline__ void df_group8_store_q8_1(float4 v, block_q8_1* dst, int sub8) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    float d = amax / 127.0f;
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(v.x * inv_d)));
    int q1 = max(-127, min(127, __float2int_rn(v.y * inv_d)));
    int q2 = max(-127, min(127, __float2int_rn(v.z * inv_d)));
    int q3 = max(-127, min(127, __float2int_rn(v.w * inv_d)));
    int sum_q = q0 + q1 + q2 + q3;
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 4);
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);
    uint32_t packed = (uint32_t)(uint8_t)(int8_t)q0
                    | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                    | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                    | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    reinterpret_cast<uint32_t*>(dst->qs)[sub8] = packed;
    if (sub8 == 0) {
        dst->d = d;
        dst->s = d * (float)sum_q;
    }
}

__device__ __forceinline__ void df_ue8m0_scale(float amax, uint8_t& sf_u8, float& inv_scale) {
    if (amax <= 1e-35f) { sf_u8 = 1u; inv_scale = 0.0f; return; }
    float ratio = amax / 448.0f;
    uint32_t bits = __float_as_uint(ratio);
    int e = max(1, min(254, (int)((bits + 0x007FFFFFu) >> 23)));
    sf_u8     = (uint8_t)e;
    inv_scale = __uint_as_float((uint32_t)(254 - e) << 23);
}

__device__ __forceinline__ void df_warp_store_mxfp8(float v, uint32_t* dst_q8, uint8_t* dst_sf, int lane) {
    float amax = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    uint8_t sf_b; float inv;
    df_ue8m0_scale(amax, sf_b, inv);
    __nv_fp8_e4m3 fv(v * inv);
    uint32_t b = (uint32_t)fv.__x;
    uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b, 1);
    uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b, 2);
    uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b, 3);
    if ((lane & 3) == 0) dst_q8[lane >> 2] = b | (b1 << 8) | (b2 << 16) | (b3 << 24);
    if (lane == 0) *dst_sf = sf_b;
}

__device__ __forceinline__ void df_group8_store_mxfp8(float4 v, uint32_t* dst_q8, uint8_t* dst_sf, int sub8) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    uint8_t sf_b; float inv;
    df_ue8m0_scale(amax, sf_b, inv);
    __nv_fp8_e4m3 f0(v.x * inv), f1(v.y * inv), f2(v.z * inv), f3(v.w * inv);
    dst_q8[sub8] = (uint32_t)f0.__x | ((uint32_t)f1.__x << 8) | ((uint32_t)f2.__x << 16) | ((uint32_t)f3.__x << 24);
    if (sub8 == 0) *dst_sf = sf_b;
}

// Fused DFlash2 side=1 dynconv residual add + next RMSNorm + inline Q8_1 and/or MXFP8 (D=2048, 512T float4!)
// Supports optional Split-K partial reduction (split_k_y == 4 or 6 -> fuses Split-K w_down reduction with 0 extra launch!)
__global__ void __launch_bounds__(512, 2) dflash_dynconv_side1_add_rmsnorm_q8_kernel(
        const float* __restrict__ y_in,
        const float* __restrict__ coef,
        const float* __restrict__ base,
        float* __restrict__ x_res,
        const float* __restrict__ gamma,
        float* __restrict__ out_h,
        block_q8_1* __restrict__ out_q8,
        uint32_t*   __restrict__ out_mxq,
        uint8_t*    __restrict__ out_mxs,
        int block_size, int group_size, int taps,
        int out_row_start, int out_rows, float eps,
        int split_k_y) {
    constexpr int D  = 2048;
    constexpr int D4 = 512;
    constexpr int NB = 64;
    int t    = blockIdx.x;  // 0..B-1
    int tid  = threadIdx.x; // 0..511 (1 float4/thread -> ZERO loop!)
    int warp = tid >> 5;    // 0..15
    int lane = tid & 31;
    int sub8 = lane & 7;
    int blk  = warp * 4 + (lane >> 3);

    int c0 = tid * 4;
    int num_groups = D / group_size;
    int g = c0 / group_size;
    int coef_stride = 2 * taps * num_groups;
    const float* cf = coef + (size_t)t * coef_stride + (size_t)taps * num_groups;
    const float4* b4 = reinterpret_cast<const float4*>(base + (size_t)taps * D);
    const float4* y4 = reinterpret_cast<const float4*>(y_in);
    size_t sk_stride4 = (size_t)block_size * D4;

    auto load_y = [&](int row) -> float4 {
        float4 v = __ldg(y4 + (size_t)row * D4 + tid);
        for (int sk = 1; sk < split_k_y; ++sk) {
            float4 s = __ldg(y4 + (size_t)sk * sk_stride4 + (size_t)row * D4 + tid);
            v.x += s.x; v.y += s.y; v.z += s.z; v.w += s.w;
        }
        return v;
    };

    DF_PDL_WAIT();
    float c_0 = cf[g];
    float4 b0 = __ldg(b4 + tid);
    float4 yc = load_y(t);
    float4 dy = make_float4((b0.x + c_0) * yc.x, (b0.y + c_0) * yc.y,
                            (b0.z + c_0) * yc.z, (b0.w + c_0) * yc.w);
    int pos_in_blk = t % block_size;
    for (int tap = 1; tap < taps; ++tap) {
        if (pos_in_blk >= tap) {
            float ct = cf[(size_t)tap * num_groups + g];
            float4 bt = __ldg(b4 + (size_t)tap * D4 + tid);
            float4 yp = load_y(t - tap);
            dy.x += (bt.x + ct) * yp.x;
            dy.y += (bt.y + ct) * yp.y;
            dy.z += (bt.z + ct) * yp.z;
            dy.w += (bt.w + ct) * yp.w;
        }
    }

    float4* xr4 = reinterpret_cast<float4*>(x_res) + (size_t)t * D4;
    float4 xv = xr4[tid];
    xv.x += dy.x; xv.y += dy.y; xv.z += dy.z; xv.w += dy.w;
    xr4[tid] = xv;

    int out_r = t - out_row_start;
    if (out_r < 0 || out_r >= out_rows) return;

    float s2 = df_warp_sum(xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w);
    __shared__ float smem[16];
    if (lane == 0) smem[warp] = s2;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 16) ? smem[lane] : 0.0f;
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0) smem[0] = rsqrtf(v * (1.0f / (float)D) + eps);
    }
    __syncthreads();
    float sc = smem[0];

    float4 gm = __ldg(reinterpret_cast<const float4*>(gamma) + tid);
    float4 nv = make_float4(xv.x * sc * gm.x, xv.y * sc * gm.y, xv.z * sc * gm.z, xv.w * sc * gm.w);
    DF_PDL_TRIGGER();
    if (out_h) reinterpret_cast<float4*>(out_h)[(size_t)out_r * D4 + tid] = nv;
    if (out_q8) df_group8_store_q8_1(nv, &out_q8[(size_t)out_r * NB + blk], sub8);
    if (out_mxq && out_mxs) {
        size_t b32 = (size_t)out_r * NB + blk;
        df_group8_store_mxfp8(nv, out_mxq + b32 * 8, out_mxs + b32, sub8);
    }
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
                                               uint32_t* __restrict__ out_mxq,
                                               uint8_t*  __restrict__ out_mxs,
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

    DF_PDL_WAIT();
    float y = (base[c] + cf[g]) * x[idx];
    int pos_in_blk = t % block_size;
    for (int tap = 1; tap < taps; ++tap) {
        if (pos_in_blk >= tap) {
            y += (base[(size_t)tap * D + c] + cf[(size_t)tap * num_groups + g]) * x[idx - (size_t)tap * D];
        }
    }
    DF_PDL_TRIGGER();
    if (out_f32) out_f32[idx] = y;
    if (out_q8)  df_warp_store_q8_1(y, &out_q8[bid], lane);
    if (out_mxq && out_mxs) df_warp_store_mxfp8(y, out_mxq + (size_t)bid * 8, out_mxs + bid, lane);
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

// Reads pos_start from d_params[pos_param_idx] + pos_add so inject() captures cleanly into static CUDA Graphs!
__global__ void dflash_kv_store_kernel(const float* __restrict__ k_in,
                                       const float* __restrict__ v_in,
                                       int kv_row_stride,
                                       const float* __restrict__ k_norm_w,
                                       half* __restrict__ k_cache,
                                       half* __restrict__ v_cache,
                                       int n_tokens, const int32_t* __restrict__ d_params,
                                       int n_kv_heads, int head_dim,
                                       int window, float rope_theta, float eps,
                                       int pos_param_idx = 4, int pos_add = 0) {
    (void)n_tokens;
    int r = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int half_d = head_dim >> 1;
    if (d >= half_d) return;

    int pos_start = d_params[pos_param_idx] + pos_add;
    int kv_dim = n_kv_heads * head_dim;
    const float* kr = k_in + (size_t)r * kv_row_stride + h * head_dim;
    const float* vr = v_in + (size_t)r * kv_row_stride + h * head_dim;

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

// Fused Split-K Reduce + RMSNorm + Q8_1 and/or MXFP8 for DFlash2 inject fc_w (Split-K=5!)
__global__ void __launch_bounds__(512, 2) dflash_reduce_splitk_rmsnorm_q8_kernel(
        const float* __restrict__ y_part,
        const float* __restrict__ gamma,
        float* __restrict__ out_h,
        block_q8_1* __restrict__ out_q8,
        uint32_t*   __restrict__ out_mxq,
        uint8_t*    __restrict__ out_mxs,
        int M, int split_k, float eps) {
    constexpr int D4 = 512, NB = 64;
    int m = blockIdx.x, tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31, sub8 = lane & 7, blk = warp * 4 + (lane >> 3);
    const float4* yp4 = reinterpret_cast<const float4*>(y_part);
    size_t sk_stride4 = (size_t)M * D4;

    DF_PDL_WAIT();
    float4 xv = __ldg(yp4 + (size_t)m * D4 + tid);
    for (int sk = 1; sk < split_k; ++sk) {
        float4 s = __ldg(yp4 + (size_t)sk * sk_stride4 + (size_t)m * D4 + tid);
        xv.x += s.x; xv.y += s.y; xv.z += s.z; xv.w += s.w;
    }
    float s2 = df_warp_sum(xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w);
    __shared__ float smem[16];
    if (lane == 0) smem[warp] = s2;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 16) ? smem[lane] : 0.0f;
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8); v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2); v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0) smem[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float sc = smem[0];
    float4 gm = __ldg(reinterpret_cast<const float4*>(gamma) + tid);
    float4 nv = make_float4(xv.x*sc*gm.x, xv.y*sc*gm.y, xv.z*sc*gm.z, xv.w*sc*gm.w);
    DF_PDL_TRIGGER();
    if (out_h) reinterpret_cast<float4*>(out_h)[(size_t)m * D4 + tid] = nv;
    if (out_q8) df_group8_store_q8_1(nv, &out_q8[(size_t)m * NB + blk], sub8);
    if (out_mxq && out_mxs) {
        size_t b32 = (size_t)m * NB + blk;
        df_group8_store_mxfp8(nv, out_mxq + b32 * 8, out_mxs + b32, sub8);
    }
}

__global__ void dflash_qk_norm_rope_kernel(float* __restrict__ q,
                                           float* __restrict__ k,
                                           int q_stride, int k_stride,
                                           const float* __restrict__ q_norm_w,
                                           const float* __restrict__ k_norm_w,
                                           int rows, const int32_t* __restrict__ d_params,
                                           int n_heads, int n_kv_heads,
                                           int head_dim, float rope_theta, float eps) {
    (void)rows; (void)n_kv_heads;
    int r = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int half_d = head_dim >> 1;
    if (d >= half_d) return;

    int pos = d_params[0];
    bool is_q = (h < n_heads);
    float* ptr = is_q
        ? (q + (size_t)r * q_stride + h * head_dim)
        : (k + (size_t)r * k_stride + (h - n_heads) * head_dim);
    const float* nw = is_q ? q_norm_w : k_norm_w;

    DF_PDL_WAIT();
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
    DF_PDL_TRIGGER();
    ptr[d]          = x0 * cs - x1 * sn;
    ptr[d + half_d] = x1 * cs + x0 * sn;
}

// Shared-KV 8-Warp Split-KV DFlash2 GQA Attention (8x less KV cache traffic, 8x fewer CTAs!)
// Grid: (n_kv_heads=2, B=8) = 16 CTAs total, Block: (32, 8) = 256T:
//   - Loads each KV vector ONCE per position and updates all 8 Q-heads sharing kv_h simultaneously in registers!
//   - All 8 warps reduce their respective Q-head g=warp after 1 barrier and emit F32 / Q8_1 / MXFP8 in parallel!
[[maybe_unused]] __global__ void __launch_bounds__(256, 2) dflash_gqa_attn_shared_kv_kernel(
                                       const float* __restrict__ q,
                                       half*        __restrict__ k_cache,
                                       half*        __restrict__ v_cache,
                                       const float* __restrict__ k_blk,
                                       const float* __restrict__ v_blk,
                                       int q_stride, int kv_blk_stride,
                                       float*       __restrict__ out,
                                       block_q8_1*  __restrict__ out_q8,
                                       uint32_t*    __restrict__ out_mxq,
                                       uint8_t*     __restrict__ out_mxs,
                                       int rows, const int32_t* __restrict__ d_params, int window,
                                       int n_heads, int n_kv_heads, int head_dim,
                                       bool causal) {
    constexpr int GQA = 8;
    int kv_h = blockIdx.x;  // 0..1
    int r    = blockIdx.y;  // 0..B-1
    int lane = threadIdx.x; // 0..31 (4 contiguous dims/lane = 128 dims!)
    int warp = threadIdx.y; // 0..7  (8-way Split-KV during scan; Q-head 0..7 during merge!)
    int pos        = d_params[0];
    int valid_ctx  = d_params[1];
    int write_prov = d_params[3];
    int q_dim      = n_heads * head_dim;
    int kv_dim     = n_kv_heads * head_dim;
    float scale    = rsqrtf((float)head_dim);

    DF_PDL_WAIT();
    if (write_prov && warp == 0 && r < rows - 1) {
        int slot = (pos + r) % window;
        float4 kf = __ldg(reinterpret_cast<const float4*>(k_blk + (size_t)r * kv_blk_stride + kv_h * head_dim) + lane);
        float4 vf = __ldg(reinterpret_cast<const float4*>(v_blk + (size_t)r * kv_blk_stride + kv_h * head_dim) + lane);
        half* kp = k_cache + (size_t)slot * kv_dim + kv_h * head_dim + lane * 4;
        half* vp = v_cache + (size_t)slot * kv_dim + kv_h * head_dim + lane * 4;
        *reinterpret_cast<half2*>(kp)     = __float22half2_rn(make_float2(kf.x, kf.y));
        *reinterpret_cast<half2*>(kp + 2) = __float22half2_rn(make_float2(kf.z, kf.w));
        *reinterpret_cast<half2*>(vp)     = __float22half2_rn(make_float2(vf.x, vf.y));
        *reinterpret_cast<half2*>(vp + 2) = __float22half2_rn(make_float2(vf.z, vf.w));
    }

    float4 qr[GQA];
    float4 acc[GQA];
    float  m_max[GQA];
    float  l_sum[GQA];
    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        int h = kv_h * GQA + g;
        float4 qraw = __ldg(reinterpret_cast<const float4*>(q + (size_t)r * q_stride + h * head_dim) + lane);
        qr[g]    = make_float4(qraw.x * scale, qraw.y * scale, qraw.z * scale, qraw.w * scale);
        acc[g]   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m_max[g] = -FLT_MAX;
        l_sum[g] = 0.0f;
    }

    int q_pos     = pos + r;
    int ctx_end   = min(pos, valid_ctx);
    int ctx_lo    = max(0, q_pos - (window - 1));
    if (ctx_lo < valid_ctx - window) ctx_lo = valid_ctx - window;
    int n_ctx     = max(0, ctx_end - ctx_lo);
    int b_end     = causal ? (r + 1) : rows;
    int total_pos = n_ctx + b_end;

    for (int idx = warp; idx < total_pos; idx += 8) {
        float4 kv, vv;
        if (idx < n_ctx) {
            int slot = (ctx_lo + idx) % window;
            const half* kp = k_cache + (size_t)slot * kv_dim + kv_h * head_dim + lane * 4;
            const half* vp = v_cache + (size_t)slot * kv_dim + kv_h * head_dim + lane * 4;
            half2 kh0 = __ldg(reinterpret_cast<const half2*>(kp));
            half2 kh1 = __ldg(reinterpret_cast<const half2*>(kp + 2));
            half2 vh0 = __ldg(reinterpret_cast<const half2*>(vp));
            half2 vh1 = __ldg(reinterpret_cast<const half2*>(vp + 2));
            float2 kf0 = __half22float2(kh0), kf1 = __half22float2(kh1);
            float2 vf0 = __half22float2(vh0), vf1 = __half22float2(vh1);
            kv = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
            vv = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
        } else {
            int b = idx - n_ctx;
            kv = __ldg(reinterpret_cast<const float4*>(k_blk + (size_t)b * kv_blk_stride + kv_h * head_dim) + lane);
            vv = __ldg(reinterpret_cast<const float4*>(v_blk + (size_t)b * kv_blk_stride + kv_h * head_dim) + lane);
        }

        float dot[GQA];
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            dot[g] = qr[g].x * kv.x + qr[g].y * kv.y + qr[g].z * kv.z + qr[g].w * kv.w;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            #pragma unroll
            for (int g = 0; g < GQA; ++g) {
                dot[g] += __shfl_xor_sync(0xffffffffu, dot[g], off);
            }
        }
        #pragma unroll
        for (int g = 0; g < GQA; ++g) {
            float new_max = fmaxf(m_max[g], dot[g]);
            float exp_old = (l_sum[g] == 0.0f) ? 0.0f : expf(m_max[g] - new_max);
            float exp_new = expf(dot[g] - new_max);
            l_sum[g]  = l_sum[g] * exp_old + exp_new;
            acc[g].x  = acc[g].x * exp_old + exp_new * vv.x;
            acc[g].y  = acc[g].y * exp_old + exp_new * vv.y;
            acc[g].z  = acc[g].z * exp_old + exp_new * vv.z;
            acc[g].w  = acc[g].w * exp_old + exp_new * vv.w;
            m_max[g]  = new_max;
        }
    }

    __shared__ float  s_max[GQA][8];
    __shared__ float  s_sum[GQA][8];
    __shared__ float4 s_acc[GQA][8][32]; // 32 KB SMEM

    #pragma unroll
    for (int g = 0; g < GQA; ++g) {
        if (lane == 0) {
            s_max[g][warp] = m_max[g];
            s_sum[g][warp] = l_sum[g];
        }
        s_acc[g][warp][lane] = acc[g];
    }
    __syncthreads();

    // Warp `g = warp` (0..7) merges all 8 Split-KV slices for Q-head `h = kv_h * 8 + g` in parallel!
    int g = warp;
    int h = kv_h * GQA + g;
    float g_max = -FLT_MAX;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_sum[g][w] > 0.0f) g_max = fmaxf(g_max, s_max[g][w]);
    }
    float tot_sum = 0.0f;
    float4 comb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        float sc = (s_sum[g][w] > 0.0f) ? expf(s_max[g][w] - g_max) : 0.0f;
        tot_sum += s_sum[g][w] * sc;
        float4 aw = s_acc[g][w][lane];
        comb.x += aw.x * sc;
        comb.y += aw.y * sc;
        comb.z += aw.z * sc;
        comb.w += aw.w * sc;
    }
    float inv_l = (tot_sum > 0.0f) ? (1.0f / tot_sum) : 0.0f;
    float4 ov = make_float4(comb.x * inv_l, comb.y * inv_l, comb.z * inv_l, comb.w * inv_l);
    DF_PDL_TRIGGER();
    if (out) {
        reinterpret_cast<float4*>(out + (size_t)r * q_dim + h * head_dim)[lane] = ov;
    }
    if (out_q8) {
        block_q8_1* qb = out_q8 + ((size_t)r * n_heads + h) * 4 + (lane >> 3);
        df_group8_store_q8_1(ov, qb, lane & 7);
    }
    if (out_mxq && out_mxs) {
        size_t b32 = ((size_t)r * n_heads + h) * 4 + (lane >> 3);
        df_group8_store_mxfp8(ov, out_mxq + b32 * 8, out_mxs + b32, lane & 7);
    }
}

// Fallback Split-KV GQA Attention when n_heads != 8 * n_kv_heads
__global__ void __launch_bounds__(256, 2) dflash_gqa_attn_kernel(
                                       const float* __restrict__ q,
                                       half*        __restrict__ k_cache,
                                       half*        __restrict__ v_cache,
                                       const float* __restrict__ k_blk,
                                       const float* __restrict__ v_blk,
                                       int q_stride, int kv_blk_stride,
                                       float*       __restrict__ out,
                                       block_q8_1*  __restrict__ out_q8,
                                       uint32_t*    __restrict__ out_mxq,
                                       uint8_t*     __restrict__ out_mxs,
                                       int rows, const int32_t* __restrict__ d_params, int window,
                                       int n_heads, int n_kv_heads, int head_dim,
                                       bool causal) {
    int h    = blockIdx.x;
    int r    = blockIdx.y;
    int lane = threadIdx.x; // 0..31 (4 contiguous dims/lane = 128 dims!)
    int warp = threadIdx.y; // 0..7 (8-way Split-KV!)
    int pos       = d_params[0];
    int valid_ctx = d_params[1];
    int write_prov = d_params[3];
    int gqa_rep = n_heads / n_kv_heads;
    int kv_h   = h / gqa_rep;
    int q_dim  = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    float scale = rsqrtf((float)head_dim);

    DF_PDL_WAIT();
    // Optional zero-cost provisional KV write for 2-block chaining (only safe when pos+rows <= window, verified by host!)
    if (write_prov && warp == 0 && (h % gqa_rep) == 0 && r < rows - 1) {
        int slot = (pos + r) % window;
        float4 kf = __ldg(reinterpret_cast<const float4*>(k_blk + (size_t)r * kv_blk_stride + kv_h * head_dim) + lane);
        float4 vf = __ldg(reinterpret_cast<const float4*>(v_blk + (size_t)r * kv_blk_stride + kv_h * head_dim) + lane);
        half* kp = k_cache + (size_t)slot * kv_dim + kv_h * head_dim + lane * 4;
        half* vp = v_cache + (size_t)slot * kv_dim + kv_h * head_dim + lane * 4;
        *reinterpret_cast<half2*>(kp)     = __float22half2_rn(make_float2(kf.x, kf.y));
        *reinterpret_cast<half2*>(kp + 2) = __float22half2_rn(make_float2(kf.z, kf.w));
        *reinterpret_cast<half2*>(vp)     = __float22half2_rn(make_float2(vf.x, vf.y));
        *reinterpret_cast<half2*>(vp + 2) = __float22half2_rn(make_float2(vf.z, vf.w));
    }
    const float4 q4_raw = __ldg(reinterpret_cast<const float4*>(q + (size_t)r * q_stride + h * head_dim) + lane);
    float4 qr = make_float4(q4_raw.x * scale, q4_raw.y * scale, q4_raw.z * scale, q4_raw.w * scale);

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    int q_pos = pos + r;
    int ctx_end = min(pos, valid_ctx);
    int ctx_lo = max(0, q_pos - (window - 1));
    if (ctx_lo < valid_ctx - window) ctx_lo = valid_ctx - window;
    int n_ctx = max(0, ctx_end - ctx_lo);
    int b_end = causal ? (r + 1) : rows;
    int total_pos = n_ctx + b_end;

    for (int idx = warp; idx < total_pos; idx += 8) {
        float4 kv, vv;
        if (idx < n_ctx) {
            int slot = (ctx_lo + idx) % window;
            const half* kp = k_cache + (size_t)slot * kv_dim + kv_h * head_dim + lane * 4;
            const half* vp = v_cache + (size_t)slot * kv_dim + kv_h * head_dim + lane * 4;
            half2 kh0 = __ldg(reinterpret_cast<const half2*>(kp));
            half2 kh1 = __ldg(reinterpret_cast<const half2*>(kp + 2));
            half2 vh0 = __ldg(reinterpret_cast<const half2*>(vp));
            half2 vh1 = __ldg(reinterpret_cast<const half2*>(vp + 2));
            float2 kf0 = __half22float2(kh0), kf1 = __half22float2(kh1);
            float2 vf0 = __half22float2(vh0), vf1 = __half22float2(vh1);
            kv = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
            vv = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
        } else {
            int b = idx - n_ctx;
            kv = __ldg(reinterpret_cast<const float4*>(k_blk + (size_t)b * kv_blk_stride + kv_h * head_dim) + lane);
            vv = __ldg(reinterpret_cast<const float4*>(v_blk + (size_t)b * kv_blk_stride + kv_h * head_dim) + lane);
        }

        float dot = qr.x * kv.x + qr.y * kv.y + qr.z * kv.z + qr.w * kv.w;
        dot = df_warp_sum(dot);
        dot = __shfl_sync(0xffffffffu, dot, 0);

        float new_max = fmaxf(m_max, dot);
        float exp_old = (l_sum == 0.0f) ? 0.0f : expf(m_max - new_max);
        float exp_new = expf(dot - new_max);
        l_sum = l_sum * exp_old + exp_new;
        acc.x = acc.x * exp_old + exp_new * vv.x;
        acc.y = acc.y * exp_old + exp_new * vv.y;
        acc.z = acc.z * exp_old + exp_new * vv.z;
        acc.w = acc.w * exp_old + exp_new * vv.w;
        m_max = new_max;
    }

    __shared__ float  s_max[8];
    __shared__ float  s_sum[8];
    __shared__ float4 s_acc[8][32];

    if (lane == 0) {
        s_max[warp] = m_max;
        s_sum[warp] = l_sum;
    }
    s_acc[warp][lane] = acc;
    __syncthreads();

    if (warp == 0) {
        float g_max = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_sum[w] > 0.0f) g_max = fmaxf(g_max, s_max[w]);
        }
        float wsc[8];
        float tot_sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float sc = (s_sum[w] > 0.0f) ? expf(s_max[w] - g_max) : 0.0f;
            wsc[w] = sc;
            tot_sum += s_sum[w] * sc;
        }
        float inv_l = (tot_sum > 0.0f) ? (1.0f / tot_sum) : 0.0f;

        float4 comb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float4 aw = s_acc[w][lane];
            comb.x += aw.x * wsc[w];
            comb.y += aw.y * wsc[w];
            comb.z += aw.z * wsc[w];
            comb.w += aw.w * wsc[w];
        }
        float4 ov = make_float4(comb.x * inv_l, comb.y * inv_l, comb.z * inv_l, comb.w * inv_l);
        DF_PDL_TRIGGER();
        if (out) {
            reinterpret_cast<float4*>(out + (size_t)r * q_dim + h * head_dim)[lane] = ov;
        }
        if (out_q8) {
            block_q8_1* qb = out_q8 + ((size_t)r * n_heads + h) * 4 + (lane >> 3);
            df_group8_store_q8_1(ov, qb, lane & 7);
        }
        if (out_mxq && out_mxs) {
            size_t b32 = ((size_t)r * n_heads + h) * 4 + (lane >> 3);
            df_group8_store_mxfp8(ov, out_mxq + b32 * 8, out_mxs + b32, lane & 7);
        }
    }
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
    } else if (type == GGML_TYPE_Q6_K) {
        const block_q6_K& w = reinterpret_cast<const block_q6_K*>(table)[row_id];
        int n128 = r >> 7;        // 0..1
        int rem  = r & 127;
        int q32  = rem >> 5;      // 0..3
        int l    = rem & 31;      // 0..31
        uint8_t qlb = __ldg(&w.ql[n128 * 64 + (q32 & 1) * 32 + l]);
        int ql_nib  = (q32 >= 2) ? (qlb >> 4) : (qlb & 0xF);
        int qh_2b   = (__ldg(&w.qh[n128 * 32 + l]) >> (2 * q32)) & 3;
        int q       = (ql_nib | (qh_2b << 4)) - 32;
        return df_half_u16_to_f32(__ldg(&w.d)) * (float)__ldg(&w.scales[r >> 4]) * (float)q;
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

// GPU load-time Q4_K -> FP8 E4M3 + FP16 row-scale transcoder for selector codebooks (R = 256)
[[maybe_unused]] __global__ void dflash_transcode_codebook_fp8_kernel(GGMLType src_type,
                                                     const uint8_t* __restrict__ src_table,
                                                     uint8_t* __restrict__ dst_fp8,
                                                     half*    __restrict__ dst_sc,
                                                     int vocab_size) {
    int row = blockIdx.x;
    if (row >= vocab_size) return;
    int tid  = threadIdx.x; // 0..255
    int warp = tid >> 5;
    int lane = tid & 31;

    float v = df_decode_codebook_elem(src_type, src_table, row, tid);
    float wmax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));

    __shared__ float sm[8];
    if (lane == 0) sm[warp] = wmax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? sm[lane] : 0.0f;
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        if (lane == 0) {
            half hsc = __float2half((m > 0.0f) ? (m / 448.0f) : 1.0f);
            float fsc = __half2float(hsc);
            if (fsc <= 0.0f) { hsc = __float2half(1e-7f); fsc = __half2float(hsc); }
            dst_sc[row] = hsc;
            sm[0] = 1.0f / fsc;
        }
    }
    __syncthreads();
    __nv_fp8_e4m3 fp(v * sm[0]);
    dst_fp8[(size_t)row * 256 + tid] = fp.__x;
}

// 100% GPU-Resident 1-CTA Candidate Selector Walk + CASD-5090 Renewal-Reward Horizon + Zero-Sync d_M_actual!
__global__ void dflash_selector_walk_kernel(GGMLType pred_type, const uint8_t* __restrict__ pred_table,
                                            const uint8_t* __restrict__ pred_fp8, const half* __restrict__ pred_sc,
                                            GGMLType succ_type, const uint8_t* __restrict__ succ_table,
                                            const uint8_t* __restrict__ succ_fp8, const half* __restrict__ succ_sc,
                                            const float* __restrict__ tk_vals,   // [n_draft, 16]
                                            const int32_t* __restrict__ tk_ids,  // [n_draft, 16]
                                            const float* __restrict__ sel_hid,   // [n_draft, 256]
                                            const int32_t* __restrict__ d_params,// [2] = anchor_token
                                            const float* __restrict__ d_min_conf,
                                            const CASDDeviceParams* __restrict__ d_casd,
                                            const int32_t* __restrict__ d_casd_tags,
                                            int32_t* __restrict__ d_draft_out,   // [10] = {cur_k, anchor, d0..d6, conf}
                                            int32_t* __restrict__ d_verify_toks, // optional [8] = {anchor, d0..d6}
                                            int32_t* __restrict__ d_M_actual_out,// optional [1] = cur_k + 1
                                            int n_draft, float logit_softcap) {
    int tid = threadIdx.x; // 0..255 (16 candidates x 16 threads/candidate)
    __shared__ float   s_a[256];
    __shared__ float   s_scores[16];
    __shared__ int32_t s_prev_tok;
    __shared__ float   s_cum_conf;
    __shared__ float   s_E_prev;
    __shared__ float   s_C_prev;
    __shared__ float   s_V_prev;
    DF_PDL_WAIT();
    __shared__ int32_t s_done;

    if (tid == 0) {
        int32_t anc = d_params[2];
        s_prev_tok = anc;
        s_cum_conf = 1.0f;
        s_done = 0;
        d_draft_out[0] = 0;
        d_draft_out[1] = anc;
        d_draft_out[9] = __float_as_int(1.0f);
        if (d_verify_toks)  d_verify_toks[0] = anc;
        if (d_M_actual_out) *d_M_actual_out  = 1;

        if (d_casd && d_casd->enabled != 0) {
            bool anc_hit = d_casd_tags && (d_casd_tags[anc & 1023] == anc);
            float c0 = d_casd->c_group_ms * d_casd->ema_raw_groups * d_casd->disc[0]
                     * (anc_hit ? d_casd->l2_hit_factor : 1.0f);
            s_E_prev = 1.0f;
            s_C_prev = c0;
            s_V_prev = 1.0f / fmaxf(d_casd->T_base_ms + c0, 1e-4f);
        } else {
            s_E_prev = 1.0f;
            s_C_prev = 0.0f;
            s_V_prev = 0.0f;
        }
    }
    __syncthreads();

    int c     = tid >> 4; // 0..15 candidate index
    int sub_t = tid & 15; // 0..15 thread within half-warp

    for (int j = 0; j < n_draft; ++j) {
        if (s_done != 0) break;

        // 1. All 256 threads decode predecessor[s_prev_tok] * sel_hid[j] in parallel!
        float p_val;
        if (pred_fp8 && pred_sc) {
            __nv_fp8_e4m3 fp;
            fp.__x = __ldg(pred_fp8 + (size_t)s_prev_tok * 256 + tid);
            p_val = (float)fp * __half2float(__ldg(pred_sc + s_prev_tok));
        } else {
            p_val = df_decode_codebook_elem(pred_type, pred_table, s_prev_tok, tid);
        }
        s_a[tid] = p_val * sel_hid[(size_t)j * 256 + tid];
        __syncthreads();

        // 2. All 16 candidates scored in parallel (1x coalesced LDG.128 per thread when FP8 codebook is active!)
        int32_t cid = tk_ids[j * 16 + c];
        float dot = 0.0f;
        if (succ_fp8 && succ_sc) {
            uint4 q16 = __ldg(reinterpret_cast<const uint4*>(succ_fp8 + (size_t)cid * 256) + sub_t);
            const uint8_t* qb = reinterpret_cast<const uint8_t*>(&q16);
            int base_r = sub_t * 16;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                __nv_fp8_e4m3 fp;
                fp.__x = qb[i];
                dot += s_a[base_r + i] * (float)fp;
            }
            dot *= __half2float(__ldg(succ_sc + cid));
        } else {
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                int r = k * 16 + sub_t;
                dot += s_a[r] * df_decode_codebook_elem(succ_type, succ_table, cid, r);
            }
        }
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

        // 3. Exact Top-16 softmax confidence + CASD-5090 Renewal-Reward or static confidence truncation!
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
            float cand_cum = s_cum_conf * conf;
            int32_t best_tok = tk_ids[j * 16 + best_c];
            float mc = *d_min_conf;

            bool stop = false;
            if (d_casd && d_casd->enabled != 0) {
                int m = j + 1;
                float q_m = powf(fmaxf(cand_cum, 1e-6f), d_casd->gamma);
                bool l2_hit = d_casd_tags && (d_casd_tags[best_tok & 1023] == best_tok);
                float dC = d_casd->c_group_ms * d_casd->ema_raw_groups * d_casd->disc[min(m, 7)]
                         * (l2_hit ? d_casd->l2_hit_factor : 1.0f);
                float E_cur = s_E_prev + q_m;
                float C_cur = s_C_prev + dC;
                float T_cur = d_casd->T_base_ms + C_cur + (1.0f - q_m) * d_casd->replay_pen_ms;
                float V_cur = E_cur / fmaxf(T_cur, 1e-4f);
                bool below_floor = (j >= 1 && mc > 0.0f && cand_cum < mc * 0.45f);
                bool rr_stop     = ((j >= 1 || d_casd->allow_k0 != 0) && (V_cur < s_V_prev));
                if (below_floor || rr_stop) {
                    stop = true;
                } else {
                    s_E_prev = E_cur;
                    s_C_prev = C_cur;
                    s_V_prev = V_cur;
                }
            } else {
                if (j >= 1 && mc > 0.0f && cand_cum < mc) stop = true;
            }

            if (stop) {
                s_done = 1;
            } else {
                s_cum_conf = cand_cum;
                d_draft_out[2 + j] = best_tok;
                if (d_verify_toks)  d_verify_toks[1 + j] = best_tok;
                d_draft_out[0] = j + 1;
                d_draft_out[9] = __float_as_int(s_cum_conf);
                if (d_M_actual_out) *d_M_actual_out = j + 2;
                s_prev_tok = best_tok;
            }
        }
        __syncthreads();
    }
}

} // namespace

DFlash2Drafter::~DFlash2Drafter() {
    for (auto& kv : propose_graphs_) if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto& kv : inject_graphs_)  if (kv.second) cudaGraphExecDestroy(kv.second);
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
                          int target_vocab_size,
                          bool use_w4a8,
                          bool use_w8a8) {
    if (!gguf_.open_shard(gguf_path, /*use_mmap=*/false, false)) {
        std::fprintf(stderr, "[dflash2] Failed to open %s\n", gguf_path.c_str());
        return false;
    }
    use_w4a8_ = use_w4a8 && q4k::nvfp4_runtime_supported();
    use_w8a8_ = (!use_w4a8_) && use_w8a8 && q4k::nvfp4_runtime_supported();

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
        // Zero-extra-VRAM fused wqkv [wq; wk; wv] when all 3 share type & K (deletes 10 launches + 5 fork/joins!)
        if (Y.wq.type == Y.wk.type && Y.wq.type == Y.wv.type && Y.wq.ne0 == Y.wk.ne0 && Y.wq.ne0 == Y.wv.ne0) {
            size_t tot_b = Y.wq.nbytes + Y.wk.nbytes + Y.wv.nbytes;
            void* p_qkv = nullptr;
            CUDA_CHECK(cudaMalloc(&p_qkv, tot_b));
            CUDA_CHECK(cudaMemcpy(p_qkv, Y.wq.ptr, Y.wq.nbytes, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy((uint8_t*)p_qkv + Y.wq.nbytes, Y.wk.ptr, Y.wk.nbytes, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy((uint8_t*)p_qkv + Y.wq.nbytes + Y.wk.nbytes, Y.wv.ptr, Y.wv.nbytes, cudaMemcpyDeviceToDevice));
            // Free individual buffers & point wq/wk/wv into fused wqkv (0 extra VRAM!)
            auto free_sub = [&](void* p) {
                auto it = std::find(gpu_allocs_.begin(), gpu_allocs_.end(), p);
                if (it != gpu_allocs_.end()) gpu_allocs_.erase(it);
                CUDA_CHECK(cudaFree(p));
            };
            free_sub(Y.wq.ptr); free_sub(Y.wk.ptr); free_sub(Y.wv.ptr);
            gpu_allocs_.push_back(p_qkv);
            Y.wq.ptr = p_qkv;
            Y.wk.ptr = (uint8_t*)p_qkv + Y.wq.nbytes;
            Y.wv.ptr = (uint8_t*)p_qkv + Y.wq.nbytes + Y.wk.nbytes;
            Y.wqkv = {p_qkv, Y.wq.type, Y.wq.ne0, Y.wq.ne1 + Y.wk.ne1 + Y.wv.ne1, 1, tot_b, false, false};
        }
        Y.wo             = upload_tensor(b + "attn_output.weight");
        Y.w_gate         = upload_tensor(b + "ffn_gate.weight");
        Y.w_up           = upload_tensor(b + "ffn_up.weight");
        Y.w_down         = upload_tensor(b + "ffn_down.weight");
        Y.attn_conv_base = upload_tensor(b + "attn_conv_base");
        Y.attn_conv_proj = upload_tensor(b + "attn_conv_proj.weight");
        Y.ffn_conv_base  = upload_tensor(b + "ffn_conv_base");
        Y.ffn_conv_proj  = upload_tensor(b + "ffn_conv_proj.weight");

        // Optional Blackwell sm_120a W4A8 or Lossless 8-bit W8A8 packing for DFlash2 propose & inject GEMMs!
        if ((use_w4a8_ || use_w8a8_) && cfg_.hidden_size == 2048 && cfg_.ff_size == 6144 && cfg_.block_size <= 8) {
            auto deq_to_gpu = [&](const std::string& tname, float*& d_tmp, int& out_N, int& out_K) {
                const auto* ti = gguf_.find_tensor(tname);
                out_K = (int)ti->ne[0]; out_N = (int)ti->ne[1];
                std::vector<uint8_t> raw(ti->nbytes);
                gguf_.read_tensor_slice(*ti, 0, raw.data(), ti->nbytes);
                std::vector<float> f32((size_t)out_N * out_K);
                size_t rb = ggml_row_nbytes(ti->type, out_K);
                for (int r = 0; r < out_N; ++r) dequant_row_host(ti->type, raw.data() + (size_t)r * rb, f32.data() + (size_t)r * out_K, out_K);
                CUDA_CHECK(cudaMalloc(&d_tmp, f32.size() * sizeof(float)));
                CUDA_CHECK(cudaMemcpy(d_tmp, f32.data(), f32.size() * sizeof(float), cudaMemcpyHostToDevice));
            };
            auto pack_w4 = [&](const float* d_f32, int N, int K) -> MXW4Tensor {
                MXW4Tensor t{}; t.N = N; t.N_pad = ((N + 15) / 16) * 16; t.K = K;
                size_t qb = 0; t.nbytes = q4k::mx_w4_matrix_bytes(N, K, &qb);
                CUDA_CHECK(cudaMalloc(&t.ptr, t.nbytes));
                gpu_allocs_.push_back(t.ptr); vram_bytes_ += t.nbytes;
                t.q_ptr = (uint4*)t.ptr; t.sf_ptr = (uint16_t*)((uint8_t*)t.ptr + qb);
                q4k::mx_pack_w4_from_f32(d_f32, N, K, t.ptr, 0);
                return t;
            };
            auto pack_w8 = [&](const float* d_f32, int N, int K) -> MXW8Tensor {
                MXW8Tensor t{}; t.N = N; t.N_pad = ((N + 15) / 16) * 16; t.K = K;
                size_t qb = 0; t.nbytes = q4k::mx_w8_matrix_bytes(N, K, &qb);
                CUDA_CHECK(cudaMalloc(&t.ptr, t.nbytes));
                gpu_allocs_.push_back(t.ptr); vram_bytes_ += t.nbytes;
                t.q_ptr = (uint4*)t.ptr; t.sf_ptr = (uint8_t*)t.ptr + qb;
                q4k::mx_pack_w8_from_f32(d_f32, N, K, t.ptr, 0);
                return t;
            };
            auto free_dt = [&](DeviceTensor& dt) {
                if (!dt.ptr) return;
                auto it = std::find(gpu_allocs_.begin(), gpu_allocs_.end(), dt.ptr);
                if (it != gpu_allocs_.end()) gpu_allocs_.erase(it);
                vram_bytes_ -= dt.nbytes;
                cudaFree(dt.ptr); dt.ptr = nullptr;
            };

            // Pack wqkv = [wq; wk; wv] (W8A8 lossless or W4A8) AND wkv = [wk; wv] (W8A8 single-launch inject!)
            float *dq = nullptr, *dk = nullptr, *dv = nullptr, *dqkv = nullptr;
            int nq, nk, nv, kk;
            deq_to_gpu(b + "attn_q.weight", dq, nq, kk);
            deq_to_gpu(b + "attn_k.weight", dk, nk, kk);
            deq_to_gpu(b + "attn_v.weight", dv, nv, kk);
            CUDA_CHECK(cudaMalloc(&dqkv, (size_t)(nq + nk + nv) * kk * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dqkv, dq, (size_t)nq * kk * 4, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(dqkv + (size_t)nq * kk, dk, (size_t)nk * kk * 4, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(dqkv + (size_t)(nq + nk) * kk, dv, (size_t)nv * kk * 4, cudaMemcpyDeviceToDevice));
            if (use_w8a8_) Y.mx8_wqkv = pack_w8(dqkv, nq + nk + nv, kk);
            else           Y.mx_wqkv  = pack_w4(dqkv, nq + nk + nv, kk);
            Y.mx_wkv = pack_w8(dqkv + (size_t)nq * kk, nk + nv, kk);
            cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dqkv);

            float *dwo = nullptr; int nwo, kwo;
            deq_to_gpu(b + "attn_output.weight", dwo, nwo, kwo);
            if (use_w8a8_) Y.mx8_wo = pack_w8(dwo, nwo, kwo);
            else           Y.mx_wo  = pack_w4(dwo, nwo, kwo);
            cudaFree(dwo);

            float *dg = nullptr, *du = nullptr; int ng, nu, kg;
            deq_to_gpu(b + "ffn_gate.weight", dg, ng, kg);
            deq_to_gpu(b + "ffn_up.weight",   du, nu, kg);
            if (use_w8a8_) {
                MXW8Tensor t{}; t.N = 2 * ng; t.N_pad = ((2 * ng + 15) / 16) * 16; t.K = kg;
                size_t qb = 0; t.nbytes = q4k::mx_w8_matrix_bytes(t.N, kg, &qb);
                CUDA_CHECK(cudaMalloc(&t.ptr, t.nbytes));
                gpu_allocs_.push_back(t.ptr); vram_bytes_ += t.nbytes;
                t.q_ptr = (uint4*)t.ptr; t.sf_ptr = (uint8_t*)t.ptr + qb;
                q4k::mx_pack_w8_gate_up_paired(dg, du, ng, kg, t.ptr, 0);
                Y.mx8_ffn_gu = t;
            } else {
                MXW4Tensor t{}; t.N = 2 * ng; t.N_pad = ((2 * ng + 15) / 16) * 16; t.K = kg;
                size_t qb = 0; t.nbytes = q4k::mx_w4_matrix_bytes(t.N, kg, &qb);
                CUDA_CHECK(cudaMalloc(&t.ptr, t.nbytes));
                gpu_allocs_.push_back(t.ptr); vram_bytes_ += t.nbytes;
                t.q_ptr = (uint4*)t.ptr; t.sf_ptr = (uint16_t*)((uint8_t*)t.ptr + qb);
                q4k::mx_pack_w4_gate_up_paired(dg, du, ng, kg, t.ptr, 0);
                Y.mx_ffn_gu = t;
            }
            cudaFree(dg); cudaFree(du);

            float *dd = nullptr; int nd, kd;
            deq_to_gpu(b + "ffn_down.weight", dd, nd, kd);
            if (use_w8a8_) Y.mx8_w_down = pack_w8(dd, nd, kd);
            else           Y.mx_w_down  = pack_w4(dd, nd, kd);
            cudaFree(dd);

            float *dacp = nullptr, *dfcp = nullptr; int nacp, kacp, nfcp, kfcp;
            deq_to_gpu(b + "attn_conv_proj.weight", dacp, nacp, kacp);
            deq_to_gpu(b + "ffn_conv_proj.weight",  dfcp, nfcp, kfcp);
            if (kacp == 2048 && (nacp & 15) == 0) Y.mx_attn_conv_proj = pack_w8(dacp, nacp, kacp);
            if (kfcp == 2048 && (nfcp & 15) == 0) Y.mx_ffn_conv_proj  = pack_w8(dfcp, nfcp, kfcp);
            cudaFree(dacp); cudaFree(dfcp);

            CUDA_CHECK(cudaDeviceSynchronize());

            // Free raw GGUF layer tensors replaced by MX W4A8/W8A8 so net extra VRAM is ~0 MB!
            if (Y.wqkv.ptr && Y.mx_wkv.ptr) {
                free_dt(Y.wqkv);
                Y.wq.ptr = Y.wk.ptr = Y.wv.ptr = nullptr;
            }
            free_dt(Y.wo); free_dt(Y.w_gate); free_dt(Y.w_up); free_dt(Y.w_down);
            if (Y.mx_attn_conv_proj.ptr) free_dt(Y.attn_conv_proj);
            if (Y.mx_ffn_conv_proj.ptr)  free_dt(Y.ffn_conv_proj);
        }
    }

    // Keep fc.weight in exact Q4_K IMMA16 Split-K=5 and selector codebooks in exact 16-scale Q6_K (0% acceptance loss!);
    // pack sel_hidden_w (256 x 2048 -> lossless MXW8 Split-K=8)!
    if ((use_w4a8_ || use_w8a8_) && cfg_.hidden_size == 2048 && cfg_.block_size <= 8) {
        auto free_dt = [&](DeviceTensor& dt) {
            if (!dt.ptr) return;
            auto it = std::find(gpu_allocs_.begin(), gpu_allocs_.end(), dt.ptr);
            if (it != gpu_allocs_.end()) gpu_allocs_.erase(it);
            vram_bytes_ -= dt.nbytes;
            cudaFree(dt.ptr); dt.ptr = nullptr;
        };
        if (sel_hidden_w_.ne1 == 256 && sel_hidden_w_.ne0 == 2048) {
            const auto* ti = gguf_.find_tensor("selector_hidden.weight");
            std::vector<uint8_t> raw(ti->nbytes);
            gguf_.read_tensor_slice(*ti, 0, raw.data(), ti->nbytes);
            std::vector<float> f32((size_t)256 * 2048);
            size_t rb = ggml_row_nbytes(ti->type, 2048);
            for (int r = 0; r < 256; ++r) dequant_row_host(ti->type, raw.data() + (size_t)r * rb, f32.data() + (size_t)r * 2048, 2048);
            float* d_tmp = nullptr;
            CUDA_CHECK(cudaMalloc(&d_tmp, f32.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_tmp, f32.data(), f32.size() * sizeof(float), cudaMemcpyHostToDevice));
            mx_sel_hidden_w_.N = 256; mx_sel_hidden_w_.N_pad = 256; mx_sel_hidden_w_.K = 2048;
            size_t qb = 0; mx_sel_hidden_w_.nbytes = q4k::mx_w8_matrix_bytes(256, 2048, &qb);
            CUDA_CHECK(cudaMalloc(&mx_sel_hidden_w_.ptr, mx_sel_hidden_w_.nbytes));
            gpu_allocs_.push_back(mx_sel_hidden_w_.ptr); vram_bytes_ += mx_sel_hidden_w_.nbytes;
            mx_sel_hidden_w_.q_ptr = (uint4*)mx_sel_hidden_w_.ptr; mx_sel_hidden_w_.sf_ptr = (uint8_t*)mx_sel_hidden_w_.ptr + qb;
            q4k::mx_pack_w8_from_f32(d_tmp, 256, 2048, mx_sel_hidden_w_.ptr, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            cudaFree(d_tmp);
            free_dt(sel_hidden_w_);
        }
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
    alloc_gpu(d_y_part_,   (size_t)6 * MAX_ROWS * cfg_.hidden_size);
    alloc_gpu(d_coef_,     (size_t)MAX_ROWS * coef_dim);
    alloc_gpu(d_qkv_,      (size_t)MAX_ROWS * (q_dim + 2 * kv_dim));
    alloc_gpu(d_q_,        (size_t)MAX_ROWS * q_dim);
    alloc_gpu(d_k_,        (size_t)MAX_ROWS * kv_dim);
    alloc_gpu(d_v_,        (size_t)MAX_ROWS * kv_dim);
    alloc_gpu(d_attn_out_, (size_t)MAX_ROWS * q_dim);
    alloc_gpu(d_gate_,     (size_t)MAX_ROWS * cfg_.ff_size);
    alloc_gpu(d_up_,       (size_t)MAX_ROWS * cfg_.ff_size);
    alloc_gpu(d_sel_hid_,  (size_t)MAX_ROWS * cfg_.selector_rank);

    int max_k = std::max(n_taps() * cfg_.hidden_size, cfg_.ff_size);
    alloc_gpu(d_q8_, (size_t)MAX_ROWS * (max_k / 32));
    if (use_w4a8_ || use_w8a8_) {
        alloc_gpu(d_mx_2k_.q,  (size_t)MAX_ROWS * (cfg_.hidden_size / 4));
        alloc_gpu(d_mx_2k_.sf, (size_t)MAX_ROWS * (cfg_.hidden_size / 32));
        alloc_gpu(d_mx_6k_.q,  (size_t)MAX_ROWS * (cfg_.ff_size / 4));
        alloc_gpu(d_mx_6k_.sf, (size_t)MAX_ROWS * (cfg_.ff_size / 32));
        int tap_k = n_taps() * cfg_.hidden_size;
        alloc_gpu(d_mx_10k_.q,  (size_t)MAX_ROWS * (tap_k / 4));
        alloc_gpu(d_mx_10k_.sf, (size_t)MAX_ROWS * (tap_k / 32));
        alloc_gpu(d_w8_part_,   (size_t)8 * 16 * 512);
    }

    alloc_gpu(d_tk_part_vals_, (size_t)MAX_ROWS * TOPK_BLOCKS * cfg_.selector_top_k);
    alloc_gpu(d_tk_part_ids_,  (size_t)MAX_ROWS * TOPK_BLOCKS * cfg_.selector_top_k);
    alloc_gpu(d_tk_vals_,      (size_t)MAX_ROWS * cfg_.selector_top_k);
    alloc_gpu(d_tk_ids_,       (size_t)MAX_ROWS * cfg_.selector_top_k);

    alloc_gpu(d_mask_embd_, (size_t)cfg_.hidden_size);
    alloc_gpu(d_df_params_, 5);
    alloc_gpu(d_min_conf_,  1);
    alloc_gpu(d_draft_out_, 10);

    CUDA_CHECK(cudaHostAlloc(&h_df_params_pin_, (size_t)(4 * PROPOSE_RING + INJECT_RING) * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_min_conf_pin_,  (size_t)PROPOSE_RING * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_draft_out_pin_, 10 * sizeof(int32_t), cudaHostAllocDefault));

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
    inject_slot_   = 0;
    propose_slot_  = 0;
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

void DFlash2Drafter::emit_inject_ops(const float* d_target_feats, const int32_t* d_pos_ptr,
                                     int n_tokens, cudaStream_t stream, cudaStream_t aux_stream) {
    if (n_tokens <= 0) return;
    int D = cfg_.hidden_size;
    int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;
    size_t layer_kv_stride = (size_t)cfg_.sliding_window * kv_dim;
    size_t tap_stride = (size_t)n_taps() * D;

    for (int off = 0; off < n_tokens; off += MAX_ROWS) {
        int nt = std::min(MAX_ROWS, n_tokens - off);
        const float* feats = d_target_feats + (size_t)off * tap_stride;

        bool inj_mx = (!layers_.empty() && layers_[0].mx_wkv.ptr != nullptr);
        if (mx_fc_w_.ptr != nullptr && nt <= 8 && D == 2048) {
            q4k::mxfp8_quantize_f32(feats, d_mx_10k_, nt, mx_fc_w_.K, stream);
            q4k::w4a8_linear_10k_splitk5_part(mx_fc_w_, d_mx_10k_, d_y_part_, nt, stream);
            df_launch_pdl(dim3(nt), dim3(512), stream,
                dflash_reduce_splitk_rmsnorm_q8_kernel,
                (const float*)d_y_part_, (const float*)enc_norm_.ptr, d_h_,
                (block_q8_1*)nullptr, d_mx_2k_.q, d_mx_2k_.sf, nt, 5, cfg_.rms_eps);
        } else if (fc_w_.type == GGML_TYPE_Q4_K && fc_w_.ne1 == 2048 && fc_w_.ne0 == 10240 && nt <= 8 && D == 2048) {
            q4k::quantize_f32_to_q8_1(feats, d_q8_, nt, (int)fc_w_.ne0, stream);
            q4k::q4k_imma16_splitk(fc_w_, d_q8_, d_y_part_, nt, 5, stream);
            df_launch_pdl(dim3(nt), dim3(512), stream,
                dflash_reduce_splitk_rmsnorm_q8_kernel,
                (const float*)d_y_part_, (const float*)enc_norm_.ptr, d_h_,
                inj_mx ? (block_q8_1*)nullptr : d_q8_,
                inj_mx ? d_mx_2k_.q : (uint32_t*)nullptr,
                inj_mx ? d_mx_2k_.sf : (uint8_t*)nullptr, nt, 5, cfg_.rms_eps);
        } else {
            q4k::linear_forward_auto(fc_w_, feats, d_q8_, d_y_, nt, stream);
            if (inj_mx) q4k::rmsnorm_flat_mxfp8(d_y_, (const float*)enc_norm_.ptr, d_h_, d_mx_2k_, nt, D, cfg_.rms_eps, stream);
            else        q4k::rmsnorm_flat_q8(d_y_, (const float*)enc_norm_.ptr, d_h_, d_q8_, nt, D, cfg_.rms_eps, stream);
        }

        for (int l = 0; l < cfg_.n_layers; ++l) {
            const auto& Y = layers_[l];
            const float* k_src = d_k_;
            const float* v_src = d_v_;
            int kv_st = kv_dim;
            if (Y.mx_wkv.ptr != nullptr) {
                q4k::w8a8_linear_forward(Y.mx_wkv, d_mx_2k_, d_qkv_, d_w8_part_, nt, stream);
                k_src = d_qkv_;
                v_src = d_qkv_ + kv_dim;
                kv_st = 2 * kv_dim;
            } else if (aux_stream) {
                CUDA_CHECK(cudaEventRecord(ev_fork_, stream));
                CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_fork_, 0));
                q4k::linear_forward(Y.wk, d_h_, d_q8_, d_k_, nt, stream);
                q4k::linear_forward(Y.wv, d_h_, d_q8_, d_v_, nt, aux_stream);
                CUDA_CHECK(cudaEventRecord(ev_join_, aux_stream));
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join_, 0));
            } else {
                q4k::linear_forward(Y.wk, d_h_, d_q8_, d_k_, nt, stream);
                q4k::linear_forward(Y.wv, d_h_, d_q8_, d_v_, nt, stream);
            }
            dim3 grid(nt, cfg_.n_kv_heads);
            dflash_kv_store_kernel<<<grid, cfg_.head_dim / 2, 0, stream>>>(
                k_src, v_src, kv_st, (const float*)Y.attn_k_norm.ptr,
                d_k_cache_ + (size_t)l * layer_kv_stride,
                d_v_cache_ + (size_t)l * layer_kv_stride,
                nt, d_pos_ptr, cfg_.n_kv_heads, cfg_.head_dim,
                cfg_.sliding_window, cfg_.rope_theta, cfg_.rms_eps, 0, off);
        }
    }
}

void DFlash2Drafter::inject(const float* d_target_feats, int pos_start, int n_tokens,
                            cudaStream_t stream, cudaStream_t aux_stream) {
    if (n_tokens <= 0) return;

    int islot = inject_slot_;
    inject_slot_ = (inject_slot_ + 1) & (INJECT_RING - 1);
    int pin_idx = 4 * PROPOSE_RING + islot;
    h_df_params_pin_[pin_idx] = pos_start;
    CUDA_CHECK(cudaMemcpyAsync(d_df_params_ + 4, h_df_params_pin_ + pin_idx, sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));

    uint64_t gkey = ((uint64_t)(uintptr_t)d_target_feats << 5) | (uint64_t)(n_tokens & 0x1F);
    auto it = inject_graphs_.find(gkey);
    if (it == inject_graphs_.end()) {
        int D = cfg_.hidden_size;
        int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;
        size_t layer_kv_stride = (size_t)cfg_.sliding_window * kv_dim;
        size_t tap_stride = (size_t)n_taps() * D;

        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));

        for (int off = 0; off < n_tokens; off += MAX_ROWS) {
            int nt = std::min(MAX_ROWS, n_tokens - off);
            const float* feats = d_target_feats + (size_t)off * tap_stride;

            bool inj_mx = (!layers_.empty() && layers_[0].mx_wkv.ptr != nullptr);
            if (mx_fc_w_.ptr != nullptr && nt <= 8 && D == 2048) {
                q4k::mxfp8_quantize_f32(feats, d_mx_10k_, nt, mx_fc_w_.K, stream);
                q4k::w4a8_linear_10k_splitk5_part(mx_fc_w_, d_mx_10k_, d_y_part_, nt, stream);
                df_launch_pdl(dim3(nt), dim3(512), stream,
                    dflash_reduce_splitk_rmsnorm_q8_kernel,
                    (const float*)d_y_part_, (const float*)enc_norm_.ptr, d_h_,
                    (block_q8_1*)nullptr, d_mx_2k_.q, d_mx_2k_.sf, nt, 5, cfg_.rms_eps);
            } else if (fc_w_.type == GGML_TYPE_Q4_K && fc_w_.ne1 == 2048 && fc_w_.ne0 == 10240 && nt <= 8 && D == 2048) {
                q4k::quantize_f32_to_q8_1(feats, d_q8_, nt, (int)fc_w_.ne0, stream);
                q4k::q4k_imma16_splitk(fc_w_, d_q8_, d_y_part_, nt, 5, stream);
                df_launch_pdl(dim3(nt), dim3(512), stream,
                    dflash_reduce_splitk_rmsnorm_q8_kernel,
                    (const float*)d_y_part_, (const float*)enc_norm_.ptr, d_h_,
                    inj_mx ? (block_q8_1*)nullptr : d_q8_,
                    inj_mx ? d_mx_2k_.q : (uint32_t*)nullptr,
                    inj_mx ? d_mx_2k_.sf : (uint8_t*)nullptr, nt, 5, cfg_.rms_eps);
            } else {
                q4k::linear_forward_auto(fc_w_, feats, d_q8_, d_y_, nt, stream);
                if (inj_mx) q4k::rmsnorm_flat_mxfp8(d_y_, (const float*)enc_norm_.ptr, d_h_, d_mx_2k_, nt, D, cfg_.rms_eps, stream);
                else        q4k::rmsnorm_flat_q8(d_y_, (const float*)enc_norm_.ptr, d_h_, d_q8_, nt, D, cfg_.rms_eps, stream);
            }

            for (int l = 0; l < cfg_.n_layers; ++l) {
                const auto& Y = layers_[l];
                const float* k_src = d_k_;
                const float* v_src = d_v_;
                int kv_st = kv_dim;
                if (Y.mx_wkv.ptr != nullptr) {
                    q4k::w8a8_linear_forward(Y.mx_wkv, d_mx_2k_, d_qkv_, d_w8_part_, nt, stream);
                    k_src = d_qkv_;
                    v_src = d_qkv_ + kv_dim;
                    kv_st = 2 * kv_dim;
                } else if (aux_stream) {
                    CUDA_CHECK(cudaEventRecord(ev_fork_, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_fork_, 0));
                    q4k::linear_forward(Y.wk, d_h_, d_q8_, d_k_, nt, stream);
                    q4k::linear_forward(Y.wv, d_h_, d_q8_, d_v_, nt, aux_stream);
                    CUDA_CHECK(cudaEventRecord(ev_join_, aux_stream));
                    CUDA_CHECK(cudaStreamWaitEvent(stream, ev_join_, 0));
                } else {
                    q4k::linear_forward(Y.wk, d_h_, d_q8_, d_k_, nt, stream);
                    q4k::linear_forward(Y.wv, d_h_, d_q8_, d_v_, nt, stream);
                }
                dim3 grid(nt, cfg_.n_kv_heads);
                dflash_kv_store_kernel<<<grid, cfg_.head_dim / 2, 0, stream>>>(
                    k_src, v_src, kv_st, (const float*)Y.attn_k_norm.ptr,
                    d_k_cache_ + (size_t)l * layer_kv_stride,
                    d_v_cache_ + (size_t)l * layer_kv_stride,
                    nt, d_df_params_, cfg_.n_kv_heads, cfg_.head_dim,
                    cfg_.sliding_window, cfg_.rope_theta, cfg_.rms_eps, 4, off);
            }
        }

        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
        it = inject_graphs_.emplace(gkey, exec).first;
    }

    CUDA_CHECK(cudaGraphLaunch(it->second, stream));
    valid_ctx_len_ = pos_start + n_tokens;
}

void DFlash2Drafter::propose_async(int32_t anchor_token,
                                   int pos,
                                   int n_draft,
                                   float min_cum_conf,
                                   const DeviceTensor& target_output_w,
                                   const DeviceTensor& target_tok_embd_gpu,
                                   float* d_shared_logits,
                                   int32_t* d_verify_toks_out,
                                   int32_t* d_M_actual_out,
                                   cudaStream_t stream,
                                   cudaStream_t aux_stream,
                                   const NVFP4Tensor* nvfp4_output_w,
                                   const NVFP4Act* nvfp4_act,
                                   const MXW4Tensor* mx_output_w,
                                   const MXFP8Act* mx_act,
                                   int valid_ctx_override,
                                   bool write_prov_kv,
                                   const CASDDeviceParams* d_casd_params,
                                   const int32_t* d_casd_recent_tags) {
    int B = cfg_.block_size;
    n_draft = std::max(1, std::min(n_draft, B - 1));
    int D = cfg_.hidden_size;
    int kv_dim = cfg_.n_kv_heads * cfg_.head_dim;
    size_t layer_kv_stride = (size_t)cfg_.sliding_window * kv_dim;
    int K = cfg_.selector_top_k;
    const void* out_w_key = (mx_output_w && mx_output_w->ptr)
        ? mx_output_w->ptr
        : ((nvfp4_output_w && nvfp4_output_w->ptr) ? nvfp4_output_w->ptr : target_output_w.ptr);

    // Ring-buffered async upload of 20 bytes ({pos, valid_ctx, anchor_token, write_prov_kv}, min_conf)!
    int pslot = propose_slot_;
    propose_slot_ = (propose_slot_ + 1) & (PROPOSE_RING - 1);
    int32_t* hp = h_df_params_pin_ + pslot * 4;
    hp[0] = pos;
    hp[1] = (valid_ctx_override >= 0) ? valid_ctx_override : valid_ctx_len_;
    hp[2] = anchor_token;
    hp[3] = (write_prov_kv && (pos + B <= cfg_.sliding_window)) ? 1 : 0;
    h_min_conf_pin_[pslot] = min_cum_conf;
    CUDA_CHECK(cudaMemcpyAsync(d_df_params_, hp, 4 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_min_conf_,  h_min_conf_pin_ + pslot, sizeof(float), cudaMemcpyHostToDevice, stream));

    uint64_t pkey = ((uint64_t)(uintptr_t)d_verify_toks_out * 1315423911ULL)
                  ^ ((uint64_t)(uintptr_t)d_M_actual_out * 11400714819323198485ULL)
                  ^ ((uint64_t)(uintptr_t)d_casd_params * 14029467366897019727ULL)
                  ^ ((uint64_t)(uintptr_t)out_w_key * 2654435761ULL)
                  ^ ((uint64_t)(uintptr_t)d_shared_logits * 40503ULL)
                  ^ (uint64_t)n_draft;
    auto pit = propose_graphs_.find(pkey);
    if (pit == propose_graphs_.end()) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));

        // 1. Single-stream GPU anchor embedding lookup + mask row fill (0 fork/join overhead!)
        int total_bd   = B * D;
        int total_mask = (B - 1) * D;
        q4k::tok_embd_lookup_rows(target_tok_embd_gpu, d_df_params_ + 2, d_x_, 1, D, cfg_.vocab_size, stream);
        dflash_fill_masks_kernel<<<(total_mask + 255) / 256, 256, 0, stream>>>(d_x_, d_mask_embd_, B, D);

        auto is_fp_type = [](GGMLType t) {
            return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
        };

        bool can_fuse_s1 = (D == 2048 && (cfg_.conv_group_size & 3) == 0);
        bool full_mx_l0  = (layers_[0].mx_attn_conv_proj.ptr != nullptr);
        if (full_mx_l0) {
            q4k::rmsnorm_flat_mxfp8(d_x_, (const float*)layers_[0].attn_norm.ptr, d_h_, d_mx_2k_, B, D, cfg_.rms_eps, stream);
        } else {
            q4k::rmsnorm_flat_q8(d_x_, (const float*)layers_[0].attn_norm.ptr, d_h_, d_q8_, B, D, cfg_.rms_eps, stream);
        }

        bool use_mx_lm = (mx_output_w != nullptr && mx_output_w->ptr != nullptr &&
                          mx_act != nullptr && K == 16 && n_draft <= 8);
        bool use_nv_lm = (!use_mx_lm && nvfp4_output_w != nullptr && nvfp4_output_w->ptr != nullptr &&
                          nvfp4_act != nullptr && K == 16 && n_draft <= 8);
        bool fused_lm_tk = (!use_mx_lm && !use_nv_lm && target_output_w.is_soa && target_output_w.type == GGML_TYPE_Q6_K &&
                            K == 16 && n_draft <= 8);

        for (int l = 0; l < cfg_.n_layers; ++l) {
            const auto& Y = layers_[l];
            bool mx4_layer = (Y.mx_wqkv.ptr != nullptr && Y.mx_wo.ptr != nullptr && Y.mx_ffn_gu.ptr != nullptr && Y.mx_w_down.ptr != nullptr);
            bool mx8_layer = (Y.mx8_wqkv.ptr != nullptr && Y.mx8_wo.ptr != nullptr && Y.mx8_ffn_gu.ptr != nullptr && Y.mx8_w_down.ptr != nullptr);
            bool mx_layer  = mx4_layer || mx8_layer;
            bool mx_acp    = (Y.mx_attn_conv_proj.ptr != nullptr);
            bool mx_fcp    = (Y.mx_ffn_conv_proj.ptr != nullptr);

            if (l > 0 && !can_fuse_s1) {
                if (mx_acp) q4k::rmsnorm_flat_mxfp8(d_x_, (const float*)Y.attn_norm.ptr, d_h_, d_mx_2k_, B, D, cfg_.rms_eps, stream);
                else        q4k::rmsnorm_flat_q8(d_x_, (const float*)Y.attn_norm.ptr, d_h_, d_q8_, B, D, cfg_.rms_eps, stream);
            }
            if (mx_acp) {
                q4k::w8a8_linear_forward(Y.mx_attn_conv_proj, d_mx_2k_, d_coef_, d_w8_part_, B, stream);
            } else {
                q4k::linear_forward(Y.attn_conv_proj, d_h_, d_q8_, d_coef_, B, stream);
            }

            {
                int total_q8_blks = B * (D >> 5);
                bool need_f32 = !mx_layer && (is_fp_type(Y.wq.type) || is_fp_type(Y.wk.type) || is_fp_type(Y.wv.type));
                df_launch_pdl(dim3((total_q8_blks + 7) / 8), dim3(32, 8), stream,
                    dflash_dynconv_side0_q8_kernel,
                    (const float*)d_h_, (const float*)d_coef_, (const float*)Y.attn_conv_base.ptr,
                    need_f32 ? d_hconv_ : (float*)nullptr,
                    mx_layer ? (block_q8_1*)nullptr : d_q8_,
                    mx_layer ? d_mx_2k_.q : (uint32_t*)nullptr,
                    mx_layer ? d_mx_2k_.sf : (uint8_t*)nullptr,
                    B, D, B, cfg_.conv_group_size, cfg_.conv_kernel_size);
            }
            bool use_wqkv = mx_layer || (Y.wqkv.ptr != nullptr);
            int q_dim = cfg_.n_heads * cfg_.head_dim;
            int qkv_stride = q_dim + 2 * kv_dim;
            float* q_buf = use_wqkv ? d_qkv_ : d_q_;
            float* k_buf = use_wqkv ? (d_qkv_ + q_dim) : d_k_;
            float* v_buf = use_wqkv ? (d_qkv_ + q_dim + kv_dim) : d_v_;
            int q_st  = use_wqkv ? qkv_stride : q_dim;
            int kv_st = use_wqkv ? qkv_stride : kv_dim;

            if (mx8_layer) {
                q4k::w8a8_linear_forward(Y.mx8_wqkv, d_mx_2k_, d_qkv_, nullptr, B, stream);
            } else if (mx4_layer) {
                q4k::w4a8_linear_forward(Y.mx_wqkv, d_mx_2k_, d_qkv_, nullptr, B, stream);
            } else if (use_wqkv) {
                q4k::linear_forward(Y.wqkv, d_hconv_, d_q8_, d_qkv_, B, stream);
            } else if (aux_stream) {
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
                df_launch_pdl(grid_qk, dim3(cfg_.head_dim / 2), stream,
                    dflash_qk_norm_rope_kernel,
                    q_buf, k_buf, q_st, kv_st, (const float*)Y.attn_q_norm.ptr, (const float*)Y.attn_k_norm.ptr,
                    B, (const int32_t*)d_df_params_, cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim, cfg_.rope_theta, cfg_.rms_eps);
            }
            {
                bool wo_fp = !mx_layer && is_fp_type(Y.wo.type);
                // Full 128-CTA (16 heads x 8 rows = 75% of 170 SMs, 3 blocks/SM!) Split-KV GQA!
                df_launch_pdl(dim3(cfg_.n_heads, B), dim3(32, 8), stream,
                    dflash_gqa_attn_kernel,
                    (const float*)q_buf,
                    d_k_cache_ + (size_t)l * layer_kv_stride,
                    d_v_cache_ + (size_t)l * layer_kv_stride,
                    (const float*)k_buf, (const float*)v_buf, q_st, kv_st,
                    wo_fp ? d_attn_out_ : (float*)nullptr,
                    (mx_layer || wo_fp) ? (block_q8_1*)nullptr : d_q8_,
                    mx_layer ? d_mx_2k_.q : (uint32_t*)nullptr,
                    mx_layer ? d_mx_2k_.sf : (uint8_t*)nullptr,
                    B, (const int32_t*)d_df_params_, cfg_.sliding_window,
                    cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim, cfg_.causal);
                if (mx8_layer) {
                    q4k::w8a8_linear_forward(Y.mx8_wo, d_mx_2k_, d_y_, nullptr, B, stream);
                } else if (mx4_layer) {
                    q4k::w4a8_linear_forward(Y.mx_wo, d_mx_2k_, d_y_, nullptr, B, stream);
                } else {
                    q4k::linear_forward(Y.wo, wo_fp ? d_attn_out_ : nullptr, d_q8_, d_y_, B, stream);
                }
            }

            if (can_fuse_s1) {
                df_launch_pdl(dim3(B), dim3(512), stream,
                    dflash_dynconv_side1_add_rmsnorm_q8_kernel,
                    (const float*)d_y_, (const float*)d_coef_, (const float*)Y.attn_conv_base.ptr, d_x_,
                    (const float*)Y.ffn_norm.ptr, d_h_,
                    mx_fcp ? (block_q8_1*)nullptr : d_q8_,
                    mx_fcp ? d_mx_2k_.q : (uint32_t*)nullptr,
                    mx_fcp ? d_mx_2k_.sf : (uint8_t*)nullptr,
                    B, cfg_.conv_group_size, cfg_.conv_kernel_size, 0, B, cfg_.rms_eps, 1);
            } else {
                dflash_dynconv_kernel<<<(total_bd + 255) / 256, 256, 0, stream>>>(
                    d_y_, d_coef_, (const float*)Y.attn_conv_base.ptr, d_x_,
                    B, D, B, cfg_.conv_group_size, cfg_.conv_kernel_size, /*side=*/1, /*add=*/true);
                if (mx_fcp) q4k::rmsnorm_flat_mxfp8(d_x_, (const float*)Y.ffn_norm.ptr, d_h_, d_mx_2k_, B, D, cfg_.rms_eps, stream);
                else        q4k::rmsnorm_flat_q8(d_x_, (const float*)Y.ffn_norm.ptr, d_h_, d_q8_, B, D, cfg_.rms_eps, stream);
            }

            // --- MLP block ---
            if (mx_fcp) {
                q4k::w8a8_linear_forward(Y.mx_ffn_conv_proj, d_mx_2k_, d_coef_, d_w8_part_, B, stream);
            } else {
                q4k::linear_forward(Y.ffn_conv_proj, d_h_, d_q8_, d_coef_, B, stream);
            }
            {
                int total_q8_blks = B * (D >> 5);
                bool need_f32 = !mx_layer && (is_fp_type(Y.w_gate.type) || is_fp_type(Y.w_up.type));
                df_launch_pdl(dim3((total_q8_blks + 7) / 8), dim3(32, 8), stream,
                    dflash_dynconv_side0_q8_kernel,
                    (const float*)d_h_, (const float*)d_coef_, (const float*)Y.ffn_conv_base.ptr,
                    need_f32 ? d_hconv_ : (float*)nullptr,
                    mx_layer ? (block_q8_1*)nullptr : d_q8_,
                    mx_layer ? d_mx_2k_.q : (uint32_t*)nullptr,
                    mx_layer ? d_mx_2k_.sf : (uint8_t*)nullptr,
                    B, D, B, cfg_.conv_group_size, cfg_.conv_kernel_size);
            }
            int y_sk = 1;
            const float* y_src = d_y_;
            if (mx8_layer) {
                q4k::w8a8_shexp_gate_up_silu_quant(Y.mx8_ffn_gu, d_mx_2k_, d_mx_6k_, B, stream);
                q4k::w8a8_linear_6k_splitk6_part(Y.mx8_w_down, d_mx_6k_, d_y_part_, B, stream);
                y_src = d_y_part_;
                y_sk  = 6;
            } else if (mx4_layer) {
                q4k::w4a8_shexp_gate_up_silu_quant(Y.mx_ffn_gu, d_mx_2k_, d_mx_6k_, B, stream);
                q4k::w4a8_linear_6k_splitk6_part(Y.mx_w_down, d_mx_6k_, d_y_part_, B, stream);
                y_src = d_y_part_;
                y_sk  = 6;
            } else {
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
                bool sk_down = (can_fuse_s1 && Y.w_down.type == GGML_TYPE_Q4_K && Y.w_down.ne1 == 2048 && Y.w_down.ne0 == 6144 && B <= 8);
                if (sk_down) {
                    q4k::q4k_imma16_splitk(Y.w_down, d_q8_, d_y_part_, B, 4, stream);
                    y_src = d_y_part_;
                    y_sk  = 4;
                } else {
                    q4k::linear_forward(Y.w_down, nullptr, d_q8_, d_y_, B, stream);
                }
            }

            if (can_fuse_s1) {
                if (l + 1 < cfg_.n_layers) {
                    bool next_mx = (layers_[l + 1].mx_attn_conv_proj.ptr != nullptr);
                    df_launch_pdl(dim3(B), dim3(512), stream,
                        dflash_dynconv_side1_add_rmsnorm_q8_kernel,
                        y_src, (const float*)d_coef_, (const float*)Y.ffn_conv_base.ptr, d_x_,
                        (const float*)layers_[l + 1].attn_norm.ptr, d_h_,
                        next_mx ? (block_q8_1*)nullptr : d_q8_,
                        next_mx ? d_mx_2k_.q : (uint32_t*)nullptr,
                        next_mx ? d_mx_2k_.sf : (uint8_t*)nullptr,
                        B, cfg_.conv_group_size, cfg_.conv_kernel_size, 0, B, cfg_.rms_eps, y_sk);
                } else {
                    uint32_t* end_mxq = d_mx_2k_.q ? d_mx_2k_.q : (use_mx_lm ? mx_act->q  : nullptr);
                    uint8_t*  end_mxs = d_mx_2k_.q ? d_mx_2k_.sf: (use_mx_lm ? mx_act->sf : nullptr);
                    bool need_end_mx = (end_mxq != nullptr && (use_mx_lm || mx_sel_hidden_w_.ptr != nullptr));
                    bool need_end_q8 = (!mx_sel_hidden_w_.ptr || (!use_mx_lm && !use_nv_lm));
                    df_launch_pdl(dim3(B), dim3(512), stream,
                        dflash_dynconv_side1_add_rmsnorm_q8_kernel,
                        y_src, (const float*)d_coef_, (const float*)Y.ffn_conv_base.ptr, d_x_,
                        (const float*)out_norm_.ptr, d_h_,
                        need_end_q8 ? d_q8_ : (block_q8_1*)nullptr,
                        need_end_mx ? end_mxq : (uint32_t*)nullptr,
                        need_end_mx ? end_mxs : (uint8_t*)nullptr,
                        B, cfg_.conv_group_size, cfg_.conv_kernel_size, 1, n_draft, cfg_.rms_eps, y_sk);
                }
            } else {
                dflash_dynconv_kernel<<<(total_bd + 255) / 256, 256, 0, stream>>>(
                    d_y_, d_coef_, (const float*)Y.ffn_conv_base.ptr, d_x_,
                    B, D, B, cfg_.conv_group_size, cfg_.conv_kernel_size, /*side=*/1, /*add=*/true);
            }
        }

        // 3. Final RMSNorm fallback only if D != 2048
        if (!can_fuse_s1) {
            q4k::rmsnorm_flat_q8(d_x_ + D, (const float*)out_norm_.ptr, d_h_, d_q8_, n_draft, D, cfg_.rms_eps, stream);
            if (use_mx_lm || mx_sel_hidden_w_.ptr != nullptr) {
                const MXFP8Act& dst_mx = (d_mx_2k_.q != nullptr) ? d_mx_2k_ : *mx_act;
                q4k::mxfp8_quantize_f32(d_h_, dst_mx, n_draft, D, stream);
            }
        }

        // 4. Single-Stream Target LMHead+Top16 + Selector Hidden Proj (ZERO fork/join, inline MXFP8!)
        const MXFP8Act& lm_mx_in = (d_mx_2k_.q != nullptr) ? d_mx_2k_ : *mx_act;
        if (use_mx_lm) {
            q4k::w4a8_lmhead_topk16(*mx_output_w, lm_mx_in,
                                    d_tk_part_vals_, d_tk_part_ids_,
                                    d_tk_vals_, d_tk_ids_, n_draft, K, stream);
        } else if (use_nv_lm) {
            q4k::nvfp4_quantize_f32(d_h_, *nvfp4_act, n_draft, cfg_.hidden_size, stream);
            q4k::nvfp4_lmhead_topk16(*nvfp4_output_w, *nvfp4_act,
                                     d_tk_part_vals_, d_tk_part_ids_,
                                     d_tk_vals_, d_tk_ids_, n_draft, K, stream);
        } else if (fused_lm_tk) {
            q4k::lmhead_q6k_soa_topk16(target_output_w, d_q8_,
                                       d_tk_part_vals_, d_tk_part_ids_,
                                       d_tk_vals_, d_tk_ids_, n_draft, K, stream);
        } else {
            q4k::linear_forward(target_output_w, d_h_, d_q8_, d_shared_logits, n_draft, stream);
            dflash_topk16_stage1_kernel<<<dim3(256, n_draft), 256, 0, stream>>>(
                d_shared_logits, d_tk_part_vals_, d_tk_part_ids_, cfg_.vocab_size, K);
            dflash_topk16_stage2_kernel<<<dim3(1, n_draft), 256, 0, stream>>>(
                d_tk_part_vals_, d_tk_part_ids_, d_tk_vals_, d_tk_ids_, 256, K);
        }

        if (mx_sel_hidden_w_.ptr != nullptr) {
            q4k::w8a8_linear_forward(mx_sel_hidden_w_, d_mx_2k_, d_sel_hid_, d_w8_part_, n_draft, stream);
        } else {
            q4k::linear_forward(sel_hidden_w_, d_h_, d_q8_, d_sel_hid_, n_draft, stream);
        }

        // 5. 100% GPU-Resident Candidate Selector Walk + CASD-5090 Renewal-Reward Horizon + Zero-Sync d_M_actual!
        df_launch_pdl(dim3(1), dim3(256), stream,
            dflash_selector_walk_kernel,
            sel_pred_w_.type, (const uint8_t*)sel_pred_w_.ptr, d_sel_pred_fp8_, d_sel_pred_sc_,
            sel_succ_w_.type, (const uint8_t*)sel_succ_w_.ptr, d_sel_succ_fp8_, d_sel_succ_sc_,
            (const float*)d_tk_vals_, (const int32_t*)d_tk_ids_, (const float*)d_sel_hid_,
            (const int32_t*)d_df_params_, (const float*)d_min_conf_,
            d_casd_params, d_casd_recent_tags,
            d_draft_out_, d_verify_toks_out, d_M_actual_out,
            n_draft, cfg_.logit_softcap);

        // 6. Queue async 40-byte D2H copy ({cur_k, anchor, d0..d6, acc_cum_conf_bits}) — NO host sync here!
        CUDA_CHECK(cudaMemcpyAsync(h_draft_out_pin_, d_draft_out_, 10 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(graph));
        pit = propose_graphs_.emplace(pkey, exec).first;
    }

    CUDA_CHECK(cudaGraphLaunch(pit->second, stream));
}

int DFlash2Drafter::read_last_propose(int max_n_draft,
                                      std::vector<int32_t>& out_draft_tokens,
                                      float* out_cum_conf) const {
    int n_cap = std::max(1, std::min(max_n_draft, cfg_.block_size - 1));
    int cur_k = std::max(0, std::min(h_draft_out_pin_[0], n_cap));
    out_draft_tokens.resize(cur_k);
    for (int j = 0; j < cur_k; ++j) {
        out_draft_tokens[j] = h_draft_out_pin_[2 + j];
    }
    if (out_cum_conf) {
        float cval = 1.0f;
        std::memcpy(&cval, &h_draft_out_pin_[9], sizeof(float));
        *out_cum_conf = cval;
    }
    return cur_k;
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
                             cudaStream_t aux_stream,
                             const NVFP4Tensor* nvfp4_output_w,
                             const NVFP4Act* nvfp4_act,
                             const MXW4Tensor* mx_output_w,
                             const MXFP8Act* mx_act,
                             float* out_cum_conf,
                             int valid_ctx_override,
                             bool write_prov_kv,
                             const CASDDeviceParams* d_casd_params,
                             const int32_t* d_casd_recent_tags,
                             int32_t* d_M_actual_out) {
    propose_async(anchor_token, pos, n_draft, min_cum_conf,
                  target_output_w, target_tok_embd_gpu, d_shared_logits,
                  d_verify_toks_out, d_M_actual_out, stream, aux_stream,
                  nvfp4_output_w, nvfp4_act, mx_output_w, mx_act,
                  valid_ctx_override, write_prov_kv,
                  d_casd_params, d_casd_recent_tags);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    read_last_propose(n_draft, out_draft_tokens, out_cum_conf);
}
