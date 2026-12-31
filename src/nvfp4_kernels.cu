#include "mx_kernels.cuh"
#include <cuda_fp8.h>
#include <cstdio>
#include <cmath>
#include <cfloat>
#include <algorithm>

namespace {

// Fixed activation global scales for fused zero-pass inline NVFP4 quantization:
// - S_INTER = 0.25f -> ue4m3 [0.00195..448] * 0.25 covers [0.00049..112.0] -> max |val| = 6*112 = 672.0!
// - S_HC    = 0.0625f -> ue4m3 * 0.0625 covers [0.00012..28.0] -> max |val| = 6*28 = 168.0 (post-RMSNorm!)
static constexpr float NVFP4_S_INTER = 0.25f;
static constexpr float NVFP4_S_HC    = 0.0625f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define NV_PDL_WAIT()    asm volatile("griddepcontrol.wait;\n" ::: "memory")
#define NV_PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory")
#else
#define NV_PDL_WAIT()    do {} while (0)
#define NV_PDL_TRIGGER() do {} while (0)
#endif

template <typename Kernel, typename... Args>
static inline void launch_nv_pdl(dim3 grid, dim3 block, cudaStream_t stream, Kernel k, Args... args) {
    static const bool is_sm90 = []() {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return false;
        return p.major >= 9;
    }();
    if (is_sm90 && q4k::kernel_tuning().use_pdl) {
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim  = grid;
        cfg.blockDim = block;
        cfg.stream   = stream;
        cfg.attrs    = attr;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, k, args...);
    } else {
        k<<<grid, block, 0, stream>>>(args...);
    }
}

__device__ __forceinline__ float nv_warp_reduce_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

__device__ __forceinline__ float nv_warp_reduce_max(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int32_t s = __float_as_int(v);
    s ^= (s >> 31) & 0x7FFFFFFF;
    int32_t m;
    asm("redux.sync.max.s32 %0, %1, 0xffffffff;" : "=r"(m) : "r"(s));
    m ^= (m >> 31) & 0x7FFFFFFF;
    return __int_as_float(m);
#else
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
#endif
}

__device__ __forceinline__ float nv_warp_reduce_max_abs(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t u = __float_as_uint(v) & 0x7FFFFFFFu;
    uint32_t m;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(m) : "r"(u));
    return __uint_as_float(m);
#else
    return nv_warp_reduce_max(fabsf(v));
#endif
}

__device__ __forceinline__ float nv_ld_cg_f32(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 nv_ldg_cs_u4(const uint4* p) {
    return __ldg(p);
}

__device__ __forceinline__ uint32_t nv_ldg_cs_u32(const uint32_t* p) {
    return __ldg(p);
}

__device__ __forceinline__ void nv_mma_w4a8_m16n8k32(
        float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4],
        uint32_t sfa, uint32_t sfb) {
#if defined(Q4K_ENABLE_NVFP4_PTX) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
#else
    (void)a; (void)b; (void)sfa; (void)sfb;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

__device__ __forceinline__ void nv_ue8m0_scale(float amax, float max_repr, uint8_t& sf_u8, float& inv_scale) {
    if (amax <= 1e-35f) { sf_u8 = 1u; inv_scale = 0.0f; return; }
    uint32_t bits = __float_as_uint(amax / max_repr);
    int e = max(1, min(254, (int)((bits + 0x007FFFFFu) >> 23)));
    sf_u8 = (uint8_t)e;
    inv_scale = __uint_as_float((uint32_t)(254 - e) << 23);
}

__device__ __forceinline__ void nv_warp_store_mxfp8(float v, uint32_t* dst_q8, uint8_t* dst_sf, int lane) {
    float amax = nv_warp_reduce_max_abs(v);
    uint8_t sf_b; float inv;
    nv_ue8m0_scale(amax, 448.0f, sf_b, inv);
    __nv_fp8_e4m3 f(v * inv);
    uint32_t b  = (uint32_t)(uint8_t)f.__x;
    uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b, 1);
    uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b, 2);
    uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b, 3);
    if ((lane & 3) == 0) dst_q8[lane >> 2] = b | (b1 << 8) | (b2 << 16) | (b3 << 24);
    if (lane == 0) *dst_sf = sf_b;
}

__device__ __forceinline__ uint8_t nv_f32_to_ue4m3(float v) {
    __nv_fp8_e4m3 f(fmaxf(0.0f, fminf(448.0f, v)));
    return (uint8_t)f.__x;
}

__device__ __forceinline__ float nv_ue4m3_to_f32(uint8_t u) {
    __nv_fp8_e4m3 f;
    f.__x = u;
    return (float)f;
}

__device__ __forceinline__ uint8_t nv_f32x2_to_e2m1x2(float lo, float hi) {
#if defined(Q4K_ENABLE_NVFP4_PTX) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t out;
    asm volatile("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u32.u8 %0, t; }"
                 : "=r"(out) : "f"(lo), "f"(hi));
    return (uint8_t)out;
#else
    auto q1 = [](float x) -> uint8_t {
        uint8_t s = (x < 0.0f) ? 8u : 0u;
        float a = fabsf(x);
        uint8_t c;
        if      (a < 0.25f) c = 0;
        else if (a < 0.75f) c = 1;
        else if (a < 1.25f) c = 2;
        else if (a < 1.75f) c = 3;
        else if (a < 2.50f) c = 4;
        else if (a < 3.50f) c = 5;
        else if (a < 5.00f) c = 6;
        else                c = 7;
        return s | c;
    };
    return (uint8_t)(q1(lo) | (q1(hi) << 4));
#endif
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
        float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4],
        uint32_t sfa, uint32_t sfb) {
#if defined(Q4K_ENABLE_NVFP4_PTX) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0)
    );
#else
    (void)a; (void)b; (void)sfa; (void)sfb;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

// Quantize 16 contiguous floats into 2 uint32_t (8 bytes = 16 e2m1 nibbles) + 1 ue4m3 scale byte
__device__ __forceinline__ void quant16_to_nvfp4(
        const float v[16], float global_scale, uint32_t& q0, uint32_t& q1, uint8_t& sf_byte) {
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
    float sf_raw = (global_scale > 0.0f) ? (bmax / (6.0f * global_scale)) : 0.0f;
    sf_byte = nv_f32_to_ue4m3(sf_raw);
    float sf_eff = nv_ue4m3_to_f32(sf_byte) * global_scale;
    float inv = (sf_eff > 0.0f) ? (1.0f / sf_eff) : 0.0f;
    uint32_t b0 = nv_f32x2_to_e2m1x2(v[ 0]*inv, v[ 1]*inv);
    uint32_t b1 = nv_f32x2_to_e2m1x2(v[ 2]*inv, v[ 3]*inv);
    uint32_t b2 = nv_f32x2_to_e2m1x2(v[ 4]*inv, v[ 5]*inv);
    uint32_t b3 = nv_f32x2_to_e2m1x2(v[ 6]*inv, v[ 7]*inv);
    uint32_t b4 = nv_f32x2_to_e2m1x2(v[ 8]*inv, v[ 9]*inv);
    uint32_t b5 = nv_f32x2_to_e2m1x2(v[10]*inv, v[11]*inv);
    uint32_t b6 = nv_f32x2_to_e2m1x2(v[12]*inv, v[13]*inv);
    uint32_t b7 = nv_f32x2_to_e2m1x2(v[14]*inv, v[15]*inv);
    q0 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    q1 = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
}

// =========================================================================
// 1. Load-Time GPU Packers: FP32 -> MMA-Pre-Swizzled NVFP4 + Global Scale
// =========================================================================
__global__ void reduce_amax_f32_kernel(const float* __restrict__ x, int64_t n, uint32_t* __restrict__ out_u32) {
    float m = 0.0f;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < n; i += stride) m = fmaxf(m, fabsf(x[i]));
    m = nv_warp_reduce_max(m);
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = m;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (int)(blockDim.x >> 5)) ? sm[lane] : 0.0f;
        v = nv_warp_reduce_max(v);
        if (lane == 0) atomicMax(out_u32, __float_as_uint(v));
    }
}

__global__ void finalize_global_scale_kernel(const uint32_t* __restrict__ amax_u32, float* __restrict__ out_scale) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float am = __uint_as_float(*amax_u32);
        *out_scale = fmaxf(am / (6.0f * 448.0f), 1e-12f);
    }
}

__global__ void finalize_nv2_global_scale_kernel(const uint32_t* __restrict__ amax_u32, float* __restrict__ out_scale) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float am = __uint_as_float(*amax_u32);
        *out_scale = fmaxf(am / (3.0f * 448.0f), 1e-12f);
    }
}

// 3-instruction branchless/LUT-free unpack of 8x 2-bit NV2 codes (bits [1:0] of each nibble) -> 8x e2m1 nibbles!
// Codebook: 0 -> 0x2 (+1.0), 1 -> 0x5 (+3.0), 2 -> 0xA (-1.0), 3 -> 0xD (-3.0)
__device__ __forceinline__ uint32_t nv2_expand8_e2m1(uint32_t u) {
    uint32_t s = (u & 0x22222222u) << 2;
    uint32_t m = (u & 0x11111111u);
    return s | (0x22222222u ^ (m * 7u));
}

// 10-instruction branchless unpack of 3x uint32_t (32x 3-bit NV3 codes) -> 4x uint32_t (32x odd e2m1 nibbles)!
// Every odd e2m1 nibble (c3 << 1) | 1 is exact +- {0.5, 1.5, 3.0, 6.0} (0.160 GEMM err, 1.31 MiB/expert!)
__device__ __forceinline__ void nv3_unpack_a4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t a[4]) {
    a[0] = ((w0 & 0x77777777u) << 1) | 0x11111111u;
    a[1] = ((w1 & 0x77777777u) << 1) | 0x11111111u;
    a[2] = ((w2 & 0x77777777u) << 1) | 0x11111111u;
    a[3] =  (w2 & 0x88888888u)
         | ((w1 & 0x88888888u) >> 1)
         | ((w0 & 0x88888888u) >> 2)
         |  0x11111111u;
}

// Discrete-scale-optimal 3-iter symmetric Lloyd-Max 3-bit block-16 quantizer for +-{0.5, 1.5, 3.0, 6.0} * sf_eff
__device__ __forceinline__ void quant16_to_nv3(
        const float v[16], float global_scale, uint32_t& c3_0, uint32_t& c3_1, uint8_t& sf_byte) {
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
    if (bmax <= 1e-30f || global_scale <= 0.0f) {
        c3_0 = 0u; c3_1 = 0u; sf_byte = 0u;
        return;
    }
    float alpha = bmax * (1.0f / 6.0f);
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        float num = 0.0f, den = 0.0f;
        float t0 = 1.0f * alpha, t1 = 2.25f * alpha, t2 = 4.5f * alpha;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float a = fabsf(v[i]);
            float q = (a < t1) ? ((a < t0) ? 0.5f : 1.5f) : ((a < t2) ? 3.0f : 6.0f);
            num += a * q;
            den += q * q;
        }
        alpha = num / den;
    }
    int sf_mid = (int)nv_f32_to_ue4m3(alpha / global_scale);
    int lo_c = max(0, sf_mid - 2);
    int hi_c = min(126, sf_mid + 2);
    uint8_t best_sf = (uint8_t)sf_mid;
    float   best_err = FLT_MAX;
    for (int c = lo_c; c <= hi_c; ++c) {
        float se = nv_ue4m3_to_f32((uint8_t)c) * global_scale;
        float t0 = 1.0f * se, t1 = 2.25f * se, t2 = 4.5f * se;
        float err = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float a = fabsf(v[i]);
            float q = (a < t1) ? ((a < t0) ? 0.5f : 1.5f) : ((a < t2) ? 3.0f : 6.0f);
            float d = a - q * se;
            err += d * d;
        }
        if (err < best_err) { best_err = err; best_sf = (uint8_t)c; }
    }
    sf_byte = best_sf;
    float se = nv_ue4m3_to_f32(best_sf) * global_scale;
    float t0 = 1.0f * se, t1 = 2.25f * se, t2 = 4.5f * se;
    auto enc1 = [&](float x) -> uint32_t {
        float a = fabsf(x);
        uint32_t m = (a < t1) ? ((a < t0) ? 0u : 1u) : ((a < t2) ? 2u : 3u);
        return ((x < 0.0f) ? 4u : 0u) | m;
    };
    uint32_t p0 = 0u, p1 = 0u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        p0 |= (enc1(v[j])     << (j * 4));
        p1 |= (enc1(v[8 + j]) << (j * 4));
    }
    c3_0 = p0;
    c3_1 = p1;
}

__global__ void nv3_pack_mma_kernel(
        const float* __restrict__ src0,
        const float* __restrict__ src1,
        int N, int K, int mode,
        const float* __restrict__ d_scale,
        uint32_t* __restrict__ W_q,
        uint32_t* __restrict__ W_sf) {
    int kt  = blockIdx.x;
    int m16 = blockIdx.y;
    int KT  = K >> 6;
    int tid = threadIdx.x; // 0..31
    float S = *d_scale;

    __shared__ uint32_t sm_c3[16][8];
    __shared__ uint32_t sm_sf[16];

    if (tid < 16) {
        int r_logical = m16 * 16 + tid;
        const float* row_ptr = nullptr;
        if (mode == 0) {
            if (r_logical < N) row_ptr = src0 + (size_t)r_logical * K + kt * 64;
        } else {
            int half_m16 = m16 >> 1;
            int is_up    = m16 & 1;
            int row_gu   = half_m16 * 16 + tid;
            if (row_gu < N) row_ptr = (is_up ? src1 : src0) + (size_t)row_gu * K + kt * 64;
        }
        if (row_ptr) {
            uint8_t sfb[4];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                float v[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) v[i] = row_ptr[b * 16 + i];
                uint32_t c0, c1;
                quant16_to_nv3(v, S, c0, c1, sfb[b]);
                sm_c3[tid][b * 2 + 0] = c0;
                sm_c3[tid][b * 2 + 1] = c1;
            }
            sm_sf[tid] = (uint32_t)sfb[0] | ((uint32_t)sfb[1] << 8)
                       | ((uint32_t)sfb[2] << 16) | ((uint32_t)sfb[3] << 24);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sm_c3[tid][j] = 0u;
            sm_sf[tid] = 0u;
        }
    }
    __syncthreads();

    int group = tid >> 2;
    int tid4  = tid & 3;
    size_t tile_idx = (size_t)m16 * KT + kt;
    uint32_t c_a0 = sm_c3[group + 0][tid4];
    uint32_t c_a1 = sm_c3[group + 8][tid4];
    uint32_t c_a2 = sm_c3[group + 0][4 + tid4];
    uint32_t c_a3 = sm_c3[group + 8][4 + tid4];
    W_q[(tile_idx * 3 + 0) * 32 + tid] = c_a0 | ((c_a3 & 0x11111111u) << 3);
    W_q[(tile_idx * 3 + 1) * 32 + tid] = c_a1 | ((c_a3 & 0x22222222u) << 2);
    W_q[(tile_idx * 3 + 2) * 32 + tid] = c_a2 | ((c_a3 & 0x44444444u) << 1);

    if (tid < 16) {
        int g = tid >> 1;
        int p = tid & 1;
        W_sf[tile_idx * 16 + tid] = sm_sf[g + p * 8];
    }
}

// Discrete-scale-optimal 3-iter symmetric Lloyd-Max 2-bit block-16 quantizer for {-3, -1, +1, +3} * sf_eff
__device__ __forceinline__ void quant16_to_nv2(
        const float v[16], float global_scale, uint32_t& c2_0, uint32_t& c2_1, uint8_t& sf_byte) {
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
    if (bmax <= 1e-30f || global_scale <= 0.0f) {
        c2_0 = 0u; c2_1 = 0u; sf_byte = 0u;
        return;
    }
    float alpha = bmax * 0.38f;
    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        float num = 0.0f, den = 0.0f, thr = 2.0f * alpha;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float a = fabsf(v[i]);
            float q = (a >= thr) ? 3.0f : 1.0f;
            num += a * q;
            den += q * q;
        }
        alpha = num / den;
    }
    int sf_mid = (int)nv_f32_to_ue4m3(alpha / global_scale);
    int lo_c = max(0, sf_mid - 2);
    int hi_c = min(126, sf_mid + 2); // 0x7E = 126 = 448.0 (max finite ue4m3)
    uint8_t best_sf = (uint8_t)sf_mid;
    float   best_err = FLT_MAX;
    for (int c = lo_c; c <= hi_c; ++c) {
        float se  = nv_ue4m3_to_f32((uint8_t)c) * global_scale;
        float thr = 2.0f * se;
        float err = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float a = fabsf(v[i]);
            float r = ((a >= thr) ? 3.0f : 1.0f) * se;
            float d = a - r;
            err += d * d;
        }
        if (err < best_err) { best_err = err; best_sf = (uint8_t)c; }
    }
    sf_byte = best_sf;
    float thr = 2.0f * nv_ue4m3_to_f32(best_sf) * global_scale;
    uint32_t p0 = 0u, p1 = 0u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t code0 = ((v[j]     < 0.0f) ? 2u : 0u) | ((fabsf(v[j])     >= thr) ? 1u : 0u);
        uint32_t code1 = ((v[8 + j] < 0.0f) ? 2u : 0u) | ((fabsf(v[8 + j]) >= thr) ? 1u : 0u);
        p0 |= (code0 << (j * 4));
        p1 |= (code1 << (j * 4));
    }
    c2_0 = p0;
    c2_1 = p1;
}

__global__ void nv2_pack_mma_kernel(
        const float* __restrict__ src0,
        const float* __restrict__ src1, // mode==2 (Up)
        int N, int K, int mode,
        const float* __restrict__ d_scale,
        uint2*    __restrict__ W_q,
        uint32_t* __restrict__ W_sf) {
    int kt  = blockIdx.x;
    int m16 = blockIdx.y;
    int KT  = K >> 6;
    int tid = threadIdx.x; // 0..31
    float S = *d_scale;

    __shared__ uint32_t sm_c2[16][8];
    __shared__ uint32_t sm_sf[16];

    if (tid < 16) {
        int r_logical = m16 * 16 + tid;
        const float* row_ptr = nullptr;
        if (mode == 0) {
            if (r_logical < N) row_ptr = src0 + (size_t)r_logical * K + kt * 64;
        } else {
            int half_m16 = m16 >> 1;
            int is_up    = m16 & 1;
            int row_gu   = half_m16 * 16 + tid;
            if (row_gu < N) row_ptr = (is_up ? src1 : src0) + (size_t)row_gu * K + kt * 64;
        }
        if (row_ptr) {
            uint8_t sfb[4];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                float v[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) v[i] = row_ptr[b * 16 + i];
                uint32_t c0, c1;
                quant16_to_nv2(v, S, c0, c1, sfb[b]);
                sm_c2[tid][b * 2 + 0] = c0;
                sm_c2[tid][b * 2 + 1] = c1;
            }
            sm_sf[tid] = (uint32_t)sfb[0] | ((uint32_t)sfb[1] << 8)
                       | ((uint32_t)sfb[2] << 16) | ((uint32_t)sfb[3] << 24);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sm_c2[tid][j] = 0u;
            sm_sf[tid] = 0u;
        }
    }
    __syncthreads();

    int group = tid >> 2;
    int tid4  = tid & 3;
    size_t tile_idx = (size_t)m16 * KT + kt;
    uint2 w2;
    w2.x = sm_c2[group + 0][tid4] | (sm_c2[group + 0][4 + tid4] << 2);
    w2.y = sm_c2[group + 8][tid4] | (sm_c2[group + 8][4 + tid4] << 2);
    W_q[tile_idx * 32 + tid] = w2;

    if (tid < 16) {
        int g = tid >> 1;
        int p = tid & 1;
        W_sf[tile_idx * 16 + tid] = sm_sf[g + p * 8];
    }
}

// Each block packs one (m16, kt) 16x64 tile: 16 threads (1 per row of the 16x64 tile) compute 4 block-16 chunks ->
// writes directly into MMA-pre-swizzled W_q [N_pad/16, K/64, 32] uint4 & W_sf [N_pad/16, K/64, 16] uint32_t!
// Mode 0: normal [N, K]; Mode 1: interleaved HC_up [4, D, K] -> row = d*4 + c; Mode 2: paired Gate+Up!
__global__ void nvfp4_pack_mma_kernel(
        const float* __restrict__ src0,
        const float* __restrict__ src1,     // only for mode==2 (Up)
        int N, int K, int mode, int D_hc,
        const float* __restrict__ d_scale,
        uint4*    __restrict__ W_q,
        uint32_t* __restrict__ W_sf) {
    int kt  = blockIdx.x;
    int m16 = blockIdx.y;
    int KT  = K >> 6;
    int tid = threadIdx.x; // 0..31 (1 warp per 16x64 tile!)
    float S = *d_scale;

    __shared__ uint32_t sm_q[16][8]; // 16 rows x 8 u32 (64 nibbles/row)
    __shared__ uint32_t sm_sf[16];   // 16 rows x 1 u32 (4 ue4m3 bytes/row)

    if (tid < 16) {
        int r_logical = m16 * 16 + tid;
        const float* row_ptr = nullptr;
        if (mode == 0) {
            if (r_logical < N) row_ptr = src0 + (size_t)r_logical * K + kt * 64;
        } else if (mode == 1) {
            int d_idx = r_logical >> 2;
            int c     = r_logical & 3;
            if (d_idx < D_hc) row_ptr = src0 + ((size_t)c * D_hc + d_idx) * K + kt * 64;
        } else {
            // mode == 2: paired Gate+Up! even m16 = Gate[m16/2], odd m16 = Up[m16/2]
            int half_m16 = m16 >> 1;
            int is_up    = m16 & 1;
            int row_gu   = half_m16 * 16 + tid;
            if (row_gu < N) row_ptr = (is_up ? src1 : src0) + (size_t)row_gu * K + kt * 64;
        }
        if (row_ptr) {
            uint8_t sfb[4];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                float v[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) v[i] = row_ptr[b * 16 + i];
                uint32_t q0, q1;
                quant16_to_nvfp4(v, S, q0, q1, sfb[b]);
                sm_q[tid][b * 2 + 0] = q0;
                sm_q[tid][b * 2 + 1] = q1;
            }
            sm_sf[tid] = (uint32_t)sfb[0] | ((uint32_t)sfb[1] << 8)
                       | ((uint32_t)sfb[2] << 16) | ((uint32_t)sfb[3] << 24);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sm_q[tid][j] = 0u;
            sm_sf[tid] = 0u;
        }
    }
    __syncthreads();

    // Write MMA-pre-swizzled uint4 per lane (0..31)
    int group = tid >> 2;
    int tid4  = tid & 3;
    size_t tile_idx = (size_t)m16 * KT + kt;
    uint4 a4;
    a4.x = sm_q[group + 0][tid4];
    a4.y = sm_q[group + 8][tid4];
    a4.z = sm_q[group + 0][4 + tid4];
    a4.w = sm_q[group + 8][4 + tid4];
    W_q[tile_idx * 32 + tid] = a4;

    if (tid < 16) {
        int g = tid >> 1;
        int p = tid & 1;
        W_sf[tile_idx * 16 + tid] = sm_sf[g + p * 8];
    }
}

__global__ void f32_to_f16_kernel(const float* __restrict__ src, half* __restrict__ dst, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

// =========================================================================
// 2. Online Activation Quantization: FP32 [M, K] -> NVFP4Act (M=1..8)
// =========================================================================
__global__ void nvfp4_quantize_f32_kernel(
        const float* __restrict__ x_f32,
        uint32_t* __restrict__ dst_q,
        uint32_t* __restrict__ dst_sf,
        float*    __restrict__ dst_s,
        int M, int K) {
    int m    = blockIdx.x; // 0..7
    int tid  = threadIdx.x; // 0..255
    int lane = tid & 31, warp = tid >> 5;
    int KT   = K >> 6;
    int K8   = K >> 3;

    NV_PDL_WAIT();
    if (m >= M) {
        // Zero-pad unused token slots t=M..7 so m16n8k64 can run branchlessly!
        for (int i = tid; i < K8; i += 256) dst_q[(size_t)m * K8 + i] = 0u;
        for (int i = tid; i < KT; i += 256) dst_sf[(size_t)m * KT + i] = 0u;
        if (tid == 0) dst_s[m] = 0.0f;
        return;
    }

    const float* row = x_f32 + (size_t)m * K;
    float local_max = 0.0f;
    for (int i = tid; i < K; i += 256) local_max = fmaxf(local_max, fabsf(row[i]));
    local_max = nv_warp_reduce_max(local_max);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = local_max;
    __syncthreads();
    float amax = (sm[0] > sm[1] ? sm[0] : sm[1]);
    #pragma unroll
    for (int w = 2; w < 8; ++w) amax = fmaxf(amax, sm[w]);
    float S = fmaxf(amax / (6.0f * 256.0f), 1e-12f);
    if (tid == 0) dst_s[m] = S;

    // Each thread handles 1 K=64 tile (4 blocks of 16 -> 8 u32 q + 1 u32 sf)
    for (int kt = tid; kt < KT; kt += 256) {
        uint8_t sfb[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float v[16];
            const float* bp = row + kt * 64 + b * 16;
            #pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = bp[i];
            uint32_t q0, q1;
            quant16_to_nvfp4(v, S, q0, q1, sfb[b]);
            dst_q[(size_t)m * K8 + kt * 8 + b * 2 + 0] = q0;
            dst_q[(size_t)m * K8 + kt * 8 + b * 2 + 1] = q1;
        }
        dst_sf[(size_t)m * KT + kt] = (uint32_t)sfb[0] | ((uint32_t)sfb[1] << 8)
                                    | ((uint32_t)sfb[2] << 16) | ((uint32_t)sfb[3] << 24);
    }
    NV_PDL_TRIGGER();
}

// =========================================================================
// 3. General NVFP4 m16n8k64 Dense Linear Forward (M=1..8 simultaneously!)
// =========================================================================
template <int WARPS, int K_DIM, int RT>
__global__ void __launch_bounds__(WARPS * 32, 4) nvfp4_linear_kernel(
        const uint4*    __restrict__ W_q,
        const uint32_t* __restrict__ W_sf,
        float                        W_scale,
        const uint32_t* __restrict__ X_q,
        const uint32_t* __restrict__ X_sf,
        const float*    __restrict__ X_s,
        float*          __restrict__ Y,
        int M, int N) {
    constexpr int KT = K_DIM / 64;
    constexpr int K8 = K_DIM / 8;
    int warp  = threadIdx.y;
    int lane  = threadIdx.x;
    int tid   = warp * 32 + lane;
    int group = lane >> 2;
    int tid4  = lane & 3;

    __shared__ uint32_t sm_xq[KT][8][8];
    __shared__ uint32_t sm_xsf[KT][8];
    __shared__ float    sm_xs[8];

    NV_PDL_WAIT();
    for (int i = tid; i < 8 * K8; i += WARPS * 32) {
        int tok = i / K8, k8 = i % K8;
        sm_xq[k8 >> 3][tok][k8 & 7] = __ldg(X_q + i);
    }
    for (int i = tid; i < 8 * KT; i += WARPS * 32) {
        sm_xsf[i % KT][i / KT] = __ldg(X_sf + i);
    }
    if (tid < 8) sm_xs[tid] = __ldg(X_s + tid) * W_scale;
    __syncthreads();

    int n0 = tid4 * 2;
    float sc0 = sm_xs[n0 + 0];
    float sc1 = sm_xs[n0 + 1];

    int base_m16 = (blockIdx.x * WARPS + warp) * RT;
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        int m16 = base_m16 + rt;
        int r0 = m16 * 16 + group;
        int r1 = r0 + 8;
        if (m16 * 16 >= N) break;

        const uint4*    wq_row  = W_q  + (size_t)m16 * KT * 32 + lane;
        const uint32_t* wsf_row = W_sf + (size_t)m16 * KT * 16 + group * 2 + (tid4 & 1);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 4
        for (int kt = 0; kt < KT; ++kt) {
            uint4 a4 = __ldg(wq_row + kt * 32);
            uint32_t sfa = (tid4 < 2) ? __ldg(wsf_row + kt * 16) : 0u;
            uint32_t b[2] = { sm_xq[kt][group][tid4], sm_xq[kt][group][4 + tid4] };
            uint32_t sfb  = (tid4 == 0) ? sm_xsf[kt][group] : 0u;
            uint32_t a[4] = { a4.x, a4.y, a4.z, a4.w };
            mma_nvfp4_m16n8k64(acc, a, b, acc, sfa, sfb);
        }
        if (r0 < N) {
            if (n0 + 0 < M) Y[(size_t)(n0 + 0) * N + r0] = acc[0] * sc0;
            if (n0 + 1 < M) Y[(size_t)(n0 + 1) * N + r0] = acc[1] * sc1;
        }
        if (r1 < N) {
            if (n0 + 0 < M) Y[(size_t)(n0 + 0) * N + r1] = acc[2] * sc0;
            if (n0 + 1 < M) Y[(size_t)(n0 + 1) * N + r1] = acc[3] * sc1;
        }
    }
    NV_PDL_TRIGGER();
}

// =========================================================================
// 4. Fused Split-K NVFP4 HC Down + Scale + SiLU + Inject (272 CTAs, self-zeroing!)
// W [260 -> 272, 8192] NVFP4 -> 17 m16 tiles x 16 split-K slices = 272 CTAs!
// =========================================================================
__device__ static unsigned int g_nvhc_down_ctr[32];

__global__ void __launch_bounds__(32, 8) nvfp4_hc_down_silu_inject_kernel(
        const uint4*    __restrict__ W_q,
        const uint32_t* __restrict__ W_sf,
        float                        W_scale,
        const uint32_t* __restrict__ X_q,    // [8, 1024]
        const uint32_t* __restrict__ X_sf,   // [8, 128]
        const float*    __restrict__ X_s,    // [8]
        float*          __restrict__ part,   // [8, 272] self-zeroed!
        float*          __restrict__ lo_f32, // [M, 256]
        float*          __restrict__ inject, // [M, 4]
        int M, float hc_scale) {
    constexpr int KT = 128; // 8192 / 64
    constexpr int SK = 16;  // 8 KT per CTA!
    constexpr int KT_PER = KT / SK; // 8
    int m16  = blockIdx.x; // 0..16
    int sk   = blockIdx.y; // 0..15
    int lane = threadIdx.x;
    int group = lane >> 2;
    int tid4  = lane & 3;
    int kt0   = sk * KT_PER;

    __shared__ uint32_t sm_xq[KT_PER][8][8]; // 2 KB
    __shared__ uint32_t sm_xsf[KT_PER][8];   // 256 B

    NV_PDL_WAIT();
    // 32 threads load 8 tokens x 8 KT x 8 u32 = 512 u32 (16 loads/thread)
    for (int i = lane; i < KT_PER * 8 * 8; i += 32) {
        int k_loc = i & 7;
        int tok   = (i >> 3) & 7;
        int kl    = i >> 6;
        sm_xq[kl][tok][k_loc] = __ldg(X_q + (size_t)tok * 1024 + (kt0 + kl) * 8 + k_loc);
    }
    for (int i = lane; i < KT_PER * 8; i += 32) {
        int tok = i & 7, kl = i >> 3;
        sm_xsf[kl][tok] = __ldg(X_sf + (size_t)tok * KT + (kt0 + kl));
    }
    __syncwarp();

    const uint4*    wq_row  = W_q  + ((size_t)m16 * KT + kt0) * 32 + lane;
    const uint32_t* wsf_row = W_sf + ((size_t)m16 * KT + kt0) * 16 + group * 2 + (tid4 & 1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int kl = 0; kl < KT_PER; ++kl) {
        uint4 a4 = __ldg(wq_row + kl * 32);
        uint32_t sfa = (tid4 < 2) ? __ldg(wsf_row + kl * 16) : 0u;
        uint32_t b[2] = { sm_xq[kl][group][tid4], sm_xq[kl][group][4 + tid4] };
        uint32_t sfb  = (tid4 == 0) ? sm_xsf[kl][group] : 0u;
        uint32_t a[4] = { a4.x, a4.y, a4.z, a4.w };
        mma_nvfp4_m16n8k64(acc, a, b, acc, sfa, sfb);
    }

    int r0 = m16 * 16 + group, r1 = r0 + 8, n0 = tid4 * 2;
    size_t sk_off = (size_t)sk * 8 * 272;
    if (r0 < 260) {
        if (n0 + 0 < M) part[sk_off + (size_t)(n0 + 0) * 272 + r0] = acc[0];
        if (n0 + 1 < M) part[sk_off + (size_t)(n0 + 1) * 272 + r0] = acc[1];
    }
    if (r1 < 260) {
        if (n0 + 0 < M) part[sk_off + (size_t)(n0 + 0) * 272 + r1] = acc[2];
        if (n0 + 1 < M) part[sk_off + (size_t)(n0 + 1) * 272 + r1] = acc[3];
    }
    __syncwarp();
    int is_last = 0;
    if (lane == 0) {
        __threadfence();
        unsigned int d = atomicAdd(&g_nvhc_down_ctr[m16], 1u) + 1u;
        if (d == (unsigned int)SK) {
            g_nvhc_down_ctr[m16] = 0u;
            is_last = 1;
        }
    }
    is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
    if (!is_last) return;

    // Last CTA deterministically reduces sk=0..15 in fixed order (0.000000e+00 M=1 vs M=2..8 parity!)
    for (int t = 0; t < M; ++t) {
        float sc = __ldg(X_s + t) * W_scale * hc_scale;
        if (lane < 16) {
            int row = m16 * 16 + lane;
            if (row < 260) {
                float sum = 0.0f;
                #pragma unroll
                for (int s = 0; s < SK; ++s) {
                    sum += nv_ld_cg_f32(&part[((size_t)s * 8 + t) * 272 + row]);
                }
                float v = sum * sc;
                if (row < 256) lo_f32[(size_t)t * 256 + row] = v / (1.0f + expf(-v));
                else           inject[(size_t)t * 4 + (row - 256)] = v;
            }
        }
    }
    NV_PDL_TRIGGER();
}

// =========================================================================
// 5. Fused Inline-Quantizing NVFP4 HC Up + Pre-Gated Combine (128 CTAs!)
// Reads lo_f32 [M, 256] -> inline NVFP4 in SMEM -> m16n8k64 on W_up [8192, 256]
// -> 2-shuffle c=0..3 combine -> writes cur_f32 + inline cur_nvfp4 (and optional cur_q8)!
// 64 CTAs x 8 warps = 32 dims/CTA -> produces 2 NVFP4 blocks (16 each) + 1 Q8_1 block (32)!
// Wait: 128 CTAs x 4 warps = 16 dims/CTA (exact 1 NVFP4 block, 0.75 waves!) when cur_q8==nullptr!
// =========================================================================
template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32, 4) nvfp4_hc_up_pre_gated_kernel(
        const uint4*    __restrict__ W_q,      // [512, 4, 32] uint4 (row = d*4 + c)
        const uint32_t* __restrict__ W_sf,     // [512, 4, 16] u32
        float                        W_scale,
        const float*    __restrict__ lo_f32,   // [M, 256]
        const float*    __restrict__ xn,       // [M, 4, 2048]
        float*          __restrict__ cur_f32,  // [M, 2048]
        uint32_t*       __restrict__ cur_nvq,  // optional [8, 256]
        uint8_t*        __restrict__ cur_nvsf, // optional [8, 128] (byte-addressable -> 32 u32!)
        float*          __restrict__ cur_nvs,  // optional [8]
        block_q8_1*     __restrict__ cur_q8,   // optional [M, 64] (only valid when WARPS==8)
        int M) {
    constexpr int KT = 4; // 256 / 64
    int warp  = threadIdx.y; // 0..WARPS-1 -> 4 dims/warp!
    int lane  = threadIdx.x;
    int tid   = warp * 32 + lane;
    int group = lane >> 2;   // 0..7 -> c = group & 3, d_sub = group >> 2 (0..1)
    int tid4  = lane & 3;    // 0..3 -> tokens (2*tid4, 2*tid4+1)

    __shared__ uint32_t sm_xq[KT][8][8]; // 1 KB
    __shared__ uint32_t sm_xsf[KT][8];   // 128 B
    __shared__ float    sm_xs[8];        // 32 B
    __shared__ float    sm_cur[8][WARPS * 4]; // [8, 16] or [8, 32]

    NV_PDL_WAIT();
    // Quantize lo_f32 [M, 256] inline into SMEM (first 8 threads/blocks: 1 warp per token or 32 threads total!)
    // Use first M*4 threads (<= 32) for KT=4 chunks, after computing per-token amax!
    // Simple: warps 0..3 handle tokens 0..3, then 4..7 (each warp handles 1 token of 256 floats = 8 floats/lane!)
    for (int t = warp; t < 8; t += WARPS) {
        if (t < M) {
            const float* lp = lo_f32 + (size_t)t * 256;
            float am = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) am = fmaxf(am, fabsf(__ldg(lp + j * 32 + lane)));
            am = nv_warp_reduce_max(am);
            float S = fmaxf(am / (6.0f * 256.0f), 1e-12f);
            if (lane == 0) sm_xs[t] = S * W_scale;
            if (lane < 4) {
                int kt = lane;
                uint8_t sfb[4];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float v[16];
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) v[i] = __ldg(lp + kt * 64 + b * 16 + i);
                    uint32_t q0, q1;
                    quant16_to_nvfp4(v, S, q0, q1, sfb[b]);
                    sm_xq[kt][t][b * 2 + 0] = q0;
                    sm_xq[kt][t][b * 2 + 1] = q1;
                }
                sm_xsf[kt][t] = (uint32_t)sfb[0] | ((uint32_t)sfb[1] << 8)
                              | ((uint32_t)sfb[2] << 16) | ((uint32_t)sfb[3] << 24);
            }
        } else {
            if (lane == 0) sm_xs[t] = 0.0f;
            if (lane < 4) {
                sm_xsf[lane][t] = 0u;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sm_xq[lane][t][j] = 0u;
            }
        }
    }
    __syncthreads();

    // Each warp computes 1 m16 tile = 4 dims x 4 streams!
    int m16 = blockIdx.x * WARPS + warp;
    const uint4*    wq_row  = W_q  + (size_t)m16 * KT * 32 + lane;
    const uint32_t* wsf_row = W_sf + (size_t)m16 * KT * 16 + group * 2 + (tid4 & 1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int kt = 0; kt < KT; ++kt) {
        uint4 a4 = __ldg(wq_row + kt * 32);
        uint32_t sfa = (tid4 < 2) ? __ldg(wsf_row + kt * 16) : 0u;
        uint32_t b[2] = { sm_xq[kt][group][tid4], sm_xq[kt][group][4 + tid4] };
        uint32_t sfb  = (tid4 == 0) ? sm_xsf[kt][group] : 0u;
        uint32_t a[4] = { a4.x, a4.y, a4.z, a4.w };
        mma_nvfp4_m16n8k64(acc, a, b, acc, sfa, sfb);
    }

    int c   = group & 3;
    int d0  = m16 * 4 + (group >> 2);      // dims 0, 1 of this warp
    int d1  = d0 + 2;                      // dims 2, 3 of this warp
    int n0  = tid4 * 2;
    float sc0 = sm_xs[n0 + 0], sc1 = sm_xs[n0 + 1];

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    if (n0 + 0 < M) {
        float g00 = 1.0f / (1.0f + expf(-(acc[0] * sc0)));
        float g10 = 1.0f / (1.0f + expf(-(acc[2] * sc0)));
        c00 = __ldg(&xn[((size_t)(n0 + 0) * 4 + c) * 2048 + d0]) * g00;
        c10 = __ldg(&xn[((size_t)(n0 + 0) * 4 + c) * 2048 + d1]) * g10;
    }
    if (n0 + 1 < M) {
        float g01 = 1.0f / (1.0f + expf(-(acc[1] * sc1)));
        float g11 = 1.0f / (1.0f + expf(-(acc[3] * sc1)));
        c01 = __ldg(&xn[((size_t)(n0 + 1) * 4 + c) * 2048 + d0]) * g01;
        c11 = __ldg(&xn[((size_t)(n0 + 1) * 4 + c) * 2048 + d1]) * g11;
    }
    // Exact pair-sum across c=0..3: (c0+c2) then +(c1+c3)!
    c00 += __shfl_xor_sync(0xFFFFFFFFu, c00, 8); c00 += __shfl_xor_sync(0xFFFFFFFFu, c00, 4);
    c01 += __shfl_xor_sync(0xFFFFFFFFu, c01, 8); c01 += __shfl_xor_sync(0xFFFFFFFFu, c01, 4);
    c10 += __shfl_xor_sync(0xFFFFFFFFu, c10, 8); c10 += __shfl_xor_sync(0xFFFFFFFFu, c10, 4);
    c11 += __shfl_xor_sync(0xFFFFFFFFu, c11, 8); c11 += __shfl_xor_sync(0xFFFFFFFFu, c11, 4);

    if (c == 0) {
        int dl0 = warp * 4 + (group >> 2);
        int dl1 = dl0 + 2;
        sm_cur[n0 + 0][dl0] = c00 * 0.25f;
        sm_cur[n0 + 1][dl0] = c01 * 0.25f;
        sm_cur[n0 + 0][dl1] = c10 * 0.25f;
        sm_cur[n0 + 1][dl1] = c11 * 0.25f;
    }
    __syncthreads();

    int d_base = blockIdx.x * (WARPS * 4);
    // Write cur_f32
    if (cur_f32) {
        int tot = M * (WARPS * 4);
        for (int i = tid; i < tot; i += WARPS * 32) {
            int t = i / (WARPS * 4), dl = i % (WARPS * 4);
            cur_f32[(size_t)t * 2048 + d_base + dl] = sm_cur[t][dl];
        }
    }
    // Inline cur_nvfp4 (16 elems per block -> 1 or 2 blocks per CTA!)
    if (cur_nvq && cur_nvsf) {
        constexpr int NBLK = (WARPS * 4) / 16; // 1 for WARPS=4, 2 for WARPS=8
        if (tid < 8 * NBLK) {
            int t = tid / NBLK, b = tid % NBLK;
            int blk16 = blockIdx.x * NBLK + b; // 0..127
            if (t < M) {
                float v[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) v[i] = sm_cur[t][b * 16 + i];
                uint32_t q0, q1; uint8_t sf_b;
                quant16_to_nvfp4(v, NVFP4_S_HC, q0, q1, sf_b);
                cur_nvq[(size_t)t * 256 + blk16 * 2 + 0] = q0;
                cur_nvq[(size_t)t * 256 + blk16 * 2 + 1] = q1;
                cur_nvsf[(size_t)t * 128 + blk16] = sf_b;
            } else {
                cur_nvq[(size_t)t * 256 + blk16 * 2 + 0] = 0u;
                cur_nvq[(size_t)t * 256 + blk16 * 2 + 1] = 0u;
                cur_nvsf[(size_t)t * 128 + blk16] = 0u;
            }
        }
        if (blockIdx.x == 0 && tid < 8 && cur_nvs) {
            cur_nvs[tid] = (tid < M) ? NVFP4_S_HC : 0.0f;
        }
    }
    // Optional inline Q8_1 (only when WARPS == 8 -> 32 dims/CTA)
    if constexpr (WARPS == 8) {
        if (cur_q8 && warp < M) {
            float v = sm_cur[warp][lane];
            float amax = nv_warp_reduce_max_abs(v);
            float d = amax / 127.0f;
            float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int qv = max(-127, min(127, __float2int_rn(v * inv_d)));
            int sum_q = qv;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, o);
            block_q8_1* qb = &cur_q8[(size_t)warp * 64 + blockIdx.x];
            qb->qs[lane] = (int8_t)qv;
            if (lane == 0) { qb->d = d; qb->s = d * (float)sum_q; }
        }
    }
    NV_PDL_TRIGGER();
}

// =========================================================================
// 6. Fused NVFP4 Shared Expert: Gate+Up+SiLU+Inline NVFP4 (32 CTAs -> 16 rows/CTA!)
// =========================================================================
__global__ void __launch_bounds__(64, 8) nvfp4_shexp_gate_up_silu_quant_kernel(
        const uint4*    __restrict__ W_q,     // [64, 32, 32] paired Gate+Up (32 m16 pairs!)
        const uint32_t* __restrict__ W_sf,    // [64, 32, 16]
        float                        W_scale,
        const uint32_t* __restrict__ X_q,     // [8, 256]
        const uint32_t* __restrict__ X_sf,    // [8, 32]
        const float*    __restrict__ X_s,     // [8]
        uint32_t*       __restrict__ dst_q,   // [8, 64]
        uint8_t*        __restrict__ dst_sf,  // [8, 32]
        float*          __restrict__ dst_s,   // [8]
        int M) {
    constexpr int KT = 32; // 2048 / 64
    int m16   = blockIdx.x; // 0..31 (32 CTAs x 2 warps = Gate warp 0 + Up warp 1 -> 16 rows/CTA!)
    int warp  = threadIdx.y; // 0 = Gate, 1 = Up!
    int lane  = threadIdx.x;
    int tid   = warp * 32 + lane;
    int group = lane >> 2;
    int tid4  = lane & 3;

    __shared__ uint32_t sm_xq[KT][8][8]; // 8 KB
    __shared__ uint32_t sm_xsf[KT][8];   // 1 KB
    __shared__ float    sm_xs[8];
    __shared__ float    sm_gu[2][8][16]; // [gate/up][tok][row16]

    NV_PDL_WAIT();
    for (int i = tid; i < 8 * 256; i += 64) {
        int tok = i >> 8, k8 = i & 255;
        sm_xq[k8 >> 3][tok][k8 & 7] = __ldg(X_q + i);
    }
    for (int i = tid; i < 8 * KT; i += 64) {
        sm_xsf[i & 31][i >> 5] = __ldg(X_sf + i);
    }
    if (tid < 8) sm_xs[tid] = __ldg(X_s + tid) * W_scale;
    __syncthreads();

    int tile = m16 * 2 + warp;
    const uint4*    wq_row  = W_q  + (size_t)tile * KT * 32 + lane;
    const uint32_t* wsf_row = W_sf + (size_t)tile * KT * 16 + group * 2 + (tid4 & 1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 4
    for (int kt = 0; kt < KT; ++kt) {
        uint4 a4 = __ldg(wq_row + kt * 32);
        uint32_t sfa = (tid4 < 2) ? __ldg(wsf_row + kt * 16) : 0u;
        uint32_t b[2] = { sm_xq[kt][group][tid4], sm_xq[kt][group][4 + tid4] };
        uint32_t sfb  = (tid4 == 0) ? sm_xsf[kt][group] : 0u;
        uint32_t a[4] = { a4.x, a4.y, a4.z, a4.w };
        mma_nvfp4_m16n8k64(acc, a, b, acc, sfa, sfb);
    }

    int n0 = tid4 * 2;
    sm_gu[warp][n0 + 0][group + 0] = acc[0] * sm_xs[n0 + 0];
    sm_gu[warp][n0 + 1][group + 0] = acc[1] * sm_xs[n0 + 1];
    sm_gu[warp][n0 + 0][group + 8] = acc[2] * sm_xs[n0 + 0];
    sm_gu[warp][n0 + 1][group + 8] = acc[3] * sm_xs[n0 + 1];
    __syncthreads();

    if (tid < 8) {
        int t = tid;
        if (t < M) {
            float v[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float g = sm_gu[0][t][i];
                float u = sm_gu[1][t][i];
                v[i] = (g / (1.0f + expf(-g))) * u;
            }
            uint32_t q0, q1; uint8_t sfb;
            quant16_to_nvfp4(v, NVFP4_S_INTER, q0, q1, sfb);
            dst_q[(size_t)t * 64 + m16 * 2 + 0] = q0;
            dst_q[(size_t)t * 64 + m16 * 2 + 1] = q1;
            dst_sf[(size_t)t * 32 + m16] = sfb;
        } else {
            dst_q[(size_t)t * 64 + m16 * 2 + 0] = 0u;
            dst_q[(size_t)t * 64 + m16 * 2 + 1] = 0u;
            dst_sf[(size_t)t * 32 + m16] = 0u;
        }
        if (m16 == 0) dst_s[t] = (t < M) ? NVFP4_S_INTER : 0.0f;
    }
    NV_PDL_TRIGGER();
}

// =========================================================================
// 7. Persistent Work-Stealing NVFP4 Routed MoE + Optional Fused MX W4A8 Virtual Shared Expert!
// Eliminates all 80 Shared-Expert launches, all 40 MoE fork/join events, and ALL dead early-exit CTAs!
// Uses streaming .cs loads on cold routed experts to preserve pinned 96 MB L2 lines!
// =========================================================================
template <int WARPS, int W_BITS = 4>
__global__ void __launch_bounds__(WARPS * 32, 4) nvfp4_moe_gate_up_silu_quant_kernel(
        const ExpertGroupTask* __restrict__ groups,
        int max_groups, const int32_t* __restrict__ d_n_groups,
        const uint8_t* __restrict__ gate_up_base,
        const float*   __restrict__ d_gu_scales,
        size_t gu_stride, size_t gu_q_bytes,
        const uint32_t* __restrict__ X_q,        // [M_pad, 256]
        const uint32_t* __restrict__ X_sf,       // [M_pad, 32]
        const float*    __restrict__ X_s,        // [M_pad]
        uint32_t*       __restrict__ inter_q,    // [max_pairs, 64]
        uint8_t*        __restrict__ inter_sf,   // [max_pairs, 32]
        float*          __restrict__ inter_s,    // [max_pairs]
        const uint4*    __restrict__ sh_wq,      // optional MX W4A8 Shared Expert [64, 32, 32]
        const uint16_t* __restrict__ sh_wsf,     // optional MX W4A8 Shared Expert [64, 32, 16]
        const uint32_t* __restrict__ sh_x_mxq,   // optional [M_pad, 512]
        const uint8_t*  __restrict__ sh_x_mxsf,  // optional [M_pad, 64]
        uint32_t*       __restrict__ sh_inter_q, // optional [M_pad, 128]
        uint8_t*        __restrict__ sh_inter_sf,// optional [M_pad, 16]
        const int32_t*  __restrict__ d_M_actual,
        int M_max)
{
    constexpr int KT = 32; // 2048 / 64
    constexpr int TILES_X = 32 / WARPS; // 16 (WARPS=2) or 8 (WARPS=4)
    NV_PDL_WAIT();
    int n_routed  = d_n_groups ? (*d_n_groups) : max_groups;
    int M_act     = (sh_wq != nullptr) ? (d_M_actual ? min(M_max, max(0, *d_M_actual)) : M_max) : 0;
    int sh_chunks = (M_act + 7) >> 3;
    int tot_tiles = (sh_chunks + n_routed) * TILES_X;
    if (blockIdx.x >= tot_tiles) return;

    int warp  = threadIdx.y;
    int lane  = threadIdx.x;
    int tid   = warp * 32 + lane;
    int group = lane >> 2;
    int tid4  = lane & 3;
    int n0    = tid4 * 2;

    __shared__ ExpertGroupTask s_grp;
    // Union Shared-Expert MXFP8 SMEM (16.5 KB) with Routed-Expert NVFP4 SMEM (9 KB) -> 0 extra SMEM!
    __shared__ union {
        struct {
            uint32_t xq[KT][8][8]; // 8 KB
            uint32_t xsf[KT][8];   // 1 KB
            float    xs[8];
        } nv;
        struct {
            uint32_t xq[64][8][8]; // 16 KB
            uint8_t  xsf[64][8];   // 512 B
        } mx;
    } sm_in;
    __shared__ float sm_act[8][WARPS * 16]; // [8][32] or [8][64]

    auto silu_mul = [](float g_val, float u_val) -> float {
        return (g_val / (1.0f + expf(-g_val))) * u_val;
    };

    for (int tile_idx = blockIdx.x; tile_idx < tot_tiles; tile_idx += gridDim.x) {
        int grp_idx = tile_idx / TILES_X;
        int blk_x   = tile_idx - grp_idx * TILES_X;
        int m16     = blk_x * WARPS + warp; // 0..31
        int tg      = m16 * 2 + 0;
        int tu      = m16 * 2 + 1;

        if (grp_idx < sh_chunks) {
            // Virtual MX W4A8 Shared Expert chunk (t_base .. t_base + n_toks - 1)
            int t_base = grp_idx * 8;
            int n_toks = min(8, M_act - t_base);
            for (int i = tid; i < n_toks * 512; i += WARPS * 32) {
                int t = i >> 9, k4 = i & 511;
                sm_in.mx.xq[k4 >> 3][t][k4 & 7] = __ldg(sh_x_mxq + (size_t)(t_base + t) * 512 + k4);
            }
            for (int i = tid; i < 8 * 64; i += WARPS * 32) {
                int t = i >> 6, k32 = i & 63;
                sm_in.mx.xsf[k32][t] = (t < n_toks) ? __ldg(sh_x_mxsf + (size_t)(t_base + t) * 64 + k32) : 0u;
            }
            __syncthreads();

            const uint4*    wq_g = sh_wq  + (size_t)tg * 32 * 32 + lane;
            const uint16_t* ws_g = sh_wsf + (size_t)tg * 32 * 16 + group * 2 + (tid4 & 1);
            const uint4*    wq_u = sh_wq  + (size_t)tu * 32 * 32 + lane;
            const uint16_t* ws_u = sh_wsf + (size_t)tu * 32 * 16 + group * 2 + (tid4 & 1);

            float ag[4] = {0,0,0,0}, au[4] = {0,0,0,0};
            #pragma unroll 4
            for (int k64 = 0; k64 < 32; ++k64) {
                uint32_t b0[2] = { sm_in.mx.xq[k64*2][group][tid4], sm_in.mx.xq[k64*2][group][4 + tid4] };
                uint32_t sfb0  = (tid4 == 0) ? (uint32_t)sm_in.mx.xsf[k64*2][group] : 0u;
                uint32_t b1[2] = { sm_in.mx.xq[k64*2+1][group][tid4], sm_in.mx.xq[k64*2+1][group][4 + tid4] };
                uint32_t sfb1  = (tid4 == 0) ? (uint32_t)sm_in.mx.xsf[k64*2+1][group] : 0u;

                uint4 wg4 = __ldg(wq_g + k64 * 32);
                uint32_t sfg = (tid4 < 2) ? (uint32_t)__ldg(ws_g + k64 * 16) : 0u;
                uint32_t ag0[4] = { (wg4.x & 0x0F0F0F0Fu) << 2, (wg4.y & 0x0F0F0F0Fu) << 2,
                                    (wg4.z & 0x0F0F0F0Fu) << 2, (wg4.w & 0x0F0F0F0Fu) << 2 };
                uint32_t ag1[4] = { (wg4.x & 0xF0F0F0F0u) >> 2, (wg4.y & 0xF0F0F0F0u) >> 2,
                                    (wg4.z & 0xF0F0F0F0u) >> 2, (wg4.w & 0xF0F0F0F0u) >> 2 };
                nv_mma_w4a8_m16n8k32(ag, ag0, b0, ag, sfg & 0xFFu, sfb0);
                nv_mma_w4a8_m16n8k32(ag, ag1, b1, ag, sfg >> 8,    sfb1);

                uint4 wu4 = __ldg(wq_u + k64 * 32);
                uint32_t sfu = (tid4 < 2) ? (uint32_t)__ldg(ws_u + k64 * 16) : 0u;
                uint32_t au0[4] = { (wu4.x & 0x0F0F0F0Fu) << 2, (wu4.y & 0x0F0F0F0Fu) << 2,
                                    (wu4.z & 0x0F0F0F0Fu) << 2, (wu4.w & 0x0F0F0F0Fu) << 2 };
                uint32_t au1[4] = { (wu4.x & 0xF0F0F0F0u) >> 2, (wu4.y & 0xF0F0F0F0u) >> 2,
                                    (wu4.z & 0xF0F0F0F0u) >> 2, (wu4.w & 0xF0F0F0F0u) >> 2 };
                nv_mma_w4a8_m16n8k32(au, au0, b0, au, sfu & 0xFFu, sfb0);
                nv_mma_w4a8_m16n8k32(au, au1, b1, au, sfu >> 8,    sfb1);
            }
            sm_act[n0 + 0][warp * 16 + group + 0] = silu_mul(ag[0], au[0]);
            sm_act[n0 + 1][warp * 16 + group + 0] = silu_mul(ag[1], au[1]);
            sm_act[n0 + 0][warp * 16 + group + 8] = silu_mul(ag[2], au[2]);
            sm_act[n0 + 1][warp * 16 + group + 8] = silu_mul(ag[3], au[3]);
            __syncthreads();

            if constexpr (WARPS == 2) {
                int blk32 = blk_x;
                for (int t = warp; t < 8; t += 2) {
                    if (t < n_toks) {
                        nv_warp_store_mxfp8(sm_act[t][lane],
                            sh_inter_q + (size_t)(t_base + t) * 128 + blk32 * 8,
                            sh_inter_sf + (size_t)(t_base + t) * 16 + blk32, lane);
                    } else if (lane == 0) {
                        sh_inter_sf[(size_t)(t_base + t) * 16 + blk32] = 0u;
                    }
                }
            } else {
                int half_w = warp >> 1, sub_w = warp & 1;
                int blk32 = blk_x * 2 + half_w;
                for (int t = sub_w; t < 8; t += 2) {
                    if (t < n_toks) {
                        nv_warp_store_mxfp8(sm_act[t][half_w * 32 + lane],
                            sh_inter_q + (size_t)(t_base + t) * 128 + blk32 * 8,
                            sh_inter_sf + (size_t)(t_base + t) * 16 + blk32, lane);
                    } else if (lane == 0) {
                        sh_inter_sf[(size_t)(t_base + t) * 16 + blk32] = 0u;
                    }
                }
            }
            __syncthreads();
            continue;
        }

        // Routed NVFP4 Expert Group (g = grp_idx - sh_chunks)
        int g = grp_idx - sh_chunks;
        {
            const uint32_t* sp = reinterpret_cast<const uint32_t*>(groups + g);
            uint32_t*       dp = reinterpret_cast<uint32_t*>(&s_grp);
            if (tid < (int)(sizeof(ExpertGroupTask) / 4)) dp[tid] = __ldg(sp + tid);
        }
        __syncthreads();

        int n_toks = s_grp.n_toks;
        int exp_id = s_grp.exp_id;
        float sw   = __ldg(d_gu_scales + exp_id);

        for (int i = tid; i < n_toks * 256; i += WARPS * 32) {
            int t = i >> 8, k8 = i & 255;
            sm_in.nv.xq[k8 >> 3][t][k8 & 7] = __ldg(X_q + (size_t)s_grp.tok_idx[t] * 256 + k8);
        }
        for (int i = tid; i < 8 * KT; i += WARPS * 32) {
            int t = i >> 5, kt = i & 31;
            sm_in.nv.xsf[kt][t] = (t < n_toks) ? __ldg(X_sf + (size_t)s_grp.tok_idx[t] * KT + kt) : 0u;
        }
        if (tid < 8) sm_in.nv.xs[tid] = (tid < n_toks) ? (__ldg(X_s + s_grp.tok_idx[tid]) * sw) : 0.0f;
        __syncthreads();

        const uint8_t*  ep   = gate_up_base + (size_t)exp_id * gu_stride;
        const uint32_t* W_sf = reinterpret_cast<const uint32_t*>(ep + gu_q_bytes);
        const uint32_t* wsf_g = W_sf + (size_t)tg * KT * 16 + group * 2 + (tid4 & 1);
        const uint32_t* wsf_u = W_sf + (size_t)tu * KT * 16 + group * 2 + (tid4 & 1);

        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (W_BITS == 2) {
            const uint2* W_q2  = reinterpret_cast<const uint2*>(ep);
            const uint2* wq2_g = W_q2 + (size_t)tg * KT * 32 + lane;
            const uint2* wq2_u = W_q2 + (size_t)tu * KT * 32 + lane;
            #pragma unroll 4
            for (int kt = 0; kt < KT; ++kt) {
                uint32_t b[2] = { sm_in.nv.xq[kt][group][tid4], sm_in.nv.xq[kt][group][4 + tid4] };
                uint32_t sfb  = (tid4 == 0) ? sm_in.nv.xsf[kt][group] : 0u;

                uint2 wg2 = __ldg(wq2_g + kt * 32);
                uint32_t sfag = (tid4 < 2) ? nv_ldg_cs_u32(wsf_g + kt * 16) : 0u;
                uint32_t a_g[4] = {
                    nv2_expand8_e2m1(wg2.x), nv2_expand8_e2m1(wg2.y),
                    nv2_expand8_e2m1(wg2.x >> 2), nv2_expand8_e2m1(wg2.y >> 2)
                };
                mma_nvfp4_m16n8k64(ag, a_g, b, ag, sfag, sfb);

                uint2 wu2 = __ldg(wq2_u + kt * 32);
                uint32_t sfau = (tid4 < 2) ? nv_ldg_cs_u32(wsf_u + kt * 16) : 0u;
                uint32_t a_u[4] = {
                    nv2_expand8_e2m1(wu2.x), nv2_expand8_e2m1(wu2.y),
                    nv2_expand8_e2m1(wu2.x >> 2), nv2_expand8_e2m1(wu2.y >> 2)
                };
                mma_nvfp4_m16n8k64(au, a_u, b, au, sfau, sfb);
            }
        } else if constexpr (W_BITS == 3) {
            const uint32_t* W_q3  = reinterpret_cast<const uint32_t*>(ep);
            const uint32_t* wq3_g = W_q3 + (size_t)tg * KT * 96 + lane;
            const uint32_t* wq3_u = W_q3 + (size_t)tu * KT * 96 + lane;
            #pragma unroll 4
            for (int kt = 0; kt < KT; ++kt) {
                uint32_t b[2] = { sm_in.nv.xq[kt][group][tid4], sm_in.nv.xq[kt][group][4 + tid4] };
                uint32_t sfb  = (tid4 == 0) ? sm_in.nv.xsf[kt][group] : 0u;

                uint32_t g0 = __ldg(wq3_g + kt * 96 + 0), g1 = __ldg(wq3_g + kt * 96 + 32), g2 = __ldg(wq3_g + kt * 96 + 64);
                uint32_t sfag = (tid4 < 2) ? nv_ldg_cs_u32(wsf_g + kt * 16) : 0u;
                uint32_t a_g[4];
                nv3_unpack_a4(g0, g1, g2, a_g);
                mma_nvfp4_m16n8k64(ag, a_g, b, ag, sfag, sfb);

                uint32_t u0 = __ldg(wq3_u + kt * 96 + 0), u1 = __ldg(wq3_u + kt * 96 + 32), u2 = __ldg(wq3_u + kt * 96 + 64);
                uint32_t sfau = (tid4 < 2) ? nv_ldg_cs_u32(wsf_u + kt * 16) : 0u;
                uint32_t a_u[4];
                nv3_unpack_a4(u0, u1, u2, a_u);
                mma_nvfp4_m16n8k64(au, a_u, b, au, sfau, sfb);
            }
        } else {
            const uint4* W_q  = reinterpret_cast<const uint4*>(ep);
            const uint4* wq_g = W_q + (size_t)tg * KT * 32 + lane;
            const uint4* wq_u = W_q + (size_t)tu * KT * 32 + lane;
            #pragma unroll 4
            for (int kt = 0; kt < KT; ++kt) {
                uint32_t b[2] = { sm_in.nv.xq[kt][group][tid4], sm_in.nv.xq[kt][group][4 + tid4] };
                uint32_t sfb  = (tid4 == 0) ? sm_in.nv.xsf[kt][group] : 0u;

                uint4 ag4 = nv_ldg_cs_u4(wq_g + kt * 32);
                uint32_t sfag = (tid4 < 2) ? nv_ldg_cs_u32(wsf_g + kt * 16) : 0u;
                uint32_t a_g[4] = { ag4.x, ag4.y, ag4.z, ag4.w };
                mma_nvfp4_m16n8k64(ag, a_g, b, ag, sfag, sfb);

                uint4 au4 = nv_ldg_cs_u4(wq_u + kt * 32);
                uint32_t sfau = (tid4 < 2) ? nv_ldg_cs_u32(wsf_u + kt * 16) : 0u;
                uint32_t a_u[4] = { au4.x, au4.y, au4.z, au4.w };
                mma_nvfp4_m16n8k64(au, a_u, b, au, sfau, sfb);
            }
        }

        float sc0 = sm_in.nv.xs[n0 + 0], sc1 = sm_in.nv.xs[n0 + 1];
        sm_act[n0 + 0][warp * 16 + group + 0] = silu_mul(ag[0] * sc0, au[0] * sc0);
        sm_act[n0 + 1][warp * 16 + group + 0] = silu_mul(ag[1] * sc1, au[1] * sc1);
        sm_act[n0 + 0][warp * 16 + group + 8] = silu_mul(ag[2] * sc0, au[2] * sc0);
        sm_act[n0 + 1][warp * 16 + group + 8] = silu_mul(ag[3] * sc1, au[3] * sc1);
        __syncwarp();

        if (lane < n_toks) {
            int t = lane;
            int pair_idx = s_grp.inter_base + t;
            float v[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = sm_act[t][warp * 16 + i];
            constexpr float S_GU = 0.03125f;
            uint32_t q0, q1; uint8_t sfb_out;
            quant16_to_nvfp4(v, S_GU, q0, q1, sfb_out);
            inter_q[(size_t)pair_idx * 64 + m16 * 2 + 0] = q0;
            inter_q[(size_t)pair_idx * 64 + m16 * 2 + 1] = q1;
            inter_sf[(size_t)pair_idx * 32 + m16] = sfb_out;
            if (m16 == 0) inter_s[pair_idx] = S_GU;
        }
        __syncthreads();
    }
    NV_PDL_TRIGGER();
}

// =========================================================================
// 8. Persistent Work-Stealing NVFP4 Routed MoE Down + Optional Fused MX W4A8 Shared Expert Down!
// =========================================================================
template <int RT, int W_BITS = 4>
__global__ void __launch_bounds__(128, 4) nvfp4_moe_down_part_kernel(
        const ExpertGroupTask* __restrict__ groups,
        int max_groups, const int32_t* __restrict__ d_n_groups,
        const uint8_t*  __restrict__ down_base,
        const float*    __restrict__ d_down_scales,
        size_t down_stride, size_t down_q_bytes,
        const uint32_t* __restrict__ inter_q,     // [max_pairs, 64]
        const uint32_t* __restrict__ inter_sf,    // [max_pairs, 8]
        const float*    __restrict__ inter_s,     // [max_pairs]
        float*          __restrict__ part_out,    // [M * K_experts * 2048]
        int K_experts,
        const uint4*    __restrict__ sh_dn_wq,    // optional MX W4A8 [128, 8, 32]
        const uint16_t* __restrict__ sh_dn_wsf,   // optional MX W4A8 [128, 8, 16]
        const uint32_t* __restrict__ sh_inter_q,  // optional [M_pad, 128]
        const uint8_t*  __restrict__ sh_inter_sf, // optional [M_pad, 16]
        float*          __restrict__ sh_out,      // optional [M, 2048]
        const int32_t*  __restrict__ d_M_actual,
        int M_max) {
    constexpr int KT = 8; // 512 / 64
    constexpr int TILES_X = 32 / RT; // 32 (RT=1) or 16 (RT=2)
    NV_PDL_WAIT();
    int n_routed  = d_n_groups ? (*d_n_groups) : max_groups;
    int M_act     = (sh_dn_wq != nullptr) ? (d_M_actual ? min(M_max, max(0, *d_M_actual)) : M_max) : 0;
    int sh_chunks = (M_act + 7) >> 3;
    int tot_tiles = (sh_chunks + n_routed) * TILES_X;
    if (blockIdx.x >= tot_tiles) return;

    int warp  = threadIdx.y; // 0..3
    int lane  = threadIdx.x;
    int tid   = warp * 32 + lane;
    int group = lane >> 2;
    int tid4  = lane & 3;
    int n0    = tid4 * 2;

    __shared__ ExpertGroupTask s_grp;
    __shared__ union {
        struct {
            uint32_t xq[KT][8][8]; // 2 KB
            uint32_t xsf[KT][8];   // 256 B
            float    wsc[8];
        } nv;
        struct {
            uint32_t xq[16][8][8]; // 4 KB
            uint8_t  xsf[16][8];   // 128 B
        } mx;
    } sm_in;

    for (int tile_idx = blockIdx.x; tile_idx < tot_tiles; tile_idx += gridDim.x) {
        int grp_idx  = tile_idx / TILES_X;
        int blk_x    = tile_idx - grp_idx * TILES_X;
        int base_m16 = (blk_x * 4 + warp) * RT;

        if (grp_idx < sh_chunks) {
            int t_base = grp_idx * 8;
            int n_toks = min(8, M_act - t_base);
            for (int i = tid; i < n_toks * 128; i += 128) {
                int t = i >> 7, k4 = i & 127;
                sm_in.mx.xq[k4 >> 3][t][k4 & 7] = __ldg(sh_inter_q + (size_t)(t_base + t) * 128 + k4);
            }
            if (tid < 128) {
                int t = tid >> 4, k32 = tid & 15;
                sm_in.mx.xsf[k32][t] = (t < n_toks) ? __ldg(sh_inter_sf + (size_t)(t_base + t) * 16 + k32) : 0u;
            }
            __syncthreads();

            #pragma unroll
            for (int rt = 0; rt < RT; ++rt) {
                int m16 = base_m16 + rt;
                const uint4*    wq = sh_dn_wq  + (size_t)m16 * 8 * 32 + lane;
                const uint16_t* ws = sh_dn_wsf + (size_t)m16 * 8 * 16 + group * 2 + (tid4 & 1);
                float acc[4] = {0,0,0,0};
                #pragma unroll
                for (int k64 = 0; k64 < 8; ++k64) {
                    uint4 w4 = __ldg(wq + k64 * 32);
                    uint32_t sfa2 = (tid4 < 2) ? (uint32_t)__ldg(ws + k64 * 16) : 0u;
                    uint32_t a0[4] = { (w4.x & 0x0F0F0F0Fu) << 2, (w4.y & 0x0F0F0F0Fu) << 2,
                                       (w4.z & 0x0F0F0F0Fu) << 2, (w4.w & 0x0F0F0F0Fu) << 2 };
                    uint32_t b0[2] = { sm_in.mx.xq[k64*2][group][tid4], sm_in.mx.xq[k64*2][group][4 + tid4] };
                    uint32_t sfb0  = (tid4 == 0) ? (uint32_t)sm_in.mx.xsf[k64*2][group] : 0u;
                    nv_mma_w4a8_m16n8k32(acc, a0, b0, acc, sfa2 & 0xFFu, sfb0);
                    uint32_t a1[4] = { (w4.x & 0xF0F0F0F0u) >> 2, (w4.y & 0xF0F0F0F0u) >> 2,
                                       (w4.z & 0xF0F0F0F0u) >> 2, (w4.w & 0xF0F0F0F0u) >> 2 };
                    uint32_t b1[2] = { sm_in.mx.xq[k64*2+1][group][tid4], sm_in.mx.xq[k64*2+1][group][4 + tid4] };
                    uint32_t sfb1  = (tid4 == 0) ? (uint32_t)sm_in.mx.xsf[k64*2+1][group] : 0u;
                    nv_mma_w4a8_m16n8k32(acc, a1, b1, acc, sfa2 >> 8, sfb1);
                }
                int r0 = m16 * 16 + group, r1 = r0 + 8;
                if (n0 + 0 < n_toks) {
                    sh_out[(size_t)(t_base + n0 + 0) * 2048 + r0] = acc[0];
                    sh_out[(size_t)(t_base + n0 + 0) * 2048 + r1] = acc[2];
                }
                if (n0 + 1 < n_toks) {
                    sh_out[(size_t)(t_base + n0 + 1) * 2048 + r0] = acc[1];
                    sh_out[(size_t)(t_base + n0 + 1) * 2048 + r1] = acc[3];
                }
            }
            __syncthreads();
            continue;
        }

        int g = grp_idx - sh_chunks;
        {
            const uint32_t* sp = reinterpret_cast<const uint32_t*>(groups + g);
            uint32_t*       dp = reinterpret_cast<uint32_t*>(&s_grp);
            if (tid < (int)(sizeof(ExpertGroupTask) / 4)) dp[tid] = __ldg(sp + tid);
        }
        __syncthreads();

        int n_toks = s_grp.n_toks;
        int exp_id = s_grp.exp_id;
        int ibase  = s_grp.inter_base;
        float sw   = __ldg(d_down_scales + exp_id);

        for (int i = tid; i < n_toks * 64; i += 128) {
            int t = i >> 6, k8 = i & 63;
            sm_in.nv.xq[k8 >> 3][t][k8 & 7] = __ldg(inter_q + (size_t)(ibase + t) * 64 + k8);
        }
        if (tid < 64) {
            int t = tid >> 3, kt = tid & 7;
            sm_in.nv.xsf[kt][t] = (t < n_toks) ? __ldg(inter_sf + (size_t)(ibase + t) * 8 + kt) : 0u;
        }
        if (tid < 8) sm_in.nv.wsc[tid] = (tid < n_toks) ? (sw * __ldg(inter_s + ibase + tid) * s_grp.weight[tid]) : 0.0f;
        __syncthreads();

        const uint8_t*  ep   = down_base + (size_t)exp_id * down_stride;
        const uint32_t* W_sf = reinterpret_cast<const uint32_t*>(ep + down_q_bytes);

        float w0 = sm_in.nv.wsc[n0 + 0], w1 = sm_in.nv.wsc[n0 + 1];
        size_t out_row0 = (n0 + 0 < n_toks) ? ((size_t)s_grp.tok_idx[n0 + 0] * K_experts + s_grp.slot_k[n0 + 0]) * 2048 : 0;
        size_t out_row1 = (n0 + 1 < n_toks) ? ((size_t)s_grp.tok_idx[n0 + 1] * K_experts + s_grp.slot_k[n0 + 1]) * 2048 : 0;

        #pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
            int m16 = base_m16 + rt;
            const uint32_t* wsf_row = W_sf + (size_t)m16 * KT * 16 + group * 2 + (tid4 & 1);
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (W_BITS == 2) {
                const uint2* W_q2    = reinterpret_cast<const uint2*>(ep);
                const uint2* wq2_row = W_q2 + (size_t)m16 * KT * 32 + lane;
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
                    uint2 w2 = __ldg(wq2_row + kt * 32);
                    uint32_t sfa = (tid4 < 2) ? nv_ldg_cs_u32(wsf_row + kt * 16) : 0u;
                    uint32_t b[2] = { sm_in.nv.xq[kt][group][tid4], sm_in.nv.xq[kt][group][4 + tid4] };
                    uint32_t sfb  = (tid4 == 0) ? sm_in.nv.xsf[kt][group] : 0u;
                    uint32_t a[4] = {
                        nv2_expand8_e2m1(w2.x), nv2_expand8_e2m1(w2.y),
                        nv2_expand8_e2m1(w2.x >> 2), nv2_expand8_e2m1(w2.y >> 2)
                    };
                    mma_nvfp4_m16n8k64(acc, a, b, acc, sfa, sfb);
                }
            } else if constexpr (W_BITS == 3) {
                const uint32_t* W_q3    = reinterpret_cast<const uint32_t*>(ep);
                const uint32_t* wq3_row = W_q3 + (size_t)m16 * KT * 96 + lane;
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
                    uint32_t w0 = __ldg(wq3_row + kt * 96 + 0);
                    uint32_t w1 = __ldg(wq3_row + kt * 96 + 32);
                    uint32_t w2 = __ldg(wq3_row + kt * 96 + 64);
                    uint32_t sfa = (tid4 < 2) ? nv_ldg_cs_u32(wsf_row + kt * 16) : 0u;
                    uint32_t b[2] = { sm_in.nv.xq[kt][group][tid4], sm_in.nv.xq[kt][group][4 + tid4] };
                    uint32_t sfb  = (tid4 == 0) ? sm_in.nv.xsf[kt][group] : 0u;
                    uint32_t a[4];
                    nv3_unpack_a4(w0, w1, w2, a);
                    mma_nvfp4_m16n8k64(acc, a, b, acc, sfa, sfb);
                }
            } else {
                const uint4* W_q    = reinterpret_cast<const uint4*>(ep);
                const uint4* wq_row = W_q + (size_t)m16 * KT * 32 + lane;
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) {
                    uint4 a4 = nv_ldg_cs_u4(wq_row + kt * 32);
                    uint32_t sfa = (tid4 < 2) ? nv_ldg_cs_u32(wsf_row + kt * 16) : 0u;
                    uint32_t b[2] = { sm_in.nv.xq[kt][group][tid4], sm_in.nv.xq[kt][group][4 + tid4] };
                    uint32_t sfb  = (tid4 == 0) ? sm_in.nv.xsf[kt][group] : 0u;
                    uint32_t a[4] = { a4.x, a4.y, a4.z, a4.w };
                    mma_nvfp4_m16n8k64(acc, a, b, acc, sfa, sfb);
                }
            }
            int r0 = m16 * 16 + group;
            int r1 = r0 + 8;
            if (n0 + 0 < n_toks) {
                part_out[out_row0 + r0] = acc[0] * w0;
                part_out[out_row0 + r1] = acc[2] * w0;
            }
            if (n0 + 1 < n_toks) {
                part_out[out_row1 + r0] = acc[1] * w1;
                part_out[out_row1 + r1] = acc[3] * w1;
            }
        }
        __syncthreads();
    }
    NV_PDL_TRIGGER();
}

__global__ void nvfp4_quantize_moe_inter_f32_kernel(
        const float* __restrict__ inter_f32,
        uint32_t* __restrict__ inter_q,
        uint8_t*  __restrict__ inter_sf,
        float*    __restrict__ inter_s,
        int M_pairs) {
    int p   = blockIdx.x;
    int m16 = threadIdx.x; // 0..31 (32 threads = all 512 elements!)
    if (p >= M_pairs) return;
    NV_PDL_WAIT();
    const float* sp = inter_f32 + (size_t)p * 512 + m16 * 16;
    float v[16];
    float lmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { float x = __ldg(sp + i); v[i] = x; lmax = fmaxf(lmax, fabsf(x)); }
    float amax = nv_warp_reduce_max(lmax);
    float S = fmaxf(amax / (6.0f * 448.0f), 1e-12f);
    if (m16 == 0) inter_s[p] = S;
    uint32_t q0, q1; uint8_t sfb;
    quant16_to_nvfp4(v, S, q0, q1, sfb);
    inter_q[(size_t)p * 64 + m16 * 2 + 0] = q0;
    inter_q[(size_t)p * 64 + m16 * 2 + 1] = q1;
    inter_sf[(size_t)p * 32 + m16] = sfb;
    NV_PDL_TRIGGER();
}

// =========================================================================
// 9. Fused 510-CTA NVFP4 LMHead + Argmax & LMHead + Top-16 (~165 us, ZERO logits write!)
// =========================================================================
__device__ static float   g_nvlm_v[8 * 512];
__device__ static int32_t g_nvlm_i[8 * 512];

__global__ void __launch_bounds__(128, 4) nvfp4_lmhead_argmax_s1_kernel(
        const uint4*    __restrict__ W_q,
        const uint32_t* __restrict__ W_sf,
        float                        W_scale,
        const uint32_t* __restrict__ X_q,
        const uint32_t* __restrict__ X_sf,
        const float*    __restrict__ X_s,
        const int32_t*  __restrict__ d_M_actual,
        int M_in, int N) {
    constexpr int KT = 32; // 2048 / 64
    int warp  = threadIdx.y; // 0..3
    int lane  = threadIdx.x;
    int tid   = warp * 32 + lane;
    int group = lane >> 2;
    int tid4  = lane & 3;
    int n0    = tid4 * 2;
    int M     = d_M_actual ? min(M_in, max(0, *d_M_actual)) : M_in;

    __shared__ uint32_t sm_xq[KT][8][8]; // 8 KB
    __shared__ uint32_t sm_xsf[KT][8];   // 1 KB
    __shared__ float    sm_xs[8];

    NV_PDL_WAIT();
    if (M <= 0) return;

    for (int i = tid; i < 8 * 256; i += 128) {
        int tok = i >> 8, k8 = i & 255;
        sm_xq[k8 >> 3][tok][k8 & 7] = (tok < M) ? __ldg(X_q + i) : 0u;
    }
    for (int i = tid; i < 8 * KT; i += 128) {
        int tok = i >> 5, kt = i & 31;
        sm_xsf[kt][tok] = (tok < M) ? __ldg(X_sf + i) : 0u;
    }
    if (tid < 8) sm_xs[tid] = (tid < M) ? (__ldg(X_s + tid) * W_scale) : 0.0f;
    __syncthreads();

    float sc0 = sm_xs[n0 + 0], sc1 = sm_xs[n0 + 1];
    float bv0 = -FLT_MAX, bv1 = -FLT_MAX;
    int   bi0 = 0,        bi1 = 0;

    int n_m16 = (N + 15) >> 4;
    int stride = gridDim.x * 4;
    for (int m16 = blockIdx.x * 4 + warp; m16 < n_m16; m16 += stride) {
        const uint4*    wq_row  = W_q  + (size_t)m16 * KT * 32 + lane;
        const uint32_t* wsf_row = W_sf + (size_t)m16 * KT * 16 + group * 2 + (tid4 & 1);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 4
        for (int kt = 0; kt < KT; ++kt) {
            uint4 a4 = nv_ldg_cs_u4(wq_row + kt * 32);
            uint32_t sfa = (tid4 < 2) ? nv_ldg_cs_u32(wsf_row + kt * 16) : 0u;
            uint32_t b[2] = { sm_xq[kt][group][tid4], sm_xq[kt][group][4 + tid4] };
            uint32_t sfb  = (tid4 == 0) ? sm_xsf[kt][group] : 0u;
            uint32_t a[4] = { a4.x, a4.y, a4.z, a4.w };
            mma_nvfp4_m16n8k64(acc, a, b, acc, sfa, sfb);
        }
        int r0 = m16 * 16 + group;
        int r1 = r0 + 8;
        if (r0 < N) {
            float v0 = acc[0] * sc0, v1 = acc[1] * sc1;
            if (v0 > bv0 || (v0 == bv0 && r0 < bi0)) { bv0 = v0; bi0 = r0; }
            if (v1 > bv1 || (v1 == bv1 && r0 < bi1)) { bv1 = v1; bi1 = r0; }
        }
        if (r1 < N) {
            float v2 = acc[2] * sc0, v3 = acc[3] * sc1;
            if (v2 > bv0 || (v2 == bv0 && r1 < bi0)) { bv0 = v2; bi0 = r1; }
            if (v3 > bv1 || (v3 == bv1 && r1 < bi1)) { bv1 = v3; bi1 = r1; }
        }
    }

    // Reduce across group=0..7 (lanes with same tid4 -> shfl_xor 16, 8, 4!)
    #pragma unroll
    for (int off = 16; off >= 4; off >>= 1) {
        float ov0 = __shfl_xor_sync(0xFFFFFFFFu, bv0, off);
        int   oi0 = __shfl_xor_sync(0xFFFFFFFFu, bi0, off);
        if (ov0 > bv0 || (ov0 == bv0 && oi0 < bi0)) { bv0 = ov0; bi0 = oi0; }
        float ov1 = __shfl_xor_sync(0xFFFFFFFFu, bv1, off);
        int   oi1 = __shfl_xor_sync(0xFFFFFFFFu, bi1, off);
        if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv1 = ov1; bi1 = oi1; }
    }

    __shared__ float   s_bv[4][8];
    __shared__ int32_t s_bi[4][8];
    if (group == 0) {
        s_bv[warp][n0 + 0] = bv0; s_bi[warp][n0 + 0] = bi0;
        s_bv[warp][n0 + 1] = bv1; s_bi[warp][n0 + 1] = bi1;
    }
    __syncthreads();
    if (tid < M) {
        float mv = s_bv[0][tid]; int mi = s_bi[0][tid];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            float wv = s_bv[w][tid]; int wi = s_bi[w][tid];
            if (wv > mv || (wv == mv && wi < mi)) { mv = wv; mi = wi; }
        }
        g_nvlm_v[tid * 512 + blockIdx.x] = mv;
        g_nvlm_i[tid * 512 + blockIdx.x] = mi;
    }
    NV_PDL_TRIGGER();
}

__global__ void nvfp4_lmhead_argmax_s2_kernel(int32_t* __restrict__ out_ids, int M, int n_blocks) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    NV_PDL_WAIT();
    float bv = -FLT_MAX; int bi = 0;
    for (int i = tid; i < n_blocks; i += 256) {
        float v = g_nvlm_v[m * 512 + i];
        int   id = g_nvlm_i[m * 512 + i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8]; __shared__ int si[8];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 8) ? sv[lane] : -FLT_MAX;
        bi = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) out_ids[m] = bi;
    }
}

// Fused 510-CTA NVFP4 LMHead + Top-16 for DFlash2 (per-thread top-2 tracking -> warp merge -> CTA top-16!)
// Wait: each of 8 groups holds 2 rows/iter -> maintaining top-4 per thread per token (or CTA shared top-16 merge)
// Even cleaner: maintain per-warp shared top-16? No, 100% EXACT top-16 using a threshold-filtered queue!
// In 1 CTA (~487 rows/CTA), tracking top-16 per token per CTA via fast threshold filter:
// Keep running min-of-top-16 `thresh[t]` in registers; only candidates > thresh[t] push into CTA queue!
__global__ void __launch_bounds__(128, 3) nvfp4_lmhead_topk16_s1_kernel(
        const uint4*    __restrict__ W_q,
        const uint32_t* __restrict__ W_sf,
        float                        W_scale,
        const uint32_t* __restrict__ X_q,
        const uint32_t* __restrict__ X_sf,
        const float*    __restrict__ X_s,
        float*          __restrict__ part_vals,
        int32_t*        __restrict__ part_ids,
        int M, int N) {
    constexpr int KT = 32;
    int warp  = threadIdx.y;
    int lane  = threadIdx.x;
    int tid   = warp * 32 + lane;
    int group = lane >> 2;
    int tid4  = lane & 3;
    int n0    = tid4 * 2;

    __shared__ uint32_t sm_xq[KT][8][8];  // 8 KB
    __shared__ uint32_t sm_xsf[KT][8];    // 1 KB
    __shared__ float    sm_xs[8];
    __shared__ float    s_scores[8][512]; // 16 KB (25 KB total SMEM, ZERO atomics/barriers in MMA loop!)

    NV_PDL_WAIT();
    for (int i = tid; i < 8 * 256; i += 128) {
        int tok = i >> 8, k8 = i & 255;
        sm_xq[k8 >> 3][tok][k8 & 7] = (tok < M) ? __ldg(X_q + i) : 0u;
    }
    for (int i = tid; i < 8 * KT; i += 128) {
        int tok = i >> 5, kt = i & 31;
        sm_xsf[kt][tok] = (tok < M) ? __ldg(X_sf + i) : 0u;
    }
    if (tid < 8) sm_xs[tid] = (tid < M) ? (__ldg(X_s + tid) * W_scale) : 0.0f;
    for (int i = tid; i < M * 512; i += 128) {
        s_scores[i >> 9][i & 511] = -FLT_MAX;
    }
    __syncthreads();

    float sc0 = sm_xs[n0 + 0], sc1 = sm_xs[n0 + 1];
    int n_m16 = (N + 15) >> 4;
    int stride = gridDim.x * 4;

    for (int iter = 0, base_m16 = blockIdx.x * 4; base_m16 < n_m16 && iter < 8; base_m16 += stride, ++iter) {
        int m16 = base_m16 + warp;
        if (m16 < n_m16) {
            const uint4*    wq_row  = W_q  + (size_t)m16 * KT * 32 + lane;
            const uint32_t* wsf_row = W_sf + (size_t)m16 * KT * 16 + group * 2 + (tid4 & 1);
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll 4
            for (int kt = 0; kt < KT; ++kt) {
                uint4 a4 = nv_ldg_cs_u4(wq_row + kt * 32);
                uint32_t sfa = (tid4 < 2) ? nv_ldg_cs_u32(wsf_row + kt * 16) : 0u;
                uint32_t b[2] = { sm_xq[kt][group][tid4], sm_xq[kt][group][4 + tid4] };
                uint32_t sfb  = (tid4 == 0) ? sm_xsf[kt][group] : 0u;
                uint32_t a[4] = { a4.x, a4.y, a4.z, a4.w };
                mma_nvfp4_m16n8k64(acc, a, b, acc, sfa, sfb);
            }
            int r0 = m16 * 16 + group, r1 = r0 + 8;
            int slot0 = iter * 64 + warp * 16 + group;
            int slot1 = slot0 + 8;
            if (r0 < N) {
                if (n0 + 0 < M) s_scores[n0 + 0][slot0] = acc[0] * sc0;
                if (n0 + 1 < M) s_scores[n0 + 1][slot0] = acc[1] * sc1;
            }
            if (r1 < N) {
                if (n0 + 0 < M) s_scores[n0 + 0][slot1] = acc[2] * sc0;
                if (n0 + 1 < M) s_scores[n0 + 1][slot1] = acc[3] * sc1;
            }
        }
    }
    __syncthreads();

    for (int t = warp; t < M; t += 4) {
        float lv[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) lv[j] = s_scores[t][j * 32 + lane];
        size_t out_base = ((size_t)t * gridDim.x + blockIdx.x) * 16;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float bv = -FLT_MAX;
            int   bs = 512;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                int sl = j * 32 + lane;
                if (lv[j] > bv || (lv[j] == bv && sl < bs)) { bv = lv[j]; bs = sl; }
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                int   os = __shfl_xor_sync(0xFFFFFFFFu, bs, o);
                if (ov > bv || (ov == bv && os < bs)) { bv = ov; bs = os; }
            }
            if (lane == 0) {
                int it_w = bs >> 6, wp_w = (bs >> 4) & 3, rr_w = bs & 15;
                int row_id = (bs < 512) ? ((blockIdx.x * 4 + it_w * stride + wp_w) * 16 + rr_w) : 0;
                part_vals[out_base + k] = bv;
                part_ids[out_base + k]  = row_id;
            }
            if ((bs & 31) == lane && bs < 512) lv[bs >> 5] = -FLT_MAX;
        }
    }
    NV_PDL_TRIGGER();
}

__global__ void nvfp4_lmhead_topk16_s2_kernel(
        const float* __restrict__ part_vals, const int32_t* __restrict__ part_ids,
        float* __restrict__ out_vals, int32_t* __restrict__ out_ids,
        int M, int n_blocks, int top_k) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int tot = n_blocks * 16; // 510 * 16 = 8160 <= 32 * 256!
    const float*   pv = part_vals + (size_t)m * tot;
    const int32_t* pi = part_ids  + (size_t)m * tot;

    // 1-pass register load (<=32 items/thread) -> 16 fast register reductions (~3 us vs 167 us!)
    float   lv[32];
    int32_t li[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        int idx = tid + j * 256;
        if (idx < tot) { lv[j] = __ldg(pv + idx); li[j] = __ldg(pi + idx); }
        else           { lv[j] = -FLT_MAX;        li[j] = 0; }
    }

    __shared__ float   s_bv[8];
    __shared__ int32_t s_bi[8];
    __shared__ int32_t s_bp[8];
    __shared__ int32_t s_win_pos;

    for (int k = 0; k < top_k; ++k) {
        float bv = -FLT_MAX; int bi = 0; int bpos = -1;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            float v = lv[j]; int id = li[j];
            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; bpos = tid + j * 256; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            int   op = __shfl_xor_sync(0xFFFFFFFFu, bpos, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bpos = op; }
        }
        if (lane == 0) { s_bv[warp] = bv; s_bi[warp] = bi; s_bp[warp] = bpos; }
        __syncthreads();
        if (warp == 0) {
            bv   = (lane < 8) ? s_bv[lane] : -FLT_MAX;
            bi   = (lane < 8) ? s_bi[lane] : 0;
            bpos = (lane < 8) ? s_bp[lane] : -1;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
                int   op = __shfl_xor_sync(0xFFFFFFFFu, bpos, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bpos = op; }
            }
            if (lane == 0) {
                out_vals[(size_t)m * top_k + k] = bv;
                out_ids[(size_t)m * top_k + k]  = bi;
                s_win_pos = bpos;
            }
        }
        __syncthreads();
        int wp = s_win_pos;
        if (wp >= 0 && (wp & 255) == tid) {
            lv[wp >> 8] = -FLT_MAX;
        }
    }
}

// =========================================================================
// 10. qheat-gpu FP16 MoE Router (1.05 MB vs 2.09 MB FP32 -> 2x less traffic!)
// Includes grn-gpu LPT multi-token-first bucket sort + exp_id population!
// =========================================================================
__device__ static unsigned int g_router_f16_ctr = 0u;

template <int TILE_M>
__global__ void __launch_bounds__(256, 4) moe_router_f16_topk_build_groups_kernel(
        const half*  __restrict__ W,          // [256, 2048] FP16 (1.05 MB!)
        const float* __restrict__ W_shexp,    // optional [2048] F32 (CTA 256!)
        const float* __restrict__ X,          // [M, 2048] F32
        float*       __restrict__ logits,     // [M, 256]
        float*       __restrict__ sh_scalar,  // optional [M]
        const uint8_t* __restrict__ gate_base,
        const uint8_t* __restrict__ up_base,
        const uint8_t* __restrict__ down_base,
        size_t gate_exp_bytes, size_t up_exp_bytes, size_t down_exp_bytes,
        GGMLType gate_type, GGMLType up_type, GGMLType down_type,
        ExpertGroupTask* __restrict__ groups_out,
        int32_t*         __restrict__ n_groups_out,
        int K_top) {
    int row  = blockIdx.x; // 0..255 router, 256 = shexp_scalar
    int tid  = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    NV_PDL_WAIT();
    float wv[8];
    if (row < 256) {
        // Single 16B LDG.128 reads 8 FP16 weights!
        uint4 h8 = __ldg(reinterpret_cast<const uint4*>(W + (size_t)row * 2048) + tid);
        half2 h0, h1, h2, h3;
        memcpy(&h0, &h8.x, 4); memcpy(&h1, &h8.y, 4);
        memcpy(&h2, &h8.z, 4); memcpy(&h3, &h8.w, 4);
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
        wv[0]=f0.x; wv[1]=f0.y; wv[2]=f1.x; wv[3]=f1.y;
        wv[4]=f2.x; wv[5]=f2.y; wv[6]=f3.x; wv[7]=f3.y;
    } else {
        float4 a = __ldg(reinterpret_cast<const float4*>(W_shexp) + tid * 2 + 0);
        float4 b = __ldg(reinterpret_cast<const float4*>(W_shexp) + tid * 2 + 1);
        wv[0]=a.x; wv[1]=a.y; wv[2]=a.z; wv[3]=a.w;
        wv[4]=b.x; wv[5]=b.y; wv[6]=b.z; wv[7]=b.w;
    }

    float acc[TILE_M];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        const float4* xp = reinterpret_cast<const float4*>(X + (size_t)m * 2048) + tid * 2;
        float4 a = __ldg(xp + 0), b = __ldg(xp + 1);
        acc[m] = (wv[0]*a.x + wv[1]*a.y) + (wv[2]*a.z + wv[3]*a.w)
               + (wv[4]*b.x + wv[5]*b.y) + (wv[6]*b.z + wv[7]*b.w);
    }

    __shared__ float s_red[8][TILE_M];
    __shared__ int   s_is_last;

    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        float v = nv_warp_reduce_sum(acc[m]);
        if (lane == 0) s_red[warp][m] = v;
    }
    __syncthreads();

    if (warp == 0 && lane < TILE_M) {
        float sum = (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane])
                  + (s_red[4][lane] + s_red[5][lane]) + (s_red[6][lane] + s_red[7][lane]);
        if (row < 256) logits[(size_t)lane * 256 + row] = sum;
        else           sh_scalar[lane] = sum;
    }
    if (row == 256) return;

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        unsigned int done = atomicAdd(&g_router_f16_ctr, 1u) + 1u;
        s_is_last = (done == 256u) ? 1 : 0;
        if (done == 256u) g_router_f16_ctr = 0u;
    }
    __syncthreads();
    if (!s_is_last) return;

    __shared__ int32_t s_ids[8][8];
    __shared__ float   s_w[8][8];
    if (warp < TILE_M) {
        const float* rptr = logits + (size_t)warp * 256;
        float v[8]; float lmax = -FLT_MAX;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float x = nv_ld_cg_f32(rptr + lane + j * 32);
            v[j] = x; lmax = fmaxf(lmax, x);
        }
        lmax = nv_warp_reduce_max(lmax);
        float lsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) { v[j] = expf(v[j] - lmax); lsum += v[j]; }
        lsum = nv_warp_reduce_sum(lsum);
        float inv_s = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] *= inv_s;

        float sel_w[8]; int sel_id[8]; float wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < K_top) {
                float bv = -1.0f; int bi = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (v[j] > bv) { bv = v[j]; bi = lane + j * 32; }
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                    int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                sel_w[k] = bv; sel_id[k] = bi; wsum += bv;
                #pragma unroll
                for (int j = 0; j < 8; ++j) if (lane + j * 32 == bi) v[j] = -FLT_MAX;
            }
        }
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        if (lane == 0) {
            for (int k = 0; k < K_top; ++k) { s_ids[warp][k] = sel_id[k]; s_w[warp][k] = sel_w[k] * inv_w; }
        }
    }
    __syncthreads();

    // grn-gpu LPT multi-token-first bitmask bucket sort (0 atomics, deterministic!)
    int e = tid;
    int my_nt = 0;
    int32_t my_tok[8]; float my_wt[8]; uint8_t my_sk[8];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < K_top && s_ids[m][k] == e) {
                my_tok[my_nt] = m; my_wt[my_nt] = s_w[m][k]; my_sk[my_nt] = (uint8_t)k;
                ++my_nt;
            }
        }
    }
    uint32_t active_hi = __ballot_sync(0xFFFFFFFFu, my_nt >= 2);
    uint32_t active_lo = __ballot_sync(0xFFFFFFFFu, my_nt == 1);
    int w_hi = __popc(active_hi), w_lo = __popc(active_lo);
    int r_hi = __popc(active_hi & ((1u << lane) - 1u));
    int r_lo = __popc(active_lo & ((1u << lane) - 1u));
    int w_nt = nv_warp_reduce_sum((float)my_nt);

    __shared__ int s_whi[8], s_wlo[8], s_wnt[8];
    if (lane == 0) { s_whi[warp] = w_hi; s_wlo[warp] = w_lo; s_wnt[warp] = w_nt; }
    __syncthreads();

    int off_hi = 0, off_lo = 0, tot_hi = 0, tot_lo = 0, off_nt = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warp) { off_hi += s_whi[w]; off_lo += s_wlo[w]; off_nt += s_wnt[w]; }
        tot_hi += s_whi[w]; tot_lo += s_wlo[w];
    }
    int tot_g = tot_hi + tot_lo;
    // Compute exclusive scan of my_nt within warp for inter_base (valid for all active experts!)
    int nt_scan = my_nt;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int up = __shfl_up_sync(0xFFFFFFFFu, nt_scan, d);
        if (lane >= d) nt_scan += up;
    }
    int ibase = off_nt + nt_scan - my_nt;

    if (tid == 0) *n_groups_out = tot_g;
    if (my_nt > 0) {
        int gidx = (my_nt >= 2) ? (off_hi + r_hi) : (tot_hi + off_lo + r_lo);
        ExpertGroupTask t{};
        t.gate_ptr   = gate_base + (size_t)e * gate_exp_bytes;
        t.up_ptr     = up_base   + (size_t)e * up_exp_bytes;
        t.down_ptr   = down_base + (size_t)e * down_exp_bytes;
        t.gate_type  = gate_type;
        t.up_type    = up_type;
        t.down_type  = down_type;
        t.n_toks     = my_nt;
        t.inter_base = ibase;
        t.exp_id     = e;
        for (int i = 0; i < my_nt; ++i) {
            t.tok_idx[i] = my_tok[i];
            t.weight[i]  = my_wt[i];
            t.slot_k[i]  = my_sk[i];
        }
        groups_out[gidx] = t;
    }
    NV_PDL_TRIGGER();
}

} // namespace

namespace q4k {

bool nvfp4_runtime_supported() {
#if defined(Q4K_ENABLE_NVFP4_PTX)
    static const bool ok = []() {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return false;
        return p.major >= 12;
    }();
    return ok;
#else
    return false;
#endif
}

size_t nvfp4_matrix_bytes(int N, int K, size_t* out_q_bytes) {
    size_t N_pad = (size_t)((N + 15) / 16) * 16;
    size_t q_b   = (N_pad * (size_t)K) / 2;
    size_t sf_b  = (N_pad * (size_t)K) / 16;
    if (out_q_bytes) *out_q_bytes = q_b;
    return q_b + sf_b;
}

size_t nv3_matrix_bytes(int N, int K, size_t* out_q_bytes) {
    size_t N_pad = (size_t)((N + 15) / 16) * 16;
    size_t q_b   = (N_pad * (size_t)K * 3) / 8;
    size_t sf_b  = (N_pad * (size_t)K) / 16;
    if (out_q_bytes) *out_q_bytes = q_b;
    return q_b + sf_b;
}

size_t nv2_matrix_bytes(int N, int K, size_t* out_q_bytes) {
    size_t N_pad = (size_t)((N + 15) / 16) * 16;
    size_t q_b   = (N_pad * (size_t)K) / 4;
    size_t sf_b  = (N_pad * (size_t)K) / 16;
    if (out_q_bytes) *out_q_bytes = q_b;
    return q_b + sf_b;
}

static float pack_nv3_impl(const float* src0, const float* src1, int N, int K, int mode,
                           void* dst_buf, float* d_scale_out, cudaStream_t stream) {
    static uint32_t* s_amax = nullptr;
    static float*    s_sc   = nullptr;
    if (!s_amax) {
        CUDA_CHECK(cudaMalloc(&s_amax, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&s_sc,   sizeof(float)));
    }
    CUDA_CHECK(cudaMemsetAsync(s_amax, 0, sizeof(uint32_t), stream));
    int64_t ne = (int64_t)N * K;
    int blocks = (int)std::min<int64_t>(1024, (ne + 255) / 256);
    reduce_amax_f32_kernel<<<blocks, 256, 0, stream>>>(src0, ne, s_amax);
    if (mode == 2 && src1) {
        reduce_amax_f32_kernel<<<blocks, 256, 0, stream>>>(src1, ne, s_amax);
    }
    float* sc_dst = d_scale_out ? d_scale_out : s_sc;
    finalize_global_scale_kernel<<<1, 1, 0, stream>>>(s_amax, sc_dst);

    int out_rows = (mode == 2) ? (2 * N) : N;
    int n_m16    = (out_rows + 15) / 16;
    int KT       = K / 64;
    size_t q_bytes = 0;
    nv3_matrix_bytes(out_rows, K, &q_bytes);
    uint32_t* wq  = reinterpret_cast<uint32_t*>(dst_buf);
    uint32_t* wsf = reinterpret_cast<uint32_t*>((uint8_t*)dst_buf + q_bytes);
    nv3_pack_mma_kernel<<<dim3(KT, n_m16), 32, 0, stream>>>(
        src0, src1, N, K, mode, sc_dst, wq, wsf);

    if (!d_scale_out) {
        float h_sc = 1.0f;
        CUDA_CHECK(cudaMemcpyAsync(&h_sc, sc_dst, sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return h_sc;
    }
    return 0.0f;
}

float nv3_pack_from_f32(const float* d_f32, int N, int K, void* dst_buf, float* d_scale_out, cudaStream_t stream) {
    return pack_nv3_impl(d_f32, nullptr, N, K, 0, dst_buf, d_scale_out, stream);
}

float nv3_pack_gate_up_paired(const float* d_gate_f32, const float* d_up_f32, int inter, int K,
                              void* dst_buf, float* d_scale_out, cudaStream_t stream) {
    return pack_nv3_impl(d_gate_f32, d_up_f32, inter, K, 2, dst_buf, d_scale_out, stream);
}

static float pack_nv2_impl(const float* src0, const float* src1, int N, int K, int mode,
                           void* dst_buf, float* d_scale_out, cudaStream_t stream) {
    static uint32_t* s_amax = nullptr;
    static float*    s_sc   = nullptr;
    if (!s_amax) {
        CUDA_CHECK(cudaMalloc(&s_amax, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&s_sc,   sizeof(float)));
    }
    CUDA_CHECK(cudaMemsetAsync(s_amax, 0, sizeof(uint32_t), stream));
    int64_t ne = (int64_t)N * K;
    int blocks = (int)std::min<int64_t>(1024, (ne + 255) / 256);
    reduce_amax_f32_kernel<<<blocks, 256, 0, stream>>>(src0, ne, s_amax);
    if (mode == 2 && src1) {
        reduce_amax_f32_kernel<<<blocks, 256, 0, stream>>>(src1, ne, s_amax);
    }
    float* sc_dst = d_scale_out ? d_scale_out : s_sc;
    finalize_nv2_global_scale_kernel<<<1, 1, 0, stream>>>(s_amax, sc_dst);

    int out_rows = (mode == 2) ? (2 * N) : N;
    int n_m16    = (out_rows + 15) / 16;
    int KT       = K / 64;
    size_t q_bytes = 0;
    nv2_matrix_bytes(out_rows, K, &q_bytes);
    uint2*    wq  = reinterpret_cast<uint2*>(dst_buf);
    uint32_t* wsf = reinterpret_cast<uint32_t*>((uint8_t*)dst_buf + q_bytes);
    nv2_pack_mma_kernel<<<dim3(KT, n_m16), 32, 0, stream>>>(
        src0, src1, N, K, mode, sc_dst, wq, wsf);

    if (!d_scale_out) {
        float h_sc = 1.0f;
        CUDA_CHECK(cudaMemcpyAsync(&h_sc, sc_dst, sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return h_sc;
    }
    return 0.0f;
}

float nv2_pack_from_f32(const float* d_f32, int N, int K, void* dst_buf, float* d_scale_out, cudaStream_t stream) {
    return pack_nv2_impl(d_f32, nullptr, N, K, 0, dst_buf, d_scale_out, stream);
}

float nv2_pack_gate_up_paired(const float* d_gate_f32, const float* d_up_f32, int inter, int K,
                              void* dst_buf, float* d_scale_out, cudaStream_t stream) {
    return pack_nv2_impl(d_gate_f32, d_up_f32, inter, K, 2, dst_buf, d_scale_out, stream);
}

static float pack_impl(const float* src0, const float* src1, int N, int K, int mode, int D_hc,
                       void* dst_buf, float* d_scale_out, cudaStream_t stream) {
    // Scratch 8 bytes for amax_u32 + scale_f32
    static uint32_t* s_amax = nullptr;
    static float*    s_sc   = nullptr;
    if (!s_amax) {
        CUDA_CHECK(cudaMalloc(&s_amax, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&s_sc,   sizeof(float)));
    }
    CUDA_CHECK(cudaMemsetAsync(s_amax, 0, sizeof(uint32_t), stream));
    int64_t ne = (int64_t)N * K;
    int blocks = (int)std::min<int64_t>(1024, (ne + 255) / 256);
    reduce_amax_f32_kernel<<<blocks, 256, 0, stream>>>(src0, ne, s_amax);
    if (mode == 2 && src1) {
        reduce_amax_f32_kernel<<<blocks, 256, 0, stream>>>(src1, ne, s_amax);
    }
    float* sc_dst = d_scale_out ? d_scale_out : s_sc;
    finalize_global_scale_kernel<<<1, 1, 0, stream>>>(s_amax, sc_dst);

    int out_rows = (mode == 2) ? (2 * N) : N;
    int n_m16    = (out_rows + 15) / 16;
    int KT       = K / 64;
    size_t q_bytes = 0;
    nvfp4_matrix_bytes(out_rows, K, &q_bytes);
    uint4*    wq  = reinterpret_cast<uint4*>(dst_buf);
    uint32_t* wsf = reinterpret_cast<uint32_t*>((uint8_t*)dst_buf + q_bytes);
    nvfp4_pack_mma_kernel<<<dim3(KT, n_m16), 32, 0, stream>>>(
        src0, src1, N, K, mode, D_hc, sc_dst, wq, wsf);

    if (!d_scale_out) {
        float h_sc = 1.0f;
        CUDA_CHECK(cudaMemcpyAsync(&h_sc, sc_dst, sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return h_sc;
    }
    return 0.0f;
}

float nvfp4_pack_from_f32(const float* d_f32, int N, int K, void* dst_buf, float* d_scale_out, cudaStream_t stream) {
    return pack_impl(d_f32, nullptr, N, K, 0, 0, dst_buf, d_scale_out, stream);
}

float nvfp4_pack_hc_up_interleaved(const float* d_f32_c_d_k, int D, int K, void* dst_buf, cudaStream_t stream) {
    return pack_impl(d_f32_c_d_k, nullptr, D * 4, K, 1, D, dst_buf, nullptr, stream);
}

float nvfp4_pack_gate_up_paired(const float* d_gate_f32, const float* d_up_f32, int inter, int K,
                                void* dst_buf, float* d_scale_out, cudaStream_t stream) {
    return pack_impl(d_gate_f32, d_up_f32, inter, K, 2, 0, dst_buf, d_scale_out, stream);
}

void f32_to_f16_matrix(const float* d_f32, half* d_f16, int64_t n_elems, cudaStream_t stream) {
    int blocks = (int)((n_elems + 255) / 256);
    f32_to_f16_kernel<<<blocks, 256, 0, stream>>>(d_f32, d_f16, n_elems);
}

void nvfp4_quantize_f32(const float* x_f32, const NVFP4Act& dst, int M, int K, cudaStream_t stream) {
    int mpad = (M <= 8) ? 8 : 16;
    launch_nv_pdl(dim3(mpad), dim3(256), stream, nvfp4_quantize_f32_kernel, x_f32, dst.q, dst.sf, dst.s, M, K);
}

void nvfp4_linear_forward(const NVFP4Tensor& W, const NVFP4Act& X, float* Y, int M, cudaStream_t stream) {
    if (W.K == 2048) {
        if (W.N >= 4096) {
            launch_nv_pdl(dim3((W.N_pad + 63) / 64), dim3(32, 4), stream,
                          nvfp4_linear_kernel<4, 2048, 1>, W.q_ptr, W.sf_ptr, W.global_scale, X.q, X.sf, X.s, Y, M, W.N);
        } else {
            launch_nv_pdl(dim3((W.N_pad + 31) / 32), dim3(32, 2), stream,
                          nvfp4_linear_kernel<2, 2048, 1>, W.q_ptr, W.sf_ptr, W.global_scale, X.q, X.sf, X.s, Y, M, W.N);
        }
    } else if (W.K == 4096) {
        launch_nv_pdl(dim3((W.N_pad + 31) / 32), dim3(32, 2), stream,
                      nvfp4_linear_kernel<2, 4096, 1>, W.q_ptr, W.sf_ptr, W.global_scale, X.q, X.sf, X.s, Y, M, W.N);
    } else if (W.K == 512) {
        launch_nv_pdl(dim3((W.N_pad + 63) / 64), dim3(32, 4), stream,
                      nvfp4_linear_kernel<4, 512, 1>, W.q_ptr, W.sf_ptr, W.global_scale, X.q, X.sf, X.s, Y, M, W.N);
    } else if (W.K == 256) {
        launch_nv_pdl(dim3((W.N_pad + 63) / 64), dim3(32, 4), stream,
                      nvfp4_linear_kernel<4, 256, 1>, W.q_ptr, W.sf_ptr, W.global_scale, X.q, X.sf, X.s, Y, M, W.N);
    } else {
        std::fprintf(stderr, "[nvfp4] Unsupported K=%d in nvfp4_linear_forward\n", W.K);
        std::abort();
    }
}

void nvfp4_hc_down_silu_inject(const NVFP4Tensor& W, const NVFP4Act& X,
                               float* d_part_scratch, float* lo_f32, float* inject_out,
                               int M, float scale, cudaStream_t stream) {
    launch_nv_pdl(dim3(17, 16), dim3(32), stream,
                  nvfp4_hc_down_silu_inject_kernel,
                  W.q_ptr, W.sf_ptr, W.global_scale, X.q, X.sf, X.s,
                  d_part_scratch, lo_f32, inject_out, M, scale);
}

void nvfp4_hc_up_pre_gated(const NVFP4Tensor& W_interleaved, const float* lo_f32, const float* xn,
                           float* cur_f32, const NVFP4Act* cur_nvfp4, block_q8_1* cur_q8,
                           int M, cudaStream_t stream) {
    uint32_t* nvq  = cur_nvfp4 ? cur_nvfp4->q : nullptr;
    uint8_t*  nvsf = cur_nvfp4 ? reinterpret_cast<uint8_t*>(cur_nvfp4->sf) : nullptr;
    float*    nvs  = cur_nvfp4 ? cur_nvfp4->s : nullptr;
    if (cur_q8) {
        launch_nv_pdl(dim3(64), dim3(32, 8), stream,
                      nvfp4_hc_up_pre_gated_kernel<8>,
                      W_interleaved.q_ptr, W_interleaved.sf_ptr, W_interleaved.global_scale,
                      lo_f32, xn, cur_f32, nvq, nvsf, nvs, cur_q8, M);
    } else {
        launch_nv_pdl(dim3(128), dim3(32, 4), stream,
                      nvfp4_hc_up_pre_gated_kernel<4>,
                      W_interleaved.q_ptr, W_interleaved.sf_ptr, W_interleaved.global_scale,
                      lo_f32, xn, cur_f32, nvq, nvsf, nvs, nullptr, M);
    }
}

void nvfp4_shexp_gate_up_silu_quant(const NVFP4Tensor& W_gate_up_paired, const NVFP4Act& X,
                                    const NVFP4Act& inter_nvfp4, int M, cudaStream_t stream) {
    launch_nv_pdl(dim3(32), dim3(32, 2), stream,
                  nvfp4_shexp_gate_up_silu_quant_kernel,
                  W_gate_up_paired.q_ptr, W_gate_up_paired.sf_ptr, W_gate_up_paired.global_scale,
                  X.q, X.sf, X.s,
                  inter_nvfp4.q, reinterpret_cast<uint8_t*>(inter_nvfp4.sf), inter_nvfp4.s, M);
}

void nvfp4_shexp_down(const NVFP4Tensor& W_down, const NVFP4Act& inter_nvfp4, float* sh_out,
                      int M, cudaStream_t stream) {
    nvfp4_linear_forward(W_down, inter_nvfp4, sh_out, M, stream);
}

void nvfp4_moe_gate_up_silu_quant(const ExpertGroupTask* d_groups, int max_groups, const int32_t* d_n_groups,
                                  const LayerNVFP4Experts& nv_exps, const NVFP4Act& X,
                                  const NVFP4MoEInter& inter, cudaStream_t stream,
                                  const int32_t* d_M_actual,
                                  const MXW4Tensor* shexp_gu_w4, const MXFP8Act* shexp_x_mx,
                                  const MXFP8Act* shexp_inter_mx, int M_max) {
    if (max_groups <= 0 && !shexp_gu_w4) return;
    static const bool s_attr = []() {
        cudaFuncSetAttribute(nvfp4_moe_gate_up_silu_quant_kernel<2, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(nvfp4_moe_gate_up_silu_quant_kernel<4, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(nvfp4_moe_gate_up_silu_quant_kernel<2, 3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(nvfp4_moe_gate_up_silu_quant_kernel<4, 3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(nvfp4_moe_gate_up_silu_quant_kernel<2, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(nvfp4_moe_gate_up_silu_quant_kernel<4, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    }();
    (void)s_attr;
    int sh_chunks = shexp_gu_w4 ? ((M_max + 7) >> 3) : 0;
    int bits = nv_exps.is_nv2 ? 2 : (nv_exps.is_nv3 ? 3 : nv_exps.gu_bits);
    if (max_groups <= 8) {
        dim3 grid((sh_chunks + max_groups) * 16);
        auto k = (bits == 2) ? nvfp4_moe_gate_up_silu_quant_kernel<2, 2>
               : (bits == 3) ? nvfp4_moe_gate_up_silu_quant_kernel<2, 3>
                             : nvfp4_moe_gate_up_silu_quant_kernel<2, 4>;
        launch_nv_pdl(grid, dim3(32, 2), stream, k,
                      d_groups, max_groups, d_n_groups,
                      (const uint8_t*)nv_exps.gate_up_ptr, nv_exps.d_gate_up_scale,
                      nv_exps.gate_up_stride, nv_exps.gate_up_q_bytes,
                      X.q, X.sf, X.s, inter.q, reinterpret_cast<uint8_t*>(inter.sf), inter.s,
                      shexp_gu_w4 ? shexp_gu_w4->q_ptr : nullptr,
                      shexp_gu_w4 ? shexp_gu_w4->sf_ptr : nullptr,
                      shexp_x_mx ? shexp_x_mx->q : nullptr,
                      shexp_x_mx ? shexp_x_mx->sf : nullptr,
                      shexp_inter_mx ? shexp_inter_mx->q : nullptr,
                      shexp_inter_mx ? shexp_inter_mx->sf : nullptr,
                      d_M_actual, M_max);
    } else {
        int max_tiles = (sh_chunks + max_groups) * 8;
        dim3 grid(std::min(max_tiles, 680));
        auto k = (bits == 2) ? nvfp4_moe_gate_up_silu_quant_kernel<4, 2>
               : (bits == 3) ? nvfp4_moe_gate_up_silu_quant_kernel<4, 3>
                             : nvfp4_moe_gate_up_silu_quant_kernel<4, 4>;
        launch_nv_pdl(grid, dim3(32, 4), stream, k,
                      d_groups, max_groups, d_n_groups,
                      (const uint8_t*)nv_exps.gate_up_ptr, nv_exps.d_gate_up_scale,
                      nv_exps.gate_up_stride, nv_exps.gate_up_q_bytes,
                      X.q, X.sf, X.s, inter.q, reinterpret_cast<uint8_t*>(inter.sf), inter.s,
                      shexp_gu_w4 ? shexp_gu_w4->q_ptr : nullptr,
                      shexp_gu_w4 ? shexp_gu_w4->sf_ptr : nullptr,
                      shexp_x_mx ? shexp_x_mx->q : nullptr,
                      shexp_x_mx ? shexp_x_mx->sf : nullptr,
                      shexp_inter_mx ? shexp_inter_mx->q : nullptr,
                      shexp_inter_mx ? shexp_inter_mx->sf : nullptr,
                      d_M_actual, M_max);
    }
}

void nvfp4_moe_down_part(const ExpertGroupTask* d_groups, int max_groups, const int32_t* d_n_groups,
                         const LayerNVFP4Experts& nv_exps, const NVFP4MoEInter& inter,
                         float* part_out, int K_experts, cudaStream_t stream,
                         const int32_t* d_M_actual,
                         const MXW4Tensor* shexp_dn_w4, const MXFP8Act* shexp_inter_mx,
                         float* shexp_out, int M_max) {
    if (max_groups <= 0 && !shexp_dn_w4) return;
    static const bool s_attr = []() {
        cudaFuncSetAttribute(nvfp4_moe_down_part_kernel<1, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(nvfp4_moe_down_part_kernel<2, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(nvfp4_moe_down_part_kernel<1, 3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(nvfp4_moe_down_part_kernel<2, 3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(nvfp4_moe_down_part_kernel<1, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(nvfp4_moe_down_part_kernel<2, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    }();
    (void)s_attr;
    int sh_chunks = shexp_dn_w4 ? ((M_max + 7) >> 3) : 0;
    int bits = nv_exps.is_nv2 ? 2 : (nv_exps.is_nv3 ? 3 : nv_exps.dn_bits);
    if (max_groups <= 8) {
        dim3 grid((sh_chunks + max_groups) * 32);
        auto k = (bits == 2) ? nvfp4_moe_down_part_kernel<1, 2>
               : (bits == 3) ? nvfp4_moe_down_part_kernel<1, 3>
                             : nvfp4_moe_down_part_kernel<1, 4>;
        launch_nv_pdl(grid, dim3(32, 4), stream, k,
                      d_groups, max_groups, d_n_groups,
                      (const uint8_t*)nv_exps.down_ptr, nv_exps.d_down_scale,
                      nv_exps.down_stride, nv_exps.down_q_bytes,
                      inter.q, inter.sf, inter.s, part_out, K_experts,
                      shexp_dn_w4 ? shexp_dn_w4->q_ptr : nullptr,
                      shexp_dn_w4 ? shexp_dn_w4->sf_ptr : nullptr,
                      shexp_inter_mx ? shexp_inter_mx->q : nullptr,
                      shexp_inter_mx ? shexp_inter_mx->sf : nullptr,
                      shexp_out, d_M_actual, M_max);
    } else {
        int max_tiles = (sh_chunks + max_groups) * 16;
        dim3 grid(std::min(max_tiles, 680));
        auto k = (bits == 2) ? nvfp4_moe_down_part_kernel<2, 2>
               : (bits == 3) ? nvfp4_moe_down_part_kernel<2, 3>
                             : nvfp4_moe_down_part_kernel<2, 4>;
        launch_nv_pdl(grid, dim3(32, 4), stream, k,
                      d_groups, max_groups, d_n_groups,
                      (const uint8_t*)nv_exps.down_ptr, nv_exps.d_down_scale,
                      nv_exps.down_stride, nv_exps.down_q_bytes,
                      inter.q, inter.sf, inter.s, part_out, K_experts,
                      shexp_dn_w4 ? shexp_dn_w4->q_ptr : nullptr,
                      shexp_dn_w4 ? shexp_dn_w4->sf_ptr : nullptr,
                      shexp_inter_mx ? shexp_inter_mx->q : nullptr,
                      shexp_inter_mx ? shexp_inter_mx->sf : nullptr,
                      shexp_out, d_M_actual, M_max);
    }
}

void nvfp4_quantize_moe_inter_f32(const float* inter_f32, const NVFP4MoEInter& inter,
                                  int M_pairs_max, cudaStream_t stream) {
    if (M_pairs_max <= 0) return;
    launch_nv_pdl(dim3(M_pairs_max), dim3(32), stream,
                  nvfp4_quantize_moe_inter_f32_kernel,
                  inter_f32, inter.q, reinterpret_cast<uint8_t*>(inter.sf), inter.s, M_pairs_max);
}

void nvfp4_lmhead_argmax(const NVFP4Tensor& W, const NVFP4Act& X, int32_t* out_ids, int M, cudaStream_t stream,
                         const int32_t* d_M_actual) {
    static const bool s_attr = []() {
        cudaFuncSetAttribute(nvfp4_lmhead_argmax_s1_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    }();
    (void)s_attr;
    constexpr int NB = 510;
    for (int m0 = 0; m0 < M; m0 += 8) {
        int cur_m = std::min(8, M - m0);
        const int32_t* dm = (M <= 8) ? d_M_actual : nullptr;
        launch_nv_pdl(dim3(NB), dim3(32, 4), stream,
                      nvfp4_lmhead_argmax_s1_kernel,
                      W.q_ptr, W.sf_ptr, W.global_scale,
                      X.q + (size_t)m0 * 256, X.sf + (size_t)m0 * 32, X.s + m0,
                      dm, cur_m, W.N);
        launch_nv_pdl(dim3(cur_m), dim3(256), stream, nvfp4_lmhead_argmax_s2_kernel, out_ids + m0, cur_m, NB);
    }
}

void nvfp4_lmhead_topk16(const NVFP4Tensor& W, const NVFP4Act& X,
                         float* part_vals, int32_t* part_ids,
                         float* out_vals, int32_t* out_ids,
                         int M, int top_k, cudaStream_t stream) {
    static const bool s_attr = []() {
        cudaFuncSetAttribute(nvfp4_lmhead_topk16_s1_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    }();
    (void)s_attr;
    constexpr int NB = 510;
    launch_nv_pdl(dim3(NB), dim3(32, 4), stream,
                  nvfp4_lmhead_topk16_s1_kernel,
                  W.q_ptr, W.sf_ptr, W.global_scale, X.q, X.sf, X.s,
                  part_vals, part_ids, M, W.N);
    launch_nv_pdl(dim3(M), dim3(256), stream,
                  nvfp4_lmhead_topk16_s2_kernel,
                  part_vals, part_ids, out_vals, out_ids, M, NB, top_k);
}

void moe_router_f16_topk_build_groups(const half* W_router_f16, const float* x_f32, float* logits_buf,
                                      const LayerRoutedExperts& exps, ExpertGroupTask* d_groups_out,
                                      int32_t* d_n_groups, int M, int K_top, cudaStream_t stream,
                                      const float* W_shexp_scalar, float* sh_scalar_out) {
    bool fuse_sh = (W_shexp_scalar != nullptr && sh_scalar_out != nullptr);
    dim3 grid(fuse_sh ? 257 : 256);
    const uint8_t* gb = (const uint8_t*)exps.gate_ptr;
    const uint8_t* ub = (const uint8_t*)exps.up_ptr;
    const uint8_t* db = (const uint8_t*)exps.down_ptr;
    switch (M) {
        case 1: launch_nv_pdl(grid, dim3(256), stream, moe_router_f16_topk_build_groups_kernel<1>, W_router_f16, W_shexp_scalar, x_f32, logits_buf, sh_scalar_out, gb, ub, db, exps.gate_exp_bytes, exps.up_exp_bytes, exps.down_exp_bytes, exps.gate_type, exps.up_type, exps.down_type, d_groups_out, d_n_groups, K_top); return;
        case 2: launch_nv_pdl(grid, dim3(256), stream, moe_router_f16_topk_build_groups_kernel<2>, W_router_f16, W_shexp_scalar, x_f32, logits_buf, sh_scalar_out, gb, ub, db, exps.gate_exp_bytes, exps.up_exp_bytes, exps.down_exp_bytes, exps.gate_type, exps.up_type, exps.down_type, d_groups_out, d_n_groups, K_top); return;
        case 3: launch_nv_pdl(grid, dim3(256), stream, moe_router_f16_topk_build_groups_kernel<3>, W_router_f16, W_shexp_scalar, x_f32, logits_buf, sh_scalar_out, gb, ub, db, exps.gate_exp_bytes, exps.up_exp_bytes, exps.down_exp_bytes, exps.gate_type, exps.up_type, exps.down_type, d_groups_out, d_n_groups, K_top); return;
        case 4: launch_nv_pdl(grid, dim3(256), stream, moe_router_f16_topk_build_groups_kernel<4>, W_router_f16, W_shexp_scalar, x_f32, logits_buf, sh_scalar_out, gb, ub, db, exps.gate_exp_bytes, exps.up_exp_bytes, exps.down_exp_bytes, exps.gate_type, exps.up_type, exps.down_type, d_groups_out, d_n_groups, K_top); return;
        case 5: launch_nv_pdl(grid, dim3(256), stream, moe_router_f16_topk_build_groups_kernel<5>, W_router_f16, W_shexp_scalar, x_f32, logits_buf, sh_scalar_out, gb, ub, db, exps.gate_exp_bytes, exps.up_exp_bytes, exps.down_exp_bytes, exps.gate_type, exps.up_type, exps.down_type, d_groups_out, d_n_groups, K_top); return;
        case 6: launch_nv_pdl(grid, dim3(256), stream, moe_router_f16_topk_build_groups_kernel<6>, W_router_f16, W_shexp_scalar, x_f32, logits_buf, sh_scalar_out, gb, ub, db, exps.gate_exp_bytes, exps.up_exp_bytes, exps.down_exp_bytes, exps.gate_type, exps.up_type, exps.down_type, d_groups_out, d_n_groups, K_top); return;
        case 7: launch_nv_pdl(grid, dim3(256), stream, moe_router_f16_topk_build_groups_kernel<7>, W_router_f16, W_shexp_scalar, x_f32, logits_buf, sh_scalar_out, gb, ub, db, exps.gate_exp_bytes, exps.up_exp_bytes, exps.down_exp_bytes, exps.gate_type, exps.up_type, exps.down_type, d_groups_out, d_n_groups, K_top); return;
        case 8: launch_nv_pdl(grid, dim3(256), stream, moe_router_f16_topk_build_groups_kernel<8>, W_router_f16, W_shexp_scalar, x_f32, logits_buf, sh_scalar_out, gb, ub, db, exps.gate_exp_bytes, exps.up_exp_bytes, exps.down_exp_bytes, exps.gate_type, exps.up_type, exps.down_type, d_groups_out, d_n_groups, K_top); return;
        default: break;
    }
}

} // namespace q4k
