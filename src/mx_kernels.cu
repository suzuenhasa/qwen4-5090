#include "mx_kernels.cuh"
#include <cuda_fp8.h>
#include <cstdio>
#include <cmath>
#include <cfloat>
#include <algorithm>

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define MX_PDL_WAIT()    asm volatile("griddepcontrol.wait;\n" ::: "memory")
#define MX_PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory")
#else
#define MX_PDL_WAIT()    do {} while (0)
#define MX_PDL_TRIGGER() do {} while (0)
#endif

template <typename Kernel, typename... Args>
static inline void launch_mx_pdl(dim3 grid, dim3 block, cudaStream_t stream, Kernel k, Args... args) {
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

__device__ __forceinline__ float mx_warp_reduce_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

__device__ __forceinline__ float mx_warp_reduce_max(float v) {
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

__device__ __forceinline__ float mx_warp_reduce_max_abs(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t u = __float_as_uint(v) & 0x7FFFFFFFu;
    uint32_t m;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(m) : "r"(u));
    return __uint_as_float(m);
#else
    return mx_warp_reduce_max(fabsf(v));
#endif
}

__device__ __forceinline__ float mx_ld_cg_f32(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

// Compute exact power-of-2 ceil ue8m0 scale byte + exact 1-instruction reciprocal!
__device__ __forceinline__ void mx_ue8m0_scale(float amax, float max_repr, uint8_t& sf_u8, float& inv_scale) {
    if (amax <= 1e-35f) {
        sf_u8     = 1u;
        inv_scale = 0.0f;
        return;
    }
    float ratio = amax / max_repr;
    uint32_t bits = __float_as_uint(ratio);
    int e = (int)((bits + 0x007FFFFFu) >> 23);
    e = max(1, min(254, e));
    sf_u8     = (uint8_t)e;
    inv_scale = __uint_as_float((uint32_t)(254 - e) << 23);
}

__device__ __forceinline__ uint8_t mx_f32_to_e4m3(float v) {
    __nv_fp8_e4m3 f(v);
    return (uint8_t)f.__x;
}

__device__ __forceinline__ uint16_t mx_f32x2_to_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
    return out;
#else
    return (uint16_t)mx_f32_to_e4m3(lo) | ((uint16_t)mx_f32_to_e4m3(hi) << 8);
#endif
}

__device__ __forceinline__ uint8_t mx_f32_to_e2m1_nib(float x) {
#if defined(Q4K_ENABLE_NVFP4_PTX) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t out;
    asm volatile("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %1; cvt.u32.u8 %0, t; }"
                 : "=r"(out) : "f"(x));
    return (uint8_t)(out & 0xFu);
#else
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
#endif
}

__device__ __forceinline__ uint8_t mx_f32x2_to_e2m1x2(float lo, float hi) {
#if defined(Q4K_ENABLE_NVFP4_PTX) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t out;
    asm volatile("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u32.u8 %0, t; }"
                 : "=r"(out) : "f"(lo), "f"(hi));
    return (uint8_t)out;
#else
    return (uint8_t)(mx_f32_to_e2m1_nib(lo) | (mx_f32_to_e2m1_nib(hi) << 4));
#endif
}

__device__ __forceinline__ void mx_quant16_to_nvfp4(
        const float v[16], float global_scale, uint32_t& q0, uint32_t& q1, uint8_t& sf_byte) {
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
    float sf_raw = (global_scale > 0.0f) ? (bmax / (6.0f * global_scale)) : 0.0f;
    __nv_fp8_e4m3 sf_f(fmaxf(0.0f, fminf(448.0f, sf_raw)));
    sf_byte = (uint8_t)sf_f.__x;
    float sf_eff = (float)sf_f * global_scale;
    float inv = (sf_eff > 0.0f) ? (1.0f / sf_eff) : 0.0f;
    uint32_t b0 = mx_f32x2_to_e2m1x2(v[ 0]*inv, v[ 1]*inv);
    uint32_t b1 = mx_f32x2_to_e2m1x2(v[ 2]*inv, v[ 3]*inv);
    uint32_t b2 = mx_f32x2_to_e2m1x2(v[ 4]*inv, v[ 5]*inv);
    uint32_t b3 = mx_f32x2_to_e2m1x2(v[ 6]*inv, v[ 7]*inv);
    uint32_t b4 = mx_f32x2_to_e2m1x2(v[ 8]*inv, v[ 9]*inv);
    uint32_t b5 = mx_f32x2_to_e2m1x2(v[10]*inv, v[11]*inv);
    uint32_t b6 = mx_f32x2_to_e2m1x2(v[12]*inv, v[13]*inv);
    uint32_t b7 = mx_f32x2_to_e2m1x2(v[14]*inv, v[15]*inv);
    q0 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    q1 = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
}

__device__ __forceinline__ uint32_t mx_pack4_e2m1_nibbles(const float* p, float inv) {
    uint32_t n0 = mx_f32_to_e2m1_nib(p[0] * inv);
    uint32_t n1 = mx_f32_to_e2m1_nib(p[1] * inv);
    uint32_t n2 = mx_f32_to_e2m1_nib(p[2] * inv);
    uint32_t n3 = mx_f32_to_e2m1_nib(p[3] * inv);
    return n0 | (n1 << 8) | (n2 << 16) | (n3 << 24);
}

__device__ __forceinline__ uint32_t mx_pack4_e4m3(const float* p, float inv) {
    uint16_t lo = mx_f32x2_to_e4m3x2(p[0] * inv, p[1] * inv);
    uint16_t hi = mx_f32x2_to_e4m3x2(p[2] * inv, p[3] * inv);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

// Warp-level 32-element FP32 -> MXFP8 store (1 warp = 1 block of 32 floats -> 8 u32 + 1 ue8m0 byte!)
__device__ __forceinline__ void warp_store_mxfp8(float v, uint32_t* dst_q8, uint8_t* dst_sf, int lane) {
    float amax = mx_warp_reduce_max_abs(v);
    uint8_t sf_b; float inv;
    mx_ue8m0_scale(amax, 448.0f, sf_b, inv);
    uint32_t b = (uint32_t)mx_f32_to_e4m3(v * inv);
    // Pack 4 lanes (lane0, lane1, lane2, lane3) into 1 uint32_t via shfl!
    uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b, 1);
    uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b, 2);
    uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b, 3);
    if ((lane & 3) == 0) {
        dst_q8[lane >> 2] = b | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    if (lane == 0) *dst_sf = sf_b;
}

// Warp-level 32-element Q8_1 store (for optional compatibility)
__device__ __forceinline__ void mx_warp_store_q8_1(float v, block_q8_1* dst, int lane) {
    float amax = mx_warp_reduce_max_abs(v);
    float d = amax / 127.0f;
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qv = max(-127, min(127, __float2int_rn(v * inv_d)));
    int sum_q = qv;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, o);
    dst->qs[lane] = (int8_t)qv;
    if (lane == 0) { dst->d = d; dst->s = d * (float)sum_q; }
}

__device__ __forceinline__ void mma_w4a8_m16n8k32(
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

__device__ __forceinline__ void mma_w8a8_m16n8k32(
        float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4],
        uint32_t sfa, uint32_t sfb) {
#if defined(Q4K_ENABLE_NVFP4_PTX) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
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

// =========================================================================
// 1. Load-Time GPU Packers (1-pass, ZERO global scale!)
// =========================================================================
// Packs [N, K] FP32 into W4 MMA-pre-swizzled [N_pad/16, K/64, 32] uint4 + [N_pad/16, K/64, 16] uint16_t
// mode=0: normal [N, K]; mode=2: paired Gate+Up (even m16 = Gate, odd m16 = Up)
__global__ void mx_pack_w4_mma_kernel(
        const float* __restrict__ src0, const float* __restrict__ src1,
        int N, int K, int mode,
        uint4*    __restrict__ W_q,
        uint16_t* __restrict__ W_sf) {
    int k64 = blockIdx.x;
    int m16 = blockIdx.y;
    int K64 = K >> 6;
    int tid = threadIdx.x; // 0..31

    __shared__ uint32_t sm_q[16][8]; // 16 rows x 8 u32 (lo nib = k0..31, hi nib = k32..63!)
    __shared__ uint16_t sm_sf[16];   // 16 rows x u16 (lo byte = sf_k0, hi byte = sf_k1)

    if (tid < 16) {
        const float* row_ptr = nullptr;
        if (mode == 0) {
            int r = m16 * 16 + tid;
            if (r < N) row_ptr = src0 + (size_t)r * K + k64 * 64;
        } else {
            int r = (m16 >> 1) * 16 + tid;
            if (r < N) row_ptr = ((m16 & 1) ? src1 : src0) + (size_t)r * K + k64 * 64;
        }
        if (row_ptr) {
            // Chunk 0: k = 0..31, Chunk 1: k = 32..63
            float am0 = 0.0f, am1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                am0 = fmaxf(am0, fabsf(row_ptr[i]));
                am1 = fmaxf(am1, fabsf(row_ptr[32 + i]));
            }
            uint8_t sf0, sf1; float inv0, inv1;
            mx_ue8m0_scale(am0, 6.0f, sf0, inv0);
            mx_ue8m0_scale(am1, 6.0f, sf1, inv1);
            sm_sf[tid] = (uint16_t)sf0 | ((uint16_t)sf1 << 8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t lo = mx_pack4_e2m1_nibbles(row_ptr + j * 4, inv0);
                uint32_t hi = mx_pack4_e2m1_nibbles(row_ptr + 32 + j * 4, inv1);
                sm_q[tid][j] = lo | (hi << 4);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sm_q[tid][j] = 0u;
            sm_sf[tid] = 0x0101u;
        }
    }
    __syncthreads();

    int group = tid >> 2, tid4 = tid & 3;
    size_t tile_idx = (size_t)m16 * K64 + k64;
    uint4 w4;
    w4.x = sm_q[group + 0][tid4];
    w4.y = sm_q[group + 8][tid4];
    w4.z = sm_q[group + 0][4 + tid4];
    w4.w = sm_q[group + 8][4 + tid4];
    W_q[tile_idx * 32 + tid] = w4;
    if (tid < 16) W_sf[tile_idx * 16 + tid] = sm_sf[(tid >> 1) + (tid & 1) * 8];
}

// Packs [N, K] FP32 into W8 MMA-pre-swizzled [N_pad/16, K/32, 32] uint4 + [N_pad/16, K/32, 16] uint8_t
// mode=0: normal [N, K]; mode=1: interleaved HC_up [4, D, K] -> row = d*4 + c
__global__ void mx_pack_w8_mma_kernel(
        const float* __restrict__ src, int N, int K, int mode, int D_hc,
        uint4*   __restrict__ W_q,
        uint8_t* __restrict__ W_sf) {
    int k32 = blockIdx.x;
    int m16 = blockIdx.y;
    int K32 = K >> 5;
    int tid = threadIdx.x;

    __shared__ uint32_t sm_q[16][8];
    __shared__ uint8_t  sm_sf[16];

    if (tid < 16) {
        int r_log = m16 * 16 + tid;
        const float* row_ptr = nullptr;
        if (mode == 0) {
            if (r_log < N) row_ptr = src + (size_t)r_log * K + k32 * 32;
        } else {
            int d_idx = r_log >> 2, c = r_log & 3;
            if (d_idx < D_hc) row_ptr = src + ((size_t)c * D_hc + d_idx) * K + k32 * 32;
        }
        if (row_ptr) {
            float am = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) am = fmaxf(am, fabsf(row_ptr[i]));
            uint8_t sf; float inv;
            mx_ue8m0_scale(am, 448.0f, sf, inv);
            sm_sf[tid] = sf;
            #pragma unroll
            for (int j = 0; j < 8; ++j) sm_q[tid][j] = mx_pack4_e4m3(row_ptr + j * 4, inv);
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sm_q[tid][j] = 0u;
            sm_sf[tid] = 1u;
        }
    }
    __syncthreads();

    int group = tid >> 2, tid4 = tid & 3;
    size_t tile_idx = (size_t)m16 * K32 + k32;
    uint4 a4;
    a4.x = sm_q[group + 0][tid4];
    a4.y = sm_q[group + 8][tid4];
    a4.z = sm_q[group + 0][4 + tid4];
    a4.w = sm_q[group + 8][4 + tid4];
    W_q[tile_idx * 32 + tid] = a4;
    if (tid < 16) W_sf[tile_idx * 16 + tid] = sm_sf[(tid >> 1) + (tid & 1) * 8];
}

// =========================================================================
// 2. Ultra-Fast 1-Pass FP32 -> MXFP8 Quantizer & Fused RMSNorm -> MXFP8!
// Zero __syncthreads__, 1 warp = 32 elements -> 8x faster than NVFP4 quantize!
// =========================================================================
__global__ void mxfp8_quantize_f32_kernel(
        const float* __restrict__ x_f32,
        uint32_t* __restrict__ dst_q,
        uint8_t*  __restrict__ dst_sf,
        int M, int K) {
    int K32 = K >> 5;
    int blk = blockIdx.x * 8 + (threadIdx.x >> 5); // 8 warps/CTA
    int lane = threadIdx.x & 31;
    int m = blockIdx.y; // 0..7
    if (blk >= K32) return;
    MX_PDL_WAIT();
    if (m >= M) {
        if (lane == 0) dst_sf[(size_t)m * K32 + blk] = 0u;
        if (lane < 8)  dst_q[(size_t)m * (K >> 2) + blk * 8 + lane] = 0u;
        return;
    }
    float v = __ldg(x_f32 + (size_t)m * K + blk * 32 + lane);
    warp_store_mxfp8(v, dst_q + (size_t)m * (K >> 2) + blk * 8, dst_sf + (size_t)m * K32 + blk, lane);
    MX_PDL_TRIGGER();
}

// Fused HC Post-Combine + Grouped RMSNorm -> xn_f32 + MXFP8Act (8192) + optional Q8_1!
// Eliminates ALL standalone 8K quantize launches!
__global__ void hc_post_combine_rmsnorm_mxfp8_kernel(
        float*       __restrict__ res_hc,
        const float* __restrict__ block_out,
        const float* __restrict__ inject,
        const float* __restrict__ gamma,
        float*       __restrict__ out_f32,
        uint32_t*    __restrict__ mx_q,
        uint8_t*     __restrict__ mx_sf,
        block_q8_1*  __restrict__ out_q8,
        int M, float eps) {
    int bid  = blockIdx.x; // 0 .. 8*4 - 1 = 31 (covers t=0..7 so t>=M sf gets zeroed for free!)
    int m    = bid >> 2;
    int c    = bid & 3;
    int tid  = threadIdx.x; // 0..255 (8 warps)
    int warp = tid >> 5, lane = tid & 31;

    MX_PDL_WAIT();
    if (m >= M) {
        if (tid < 64) mx_sf[((size_t)m * 4 + c) * 64 + tid] = 0u;
        return;
    }

    float w = (block_out && inject) ? (2.0f / (1.0f + expf(-__ldg(inject + (size_t)m * 4 + c)))) : 0.0f;
    float*       rr = res_hc + ((size_t)m * 4 + c) * 2048;
    const float* br = block_out ? (block_out + (size_t)m * 2048) : nullptr;
    const float* gr = gamma + (size_t)c * 2048;
    float*       yr = out_f32 + ((size_t)m * 4 + c) * 2048;

    float reg[8];
    float sum2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int b = warp * 8 + j;
        int idx = b * 32 + lane;
        float xv = rr[idx];
        if (br) { xv += __ldg(br + idx) * w; rr[idx] = xv; }
        reg[j] = xv;
        sum2 += xv * xv;
    }
    sum2 = mx_warp_reduce_sum(sum2);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sum2;
    __syncthreads();
    float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
    float inv = rsqrtf(tot / 2048.0f + eps);

    size_t blk_base = ((size_t)m * 4 + c) * 64;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int b = warp * 8 + j;
        int idx = b * 32 + lane;
        float yv = reg[j] * inv * __ldg(gr + idx);
        yr[idx] = yv;
        warp_store_mxfp8(yv, mx_q + (blk_base + b) * 8, mx_sf + blk_base + b, lane);
        if (out_q8) mx_warp_store_q8_1(yv, &out_q8[blk_base + b], lane);
    }
    MX_PDL_TRIGGER();
}

__global__ void moe_reduce_shexp_hc_rmsnorm_mxfp8_kernel(
        const float* __restrict__ part_out,
        const float* __restrict__ sh_out,
        const float* __restrict__ sh_scalar,
        float*       __restrict__ res_hc,
        const float* __restrict__ inject,
        const float* __restrict__ gamma,
        float*       __restrict__ out_f32,
        uint32_t*    __restrict__ mx_q,
        uint8_t*     __restrict__ mx_sf,
        block_q8_1*  __restrict__ out_q8,
        int M, int K_experts, float eps) {
    int bid  = blockIdx.x; // 0..31 (8 * 4)
    int m    = bid >> 2;
    int c    = bid & 3;
    int tid  = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;

    MX_PDL_WAIT();
    if (m >= M) {
        if (tid < 64) mx_sf[((size_t)m * 4 + c) * 64 + tid] = 0u;
        return;
    }

    float sh_gate = 1.0f / (1.0f + expf(-__ldg(sh_scalar + m)));
    float hc_w    = 2.0f / (1.0f + expf(-__ldg(inject + (size_t)m * 4 + c)));
    const float* pbase = part_out + (size_t)m * K_experts * 2048;
    const float* sh_r  = sh_out + (size_t)m * 2048;
    float*       rr    = res_hc + ((size_t)m * 4 + c) * 2048;
    const float* gr    = gamma + (size_t)c * 2048;
    float*       yr    = out_f32 + ((size_t)m * 4 + c) * 2048;

    float reg[8];
    float sum2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int b = warp * 8 + j;
        int idx = b * 32 + lane;
        float bo = __ldg(sh_r + idx) * sh_gate;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < K_experts) bo += __ldg(pbase + (size_t)k * 2048 + idx);
        }
        float xv = rr[idx] + bo * hc_w;
        rr[idx] = xv;
        reg[j] = xv;
        sum2 += xv * xv;
    }
    sum2 = mx_warp_reduce_sum(sum2);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = sum2;
    __syncthreads();
    float tot = (sm[0] + sm[1]) + (sm[2] + sm[3]) + (sm[4] + sm[5]) + (sm[6] + sm[7]);
    float inv = rsqrtf(tot / 2048.0f + eps);

    size_t blk_base = ((size_t)m * 4 + c) * 64;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int b = warp * 8 + j;
        int idx = b * 32 + lane;
        float yv = reg[j] * inv * __ldg(gr + idx);
        yr[idx] = yv;
        warp_store_mxfp8(yv, mx_q + (blk_base + b) * 8, mx_sf + blk_base + b, lane);
        if (out_q8) mx_warp_store_q8_1(yv, &out_q8[blk_base + b], lane);
    }
    MX_PDL_TRIGGER();
}

// =========================================================================
// 3. 2-Stage Zero-Barrier W8A8 MoE Router (M=1..16, NT=1 for M<=8, NT=2 for M=9..16!)
// Stage 1: 128+1 CTAs x 1 warp pure MMA (ZERO __threadfence, ZERO atomicAdd!)
// Stage 2: 1 CTA x 8 warps (256T): parallel softmax+TopK + 1-thread/expert ballot LPT + nt>8 split!
// =========================================================================
template <int NT>
__global__ void __launch_bounds__(32, 8) w8a8_moe_router_s1_kernel(
        const uint4*    __restrict__ W_q,      // [16, 64, 32]
        const uint8_t*  __restrict__ W_sf,     // [16, 64, 16]
        const uint32_t* __restrict__ X_q,      // [NT*8, 512]
        const uint8_t*  __restrict__ X_sf,     // [NT*8, 64]
        const float*    __restrict__ W_shexp,  // optional [2048]
        const float*    __restrict__ X_f32,    // optional [M, 2048]
        float*          __restrict__ part,     // [8, NT*8, 256]
        float*          __restrict__ sh_out,   // optional [M]
        int M) {
    constexpr int MPAD = NT * 8;
    int bid = blockIdx.x; // 0..127 = router MMA, 128..128+M-1 = 1 CTA/token shexp_scalar (0 spills, 1 wave!)
    int lane = threadIdx.x;
    MX_PDL_WAIT();

    if (bid >= 128) {
        int m = bid - 128;
        if (m < M) {
            const float4* w4 = reinterpret_cast<const float4*>(W_shexp);
            const float4* x4 = reinterpret_cast<const float4*>(X_f32 + (size_t)m * 2048);
            float acc = 0.0f;
            #pragma unroll 4
            for (int j = 0; j < 16; ++j) {
                int idx = j * 32 + lane;
                float4 wv = __ldg(w4 + idx);
                float4 xv = __ldg(x4 + idx);
                acc += (wv.x*xv.x + wv.y*xv.y) + (wv.z*xv.z + wv.w*xv.w);
            }
            float s = mx_warp_reduce_sum(acc);
            if (lane == 0) sh_out[m] = s;
        }
        return;
    }

    int m16 = bid & 15; // 0..15
    int sk  = bid >> 4; // 0..7
    int group = lane >> 2, tid4 = lane & 3;
    int k0 = sk * 8;

    __shared__ uint32_t sm_xq[8][MPAD][8]; // 2 KB (NT=1) or 4 KB (NT=2)
    __shared__ uint8_t  sm_xsf[8][MPAD];   // 64 B or 128 B

    for (int i = lane; i < M * 64; i += 32) {
        int t = i >> 6, rem = i & 63;
        sm_xq[rem >> 3][t][rem & 7] = __ldg(X_q + (size_t)t * 512 + k0 * 8 + rem);
    }
    for (int i = lane; i < MPAD * 8; i += 32) {
        int t = i % MPAD, kl = i / MPAD;
        sm_xsf[kl][t] = (t < M) ? __ldg(X_sf + (size_t)t * 64 + k0 + kl) : 0u;
    }
    __syncwarp();

    const uint4*   wq = W_q  + ((size_t)m16 * 64 + k0) * 32 + lane;
    const uint8_t* ws = W_sf + ((size_t)m16 * 64 + k0) * 16 + group * 2 + (tid4 & 1);
    float acc[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) { acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f; }
    #pragma unroll
    for (int kl = 0; kl < 8; ++kl) {
        uint4 a4 = __ldg(wq + kl * 32);
        uint32_t sfa = (tid4 < 2) ? (uint32_t)__ldg(ws + kl * 16) : 0u;
        uint32_t a[4] = { a4.x, a4.y, a4.z, a4.w };
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int gtok = nt * 8 + group;
            uint32_t b[2] = { sm_xq[kl][gtok][tid4], sm_xq[kl][gtok][4 + tid4] };
            uint32_t sfb  = (tid4 == 0) ? (uint32_t)sm_xsf[kl][gtok] : 0u;
            mma_w8a8_m16n8k32(acc[nt], a, b, acc[nt], sfa, sfb);
        }
    }
    int r0 = m16 * 16 + group, r1 = r0 + 8;
    size_t base = (size_t)sk * MPAD * 256;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int n0 = nt * 8 + tid4 * 2;
        if (n0 + 0 < M) { part[base + (size_t)(n0+0)*256 + r0] = acc[nt][0]; part[base + (size_t)(n0+0)*256 + r1] = acc[nt][2]; }
        if (n0 + 1 < M) { part[base + (size_t)(n0+1)*256 + r0] = acc[nt][1]; part[base + (size_t)(n0+1)*256 + r1] = acc[nt][3]; }
    }
    MX_PDL_TRIGGER();
}

template <int MAX_M>
__global__ void __launch_bounds__(256, 2) w8a8_moe_router_s2_topk_kernel(
        const float*     __restrict__ part,     // [8, MAX_M, 256]
        float*           __restrict__ logits,   // optional [M, 256]
        const uint8_t*   __restrict__ gate_base,
        const uint8_t*   __restrict__ up_base,
        const uint8_t*   __restrict__ down_base,
        size_t gate_exp_bytes, size_t up_exp_bytes, size_t down_exp_bytes,
        GGMLType gate_type, GGMLType up_type, GGMLType down_type,
        ExpertGroupTask* __restrict__ groups_out,
        int32_t*         __restrict__ n_groups_out,
        int M, int K_top) {
    int lane = threadIdx.x; // 0..31
    int warp = threadIdx.y; // 0..7
    int tid  = warp * 32 + lane; // 0..255 (1 thread per expert!)

    __shared__ int32_t s_ids[MAX_M][8];
    __shared__ float   s_w[MAX_M][8];

    MX_PDL_WAIT();
    // Phase 1: 8 warps compute Split-K sum + Softmax + Top-K IN PARALLEL!
    #pragma unroll
    for (int t0 = 0; t0 < MAX_M; t0 += 8) {
        int m = t0 + warp;
        if (m < M) {
            float v[8];
            float lmax = -FLT_MAX;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int e = lane + j * 32;
                float s = 0.0f;
                #pragma unroll
                for (int ss = 0; ss < 8; ++ss) s += __ldg(&part[((size_t)ss * MAX_M + m) * 256 + e]);
                if (logits) logits[(size_t)m * 256 + e] = s;
                v[j] = s;
                lmax = fmaxf(lmax, s);
            }
            lmax = mx_warp_reduce_max(lmax);
            float lsum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) { v[j] = expf(v[j] - lmax); lsum += v[j]; }
            lsum = mx_warp_reduce_sum(lsum);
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
                for (int k = 0; k < K_top; ++k) { s_ids[m][k] = sel_id[k]; s_w[m][k] = sel_w[k] * inv_w; }
            }
        }
    }
    __syncthreads();

    if (M == 1) {
        if (tid == 0) *n_groups_out = K_top;
        if (tid < K_top) {
            int exp = s_ids[0][tid];
            ExpertGroupTask g{};
            g.gate_ptr = gate_base + (size_t)exp * gate_exp_bytes;
            g.up_ptr   = up_base   + (size_t)exp * up_exp_bytes;
            g.down_ptr = down_base + (size_t)exp * down_exp_bytes;
            g.gate_type = gate_type; g.up_type = up_type; g.down_type = down_type;
            g.n_toks = 1; g.inter_base = tid; g.exp_id = exp;
            g.tok_idx[0] = 0; g.weight[0] = s_w[0][tid]; g.slot_k[0] = (uint8_t)tid;
            groups_out[tid] = g;
        }
        MX_PDL_TRIGGER();
        return;
    }

    int e = tid;
    if constexpr (MAX_M == 8) {
        uint64_t hit_mask = 0ULL;
        for (int m = 0; m < M; ++m) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < K_top && s_ids[m][k] == e) hit_mask |= (1ULL << (m * 8 + k));
            }
        }
        int nt = __popcll(hit_mask);
        uint32_t m_hi = __ballot_sync(0xFFFFFFFFu, nt >= 2);
        uint32_t m_lo = __ballot_sync(0xFFFFFFFFu, nt == 1);
        __shared__ int32_t s_whi[8], s_wlo[8], s_nt[64], s_ib[64];
        if (lane == 0) { s_whi[warp] = __popc(m_hi); s_wlo[warp] = __popc(m_lo); }
        __syncthreads();

        int hi_off = 0, lo_off = 0, tot_hi = 0, tot_lo = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) { hi_off += s_whi[w]; lo_off += s_wlo[w]; }
            tot_hi += s_whi[w]; tot_lo += s_wlo[w];
        }
        int ng = tot_hi + tot_lo;
        uint32_t below = (1u << lane) - 1u;
        int gi = -1;
        if (nt >= 2)      { gi = hi_off + __popc(m_hi & below);          s_nt[gi] = nt; }
        else if (nt == 1) { gi = tot_hi + lo_off + __popc(m_lo & below); s_nt[gi] = 1;  }
        if (tid == 0) *n_groups_out = ng;
        __syncthreads();

        if (warp == 0) {
            int v0 = (lane < ng) ? s_nt[lane] : 0;
            int s0 = v0;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) { int t = __shfl_up_sync(0xFFFFFFFFu, s0, o); if (lane >= o) s0 += t; }
            if (lane < ng) s_ib[lane] = s0 - v0;
            int tot0 = __shfl_sync(0xFFFFFFFFu, s0, 31);
            int i1 = lane + 32;
            int v1 = (i1 < ng) ? s_nt[i1] : 0;
            int s1 = v1;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) { int t = __shfl_up_sync(0xFFFFFFFFu, s1, o); if (lane >= o) s1 += t; }
            if (i1 < ng) s_ib[i1] = tot0 + s1 - v1;
        }
        __syncthreads();
        MX_PDL_TRIGGER();

        if (gi >= 0) {
            ExpertGroupTask g{};
            g.gate_ptr = gate_base + (size_t)e * gate_exp_bytes;
            g.up_ptr   = up_base   + (size_t)e * up_exp_bytes;
            g.down_ptr = down_base + (size_t)e * down_exp_bytes;
            g.gate_type = gate_type; g.up_type = up_type; g.down_type = down_type;
            g.n_toks = nt; g.inter_base = s_ib[gi]; g.exp_id = e;
            int c = 0;
            while (hit_mask) {
                int bit = __ffsll((long long)hit_mask) - 1;
                hit_mask &= (hit_mask - 1ULL);
                int m = bit >> 3, k = bit & 7;
                g.tok_idx[c] = (uint8_t)m; g.weight[c] = s_w[m][k]; g.slot_k[c] = (uint8_t)k;
                ++c;
            }
            groups_out[gi] = g;
        }
    } else {
        uint64_t hm_lo = 0ULL, hm_hi = 0ULL;
        for (int m = 0; m < M; ++m) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < K_top && s_ids[m][k] == e) {
                    if (m < 8) hm_lo |= (1ULL << (m * 8 + k));
                    else       hm_hi |= (1ULL << ((m - 8) * 8 + k));
                }
            }
        }
        int nt = __popcll(hm_lo) + __popcll(hm_hi);
        uint32_t m_sp = __ballot_sync(0xFFFFFFFFu, nt >= 9);
        uint32_t m_hi = __ballot_sync(0xFFFFFFFFu, nt >= 2 && nt <= 8);
        uint32_t m_lo = __ballot_sync(0xFFFFFFFFu, nt == 1);
        __shared__ int32_t s_wsp[8], s_whi[8], s_wlo[8], s_nt[128], s_ib[128];
        if (lane == 0) { s_wsp[warp] = __popc(m_sp); s_whi[warp] = __popc(m_hi); s_wlo[warp] = __popc(m_lo); }
        __syncthreads();

        int sp_off = 0, hi_off = 0, lo_off = 0, tot_sp = 0, tot_hi = 0, tot_lo = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) { sp_off += s_wsp[w]; hi_off += s_whi[w]; lo_off += s_wlo[w]; }
            tot_sp += s_wsp[w]; tot_hi += s_whi[w]; tot_lo += s_wlo[w];
        }
        int ng = tot_sp * 2 + tot_hi + tot_lo;
        uint32_t below = (1u << lane) - 1u;
        int gi = -1;
        if (nt >= 9) {
            gi = (sp_off + __popc(m_sp & below)) * 2;
            s_nt[gi]     = 8;
            s_nt[gi + 1] = nt - 8;
        } else if (nt >= 2) {
            gi = tot_sp * 2 + hi_off + __popc(m_hi & below);
            s_nt[gi] = nt;
        } else if (nt == 1) {
            gi = tot_sp * 2 + tot_hi + lo_off + __popc(m_lo & below);
            s_nt[gi] = 1;
        }
        if (tid == 0) *n_groups_out = ng;
        __syncthreads();

        if (warp == 0) {
            int running = 0;
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                int idx = blk * 32 + lane;
                int v = (idx < ng) ? s_nt[idx] : 0;
                int sv = v;
                #pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    int tv = __shfl_up_sync(0xFFFFFFFFu, sv, o);
                    if (lane >= o) sv += tv;
                }
                if (idx < ng) s_ib[idx] = running + sv - v;
                running += __shfl_sync(0xFFFFFFFFu, sv, 31);
            }
        }
        __syncthreads();
        MX_PDL_TRIGGER();

        if (gi >= 0) {
            auto make_hdr = [&](int n_t, int ib) {
                ExpertGroupTask g{};
                g.gate_ptr = gate_base + (size_t)e * gate_exp_bytes;
                g.up_ptr   = up_base   + (size_t)e * up_exp_bytes;
                g.down_ptr = down_base + (size_t)e * down_exp_bytes;
                g.gate_type = gate_type; g.up_type = up_type; g.down_type = down_type;
                g.n_toks = n_t; g.inter_base = ib; g.exp_id = e;
                return g;
            };
            ExpertGroupTask g0 = make_hdr(min(nt, 8), s_ib[gi]);
            ExpertGroupTask g1{};
            if (nt >= 9) g1 = make_hdr(nt - 8, s_ib[gi + 1]);
            int c = 0;
            uint64_t hm0 = hm_lo;
            while (hm0) {
                int bit = __ffsll((long long)hm0) - 1; hm0 &= (hm0 - 1ULL);
                int m = bit >> 3, k = bit & 7;
                if (c < 8) { g0.tok_idx[c] = (uint8_t)m; g0.weight[c] = s_w[m][k]; g0.slot_k[c] = (uint8_t)k; }
                else       { g1.tok_idx[c-8] = (uint8_t)m; g1.weight[c-8] = s_w[m][k]; g1.slot_k[c-8] = (uint8_t)k; }
                ++c;
            }
            uint64_t hm1 = hm_hi;
            while (hm1) {
                int bit = __ffsll((long long)hm1) - 1; hm1 &= (hm1 - 1ULL);
                int m = 8 + (bit >> 3), k = bit & 7;
                if (c < 8) { g0.tok_idx[c] = (uint8_t)m; g0.weight[c] = s_w[m][k]; g0.slot_k[c] = (uint8_t)k; }
                else       { g1.tok_idx[c-8] = (uint8_t)m; g1.weight[c-8] = s_w[m][k]; g1.slot_k[c-8] = (uint8_t)k; }
                ++c;
            }
            groups_out[gi] = g0;
            if (nt >= 9) groups_out[gi + 1] = g1;
        }
    }
}

// =========================================================================
// 4. 2-Stage Zero-Barrier SK=16 W8A8 HC Down (M=1..16, NT=1 or 2 -> weights loaded ONCE!)
// =========================================================================
template <int NT>
__global__ void __launch_bounds__(32, 8) w8a8_hc_down_s1_kernel(
        const uint4*    __restrict__ W_q,
        const uint8_t*  __restrict__ W_sf,
        const uint32_t* __restrict__ X_q,  // [NT*8, 2048]
        const uint8_t*  __restrict__ X_sf, // [NT*8, 256]
        float*          __restrict__ part, // [16, NT*8, 272]
        int M, int max_row) {
    constexpr int MPAD = NT * 8;
    int m16 = blockIdx.x, sk = blockIdx.y, lane = threadIdx.x;
    int group = lane >> 2, tid4 = lane & 3;
    int k0 = sk * 16;

    __shared__ uint32_t sm_xq[16][MPAD][8]; // 4 KB or 8 KB
    __shared__ uint8_t  sm_xsf[16][MPAD];   // 128 B or 256 B

    MX_PDL_WAIT();
    for (int i = lane; i < M * 128; i += 32) {
        int t = i >> 7, rem = i & 127;
        sm_xq[rem >> 3][t][rem & 7] = __ldg(X_q + (size_t)t * 2048 + k0 * 8 + rem);
    }
    for (int i = lane; i < 16 * MPAD; i += 32) {
        int t = i % MPAD, kl = i / MPAD;
        sm_xsf[kl][t] = (t < M) ? __ldg(X_sf + (size_t)t * 256 + k0 + kl) : 0u;
    }
    __syncwarp();

    const uint4*   wq = W_q  + ((size_t)m16 * 256 + k0) * 32 + lane;
    const uint8_t* ws = W_sf + ((size_t)m16 * 256 + k0) * 16 + group * 2 + (tid4 & 1);
    float acc[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) { acc[nt][0] = 0; acc[nt][1] = 0; acc[nt][2] = 0; acc[nt][3] = 0; }
    #pragma unroll 4
    for (int kl = 0; kl < 16; ++kl) {
        uint4 a4 = __ldg(wq + kl * 32);
        uint32_t sfa = (tid4 < 2) ? (uint32_t)__ldg(ws + kl * 16) : 0u;
        uint32_t a[4] = { a4.x, a4.y, a4.z, a4.w };
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int gtok = nt * 8 + group;
            uint32_t b[2] = { sm_xq[kl][gtok][tid4], sm_xq[kl][gtok][4 + tid4] };
            uint32_t sfb  = (tid4 == 0) ? (uint32_t)sm_xsf[kl][gtok] : 0u;
            mma_w8a8_m16n8k32(acc[nt], a, b, acc[nt], sfa, sfb);
        }
    }
    int r0 = m16 * 16 + group, r1 = r0 + 8;
    size_t base = (size_t)sk * MPAD * 272;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int n0 = nt * 8 + tid4 * 2;
        if (r0 < max_row) {
            if (n0 + 0 < M) part[base + (size_t)(n0+0)*272 + r0] = acc[nt][0];
            if (n0 + 1 < M) part[base + (size_t)(n0+1)*272 + r0] = acc[nt][1];
        }
        if (r1 < max_row) {
            if (n0 + 0 < M) part[base + (size_t)(n0+0)*272 + r1] = acc[nt][2];
            if (n0 + 1 < M) part[base + (size_t)(n0+1)*272 + r1] = acc[nt][3];
        }
    }
    MX_PDL_TRIGGER();
}

__global__ void w8a8_hc_down_s2_kernel(
        const float* __restrict__ part, // [16, stride_m, 272]
        float*       __restrict__ lo_f32,
        float*       __restrict__ inject,
        float scale, int max_row, int stride_m) {
    int t   = blockIdx.x;
    int row = threadIdx.x;
    if (row >= max_row) return;
    MX_PDL_WAIT();
    float sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < 16; ++s) sum += __ldg(&part[((size_t)s * stride_m + t) * 272 + row]);
    float v = sum * scale;
    if (row < 256)        lo_f32[(size_t)t * 256 + row] = v / (1.0f + expf(-v));
    else if (inject)      inject[(size_t)t * 4 + (row - 256)] = v;
    MX_PDL_TRIGGER();
}

// =========================================================================
// 5. W8A8 HC Up + Pre-Gated Combine (M=1..16, NT=1 or 2 -> weights loaded ONCE!)
// =========================================================================
template <int NT>
__global__ void __launch_bounds__(256, 4) w8a8_hc_up_pre_gated_kernel(
        const uint4*   __restrict__ W_q,     // [512, 8, 32] uint4 (row = d*4 + c, K=256 = 8*32)
        const uint8_t* __restrict__ W_sf,    // [512, 8, 16] ue8m0
        const float*   __restrict__ lo_f32,  // [M, 256]
        const float*   __restrict__ xn,      // [M, 4, 2048]
        float*         __restrict__ cur_f32, // [M, 2048]
        uint32_t*      __restrict__ cur_mxq, // optional [MPAD, 512]
        uint8_t*       __restrict__ cur_mxs, // optional [MPAD, 64]
        block_q8_1*    __restrict__ cur_q8,  // optional [M, 64]
        uint32_t*      __restrict__ cur_nvq, // optional [MPAD, 256] inline NVFP4!
        uint8_t*       __restrict__ cur_nvsf,// optional [MPAD, 128]
        float*         __restrict__ cur_nvs, // optional [MPAD]
        int M) {
    constexpr int K32 = 8;
    constexpr int MPAD = NT * 8;
    int warp  = threadIdx.y; // 0..7
    int lane  = threadIdx.x;
    int group = lane >> 2, tid4 = lane & 3;

    __shared__ uint32_t sm_xq[K32][MPAD][8]; // 2 KB or 4 KB
    __shared__ uint8_t  sm_xsf[K32][MPAD];   // 64 B or 128 B
    __shared__ float    sm_cur[MPAD][32];    // 1 KB or 2 KB

    MX_PDL_WAIT();
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int t = nt * 8 + warp;
        if (t < M) {
            const float* lp = lo_f32 + (size_t)t * 256;
            #pragma unroll
            for (int k = 0; k < K32; ++k) {
                float v = __ldg(lp + k * 32 + lane);
                warp_store_mxfp8(v, sm_xq[k][t], &sm_xsf[k][t], lane);
            }
        } else if (lane < K32) {
            sm_xsf[lane][t] = 0u;
        }
    }
    __syncthreads();

    int m16 = blockIdx.x * 8 + warp;
    const uint4*   wq = W_q  + (size_t)m16 * K32 * 32 + lane;
    const uint8_t* ws = W_sf + (size_t)m16 * K32 * 16 + group * 2 + (tid4 & 1);
    float acc[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) { acc[nt][0] = 0; acc[nt][1] = 0; acc[nt][2] = 0; acc[nt][3] = 0; }
    #pragma unroll
    for (int k = 0; k < K32; ++k) {
        uint4 a4 = __ldg(wq + k * 32);
        uint32_t sfa = (tid4 < 2) ? (uint32_t)__ldg(ws + k * 16) : 0u;
        uint32_t a[4] = { a4.x, a4.y, a4.z, a4.w };
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int gtok = nt * 8 + group;
            uint32_t b[2] = { sm_xq[k][gtok][tid4], sm_xq[k][gtok][4 + tid4] };
            uint32_t sfb  = (tid4 == 0) ? (uint32_t)sm_xsf[k][gtok] : 0u;
            mma_w8a8_m16n8k32(acc[nt], a, b, acc[nt], sfa, sfb);
        }
    }

    int c = group & 3;
    int d0 = m16 * 4 + (group >> 2), d1 = d0 + 2;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int n0 = nt * 8 + tid4 * 2;
        float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
        if (n0 + 0 < M) {
            c00 = __ldg(&xn[((size_t)(n0 + 0) * 4 + c) * 2048 + d0]) / (1.0f + expf(-acc[nt][0]));
            c10 = __ldg(&xn[((size_t)(n0 + 0) * 4 + c) * 2048 + d1]) / (1.0f + expf(-acc[nt][2]));
        }
        if (n0 + 1 < M) {
            c01 = __ldg(&xn[((size_t)(n0 + 1) * 4 + c) * 2048 + d0]) / (1.0f + expf(-acc[nt][1]));
            c11 = __ldg(&xn[((size_t)(n0 + 1) * 4 + c) * 2048 + d1]) / (1.0f + expf(-acc[nt][3]));
        }
        c00 += __shfl_xor_sync(0xFFFFFFFFu, c00, 8); c00 += __shfl_xor_sync(0xFFFFFFFFu, c00, 4);
        c01 += __shfl_xor_sync(0xFFFFFFFFu, c01, 8); c01 += __shfl_xor_sync(0xFFFFFFFFu, c01, 4);
        c10 += __shfl_xor_sync(0xFFFFFFFFu, c10, 8); c10 += __shfl_xor_sync(0xFFFFFFFFu, c10, 4);
        c11 += __shfl_xor_sync(0xFFFFFFFFu, c11, 8); c11 += __shfl_xor_sync(0xFFFFFFFFu, c11, 4);

        if (c == 0) {
            int dl0 = warp * 4 + (group >> 2), dl1 = dl0 + 2;
            sm_cur[n0 + 0][dl0] = c00 * 0.25f; sm_cur[n0 + 1][dl0] = c01 * 0.25f;
            sm_cur[n0 + 0][dl1] = c10 * 0.25f; sm_cur[n0 + 1][dl1] = c11 * 0.25f;
        }
    }
    __syncthreads();

    int blk32 = blockIdx.x;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int t = nt * 8 + warp;
        if (t < M) {
            float v = sm_cur[t][lane];
            if (cur_f32) cur_f32[(size_t)t * 2048 + blk32 * 32 + lane] = v;
            if (cur_mxq && cur_mxs) warp_store_mxfp8(v, cur_mxq + (size_t)t * 512 + blk32 * 8, cur_mxs + (size_t)t * 64 + blk32, lane);
            if (cur_q8) mx_warp_store_q8_1(v, &cur_q8[(size_t)t * 64 + blk32], lane);
        } else if (cur_mxs && lane == 0) {
            cur_mxs[(size_t)t * 64 + blk32] = 0u;
        }
        if (cur_nvq && cur_nvsf) {
            constexpr float S_HC = 0.0078125f;
            if (lane < 2) {
                int b = lane;
                int blk16 = blk32 * 2 + b;
                if (t < M) {
                    float v16[16];
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) v16[i] = sm_cur[t][b * 16 + i];
                    uint32_t q0, q1; uint8_t sf_b;
                    mx_quant16_to_nvfp4(v16, S_HC, q0, q1, sf_b);
                    cur_nvq[(size_t)t * 256 + blk16 * 2 + 0] = q0;
                    cur_nvq[(size_t)t * 256 + blk16 * 2 + 1] = q1;
                    cur_nvsf[(size_t)t * 128 + blk16] = sf_b;
                } else {
                    cur_nvq[(size_t)t * 256 + blk16 * 2 + 0] = 0u;
                    cur_nvq[(size_t)t * 256 + blk16 * 2 + 1] = 0u;
                    cur_nvsf[(size_t)t * 128 + blk16] = 0u;
                }
            }
            if (blk32 == 0 && lane == 0 && cur_nvs) {
                cur_nvs[t] = (t < M) ? S_HC : 0.0f;
            }
        }
    }
    MX_PDL_TRIGGER();
}

// Split-K=8 W8A8 Linear Forward for K=2048, N<=512 (M=1..16!)
__device__ static unsigned int g_w8_lin2k_ctr[64];

template <int NT>
__global__ void __launch_bounds__(32, 8) w8a8_linear_2k_splitk8_kernel(
        const uint4*    __restrict__ W_q,
        const uint8_t*  __restrict__ W_sf,
        const uint32_t* __restrict__ X_q,
        const uint8_t*  __restrict__ X_sf,
        float*          __restrict__ part, // [8, MPAD, 512]
        float*          __restrict__ Y,
        int M, int N) {
    constexpr int SK = 8, MPAD = NT * 8;
    int m16 = blockIdx.x, sk = blockIdx.y, lane = threadIdx.x;
    int group = lane >> 2, tid4 = lane & 3;
    int k0 = sk * 8;

    __shared__ uint32_t sm_xq[8][MPAD][8];
    __shared__ uint8_t  sm_xsf[8][MPAD];
    MX_PDL_WAIT();
    for (int i = lane; i < M * 64; i += 32) {
        int t = i >> 6, rem = i & 63;
        sm_xq[rem >> 3][t][rem & 7] = __ldg(X_q + (size_t)t * 512 + k0 * 8 + rem);
    }
    for (int i = lane; i < MPAD * 8; i += 32) {
        int t = i % MPAD, kl = i / MPAD;
        sm_xsf[kl][t] = (t < M) ? __ldg(X_sf + (size_t)t * 64 + k0 + kl) : 0u;
    }
    __syncwarp();

    const uint4*   wq = W_q  + ((size_t)m16 * 64 + k0) * 32 + lane;
    const uint8_t* ws = W_sf + ((size_t)m16 * 64 + k0) * 16 + group * 2 + (tid4 & 1);
    float acc[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) { acc[nt][0] = 0; acc[nt][1] = 0; acc[nt][2] = 0; acc[nt][3] = 0; }
    #pragma unroll
    for (int kl = 0; kl < 8; ++kl) {
        uint4 a4 = __ldg(wq + kl * 32);
        uint32_t sfa = (tid4 < 2) ? (uint32_t)__ldg(ws + kl * 16) : 0u;
        uint32_t a[4] = { a4.x, a4.y, a4.z, a4.w };
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int gtok = nt * 8 + group;
            uint32_t b[2] = { sm_xq[kl][gtok][tid4], sm_xq[kl][gtok][4 + tid4] };
            uint32_t sfb  = (tid4 == 0) ? (uint32_t)sm_xsf[kl][gtok] : 0u;
            mma_w8a8_m16n8k32(acc[nt], a, b, acc[nt], sfa, sfb);
        }
    }
    int r0 = m16 * 16 + group, r1 = r0 + 8;
    size_t base = (size_t)sk * MPAD * 512;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int n0 = nt * 8 + tid4 * 2;
        if (r0 < N) {
            if (n0 + 0 < M) part[base + (size_t)(n0+0)*512 + r0] = acc[nt][0];
            if (n0 + 1 < M) part[base + (size_t)(n0+1)*512 + r0] = acc[nt][1];
        }
        if (r1 < N) {
            if (n0 + 0 < M) part[base + (size_t)(n0+0)*512 + r1] = acc[nt][2];
            if (n0 + 1 < M) part[base + (size_t)(n0+1)*512 + r1] = acc[nt][3];
        }
    }
    __syncwarp();
    int is_last = 0;
    if (lane == 0) {
        __threadfence();
        unsigned int d = atomicAdd(&g_w8_lin2k_ctr[m16], 1u) + 1u;
        if (d == (unsigned int)SK) { g_w8_lin2k_ctr[m16] = 0u; is_last = 1; }
    }
    is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
    if (!is_last) return;

    if (lane < 16) {
        int row = m16 * 16 + lane;
        if (row < N) {
            for (int t = 0; t < M; ++t) {
                float s = 0.0f;
                #pragma unroll
                for (int ss = 0; ss < SK; ++ss) s += mx_ld_cg_f32(&part[((size_t)ss * MPAD + t) * 512 + row]);
                Y[(size_t)t * N + row] = s;
            }
        }
    }
    MX_PDL_TRIGGER();
}

// High-precision W8A8 Linear Forward for K=2048 (M=1..16!)
template <int WARPS, int NT>
__global__ void __launch_bounds__(WARPS * 32, 4) w8a8_linear_2k_kernel(
        const uint4*    __restrict__ W_q,
        const uint8_t*  __restrict__ W_sf,
        const uint32_t* __restrict__ X_q,
        const uint8_t*  __restrict__ X_sf,
        float*          __restrict__ Y,
        int M, int N) {
    constexpr int K32 = 64, K4 = 512, MPAD = NT * 8;
    int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    int group = lane >> 2, tid4 = lane & 3;
    __shared__ uint32_t sm_xq[K32][MPAD][8];
    __shared__ uint8_t  sm_xsf[K32][MPAD];
    MX_PDL_WAIT();
    for (int i = tid; i < M * K4; i += WARPS * 32) {
        int tok = i >> 9, k4 = i & 511;
        sm_xq[k4 >> 3][tok][k4 & 7] = __ldg(X_q + i);
    }
    for (int i = tid; i < MPAD * K32; i += WARPS * 32) {
        int tok = i >> 6, k32 = i & 63;
        sm_xsf[k32][tok] = (tok < M) ? __ldg(X_sf + i) : 0u;
    }
    __syncthreads();
    int m16 = blockIdx.x * WARPS + warp;
    if (m16 * 16 >= N) return;
    const uint4*   wq = W_q  + (size_t)m16 * K32 * 32 + lane;
    const uint8_t* ws = W_sf + (size_t)m16 * K32 * 16 + group * 2 + (tid4 & 1);
    float acc[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) { acc[nt][0] = 0; acc[nt][1] = 0; acc[nt][2] = 0; acc[nt][3] = 0; }
    #pragma unroll 4
    for (int k32 = 0; k32 < K32; ++k32) {
        uint4 a4 = __ldg(wq + k32 * 32);
        uint32_t sfa = (tid4 < 2) ? (uint32_t)__ldg(ws + k32 * 16) : 0u;
        uint32_t a[4] = { a4.x, a4.y, a4.z, a4.w };
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int gtok = nt * 8 + group;
            uint32_t b[2] = { sm_xq[k32][gtok][tid4], sm_xq[k32][gtok][4 + tid4] };
            uint32_t sfb  = (tid4 == 0) ? (uint32_t)sm_xsf[k32][gtok] : 0u;
            mma_w8a8_m16n8k32(acc[nt], a, b, acc[nt], sfa, sfb);
        }
    }
    int r0 = m16 * 16 + group, r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int n0 = nt * 8 + tid4 * 2;
        if (r0 < N) {
            if (n0 + 0 < M) Y[(size_t)(n0+0) * N + r0] = acc[nt][0];
            if (n0 + 1 < M) Y[(size_t)(n0+1) * N + r0] = acc[nt][1];
        }
        if (r1 < N) {
            if (n0 + 0 < M) Y[(size_t)(n0+0) * N + r1] = acc[nt][2];
            if (n0 + 1 < M) Y[(size_t)(n0+1) * N + r1] = acc[nt][3];
        }
    }
    MX_PDL_TRIGGER();
}

// =========================================================================
// 6. General W4A8 Linear Forward + Split-K=4 for K=4096 (M=1..16, weights loaded ONCE!)
// =========================================================================
template <int WARPS, int K_DIM, int NT>
__global__ void __launch_bounds__(WARPS * 32, 2) w4a8_linear_kernel(
        const uint4*    __restrict__ W_q,
        const uint16_t* __restrict__ W_sf,
        const uint32_t* __restrict__ X_q,
        const uint8_t*  __restrict__ X_sf,
        float*          __restrict__ Y,
        int M, int N) {
    constexpr int K64 = K_DIM / 64, K32 = K_DIM / 32, K4 = K_DIM / 4, MPAD = NT * 8;
    int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    int group = lane >> 2, tid4 = lane & 3;

    __shared__ uint32_t sm_xq[K32][MPAD][8]; // 16 KB (NT=1) or 32 KB (NT=2)
    __shared__ uint8_t  sm_xsf[K32][MPAD];   // 512 B or 1 KB

    MX_PDL_WAIT();
    for (int i = tid; i < M * K4; i += WARPS * 32) {
        int tok = i / K4, k4 = i % K4;
        sm_xq[k4 >> 3][tok][k4 & 7] = __ldg(X_q + i);
    }
    for (int i = tid; i < MPAD * K32; i += WARPS * 32) {
        int tok = i / K32, k32 = i % K32;
        sm_xsf[k32][tok] = (tok < M) ? __ldg(X_sf + i) : 0u;
    }
    __syncthreads();

    int m16 = blockIdx.x * WARPS + warp;
    if (m16 * 16 >= N) return;
    const uint4*    wq = W_q  + (size_t)m16 * K64 * 32 + lane;
    const uint16_t* ws = W_sf + (size_t)m16 * K64 * 16 + group * 2 + (tid4 & 1);
    float acc[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) { acc[nt][0] = 0; acc[nt][1] = 0; acc[nt][2] = 0; acc[nt][3] = 0; }
    #pragma unroll 4
    for (int k64 = 0; k64 < K64; ++k64) {
        uint4 w4 = __ldg(wq + k64 * 32);
        uint32_t sfa2 = (tid4 < 2) ? (uint32_t)__ldg(ws + k64 * 16) : 0u;
        uint32_t a0[4] = { (w4.x & 0x0F0F0F0Fu) << 2, (w4.y & 0x0F0F0F0Fu) << 2,
                           (w4.z & 0x0F0F0F0Fu) << 2, (w4.w & 0x0F0F0F0Fu) << 2 };
        uint32_t a1[4] = { (w4.x & 0xF0F0F0F0u) >> 2, (w4.y & 0xF0F0F0F0u) >> 2,
                           (w4.z & 0xF0F0F0F0u) >> 2, (w4.w & 0xF0F0F0F0u) >> 2 };
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int gtok = nt * 8 + group;
            uint32_t b0[2] = { sm_xq[k64*2][gtok][tid4], sm_xq[k64*2][gtok][4 + tid4] };
            uint32_t sfb0  = (tid4 == 0) ? (uint32_t)sm_xsf[k64*2][gtok] : 0u;
            mma_w4a8_m16n8k32(acc[nt], a0, b0, acc[nt], sfa2 & 0xFFu, sfb0);
            uint32_t b1[2] = { sm_xq[k64*2+1][gtok][tid4], sm_xq[k64*2+1][gtok][4 + tid4] };
            uint32_t sfb1  = (tid4 == 0) ? (uint32_t)sm_xsf[k64*2+1][gtok] : 0u;
            mma_w4a8_m16n8k32(acc[nt], a1, b1, acc[nt], sfa2 >> 8, sfb1);
        }
    }
    int r0 = m16 * 16 + group, r1 = r0 + 8;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int n0 = nt * 8 + tid4 * 2;
        if (r0 < N) {
            if (n0 + 0 < M) Y[(size_t)(n0+0) * N + r0] = acc[nt][0];
            if (n0 + 1 < M) Y[(size_t)(n0+1) * N + r0] = acc[nt][1];
        }
        if (r1 < N) {
            if (n0 + 0 < M) Y[(size_t)(n0+0) * N + r1] = acc[nt][2];
            if (n0 + 1 < M) Y[(size_t)(n0+1) * N + r1] = acc[nt][3];
        }
    }
    MX_PDL_TRIGGER();
}

// Split-K=4 W4A8 Linear for K=4096 (M=1..16, weights loaded ONCE!)
__device__ static unsigned int g_w4_sk_ctr[128];

template <int NT>
__global__ void __launch_bounds__(64, 4) w4a8_linear_4k_splitk4_kernel(
        const uint4*    __restrict__ W_q,   // [128, 64, 32]
        const uint16_t* __restrict__ W_sf,  // [128, 64, 16]
        const uint32_t* __restrict__ X_q,   // [MPAD, 1024]
        const uint8_t*  __restrict__ X_sf,  // [MPAD, 128]
        float*          __restrict__ part,  // [4, MPAD, 2048]
        float*          __restrict__ Y,     // [M, 2048]
        int M) {
    constexpr int SK = 4, K64_PER = 16, MPAD = NT * 8;
    int bx = blockIdx.x, sk = blockIdx.y;
    int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    int group = lane >> 2, tid4 = lane & 3;
    int k0 = sk * K64_PER;

    __shared__ uint32_t sm_xq[32][MPAD][8]; // 8 KB or 16 KB
    __shared__ uint8_t  sm_xsf[32][MPAD];   // 256 B or 512 B
    MX_PDL_WAIT();
    for (int i = tid; i < M * 256; i += 64) {
        int tok = i >> 8, k4 = i & 255;
        sm_xq[k4 >> 3][tok][k4 & 7] = __ldg(X_q + (size_t)tok * 1024 + k0 * 16 + k4);
    }
    for (int i = tid; i < MPAD * 32; i += 64) {
        int tok = i >> 5, kl = i & 31;
        sm_xsf[kl][tok] = (tok < M) ? __ldg(X_sf + (size_t)tok * 128 + k0 * 2 + kl) : 0u;
    }
    __syncthreads();

    int m16 = bx * 2 + warp;
    const uint4*    wq = W_q  + ((size_t)m16 * 64 + k0) * 32 + lane;
    const uint16_t* ws = W_sf + ((size_t)m16 * 64 + k0) * 16 + group * 2 + (tid4 & 1);
    float acc[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) { acc[nt][0] = 0; acc[nt][1] = 0; acc[nt][2] = 0; acc[nt][3] = 0; }
    #pragma unroll 4
    for (int kl = 0; kl < K64_PER; ++kl) {
        uint4 w4 = __ldg(wq + kl * 32);
        uint32_t sfa2 = (tid4 < 2) ? (uint32_t)__ldg(ws + kl * 16) : 0u;
        uint32_t a0[4] = { (w4.x & 0x0F0F0F0Fu) << 2, (w4.y & 0x0F0F0F0Fu) << 2,
                           (w4.z & 0x0F0F0F0Fu) << 2, (w4.w & 0x0F0F0F0Fu) << 2 };
        uint32_t a1[4] = { (w4.x & 0xF0F0F0F0u) >> 2, (w4.y & 0xF0F0F0F0u) >> 2,
                           (w4.z & 0xF0F0F0F0u) >> 2, (w4.w & 0xF0F0F0F0u) >> 2 };
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int gtok = nt * 8 + group;
            uint32_t b0[2] = { sm_xq[kl*2][gtok][tid4], sm_xq[kl*2][gtok][4 + tid4] };
            uint32_t sfb0  = (tid4 == 0) ? (uint32_t)sm_xsf[kl*2][gtok] : 0u;
            mma_w4a8_m16n8k32(acc[nt], a0, b0, acc[nt], sfa2 & 0xFFu, sfb0);
            uint32_t b1[2] = { sm_xq[kl*2+1][gtok][tid4], sm_xq[kl*2+1][gtok][4 + tid4] };
            uint32_t sfb1  = (tid4 == 0) ? (uint32_t)sm_xsf[kl*2+1][gtok] : 0u;
            mma_w4a8_m16n8k32(acc[nt], a1, b1, acc[nt], sfa2 >> 8, sfb1);
        }
    }
    int r0 = m16 * 16 + group, r1 = r0 + 8;
    size_t base = (size_t)sk * MPAD * 2048;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int n0 = nt * 8 + tid4 * 2;
        if (n0 + 0 < M) { part[base + (size_t)(n0+0)*2048 + r0] = acc[nt][0]; part[base + (size_t)(n0+0)*2048 + r1] = acc[nt][2]; }
        if (n0 + 1 < M) { part[base + (size_t)(n0+1)*2048 + r0] = acc[nt][1]; part[base + (size_t)(n0+1)*2048 + r1] = acc[nt][3]; }
    }
    __syncthreads();
    __shared__ int s_last;
    if (tid == 0) {
        __threadfence();
        unsigned int d = atomicAdd(&g_w4_sk_ctr[bx], 1u) + 1u;
        s_last = (d == (unsigned int)SK) ? 1 : 0;
        if (d == (unsigned int)SK) g_w4_sk_ctr[bx] = 0u;
    }
    __syncthreads();
    if (!s_last) return;
    if (tid < 32) {
        int r = bx * 32 + tid;
        for (int t = 0; t < M; ++t) {
            float s = mx_ld_cg_f32(&part[((size_t)0*MPAD+t)*2048 + r])
                    + mx_ld_cg_f32(&part[((size_t)1*MPAD+t)*2048 + r])
                    + mx_ld_cg_f32(&part[((size_t)2*MPAD+t)*2048 + r])
                    + mx_ld_cg_f32(&part[((size_t)3*MPAD+t)*2048 + r]);
            Y[(size_t)t * 2048 + r] = s;
        }
    }
    MX_PDL_TRIGGER();
}

// Pure Split-K=6 W4A8 Linear for DFlash2 w_down (2048 x 6144 -> [6, M, 2048] partial, ZERO barrier!)
__global__ void __launch_bounds__(64, 6) w4a8_linear_6k_splitk6_part_kernel(
        const uint4*    __restrict__ W_q,    // [128, 96, 32]
        const uint16_t* __restrict__ W_sf,   // [128, 96, 16]
        const uint32_t* __restrict__ X_q,    // [8, 1536]
        const uint8_t*  __restrict__ X_sf,   // [8, 192]
        float*          __restrict__ Y_part, // [6, M, 2048]
        int M) {
    constexpr int K64_PER = 16; // 1024 elems/split (96 / 6 = 16!)
    int bx = blockIdx.x; // 0..63 (32 rows/CTA = 2 warps)
    int sk = blockIdx.y; // 0..5
    int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    int group = lane >> 2, tid4 = lane & 3;
    int k0 = sk * K64_PER;

    __shared__ uint32_t sm_xq[32][8][8]; // 8 KB
    __shared__ uint8_t  sm_xsf[32][8];   // 256 B
    MX_PDL_WAIT();
    for (int i = tid; i < M * 256; i += 64) {
        int tok = i >> 8, k4 = i & 255;
        sm_xq[k4 >> 3][tok][k4 & 7] = __ldg(X_q + (size_t)tok * 1536 + k0 * 16 + k4);
    }
    for (int i = tid; i < 8 * 32; i += 64) {
        int tok = i >> 5, kl = i & 31;
        sm_xsf[kl][tok] = (tok < M) ? __ldg(X_sf + (size_t)tok * 192 + k0 * 2 + kl) : 0u;
    }
    __syncthreads();

    int m16 = bx * 2 + warp;
    const uint4*    wq = W_q  + ((size_t)m16 * 96 + k0) * 32 + lane;
    const uint16_t* ws = W_sf + ((size_t)m16 * 96 + k0) * 16 + group * 2 + (tid4 & 1);
    float acc[4] = {0,0,0,0};
    #pragma unroll 4
    for (int kl = 0; kl < K64_PER; ++kl) {
        uint4 w4 = __ldg(wq + kl * 32);
        uint32_t sfa2 = (tid4 < 2) ? (uint32_t)__ldg(ws + kl * 16) : 0u;
        uint32_t a0[4] = { (w4.x & 0x0F0F0F0Fu) << 2, (w4.y & 0x0F0F0F0Fu) << 2,
                           (w4.z & 0x0F0F0F0Fu) << 2, (w4.w & 0x0F0F0F0Fu) << 2 };
        uint32_t b0[2] = { sm_xq[kl*2][group][tid4], sm_xq[kl*2][group][4 + tid4] };
        uint32_t sfb0  = (tid4 == 0) ? (uint32_t)sm_xsf[kl*2][group] : 0u;
        mma_w4a8_m16n8k32(acc, a0, b0, acc, sfa2 & 0xFFu, sfb0);
        uint32_t a1[4] = { (w4.x & 0xF0F0F0F0u) >> 2, (w4.y & 0xF0F0F0F0u) >> 2,
                           (w4.z & 0xF0F0F0F0u) >> 2, (w4.w & 0xF0F0F0F0u) >> 2 };
        uint32_t b1[2] = { sm_xq[kl*2+1][group][tid4], sm_xq[kl*2+1][group][4 + tid4] };
        uint32_t sfb1  = (tid4 == 0) ? (uint32_t)sm_xsf[kl*2+1][group] : 0u;
        mma_w4a8_m16n8k32(acc, a1, b1, acc, sfa2 >> 8, sfb1);
    }
    int r0 = m16 * 16 + group, r1 = r0 + 8, n0 = tid4 * 2;
    size_t sk_off = (size_t)sk * M * 2048;
    if (n0 + 0 < M) { Y_part[sk_off + (size_t)(n0+0)*2048 + r0] = acc[0]; Y_part[sk_off + (size_t)(n0+0)*2048 + r1] = acc[2]; }
    if (n0 + 1 < M) { Y_part[sk_off + (size_t)(n0+1)*2048 + r0] = acc[1]; Y_part[sk_off + (size_t)(n0+1)*2048 + r1] = acc[3]; }
    MX_PDL_TRIGGER();
}

// Fused W4A8 Gate+Up + SiLU + Inline MXFP8 Quant (M=1..16, NT=1 or 2 -> weights loaded ONCE!)
template <int NT>
__global__ void __launch_bounds__(64, 2) w4a8_shexp_gate_up_silu_quant_kernel(
        const uint4*    __restrict__ W_q,      // [2*inter/16, 32, 32] paired Gate+Up
        const uint16_t* __restrict__ W_sf,     // [2*inter/16, 32, 16]
        const uint32_t* __restrict__ X_q,      // [MPAD, 512]
        const uint8_t*  __restrict__ X_sf,     // [MPAD, 64]
        uint32_t*       __restrict__ inter_q,  // [MPAD, inter/4]
        uint8_t*        __restrict__ inter_sf, // [MPAD, inter/32]
        int M, int inter_dim) {
    constexpr int K64 = 32, K32 = 64, MPAD = NT * 8;
    int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    int group = lane >> 2, tid4 = lane & 3;

    __shared__ uint32_t sm_xq[K32][MPAD][8]; // 16 KB or 32 KB
    __shared__ uint8_t  sm_xsf[K32][MPAD];   // 512 B or 1 KB
    __shared__ float    sm_act[MPAD][32];    // 1 KB or 2 KB

    MX_PDL_WAIT();
    for (int i = tid; i < M * 512; i += 64) {
        int tok = i >> 9, k4 = i & 511;
        sm_xq[k4 >> 3][tok][k4 & 7] = __ldg(X_q + i);
    }
    for (int i = tid; i < MPAD * K32; i += 64) {
        int tok = i >> 6, k32 = i & 63;
        sm_xsf[k32][tok] = (tok < M) ? __ldg(X_sf + i) : 0u;
    }
    __syncthreads();

    int m16 = blockIdx.x * 2 + warp;
    int tg = m16 * 2 + 0, tu = m16 * 2 + 1;
    const uint4*    wq_g = W_q  + (size_t)tg * K64 * 32 + lane;
    const uint16_t* ws_g = W_sf + (size_t)tg * K64 * 16 + group * 2 + (tid4 & 1);
    const uint4*    wq_u = W_q  + (size_t)tu * K64 * 32 + lane;
    const uint16_t* ws_u = W_sf + (size_t)tu * K64 * 16 + group * 2 + (tid4 & 1);

    float ag[NT][4], au[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        ag[nt][0]=0; ag[nt][1]=0; ag[nt][2]=0; ag[nt][3]=0;
        au[nt][0]=0; au[nt][1]=0; au[nt][2]=0; au[nt][3]=0;
    }
    #pragma unroll 4
    for (int k64 = 0; k64 < K64; ++k64) {
        uint4 wg4 = __ldg(wq_g + k64 * 32);
        uint32_t sfg = (tid4 < 2) ? (uint32_t)__ldg(ws_g + k64 * 16) : 0u;
        uint32_t ag0[4] = { (wg4.x & 0x0F0F0F0Fu) << 2, (wg4.y & 0x0F0F0F0Fu) << 2,
                            (wg4.z & 0x0F0F0F0Fu) << 2, (wg4.w & 0x0F0F0F0Fu) << 2 };
        uint32_t ag1[4] = { (wg4.x & 0xF0F0F0F0u) >> 2, (wg4.y & 0xF0F0F0F0u) >> 2,
                            (wg4.z & 0xF0F0F0F0u) >> 2, (wg4.w & 0xF0F0F0F0u) >> 2 };

        uint4 wu4 = __ldg(wq_u + k64 * 32);
        uint32_t sfu = (tid4 < 2) ? (uint32_t)__ldg(ws_u + k64 * 16) : 0u;
        uint32_t au0[4] = { (wu4.x & 0x0F0F0F0Fu) << 2, (wu4.y & 0x0F0F0F0Fu) << 2,
                            (wu4.z & 0x0F0F0F0Fu) << 2, (wu4.w & 0x0F0F0F0Fu) << 2 };
        uint32_t au1[4] = { (wu4.x & 0xF0F0F0F0u) >> 2, (wu4.y & 0xF0F0F0F0u) >> 2,
                            (wu4.z & 0xF0F0F0F0u) >> 2, (wu4.w & 0xF0F0F0F0u) >> 2 };

        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            int gtok = nt * 8 + group;
            uint32_t b0[2] = { sm_xq[k64*2][gtok][tid4], sm_xq[k64*2][gtok][4 + tid4] };
            uint32_t sfb0  = (tid4 == 0) ? (uint32_t)sm_xsf[k64*2][gtok] : 0u;
            uint32_t b1[2] = { sm_xq[k64*2+1][gtok][tid4], sm_xq[k64*2+1][gtok][4 + tid4] };
            uint32_t sfb1  = (tid4 == 0) ? (uint32_t)sm_xsf[k64*2+1][gtok] : 0u;
            mma_w4a8_m16n8k32(ag[nt], ag0, b0, ag[nt], sfg & 0xFFu, sfb0);
            mma_w4a8_m16n8k32(ag[nt], ag1, b1, ag[nt], sfg >> 8,    sfb1);
            mma_w4a8_m16n8k32(au[nt], au0, b0, au[nt], sfu & 0xFFu, sfb0);
            mma_w4a8_m16n8k32(au[nt], au1, b1, au[nt], sfu >> 8,    sfb1);
        }
    }

    auto smul = [](float gv, float uv) -> float { return (gv / (1.0f + expf(-gv))) * uv; };
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        int n0 = nt * 8 + tid4 * 2;
        sm_act[n0 + 0][warp * 16 + group + 0] = smul(ag[nt][0], au[nt][0]);
        sm_act[n0 + 1][warp * 16 + group + 0] = smul(ag[nt][1], au[nt][1]);
        sm_act[n0 + 0][warp * 16 + group + 8] = smul(ag[nt][2], au[nt][2]);
        sm_act[n0 + 1][warp * 16 + group + 8] = smul(ag[nt][3], au[nt][3]);
    }
    __syncthreads();

    int blk32 = blockIdx.x;
    int inter4 = inter_dim >> 2, inter32 = inter_dim >> 5;
    for (int t = warp; t < MPAD; t += 2) {
        if (t < M) {
            float v = sm_act[t][lane];
            warp_store_mxfp8(v, inter_q + (size_t)t * inter4 + blk32 * 8, inter_sf + (size_t)t * inter32 + blk32, lane);
        } else if (lane == 0) {
            inter_sf[(size_t)t * inter32 + blk32] = 0u;
        }
    }
    MX_PDL_TRIGGER();
}

// =========================================================================
// 7. Fused W4A8 Routed MoE Gate+Up + SiLU + Inline MXFP8 Quant (8-bit FP8 inter!)
// Grid: (8, max_groups) x 4 warps (128T) -> 64 inter rows/CTA = 2 MXFP8 blocks (2x occupancy, 2x less L2 X traffic!)
// =========================================================================
__global__ void __launch_bounds__(128, 4) w4a8_moe_gate_up_silu_quant_kernel(
        const ExpertGroupTask* __restrict__ groups,
        int max_groups, const int32_t* __restrict__ d_n_groups,
        const uint8_t*  __restrict__ gate_up_base,
        size_t gu_stride, size_t gu_q_bytes,
        const uint32_t* __restrict__ X_q,   // [8, 512] e4m3
        const uint8_t*  __restrict__ X_sf,  // [8, 64]  ue8m0
        uint32_t*       __restrict__ inter_q,  // [max_pairs, 128]
        uint8_t*        __restrict__ inter_sf) // [max_pairs, 16]
{
    int g = blockIdx.y;
    MX_PDL_WAIT();
    int n_groups = d_n_groups ? (*d_n_groups) : max_groups;
    if (g >= n_groups) return;

    constexpr int K64 = 32; // 2048 / 64
    constexpr int K32 = 64;
    int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    int group = lane >> 2, tid4 = lane & 3;

    __shared__ ExpertGroupTask s_grp;
    __shared__ uint32_t sm_xq[K32][8][8]; // 16 KB (2048B * 8)
    __shared__ uint8_t  sm_xsf[K32][8];   // 512 B
    __shared__ float    sm_act[8][64];    // 2 KB (64 contiguous inter rows = 2 exact MXFP8 blocks!)

    {
        const uint32_t* sp = reinterpret_cast<const uint32_t*>(groups + g);
        uint32_t*       dp = reinterpret_cast<uint32_t*>(&s_grp);
        int n_u32 = (int)(sizeof(ExpertGroupTask) / 4);
        if (tid < n_u32) dp[tid] = __ldg(sp + tid);
    }
    __syncthreads();

    int n_toks = s_grp.n_toks;
    int exp_id = s_grp.exp_id;
    for (int i = tid; i < n_toks * 512; i += 128) {
        int t = i >> 9, k4 = i & 511;
        sm_xq[k4 >> 3][t][k4 & 7] = __ldg(X_q + (size_t)s_grp.tok_idx[t] * 512 + k4);
    }
    for (int i = tid; i < 8 * K32; i += 128) {
        int t = i >> 6, k32 = i & 63;
        sm_xsf[k32][t] = (t < n_toks) ? __ldg(X_sf + (size_t)s_grp.tok_idx[t] * K32 + k32) : 0u;
    }
    __syncthreads();

    const uint8_t*  ep   = gate_up_base + (size_t)exp_id * gu_stride;
    const uint4*    W_q  = reinterpret_cast<const uint4*>(ep);
    const uint16_t* W_sf = reinterpret_cast<const uint16_t*>(ep + gu_q_bytes);

    int m16 = blockIdx.x * 4 + warp;
    int tg = m16 * 2 + 0, tu = m16 * 2 + 1;
    const uint4*    wq_g = W_q  + (size_t)tg * K64 * 32 + lane;
    const uint16_t* ws_g = W_sf + (size_t)tg * K64 * 16 + group * 2 + (tid4 & 1);
    const uint4*    wq_u = W_q  + (size_t)tu * K64 * 32 + lane;
    const uint16_t* ws_u = W_sf + (size_t)tu * K64 * 16 + group * 2 + (tid4 & 1);

    float ag[4] = {0,0,0,0}, au[4] = {0,0,0,0};
    #pragma unroll 4
    for (int k64 = 0; k64 < K64; ++k64) {
        uint32_t b0[2] = { sm_xq[k64*2][group][tid4], sm_xq[k64*2][group][4 + tid4] };
        uint32_t sfb0  = (tid4 == 0) ? (uint32_t)sm_xsf[k64*2][group] : 0u;
        uint32_t b1[2] = { sm_xq[k64*2+1][group][tid4], sm_xq[k64*2+1][group][4 + tid4] };
        uint32_t sfb1  = (tid4 == 0) ? (uint32_t)sm_xsf[k64*2+1][group] : 0u;

        uint4 wg4 = __ldg(wq_g + k64 * 32);
        uint32_t sfg = (tid4 < 2) ? (uint32_t)__ldg(ws_g + k64 * 16) : 0u;
        uint32_t ag0[4] = { (wg4.x & 0x0F0F0F0Fu) << 2, (wg4.y & 0x0F0F0F0Fu) << 2,
                            (wg4.z & 0x0F0F0F0Fu) << 2, (wg4.w & 0x0F0F0F0Fu) << 2 };
        uint32_t ag1[4] = { (wg4.x & 0xF0F0F0F0u) >> 2, (wg4.y & 0xF0F0F0F0u) >> 2,
                            (wg4.z & 0xF0F0F0F0u) >> 2, (wg4.w & 0xF0F0F0F0u) >> 2 };
        mma_w4a8_m16n8k32(ag, ag0, b0, ag, sfg & 0xFFu, sfb0);
        mma_w4a8_m16n8k32(ag, ag1, b1, ag, sfg >> 8,    sfb1);

        uint4 wu4 = __ldg(wq_u + k64 * 32);
        uint32_t sfu = (tid4 < 2) ? (uint32_t)__ldg(ws_u + k64 * 16) : 0u;
        uint32_t au0[4] = { (wu4.x & 0x0F0F0F0Fu) << 2, (wu4.y & 0x0F0F0F0Fu) << 2,
                            (wu4.z & 0x0F0F0F0Fu) << 2, (wu4.w & 0x0F0F0F0Fu) << 2 };
        uint32_t au1[4] = { (wu4.x & 0xF0F0F0F0u) >> 2, (wu4.y & 0xF0F0F0F0u) >> 2,
                            (wu4.z & 0xF0F0F0F0u) >> 2, (wu4.w & 0xF0F0F0F0u) >> 2 };
        mma_w4a8_m16n8k32(au, au0, b0, au, sfu & 0xFFu, sfb0);
        mma_w4a8_m16n8k32(au, au1, b1, au, sfu >> 8,    sfb1);
    }

    int n0 = tid4 * 2;
    auto smul = [](float gv, float uv) -> float { return (gv / (1.0f + expf(-gv))) * uv; };
    sm_act[n0 + 0][warp * 16 + group + 0] = smul(ag[0], au[0]);
    sm_act[n0 + 1][warp * 16 + group + 0] = smul(ag[1], au[1]);
    sm_act[n0 + 0][warp * 16 + group + 8] = smul(ag[2], au[2]);
    sm_act[n0 + 1][warp * 16 + group + 8] = smul(ag[3], au[3]);
    __syncthreads();

    // 4 warps = 2 warps per 32-elem block -> quantize n_toks tokens directly into inter_q/inter_sf!
    int half_w = warp >> 1;
    int sub_w  = warp & 1;
    int blk32  = blockIdx.x * 2 + half_w;
    for (int t = sub_w; t < n_toks; t += 2) {
        int pidx = s_grp.inter_base + t;
        float v = sm_act[t][half_w * 32 + lane];
        warp_store_mxfp8(v, inter_q + (size_t)pidx * 128 + blk32 * 8, inter_sf + (size_t)pidx * 16 + blk32, lane);
    }
    MX_PDL_TRIGGER();
}

// =========================================================================
// 8. W4A8 Routed MoE Down (12.68 us COLD M=1..8, 4.85 us M=1, 8-bit FP8 activations!)
// =========================================================================
template <int RT>
__global__ void __launch_bounds__(128, 4) w4a8_moe_down_part_kernel(
        const ExpertGroupTask* __restrict__ groups,
        int max_groups, const int32_t* __restrict__ d_n_groups,
        const uint8_t*  __restrict__ down_base,
        size_t down_stride, size_t down_q_bytes,
        const uint32_t* __restrict__ inter_q,  // [max_pairs, 128]
        const uint8_t*  __restrict__ inter_sf, // [max_pairs, 16]
        float*          __restrict__ part_out, // [M * K_experts * 2048]
        int K_experts) {
    int g = blockIdx.y;
    MX_PDL_WAIT();
    int n_groups = d_n_groups ? (*d_n_groups) : max_groups;
    if (g >= n_groups) return;

    constexpr int K64 = 8, K32 = 16;
    int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    int group = lane >> 2, tid4 = lane & 3;

    __shared__ ExpertGroupTask s_grp;
    __shared__ uint32_t sm_xq[K32][8][8]; // 4 KB
    __shared__ uint8_t  sm_xsf[K32][8];   // 128 B

    {
        const uint32_t* sp = reinterpret_cast<const uint32_t*>(groups + g);
        uint32_t*       dp = reinterpret_cast<uint32_t*>(&s_grp);
        int n_u32 = (int)(sizeof(ExpertGroupTask) / 4);
        if (tid < n_u32) dp[tid] = __ldg(sp + tid);
    }
    __syncthreads();

    int n_toks = s_grp.n_toks, exp_id = s_grp.exp_id, ibase = s_grp.inter_base;
    for (int i = tid; i < n_toks * 128; i += 128) {
        int t = i >> 7, k4 = i & 127;
        sm_xq[k4 >> 3][t][k4 & 7] = __ldg(inter_q + (size_t)(ibase + t) * 128 + k4);
    }
    if (tid < 128) {
        int t = tid >> 4, k32 = tid & 15;
        sm_xsf[k32][t] = (t < n_toks) ? __ldg(inter_sf + (size_t)(ibase + t) * 16 + k32) : 0u;
    }
    __syncthreads();

    const uint8_t*  ep   = down_base + (size_t)exp_id * down_stride;
    const uint4*    W_q  = reinterpret_cast<const uint4*>(ep);
    const uint16_t* W_sf = reinterpret_cast<const uint16_t*>(ep + down_q_bytes);

    int n0 = tid4 * 2;
    float w0 = (n0 + 0 < n_toks) ? s_grp.weight[n0 + 0] : 0.0f;
    float w1 = (n0 + 1 < n_toks) ? s_grp.weight[n0 + 1] : 0.0f;
    size_t out0 = (n0 + 0 < n_toks) ? ((size_t)s_grp.tok_idx[n0 + 0] * K_experts + s_grp.slot_k[n0 + 0]) * 2048 : 0;
    size_t out1 = (n0 + 1 < n_toks) ? ((size_t)s_grp.tok_idx[n0 + 1] * K_experts + s_grp.slot_k[n0 + 1]) * 2048 : 0;

    int base_m16 = (blockIdx.x * 4 + warp) * RT;
    #pragma unroll
    for (int rt = 0; rt < RT; ++rt) {
        int m16 = base_m16 + rt;
        const uint4*    wq = W_q  + (size_t)m16 * K64 * 32 + lane;
        const uint16_t* ws = W_sf + (size_t)m16 * K64 * 16 + group * 2 + (tid4 & 1);
        float acc[4] = {0,0,0,0};
        #pragma unroll
        for (int k64 = 0; k64 < K64; ++k64) {
            uint4 w4 = __ldg(wq + k64 * 32);
            uint32_t sfa2 = (tid4 < 2) ? (uint32_t)__ldg(ws + k64 * 16) : 0u;
            uint32_t a0[4] = { (w4.x & 0x0F0F0F0Fu) << 2, (w4.y & 0x0F0F0F0Fu) << 2,
                               (w4.z & 0x0F0F0F0Fu) << 2, (w4.w & 0x0F0F0F0Fu) << 2 };
            uint32_t b0[2] = { sm_xq[k64*2][group][tid4], sm_xq[k64*2][group][4 + tid4] };
            uint32_t sfb0  = (tid4 == 0) ? (uint32_t)sm_xsf[k64*2][group] : 0u;
            mma_w4a8_m16n8k32(acc, a0, b0, acc, sfa2 & 0xFFu, sfb0);
            uint32_t a1[4] = { (w4.x & 0xF0F0F0F0u) >> 2, (w4.y & 0xF0F0F0F0u) >> 2,
                               (w4.z & 0xF0F0F0F0u) >> 2, (w4.w & 0xF0F0F0F0u) >> 2 };
            uint32_t b1[2] = { sm_xq[k64*2+1][group][tid4], sm_xq[k64*2+1][group][4 + tid4] };
            uint32_t sfb1  = (tid4 == 0) ? (uint32_t)sm_xsf[k64*2+1][group] : 0u;
            mma_w4a8_m16n8k32(acc, a1, b1, acc, sfa2 >> 8, sfb1);
        }
        int r0 = m16 * 16 + group, r1 = r0 + 8;
        if (n0 + 0 < n_toks) { part_out[out0 + r0] = acc[0] * w0; part_out[out0 + r1] = acc[2] * w0; }
        if (n0 + 1 < n_toks) { part_out[out1 + r0] = acc[1] * w1; part_out[out1 + r1] = acc[3] * w1; }
    }
    MX_PDL_TRIGGER();
}

__global__ void mxfp8_quantize_moe_inter_f32_kernel(
        const float* __restrict__ inter_f32,
        uint32_t* __restrict__ inter_q,
        uint8_t*  __restrict__ inter_sf,
        int M_pairs) {
    int p = blockIdx.x;
    int warp = threadIdx.y, lane = threadIdx.x; // 16 warps/CTA = all 512 elements in 1 shot!
    if (p >= M_pairs) return;
    MX_PDL_WAIT();
    float v = __ldg(inter_f32 + (size_t)p * 512 + warp * 32 + lane);
    warp_store_mxfp8(v, inter_q + (size_t)p * 128 + warp * 8, inter_sf + (size_t)p * 16 + warp, lane);
    MX_PDL_TRIGGER();
}

// =========================================================================
// 9. Fused 510-CTA W4A8 LMHead + Argmax (M=1..16, 270 MB read ONCE!) & Top-16
// =========================================================================
__device__ static float   g_w4lm_v[16 * 512];
__device__ static int32_t g_w4lm_i[16 * 512];

template <int NT>
__global__ void __launch_bounds__(128, 2) w4a8_lmhead_argmax_s1_kernel(
        const uint4*    __restrict__ W_q,
        const uint16_t* __restrict__ W_sf,
        const uint32_t* __restrict__ X_q,
        const uint8_t*  __restrict__ X_sf,
        int M, int N) {
    constexpr int K64 = 32, K32 = 64, MPAD = NT * 8;
    int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    int group = lane >> 2, tid4 = lane & 3;

    __shared__ uint32_t sm_xq[K32][MPAD][8]; // 16 KB or 32 KB
    __shared__ uint8_t  sm_xsf[K32][MPAD];   // 512 B or 1 KB
    MX_PDL_WAIT();
    for (int i = tid; i < M * 512; i += 128) {
        int tok = i >> 9, k4 = i & 511;
        sm_xq[k4 >> 3][tok][k4 & 7] = __ldg(X_q + i);
    }
    for (int i = tid; i < MPAD * K32; i += 128) {
        int tok = i >> 6, k32 = i & 63;
        sm_xsf[k32][tok] = (tok < M) ? __ldg(X_sf + i) : 0u;
    }
    __syncthreads();

    float bv0[NT], bv1[NT];
    int   bi0[NT], bi1[NT];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) { bv0[nt] = -FLT_MAX; bv1[nt] = -FLT_MAX; bi0[nt] = 0; bi1[nt] = 0; }
    int n_m16 = (N + 15) >> 4, stride = gridDim.x * 4;
    for (int m16 = blockIdx.x * 4 + warp; m16 < n_m16; m16 += stride) {
        const uint4*    wq = W_q  + (size_t)m16 * K64 * 32 + lane;
        const uint16_t* ws = W_sf + (size_t)m16 * K64 * 16 + group * 2 + (tid4 & 1);
        float acc[NT][4];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) { acc[nt][0]=0; acc[nt][1]=0; acc[nt][2]=0; acc[nt][3]=0; }
        #pragma unroll 4
        for (int k64 = 0; k64 < K64; ++k64) {
            uint4 w4 = __ldg(wq + k64 * 32);
            uint32_t sfa2 = (tid4 < 2) ? (uint32_t)__ldg(ws + k64 * 16) : 0u;
            uint32_t a0[4] = { (w4.x & 0x0F0F0F0Fu) << 2, (w4.y & 0x0F0F0F0Fu) << 2,
                               (w4.z & 0x0F0F0F0Fu) << 2, (w4.w & 0x0F0F0F0Fu) << 2 };
            uint32_t a1[4] = { (w4.x & 0xF0F0F0F0u) >> 2, (w4.y & 0xF0F0F0F0u) >> 2,
                               (w4.z & 0xF0F0F0F0u) >> 2, (w4.w & 0xF0F0F0F0u) >> 2 };
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                int gtok = nt * 8 + group;
                uint32_t b0[2] = { sm_xq[k64*2][gtok][tid4], sm_xq[k64*2][gtok][4 + tid4] };
                uint32_t sfb0  = (tid4 == 0) ? (uint32_t)sm_xsf[k64*2][gtok] : 0u;
                mma_w4a8_m16n8k32(acc[nt], a0, b0, acc[nt], sfa2 & 0xFFu, sfb0);
                uint32_t b1[2] = { sm_xq[k64*2+1][gtok][tid4], sm_xq[k64*2+1][gtok][4 + tid4] };
                uint32_t sfb1  = (tid4 == 0) ? (uint32_t)sm_xsf[k64*2+1][gtok] : 0u;
                mma_w4a8_m16n8k32(acc[nt], a1, b1, acc[nt], sfa2 >> 8, sfb1);
            }
        }
        int r0 = m16 * 16 + group, r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            if (r0 < N) {
                if (acc[nt][0] > bv0[nt] || (acc[nt][0] == bv0[nt] && r0 < bi0[nt])) { bv0[nt] = acc[nt][0]; bi0[nt] = r0; }
                if (acc[nt][1] > bv1[nt] || (acc[nt][1] == bv1[nt] && r0 < bi1[nt])) { bv1[nt] = acc[nt][1]; bi1[nt] = r0; }
            }
            if (r1 < N) {
                if (acc[nt][2] > bv0[nt] || (acc[nt][2] == bv0[nt] && r1 < bi0[nt])) { bv0[nt] = acc[nt][2]; bi0[nt] = r1; }
                if (acc[nt][3] > bv1[nt] || (acc[nt][3] == bv1[nt] && r1 < bi1[nt])) { bv1[nt] = acc[nt][3]; bi1[nt] = r1; }
            }
        }
    }
    __shared__ float s_bv[4][MPAD]; __shared__ int32_t s_bi[4][MPAD];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        #pragma unroll
        for (int o = 16; o >= 4; o >>= 1) {
            float ov0 = __shfl_xor_sync(0xFFFFFFFFu, bv0[nt], o); int oi0 = __shfl_xor_sync(0xFFFFFFFFu, bi0[nt], o);
            if (ov0 > bv0[nt] || (ov0 == bv0[nt] && oi0 < bi0[nt])) { bv0[nt] = ov0; bi0[nt] = oi0; }
            float ov1 = __shfl_xor_sync(0xFFFFFFFFu, bv1[nt], o); int oi1 = __shfl_xor_sync(0xFFFFFFFFu, bi1[nt], o);
            if (ov1 > bv1[nt] || (ov1 == bv1[nt] && oi1 < bi1[nt])) { bv1[nt] = ov1; bi1[nt] = oi1; }
        }
        int n0 = nt * 8 + tid4 * 2;
        if (group == 0) {
            s_bv[warp][n0+0] = bv0[nt]; s_bi[warp][n0+0] = bi0[nt];
            s_bv[warp][n0+1] = bv1[nt]; s_bi[warp][n0+1] = bi1[nt];
        }
    }
    __syncthreads();
    if (tid < M) {
        float mv = s_bv[0][tid]; int mi = s_bi[0][tid];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            float wv = s_bv[w][tid]; int wi = s_bi[w][tid];
            if (wv > mv || (wv == mv && wi < mi)) { mv = wv; mi = wi; }
        }
        g_w4lm_v[tid * 512 + blockIdx.x] = mv;
        g_w4lm_i[tid * 512 + blockIdx.x] = mi;
    }
    MX_PDL_TRIGGER();
}

__global__ void w4a8_lmhead_argmax_s2_kernel(int32_t* __restrict__ out_ids, int M, int n_blocks) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    MX_PDL_WAIT();
    float bv = -FLT_MAX; int bi = 0;
    for (int i = tid; i < n_blocks; i += 256) {
        float v = g_w4lm_v[m * 512 + i]; int id = g_w4lm_i[m * 512 + i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o); int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8]; __shared__ int si[8];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 8) ? sv[lane] : -FLT_MAX; bi = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o); int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) out_ids[m] = bi;
    }
}

__global__ void __launch_bounds__(128, 4) w4a8_lmhead_topk16_s1_kernel(
        const uint4*    __restrict__ W_q,
        const uint16_t* __restrict__ W_sf,
        const uint32_t* __restrict__ X_q,
        const uint8_t*  __restrict__ X_sf,
        float*   __restrict__ part_vals,
        int32_t* __restrict__ part_ids,
        int M, int N) {
    constexpr int K64 = 32, K32 = 64;
    int warp = threadIdx.y, lane = threadIdx.x, tid = warp * 32 + lane;
    int group = lane >> 2, tid4 = lane & 3, n0 = tid4 * 2;

    __shared__ uint32_t sm_xq[K32][8][8]; // 16 KB
    __shared__ uint8_t  sm_xsf[K32][8];   // 512 B
    __shared__ float   s_topv[8][16];
    __shared__ int32_t s_topi[8][16];
    __shared__ float   s_thr[8];
    __shared__ float   s_qv[8][128];
    __shared__ int32_t s_qi[8][128];
    __shared__ int32_t s_qn[8];

    MX_PDL_WAIT();
    for (int i = tid; i < M * 512; i += 128) {
        int tok = i >> 9, k4 = i & 511;
        sm_xq[k4 >> 3][tok][k4 & 7] = __ldg(X_q + i);
    }
    for (int i = tid; i < 8 * K32; i += 128) {
        int tok = i >> 6, k32 = i & 63;
        sm_xsf[k32][tok] = (tok < M) ? __ldg(X_sf + i) : 0u;
    }
    if (tid < 8) { s_thr[tid] = -FLT_MAX; s_qn[tid] = 0; }
    if (tid < 128) { s_topv[tid >> 4][tid & 15] = -FLT_MAX; s_topi[tid >> 4][tid & 15] = 0; }
    __syncthreads();

    auto flush_q = [&]() {
        __syncthreads();
        if (tid < M) {
            int t = tid, cnt = min(s_qn[t], 128);
            for (int c = 0; c < cnt; ++c) {
                float cv = s_qv[t][c]; int ci = s_qi[t][c];
                int mi = 0; float mv = s_topv[t][0]; int mid = s_topi[t][0];
                #pragma unroll
                for (int k = 1; k < 16; ++k) {
                    float kv = s_topv[t][k]; int kid = s_topi[t][k];
                    if (kv < mv || (kv == mv && kid > mid)) { mv = kv; mid = kid; mi = k; }
                }
                if (cv > mv || (cv == mv && ci < mid)) { s_topv[t][mi] = cv; s_topi[t][mi] = ci; }
            }
            float mn = s_topv[t][0];
            #pragma unroll
            for (int k = 1; k < 16; ++k) mn = fminf(mn, s_topv[t][k]);
            s_thr[t] = mn; s_qn[t] = 0;
        }
        __syncthreads();
    };

    int n_m16 = (N + 15) >> 4, stride = gridDim.x * 4, iter = 0;
    for (int base_m16 = blockIdx.x * 4; base_m16 < n_m16; base_m16 += stride, ++iter) {
        int m16 = base_m16 + warp;
        if (m16 < n_m16) {
            const uint4*    wq = W_q  + (size_t)m16 * K64 * 32 + lane;
            const uint16_t* ws = W_sf + (size_t)m16 * K64 * 16 + group * 2 + (tid4 & 1);
            float acc[4] = {0,0,0,0};
            #pragma unroll 4
            for (int k64 = 0; k64 < K64; ++k64) {
                uint4 w4 = __ldg(wq + k64 * 32);
                uint32_t sfa2 = (tid4 < 2) ? (uint32_t)__ldg(ws + k64 * 16) : 0u;
                uint32_t a0[4] = { (w4.x & 0x0F0F0F0Fu) << 2, (w4.y & 0x0F0F0F0Fu) << 2,
                                   (w4.z & 0x0F0F0F0Fu) << 2, (w4.w & 0x0F0F0F0Fu) << 2 };
                uint32_t b0[2] = { sm_xq[k64*2][group][tid4], sm_xq[k64*2][group][4 + tid4] };
                uint32_t sfb0  = (tid4 == 0) ? (uint32_t)sm_xsf[k64*2][group] : 0u;
                mma_w4a8_m16n8k32(acc, a0, b0, acc, sfa2 & 0xFFu, sfb0);
                uint32_t a1[4] = { (w4.x & 0xF0F0F0F0u) >> 2, (w4.y & 0xF0F0F0F0u) >> 2,
                                   (w4.z & 0xF0F0F0F0u) >> 2, (w4.w & 0xF0F0F0F0u) >> 2 };
                uint32_t b1[2] = { sm_xq[k64*2+1][group][tid4], sm_xq[k64*2+1][group][4 + tid4] };
                uint32_t sfb1  = (tid4 == 0) ? (uint32_t)sm_xsf[k64*2+1][group] : 0u;
                mma_w4a8_m16n8k32(acc, a1, b1, acc, sfa2 >> 8, sfb1);
            }
            int r0 = m16 * 16 + group, r1 = r0 + 8;
            float thr0 = s_thr[n0 + 0], thr1 = s_thr[n0 + 1];
            if (r0 < N) {
                if (n0+0 < M && acc[0] >= thr0) { int p = atomicAdd(&s_qn[n0+0], 1); if (p < 128) { s_qv[n0+0][p] = acc[0]; s_qi[n0+0][p] = r0; } }
                if (n0+1 < M && acc[1] >= thr1) { int p = atomicAdd(&s_qn[n0+1], 1); if (p < 128) { s_qv[n0+1][p] = acc[1]; s_qi[n0+1][p] = r0; } }
            }
            if (r1 < N) {
                if (n0+0 < M && acc[2] >= thr0) { int p = atomicAdd(&s_qn[n0+0], 1); if (p < 128) { s_qv[n0+0][p] = acc[2]; s_qi[n0+0][p] = r1; } }
                if (n0+1 < M && acc[3] >= thr1) { int p = atomicAdd(&s_qn[n0+1], 1); if (p < 128) { s_qv[n0+1][p] = acc[3]; s_qi[n0+1][p] = r1; } }
            }
        }
        int need_f = (iter == 0) || (s_qn[n0 + 0] >= 64) || (s_qn[n0 + 1] >= 64);
        if (__syncthreads_or(need_f)) flush_q();
    }
    flush_q();
    if (tid < M * 16) {
        int t = tid >> 4, k = tid & 15;
        size_t off = ((size_t)t * gridDim.x + blockIdx.x) * 16 + k;
        part_vals[off] = s_topv[t][k];
        part_ids[off]  = s_topi[t][k];
    }
    MX_PDL_TRIGGER();
}

__global__ void w4a8_lmhead_topk16_s2_kernel(
        const float* __restrict__ part_vals, const int32_t* __restrict__ part_ids,
        float* __restrict__ out_vals, int32_t* __restrict__ out_ids,
        int M, int n_blocks, int top_k) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int tot = n_blocks * 16;
    const float*   pv = part_vals + (size_t)m * tot;
    const int32_t* pi = part_ids  + (size_t)m * tot;
    float lv[32]; int32_t li[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        int idx = tid + j * 256;
        if (idx < tot) { lv[j] = __ldg(pv + idx); li[j] = __ldg(pi + idx); }
        else           { lv[j] = -FLT_MAX;        li[j] = 0; }
    }
    __shared__ float s_bv[8]; __shared__ int32_t s_bi[8], s_bp[8], s_win;
    for (int k = 0; k < top_k; ++k) {
        float bv = -FLT_MAX; int bi = 0, bpos = -1;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) { bv = lv[j]; bi = li[j]; bpos = tid + j * 256; }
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
            bv = (lane < 8) ? s_bv[lane] : -FLT_MAX;
            bi = (lane < 8) ? s_bi[lane] : 0;
            bpos = (lane < 8) ? s_bp[lane] : -1;
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
                int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
                int   op = __shfl_xor_sync(0xFFFFFFFFu, bpos, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bpos = op; }
            }
            if (lane == 0) { out_vals[(size_t)m * top_k + k] = bv; out_ids[(size_t)m * top_k + k] = bi; s_win = bpos; }
        }
        __syncthreads();
        int wp = s_win;
        if (wp >= 0 && (wp & 255) == tid) lv[wp >> 8] = -FLT_MAX;
    }
}

} // namespace

namespace q4k {

size_t mx_w4_matrix_bytes(int N, int K, size_t* out_q_bytes) {
    size_t N_pad = (size_t)((N + 15) / 16) * 16;
    size_t qb = (N_pad * (size_t)K) / 2;
    size_t sb = (N_pad * (size_t)K) / 32;
    if (out_q_bytes) *out_q_bytes = qb;
    return qb + sb;
}

size_t mx_w8_matrix_bytes(int N, int K, size_t* out_q_bytes) {
    size_t N_pad = (size_t)((N + 15) / 16) * 16;
    size_t qb = N_pad * (size_t)K;
    size_t sb = (N_pad * (size_t)K) / 32;
    if (out_q_bytes) *out_q_bytes = qb;
    return qb + sb;
}

void mx_pack_w4_from_f32(const float* d_f32, int N, int K, void* dst_buf, cudaStream_t stream) {
    size_t qb = 0; mx_w4_matrix_bytes(N, K, &qb);
    mx_pack_w4_mma_kernel<<<dim3(K / 64, (N + 15) / 16), 32, 0, stream>>>(
        d_f32, nullptr, N, K, 0,
        reinterpret_cast<uint4*>(dst_buf),
        reinterpret_cast<uint16_t*>((uint8_t*)dst_buf + qb));
}

void mx_pack_w4_gate_up_paired(const float* d_gate, const float* d_up, int inter, int K, void* dst_buf, cudaStream_t stream) {
    size_t qb = 0; mx_w4_matrix_bytes(2 * inter, K, &qb);
    mx_pack_w4_mma_kernel<<<dim3(K / 64, (2 * inter + 15) / 16), 32, 0, stream>>>(
        d_gate, d_up, inter, K, 2,
        reinterpret_cast<uint4*>(dst_buf),
        reinterpret_cast<uint16_t*>((uint8_t*)dst_buf + qb));
}

void mx_pack_w8_from_f32(const float* d_f32, int N, int K, void* dst_buf, cudaStream_t stream) {
    size_t qb = 0; mx_w8_matrix_bytes(N, K, &qb);
    mx_pack_w8_mma_kernel<<<dim3(K / 32, (N + 15) / 16), 32, 0, stream>>>(
        d_f32, N, K, 0, 0,
        reinterpret_cast<uint4*>(dst_buf),
        reinterpret_cast<uint8_t*>((uint8_t*)dst_buf + qb));
}

void mx_pack_w8_hc_up_interleaved(const float* d_f32_c_d_k, int D, int K, void* dst_buf, cudaStream_t stream) {
    size_t qb = 0; mx_w8_matrix_bytes(D * 4, K, &qb);
    mx_pack_w8_mma_kernel<<<dim3(K / 32, (D * 4 + 15) / 16), 32, 0, stream>>>(
        d_f32_c_d_k, D * 4, K, 1, D,
        reinterpret_cast<uint4*>(dst_buf),
        reinterpret_cast<uint8_t*>((uint8_t*)dst_buf + qb));
}

void mxfp8_quantize_f32(const float* x_f32, const MXFP8Act& dst, int M, int K, cudaStream_t stream) {
    int n_blks = K / 32;
    int mpad = (M <= 8) ? 8 : 16;
    launch_mx_pdl(dim3((n_blks + 7) / 8, mpad), dim3(256), stream,
                  mxfp8_quantize_f32_kernel, x_f32, dst.q, dst.sf, M, K);
}

void hc_post_combine_rmsnorm_mxfp8(float* res_hc, const float* block_out, const float* inject,
                                   const float* gamma, float* out_f32, const MXFP8Act& out_mx,
                                   block_q8_1* out_q8, int M, int hc, int D, float eps, cudaStream_t stream) {
    (void)hc; (void)D;
    int mpad = (M <= 8) ? 8 : 16;
    launch_mx_pdl(dim3(mpad * 4), dim3(256), stream,
                  hc_post_combine_rmsnorm_mxfp8_kernel,
                  res_hc, block_out, inject, gamma, out_f32, out_mx.q, out_mx.sf, out_q8, M, eps);
}

void rmsnorm_grouped_mxfp8(const float* x, const float* gamma, float* out_f32, const MXFP8Act& out_mx,
                           block_q8_1* out_q8, int M, int hc, int D, float eps, cudaStream_t stream) {
    (void)hc; (void)D;
    int mpad = (M <= 8) ? 8 : 16;
    launch_mx_pdl(dim3(mpad * 4), dim3(256), stream,
                  hc_post_combine_rmsnorm_mxfp8_kernel,
                  const_cast<float*>(x), nullptr, nullptr, gamma, out_f32, out_mx.q, out_mx.sf, out_q8, M, eps);
}

void moe_reduce_shexp_hc_rmsnorm_mxfp8(const float* part_out, const float* sh_out, const float* sh_scalar,
                                       float* res_hc, const float* inject, const float* gamma,
                                       float* out_f32, const MXFP8Act& out_mx, block_q8_1* out_q8,
                                       int M, int hc, int D, int K_experts, float eps, cudaStream_t stream) {
    (void)hc; (void)D;
    int mpad = (M <= 8) ? 8 : 16;
    launch_mx_pdl(dim3(mpad * 4), dim3(256), stream,
                  moe_reduce_shexp_hc_rmsnorm_mxfp8_kernel,
                  part_out, sh_out, sh_scalar, res_hc, inject, gamma, out_f32, out_mx.q, out_mx.sf, out_q8, M, K_experts, eps);
}

void w8a8_moe_router_topk_build_groups(const MXW8Tensor& W_router_w8, const MXFP8Act& X_mx, const float* x_f32,
                                       float* d_part_scratch, float* logits_buf, const LayerRoutedExperts& exps,
                                       ExpertGroupTask* d_groups_out, int32_t* d_n_groups, int M, int K_top,
                                       cudaStream_t stream, const float* W_shexp_scalar, float* sh_scalar_out) {
    bool fuse_sh = (W_shexp_scalar != nullptr && sh_scalar_out != nullptr && x_f32 != nullptr);
    dim3 grid(fuse_sh ? (128 + M) : 128);
    const uint8_t* gb = (const uint8_t*)exps.gate_ptr;
    const uint8_t* ub = (const uint8_t*)exps.up_ptr;
    const uint8_t* db = (const uint8_t*)exps.down_ptr;
    if (M <= 8) {
        launch_mx_pdl(grid, dim3(32), stream, w8a8_moe_router_s1_kernel<1>,
                      W_router_w8.q_ptr, W_router_w8.sf_ptr, X_mx.q, X_mx.sf, W_shexp_scalar, x_f32, d_part_scratch, sh_scalar_out, M);
        launch_mx_pdl(dim3(1), dim3(32, 8), stream, w8a8_moe_router_s2_topk_kernel<8>,
                      d_part_scratch, logits_buf, gb, ub, db,
                      exps.gate_exp_bytes, exps.up_exp_bytes, exps.down_exp_bytes,
                      exps.gate_type, exps.up_type, exps.down_type,
                      d_groups_out, d_n_groups, M, K_top);
    } else {
        launch_mx_pdl(grid, dim3(32), stream, w8a8_moe_router_s1_kernel<2>,
                      W_router_w8.q_ptr, W_router_w8.sf_ptr, X_mx.q, X_mx.sf, W_shexp_scalar, x_f32, d_part_scratch, sh_scalar_out, M);
        launch_mx_pdl(dim3(1), dim3(32, 8), stream, w8a8_moe_router_s2_topk_kernel<16>,
                      d_part_scratch, logits_buf, gb, ub, db,
                      exps.gate_exp_bytes, exps.up_exp_bytes, exps.down_exp_bytes,
                      exps.gate_type, exps.up_type, exps.down_type,
                      d_groups_out, d_n_groups, M, K_top);
    }
}

void w8a8_hc_down_silu_inject(const MXW8Tensor& W, const MXFP8Act& X, float* d_part_scratch,
                              float* lo_f32, float* inject_out, int M, float scale, cudaStream_t stream) {
    int n_tiles = inject_out ? 17 : 16;
    int max_row = inject_out ? 260 : 256;
    int stride_m = (M <= 8) ? 8 : 16;
    if (M <= 8) {
        launch_mx_pdl(dim3(n_tiles, 16), dim3(32), stream,
                      w8a8_hc_down_s1_kernel<1>,
                      W.q_ptr, W.sf_ptr, X.q, X.sf, d_part_scratch, M, max_row);
    } else {
        launch_mx_pdl(dim3(n_tiles, 16), dim3(32), stream,
                      w8a8_hc_down_s1_kernel<2>,
                      W.q_ptr, W.sf_ptr, X.q, X.sf, d_part_scratch, M, max_row);
    }
    launch_mx_pdl(dim3(M), dim3(288), stream,
                  w8a8_hc_down_s2_kernel,
                  d_part_scratch, lo_f32, inject_out, scale, max_row, stride_m);
}

void w8a8_hc_up_pre_gated(const MXW8Tensor& W_interleaved, const float* lo_f32, const float* xn,
                          float* cur_f32, const MXFP8Act* cur_mx, block_q8_1* cur_q8,
                          int M, cudaStream_t stream, const NVFP4Act* cur_nv) {
    if (M <= 8) {
        launch_mx_pdl(dim3(64), dim3(32, 8), stream,
                      w8a8_hc_up_pre_gated_kernel<1>,
                      W_interleaved.q_ptr, W_interleaved.sf_ptr, lo_f32, xn, cur_f32,
                      cur_mx ? cur_mx->q : nullptr, cur_mx ? cur_mx->sf : nullptr, cur_q8,
                      cur_nv ? cur_nv->q : nullptr,
                      cur_nv ? reinterpret_cast<uint8_t*>(cur_nv->sf) : nullptr,
                      cur_nv ? cur_nv->s : nullptr, M);
    } else {
        launch_mx_pdl(dim3(64), dim3(32, 8), stream,
                      w8a8_hc_up_pre_gated_kernel<2>,
                      W_interleaved.q_ptr, W_interleaved.sf_ptr, lo_f32, xn, cur_f32,
                      cur_mx ? cur_mx->q : nullptr, cur_mx ? cur_mx->sf : nullptr, cur_q8,
                      cur_nv ? cur_nv->q : nullptr,
                      cur_nv ? reinterpret_cast<uint8_t*>(cur_nv->sf) : nullptr,
                      cur_nv ? cur_nv->s : nullptr, M);
    }
}

void w4a8_linear_forward(const MXW4Tensor& W, const MXFP8Act& X, float* Y,
                         float* d_splitk_scratch, int M, cudaStream_t stream) {
    static const bool s_attr = []() {
        cudaFuncSetAttribute(w4a8_linear_kernel<4, 2048, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(w4a8_linear_kernel<2, 2048, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    }();
    (void)s_attr;
    if (W.K == 4096 && W.N == 2048 && d_splitk_scratch != nullptr) {
        if (M <= 8) launch_mx_pdl(dim3(64, 4), dim3(32, 2), stream, w4a8_linear_4k_splitk4_kernel<1>, W.q_ptr, W.sf_ptr, X.q, X.sf, d_splitk_scratch, Y, M);
        else        launch_mx_pdl(dim3(64, 4), dim3(32, 2), stream, w4a8_linear_4k_splitk4_kernel<2>, W.q_ptr, W.sf_ptr, X.q, X.sf, d_splitk_scratch, Y, M);
    } else if (W.K == 2048) {
        if (W.N >= 4096) {
            if (M <= 8) launch_mx_pdl(dim3((W.N_pad + 63) / 64), dim3(32, 4), stream, w4a8_linear_kernel<4, 2048, 1>, W.q_ptr, W.sf_ptr, X.q, X.sf, Y, M, W.N);
            else        launch_mx_pdl(dim3((W.N_pad + 63) / 64), dim3(32, 4), stream, w4a8_linear_kernel<4, 2048, 2>, W.q_ptr, W.sf_ptr, X.q, X.sf, Y, M, W.N);
        } else {
            if (M <= 8) launch_mx_pdl(dim3((W.N_pad + 31) / 32), dim3(32, 2), stream, w4a8_linear_kernel<2, 2048, 1>, W.q_ptr, W.sf_ptr, X.q, X.sf, Y, M, W.N);
            else        launch_mx_pdl(dim3((W.N_pad + 31) / 32), dim3(32, 2), stream, w4a8_linear_kernel<2, 2048, 2>, W.q_ptr, W.sf_ptr, X.q, X.sf, Y, M, W.N);
        }
    } else if (W.K == 512) {
        if (M <= 8) launch_mx_pdl(dim3((W.N_pad + 63) / 64), dim3(32, 4), stream, w4a8_linear_kernel<4, 512, 1>, W.q_ptr, W.sf_ptr, X.q, X.sf, Y, M, W.N);
        else        launch_mx_pdl(dim3((W.N_pad + 63) / 64), dim3(32, 4), stream, w4a8_linear_kernel<4, 512, 2>, W.q_ptr, W.sf_ptr, X.q, X.sf, Y, M, W.N);
    } else {
        std::fprintf(stderr, "[mx] Unsupported shape (%d x %d) in w4a8_linear_forward\n", W.N, W.K);
        std::abort();
    }
}

void w8a8_linear_forward(const MXW8Tensor& W, const MXFP8Act& X, float* Y,
                         float* d_splitk_scratch, int M, cudaStream_t stream) {
    if (W.K == 2048) {
        if (d_splitk_scratch != nullptr && W.N <= 512) {
            if (M <= 8) launch_mx_pdl(dim3(W.N_pad / 16, 8), dim3(32), stream, w8a8_linear_2k_splitk8_kernel<1>, W.q_ptr, W.sf_ptr, X.q, X.sf, d_splitk_scratch, Y, M, W.N);
            else        launch_mx_pdl(dim3(W.N_pad / 16, 8), dim3(32), stream, w8a8_linear_2k_splitk8_kernel<2>, W.q_ptr, W.sf_ptr, X.q, X.sf, d_splitk_scratch, Y, M, W.N);
        } else if (W.N >= 512) {
            if (M <= 8) launch_mx_pdl(dim3((W.N_pad + 31) / 32), dim3(32, 2), stream, w8a8_linear_2k_kernel<2, 1>, W.q_ptr, W.sf_ptr, X.q, X.sf, Y, M, W.N);
            else        launch_mx_pdl(dim3((W.N_pad + 31) / 32), dim3(32, 2), stream, w8a8_linear_2k_kernel<2, 2>, W.q_ptr, W.sf_ptr, X.q, X.sf, Y, M, W.N);
        } else {
            if (M <= 8) launch_mx_pdl(dim3((W.N_pad + 15) / 16), dim3(32, 1), stream, w8a8_linear_2k_kernel<1, 1>, W.q_ptr, W.sf_ptr, X.q, X.sf, Y, M, W.N);
            else        launch_mx_pdl(dim3((W.N_pad + 15) / 16), dim3(32, 1), stream, w8a8_linear_2k_kernel<1, 2>, W.q_ptr, W.sf_ptr, X.q, X.sf, Y, M, W.N);
        }
    } else {
        std::fprintf(stderr, "[mx] Unsupported W8A8 shape (%d x %d)\n", W.N, W.K);
        std::abort();
    }
}

void w4a8_shexp_gate_up_silu_quant(const MXW4Tensor& W_gu_paired, const MXFP8Act& X,
                                   const MXFP8Act& inter_mx, int M, cudaStream_t stream) {
    static const bool s_attr = []() {
        cudaFuncSetAttribute(w4a8_shexp_gate_up_silu_quant_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(w4a8_shexp_gate_up_silu_quant_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    }();
    (void)s_attr;
    int inter_dim = W_gu_paired.N / 2;
    if (M <= 8) {
        launch_mx_pdl(dim3(inter_dim / 32), dim3(32, 2), stream,
                      w4a8_shexp_gate_up_silu_quant_kernel<1>,
                      W_gu_paired.q_ptr, W_gu_paired.sf_ptr, X.q, X.sf, inter_mx.q, inter_mx.sf, M, inter_dim);
    } else {
        launch_mx_pdl(dim3(inter_dim / 32), dim3(32, 2), stream,
                      w4a8_shexp_gate_up_silu_quant_kernel<2>,
                      W_gu_paired.q_ptr, W_gu_paired.sf_ptr, X.q, X.sf, inter_mx.q, inter_mx.sf, M, inter_dim);
    }
}

void w4a8_linear_6k_splitk6_part(const MXW4Tensor& W, const MXFP8Act& X, float* Y_part, int M, cudaStream_t stream) {
    launch_mx_pdl(dim3(64, 6), dim3(32, 2), stream,
                  w4a8_linear_6k_splitk6_part_kernel, W.q_ptr, W.sf_ptr, X.q, X.sf, Y_part, M);
}

void w4a8_moe_gate_up_silu_quant(const ExpertGroupTask* d_groups, int max_groups, const int32_t* d_n_groups,
                                 const LayerMXW4Experts& mx_exps, const MXFP8Act& X,
                                 const MXFP8MoEInter& inter, cudaStream_t stream) {
    if (max_groups <= 0) return;
    static const bool s_attr = []() {
        cudaFuncSetAttribute(w4a8_moe_gate_up_silu_quant_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    }();
    (void)s_attr;
    launch_mx_pdl(dim3(8, max_groups), dim3(32, 4), stream,
                  w4a8_moe_gate_up_silu_quant_kernel,
                  d_groups, max_groups, d_n_groups,
                  (const uint8_t*)mx_exps.gate_up_ptr, mx_exps.gate_up_stride, mx_exps.gate_up_q_bytes,
                  X.q, X.sf, inter.q, inter.sf);
}

void w4a8_moe_down_part(const ExpertGroupTask* d_groups, int max_groups, const int32_t* d_n_groups,
                        const LayerMXW4Experts& mx_exps, const MXFP8MoEInter& inter,
                        float* part_out, int K_experts, cudaStream_t stream) {
    if (max_groups <= 0) return;
    static const bool s_attr = []() {
        cudaFuncSetAttribute(w4a8_moe_down_part_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(w4a8_moe_down_part_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    }();
    (void)s_attr;
    if (max_groups <= 8) {
        launch_mx_pdl(dim3(32, max_groups), dim3(32, 4), stream,
                      w4a8_moe_down_part_kernel<1>,
                      d_groups, max_groups, d_n_groups,
                      (const uint8_t*)mx_exps.down_ptr, mx_exps.down_stride, mx_exps.down_q_bytes,
                      inter.q, inter.sf, part_out, K_experts);
    } else {
        launch_mx_pdl(dim3(16, max_groups), dim3(32, 4), stream,
                      w4a8_moe_down_part_kernel<2>,
                      d_groups, max_groups, d_n_groups,
                      (const uint8_t*)mx_exps.down_ptr, mx_exps.down_stride, mx_exps.down_q_bytes,
                      inter.q, inter.sf, part_out, K_experts);
    }
}

void mxfp8_quantize_moe_inter_f32(const float* inter_f32, const MXFP8MoEInter& inter,
                                  int M_pairs_max, cudaStream_t stream) {
    if (M_pairs_max <= 0) return;
    launch_mx_pdl(dim3(M_pairs_max), dim3(32, 16), stream,
                  mxfp8_quantize_moe_inter_f32_kernel,
                  inter_f32, inter.q, inter.sf, M_pairs_max);
}

void w4a8_lmhead_argmax(const MXW4Tensor& W, const MXFP8Act& X, int32_t* out_ids, int M, cudaStream_t stream) {
    static const bool s_attr = []() {
        cudaFuncSetAttribute(w4a8_lmhead_argmax_s1_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(w4a8_lmhead_argmax_s1_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    }();
    (void)s_attr;
    constexpr int NB = 510;
    if (M <= 8) {
        launch_mx_pdl(dim3(NB), dim3(32, 4), stream,
                      w4a8_lmhead_argmax_s1_kernel<1>, W.q_ptr, W.sf_ptr, X.q, X.sf, M, W.N);
    } else {
        launch_mx_pdl(dim3(NB), dim3(32, 4), stream,
                      w4a8_lmhead_argmax_s1_kernel<2>, W.q_ptr, W.sf_ptr, X.q, X.sf, M, W.N);
    }
    launch_mx_pdl(dim3(M), dim3(256), stream, w4a8_lmhead_argmax_s2_kernel, out_ids, M, NB);
}

void w4a8_lmhead_topk16(const MXW4Tensor& W, const MXFP8Act& X,
                        float* part_vals, int32_t* part_ids,
                        float* out_vals, int32_t* out_ids,
                        int M, int top_k, cudaStream_t stream) {
    static const bool s_attr = []() {
        cudaFuncSetAttribute(w4a8_lmhead_topk16_s1_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    }();
    (void)s_attr;
    constexpr int NB = 510;
    launch_mx_pdl(dim3(NB), dim3(32, 4), stream,
                  w4a8_lmhead_topk16_s1_kernel, W.q_ptr, W.sf_ptr, X.q, X.sf, part_vals, part_ids, M, W.N);
    launch_mx_pdl(dim3(M), dim3(256), stream,
                  w4a8_lmhead_topk16_s2_kernel, part_vals, part_ids, out_vals, out_ids, M, NB, top_k);
}

} // namespace q4k
