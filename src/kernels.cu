#define Q4K_DEFINE_IQ_DEVICE_TABLES
#include "kernels.cuh"
#include <cstdio>
#include <cmath>
#include <cfloat>
#include <algorithm>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ int warp_reduce_sum_i32(int val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int out;
    asm("redux.sync.add.s32 %0, %1, 0xffffffff;" : "=r"(out) : "r"(val));
    return out;
#else
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
#endif
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // IEEE-754 order-preserving signed-int bijection -> single hardware REDUX.MAX.S32 (Ada & Blackwell)!
    int32_t s = __float_as_int(val);
    s ^= (s >> 31) & 0x7FFFFFFF;
    int32_t m;
    asm("redux.sync.max.s32 %0, %1, 0xffffffff;" : "=r"(m) : "r"(s));
    m ^= (m >> 31) & 0x7FFFFFFF;
    return __int_as_float(m);
#else
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
#endif
}

__device__ __forceinline__ float warp_reduce_max_abs(float val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Sign-bit cleared IEEE-754 float -> single hardware REDUX.MAX.U32!
    uint32_t u = __float_as_uint(val) & 0x7FFFFFFFu;
    uint32_t m;
    asm("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(m) : "r"(u));
    return __uint_as_float(m);
#else
    return warp_reduce_max(fabsf(val));
#endif
}

__device__ __forceinline__ int load_i32_u(const void* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (int)h[0] | ((int)h[1] << 16);
}

__device__ __forceinline__ uint16_t load_u16_u(const void* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

// =========================================================================
// Inline PTX Turing PRMT + IMAD + LOP3 IQ4_NL 4-Weight Decoder (100% Bit-Exact!)
// Replaces divergent __constant__ c_kvalues_iq4nl[] lookups (30 GB/s -> 206-300+ GB/s!)
// LO: {-127,-104,-83,-65,-49,-35,-22,-10} = 0x81,0x98,0xad,0xbf, 0xcf,0xdd,0xea,0xf6
// HI: {  +1, +13,+25,+38,+53,+69,+89,+113} = 0x01,0x0d,0x19,0x26, 0x35,0x45,0x59,0x71
// =========================================================================
__device__ __forceinline__ int decode_iq4nl_4x(uint32_t w16) {
    const uint32_t LO0 = 0xbfad9881u;
    const uint32_t LO1 = 0xf6eaddcfu;
    const uint32_t HI0 = 0x26190d01u;
    const uint32_t HI1 = 0x71594535u;
    uint32_t sel = w16 & 0x7777u;
    uint32_t lo4 = __byte_perm(LO0, LO1, sel);
    uint32_t hi4 = __byte_perm(HI0, HI1, sel);
    uint32_t t;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(t) : "r"(0x80808080u), "r"(0x80808080u), "r"(w16));
    uint32_t msk = (t & 0x01010101u) * 0xFFu;
    uint32_t res;
    asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(res) : "r"(lo4), "r"(hi4), "r"(msk));
    return (int)res;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Ampere/Ada/Blackwell sm_80+ wider INT8 Tensor Cores + cp.async DMA + L2::256B evict-first loads
__device__ __forceinline__ void mma_m16n8k32_s8(
        int& d0, int& d1, int& d2, int& d3,
        int a0, int a1, int a2, int a3,
        int b0, int b1,
        int c0, int c1, int c2, int c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3)
    );
}

__device__ __forceinline__ void mma_m16n8k16_s8(
        int& d0, int& d1, int& d2, int& d3,
        int a0, int a1, int b0,
        int c0, int c1, int c2, int c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(b0),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3)
    );
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint8_t ldg_moe(const uint8_t* p) {
    uint32_t v;
    asm("ld.global.nc.L1::evict_first.L2::256B.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return (uint8_t)v;
}
__device__ __forceinline__ uint16_t ldg_moe(const uint16_t* p) {
    uint16_t v;
    asm("ld.global.nc.L1::evict_first.L2::256B.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ldg_moe(const uint32_t* p) {
    uint32_t v;
    asm("ld.global.nc.L1::evict_first.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 ldg_moe(const uint2* p) {
    uint2 v;
    asm("ld.global.nc.L1::evict_first.L2::256B.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
#else
// Turing sm_75 INT8 Tensor Core primitive: mma.sync.aligned.m8n8k16 (s8 x s8 -> s32)
__device__ __forceinline__ void mma_m8n8k16_s8(int& d0, int& d1, int a, int b, int c0, int c1) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a), "r"(b), "r"(c0), "r"(c1)
    );
}
template <typename T>
__device__ __forceinline__ T ldg_moe(const T* p) { return __ldg(p); }
#endif

__device__ __forceinline__ uint16_t ldg_moe_u16_u(const void* p) {
    return ldg_moe(reinterpret_cast<const uint16_t*>(p));
}
__device__ __forceinline__ int ldg_moe_i32_u(const void* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (int)ldg_moe(h) | ((int)ldg_moe(h + 1) << 16);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
// Blackwell sm_100/sm_120 (PTX 8.8+) 256-bit (32-byte) direct-register FP32 vector load/store (LDG.E.256 / STG.E.256)!
__device__ __forceinline__ void ldg256_f32(const float* p, float dst[8]) {
    asm volatile(
        "ld.global.nc.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=f"(dst[0]), "=f"(dst[1]), "=f"(dst[2]), "=f"(dst[3]),
          "=f"(dst[4]), "=f"(dst[5]), "=f"(dst[6]), "=f"(dst[7])
        : "l"(p)
    );
}

__device__ __forceinline__ void stg256_f32(float* p, const float src[8]) {
    asm volatile(
        "st.global.v8.f32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n"
        :: "l"(p),
           "f"(src[0]), "f"(src[1]), "f"(src[2]), "f"(src[3]),
           "f"(src[4]), "f"(src[5]), "f"(src[6]), "f"(src[7])
        : "memory"
    );
}
#endif

__device__ __forceinline__ uint32_t load_u32_bytes(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

__device__ __forceinline__ uint32_t pack4_lo_nibbles(uint32_t q4) {
    uint32_t u = q4 & 0x0F0F0F0Fu;
    u = (u | (u >> 4)) & 0x00FF00FFu;
    return (u | (u >> 8)) & 0xFFFFu;
}

__device__ __forceinline__ uint32_t pack4_hi_nibbles(uint32_t q4) {
    uint32_t u = (q4 >> 4) & 0x0F0F0F0Fu;
    u = (u | (u >> 4)) & 0x00FF00FFu;
    return (u | (u >> 8)) & 0xFFFFu;
}

__device__ __forceinline__ float half_u16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ int dp4a(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    int8_t* pa = (int8_t*)&a;
    int8_t* pb = (int8_t*)&b;
    return c + pa[0]*pb[0] + pa[1]*pb[1] + pa[2]*pb[2] + pa[3]*pb[3];
#endif
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ void warp_store_q8_1(float v, block_q8_1* dst, int lane) {
    float amax = warp_reduce_max_abs(v);
    float d = amax / 127.0f;
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(v * inv_d)));
    float sum_q = (float)warp_reduce_sum_i32(q);
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) {
        dst->d = d;
        dst->s = d * sum_q;
    }
}

// =========================================================================
// 1. Activation Quantization FP32 -> Q8_1 (1 warp per 32-element block)
// =========================================================================
__global__ void quantize_f32_to_q8_1_kernel(const float* __restrict__ x,
                                            block_q8_1* __restrict__ y,
                                            int total_blocks) {
    int bid = blockIdx.x * blockDim.y + threadIdx.y;
    if (bid >= total_blocks) return;
    int lane = threadIdx.x; // 0..31
    warp_store_q8_1(x[(size_t)bid * 32 + lane], &y[bid], lane);
}

// =========================================================================
// 2. Cooperative 32-Lane Superblock Turing __dp4a Helpers (Unpack-Once Multi-Token!)
//    Unpacks weight block ONCE into registers and dots against TILE_M tokens ->
//    100% active lanes + 128B coalesced GDDR6 loads + ZERO local-memory spills!
// =========================================================================

template <int TILE_M>
__device__ __forceinline__ void coop_q8_0_step_multi(const block_q8_0* w_row,
                                                     const block_q8_1* x_base,
                                                     const int32_t* tok_idx, int n_toks,
                                                     int nb_x, int b4, int lane, float* acc) {
    int bi = b4 + (lane >> 3);
    int j  = lane & 7;
    const block_q8_0& w = w_row[bi];
    int wi = load_i32_u(w.qs + j * 4);
    float wd = half_u16_to_f32(load_u16_u(&w.d));
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < n_toks) {
            const block_q8_1& x = x_base[(size_t)tok_idx[t] * nb_x + bi];
            int xi = *reinterpret_cast<const int*>(x.qs + j * 4);
            acc[t] += wd * x.d * (float)dp4a(wi, xi, 0);
        }
    }
}

// Zero-LUT exact hardware POPC for ksigns_iq2xs[idx] (verified bit-exact for all 0..127!)
__device__ __forceinline__ uint32_t ksigns_iq2xs_popc(uint32_t idx) {
    return idx | ((__popc(idx) & 1u) << 7);
}

// Apply 4 sign bits s4 (bit j=1 -> negate byte j) to 4 unsigned grid bytes g4 (0..127),
// 100% carry-free with single-instruction inline PTX LOP3 (0xD8 = (neg & m) | (g4 & ~m))!
__device__ __forceinline__ int apply_iq_signs_4x(uint32_t g4, uint32_t s4) {
    uint32_t m   = ((s4 * 0x00204081u) & 0x01010101u) * 0xFFu;
    uint32_t neg = (0x80808080u - g4) ^ 0x80808080u;
    uint32_t res;
    asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(res) : "r"(g4), "r"(neg), "r"(m));
    return (int)res;
}

template <int TILE_M>
__device__ __forceinline__ void coop_iq2_xxs_block_multi(const block_iq2_xxs& w,
                                                         const block_q8_1* x_base,
                                                         const int32_t* tok_idx, int n_toks,
                                                         int nb_x, int b, int lane, float* acc) {
    int ib = lane >> 2; // 0..7
    int l  = lane & 3;  // 0..3 (8 weights per lane)
    uint32_t aux0 = (uint32_t)load_i32_u(w.qs + 4 * ib + 0);
    uint32_t aux1 = (uint32_t)load_i32_u(w.qs + 4 * ib + 2);
    uint64_t g8   = __ldg(&C_IQ2XXS_GRID[(aux0 >> (8 * l)) & 0xFFu]);
    uint32_t sgn  = ksigns_iq2xs_popc((aux1 >> (7 * l)) & 127u);
    int w0 = apply_iq_signs_4x((uint32_t)(g8 & 0xFFFFFFFFull), sgn & 0xFu);
    int w1 = apply_iq_signs_4x((uint32_t)(g8 >> 32),           sgn >> 4);
    float db = half_u16_to_f32(load_u16_u(&w.d)) * (0.5f + (float)(aux1 >> 28)) * 0.25f;
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < n_toks) {
            const block_q8_1& xb = x_base[(size_t)tok_idx[t] * nb_x + b * 8 + ib];
            const int* xi = reinterpret_cast<const int*>(xb.qs + l * 8);
            int s = dp4a(w0, xi[0], 0);
            s     = dp4a(w1, xi[1], s);
            acc[t] += db * xb.d * (float)s;
        }
    }
}

template <int TILE_M>
__device__ __forceinline__ void coop_iq2_xs_block_multi(const block_iq2_xs& w,
                                                        const block_q8_1* x_base,
                                                        const int32_t* tok_idx, int n_toks,
                                                        int nb_x, int b, int lane, float* acc) {
    int ib = lane >> 2;
    int l  = lane & 3;
    uint16_t q   = load_u16_u(w.qs + 4 * ib + l);
    uint64_t g8  = __ldg(&C_IQ2XS_GRID[q & 511u]);
    uint32_t sgn = ksigns_iq2xs_popc(q >> 9);
    int w0 = apply_iq_signs_4x((uint32_t)(g8 & 0xFFFFFFFFull), sgn & 0xFu);
    int w1 = apply_iq_signs_4x((uint32_t)(g8 >> 32),           sgn >> 4);
    uint8_t sc = (l >= 2) ? (w.scales[ib] >> 4) : (w.scales[ib] & 0xFu);
    float db = half_u16_to_f32(load_u16_u(&w.d)) * (0.5f + (float)sc) * 0.25f;
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < n_toks) {
            const block_q8_1& xb = x_base[(size_t)tok_idx[t] * nb_x + b * 8 + ib];
            const int* xi = reinterpret_cast<const int*>(xb.qs + l * 8);
            int s = dp4a(w0, xi[0], 0);
            s     = dp4a(w1, xi[1], s);
            acc[t] += db * xb.d * (float)s;
        }
    }
}

template <int TILE_M>
__device__ __forceinline__ void coop_iq2_s_block_multi(const block_iq2_s& w,
                                                       const block_q8_1* x_base,
                                                       const int32_t* tok_idx, int n_toks,
                                                       int nb_x, int b, int lane, float* acc) {
    int ib = lane >> 2;
    int l  = lane & 3;
    uint32_t gidx = (uint32_t)w.qs[4 * ib + l] | (((uint32_t)w.qh[ib] << (8 - 2 * l)) & 0x300u);
    uint64_t g8   = __ldg(&C_IQ2S_GRID[gidx]);
    uint32_t sgn  = w.qs[32 + 4 * ib + l];
    int w0 = apply_iq_signs_4x((uint32_t)(g8 & 0xFFFFFFFFull), sgn & 0xFu);
    int w1 = apply_iq_signs_4x((uint32_t)(g8 >> 32),           sgn >> 4);
    uint8_t sc = (l >= 2) ? (w.scales[ib] >> 4) : (w.scales[ib] & 0xFu);
    float db = half_u16_to_f32(load_u16_u(&w.d)) * (0.5f + (float)sc) * 0.25f;
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < n_toks) {
            const block_q8_1& xb = x_base[(size_t)tok_idx[t] * nb_x + b * 8 + ib];
            const int* xi = reinterpret_cast<const int*>(xb.qs + l * 8);
            int s = dp4a(w0, xi[0], 0);
            s     = dp4a(w1, xi[1], s);
            acc[t] += db * xb.d * (float)s;
        }
    }
}

template <int TILE_M>
__device__ __forceinline__ void coop_iq3_xxs_block_multi(const block_iq3_xxs& w,
                                                         const block_q8_1* x_base,
                                                         const int32_t* tok_idx, int n_toks,
                                                         int nb_x, int b, int lane, float* acc) {
    int ib = lane >> 2;
    int l  = lane & 3;
    uint32_t aux32 = (uint32_t)load_i32_u(w.qs + 64 + 4 * ib);
    uint32_t sgn   = ksigns_iq2xs_popc((aux32 >> (7 * l)) & 127u);
    int w0 = apply_iq_signs_4x(__ldg(&C_IQ3XXS_GRID[w.qs[8 * ib + 2 * l + 0]]), sgn & 0xFu);
    int w1 = apply_iq_signs_4x(__ldg(&C_IQ3XXS_GRID[w.qs[8 * ib + 2 * l + 1]]), sgn >> 4);
    float db = half_u16_to_f32(load_u16_u(&w.d)) * (0.5f + (float)(aux32 >> 28)) * 0.5f;
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < n_toks) {
            const block_q8_1& xb = x_base[(size_t)tok_idx[t] * nb_x + b * 8 + ib];
            const int* xi = reinterpret_cast<const int*>(xb.qs + l * 8);
            int s = dp4a(w0, xi[0], 0);
            s     = dp4a(w1, xi[1], s);
            acc[t] += db * xb.d * (float)s;
        }
    }
}

template <int TILE_M>
__device__ __forceinline__ void coop_iq3_s_block_multi(const block_iq3_s& w,
                                                       const block_q8_1* x_base,
                                                       const int32_t* tok_idx, int n_toks,
                                                       int nb_x, int b, int lane, float* acc) {
    int ib = lane >> 2;
    int l  = lane & 3;
    uint32_t g0  = (uint32_t)w.qs[8 * ib + 2 * l + 0] | (((uint32_t)w.qh[ib] << (8 - 2 * l)) & 256u);
    uint32_t g1  = (uint32_t)w.qs[8 * ib + 2 * l + 1] | (((uint32_t)w.qh[ib] << (7 - 2 * l)) & 256u);
    uint32_t sgn = w.signs[4 * ib + l];
    int w0 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[g0]), sgn & 0xFu);
    int w1 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[g1]), sgn >> 4);
    uint8_t sc4 = (ib & 1) ? (w.scales[ib >> 1] >> 4) : (w.scales[ib >> 1] & 0xFu);
    float db = half_u16_to_f32(load_u16_u(&w.d)) * (float)(1 + 2 * sc4);
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < n_toks) {
            const block_q8_1& xb = x_base[(size_t)tok_idx[t] * nb_x + b * 8 + ib];
            const int* xi = reinterpret_cast<const int*>(xb.qs + l * 8);
            int s = dp4a(w0, xi[0], 0);
            s     = dp4a(w1, xi[1], s);
            acc[t] += db * xb.d * (float)s;
        }
    }
}

template <int TILE_M>
__device__ __forceinline__ void coop_iq4_xs_block_multi(const block_iq4_xs& w,
                                                        const block_q8_1* x_base,
                                                        const int32_t* tok_idx, int n_toks,
                                                        int nb_x, int b, int lane, float* acc) {
    int ib    = lane >> 2;
    int chunk = lane & 3;
    float d = half_u16_to_f32(w.d);
    int ls = ((w.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((w.scales_h >> (2 * ib)) & 3) << 4);
    float dl = d * (float)(ls - 32);

    uint32_t q4 = *reinterpret_cast<const uint32_t*>(w.qs + lane * 4);
    int w_lo = decode_iq4nl_4x(pack4_lo_nibbles(q4));
    int w_hi = decode_iq4nl_4x(pack4_hi_nibbles(q4));

    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < n_toks) {
            const block_q8_1& xb = x_base[(size_t)tok_idx[t] * nb_x + b * 8 + ib];
            int x_lo = *reinterpret_cast<const int*>(xb.qs + chunk * 4);
            int x_hi = *reinterpret_cast<const int*>(xb.qs + 16 + chunk * 4);
            int ia = dp4a(w_lo, x_lo, 0);
            ia = dp4a(w_hi, x_hi, ia);
            acc[t] += dl * xb.d * (float)ia;
        }
    }
}

// =========================================================================
// Bank-Conflict-Free (BCF) Lane-Indexed SoA Shared Memory (4 superblocks/warp!)
// 100% coalesced LDS.128 / LDS.64 with ZERO shared-memory bank conflicts!
// =========================================================================
template <int TILE_M>
struct SmemBCF {
    int4   q0[TILE_M][32];
    int4   q1[TILE_M][32];
    float2 ds0[TILE_M][32];
    float2 ds1[TILE_M][32];
};

// Loader for IQ4_XS: lane l = (bo=l>>3, ib=l&7) -> q0 = xb.qs[0..15], q1 = xb.qs[16..31], ds0.x = xb.d
template <int TILE_M>
__device__ __forceinline__ void load_x4_bcf_iq4xs(const block_q8_1* __restrict__ X,
                                                  const int32_t* tok_idx,
                                                  SmemBCF<TILE_M>& sm,
                                                  int n_toks, int nb_x,
                                                  int b0, int nb_w, int tid, int nthreads) {
    int tot = n_toks << 5;
    for (int idx = tid; idx < tot; idx += nthreads) {
        int t  = idx >> 5;
        int l  = idx & 31;
        int bo = l >> 3;
        int ib = l & 7;
        if (b0 + bo < nb_w) {
            const block_q8_1& xb = X[(size_t)tok_idx[t] * nb_x + (size_t)(b0 + bo) * 8 + ib];
            const int2* p = reinterpret_cast<const int2*>(xb.qs);
            sm.q0[t][l]  = make_int4(p[0].x, p[0].y, p[1].x, p[1].y);
            sm.q1[t][l]  = make_int4(p[2].x, p[2].y, p[3].x, p[3].y);
            sm.ds0[t][l] = make_float2(xb.d, 0.0f);
        }
    }
}

// Loader for Q4_K / Q5_K: lane l = (bo=l>>3, pair=(l>>1)&3, h16=l&1) -> ib0=pair*2, ib1=pair*2+1
template <int TILE_M>
__device__ __forceinline__ void load_x4_bcf_k45(const block_q8_1* __restrict__ X,
                                                const int32_t* tok_idx,
                                                SmemBCF<TILE_M>& sm,
                                                int n_toks, int nb_x,
                                                int b0, int nb_w, int tid, int nthreads) {
    int tot = n_toks << 5;
    for (int idx = tid; idx < tot; idx += nthreads) {
        int t   = idx >> 5;
        int l   = idx & 31;
        int bo  = l >> 3;
        int pr  = (l >> 1) & 3;
        int h16 = l & 1;
        if (b0 + bo < nb_w) {
            size_t base = (size_t)tok_idx[t] * nb_x + (size_t)(b0 + bo) * 8 + pr * 2;
            const block_q8_1& xb0 = X[base];
            const block_q8_1& xb1 = X[base + 1];
            const int2* p0 = reinterpret_cast<const int2*>(xb0.qs + h16 * 16);
            const int2* p1 = reinterpret_cast<const int2*>(xb1.qs + h16 * 16);
            sm.q0[t][l]  = make_int4(p0[0].x, p0[0].y, p0[1].x, p0[1].y);
            sm.q1[t][l]  = make_int4(p1[0].x, p1[0].y, p1[1].x, p1[1].y);
            sm.ds0[t][l] = make_float2(xb0.d, xb0.s);
            sm.ds1[t][l] = make_float2(xb1.d, xb1.s);
        }
    }
}

// Loader for Q6_K: lane l = (bo=l>>3, hi=(l>>2)&1, p1=(l>>1)&1, h16=l&1)
template <int TILE_M>
__device__ __forceinline__ void load_x4_bcf_k6(const block_q8_1* __restrict__ X,
                                               const int32_t* tok_idx,
                                               SmemBCF<TILE_M>& sm,
                                               int n_toks, int nb_x,
                                               int b0, int nb_w, int tid, int nthreads) {
    int tot = n_toks << 5;
    for (int idx = tid; idx < tot; idx += nthreads) {
        int t   = idx >> 5;
        int l   = idx & 31;
        int bo  = l >> 3;
        int hi  = (l >> 2) & 1;
        int p1  = (l >> 1) & 1;
        int h16 = l & 1;
        int ib0 = hi * 4 + p1;
        int ib1 = ib0 + 2;
        if (b0 + bo < nb_w) {
            size_t base = (size_t)tok_idx[t] * nb_x + (size_t)(b0 + bo) * 8;
            const block_q8_1& xb0 = X[base + ib0];
            const block_q8_1& xb1 = X[base + ib1];
            const int2* p0  = reinterpret_cast<const int2*>(xb0.qs + h16 * 16);
            const int2* p1p = reinterpret_cast<const int2*>(xb1.qs + h16 * 16);
            sm.q0[t][l]  = make_int4(p0[0].x, p0[0].y, p0[1].x, p0[1].y);
            sm.q1[t][l]  = make_int4(p1p[0].x, p1p[0].y, p1p[1].x, p1p[1].y);
            sm.ds0[t][l] = make_float2(xb0.d, 0.0f);
            sm.ds1[t][l] = make_float2(xb1.d, 0.0f);
        }
    }
}

// 4-Superblock PTX PRMT IQ4_XS inner step using pre-loaded SmemBCF (2x uint2 loads = 16B = 32 weights/lane!)
template <int TILE_M, bool EXACT_M>
__device__ __forceinline__ void coop4_iq4_xs_dot_from_smem(const block_iq4_xs* __restrict__ w_row,
                                                           int b0, int nb_w,
                                                           const SmemBCF<TILE_M>& sm,
                                                           int n_toks, int lane, float* acc) {
    int b = b0 + (lane >> 3);
    int ib = lane & 7;
    if (b >= nb_w) return;
    const block_iq4_xs& w = w_row[b];
    float d = half_u16_to_f32(w.d);
    int ls = ((w.scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((w.scales_h >> (2 * ib)) & 3) << 4);
    float dl = d * (float)(ls - 32);

    // block_iq4_xs is 136 bytes (8-byte aligned), qs starts at +8 -> w.qs + ib*16 is ALWAYS 8-byte aligned!
    const uint2* qp = reinterpret_cast<const uint2*>(w.qs + ib * 16);
    uint2 q01 = __ldg(qp + 0);
    uint2 q23 = __ldg(qp + 1);

    int wl0 = decode_iq4nl_4x(pack4_lo_nibbles(q01.x));
    int wl1 = decode_iq4nl_4x(pack4_lo_nibbles(q01.y));
    int wl2 = decode_iq4nl_4x(pack4_lo_nibbles(q23.x));
    int wl3 = decode_iq4nl_4x(pack4_lo_nibbles(q23.y));

    int wh0 = decode_iq4nl_4x(pack4_hi_nibbles(q01.x));
    int wh1 = decode_iq4nl_4x(pack4_hi_nibbles(q01.y));
    int wh2 = decode_iq4nl_4x(pack4_hi_nibbles(q23.x));
    int wh3 = decode_iq4nl_4x(pack4_hi_nibbles(q23.y));

    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (EXACT_M || t < n_toks) {
            int4 xlo = sm.q0[t][lane];
            int4 xhi = sm.q1[t][lane];
            float xd = sm.ds0[t][lane].x;
            int s = dp4a(wl0, xlo.x, 0);
            s     = dp4a(wl1, xlo.y, s);
            s     = dp4a(wl2, xlo.z, s);
            s     = dp4a(wl3, xlo.w, s);
            s     = dp4a(wh0, xhi.x, s);
            s     = dp4a(wh1, xhi.y, s);
            s     = dp4a(wh2, xhi.z, s);
            s     = dp4a(wh3, xhi.w, s);
            acc[t] += dl * xd * (float)s;
        }
    }
}

// 4-Superblock BCF-SMEM IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S inner steps!
// Shares exact same SmemBCF + load_x4_bcf_iq4xs staging (b = b0 + (lane>>3), ib = lane&7)!
template <int TILE_M, bool EXACT_M>
__device__ __forceinline__ void coop4_iq2_xxs_dot_from_smem(const block_iq2_xxs* __restrict__ w_row,
                                                            int b0, int nb_w,
                                                            const SmemBCF<TILE_M>& sm,
                                                            int n_toks, int lane, float* acc) {
    int b  = b0 + (lane >> 3);
    int ib = lane & 7;
    if (b >= nb_w) return;
    const block_iq2_xxs& w = w_row[b];
    uint32_t aux0 = (uint32_t)load_i32_u(w.qs + 4 * ib + 0);
    uint32_t aux1 = (uint32_t)load_i32_u(w.qs + 4 * ib + 2);
    float db = half_u16_to_f32(load_u16_u(&w.d)) * (0.5f + (float)(aux1 >> 28)) * 0.25f;

    uint64_t g0 = __ldg(&C_IQ2XXS_GRID[(aux0 >>  0) & 0xFFu]);
    uint64_t g1 = __ldg(&C_IQ2XXS_GRID[(aux0 >>  8) & 0xFFu]);
    uint64_t g2 = __ldg(&C_IQ2XXS_GRID[(aux0 >> 16) & 0xFFu]);
    uint64_t g3 = __ldg(&C_IQ2XXS_GRID[(aux0 >> 24) & 0xFFu]);
    uint32_t s0 = ksigns_iq2xs_popc((aux1 >>  0) & 127u);
    uint32_t s1 = ksigns_iq2xs_popc((aux1 >>  7) & 127u);
    uint32_t s2 = ksigns_iq2xs_popc((aux1 >> 14) & 127u);
    uint32_t s3 = ksigns_iq2xs_popc((aux1 >> 21) & 127u);

    int wl0 = apply_iq_signs_4x((uint32_t)g0, s0 & 0xFu), wl1 = apply_iq_signs_4x((uint32_t)(g0 >> 32), s0 >> 4);
    int wl2 = apply_iq_signs_4x((uint32_t)g1, s1 & 0xFu), wl3 = apply_iq_signs_4x((uint32_t)(g1 >> 32), s1 >> 4);
    int wh0 = apply_iq_signs_4x((uint32_t)g2, s2 & 0xFu), wh1 = apply_iq_signs_4x((uint32_t)(g2 >> 32), s2 >> 4);
    int wh2 = apply_iq_signs_4x((uint32_t)g3, s3 & 0xFu), wh3 = apply_iq_signs_4x((uint32_t)(g3 >> 32), s3 >> 4);

    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (EXACT_M || t < n_toks) {
            int4 xlo = sm.q0[t][lane];
            int4 xhi = sm.q1[t][lane];
            float xd = sm.ds0[t][lane].x;
            int s = dp4a(wl0, xlo.x, 0); s = dp4a(wl1, xlo.y, s); s = dp4a(wl2, xlo.z, s); s = dp4a(wl3, xlo.w, s);
            s     = dp4a(wh0, xhi.x, s); s = dp4a(wh1, xhi.y, s); s = dp4a(wh2, xhi.z, s); s = dp4a(wh3, xhi.w, s);
            acc[t] += db * xd * (float)s;
        }
    }
}

template <int TILE_M, bool EXACT_M>
__device__ __forceinline__ void coop4_iq2_xs_dot_from_smem(const block_iq2_xs* __restrict__ w_row,
                                                           int b0, int nb_w,
                                                           const SmemBCF<TILE_M>& sm,
                                                           int n_toks, int lane, float* acc) {
    int b  = b0 + (lane >> 3);
    int ib = lane & 7;
    if (b >= nb_w) return;
    const block_iq2_xs& w = w_row[b];
    float d   = half_u16_to_f32(load_u16_u(&w.d));
    uint8_t sc = w.scales[ib];
    float db0 = d * (0.5f + (float)(sc & 0xFu)) * 0.25f;
    float db1 = d * (0.5f + (float)(sc >>  4)) * 0.25f;

    uint16_t q0 = load_u16_u(w.qs + 4 * ib + 0), q1 = load_u16_u(w.qs + 4 * ib + 1);
    uint16_t q2 = load_u16_u(w.qs + 4 * ib + 2), q3 = load_u16_u(w.qs + 4 * ib + 3);
    uint64_t g0 = __ldg(&C_IQ2XS_GRID[q0 & 511u]), g1 = __ldg(&C_IQ2XS_GRID[q1 & 511u]);
    uint64_t g2 = __ldg(&C_IQ2XS_GRID[q2 & 511u]), g3 = __ldg(&C_IQ2XS_GRID[q3 & 511u]);
    uint32_t s0 = ksigns_iq2xs_popc(q0 >> 9), s1 = ksigns_iq2xs_popc(q1 >> 9);
    uint32_t s2 = ksigns_iq2xs_popc(q2 >> 9), s3 = ksigns_iq2xs_popc(q3 >> 9);

    int wl0 = apply_iq_signs_4x((uint32_t)g0, s0 & 0xFu), wl1 = apply_iq_signs_4x((uint32_t)(g0 >> 32), s0 >> 4);
    int wl2 = apply_iq_signs_4x((uint32_t)g1, s1 & 0xFu), wl3 = apply_iq_signs_4x((uint32_t)(g1 >> 32), s1 >> 4);
    int wh0 = apply_iq_signs_4x((uint32_t)g2, s2 & 0xFu), wh1 = apply_iq_signs_4x((uint32_t)(g2 >> 32), s2 >> 4);
    int wh2 = apply_iq_signs_4x((uint32_t)g3, s3 & 0xFu), wh3 = apply_iq_signs_4x((uint32_t)(g3 >> 32), s3 >> 4);

    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (EXACT_M || t < n_toks) {
            int4 xlo = sm.q0[t][lane];
            int4 xhi = sm.q1[t][lane];
            float xd = sm.ds0[t][lane].x;
            int sl = dp4a(wl0, xlo.x, 0); sl = dp4a(wl1, xlo.y, sl); sl = dp4a(wl2, xlo.z, sl); sl = dp4a(wl3, xlo.w, sl);
            int sh = dp4a(wh0, xhi.x, 0); sh = dp4a(wh1, xhi.y, sh); sh = dp4a(wh2, xhi.z, sh); sh = dp4a(wh3, xhi.w, sh);
            acc[t] += xd * (db0 * (float)sl + db1 * (float)sh);
        }
    }
}

template <int TILE_M, bool EXACT_M>
__device__ __forceinline__ void coop4_iq2_s_dot_from_smem(const block_iq2_s* __restrict__ w_row,
                                                          int b0, int nb_w,
                                                          const SmemBCF<TILE_M>& sm,
                                                          int n_toks, int lane, float* acc) {
    int b  = b0 + (lane >> 3);
    int ib = lane & 7;
    if (b >= nb_w) return;
    const block_iq2_s& w = w_row[b];
    float d    = half_u16_to_f32(load_u16_u(&w.d));
    uint8_t sc = w.scales[ib];
    float db0  = d * (0.5f + (float)(sc & 0xFu)) * 0.25f;
    float db1  = d * (0.5f + (float)(sc >>  4)) * 0.25f;

    uint32_t q4 = (uint32_t)load_i32_u(w.qs + 4 * ib);
    uint32_t s4 = (uint32_t)load_i32_u(w.qs + 32 + 4 * ib);
    uint32_t qh = w.qh[ib];

    uint64_t g0 = __ldg(&C_IQ2S_GRID[((q4 >>  0) & 0xFFu) | ((qh << 8) & 0x300u)]);
    uint64_t g1 = __ldg(&C_IQ2S_GRID[((q4 >>  8) & 0xFFu) | ((qh << 6) & 0x300u)]);
    uint64_t g2 = __ldg(&C_IQ2S_GRID[((q4 >> 16) & 0xFFu) | ((qh << 4) & 0x300u)]);
    uint64_t g3 = __ldg(&C_IQ2S_GRID[((q4 >> 24) & 0xFFu) | ((qh << 2) & 0x300u)]);

    int wl0 = apply_iq_signs_4x((uint32_t)g0, (s4 >>  0) & 0xFu), wl1 = apply_iq_signs_4x((uint32_t)(g0 >> 32), (s4 >>  4) & 0xFu);
    int wl2 = apply_iq_signs_4x((uint32_t)g1, (s4 >>  8) & 0xFu), wl3 = apply_iq_signs_4x((uint32_t)(g1 >> 32), (s4 >> 12) & 0xFu);
    int wh0 = apply_iq_signs_4x((uint32_t)g2, (s4 >> 16) & 0xFu), wh1 = apply_iq_signs_4x((uint32_t)(g2 >> 32), (s4 >> 20) & 0xFu);
    int wh2 = apply_iq_signs_4x((uint32_t)g3, (s4 >> 24) & 0xFu), wh3 = apply_iq_signs_4x((uint32_t)(g3 >> 32), (s4 >> 28) & 0xFu);

    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (EXACT_M || t < n_toks) {
            int4 xlo = sm.q0[t][lane];
            int4 xhi = sm.q1[t][lane];
            float xd = sm.ds0[t][lane].x;
            int sl = dp4a(wl0, xlo.x, 0); sl = dp4a(wl1, xlo.y, sl); sl = dp4a(wl2, xlo.z, sl); sl = dp4a(wl3, xlo.w, sl);
            int sh = dp4a(wh0, xhi.x, 0); sh = dp4a(wh1, xhi.y, sh); sh = dp4a(wh2, xhi.z, sh); sh = dp4a(wh3, xhi.w, sh);
            acc[t] += xd * (db0 * (float)sl + db1 * (float)sh);
        }
    }
}

template <int TILE_M, bool EXACT_M>
__device__ __forceinline__ void coop4_iq3_xxs_dot_from_smem(const block_iq3_xxs* __restrict__ w_row,
                                                            int b0, int nb_w,
                                                            const SmemBCF<TILE_M>& sm,
                                                            int n_toks, int lane, float* acc) {
    int b  = b0 + (lane >> 3);
    int ib = lane & 7;
    if (b >= nb_w) return;
    const block_iq3_xxs& w = w_row[b];
    uint32_t aux32 = (uint32_t)load_i32_u(w.qs + 64 + 4 * ib);
    float db = half_u16_to_f32(load_u16_u(&w.d)) * (0.5f + (float)(aux32 >> 28)) * 0.5f;

    uint32_t qlo = (uint32_t)load_i32_u(w.qs + 8 * ib + 0);
    uint32_t qhi = (uint32_t)load_i32_u(w.qs + 8 * ib + 4);
    uint32_t s0 = ksigns_iq2xs_popc((aux32 >>  0) & 127u);
    uint32_t s1 = ksigns_iq2xs_popc((aux32 >>  7) & 127u);
    uint32_t s2 = ksigns_iq2xs_popc((aux32 >> 14) & 127u);
    uint32_t s3 = ksigns_iq2xs_popc((aux32 >> 21) & 127u);

    int wl0 = apply_iq_signs_4x(__ldg(&C_IQ3XXS_GRID[(qlo >>  0) & 0xFFu]), s0 & 0xFu);
    int wl1 = apply_iq_signs_4x(__ldg(&C_IQ3XXS_GRID[(qlo >>  8) & 0xFFu]), s0 >> 4);
    int wl2 = apply_iq_signs_4x(__ldg(&C_IQ3XXS_GRID[(qlo >> 16) & 0xFFu]), s1 & 0xFu);
    int wl3 = apply_iq_signs_4x(__ldg(&C_IQ3XXS_GRID[(qlo >> 24) & 0xFFu]), s1 >> 4);
    int wh0 = apply_iq_signs_4x(__ldg(&C_IQ3XXS_GRID[(qhi >>  0) & 0xFFu]), s2 & 0xFu);
    int wh1 = apply_iq_signs_4x(__ldg(&C_IQ3XXS_GRID[(qhi >>  8) & 0xFFu]), s2 >> 4);
    int wh2 = apply_iq_signs_4x(__ldg(&C_IQ3XXS_GRID[(qhi >> 16) & 0xFFu]), s3 & 0xFu);
    int wh3 = apply_iq_signs_4x(__ldg(&C_IQ3XXS_GRID[(qhi >> 24) & 0xFFu]), s3 >> 4);

    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (EXACT_M || t < n_toks) {
            int4 xlo = sm.q0[t][lane];
            int4 xhi = sm.q1[t][lane];
            float xd = sm.ds0[t][lane].x;
            int s = dp4a(wl0, xlo.x, 0); s = dp4a(wl1, xlo.y, s); s = dp4a(wl2, xlo.z, s); s = dp4a(wl3, xlo.w, s);
            s     = dp4a(wh0, xhi.x, s); s = dp4a(wh1, xhi.y, s); s = dp4a(wh2, xhi.z, s); s = dp4a(wh3, xhi.w, s);
            acc[t] += db * xd * (float)s;
        }
    }
}

template <int TILE_M, bool EXACT_M>
__device__ __forceinline__ void coop4_iq3_s_dot_from_smem(const block_iq3_s* __restrict__ w_row,
                                                          int b0, int nb_w,
                                                          const SmemBCF<TILE_M>& sm,
                                                          int n_toks, int lane, float* acc) {
    int b  = b0 + (lane >> 3);
    int ib = lane & 7;
    if (b >= nb_w) return;
    const block_iq3_s& w = w_row[b];
    uint8_t sc4 = (ib & 1) ? (w.scales[ib >> 1] >> 4) : (w.scales[ib >> 1] & 0xFu);
    float db = half_u16_to_f32(load_u16_u(&w.d)) * (float)(1 + 2 * sc4);

    uint32_t qlo = (uint32_t)load_i32_u(w.qs + 8 * ib + 0);
    uint32_t qhi = (uint32_t)load_i32_u(w.qs + 8 * ib + 4);
    uint32_t s4  = (uint32_t)load_i32_u(w.signs + 4 * ib);
    uint32_t qh  = w.qh[ib];

    int wl0 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((qlo >>  0) & 0xFFu) | ((qh << 8) & 256u)]), (s4 >>  0) & 0xFu);
    int wl1 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((qlo >>  8) & 0xFFu) | ((qh << 7) & 256u)]), (s4 >>  4) & 0xFu);
    int wl2 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((qlo >> 16) & 0xFFu) | ((qh << 6) & 256u)]), (s4 >>  8) & 0xFu);
    int wl3 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((qlo >> 24) & 0xFFu) | ((qh << 5) & 256u)]), (s4 >> 12) & 0xFu);
    int wh0 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((qhi >>  0) & 0xFFu) | ((qh << 4) & 256u)]), (s4 >> 16) & 0xFu);
    int wh1 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((qhi >>  8) & 0xFFu) | ((qh << 3) & 256u)]), (s4 >> 20) & 0xFu);
    int wh2 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((qhi >> 16) & 0xFFu) | ((qh << 2) & 256u)]), (s4 >> 24) & 0xFu);
    int wh3 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((qhi >> 24) & 0xFFu) | ((qh << 1) & 256u)]), (s4 >> 28) & 0xFu);

    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (EXACT_M || t < n_toks) {
            int4 xlo = sm.q0[t][lane];
            int4 xhi = sm.q1[t][lane];
            float xd = sm.ds0[t][lane].x;
            int s = dp4a(wl0, xlo.x, 0); s = dp4a(wl1, xlo.y, s); s = dp4a(wl2, xlo.z, s); s = dp4a(wl3, xlo.w, s);
            s     = dp4a(wh0, xhi.x, s); s = dp4a(wh1, xhi.y, s); s = dp4a(wh2, xhi.z, s); s = dp4a(wh3, xhi.w, s);
            acc[t] += db * xd * (float)s;
        }
    }
}

template <int TILE_M, bool EXACT_M>
__device__ __forceinline__ void coop4_q4_K_smem(const block_q4_K* __restrict__ w_row, int nb_w,
                                                const block_q8_1* __restrict__ X,
                                                const int32_t* tok_idx,
                                                SmemBCF<TILE_M>& sm,
                                                int n_toks, int nb_x,
                                                int lane, int tid, int nthreads, bool row_valid, float* acc) {
    int b_off  = lane >> 3;
    int sl     = lane & 7;
    int pair   = sl >> 1;
    int half16 = sl & 1;
    int ib0    = pair * 2;
    int ib1    = ib0 + 1;
    int boff   = half16 * 16;

    for (int b0 = 0; b0 < nb_w; b0 += 4) {
        load_x4_bcf_k45<TILE_M>(X, tok_idx, sm, n_toks, nb_x, b0, nb_w, tid, nthreads);
        __syncthreads();

        int b = b0 + b_off;
        if (row_valid && b < nb_w) {
            const block_q4_K& w = w_row[b];
            float d    = half_u16_to_f32(w.d);
            float dmin = half_u16_to_f32(w.dmin);
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(ib0, w.scales, sc0, m0);
            get_scale_min_k4(ib1, w.scales, sc1, m1);

            uint4 q16 = *reinterpret_cast<const uint4*>(w.qs + pair * 32 + boff);
            {
                float d0 = d * (float)sc0, dm0 = dmin * (float)m0;
                int w0 = (int)(q16.x & 0x0F0F0F0Fu);
                int w1 = (int)(q16.y & 0x0F0F0F0Fu);
                int w2 = (int)(q16.z & 0x0F0F0F0Fu);
                int w3 = (int)(q16.w & 0x0F0F0F0Fu);
                #pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    if (EXACT_M || t < n_toks) {
                        int4 xv = sm.q0[t][lane];
                        float2 ds = sm.ds0[t][lane];
                        int s = dp4a(w0, xv.x, 0);
                        s     = dp4a(w1, xv.y, s);
                        s     = dp4a(w2, xv.z, s);
                        s     = dp4a(w3, xv.w, s);
                        float res = d0 * ds.x * (float)s;
                        if (half16 == 0) res -= dm0 * ds.y;
                        acc[t] += res;
                    }
                }
            }
            {
                float d1 = d * (float)sc1, dm1 = dmin * (float)m1;
                int w0 = (int)((q16.x >> 4) & 0x0F0F0F0Fu);
                int w1 = (int)((q16.y >> 4) & 0x0F0F0F0Fu);
                int w2 = (int)((q16.z >> 4) & 0x0F0F0F0Fu);
                int w3 = (int)((q16.w >> 4) & 0x0F0F0F0Fu);
                #pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    if (EXACT_M || t < n_toks) {
                        int4 xv = sm.q1[t][lane];
                        float2 ds = sm.ds1[t][lane];
                        int s = dp4a(w0, xv.x, 0);
                        s     = dp4a(w1, xv.y, s);
                        s     = dp4a(w2, xv.z, s);
                        s     = dp4a(w3, xv.w, s);
                        float res = d1 * ds.x * (float)s;
                        if (half16 == 0) res -= dm1 * ds.y;
                        acc[t] += res;
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int TILE_M, bool EXACT_M>
__device__ __forceinline__ void coop4_q5_K_smem(const block_q5_K* __restrict__ w_row, int nb_w,
                                                const block_q8_1* __restrict__ X,
                                                const int32_t* tok_idx,
                                                SmemBCF<TILE_M>& sm,
                                                int n_toks, int nb_x,
                                                int lane, int tid, int nthreads, bool row_valid, float* acc) {
    int b_off  = lane >> 3;
    int sl     = lane & 7;
    int pair   = sl >> 1;
    int half16 = sl & 1;
    int ib0    = pair * 2;
    int ib1    = ib0 + 1;
    int boff   = half16 * 16;

    for (int b0 = 0; b0 < nb_w; b0 += 4) {
        load_x4_bcf_k45<TILE_M>(X, tok_idx, sm, n_toks, nb_x, b0, nb_w, tid, nthreads);
        __syncthreads();

        int b = b0 + b_off;
        if (row_valid && b < nb_w) {
            const block_q5_K& w = w_row[b];
            float d    = half_u16_to_f32(w.d);
            float dmin = half_u16_to_f32(w.dmin);
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(ib0, w.scales, sc0, m0);
            get_scale_min_k4(ib1, w.scales, sc1, m1);

            uint4 ql = __ldg(reinterpret_cast<const uint4*>(w.qs + pair * 32 + boff));
            uint4 qh = __ldg(reinterpret_cast<const uint4*>(w.qh + boff));

            {
                float d0 = d * (float)sc0, dm0 = (half16 == 0) ? (dmin * (float)m0) : 0.0f;
                int w0 = (int)((ql.x & 0x0F0F0F0Fu) | (((qh.x >> ib0) & 0x01010101u) << 4));
                int w1 = (int)((ql.y & 0x0F0F0F0Fu) | (((qh.y >> ib0) & 0x01010101u) << 4));
                int w2 = (int)((ql.z & 0x0F0F0F0Fu) | (((qh.z >> ib0) & 0x01010101u) << 4));
                int w3 = (int)((ql.w & 0x0F0F0F0Fu) | (((qh.w >> ib0) & 0x01010101u) << 4));
                #pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    if (EXACT_M || t < n_toks) {
                        int4 xv = sm.q0[t][lane];
                        float2 ds = sm.ds0[t][lane];
                        int s = dp4a(w0, xv.x, 0);
                        s     = dp4a(w1, xv.y, s);
                        s     = dp4a(w2, xv.z, s);
                        s     = dp4a(w3, xv.w, s);
                        acc[t] += d0 * ds.x * (float)s - dm0 * ds.y;
                    }
                }
            }
            {
                float d1 = d * (float)sc1, dm1 = (half16 == 0) ? (dmin * (float)m1) : 0.0f;
                int w0 = (int)(((ql.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> ib1) & 0x01010101u) << 4));
                int w1 = (int)(((ql.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> ib1) & 0x01010101u) << 4));
                int w2 = (int)(((ql.z >> 4) & 0x0F0F0F0Fu) | (((qh.z >> ib1) & 0x01010101u) << 4));
                int w3 = (int)(((ql.w >> 4) & 0x0F0F0F0Fu) | (((qh.w >> ib1) & 0x01010101u) << 4));
                #pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    if (EXACT_M || t < n_toks) {
                        int4 xv = sm.q1[t][lane];
                        float2 ds = sm.ds1[t][lane];
                        int s = dp4a(w0, xv.x, 0);
                        s     = dp4a(w1, xv.y, s);
                        s     = dp4a(w2, xv.z, s);
                        s     = dp4a(w3, xv.w, s);
                        acc[t] += d1 * ds.x * (float)s - dm1 * ds.y;
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int TILE_M, bool EXACT_M>
__device__ __forceinline__ void coop4_q6_K_smem(const block_q6_K* __restrict__ w_row, int nb_w,
                                                const block_q8_1* __restrict__ X,
                                                const int32_t* tok_idx,
                                                SmemBCF<TILE_M>& sm,
                                                int n_toks, int nb_x,
                                                int lane, int tid, int nthreads, bool row_valid, float* acc) {
    int b_off  = lane >> 3;
    int sl     = lane & 7;
    int half_i = sl >> 2;
    int p1     = (sl >> 1) & 1;
    int half16 = sl & 1;
    int ib0    = half_i * 4 + p1;
    int ib1    = ib0 + 2;
    int boff   = half16 * 16;
    int sh0    = p1 * 2;
    int sh1    = (p1 + 2) * 2;

    auto sign6 = [](uint32_t q) -> int {
        uint32_t m = (~q) & 0x20202020u;
        return (int)((q & 0x1F1F1F1Fu) | (m | (m << 1) | (m << 2)));
    };

    for (int b0 = 0; b0 < nb_w; b0 += 4) {
        load_x4_bcf_k6<TILE_M>(X, tok_idx, sm, n_toks, nb_x, b0, nb_w, tid, nthreads);
        __syncthreads();

        int b = b0 + b_off;
        if (row_valid && b < nb_w) {
            const block_q6_K& w = w_row[b];
            float d_blk = half_u16_to_f32(load_u16_u(&w.d));
            const uint16_t* ql16 = reinterpret_cast<const uint16_t*>(w.ql + half_i * 64 + p1 * 32 + boff);
            const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(w.qh + half_i * 32 + boff);
            uint32_t ql[4], qh[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                ql[i] = (uint32_t)ql16[2 * i] | ((uint32_t)ql16[2 * i + 1] << 16);
                qh[i] = (uint32_t)qh16[2 * i] | ((uint32_t)qh16[2 * i + 1] << 16);
            }

            {
                float d0 = d_blk * (float)w.scales[ib0 * 2 + half16];
                int w0 = sign6((ql[0] & 0x0F0F0F0Fu) | (((qh[0] >> sh0) & 0x03030303u) << 4));
                int w1 = sign6((ql[1] & 0x0F0F0F0Fu) | (((qh[1] >> sh0) & 0x03030303u) << 4));
                int w2 = sign6((ql[2] & 0x0F0F0F0Fu) | (((qh[2] >> sh0) & 0x03030303u) << 4));
                int w3 = sign6((ql[3] & 0x0F0F0F0Fu) | (((qh[3] >> sh0) & 0x03030303u) << 4));
                #pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    if (EXACT_M || t < n_toks) {
                        int4 xv = sm.q0[t][lane];
                        float xd = sm.ds0[t][lane].x;
                        int s = dp4a(w0, xv.x, 0);
                        s     = dp4a(w1, xv.y, s);
                        s     = dp4a(w2, xv.z, s);
                        s     = dp4a(w3, xv.w, s);
                        acc[t] += d0 * xd * (float)s;
                    }
                }
            }
            {
                float d1 = d_blk * (float)w.scales[ib1 * 2 + half16];
                int w0 = sign6(((ql[0] >> 4) & 0x0F0F0F0Fu) | (((qh[0] >> sh1) & 0x03030303u) << 4));
                int w1 = sign6(((ql[1] >> 4) & 0x0F0F0F0Fu) | (((qh[1] >> sh1) & 0x03030303u) << 4));
                int w2 = sign6(((ql[2] >> 4) & 0x0F0F0F0Fu) | (((qh[2] >> sh1) & 0x03030303u) << 4));
                int w3 = sign6(((ql[3] >> 4) & 0x0F0F0F0Fu) | (((qh[3] >> sh1) & 0x03030303u) << 4));
                #pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    if (EXACT_M || t < n_toks) {
                        int4 xv = sm.q1[t][lane];
                        float xd = sm.ds1[t][lane].x;
                        int s = dp4a(w0, xv.x, 0);
                        s     = dp4a(w1, xv.y, s);
                        s     = dp4a(w2, xv.z, s);
                        s     = dp4a(w3, xv.w, s);
                        acc[t] += d1 * xd * (float)s;
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int TILE_M>
__device__ __forceinline__ void coop_q4_K_block_multi(const block_q4_K& w,
                                                      const block_q8_1* x_base,
                                                      const int32_t* tok_idx, int n_toks,
                                                      int nb_x, int b, int lane, float* acc) {
    int pair = lane >> 3;
    int sub  = (lane >> 2) & 1;
    int c    = lane & 3;
    int is   = pair * 2 + sub;

    uint8_t sc, m;
    get_scale_min_k4(is, w.scales, sc, m);
    const int* q4 = reinterpret_cast<const int*>(w.qs + pair * 32 + c * 8);
    int shift = sub * 4;
    int w0 = (q4[0] >> shift) & 0x0F0F0F0F;
    int w1 = (q4[1] >> shift) & 0x0F0F0F0F;
    float dsc  = half_u16_to_f32(w.d) * (float)sc;
    float dmin_m = (c == 0) ? (half_u16_to_f32(w.dmin) * (float)m) : 0.0f;

    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < n_toks) {
            const block_q8_1& xb = x_base[(size_t)tok_idx[t] * nb_x + b * 8 + is];
            const int* xi = reinterpret_cast<const int*>(xb.qs + c * 8);
            int ia = dp4a(w0, xi[0], 0);
            ia = dp4a(w1, xi[1], ia);
            acc[t] += dsc * xb.d * (float)ia - dmin_m * xb.s;
        }
    }
}

template <int TILE_M>
__device__ __forceinline__ void coop_q5_K_block_multi(const block_q5_K& w,
                                                      const block_q8_1* x_base,
                                                      const int32_t* tok_idx, int n_toks,
                                                      int nb_x, int b, int lane, float* acc) {
    int pair = lane >> 3;
    int sub  = (lane >> 2) & 1;
    int c    = lane & 3;
    int is   = pair * 2 + sub;
    int l0   = c * 8;
    int hb_shift = pair * 2 + sub;

    uint8_t sc, m;
    get_scale_min_k4(is, w.scales, sc, m);
    const uint8_t* ql = w.qs + pair * 32 + l0;
    const uint8_t* qh = w.qh + l0;

    int wv0 = 0, wv1 = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int nib0 = sub ? (ql[k]     >> 4) : (ql[k]     & 0xF);
        int nib1 = sub ? (ql[4 + k] >> 4) : (ql[4 + k] & 0xF);
        wv0 |= ((nib0 | (((qh[k]     >> hb_shift) & 1) << 4)) << (8 * k));
        wv1 |= ((nib1 | (((qh[4 + k] >> hb_shift) & 1) << 4)) << (8 * k));
    }
    float dsc    = half_u16_to_f32(w.d) * (float)sc;
    float dmin_m = (c == 0) ? (half_u16_to_f32(w.dmin) * (float)m) : 0.0f;

    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < n_toks) {
            const block_q8_1& xb = x_base[(size_t)tok_idx[t] * nb_x + b * 8 + is];
            const int* xi = reinterpret_cast<const int*>(xb.qs + l0);
            int ia = dp4a(wv0, xi[0], 0);
            ia = dp4a(wv1, xi[1], ia);
            acc[t] += dsc * xb.d * (float)ia - dmin_m * xb.s;
        }
    }
}

template <int TILE_M>
__device__ __forceinline__ void coop_q6_K_block_multi(const block_q6_K& w,
                                                      const block_q8_1* x_base,
                                                      const int32_t* tok_idx, int n_toks,
                                                      int nb_x, int b, int lane, float* acc) {
    int half_idx = lane >> 4;
    int q_idx    = (lane >> 2) & 3;
    int sub16    = (lane >> 1) & 1;
    int part     = lane & 1;
    int l0       = sub16 * 16 + part * 8;

    const uint8_t* ql = w.ql + half_idx * 64 + ((q_idx & 1) ? 32 : 0) + l0;
    const uint8_t* qh = w.qh + half_idx * 32 + l0;
    int ql_shift = (q_idx >= 2) ? 4 : 0;
    int qh_shift = q_idx * 2;
    float dsc = half_u16_to_f32(load_u16_u(&w.d)) * (float)w.scales[half_idx * 8 + q_idx * 2 + sub16];

    int wv0 = 0, wv1 = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int8_t v0 = (int8_t)((((ql[k]     >> ql_shift) & 0xF) | (((qh[k]     >> qh_shift) & 3) << 4)) - 32);
        int8_t v1 = (int8_t)((((ql[4 + k] >> ql_shift) & 0xF) | (((qh[4 + k] >> qh_shift) & 3) << 4)) - 32);
        wv0 |= ((int)(uint8_t)v0 << (8 * k));
        wv1 |= ((int)(uint8_t)v1 << (8 * k));
    }

    int xb_off = b * 8 + half_idx * 4 + q_idx;
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < n_toks) {
            const block_q8_1& xb = x_base[(size_t)tok_idx[t] * nb_x + xb_off];
            const int* xi = reinterpret_cast<const int*>(xb.qs + l0);
            int ia = dp4a(wv0, xi[0], 0);
            ia = dp4a(wv1, xi[1], ia);
            acc[t] += dsc * xb.d * (float)ia;
        }
    }
}

// Bank-Conflict-Free (BCF) 2-Lanes/Block SoA Shared Memory for Q8_0 (16 blocks = 512 elements per barrier!)
// Each lane loads 16 bytes (4 int32s -> 4 __dp4a ops accumulated in int before 1 FP32 FMA!):
// 4x fewer scale conversions, 4x fewer I2F+FMAs, 1.6x smaller SMEM, ZERO bank conflicts!
template <int TILE_M>
struct SmemBCF_Q8 {
    int4  xq[TILE_M][32];
    float xd[TILE_M][32];
};

// Safe aligned 32-bit loader for 2-byte aligned block_q8_0 (34 bytes = 2B d + 32B qs).
// Zero out-of-bounds reads; coalesces across warp via __ldg + hardware funnelshift!
__device__ __forceinline__ void load_q8_0_half16(const block_q8_0& w, int half16,
                                                 float& wd, int4& wq) {
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(&w);
    if (((uintptr_t)bp & 2u) == 0u) {
        // &w is 4-byte aligned: half16=0 -> base=bp+0 (bytes 0..17); half16=1 -> base=bp+16 (bytes 16..33)
        const uint8_t* base = bp + half16 * 16;
        const uint32_t* p = reinterpret_cast<const uint32_t*>(base);
        uint32_t u0   = __ldg(p + 0);
        uint32_t u1   = __ldg(p + 1);
        uint32_t u2   = __ldg(p + 2);
        uint32_t u3   = __ldg(p + 3);
        uint32_t tail = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(base + 16));
        wd   = half_u16_to_f32((half16 == 0) ? (uint16_t)(u0 & 0xFFFFu) : __ldg(&w.d));
        wq.x = (int)__funnelshift_r(u0, u1, 16);
        wq.y = (int)__funnelshift_r(u1, u2, 16);
        wq.z = (int)__funnelshift_r(u2, u3, 16);
        wq.w = (int)__funnelshift_r(u3, tail, 16);
    } else {
        // &w is 2 mod 4 -> w.qs (+2) is 4-byte aligned!
        wd = half_u16_to_f32(__ldg(&w.d));
        const uint32_t* p = reinterpret_cast<const uint32_t*>(w.qs + half16 * 16);
        wq.x = (int)__ldg(p + 0);
        wq.y = (int)__ldg(p + 1);
        wq.z = (int)__ldg(p + 2);
        wq.w = (int)__ldg(p + 3);
    }
}

template <int TILE_M, bool EXACT_M>
__device__ __forceinline__ void coop16_q8_0_smem(const block_q8_0* __restrict__ w_row, int nb_x,
                                                 const block_q8_1* __restrict__ X,
                                                 const int32_t* tok_idx,
                                                 SmemBCF_Q8<TILE_M>& sm,
                                                 int n_toks, int lane, int tid, int nthreads,
                                                 bool row_valid, float* acc) {
    int b_off  = lane >> 1; // 0..15
    int half16 = lane & 1;  // 0 or 1
    int tot    = n_toks << 5; // n_toks * 32

    for (int b0 = 0; b0 < nb_x; b0 += 16) {
        for (int idx = tid; idx < tot; idx += nthreads) {
            int t  = idx >> 5;
            int l  = idx & 31;
            int bi = b0 + (l >> 1);
            if (bi < nb_x) {
                const block_q8_1& xb = X[(size_t)tok_idx[t] * nb_x + bi];
                const int2* p = reinterpret_cast<const int2*>(xb.qs + (l & 1) * 16);
                sm.xq[t][l] = make_int4(p[0].x, p[0].y, p[1].x, p[1].y);
                sm.xd[t][l] = xb.d;
            }
        }
        __syncthreads();

        int bi = b0 + b_off;
        if (row_valid && bi < nb_x) {
            float wd;
            int4  wq;
            load_q8_0_half16(w_row[bi], half16, wd, wq);
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (EXACT_M || t < n_toks) {
                    int4 xv = sm.xq[t][lane];
                    int s = dp4a(wq.x, xv.x, 0);
                    s     = dp4a(wq.y, xv.y, s);
                    s     = dp4a(wq.z, xv.z, s);
                    s     = dp4a(wq.w, xv.w, s);
                    acc[t] += wd * sm.xd[t][lane] * (float)s;
                }
            }
        }
        __syncthreads();
    }
}

// High-Occupancy Split-K Q8_0 Linear Kernel for small-N shapes (hc_down_inject 260x8192, shexp 512x2048):
// 1 row/CTA x 4 K-split warps (blockDim(32, 4)) -> 260-512 CTAs across 36 SMs (90-100% occupancy!),
// X fits 100% in Turing L1/L2 cache (zero loop barriers!), deterministic 4-warp SMEM reduction!
template <int TILE_M, bool EXACT_M>
__global__ void __launch_bounds__(128, 4) matmul_q8_0_splitk_kernel(const block_q8_0* __restrict__ W,
                                                                    const block_q8_1* __restrict__ X,
                                                                    float* __restrict__ Y,
                                                                    int M, int N, int K) {
    int row = blockIdx.x;
    if (row >= N) return;
    int m_base = blockIdx.y * TILE_M;
    int lane   = threadIdx.x; // 0..31
    int ks     = threadIdx.y; // 0..3 (4 K-splits)
    int n_toks = EXACT_M ? TILE_M : min(TILE_M, M - m_base);
    int nb_x   = K >> 5;
    int b_off  = lane >> 1;
    int half16 = lane & 1;

    const block_q8_0* w_row = W + (size_t)row * nb_x;
    float acc[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    for (int b0 = ks * 16; b0 < nb_x; b0 += 64) {
        int bi = b0 + b_off;
        if (bi < nb_x) {
            float wd;
            int4  wq;
            load_q8_0_half16(w_row[bi], half16, wd, wq);
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (EXACT_M || t < n_toks) {
                    const block_q8_1& xb = X[(size_t)(m_base + t) * nb_x + bi];
                    const int2* xp = reinterpret_cast<const int2*>(xb.qs + half16 * 16);
                    int2 x01 = __ldg(xp + 0);
                    int2 x23 = __ldg(xp + 1);
                    int s = dp4a(wq.x, x01.x, 0);
                    s     = dp4a(wq.y, x01.y, s);
                    s     = dp4a(wq.z, x23.x, s);
                    s     = dp4a(wq.w, x23.y, s);
                    acc[t] += wd * __ldg(&xb.d) * (float)s;
                }
            }
        }
    }

    __shared__ float s_red[4][TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (EXACT_M || t < n_toks) {
            float v = warp_reduce_sum(acc[t]);
            if (lane == 0) s_red[ks][t] = v;
        }
    }
    __syncthreads();
    if (ks == 0 && lane < n_toks) {
        Y[(size_t)(m_base + lane) * N + row] =
            s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
    }
}

// Ultra-Fast Small-K Q6_K Kernel (nb_w < 4, e.g. hc_up 8192x256!):
// 4 rows/warp x 8 warps = 32 rows/CTA share a single tiny SMEM copy of X (32x X reuse, zero bank conflicts!)
template <int TILE_M, bool EXACT_M>
__global__ void __launch_bounds__(256, 2) matmul_q6_K_smallk_kernel(const block_q6_K* __restrict__ W,
                                                                    const block_q8_1* __restrict__ X,
                                                                    float* __restrict__ Y,
                                                                    int M, int N, int K) {
    int lane    = threadIdx.x;       // 0..31
    int sub_row = lane >> 3;         // 0..3 (4 rows per warp!)
    int sl      = lane & 7;          // 0..7 (8 lanes per block_q6_K)
    int row     = blockIdx.x * 32 + threadIdx.y * 4 + sub_row;
    bool row_valid = (row < N);
    int m_base  = blockIdx.y * TILE_M;
    int tid     = threadIdx.y * 32 + lane;
    int n_toks  = EXACT_M ? TILE_M : min(TILE_M, M - m_base);
    int nb_x    = K >> 5;
    int nb_w    = K >> 8;

    int half_i = sl >> 2;
    int p1     = (sl >> 1) & 1;
    int half16 = sl & 1;
    int ib0    = half_i * 4 + p1;
    int ib1    = ib0 + 2;
    int boff   = half16 * 16;
    int sh0    = p1 * 2;
    int sh1    = (p1 + 2) * 2;

    auto sign6 = [](uint32_t q) -> int {
        uint32_t m = (~q) & 0x20202020u;
        return (int)((q & 0x1F1F1F1Fu) | (m | (m << 1) | (m << 2)));
    };

    __shared__ int4  sm_q0[TILE_M][8];
    __shared__ int4  sm_q1[TILE_M][8];
    __shared__ float sm_d0[TILE_M][8];
    __shared__ float sm_d1[TILE_M][8];

    const block_q6_K* w_row = W + (size_t)row * nb_w;
    float acc[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    int tot = n_toks << 3; // n_toks * 8
    for (int b = 0; b < nb_w; ++b) {
        if (tid < tot) {
            int t   = tid >> 3;
            int s   = tid & 7;
            int hi  = s >> 2;
            int lp1 = (s >> 1) & 1;
            int h16 = s & 1;
            int lib0 = hi * 4 + lp1;
            int lib1 = lib0 + 2;
            size_t base = (size_t)(m_base + t) * nb_x + (size_t)b * 8;
            const block_q8_1& xb0 = X[base + lib0];
            const block_q8_1& xb1 = X[base + lib1];
            const int2* p0  = reinterpret_cast<const int2*>(xb0.qs + h16 * 16);
            const int2* p1p = reinterpret_cast<const int2*>(xb1.qs + h16 * 16);
            sm_q0[t][s] = make_int4(p0[0].x, p0[0].y, p0[1].x, p0[1].y);
            sm_q1[t][s] = make_int4(p1p[0].x, p1p[0].y, p1p[1].x, p1p[1].y);
            sm_d0[t][s] = xb0.d;
            sm_d1[t][s] = xb1.d;
        }
        __syncthreads();

        if (row_valid) {
            const block_q6_K& w = w_row[b];
            float d_blk = half_u16_to_f32(__ldg(&w.d));
            const uint16_t* ql16 = reinterpret_cast<const uint16_t*>(w.ql + half_i * 64 + p1 * 32 + boff);
            const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(w.qh + half_i * 32 + boff);
            uint32_t ql[4], qh[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                ql[i] = (uint32_t)__ldg(&ql16[2 * i]) | ((uint32_t)__ldg(&ql16[2 * i + 1]) << 16);
                qh[i] = (uint32_t)__ldg(&qh16[2 * i]) | ((uint32_t)__ldg(&qh16[2 * i + 1]) << 16);
            }
            {
                float d0 = d_blk * (float)__ldg(&w.scales[ib0 * 2 + half16]);
                int w0 = sign6((ql[0] & 0x0F0F0F0Fu) | (((qh[0] >> sh0) & 0x03030303u) << 4));
                int w1 = sign6((ql[1] & 0x0F0F0F0Fu) | (((qh[1] >> sh0) & 0x03030303u) << 4));
                int w2 = sign6((ql[2] & 0x0F0F0F0Fu) | (((qh[2] >> sh0) & 0x03030303u) << 4));
                int w3 = sign6((ql[3] & 0x0F0F0F0Fu) | (((qh[3] >> sh0) & 0x03030303u) << 4));
                #pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    if (EXACT_M || t < n_toks) {
                        int4 xv = sm_q0[t][sl];
                        int s = dp4a(w0, xv.x, 0);
                        s     = dp4a(w1, xv.y, s);
                        s     = dp4a(w2, xv.z, s);
                        s     = dp4a(w3, xv.w, s);
                        acc[t] += d0 * sm_d0[t][sl] * (float)s;
                    }
                }
            }
            {
                float d1 = d_blk * (float)__ldg(&w.scales[ib1 * 2 + half16]);
                int w0 = sign6(((ql[0] >> 4) & 0x0F0F0F0Fu) | (((qh[0] >> sh1) & 0x03030303u) << 4));
                int w1 = sign6(((ql[1] >> 4) & 0x0F0F0F0Fu) | (((qh[1] >> sh1) & 0x03030303u) << 4));
                int w2 = sign6(((ql[2] >> 4) & 0x0F0F0F0Fu) | (((qh[2] >> sh1) & 0x03030303u) << 4));
                int w3 = sign6(((ql[3] >> 4) & 0x0F0F0F0Fu) | (((qh[3] >> sh1) & 0x03030303u) << 4));
                #pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    if (EXACT_M || t < n_toks) {
                        int4 xv = sm_q1[t][sl];
                        int s = dp4a(w0, xv.x, 0);
                        s     = dp4a(w1, xv.y, s);
                        s     = dp4a(w2, xv.z, s);
                        s     = dp4a(w3, xv.w, s);
                        acc[t] += d1 * sm_d1[t][sl] * (float)s;
                    }
                }
            }
        }
        if (nb_w > 1) __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (EXACT_M || t < n_toks) {
            float v = acc[t];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            if (row_valid && sl == 0) Y[(size_t)(m_base + t) * N + row] = v;
        }
    }
}

// =========================================================================
// 2b. Coalesced-SMEM + INT8 Tensor Core Kernels!
//     - Turing sm_75: mma.sync.m8n8k16 (8x8x16)
//     - Ampere/Ada/Blackwell sm_80+: 2-stage cp.async.cg DMA + wider
//       mma.sync.m16n8k32 (16x8x32) / m16n8k16 (16x8x16) + L2::256B prefetch!
// =========================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__global__ void __launch_bounds__(128, 4)
#else
__global__ void __launch_bounds__(256, 3)
#endif
matmul_q8_0_imma_kernel(
        const block_q8_0* __restrict__ W,
        const block_q8_1* __restrict__ X,
        float* __restrict__ Y,
        int M, int N, int K) {
    int warp   = threadIdx.y; // 0..3 (sm_80+) or 0..7 (sm_75)
    int lane   = threadIdx.x; // 0..31
    int tid    = warp * 32 + lane;
    int grp    = lane >> 2;   // 0..7
    int t4     = lane & 3;    // 0..3
    int m_base = blockIdx.y * 8;
    int cur_m  = min(8, M - m_base);
    int nb     = K >> 5;
    int tok0   = t4 * 2;
    int tok1   = t4 * 2 + 1;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int warp_row0 = (blockIdx.x * 4 + warp) * 16;
    int row_lo    = warp_row0 + grp;
    int row_hi    = row_lo + 8;

    __shared__ int      s_xq[4][8][9];
    __shared__ float    s_xd[4][8];
    alignas(8) __shared__ uint32_t s_w[4][16][34]; // 4 warps x 16 rows x 136 B = 8,704 B

    float acc_lo0 = 0.0f, acc_lo1 = 0.0f, acc_hi0 = 0.0f, acc_hi1 = 0.0f;
    bool aligned64 = (((uintptr_t)W & 7u) == 0u) && ((nb & 3) == 0);

    for (int b0 = 0; b0 < nb; b0 += 4) {
        int b_lim = min(4, nb - b0);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int idx = pass * 128 + tid;
            int blk = idx >> 6, rem = idx & 63, tok = rem >> 3, kw = rem & 7;
            if (blk < b_lim && tok < cur_m) {
                const block_q8_1& xb = X[(size_t)(m_base + tok) * nb + (b0 + blk)];
                s_xq[blk][tok][kw] = reinterpret_cast<const int*>(xb.qs)[kw];
                if (kw == 0) s_xd[blk][tok] = xb.d;
            } else {
                s_xq[blk][tok][kw] = 0;
                if (kw == 0) s_xd[blk][tok] = 0.0f;
            }
        }
        if (aligned64 && b_lim == 4) {
            // 16 rows x 17 uint2 (136 B) = 272 LDG.64 loads across 32 lanes (L2-cached __ldg!)
            #pragma unroll
            for (int c = lane; c < 272; c += 32) {
                int r  = c / 17;
                int q  = c - r * 17;
                int rr = min(warp_row0 + r, N - 1);
                const uint2* src64 = reinterpret_cast<const uint2*>(W + (size_t)rr * nb + b0);
                reinterpret_cast<uint2*>(s_w[warp][r])[q] = __ldg(src64 + q);
            }
        } else {
            int n_u16 = b_lim * 17;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                int rr = min(warp_row0 + r, N - 1);
                const uint16_t* src16 = reinterpret_cast<const uint16_t*>(W + (size_t)rr * nb + b0);
                uint16_t* dst16 = reinterpret_cast<uint16_t*>(s_w[warp][r]);
                dst16[lane]      = (lane < n_u16)      ? __ldg(src16 + lane)      : (uint16_t)0;
                dst16[lane + 32] = (lane + 32 < n_u16) ? __ldg(src16 + lane + 32) : (uint16_t)0;
                if (lane < 4) dst16[64 + lane] = (64 + lane < n_u16) ? __ldg(src16 + 64 + lane) : (uint16_t)0;
            }
        }
        __syncthreads();

        const uint16_t* lo16 = reinterpret_cast<const uint16_t*>(s_w[warp][grp]);
        const uint16_t* hi16 = reinterpret_cast<const uint16_t*>(s_w[warp][grp + 8]);
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            if (b0 + bi >= nb) break;
            const uint16_t* bpl = lo16 + bi * 17;
            const uint16_t* bph = hi16 + bi * 17;
            float dw_lo = half_u16_to_f32(bpl[0]);
            float dw_hi = half_u16_to_f32(bph[0]);
            int a0 = (int)bpl[1 + t4 * 2] | ((int)bpl[2 + t4 * 2] << 16);
            int a1 = (int)bph[1 + t4 * 2] | ((int)bph[2 + t4 * 2] << 16);
            int a2 = (int)bpl[9 + t4 * 2] | ((int)bpl[10 + t4 * 2] << 16);
            int a3 = (int)bph[9 + t4 * 2] | ((int)bph[10 + t4 * 2] << 16);

            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3,
                            s_xq[bi][grp][t4], s_xq[bi][grp][t4 + 4], 0, 0, 0, 0);
            float xd0 = s_xd[bi][tok0], xd1 = s_xd[bi][tok1];
            acc_lo0 += (dw_lo * xd0) * (float)c0;
            acc_lo1 += (dw_lo * xd1) * (float)c1;
            acc_hi0 += (dw_hi * xd0) * (float)c2;
            acc_hi1 += (dw_hi * xd1) * (float)c3;
        }
        __syncthreads();
    }

    if (row_lo < N) {
        if (tok0 < cur_m) Y[(size_t)(m_base + tok0) * N + row_lo] = acc_lo0;
        if (tok1 < cur_m) Y[(size_t)(m_base + tok1) * N + row_lo] = acc_lo1;
    }
    if (row_hi < N) {
        if (tok0 < cur_m) Y[(size_t)(m_base + tok0) * N + row_hi] = acc_hi0;
        if (tok1 < cur_m) Y[(size_t)(m_base + tok1) * N + row_hi] = acc_hi1;
    }
#else
    int warp_row0 = (blockIdx.x * 8 + warp) * 8;
    int row = warp_row0 + grp;

    __shared__ int      s_xq[4][8][9];
    __shared__ float    s_xd[4][8];
    __shared__ uint32_t s_w[8][8][34]; // 8 warps x 8 rows x 136 B = 8,704 B

    float acc0 = 0.0f, acc1 = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 4) {
        int b_lim = min(4, nb - b0);
        {
            int blk = tid >> 6;
            int rem = tid & 63;
            int tok = rem >> 3;
            int kw  = rem & 7;
            if (blk < b_lim && tok < cur_m) {
                const block_q8_1& xb = X[(size_t)(m_base + tok) * nb + (b0 + blk)];
                s_xq[blk][tok][kw] = reinterpret_cast<const int*>(xb.qs)[kw];
                if (kw == 0) s_xd[blk][tok] = xb.d;
            } else {
                s_xq[blk][tok][kw] = 0;
                if (kw == 0) s_xd[blk][tok] = 0.0f;
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int rr = min(warp_row0 + r, N - 1);
            const uint16_t* src16 = reinterpret_cast<const uint16_t*>(W + (size_t)rr * nb + b0);
            int n_u16 = b_lim * 17;
            int u0 = (lane * 2     < n_u16) ? (int)__ldg(src16 + lane * 2)     : 0;
            int u1 = (lane * 2 + 1 < n_u16) ? (int)__ldg(src16 + lane * 2 + 1) : 0;
            s_w[warp][r][lane] = (uint32_t)(u0 | (u1 << 16));
            if (lane < 2) {
                int idx = 32 + lane;
                int v0 = (idx * 2     < n_u16) ? (int)__ldg(src16 + idx * 2)     : 0;
                int v1 = (idx * 2 + 1 < n_u16) ? (int)__ldg(src16 + idx * 2 + 1) : 0;
                s_w[warp][r][idx] = (uint32_t)(v0 | (v1 << 16));
            }
        }
        __syncthreads();

        const uint16_t* my_row16 = reinterpret_cast<const uint16_t*>(s_w[warp][grp]);
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            if (b0 + bi >= nb) break;
            const uint16_t* bp = my_row16 + bi * 17;
            float dw = half_u16_to_f32(bp[0]);
            const uint16_t* qp0 = bp + 1 + t4 * 2;
            const uint16_t* qp1 = bp + 9 + t4 * 2;
            int wa0 = (int)qp0[0] | ((int)qp0[1] << 16);
            int wa1 = (int)qp1[0] | ((int)qp1[1] << 16);

            int c0 = 0, c1 = 0;
            mma_m8n8k16_s8(c0, c1, wa0, s_xq[bi][grp][t4],     c0, c1);
            mma_m8n8k16_s8(c0, c1, wa1, s_xq[bi][grp][t4 + 4], c0, c1);

            acc0 += (dw * s_xd[bi][tok0]) * (float)c0;
            acc1 += (dw * s_xd[bi][tok1]) * (float)c1;
        }
        __syncthreads();
    }

    if (row < N) {
        if (tok0 < cur_m) Y[(size_t)(m_base + tok0) * N + row] = acc0;
        if (tok1 < cur_m) Y[(size_t)(m_base + tok1) * N + row] = acc1;
    }
#endif
}

__global__ void __launch_bounds__(256, 3) matmul_q4_K_imma_kernel(
        const block_q4_K* __restrict__ W,
        const block_q8_1* __restrict__ X,
        float* __restrict__ Y,
        int M, int N, int K) {
    int warp   = threadIdx.y; // 0..7
    int lane   = threadIdx.x; // 0..31
    int tid    = warp * 32 + lane;
    int grp    = lane >> 2;   // 0..7
    int t4     = lane & 3;    // 0..3
    int m_base = blockIdx.y * 8;
    int cur_m  = min(8, M - m_base);
    int nb_w   = K >> 8;
    int nb_x   = K >> 5;
    int tok0   = t4 * 2;
    int tok1   = t4 * 2 + 1;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int wp      = warp >> 1; // 0..3
    int half    = warp & 1;  // 0..1
    int tid64   = half * 32 + lane;
    int wp_row0 = (blockIdx.x * 4 + wp) * 16;
    int row_lo  = wp_row0 + grp;
    int row_hi  = row_lo + 8;

    __shared__ int      s_xq[2][8][8][9];             // 4,608 B
    __shared__ float    s_xd[2][8][8];                // 512 B
    __shared__ float    s_xs[2][8][8];                // 512 B
    alignas(16) __shared__ uint32_t s_w[2][4][16][36]; // 18,432 B (2-stage cp.async.cg!)
    __shared__ float    s_red[4][32][4];              // 2,048 B

    auto issue_stage = [&](int st, int b) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int idx = pass * 256 + tid;
            int sb = idx >> 6, rem = idx & 63, tok = rem >> 3, kw = rem & 7;
            if (tok < cur_m) {
                const block_q8_1& xb = X[(size_t)(m_base + tok) * nb_x + b * 8 + sb];
                s_xq[st][sb][tok][kw] = reinterpret_cast<const int*>(xb.qs)[kw];
                if (kw == 0) { s_xd[st][sb][tok] = xb.d; s_xs[st][sb][tok] = xb.s; }
            } else {
                s_xq[st][sb][tok][kw] = 0;
                if (kw == 0) { s_xd[st][sb][tok] = 0.0f; s_xs[st][sb][tok] = 0.0f; }
            }
        }
        // 16 rows x 9 chunks of 16 B = 144 cp.async.cg transfers across 64 threads!
        #pragma unroll
        for (int c = tid64; c < 144; c += 64) {
            int r  = c / 9;
            int q  = c - r * 9;
            int rr = min(wp_row0 + r, N - 1);
            const uint8_t* src = reinterpret_cast<const uint8_t*>(W + (size_t)rr * nb_w + b) + q * 16;
            uint8_t* dst = reinterpret_cast<uint8_t*>(s_w[st][wp][r]) + q * 16;
            cp_async_cg_16(dst, src);
        }
        cp_async_commit();
    };

    float acc_lo0 = 0.0f, acc_lo1 = 0.0f, acc_hi0 = 0.0f, acc_hi1 = 0.0f;
    issue_stage(0, 0);

    for (int b = 0; b < nb_w; ++b) {
        int cur = b & 1;
        if (b + 1 < nb_w) {
            issue_stage(cur ^ 1, b + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const uint32_t* wbl = s_w[cur][wp][grp];
        const uint32_t* wbh = s_w[cur][wp][grp + 8];

        auto unpack_half_sc = [&](const uint32_t* wb, float& d, float& dmin, uint8_t sc[4], uint8_t mn[4]) {
            uint32_t dd = wb[0];
            d    = half_u16_to_f32((uint16_t)(dd & 0xFFFFu));
            dmin = half_u16_to_f32((uint16_t)(dd >> 16));
            uint32_t sc0 = wb[1], sc1 = wb[2], sc2 = wb[3];
            if (half == 0) {
                sc[0] = (sc0      ) & 63; sc[1] = (sc0 >>  8) & 63; sc[2] = (sc0 >> 16) & 63; sc[3] = (sc0 >> 24) & 63;
                mn[0] = (sc1      ) & 63; mn[1] = (sc1 >>  8) & 63; mn[2] = (sc1 >> 16) & 63; mn[3] = (sc1 >> 24) & 63;
            } else {
                sc[0] = ((sc2      ) & 15) | (((sc0 >>  6) & 3) << 4);
                sc[1] = ((sc2 >>  8) & 15) | (((sc0 >> 14) & 3) << 4);
                sc[2] = ((sc2 >> 16) & 15) | (((sc0 >> 22) & 3) << 4);
                sc[3] = ((sc2 >> 24) & 15) | (((sc0 >> 30) & 3) << 4);
                mn[0] = ((sc2 >>  4) & 15) | (((sc1 >>  6) & 3) << 4);
                mn[1] = ((sc2 >> 12) & 15) | (((sc1 >> 14) & 3) << 4);
                mn[2] = ((sc2 >> 20) & 15) | (((sc1 >> 22) & 3) << 4);
                mn[3] = ((sc2 >> 28) & 15) | (((sc1 >> 30) & 3) << 4);
            }
        };

        float d_lo, dm_lo, d_hi, dm_hi;
        uint8_t sc_lo[4], mn_lo[4], sc_hi[4], mn_hi[4];
        unpack_half_sc(wbl, d_lo, dm_lo, sc_lo, mn_lo);
        unpack_half_sc(wbh, d_hi, dm_hi, sc_hi, mn_hi);

        const uint32_t* qspl = wbl + 4;
        const uint32_t* qsph = wbh + 4;
        int g0 = half * 2;
        #pragma unroll
        for (int gi = 0; gi < 2; ++gi) {
            int g = g0 + gi;
            uint32_t ql0 = qspl[g * 8 + t4], ql1 = qspl[g * 8 + 4 + t4];
            uint32_t qh0 = qsph[g * 8 + t4], qh1 = qsph[g * 8 + 4 + t4];

            int sb0 = 2 * g;
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            mma_m16n8k32_s8(c0, c1, c2, c3,
                            (int)(ql0 & 0x0F0F0F0Fu), (int)(qh0 & 0x0F0F0F0Fu),
                            (int)(ql1 & 0x0F0F0F0Fu), (int)(qh1 & 0x0F0F0F0Fu),
                            s_xq[cur][sb0][grp][t4], s_xq[cur][sb0][grp][t4 + 4], 0, 0, 0, 0);
            acc_lo0 += (d_lo * (float)sc_lo[gi*2]) * s_xd[cur][sb0][tok0] * (float)c0 - (dm_lo * (float)mn_lo[gi*2]) * s_xs[cur][sb0][tok0];
            acc_lo1 += (d_lo * (float)sc_lo[gi*2]) * s_xd[cur][sb0][tok1] * (float)c1 - (dm_lo * (float)mn_lo[gi*2]) * s_xs[cur][sb0][tok1];
            acc_hi0 += (d_hi * (float)sc_hi[gi*2]) * s_xd[cur][sb0][tok0] * (float)c2 - (dm_hi * (float)mn_hi[gi*2]) * s_xs[cur][sb0][tok0];
            acc_hi1 += (d_hi * (float)sc_hi[gi*2]) * s_xd[cur][sb0][tok1] * (float)c3 - (dm_hi * (float)mn_hi[gi*2]) * s_xs[cur][sb0][tok1];

            int sb1 = 2 * g + 1;
            c0 = 0; c1 = 0; c2 = 0; c3 = 0;
            mma_m16n8k32_s8(c0, c1, c2, c3,
                            (int)((ql0 >> 4) & 0x0F0F0F0Fu), (int)((qh0 >> 4) & 0x0F0F0F0Fu),
                            (int)((ql1 >> 4) & 0x0F0F0F0Fu), (int)((qh1 >> 4) & 0x0F0F0F0Fu),
                            s_xq[cur][sb1][grp][t4], s_xq[cur][sb1][grp][t4 + 4], 0, 0, 0, 0);
            acc_lo0 += (d_lo * (float)sc_lo[gi*2+1]) * s_xd[cur][sb1][tok0] * (float)c0 - (dm_lo * (float)mn_lo[gi*2+1]) * s_xs[cur][sb1][tok0];
            acc_lo1 += (d_lo * (float)sc_lo[gi*2+1]) * s_xd[cur][sb1][tok1] * (float)c1 - (dm_lo * (float)mn_lo[gi*2+1]) * s_xs[cur][sb1][tok1];
            acc_hi0 += (d_hi * (float)sc_hi[gi*2+1]) * s_xd[cur][sb1][tok0] * (float)c2 - (dm_hi * (float)mn_hi[gi*2+1]) * s_xs[cur][sb1][tok0];
            acc_hi1 += (d_hi * (float)sc_hi[gi*2+1]) * s_xd[cur][sb1][tok1] * (float)c3 - (dm_hi * (float)mn_hi[gi*2+1]) * s_xs[cur][sb1][tok1];
        }
        __syncthreads();
    }

    if (half == 1) {
        s_red[wp][lane][0] = acc_lo0; s_red[wp][lane][1] = acc_lo1;
        s_red[wp][lane][2] = acc_hi0; s_red[wp][lane][3] = acc_hi1;
    }
    __syncthreads();
    if (half == 0) {
        acc_lo0 += s_red[wp][lane][0]; acc_lo1 += s_red[wp][lane][1];
        acc_hi0 += s_red[wp][lane][2]; acc_hi1 += s_red[wp][lane][3];
        if (row_lo < N) {
            if (tok0 < cur_m) Y[(size_t)(m_base + tok0) * N + row_lo] = acc_lo0;
            if (tok1 < cur_m) Y[(size_t)(m_base + tok1) * N + row_lo] = acc_lo1;
        }
        if (row_hi < N) {
            if (tok0 < cur_m) Y[(size_t)(m_base + tok0) * N + row_hi] = acc_hi0;
            if (tok1 < cur_m) Y[(size_t)(m_base + tok1) * N + row_hi] = acc_hi1;
        }
    }
#else
    int warp_row0 = (blockIdx.x * 8 + warp) * 8;
    int row  = warp_row0 + grp;

    __shared__ int      s_xq[8][8][9]; // 2,304 B
    __shared__ float    s_xd[8][8];    // 256 B
    __shared__ float    s_xs[8][8];    // 256 B
    __shared__ uint32_t s_w[8][8][36]; // 8 warps x 8 rows x 144 B = 9,216 B

    float acc0 = 0.0f, acc1 = 0.0f;

    for (int b = 0; b < nb_w; ++b) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int idx = pass * 256 + tid;
            int sb  = idx >> 6;
            int rem = idx & 63;
            int tok = rem >> 3;
            int kw  = rem & 7;
            if (tok < cur_m) {
                const block_q8_1& xb = X[(size_t)(m_base + tok) * nb_x + b * 8 + sb];
                s_xq[sb][tok][kw] = reinterpret_cast<const int*>(xb.qs)[kw];
                if (kw == 0) { s_xd[sb][tok] = xb.d; s_xs[sb][tok] = xb.s; }
            } else {
                s_xq[sb][tok][kw] = 0;
                if (kw == 0) { s_xd[sb][tok] = 0.0f; s_xs[sb][tok] = 0.0f; }
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int rr = min(warp_row0 + r, N - 1);
            const uint32_t* src32 = reinterpret_cast<const uint32_t*>(W + (size_t)rr * nb_w + b);
            s_w[warp][r][lane] = __ldg(src32 + lane);
            if (lane < 4) s_w[warp][r][32 + lane] = __ldg(src32 + 32 + lane);
        }
        __syncthreads();

        const uint32_t* wb = s_w[warp][grp];
        uint32_t dd = wb[0];
        float d    = half_u16_to_f32((uint16_t)(dd & 0xFFFFu));
        float dmin = half_u16_to_f32((uint16_t)(dd >> 16));
        uint32_t sc0 = wb[1], sc1 = wb[2], sc2 = wb[3];

        uint8_t sc[8], mn[8];
        sc[0] = (sc0      ) & 63; sc[1] = (sc0 >>  8) & 63; sc[2] = (sc0 >> 16) & 63; sc[3] = (sc0 >> 24) & 63;
        mn[0] = (sc1      ) & 63; mn[1] = (sc1 >>  8) & 63; mn[2] = (sc1 >> 16) & 63; mn[3] = (sc1 >> 24) & 63;
        sc[4] = ((sc2      ) & 15) | (((sc0 >>  6) & 3) << 4);
        sc[5] = ((sc2 >>  8) & 15) | (((sc0 >> 14) & 3) << 4);
        sc[6] = ((sc2 >> 16) & 15) | (((sc0 >> 22) & 3) << 4);
        sc[7] = ((sc2 >> 24) & 15) | (((sc0 >> 30) & 3) << 4);
        mn[4] = ((sc2 >>  4) & 15) | (((sc1 >>  6) & 3) << 4);
        mn[5] = ((sc2 >> 12) & 15) | (((sc1 >> 14) & 3) << 4);
        mn[6] = ((sc2 >> 20) & 15) | (((sc1 >> 22) & 3) << 4);
        mn[7] = ((sc2 >> 28) & 15) | (((sc1 >> 30) & 3) << 4);

        const uint32_t* qsp = wb + 4;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t q0 = qsp[g * 8 + t4];
            uint32_t q1 = qsp[g * 8 + 4 + t4];

            int c0 = 0, c1 = 0;
            mma_m8n8k16_s8(c0, c1, (int)(q0 & 0x0F0F0F0Fu), s_xq[2*g][grp][t4],     c0, c1);
            mma_m8n8k16_s8(c0, c1, (int)(q1 & 0x0F0F0F0Fu), s_xq[2*g][grp][t4 + 4], c0, c1);
            acc0 += (d * (float)sc[2*g]) * s_xd[2*g][tok0] * (float)c0 - (dmin * (float)mn[2*g]) * s_xs[2*g][tok0];
            acc1 += (d * (float)sc[2*g]) * s_xd[2*g][tok1] * (float)c1 - (dmin * (float)mn[2*g]) * s_xs[2*g][tok1];

            c0 = 0; c1 = 0;
            mma_m8n8k16_s8(c0, c1, (int)((q0 >> 4) & 0x0F0F0F0Fu), s_xq[2*g+1][grp][t4],     c0, c1);
            mma_m8n8k16_s8(c0, c1, (int)((q1 >> 4) & 0x0F0F0F0Fu), s_xq[2*g+1][grp][t4 + 4], c0, c1);
            acc0 += (d * (float)sc[2*g+1]) * s_xd[2*g+1][tok0] * (float)c0 - (dmin * (float)mn[2*g+1]) * s_xs[2*g+1][tok0];
            acc1 += (d * (float)sc[2*g+1]) * s_xd[2*g+1][tok1] * (float)c1 - (dmin * (float)mn[2*g+1]) * s_xs[2*g+1][tok1];
        }
        __syncthreads();
    }

    if (row < N) {
        if (tok0 < cur_m) Y[(size_t)(m_base + tok0) * N + row] = acc0;
        if (tok1 < cur_m) Y[(size_t)(m_base + tok1) * N + row] = acc1;
    }
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__global__ void __launch_bounds__(256, 2)
#else
__global__ void __launch_bounds__(256, 3)
#endif
matmul_q5_K_imma_kernel(
        const block_q5_K* __restrict__ W,
        const block_q8_1* __restrict__ X,
        float* __restrict__ Y,
        int M, int N, int K) {
    int warp   = threadIdx.y; // 0..7
    int lane   = threadIdx.x; // 0..31
    int tid    = warp * 32 + lane;
    int grp    = lane >> 2;   // 0..7
    int t4     = lane & 3;    // 0..3
    int m_base = blockIdx.y * 8;
    int cur_m  = min(8, M - m_base);
    int nb_w   = K >> 8;
    int nb_x   = K >> 5;
    int tok0   = t4 * 2, tok1 = t4 * 2 + 1;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int wp      = warp >> 1; // 0..3
    int half    = warp & 1;  // 0..1
    int tid64   = half * 32 + lane;
    int wp_row0 = (blockIdx.x * 4 + wp) * 16;
    int row_lo  = wp_row0 + grp;
    int row_hi  = row_lo + 8;

    __shared__ int      s_xq[2][8][8][9];              // 4,608 B
    __shared__ float    s_xd[2][8][8];                 // 512 B
    __shared__ float    s_xs[2][8][8];                 // 512 B
    alignas(16) __shared__ uint32_t s_w[2][4][16][44]; // 22,528 B (2-stage cp.async.cg!)
    __shared__ float    s_red[4][32][4];               // 2,048 B

    auto issue_stage = [&](int st, int b) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int idx = pass * 256 + tid;
            int sb = idx >> 6, rem = idx & 63, tok = rem >> 3, kw = rem & 7;
            if (tok < cur_m) {
                const block_q8_1& xb = X[(size_t)(m_base + tok) * nb_x + b * 8 + sb];
                s_xq[st][sb][tok][kw] = reinterpret_cast<const int*>(xb.qs)[kw];
                if (kw == 0) { s_xd[st][sb][tok] = xb.d; s_xs[st][sb][tok] = xb.s; }
            } else {
                s_xq[st][sb][tok][kw] = 0;
                if (kw == 0) { s_xd[st][sb][tok] = 0.0f; s_xs[st][sb][tok] = 0.0f; }
            }
        }
        // 16 rows x 11 chunks of 16 B = 176 cp.async.cg transfers across 64 threads!
        #pragma unroll
        for (int c = tid64; c < 176; c += 64) {
            int r  = c / 11;
            int q  = c - r * 11;
            int rr = min(wp_row0 + r, N - 1);
            const uint8_t* src = reinterpret_cast<const uint8_t*>(W + (size_t)rr * nb_w + b) + q * 16;
            uint8_t* dst = reinterpret_cast<uint8_t*>(s_w[st][wp][r]) + q * 16;
            cp_async_cg_16(dst, src);
        }
        cp_async_commit();
    };

    float acc_lo0 = 0.0f, acc_lo1 = 0.0f, acc_hi0 = 0.0f, acc_hi1 = 0.0f;
    issue_stage(0, 0);

    for (int b = 0; b < nb_w; ++b) {
        int cur = b & 1;
        if (b + 1 < nb_w) {
            issue_stage(cur ^ 1, b + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const uint32_t* wbl = s_w[cur][wp][grp];
        const uint32_t* wbh = s_w[cur][wp][grp + 8];

        auto unpack_half_sc = [&](const uint32_t* wb, float& d, float& dmin, uint8_t sc[4], uint8_t mn[4]) {
            uint32_t dd = wb[0];
            d    = half_u16_to_f32((uint16_t)(dd & 0xFFFFu));
            dmin = half_u16_to_f32((uint16_t)(dd >> 16));
            uint32_t sc0 = wb[1], sc1 = wb[2], sc2 = wb[3];
            if (half == 0) {
                sc[0] = (sc0      ) & 63; sc[1] = (sc0 >>  8) & 63; sc[2] = (sc0 >> 16) & 63; sc[3] = (sc0 >> 24) & 63;
                mn[0] = (sc1      ) & 63; mn[1] = (sc1 >>  8) & 63; mn[2] = (sc1 >> 16) & 63; mn[3] = (sc1 >> 24) & 63;
            } else {
                sc[0] = ((sc2      ) & 15) | (((sc0 >>  6) & 3) << 4);
                sc[1] = ((sc2 >>  8) & 15) | (((sc0 >> 14) & 3) << 4);
                sc[2] = ((sc2 >> 16) & 15) | (((sc0 >> 22) & 3) << 4);
                sc[3] = ((sc2 >> 24) & 15) | (((sc0 >> 30) & 3) << 4);
                mn[0] = ((sc2 >>  4) & 15) | (((sc1 >>  6) & 3) << 4);
                mn[1] = ((sc2 >> 12) & 15) | (((sc1 >> 14) & 3) << 4);
                mn[2] = ((sc2 >> 20) & 15) | (((sc1 >> 22) & 3) << 4);
                mn[3] = ((sc2 >> 28) & 15) | (((sc1 >> 30) & 3) << 4);
            }
        };

        float d_lo, dm_lo, d_hi, dm_hi;
        uint8_t sc_lo[4], mn_lo[4], sc_hi[4], mn_hi[4];
        unpack_half_sc(wbl, d_lo, dm_lo, sc_lo, mn_lo);
        unpack_half_sc(wbh, d_hi, dm_hi, sc_hi, mn_hi);

        uint32_t qhl0 = wbl[4 + t4], qhl1 = wbl[8 + t4];
        uint32_t qhh0 = wbh[4 + t4], qhh1 = wbh[8 + t4];
        const uint32_t* qspl = wbl + 12;
        const uint32_t* qsph = wbh + 12;
        int g0 = half * 2;
        #pragma unroll
        for (int gi = 0; gi < 2; ++gi) {
            int g = g0 + gi;
            uint32_t ql0 = qspl[g * 8 + t4], ql1 = qspl[g * 8 + 4 + t4];
            uint32_t qh0 = qsph[g * 8 + t4], qh1 = qsph[g * 8 + 4 + t4];
            int sh_lo = 2 * g;
            int sh_hi = 2 * g + 1;

            int a0 = (int)((ql0 & 0x0F0F0F0Fu) | (((qhl0 >> sh_lo) & 0x01010101u) << 4));
            int a1 = (int)((qh0 & 0x0F0F0F0Fu) | (((qhh0 >> sh_lo) & 0x01010101u) << 4));
            int a2 = (int)((ql1 & 0x0F0F0F0Fu) | (((qhl1 >> sh_lo) & 0x01010101u) << 4));
            int a3 = (int)((qh1 & 0x0F0F0F0Fu) | (((qhh1 >> sh_lo) & 0x01010101u) << 4));
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3,
                            s_xq[cur][sh_lo][grp][t4], s_xq[cur][sh_lo][grp][t4 + 4], 0, 0, 0, 0);
            acc_lo0 += (d_lo * (float)sc_lo[gi*2]) * s_xd[cur][sh_lo][tok0] * (float)c0 - (dm_lo * (float)mn_lo[gi*2]) * s_xs[cur][sh_lo][tok0];
            acc_lo1 += (d_lo * (float)sc_lo[gi*2]) * s_xd[cur][sh_lo][tok1] * (float)c1 - (dm_lo * (float)mn_lo[gi*2]) * s_xs[cur][sh_lo][tok1];
            acc_hi0 += (d_hi * (float)sc_hi[gi*2]) * s_xd[cur][sh_lo][tok0] * (float)c2 - (dm_hi * (float)mn_hi[gi*2]) * s_xs[cur][sh_lo][tok0];
            acc_hi1 += (d_hi * (float)sc_hi[gi*2]) * s_xd[cur][sh_lo][tok1] * (float)c3 - (dm_hi * (float)mn_hi[gi*2]) * s_xs[cur][sh_lo][tok1];

            a0 = (int)(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qhl0 >> sh_hi) & 0x01010101u) << 4));
            a1 = (int)(((qh0 >> 4) & 0x0F0F0F0Fu) | (((qhh0 >> sh_hi) & 0x01010101u) << 4));
            a2 = (int)(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qhl1 >> sh_hi) & 0x01010101u) << 4));
            a3 = (int)(((qh1 >> 4) & 0x0F0F0F0Fu) | (((qhh1 >> sh_hi) & 0x01010101u) << 4));
            c0 = 0; c1 = 0; c2 = 0; c3 = 0;
            mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3,
                            s_xq[cur][sh_hi][grp][t4], s_xq[cur][sh_hi][grp][t4 + 4], 0, 0, 0, 0);
            acc_lo0 += (d_lo * (float)sc_lo[gi*2+1]) * s_xd[cur][sh_hi][tok0] * (float)c0 - (dm_lo * (float)mn_lo[gi*2+1]) * s_xs[cur][sh_hi][tok0];
            acc_lo1 += (d_lo * (float)sc_lo[gi*2+1]) * s_xd[cur][sh_hi][tok1] * (float)c1 - (dm_lo * (float)mn_lo[gi*2+1]) * s_xs[cur][sh_hi][tok1];
            acc_hi0 += (d_hi * (float)sc_hi[gi*2+1]) * s_xd[cur][sh_hi][tok0] * (float)c2 - (dm_hi * (float)mn_hi[gi*2+1]) * s_xs[cur][sh_hi][tok0];
            acc_hi1 += (d_hi * (float)sc_hi[gi*2+1]) * s_xd[cur][sh_hi][tok1] * (float)c3 - (dm_hi * (float)mn_hi[gi*2+1]) * s_xs[cur][sh_hi][tok1];
        }
        __syncthreads();
    }

    if (half == 1) {
        s_red[wp][lane][0] = acc_lo0; s_red[wp][lane][1] = acc_lo1;
        s_red[wp][lane][2] = acc_hi0; s_red[wp][lane][3] = acc_hi1;
    }
    __syncthreads();
    if (half == 0) {
        acc_lo0 += s_red[wp][lane][0]; acc_lo1 += s_red[wp][lane][1];
        acc_hi0 += s_red[wp][lane][2]; acc_hi1 += s_red[wp][lane][3];
        if (row_lo < N) {
            if (tok0 < cur_m) Y[(size_t)(m_base + tok0) * N + row_lo] = acc_lo0;
            if (tok1 < cur_m) Y[(size_t)(m_base + tok1) * N + row_lo] = acc_lo1;
        }
        if (row_hi < N) {
            if (tok0 < cur_m) Y[(size_t)(m_base + tok0) * N + row_hi] = acc_hi0;
            if (tok1 < cur_m) Y[(size_t)(m_base + tok1) * N + row_hi] = acc_hi1;
        }
    }
#else
    int warp_row0 = (blockIdx.x * 8 + warp) * 8;
    int row  = warp_row0 + grp;

    __shared__ int      s_xq[8][8][9];
    __shared__ float    s_xd[8][8];
    __shared__ float    s_xs[8][8];
    __shared__ uint32_t s_w[8][8][44]; // 8 * 8 * 176 B = 11,264 B

    float acc0 = 0.0f, acc1 = 0.0f;

    for (int b = 0; b < nb_w; ++b) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int idx = pass * 256 + tid;
            int sb = idx >> 6, rem = idx & 63, tok = rem >> 3, kw = rem & 7;
            if (tok < cur_m) {
                const block_q8_1& xb = X[(size_t)(m_base + tok) * nb_x + b * 8 + sb];
                s_xq[sb][tok][kw] = reinterpret_cast<const int*>(xb.qs)[kw];
                if (kw == 0) { s_xd[sb][tok] = xb.d; s_xs[sb][tok] = xb.s; }
            } else {
                s_xq[sb][tok][kw] = 0;
                if (kw == 0) { s_xd[sb][tok] = 0.0f; s_xs[sb][tok] = 0.0f; }
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int rr = min(warp_row0 + r, N - 1);
            const uint32_t* src = reinterpret_cast<const uint32_t*>(W + (size_t)rr * nb_w + b);
            s_w[warp][r][lane] = __ldg(src + lane);
            if (lane < 12) s_w[warp][r][32 + lane] = __ldg(src + 32 + lane);
        }
        __syncthreads();

        const uint32_t* wb = s_w[warp][grp];
        uint32_t dd = wb[0];
        float d    = half_u16_to_f32((uint16_t)(dd & 0xFFFFu));
        float dmin = half_u16_to_f32((uint16_t)(dd >> 16));
        uint32_t sc0 = wb[1], sc1 = wb[2], sc2 = wb[3];
        uint8_t sc[8], mn[8];
        sc[0] = (sc0      ) & 63; sc[1] = (sc0 >>  8) & 63; sc[2] = (sc0 >> 16) & 63; sc[3] = (sc0 >> 24) & 63;
        mn[0] = (sc1      ) & 63; mn[1] = (sc1 >>  8) & 63; mn[2] = (sc1 >> 16) & 63; mn[3] = (sc1 >> 24) & 63;
        sc[4] = ((sc2      ) & 15) | (((sc0 >>  6) & 3) << 4);
        sc[5] = ((sc2 >>  8) & 15) | (((sc0 >> 14) & 3) << 4);
        sc[6] = ((sc2 >> 16) & 15) | (((sc0 >> 22) & 3) << 4);
        sc[7] = ((sc2 >> 24) & 15) | (((sc0 >> 30) & 3) << 4);
        mn[4] = ((sc2 >>  4) & 15) | (((sc1 >>  6) & 3) << 4);
        mn[5] = ((sc2 >> 12) & 15) | (((sc1 >> 14) & 3) << 4);
        mn[6] = ((sc2 >> 20) & 15) | (((sc1 >> 22) & 3) << 4);
        mn[7] = ((sc2 >> 28) & 15) | (((sc1 >> 30) & 3) << 4);

        const uint32_t* qhp = wb + 4;
        const uint32_t* qsp = wb + 12;
        uint32_t qh0 = qhp[t4];
        uint32_t qh1 = qhp[4 + t4];

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t q0 = qsp[g * 8 + t4];
            uint32_t q1 = qsp[g * 8 + 4 + t4];
            int sh_lo = 2 * g;
            int sh_hi = 2 * g + 1;

            int lo0 = (int)((q0 & 0x0F0F0F0Fu) | (((qh0 >> sh_lo) & 0x01010101u) << 4));
            int lo1 = (int)((q1 & 0x0F0F0F0Fu) | (((qh1 >> sh_lo) & 0x01010101u) << 4));
            int c0 = 0, c1 = 0;
            mma_m8n8k16_s8(c0, c1, lo0, s_xq[sh_lo][grp][t4],     c0, c1);
            mma_m8n8k16_s8(c0, c1, lo1, s_xq[sh_lo][grp][t4 + 4], c0, c1);
            acc0 += (d * (float)sc[sh_lo]) * s_xd[sh_lo][tok0] * (float)c0 - (dmin * (float)mn[sh_lo]) * s_xs[sh_lo][tok0];
            acc1 += (d * (float)sc[sh_lo]) * s_xd[sh_lo][tok1] * (float)c1 - (dmin * (float)mn[sh_lo]) * s_xs[sh_lo][tok1];

            int hi0 = (int)(((q0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> sh_hi) & 0x01010101u) << 4));
            int hi1 = (int)(((q1 >> 4) & 0x0F0F0F0Fu) | (((qh1 >> sh_hi) & 0x01010101u) << 4));
            c0 = 0; c1 = 0;
            mma_m8n8k16_s8(c0, c1, hi0, s_xq[sh_hi][grp][t4],     c0, c1);
            mma_m8n8k16_s8(c0, c1, hi1, s_xq[sh_hi][grp][t4 + 4], c0, c1);
            acc0 += (d * (float)sc[sh_hi]) * s_xd[sh_hi][tok0] * (float)c0 - (dmin * (float)mn[sh_hi]) * s_xs[sh_hi][tok0];
            acc1 += (d * (float)sc[sh_hi]) * s_xd[sh_hi][tok1] * (float)c1 - (dmin * (float)mn[sh_hi]) * s_xs[sh_hi][tok1];
        }
        __syncthreads();
    }
    if (row < N) {
        if (tok0 < cur_m) Y[(size_t)(m_base + tok0) * N + row] = acc0;
        if (tok1 < cur_m) Y[(size_t)(m_base + tok1) * N + row] = acc1;
    }
#endif
}

__global__ void __launch_bounds__(128, 4) matmul_q6_K_imma_kernel(
        const block_q6_K* __restrict__ W,
        const block_q8_1* __restrict__ X,
        float* __restrict__ Y,
        int M, int N, int K) {
    int warp   = threadIdx.y; // 0..3
    int lane   = threadIdx.x; // 0..31
    int tid    = warp * 32 + lane;
    int grp    = lane >> 2;   // 0..7
    int t4     = lane & 3;    // 0..3
    int m_base = blockIdx.y * 8;
    int cur_m  = min(8, M - m_base);
    int nb_w   = K >> 8;
    int nb_x   = K >> 5;
    int tok0   = t4 * 2, tok1 = t4 * 2 + 1;

    auto pack_q6 = [](uint32_t ql4, uint32_t qh4, int qh_sh, bool hi_nib) -> int {
        uint32_t lo = hi_nib ? ((ql4 >> 4) & 0x0F0F0F0Fu) : (ql4 & 0x0F0F0F0Fu);
        uint32_t hi = ((qh4 >> qh_sh) & 0x03030303u) << 4;
        uint32_t v  = lo | hi;
        return (int)(((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
    };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int wp      = warp >> 1; // 0..1
    int half    = warp & 1;  // 0..1 (also selects Q6_K half n = 0 or 1!)
    int tid64   = half * 32 + lane;
    int wp_row0 = (blockIdx.x * 2 + wp) * 16;
    int row_lo  = wp_row0 + grp;
    int row_hi  = row_lo + 8;

    __shared__ int      s_xq[8][8][9];   // 2,304 B
    __shared__ float    s_xd[8][8];      // 256 B
    __shared__ uint16_t s_w[2][16][106]; // 2 * 16 * 212 B = 6,784 B
    __shared__ float    s_red[2][32][4]; // 1,024 B

    float acc_lo0 = 0.0f, acc_lo1 = 0.0f, acc_hi0 = 0.0f, acc_hi1 = 0.0f;

    for (int b = 0; b < nb_w; ++b) {
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int idx = pass * 128 + tid;
            int sb = idx >> 6, rem = idx & 63, tok = rem >> 3, kw = rem & 7;
            if (tok < cur_m) {
                const block_q8_1& xb = X[(size_t)(m_base + tok) * nb_x + b * 8 + sb];
                s_xq[sb][tok][kw] = reinterpret_cast<const int*>(xb.qs)[kw];
                if (kw == 0) s_xd[sb][tok] = xb.d;
            } else {
                s_xq[sb][tok][kw] = 0;
                if (kw == 0) s_xd[sb][tok] = 0.0f;
            }
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int rr = min(wp_row0 + r, N - 1);
            const uint16_t* src = reinterpret_cast<const uint16_t*>(W + (size_t)rr * nb_w + b);
            s_w[wp][r][tid64] = ldg_moe(src + tid64);
            if (tid64 < 41) s_w[wp][r][64 + tid64] = ldg_moe(src + 64 + tid64);
        }
        __syncthreads();

        const uint8_t* wbl = reinterpret_cast<const uint8_t*>(s_w[wp][grp]);
        const uint8_t* wbh = reinterpret_cast<const uint8_t*>(s_w[wp][grp + 8]);
        const int8_t*  scl = reinterpret_cast<const int8_t*>(wbl + 192);
        const int8_t*  sch = reinterpret_cast<const int8_t*>(wbh + 192);
        float d_lo = half_u16_to_f32(s_w[wp][grp][104]);
        float d_hi = half_u16_to_f32(s_w[wp][grp + 8][104]);

        int n = half;
        const uint8_t* qll = wbl + n * 64;
        const uint8_t* qhl = wbl + 128 + n * 32;
        const uint8_t* qlh = wbh + n * 64;
        const uint8_t* qhh = wbh + 128 + n * 32;

        uint32_t qhl0 = load_u32_bytes(qhl + t4 * 4),      qhl1 = load_u32_bytes(qhl + 16 + t4 * 4);
        uint32_t qll_a0 = load_u32_bytes(qll + t4 * 4),    qll_a1 = load_u32_bytes(qll + 16 + t4 * 4);
        uint32_t qll_b0 = load_u32_bytes(qll + 32 + t4*4), qll_b1 = load_u32_bytes(qll + 48 + t4 * 4);

        uint32_t qhh0 = load_u32_bytes(qhh + t4 * 4),      qhh1 = load_u32_bytes(qhh + 16 + t4 * 4);
        uint32_t qlh_a0 = load_u32_bytes(qlh + t4 * 4),    qlh_a1 = load_u32_bytes(qlh + 16 + t4 * 4);
        uint32_t qlh_b0 = load_u32_bytes(qlh + 32 + t4*4), qlh_b1 = load_u32_bytes(qlh + 48 + t4 * 4);

        auto do_sb = [&](int sb_local, int wl0, int wh0, int wl1, int wh1) {
            int sb    = n * 4 + sb_local;
            int s_idx = n * 8 + sb_local * 2;
            float xd0 = s_xd[sb][tok0], xd1 = s_xd[sb][tok1];

            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            mma_m16n8k16_s8(c0, c1, c2, c3, wl0, wh0, s_xq[sb][grp][t4], 0, 0, 0, 0);
            float dsl0 = d_lo * (float)scl[s_idx], dsh0 = d_hi * (float)sch[s_idx];
            acc_lo0 += dsl0 * xd0 * (float)c0;
            acc_lo1 += dsl0 * xd1 * (float)c1;
            acc_hi0 += dsh0 * xd0 * (float)c2;
            acc_hi1 += dsh0 * xd1 * (float)c3;

            c0 = 0; c1 = 0; c2 = 0; c3 = 0;
            mma_m16n8k16_s8(c0, c1, c2, c3, wl1, wh1, s_xq[sb][grp][t4 + 4], 0, 0, 0, 0);
            float dsl1 = d_lo * (float)scl[s_idx + 1], dsh1 = d_hi * (float)sch[s_idx + 1];
            acc_lo0 += dsl1 * xd0 * (float)c0;
            acc_lo1 += dsl1 * xd1 * (float)c1;
            acc_hi0 += dsh1 * xd0 * (float)c2;
            acc_hi1 += dsh1 * xd1 * (float)c3;
        };

        do_sb(0, pack_q6(qll_a0, qhl0, 0, false), pack_q6(qlh_a0, qhh0, 0, false),
                 pack_q6(qll_a1, qhl1, 0, false), pack_q6(qlh_a1, qhh1, 0, false));
        do_sb(1, pack_q6(qll_b0, qhl0, 2, false), pack_q6(qlh_b0, qhh0, 2, false),
                 pack_q6(qll_b1, qhl1, 2, false), pack_q6(qlh_b1, qhh1, 2, false));
        do_sb(2, pack_q6(qll_a0, qhl0, 4, true),  pack_q6(qlh_a0, qhh0, 4, true),
                 pack_q6(qll_a1, qhl1, 4, true),  pack_q6(qlh_a1, qhh1, 4, true));
        do_sb(3, pack_q6(qll_b0, qhl0, 6, true),  pack_q6(qlh_b0, qhh0, 6, true),
                 pack_q6(qll_b1, qhl1, 6, true),  pack_q6(qlh_b1, qhh1, 6, true));
        __syncthreads();
    }

    if (half == 1) {
        s_red[wp][lane][0] = acc_lo0; s_red[wp][lane][1] = acc_lo1;
        s_red[wp][lane][2] = acc_hi0; s_red[wp][lane][3] = acc_hi1;
    }
    __syncthreads();
    if (half == 0) {
        acc_lo0 += s_red[wp][lane][0]; acc_lo1 += s_red[wp][lane][1];
        acc_hi0 += s_red[wp][lane][2]; acc_hi1 += s_red[wp][lane][3];
        if (row_lo < N) {
            if (tok0 < cur_m) Y[(size_t)(m_base + tok0) * N + row_lo] = acc_lo0;
            if (tok1 < cur_m) Y[(size_t)(m_base + tok1) * N + row_lo] = acc_lo1;
        }
        if (row_hi < N) {
            if (tok0 < cur_m) Y[(size_t)(m_base + tok0) * N + row_hi] = acc_hi0;
            if (tok1 < cur_m) Y[(size_t)(m_base + tok1) * N + row_hi] = acc_hi1;
        }
    }
#else
    int warp_row0 = (blockIdx.x * 4 + warp) * 8;
    int row  = warp_row0 + grp;

    __shared__ int      s_xq[8][8][9];  // 2,304 B
    __shared__ float    s_xd[8][8];     // 256 B
    __shared__ uint16_t s_w[4][8][106]; // 4 * 8 * 212 B = 6,784 B

    float acc0 = 0.0f, acc1 = 0.0f;

    for (int b = 0; b < nb_w; ++b) {
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int idx = pass * 128 + tid;
            int sb = idx >> 6, rem = idx & 63, tok = rem >> 3, kw = rem & 7;
            if (tok < cur_m) {
                const block_q8_1& xb = X[(size_t)(m_base + tok) * nb_x + b * 8 + sb];
                s_xq[sb][tok][kw] = reinterpret_cast<const int*>(xb.qs)[kw];
                if (kw == 0) s_xd[sb][tok] = xb.d;
            } else {
                s_xq[sb][tok][kw] = 0;
                if (kw == 0) s_xd[sb][tok] = 0.0f;
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int rr = min(warp_row0 + r, N - 1);
            const uint16_t* src = reinterpret_cast<const uint16_t*>(W + (size_t)rr * nb_w + b);
            s_w[warp][r][lane]      = __ldg(src + lane);
            s_w[warp][r][lane + 32] = __ldg(src + lane + 32);
            s_w[warp][r][lane + 64] = __ldg(src + lane + 64);
            if (lane < 9) s_w[warp][r][lane + 96] = __ldg(src + lane + 96);
        }
        __syncthreads();

        const uint8_t* wb = reinterpret_cast<const uint8_t*>(s_w[warp][grp]);
        const uint8_t* ql = wb;
        const uint8_t* qh = wb + 128;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(wb + 192);
        float d = half_u16_to_f32(s_w[warp][grp][104]);

        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql_n = ql + n * 64;
            const uint8_t* qh_n = qh + n * 32;
            uint32_t qh0   = load_u32_bytes(qh_n + t4 * 4);
            uint32_t qh1   = load_u32_bytes(qh_n + 16 + t4 * 4);
            uint32_t ql_a0 = load_u32_bytes(ql_n + t4 * 4);
            uint32_t ql_a1 = load_u32_bytes(ql_n + 16 + t4 * 4);
            uint32_t ql_b0 = load_u32_bytes(ql_n + 32 + t4 * 4);
            uint32_t ql_b1 = load_u32_bytes(ql_n + 48 + t4 * 4);

            auto do_sb = [&](int sb_local, int w0, int w1) {
                int sb    = n * 4 + sb_local;
                int s_idx = n * 8 + sb_local * 2;
                int c0 = 0, c1 = 0;
                mma_m8n8k16_s8(c0, c1, w0, s_xq[sb][grp][t4], c0, c1);
                float ds0 = d * (float)sc[s_idx];
                acc0 += ds0 * s_xd[sb][tok0] * (float)c0;
                acc1 += ds0 * s_xd[sb][tok1] * (float)c1;

                c0 = 0; c1 = 0;
                mma_m8n8k16_s8(c0, c1, w1, s_xq[sb][grp][t4 + 4], c0, c1);
                float ds1 = d * (float)sc[s_idx + 1];
                acc0 += ds1 * s_xd[sb][tok0] * (float)c0;
                acc1 += ds1 * s_xd[sb][tok1] * (float)c1;
            };

            do_sb(0, pack_q6(ql_a0, qh0, 0, false), pack_q6(ql_a1, qh1, 0, false));
            do_sb(1, pack_q6(ql_b0, qh0, 2, false), pack_q6(ql_b1, qh1, 2, false));
            do_sb(2, pack_q6(ql_a0, qh0, 4, true),  pack_q6(ql_a1, qh1, 4, true));
            do_sb(3, pack_q6(ql_b0, qh0, 6, true),  pack_q6(ql_b1, qh1, 6, true));
        }
        __syncthreads();
    }
    if (row < N) {
        if (tok0 < cur_m) Y[(size_t)(m_base + tok0) * N + row] = acc0;
        if (tok1 < cur_m) Y[(size_t)(m_base + tok1) * N + row] = acc1;
    }
#endif
}

// =========================================================================
// 3. Multi-Token Weight-Reuse Quantized Linear Kernel (BCF SoA 4-Superblock + PTX PRMT!)
//    8 warps/CTA (256 threads), exact TILE_M=1..8, 128-bit LDG.E.128 & zero SMEM bank conflicts!
// =========================================================================
template <GGMLType WTYPE, int TILE_M, bool EXACT_M>
__global__ void __launch_bounds__(256, 2) matmul_q8_kernel(const uint8_t* __restrict__ W,
                                                           const block_q8_1* __restrict__ X,
                                                           float* __restrict__ Y,
                                                           int M, int N, int K) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    bool row_valid = (row < N);
    int m_base = blockIdx.y * TILE_M;
    int lane = threadIdx.x;
    int tid  = threadIdx.y * 32 + lane;
    int nthreads = blockDim.y * 32;
    int n_toks = EXACT_M ? TILE_M : min(TILE_M, M - m_base);
    int32_t tok_idx[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) tok_idx[t] = m_base + t;

    int nb_x = K >> 5;
    int nb_w = K >> 8;
    float acc[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    if constexpr (WTYPE == GGML_TYPE_Q8_0) {
        __shared__ SmemBCF_Q8<TILE_M> sm_q8;
        const block_q8_0* w_row = reinterpret_cast<const block_q8_0*>(W) + (size_t)row * nb_x;
        coop16_q8_0_smem<TILE_M, EXACT_M>(w_row, nb_x, X, tok_idx, sm_q8, n_toks, lane, tid, nthreads, row_valid, acc);
    } else if constexpr (WTYPE == GGML_TYPE_IQ4_XS) {
        if (nb_w >= 4) {
            __shared__ SmemBCF<TILE_M> sm;
            const block_iq4_xs* w_row = reinterpret_cast<const block_iq4_xs*>(W) + (size_t)row * nb_w;
            for (int b0 = 0; b0 < nb_w; b0 += 4) {
                load_x4_bcf_iq4xs<TILE_M>(X, tok_idx, sm, n_toks, nb_x, b0, nb_w, tid, nthreads);
                __syncthreads();
                if (row_valid) coop4_iq4_xs_dot_from_smem<TILE_M, EXACT_M>(w_row, b0, nb_w, sm, n_toks, lane, acc);
                __syncthreads();
            }
        } else {
            if (!row_valid) return;
            const block_iq4_xs* w_row = reinterpret_cast<const block_iq4_xs*>(W) + (size_t)row * nb_w;
            for (int b = 0; b < nb_w; ++b) {
                coop_iq4_xs_block_multi<TILE_M>(w_row[b], X, tok_idx, n_toks, nb_x, b, lane, acc);
            }
        }
    } else if constexpr (WTYPE == GGML_TYPE_Q4_K) {
        if (nb_w >= 4) {
            __shared__ SmemBCF<TILE_M> sm;
            const block_q4_K* w_row = reinterpret_cast<const block_q4_K*>(W) + (size_t)row * nb_w;
            coop4_q4_K_smem<TILE_M, EXACT_M>(w_row, nb_w, X, tok_idx, sm, n_toks, nb_x, lane, tid, nthreads, row_valid, acc);
        } else {
            if (!row_valid) return;
            const block_q4_K* w_row = reinterpret_cast<const block_q4_K*>(W) + (size_t)row * nb_w;
            for (int b = 0; b < nb_w; ++b) {
                coop_q4_K_block_multi<TILE_M>(w_row[b], X, tok_idx, n_toks, nb_x, b, lane, acc);
            }
        }
    } else if constexpr (WTYPE == GGML_TYPE_Q5_K) {
        if (nb_w >= 4) {
            __shared__ SmemBCF<TILE_M> sm;
            const block_q5_K* w_row = reinterpret_cast<const block_q5_K*>(W) + (size_t)row * nb_w;
            coop4_q5_K_smem<TILE_M, EXACT_M>(w_row, nb_w, X, tok_idx, sm, n_toks, nb_x, lane, tid, nthreads, row_valid, acc);
        } else {
            if (!row_valid) return;
            const block_q5_K* w_row = reinterpret_cast<const block_q5_K*>(W) + (size_t)row * nb_w;
            for (int b = 0; b < nb_w; ++b) {
                coop_q5_K_block_multi<TILE_M>(w_row[b], X, tok_idx, n_toks, nb_x, b, lane, acc);
            }
        }
    } else if constexpr (WTYPE == GGML_TYPE_Q6_K) {
        if (nb_w >= 4) {
            __shared__ SmemBCF<TILE_M> sm;
            const block_q6_K* w_row = reinterpret_cast<const block_q6_K*>(W) + (size_t)row * nb_w;
            coop4_q6_K_smem<TILE_M, EXACT_M>(w_row, nb_w, X, tok_idx, sm, n_toks, nb_x, lane, tid, nthreads, row_valid, acc);
        } else {
            if (!row_valid) return;
            const block_q6_K* w_row = reinterpret_cast<const block_q6_K*>(W) + (size_t)row * nb_w;
            for (int b = 0; b < nb_w; ++b) {
                coop_q6_K_block_multi<TILE_M>(w_row[b], X, tok_idx, n_toks, nb_x, b, lane, acc);
            }
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ2_XXS) {
        if (nb_w >= 4) {
            __shared__ SmemBCF<TILE_M> sm;
            const block_iq2_xxs* w_row = reinterpret_cast<const block_iq2_xxs*>(W) + (size_t)row * nb_w;
            for (int b0 = 0; b0 < nb_w; b0 += 4) {
                load_x4_bcf_iq4xs<TILE_M>(X, tok_idx, sm, n_toks, nb_x, b0, nb_w, tid, nthreads);
                __syncthreads();
                if (row_valid) coop4_iq2_xxs_dot_from_smem<TILE_M, EXACT_M>(w_row, b0, nb_w, sm, n_toks, lane, acc);
                __syncthreads();
            }
        } else {
            if (!row_valid) return;
            const block_iq2_xxs* w_row = reinterpret_cast<const block_iq2_xxs*>(W) + (size_t)row * nb_w;
            for (int b = 0; b < nb_w; ++b) coop_iq2_xxs_block_multi<TILE_M>(w_row[b], X, tok_idx, n_toks, nb_x, b, lane, acc);
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ2_XS) {
        if (nb_w >= 4) {
            __shared__ SmemBCF<TILE_M> sm;
            const block_iq2_xs* w_row = reinterpret_cast<const block_iq2_xs*>(W) + (size_t)row * nb_w;
            for (int b0 = 0; b0 < nb_w; b0 += 4) {
                load_x4_bcf_iq4xs<TILE_M>(X, tok_idx, sm, n_toks, nb_x, b0, nb_w, tid, nthreads);
                __syncthreads();
                if (row_valid) coop4_iq2_xs_dot_from_smem<TILE_M, EXACT_M>(w_row, b0, nb_w, sm, n_toks, lane, acc);
                __syncthreads();
            }
        } else {
            if (!row_valid) return;
            const block_iq2_xs* w_row = reinterpret_cast<const block_iq2_xs*>(W) + (size_t)row * nb_w;
            for (int b = 0; b < nb_w; ++b) coop_iq2_xs_block_multi<TILE_M>(w_row[b], X, tok_idx, n_toks, nb_x, b, lane, acc);
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ2_S) {
        if (nb_w >= 4) {
            __shared__ SmemBCF<TILE_M> sm;
            const block_iq2_s* w_row = reinterpret_cast<const block_iq2_s*>(W) + (size_t)row * nb_w;
            for (int b0 = 0; b0 < nb_w; b0 += 4) {
                load_x4_bcf_iq4xs<TILE_M>(X, tok_idx, sm, n_toks, nb_x, b0, nb_w, tid, nthreads);
                __syncthreads();
                if (row_valid) coop4_iq2_s_dot_from_smem<TILE_M, EXACT_M>(w_row, b0, nb_w, sm, n_toks, lane, acc);
                __syncthreads();
            }
        } else {
            if (!row_valid) return;
            const block_iq2_s* w_row = reinterpret_cast<const block_iq2_s*>(W) + (size_t)row * nb_w;
            for (int b = 0; b < nb_w; ++b) coop_iq2_s_block_multi<TILE_M>(w_row[b], X, tok_idx, n_toks, nb_x, b, lane, acc);
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ3_XXS) {
        if (nb_w >= 4) {
            __shared__ SmemBCF<TILE_M> sm;
            const block_iq3_xxs* w_row = reinterpret_cast<const block_iq3_xxs*>(W) + (size_t)row * nb_w;
            for (int b0 = 0; b0 < nb_w; b0 += 4) {
                load_x4_bcf_iq4xs<TILE_M>(X, tok_idx, sm, n_toks, nb_x, b0, nb_w, tid, nthreads);
                __syncthreads();
                if (row_valid) coop4_iq3_xxs_dot_from_smem<TILE_M, EXACT_M>(w_row, b0, nb_w, sm, n_toks, lane, acc);
                __syncthreads();
            }
        } else {
            if (!row_valid) return;
            const block_iq3_xxs* w_row = reinterpret_cast<const block_iq3_xxs*>(W) + (size_t)row * nb_w;
            for (int b = 0; b < nb_w; ++b) coop_iq3_xxs_block_multi<TILE_M>(w_row[b], X, tok_idx, n_toks, nb_x, b, lane, acc);
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ3_S) {
        if (nb_w >= 4) {
            __shared__ SmemBCF<TILE_M> sm;
            const block_iq3_s* w_row = reinterpret_cast<const block_iq3_s*>(W) + (size_t)row * nb_w;
            for (int b0 = 0; b0 < nb_w; b0 += 4) {
                load_x4_bcf_iq4xs<TILE_M>(X, tok_idx, sm, n_toks, nb_x, b0, nb_w, tid, nthreads);
                __syncthreads();
                if (row_valid) coop4_iq3_s_dot_from_smem<TILE_M, EXACT_M>(w_row, b0, nb_w, sm, n_toks, lane, acc);
                __syncthreads();
            }
        } else {
            if (!row_valid) return;
            const block_iq3_s* w_row = reinterpret_cast<const block_iq3_s*>(W) + (size_t)row * nb_w;
            for (int b = 0; b < nb_w; ++b) coop_iq3_s_block_multi<TILE_M>(w_row[b], X, tok_idx, n_toks, nb_x, b, lane, acc);
        }
    }

    if (!row_valid) return;
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (EXACT_M || t < n_toks) {
            float res = warp_reduce_sum(acc[t]);
            if (lane == 0) Y[(size_t)(m_base + t) * N + row] = res;
        }
    }
}

// Vectorized 256-thread F32 dot-product for tiny N (e.g., shared expert scalar gate N=1, K=2048!)
__global__ void matmul_f32_smalln_kernel(const float* __restrict__ W,
                                         const float* __restrict__ X,
                                         float* __restrict__ Y,
                                         int M, int N, int K) {
    int row = blockIdx.x;
    int m   = blockIdx.y;
    if (row >= N || m >= M) return;
    int tid  = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int k4   = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(W + (size_t)row * K);
    const float4* x4 = reinterpret_cast<const float4*>(X + (size_t)m * K);

    float acc = 0.0f;
    for (int i = tid; i < k4; i += 256) {
        float4 wv = __ldg(w4 + i);
        float4 xv = x4[i];
        acc = fmaf(wv.x, xv.x, acc);
        acc = fmaf(wv.y, xv.y, acc);
        acc = fmaf(wv.z, xv.z, acc);
        acc = fmaf(wv.w, xv.w, acc);
    }
    acc = warp_reduce_sum(acc);
    __shared__ float smem[8];
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) Y[(size_t)m * N + row] = v;
    }
}

// Helper: accumulate 8 elements from uint4 (F16/BF16) or 4 elements from float4 (F32)
template <GGMLType WTYPE, int TILE_M, bool EXACT_M>
__device__ __forceinline__ void fp_vec_accum_k(
        const uint8_t* __restrict__ w_row_bytes,
        const float* __restrict__ X,
        int m_base, int cur_m, int K,
        int tid, int stride_threads,
        float acc[TILE_M]) {
    if constexpr (WTYPE == GGML_TYPE_F32) {
        int k4 = K >> 2;
        const float4* w4 = reinterpret_cast<const float4*>(w_row_bytes);
        for (int i = tid; i < k4; i += stride_threads) {
            float4 wv = __ldg(w4 + i);
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (EXACT_M || t < cur_m) {
                    float4 xv = reinterpret_cast<const float4*>(X + (size_t)(m_base + t) * K)[i];
                    acc[t] = fmaf(wv.x, xv.x, acc[t]);
                    acc[t] = fmaf(wv.y, xv.y, acc[t]);
                    acc[t] = fmaf(wv.z, xv.z, acc[t]);
                    acc[t] = fmaf(wv.w, xv.w, acc[t]);
                }
            }
        }
    } else if constexpr (WTYPE == GGML_TYPE_F16) {
        int k8 = K >> 3;
        const uint4* w8 = reinterpret_cast<const uint4*>(w_row_bytes);
        for (int i = tid; i < k8; i += stride_threads) {
            uint4 wv = __ldg(w8 + i);
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
            float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
            float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (EXACT_M || t < cur_m) {
                    const float4* x4 = reinterpret_cast<const float4*>(X + (size_t)(m_base + t) * K) + i * 2;
                    float4 xa = x4[0], xb = x4[1];
                    acc[t] = fmaf(f0.x, xa.x, acc[t]); acc[t] = fmaf(f0.y, xa.y, acc[t]);
                    acc[t] = fmaf(f1.x, xa.z, acc[t]); acc[t] = fmaf(f1.y, xa.w, acc[t]);
                    acc[t] = fmaf(f2.x, xb.x, acc[t]); acc[t] = fmaf(f2.y, xb.y, acc[t]);
                    acc[t] = fmaf(f3.x, xb.z, acc[t]); acc[t] = fmaf(f3.y, xb.w, acc[t]);
                }
            }
        }
    } else if constexpr (WTYPE == GGML_TYPE_BF16) {
        int k8 = K >> 3;
        const uint4* w8 = reinterpret_cast<const uint4*>(w_row_bytes);
        for (int i = tid; i < k8; i += stride_threads) {
            uint4 wv = __ldg(w8 + i);
            float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xFFFF0000u);
            float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xFFFF0000u);
            float w4 = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xFFFF0000u);
            float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xFFFF0000u);
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (EXACT_M || t < cur_m) {
                    const float4* x4 = reinterpret_cast<const float4*>(X + (size_t)(m_base + t) * K) + i * 2;
                    float4 xa = x4[0], xb = x4[1];
                    acc[t] = fmaf(w0, xa.x, acc[t]); acc[t] = fmaf(w1, xa.y, acc[t]);
                    acc[t] = fmaf(w2, xa.z, acc[t]); acc[t] = fmaf(w3, xa.w, acc[t]);
                    acc[t] = fmaf(w4, xb.x, acc[t]); acc[t] = fmaf(w5, xb.y, acc[t]);
                    acc[t] = fmaf(w6, xb.z, acc[t]); acc[t] = fmaf(w7, xb.w, acc[t]);
                }
            }
        }
    }
}

// 1-row-per-CTA 4-warp Split-K vectorized FP kernel for router (256x2048 F32) & indexer (128/512x2048 BF16)!
template <GGMLType WTYPE, int TILE_M, bool EXACT_M>
__global__ void matmul_fp_splitk_vec_kernel(const uint8_t* __restrict__ W,
                                            const float* __restrict__ X,
                                            float* __restrict__ Y,
                                            int M, int N, int K) {
    int row = blockIdx.x;
    if (row >= N) return;
    int m_base = blockIdx.y * TILE_M;
    int cur_m  = min(TILE_M, M - m_base);
    int lane   = threadIdx.x;
    int warp   = threadIdx.y; // 0..3
    int tid    = warp * 32 + lane;

    float acc[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    size_t row_bytes = (WTYPE == GGML_TYPE_F32) ? ((size_t)K * 4) : ((size_t)K * 2);
    fp_vec_accum_k<WTYPE, TILE_M, EXACT_M>(W + (size_t)row * row_bytes, X, m_base, cur_m, K, tid, 128, acc);

    __shared__ float s_red[4][TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (EXACT_M || t < cur_m) {
            float s = warp_reduce_sum(acc[t]);
            if (lane == 0) s_red[warp][t] = s;
        }
    }
    __syncthreads();
    if (warp == 0 && lane < TILE_M) {
        if (EXACT_M || lane < cur_m) {
            float sum = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
            Y[(size_t)(m_base + lane) * N + row] = sum;
        }
    }
}

// 1-warp-per-row vectorized FP kernel for large-N F32 / F16 / BF16 matrices (K % 8 == 0)
template <GGMLType WTYPE, int TILE_M, bool EXACT_M>
__global__ void matmul_fp_vec_kernel(const uint8_t* __restrict__ W,
                                     const float* __restrict__ X,
                                     float* __restrict__ Y,
                                     int M, int N, int K) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    int m_base = blockIdx.y * TILE_M;
    int cur_m  = min(TILE_M, M - m_base);
    int lane   = threadIdx.x;

    float acc[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    size_t row_bytes = (WTYPE == GGML_TYPE_F32) ? ((size_t)K * 4) : ((size_t)K * 2);
    fp_vec_accum_k<WTYPE, TILE_M, EXACT_M>(W + (size_t)row * row_bytes, X, m_base, cur_m, K, lane, 32, acc);

    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (EXACT_M || t < cur_m) {
            float res = warp_reduce_sum(acc[t]);
            if (lane == 0) Y[(size_t)(m_base + t) * N + row] = res;
        }
    }
}

// Scalar fallback floating-point linear kernel for arbitrary unaligned K
template <GGMLType WTYPE, int TILE_M>
__global__ void matmul_fp_kernel(const uint8_t* __restrict__ W,
                                 const float* __restrict__ X,
                                 float* __restrict__ Y,
                                 int M, int N, int K) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    int m_base = blockIdx.y * TILE_M;
    int lane = threadIdx.x;

    float acc[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    if constexpr (WTYPE == GGML_TYPE_F32) {
        const float* w_row = reinterpret_cast<const float*>(W) + (size_t)row * K;
        for (int k = lane; k < K; k += 32) {
            float wv = w_row[k];
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                int m = m_base + t;
                if (m < M) acc[t] += wv * X[(size_t)m * K + k];
            }
        }
    } else if constexpr (WTYPE == GGML_TYPE_F16) {
        const uint16_t* w_row = reinterpret_cast<const uint16_t*>(W) + (size_t)row * K;
        for (int k = lane; k < K; k += 32) {
            float wv = half_u16_to_f32(w_row[k]);
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                int m = m_base + t;
                if (m < M) acc[t] += wv * X[(size_t)m * K + k];
            }
        }
    } else if constexpr (WTYPE == GGML_TYPE_BF16) {
        const uint16_t* w_row = reinterpret_cast<const uint16_t*>(W) + (size_t)row * K;
        for (int k = lane; k < K; k += 32) {
            float wv = bf16_u16_to_f32(w_row[k]);
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                int m = m_base + t;
                if (m < M) acc[t] += wv * X[(size_t)m * K + k];
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        int m = m_base + t;
        if (m < M) {
            float res = warp_reduce_sum(acc[t]);
            if (lane == 0) Y[(size_t)m * N + row] = res;
        }
    }
}

// =========================================================================
// 4. Normalization & Hyper-Connection Kernels
// =========================================================================
__global__ void hc_init_broadcast_kernel(const float* __restrict__ embd,
                                         float* __restrict__ res_hc,
                                         int M, int hc, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * hc * D;
    if (idx >= total) return;
    int d = idx % D;
    int m = idx / (hc * D);
    res_hc[idx] = embd[m * D + d];
}

__global__ void rmsnorm_grouped_kernel(const float* __restrict__ x,
                                       const float* __restrict__ gamma,
                                       float* __restrict__ out,
                                       int M, int hc, int D, float eps) {
    int row = blockIdx.x; // 0 .. M*hc - 1
    int c = row % hc;
    const float* xr = x + (size_t)row * D;
    const float* gr = gamma + (size_t)c * D;
    float*       yr = out + (size_t)row * D;

    float sum2 = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xr[i];
        sum2 += v * v;
    }
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sum2 = warp_reduce_sum(sum2);
    if (lane == 0) smem[warp] = sum2;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float scale = smem[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        yr[i] = xr[i] * scale * gr[i];
    }
}

__global__ void rmsnorm_grouped_q8_kernel(const float* __restrict__ x,
                                          const float* __restrict__ gamma,
                                          float* __restrict__ out_f32,
                                          block_q8_1* __restrict__ out_q8,
                                          int M, int hc, int D, float eps) {
    int row = blockIdx.x; // 0 .. M*hc - 1
    int c = row % hc;
    int nb = D >> 5;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    const float* xr = x + (size_t)row * D;
    const float* gr = gamma + (size_t)c * D;
    float*       yr = out_f32 ? (out_f32 + (size_t)row * D) : nullptr;
    block_q8_1*  qb = out_q8 + (size_t)row * nb;

    float reg_x[8];
    float sum2 = 0.0f;
    int it = 0;
    for (int b = warp; b < nb; b += 8, ++it) {
        float v = xr[b * 32 + lane];
        if (it < 8) reg_x[it] = v;
        sum2 += v * v;
    }
    __shared__ float smem[8];
    sum2 = warp_reduce_sum(sum2);
    if (lane == 0) smem[warp] = sum2;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float scale = smem[0];

    it = 0;
    for (int b = warp; b < nb; b += 8, ++it) {
        int idx = b * 32 + lane;
        float xv = (it < 8) ? reg_x[it] : xr[idx];
        float yv = xv * scale * gr[idx];
        if (yr) yr[idx] = yv;
        warp_store_q8_1(yv, &qb[b], lane);
    }
}

__global__ void hc_post_combine_rmsnorm_q8_kernel(float* __restrict__ res_hc,
                                                  const float* __restrict__ block_out,
                                                  const float* __restrict__ inject,
                                                  const float* __restrict__ gamma,
                                                  float* __restrict__ out_f32,
                                                  block_q8_1* __restrict__ out_q8,
                                                  int M, int hc, int D, float eps) {
    int row = blockIdx.x; // 0 .. M*hc - 1
    int m = row / hc;
    int c = row % hc;
    int nb = D >> 5;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    float*       rr = res_hc + (size_t)row * D;
    const float* br = block_out + (size_t)m * D;
    const float* gr = gamma + (size_t)c * D;
    float*       yr = out_f32 ? (out_f32 + (size_t)row * D) : nullptr;
    block_q8_1*  qb = out_q8 + (size_t)row * nb;
    float w = 2.0f / (1.0f + expf(-inject[m * hc + c]));

    float reg_x[8];
    float sum2 = 0.0f;
    int it = 0;
    for (int b = warp; b < nb; b += 8, ++it) {
        int idx = b * 32 + lane;
        float xv = rr[idx] + br[idx] * w;
        rr[idx] = xv;
        if (it < 8) reg_x[it] = xv;
        sum2 += xv * xv;
    }
    __shared__ float smem[8];
    sum2 = warp_reduce_sum(sum2);
    if (lane == 0) smem[warp] = sum2;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float scale = smem[0];

    it = 0;
    for (int b = warp; b < nb; b += 8, ++it) {
        int idx = b * 32 + lane;
        float xv = (it < 8) ? reg_x[it] : rr[idx];
        float yv = xv * scale * gr[idx];
        if (yr) yr[idx] = yv;
        warp_store_q8_1(yv, &qb[b], lane);
    }
}

__global__ void rmsnorm_flat_kernel(const float* __restrict__ x,
                                    const float* __restrict__ gamma,
                                    float* __restrict__ out,
                                    int M, int N, float eps) {
    int m = blockIdx.x;
    if (m >= M) return;
    const float* xr = x + (size_t)m * N;
    float*       yr = out + (size_t)m * N;

    float sum2 = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float v = xr[i];
        sum2 += v * v;
    }
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sum2 = warp_reduce_sum(sum2);
    if (lane == 0) smem[warp] = sum2;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)N + eps);
    }
    __syncthreads();
    float scale = smem[0];
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        yr[i] = xr[i] * scale * gamma[i];
    }
}

__global__ void rmsnorm_flat_q8_kernel(const float* __restrict__ x,
                                       const float* __restrict__ gamma,
                                       float* __restrict__ out_f32,
                                       block_q8_1* __restrict__ out_q8,
                                       int M, int N, float eps) {
    int m = blockIdx.x;
    if (m >= M) return;
    int nb = N >> 5;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    const float* xr = x + (size_t)m * N;
    float*       yr = out_f32 ? (out_f32 + (size_t)m * N) : nullptr;
    block_q8_1*  qb = out_q8 + (size_t)m * nb;

    float reg_x[8];
    float sum2 = 0.0f;
    int it = 0;
    for (int b = warp; b < nb; b += 8, ++it) {
        float v = xr[b * 32 + lane];
        if (it < 8) reg_x[it] = v;
        sum2 += v * v;
    }
    __shared__ float smem[8];
    sum2 = warp_reduce_sum(sum2);
    if (lane == 0) smem[warp] = sum2;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)N + eps);
    }
    __syncthreads();
    float scale = smem[0];

    it = 0;
    for (int b = warp; b < nb; b += 8, ++it) {
        int idx = b * 32 + lane;
        float xv = (it < 8) ? reg_x[it] : xr[idx];
        float yv = xv * scale * gamma[idx];
        if (yr) yr[idx] = yv;
        warp_store_q8_1(yv, &qb[b], lane);
    }
}

__global__ void __attribute__((unused)) hc_split_scale_silu_kernel(const float* __restrict__ lo_inject,
                                           float* __restrict__ lo,
                                           float* __restrict__ inject,
                                           int M, int lr, int hc, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = lr + hc;
    if (idx >= M * stride) return;
    int m = idx / stride;
    int j = idx % stride;
    float v = lo_inject[idx] * scale;
    if (j < lr) {
        lo[m * lr + j] = v / (1.0f + expf(-v));
    } else {
        inject[m * hc + (j - lr)] = v;
    }
}

__global__ void hc_split_scale_silu_q8_kernel(const float* __restrict__ lo_inject,
                                              float* __restrict__ lo_f32,
                                              block_q8_1* __restrict__ lo_q8,
                                              float* __restrict__ inject,
                                              int M, int lr, int hc, float scale) {
    int m = blockIdx.x;
    if (m >= M) return;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int nb = lr >> 5;
    int stride = lr + hc;
    const float* src = lo_inject + (size_t)m * stride;
    block_q8_1*  qb  = lo_q8 + (size_t)m * nb;

    for (int b = warp; b < nb; b += 8) {
        int j = b * 32 + lane;
        float v = src[j] * scale;
        float sv = v / (1.0f + expf(-v));
        if (lo_f32) lo_f32[(size_t)m * lr + j] = sv;
        warp_store_q8_1(sv, &qb[b], lane);
    }
    if (inject && threadIdx.x < hc) {
        inject[m * hc + threadIdx.x] = src[lr + threadIdx.x] * scale;
    }
}

__global__ void scale_silu_inplace_kernel(float* __restrict__ x, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i] * scale;
    x[i] = v / (1.0f + expf(-v));
}

__global__ void __attribute__((unused)) hc_pre_gated_kernel(const float* __restrict__ xn,
                                    const float* __restrict__ gate,
                                    float* __restrict__ mixed,
                                    int M, int hc, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D;
    int d = idx % D;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        int off = (m * hc + c) * D + d;
        float g = 1.0f / (1.0f + expf(-gate[off]));
        acc += xn[off] * g;
    }
    mixed[idx] = acc / (float)hc;
}

__global__ void hc_pre_gated_q8_kernel(const float* __restrict__ xn,
                                       const float* __restrict__ gate,
                                       float* __restrict__ mixed_f32,
                                       block_q8_1* __restrict__ mixed_q8,
                                       int M, int hc, int D) {
    int m = blockIdx.y;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int b = blockIdx.x * 8 + warp;
    int nb = D >> 5;
    if (m >= M || b >= nb) return;
    int d = b * 32 + lane;

    float acc = 0.0f;
    #pragma unroll
    for (int c = 0; c < hc; ++c) {
        size_t off = ((size_t)m * hc + c) * D + d;
        float g = 1.0f / (1.0f + expf(-gate[off]));
        acc += xn[off] * g;
    }
    float out_v = acc / (float)hc;
    if (mixed_f32) mixed_f32[(size_t)m * D + d] = out_v;
    warp_store_q8_1(out_v, &mixed_q8[(size_t)m * nb + b], lane);
}

__global__ void hc_post_combine_kernel(float* __restrict__ res_hc,
                                       const float* __restrict__ block_out,
                                       const float* __restrict__ inject,
                                       int M, int hc, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * hc * D) return;
    int d = idx % D;
    int tmp = idx / D;
    int c = tmp % hc;
    int m = tmp / hc;
    float w = 2.0f / (1.0f + expf(-inject[m * hc + c]));
    res_hc[idx] += block_out[m * D + d] * w;
}

__global__ void __attribute__((unused)) mtp_concat_eh_kernel(const float* __restrict__ e_norm,
                                     const float* __restrict__ h_norm,
                                     float* __restrict__ eh_out,
                                     int M, int hc, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * hc * (2 * D);
    if (idx >= total) return;
    int j = idx % (2 * D);
    int row = idx / (2 * D); // m * hc + c
    int m = row / hc;
    if (j < D) {
        eh_out[idx] = e_norm[m * D + j];
    } else {
        eh_out[idx] = h_norm[row * D + (j - D)];
    }
}

// =========================================================================
// 5. PLE / Engram Kernels (Layer 1)
// =========================================================================
__global__ void ple_gate_value_kernel(const float* __restrict__ key,
                                      const float* __restrict__ query,
                                      const float* __restrict__ value,
                                      float* __restrict__ gated,
                                      int M, int hc, int D) {
    int row = blockIdx.x; // 0 .. M*hc - 1
    int m = row / hc;
    const float* kr = key + (size_t)row * D;
    const float* qr = query + (size_t)row * D;
    const float* vr = value + (size_t)m * D;
    float*       gr = gated + (size_t)row * D;

    float dot = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        dot += kr[i] * qr[i];
    }
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    dot = warp_reduce_sum(dot);
    if (lane == 0) smem[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            float s = v * rsqrtf((float)D);
            float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            smem[0] = 1.0f / (1.0f + expf(-(sgn * mag)));
        }
    }
    __syncthreads();
    float gate = smem[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        gr[i] = vr[i] * gate;
    }
}

__global__ void ple_dilated_conv_silu_add_kernel(
        const float* __restrict__ normed,
        const float* __restrict__ gated,
        const half*  __restrict__ conv_w,
        float*       __restrict__ conv_state, // [hist, C]
        float*       __restrict__ hidden,     // [M, C]
        int M, int C, int K, int dil) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    int hist = (K - 1) * dil; // 9 for K=4, dil=3
    float w[8];
    for (int k = 0; k < K; ++k) {
        w[k] = __half2float(conv_w[(size_t)c * K + k]);
    }
    // Load local ring of history into registers (hist <= 16)
    float hbuf[16];
    for (int i = 0; i < hist; ++i) {
        hbuf[i] = conv_state[(size_t)i * C + c];
    }

    // Process tokens sequentially for this channel (M is small: 1..64)
    for (int m = 0; m < M; ++m) {
        float cur_x = normed[(size_t)m * C + c];
        // out = sum_{k=0..K-1} w[k] * x_at(m - (K-1-k)*dil)
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            int lag = (K - 1 - k) * dil; // 9, 6, 3, 0
            float xv;
            if (lag == 0) {
                xv = cur_x;
            } else if (m - lag >= 0) {
                xv = normed[(size_t)(m - lag) * C + c];
            } else {
                // index into hbuf: hist + (m - lag)
                xv = hbuf[hist + (m - lag)];
            }
            acc += w[k] * xv;
        }
        float silu_out = acc / (1.0f + expf(-acc));
        hidden[(size_t)m * C + c] += gated[(size_t)m * C + c] + silu_out;
    }

    // Update conv_state with the last `hist` elements of [hbuf, normed[0..M-1]]
    for (int i = 0; i < hist; ++i) {
        int src_idx = M + i - hist; // relative to start of normed
        float v = (src_idx >= 0) ? normed[(size_t)src_idx * C + c] : hbuf[src_idx + hist];
        conv_state[(size_t)i * C + c] = v;
    }
}

// =========================================================================
__global__ void gdn_norm_gated_q8_kernel(const float* __restrict__ attn_out,
                                         const float* __restrict__ ssm_norm,
                                         const float* __restrict__ qkvz,
                                         int stride_qkvz,
                                         float* __restrict__ out_f32,
                                         block_q8_1* __restrict__ out_q8,
                                         int M, float eps) {
    int m = blockIdx.y;
    int h = blockIdx.x * blockDim.y + threadIdx.y; // 0..31
    if (m >= M || h >= 32) return;
    int lane = threadIdx.x;

    const float* x = attn_out + (size_t)m * 4096 + h * 128;
    const float* z = qkvz + (size_t)m * stride_qkvz + 8192 + h * 128;
    float*       y = out_f32 ? (out_f32 + (size_t)m * 4096 + h * 128) : nullptr;
    block_q8_1* qb = out_q8 + (size_t)m * 128 + h * 4;

    float v0 = x[0  + lane], v1 = x[32 + lane], v2 = x[64 + lane], v3 = x[96 + lane];
    float sum2 = warp_reduce_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3);
    float inv = rsqrtf(sum2 / 128.0f + eps);

    float vals[4] = {v0, v1, v2, v3};
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        int idx = b * 32 + lane;
        float g = 1.0f / (1.0f + expf(-z[idx]));
        float yv = vals[b] * inv * ssm_norm[idx] * g;
        if (y) y[idx] = yv;
        warp_store_q8_1(yv, &qb[b], lane);
    }
}

// =========================================================================
// 7. Full / QSA Attention Kernels (10 full layers + 1 MTP layer)
// =========================================================================
__global__ void attn_q_split_norm_rope_kernel(const float* __restrict__ q_full,
                                              const float* __restrict__ q_norm_w,
                                              float* __restrict__ q_out,
                                              float* __restrict__ gate_out,
                                              int M, int pos_start_val, const int32_t* __restrict__ d_pos_start,
                                              int n_heads,
                                              int head_dim, int rope_dims,
                                              float freq_base, float eps) {
    int m = blockIdx.y;
    int h = blockIdx.x;
    if (m >= M || h >= n_heads) return;
    int pos_start = d_pos_start ? *d_pos_start : pos_start_val;

    const float* src_q = q_full + ((size_t)m * n_heads + h) * (2 * head_dim);
    const float* src_g = src_q + head_dim;
    float* dst_q = q_out + ((size_t)m * n_heads + h) * head_dim;
    float* dst_g = gate_out + ((size_t)m * n_heads + h) * head_dim;

    // 1 warp (32 lanes) handles 256 dims (8 elems/lane)
    int lane = threadIdx.x;
    float qv[8];
    float sum2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        qv[i] = src_q[d];
        sum2 += qv[i] * qv[i];
        dst_g[d] = src_g[d];
    }
    sum2 = warp_reduce_sum(sum2);
    float inv = rsqrtf(sum2 / (float)head_dim + eps);

    // Apply RMSNorm gamma
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        qv[i] = qv[i] * inv * q_norm_w[d];
    }

    // Partial NeoX RoPE on first rope_dims=64: pairs (lane, lane+32) for lane=0..31!
    // qv[0] is dim `lane`, qv[1] is dim `lane + 32`!
    int half_r = rope_dims / 2; // 32
    if (lane < half_r) {
        float freq = powf(freq_base, -2.0f * (float)lane / (float)rope_dims);
        float ang = (float)(pos_start + m) * freq;
        float c = cosf(ang), s = sinf(ang);
        float x0 = qv[0], x1 = qv[1];
        qv[0] = x0 * c - x1 * s;
        qv[1] = x0 * s + x1 * c;
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst_q[lane + i * 32] = qv[i];
    }
}

__global__ void attn_kv_norm_rope_store_i8_kernel(const float* __restrict__ k_in,
                                                  const float* __restrict__ v_in,
                                                  const float* __restrict__ k_norm_w,
                                                  int8_t* __restrict__ k_cache_i8,
                                                  half*   __restrict__ k_scale,
                                                  int8_t* __restrict__ v_cache_i8,
                                                  half*   __restrict__ v_scale,
                                                  int M, int pos_start_val, const int32_t* __restrict__ d_pos_start,
                                                  int n_kv_heads,
                                                  int head_dim, int rope_dims,
                                                  float freq_base, float eps) {
    int m = blockIdx.y;
    int h = blockIdx.x;
    if (m >= M || h >= n_kv_heads) return;

    int pos = (d_pos_start ? *d_pos_start : pos_start_val) + m;
    const float* src_k = k_in + ((size_t)m * n_kv_heads + h) * head_dim;
    const float* src_v = v_in + ((size_t)m * n_kv_heads + h) * head_dim;
    int8_t* dst_k = k_cache_i8 + ((size_t)pos * n_kv_heads + h) * head_dim;
    int8_t* dst_v = v_cache_i8 + ((size_t)pos * n_kv_heads + h) * head_dim;

    int lane = threadIdx.x;
    float kv[8], vv[8];
    float sum2 = 0.0f, vamax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        kv[i] = src_k[d];
        vv[i] = src_v[d];
        sum2 += kv[i] * kv[i];
        vamax = fmaxf(vamax, fabsf(vv[i]));
    }
    sum2  = warp_reduce_sum(sum2);
    vamax = warp_reduce_max(vamax);
    float inv = rsqrtf(sum2 / (float)head_dim + eps);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        kv[i] = kv[i] * inv * k_norm_w[d];
    }

    int half_r = rope_dims / 2;
    if (lane < half_r) {
        float freq = powf(freq_base, -2.0f * (float)lane / (float)rope_dims);
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        float x0 = kv[0], x1 = kv[1];
        kv[0] = x0 * c - x1 * s;
        kv[1] = x0 * s + x1 * c;
    }

    float kamax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) kamax = fmaxf(kamax, fabsf(kv[i]));
    kamax = warp_reduce_max(kamax);

    float kd = kamax / 127.0f;
    float vd = vamax / 127.0f;
    float inv_kd = (kamax > 0.0f) ? (127.0f / kamax) : 0.0f;
    float inv_vd = (vamax > 0.0f) ? (127.0f / vamax) : 0.0f;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        dst_k[d] = (int8_t)max(-127, min(127, __float2int_rn(kv[i] * inv_kd)));
        dst_v[d] = (int8_t)max(-127, min(127, __float2int_rn(vv[i] * inv_vd)));
    }
    if (lane == 0) {
        k_scale[(size_t)pos * n_kv_heads + h] = __float2half(kd);
        v_scale[(size_t)pos * n_kv_heads + h] = __float2half(vd);
    }
}

// 8-Warp Shared-KV INT8 + Turing __dp4a GQA (8:1) FlashDecoding + fused sigmoid output gate!
// Grid: (n_kv_heads=2, M), Block: (32, 8) = 256 threads (8 warps = all 8 Q heads sharing 1 KV head!)
// Every INT8 K and V vector (256 bytes) is loaded ONCE into shared memory and shared across ALL 8 Q heads
// (8x KV bandwidth reduction + 2x INT8 compression = 16x less KV traffic + Turing __dp4a dot products!)
__global__ void attn_gqa_gated_i8_kernel(const float* __restrict__ q,
                                         const int8_t* __restrict__ k_cache_i8,
                                         const half*   __restrict__ k_scale,
                                         const int8_t* __restrict__ v_cache_i8,
                                         const half*   __restrict__ v_scale,
                                         const float*  __restrict__ gate,
                                         const int32_t* __restrict__ sel_blocks,
                                         int n_top_blocks, int kpool,
                                         float* __restrict__ out,
                                         int M, int pos_start_val, const int32_t* __restrict__ d_pos_start,
                                         int n_heads, int n_kv_heads, int head_dim) {
    int m   = blockIdx.y;
    int kvh = blockIdx.x;
    if (m >= M || kvh >= n_kv_heads) return;

    int gqa_ratio = n_heads / n_kv_heads; // 8
    int warp = threadIdx.y;               // 0..7 (1 warp per Q head!)
    int lane = threadIdx.x;               // 0..31 (8 dims/lane -> 256 dims!)
    int h    = kvh * gqa_ratio + warp;

    int cur_pos = (d_pos_start ? *d_pos_start : pos_start_val) + m;
    int seq_len = cur_pos + 1;

    const float* q_ptr = q    + ((size_t)m * n_heads + h) * head_dim;
    const float* g_ptr = gate + ((size_t)m * n_heads + h) * head_dim;
    float*       o_ptr = out  + ((size_t)m * n_heads + h) * head_dim;

    // Quantize this warp's Q head [256] into INT8 in registers (2 int32s = 8 int8s per lane!)
    // Contiguous mapping: lane owns dims [lane*8 .. lane*8 + 7] for direct int32 __dp4a!
    float qf[8];
    float qamax = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    ldg256_f32(q_ptr + lane * 8, qf);
    #pragma unroll
    for (int i = 0; i < 8; ++i) qamax = fmaxf(qamax, fabsf(qf[i]));
#else
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qf[i] = q_ptr[lane * 8 + i];
        qamax = fmaxf(qamax, fabsf(qf[i]));
    }
#endif
    qamax = warp_reduce_max_abs(qamax);
    float qd = (qamax / 127.0f) * rsqrtf((float)head_dim);
    float inv_qd = (qamax > 0.0f) ? (127.0f / qamax) : 0.0f;

    int q_i32_0 = 0, q_i32_1 = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int8_t v0 = (int8_t)max(-127, min(127, __float2int_rn(qf[k]     * inv_qd)));
        int8_t v1 = (int8_t)max(-127, min(127, __float2int_rn(qf[4 + k] * inv_qd)));
        q_i32_0 |= ((int)(uint8_t)v0 << (8 * k));
        q_i32_1 |= ((int)(uint8_t)v1 << (8 * k));
    }

    // Shared memory staging for ONE K vector (256B) + ONE V vector (256B) + scales (shared by all 8 warps!)
    __shared__ int   s_k[64]; // 256 int8s as 64 int32s
    __shared__ int8_t s_v[256];
    __shared__ float s_ks, s_vs;

    int tid = warp * 32 + lane; // 0..255
    float max_l = -FLT_MAX;
    float sum_e = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    auto attend_pos = [&](int p) {
        // Cooperatively load K[256] and V[256] ONCE across all 256 threads (1 byte/thread = 2 cache lines!)
        const int8_t* kp = k_cache_i8 + ((size_t)p * n_kv_heads + kvh) * head_dim;
        const int8_t* vp = v_cache_i8 + ((size_t)p * n_kv_heads + kvh) * head_dim;
        if (tid < 64) s_k[tid] = reinterpret_cast<const int*>(kp)[tid];
        s_v[tid] = vp[tid];
        if (tid == 0) {
            s_ks = __half2float(k_scale[(size_t)p * n_kv_heads + kvh]);
            s_vs = __half2float(v_scale[(size_t)p * n_kv_heads + kvh]);
        }
        __syncthreads();

        // Each warp computes Q_h . K via 2 hardware Turing __dp4a instructions!
        int idot = dp4a(q_i32_0, s_k[lane * 2 + 0], 0);
        idot     = dp4a(q_i32_1, s_k[lane * 2 + 1], idot);
        float dot = (float)warp_reduce_sum_i32(idot) * (qd * s_ks);

        float new_max = fmaxf(max_l, dot);
        float alpha = (max_l == -FLT_MAX) ? 0.0f : expf(max_l - new_max);
        float w = expf(dot - new_max);
        sum_e = sum_e * alpha + w;
        float wv = w * s_vs;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = acc[i] * alpha + wv * (float)s_v[lane * 8 + i];
        }
        max_l = new_max;
        __syncthreads();
    };

    if (sel_blocks == nullptr) {
        for (int p = 0; p < seq_len; ++p) attend_pos(p);
    } else {
        const int32_t* blks = sel_blocks + (size_t)m * n_top_blocks;
        for (int bi = 0; bi < n_top_blocks; ++bi) {
            int b = blks[bi];
            if (b < 0) continue;
            int p0 = b * kpool;
            for (int k = 0; k < kpool; ++k) {
                int p = p0 + k;
                if (p < seq_len) attend_pos(p);
            }
        }
        int tail_start = (seq_len / kpool) * kpool;
        for (int p = tail_start; p < seq_len; ++p) attend_pos(p);
    }

    float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    float gv[8], ov[8];
    ldg256_f32(g_ptr + lane * 8, gv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float sig = 1.0f / (1.0f + expf(-gv[i]));
        ov[i] = acc[i] * inv_s * sig;
    }
    stg256_f32(o_ptr + lane * 8, ov);
#else
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane * 8 + i;
        float sig = 1.0f / (1.0f + expf(-g_ptr[d]));
        o_ptr[d] = acc[i] * inv_s * sig;
    }
#endif
}

// QSA Indexer key store + pooling kernel
__global__ void qsa_store_pool_k_kernel(const float* __restrict__ k_idx_raw,
                                        const float* __restrict__ k_norm_w,
                                        half* __restrict__ k_raw_cache,
                                        half* __restrict__ k_pool_cache,
                                        int M, int pos_start_val, const int32_t* __restrict__ d_pos_start,
                                        int idx_dim,
                                        int kpool, int rope_dims,
                                        float freq_base, float eps) {
    // Store raw keys first (simple 1-block grid for small M, then pool any completed blocks)
    int lane = threadIdx.x; // 0..31, 4 dims/lane = 128
    int pos_start = d_pos_start ? *d_pos_start : pos_start_val;
    for (int m = 0; m < M; ++m) {
        int pos = pos_start + m;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = lane + i * 32;
            k_raw_cache[(size_t)pos * idx_dim + d] = __float2half(k_idx_raw[(size_t)m * idx_dim + d]);
        }
        __syncwarp();
        // Did we just complete a block of kpool tokens? (pos % kpool == kpool - 1)
        if ((pos % kpool) == (kpool - 1)) {
            int b = pos / kpool;
            int p0 = b * kpool;
            float kv[4] = {0, 0, 0, 0};
            for (int k = 0; k < kpool; ++k) {
                const half* rk = k_raw_cache + (size_t)(p0 + k) * idx_dim;
                #pragma unroll
                for (int i = 0; i < 4; ++i) kv[i] += __half2float(rk[lane + i * 32]);
            }
            float inv_k = 1.0f / (float)kpool;
            float sum2 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) { kv[i] *= inv_k; sum2 += kv[i] * kv[i]; }
            sum2 = warp_reduce_sum(sum2);
            float inv = rsqrtf(sum2 / (float)idx_dim + eps);
            #pragma unroll
            for (int i = 0; i < 4; ++i) kv[i] = kv[i] * inv * k_norm_w[lane + i * 32];

            // Partial NeoX RoPE rotated to block's first member p0
            int half_r = rope_dims / 2; // 32
            if (lane < half_r) {
                float freq = powf(freq_base, -2.0f * (float)lane / (float)rope_dims);
                float ang = (float)p0 * freq;
                float c = cosf(ang), s = sinf(ang);
                float x0 = kv[0], x1 = kv[1];
                kv[0] = x0 * c - x1 * s;
                kv[1] = x0 * s + x1 * c;
            }
            half* pk = k_pool_cache + (size_t)b * idx_dim;
            #pragma unroll
            for (int i = 0; i < 4; ++i) pk[lane + i * 32] = __float2half(kv[i]);
        }
    }
}

// QSA Indexer scoring + parallel binary-search top-K block selection (only invoked when seq_len > indexer_budget)
// 8 warps (256 threads) per token; scales cleanly to 64K-128K+ context in < 0.05 ms with zero SMEM overflow!
__global__ void qsa_score_topk_kernel(const float* __restrict__ q_idx_raw,
                                      const float* __restrict__ q_norm_w,
                                      const half*  __restrict__ k_pool_cache,
                                      float*       __restrict__ scores_buf,
                                      int          scores_stride,
                                      int32_t*     __restrict__ sel_blocks,
                                      int M, int pos_start, int n_idx_heads, int idx_dim,
                                      int kpool, int top_k_blocks,
                                      int rope_dims, float freq_base, float eps) {
    int m = blockIdx.x;
    if (m >= M) return;
    int lane = threadIdx.x;        // 0..31
    int warp = threadIdx.y;        // 0..7
    int tid  = warp * 32 + lane;   // 0..255
    int pos = pos_start + m;
    int n_blocks = (pos + 1) / kpool;

    // 1. Warp 0 norms + RoPEs all 4 indexer query heads into shared memory [4, 128]
    __shared__ float sq[4 * 128];
    if (warp == 0) {
        for (int h = 0; h < n_idx_heads; ++h) {
            const float* qr = q_idx_raw + ((size_t)m * n_idx_heads + h) * idx_dim;
            float qv[4];
            float sum2 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) { qv[i] = qr[lane + i * 32]; sum2 += qv[i] * qv[i]; }
            sum2 = warp_reduce_sum(sum2);
            float inv = rsqrtf(sum2 / (float)idx_dim + eps);
            #pragma unroll
            for (int i = 0; i < 4; ++i) qv[i] = qv[i] * inv * q_norm_w[lane + i * 32];
            if (lane < rope_dims / 2) {
                float freq = powf(freq_base, -2.0f * (float)lane / (float)rope_dims);
                float ang = (float)pos * freq;
                float c = cosf(ang), s = sinf(ang);
                float x0 = qv[0], x1 = qv[1];
                qv[0] = x0 * c - x1 * s;
                qv[1] = x0 * s + x1 * c;
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) sq[h * 128 + lane + i * 32] = qv[i];
        }
    }
    __syncthreads();

    int32_t* out = sel_blocks + (size_t)m * top_k_blocks;
    if (n_blocks <= top_k_blocks) {
        for (int b = tid; b < top_k_blocks; b += 256) {
            out[b] = (b < n_blocks) ? b : -1;
        }
        return;
    }

    // 2. All 8 warps score blocks in parallel and track min/max score
    float* scores = scores_buf + (size_t)m * scores_stride;
    float scale = rsqrtf((float)idx_dim);
    float local_min = FLT_MAX;
    float local_max = -FLT_MAX;
    for (int b = warp; b < n_blocks; b += 8) {
        const half* kp = k_pool_cache + (size_t)b * idx_dim;
        float k0 = __half2float(kp[lane + 0]),  k1 = __half2float(kp[lane + 32]);
        float k2 = __half2float(kp[lane + 64]), k3 = __half2float(kp[lane + 96]);
        float bscore = 0.0f;
        for (int h = 0; h < n_idx_heads; ++h) {
            const float* qh = sq + h * 128;
            float dot = warp_reduce_sum(qh[lane]*k0 + qh[lane+32]*k1 + qh[lane+64]*k2 + qh[lane+96]*k3);
            if (dot > 0.0f) bscore += dot * scale;
        }
        if (lane == 0) {
            scores[b] = bscore;
            local_min = fminf(local_min, bscore);
            local_max = fmaxf(local_max, bscore);
        }
    }

    __shared__ float s_wmin[8], s_wmax[8];
    __shared__ int   s_wcnt[8];
    __shared__ float s_lo, s_hi;
    __shared__ int   s_write_cnt;
    if (lane == 0) { s_wmin[warp] = local_min; s_wmax[warp] = local_max; }
    __syncthreads();
    if (tid == 0) {
        float mn = FLT_MAX, mx = -FLT_MAX;
        for (int w = 0; w < 8; ++w) { mn = fminf(mn, s_wmin[w]); mx = fmaxf(mx, s_wmax[w]); }
        s_lo = mn;
        s_hi = mx;
        s_write_cnt = 0;
    }
    __syncthreads();

    // 3. 24-iteration 256-thread parallel binary search for exact top-K threshold
    for (int it = 0; it < 24; ++it) {
        float mid = 0.5f * (s_lo + s_hi);
        int c = 0;
        for (int b = tid; b < n_blocks; b += 256) {
            if (scores[b] > mid) c++;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) c += __shfl_xor_sync(0xFFFFFFFFu, c, off);
        if (lane == 0) s_wcnt[warp] = c;
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += s_wcnt[w];
            if (tot >= top_k_blocks) s_lo = mid;
            else                     s_hi = mid;
        }
        __syncthreads();
    }

    // 4. Two-pass parallel emit: strictly above s_hi first, then boundary ties [s_lo, s_hi]
    float hi = s_hi;
    float lo = s_lo;
    for (int b = tid; b < n_blocks; b += 256) {
        if (scores[b] > hi) {
            int dst = atomicAdd(&s_write_cnt, 1);
            if (dst < top_k_blocks) out[dst] = b;
        }
    }
    __syncthreads();
    if (s_write_cnt < top_k_blocks) {
        for (int b = tid; b < n_blocks; b += 256) {
            float sc = scores[b];
            if (sc >= lo && sc <= hi) {
                int dst = atomicAdd(&s_write_cnt, 1);
                if (dst < top_k_blocks) out[dst] = b;
            }
        }
    }
    __syncthreads();
    if (s_write_cnt < top_k_blocks) {
        for (int b = tid; b < n_blocks; b += 256) {
            if (scores[b] < lo) {
                int dst = atomicAdd(&s_write_cnt, 1);
                if (dst < top_k_blocks) out[dst] = b;
            }
        }
    }
}

__global__ void silu_mul_q8_kernel(const float* __restrict__ gate,
                                   const float* __restrict__ up,
                                   block_q8_1* __restrict__ out_q8,
                                   int total_blocks) {
    int bid = blockIdx.x * blockDim.y + threadIdx.y;
    if (bid >= total_blocks) return;
    int lane = threadIdx.x;
    size_t idx = (size_t)bid * 32 + lane;
    float g = gate[idx];
    float v = (g / (1.0f + expf(-g))) * up[idx];
    warp_store_q8_1(v, &out_q8[bid], lane);
}

__global__ void __attribute__((unused)) add_gated_shexp_kernel(float* __restrict__ out,
                                       const float* __restrict__ shexp,
                                       const float* __restrict__ sh_gate,
                                       int M, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D;
    float g = 1.0f / (1.0f + expf(-sh_gate[m]));
    out[idx] += shexp[idx] * g;
}

// Helper: ZERO-SPILL compile-time unrolled cooperative multi-token row dot product!
template <int MAX_T>
__device__ __forceinline__ void dot_row_multi_dispatch(GGMLType type, const void* base,
                                                       int row, const block_q8_1* x_base,
                                                       const int32_t* tok_idx, int n_toks,
                                                       int K, int lane, float* out_vals) {
    int nb_x = K / 32;
    int nb_w = K / 256;
    float acc[MAX_T];
    #pragma unroll
    for (int i = 0; i < MAX_T; ++i) acc[i] = 0.0f;

    if (type == GGML_TYPE_IQ4_XS) {
        const block_iq4_xs* w_row = reinterpret_cast<const block_iq4_xs*>(base) + (size_t)row * nb_w;
        for (int b = 0; b < nb_w; ++b) {
            coop_iq4_xs_block_multi<MAX_T>(w_row[b], x_base, tok_idx, n_toks, nb_x, b, lane, acc);
        }
    } else if (type == GGML_TYPE_Q4_K) {
        const block_q4_K* w_row = reinterpret_cast<const block_q4_K*>(base) + (size_t)row * nb_w;
        for (int b = 0; b < nb_w; ++b) {
            coop_q4_K_block_multi<MAX_T>(w_row[b], x_base, tok_idx, n_toks, nb_x, b, lane, acc);
        }
    } else if (type == GGML_TYPE_Q5_K) {
        const block_q5_K* w_row = reinterpret_cast<const block_q5_K*>(base) + (size_t)row * nb_w;
        for (int b = 0; b < nb_w; ++b) {
            coop_q5_K_block_multi<MAX_T>(w_row[b], x_base, tok_idx, n_toks, nb_x, b, lane, acc);
        }
    } else if (type == GGML_TYPE_Q6_K) {
        const block_q6_K* w_row = reinterpret_cast<const block_q6_K*>(base) + (size_t)row * nb_w;
        for (int b = 0; b < nb_w; ++b) {
            coop_q6_K_block_multi<MAX_T>(w_row[b], x_base, tok_idx, n_toks, nb_x, b, lane, acc);
        }
    } else if (type == GGML_TYPE_IQ2_XXS) {
        const block_iq2_xxs* w_row = reinterpret_cast<const block_iq2_xxs*>(base) + (size_t)row * nb_w;
        for (int b = 0; b < nb_w; ++b) coop_iq2_xxs_block_multi<MAX_T>(w_row[b], x_base, tok_idx, n_toks, nb_x, b, lane, acc);
    } else if (type == GGML_TYPE_IQ2_XS) {
        const block_iq2_xs* w_row = reinterpret_cast<const block_iq2_xs*>(base) + (size_t)row * nb_w;
        for (int b = 0; b < nb_w; ++b) coop_iq2_xs_block_multi<MAX_T>(w_row[b], x_base, tok_idx, n_toks, nb_x, b, lane, acc);
    } else if (type == GGML_TYPE_IQ2_S) {
        const block_iq2_s* w_row = reinterpret_cast<const block_iq2_s*>(base) + (size_t)row * nb_w;
        for (int b = 0; b < nb_w; ++b) coop_iq2_s_block_multi<MAX_T>(w_row[b], x_base, tok_idx, n_toks, nb_x, b, lane, acc);
    } else if (type == GGML_TYPE_IQ3_XXS) {
        const block_iq3_xxs* w_row = reinterpret_cast<const block_iq3_xxs*>(base) + (size_t)row * nb_w;
        for (int b = 0; b < nb_w; ++b) coop_iq3_xxs_block_multi<MAX_T>(w_row[b], x_base, tok_idx, n_toks, nb_x, b, lane, acc);
    } else if (type == GGML_TYPE_IQ3_S) {
        const block_iq3_s* w_row = reinterpret_cast<const block_iq3_s*>(base) + (size_t)row * nb_w;
        for (int b = 0; b < nb_w; ++b) coop_iq3_s_block_multi<MAX_T>(w_row[b], x_base, tok_idx, n_toks, nb_x, b, lane, acc);
    } else if (type == GGML_TYPE_Q8_0) {
        const block_q8_0* w_row = reinterpret_cast<const block_q8_0*>(base) + (size_t)row * nb_x;
        for (int b = 0; b + 4 <= nb_x; b += 4) {
            coop_q8_0_step_multi<MAX_T>(w_row, x_base, tok_idx, n_toks, nb_x, b, lane, acc);
        }
    }
    #pragma unroll
    for (int i = 0; i < MAX_T; ++i) {
        if (i < n_toks) out_vals[i] = warp_reduce_sum(acc[i]);
    }
}

static_assert(sizeof(ExpertGroupTask) % sizeof(uint32_t) == 0, "ExpertGroupTask must be 4-byte aligned");

__device__ __forceinline__ void load_grp_to_smem(ExpertGroupTask& s_grp,
                                                 const ExpertGroupTask* __restrict__ groups,
                                                 int g, int tid) {
    constexpr int N_U32 = (int)(sizeof(ExpertGroupTask) / sizeof(uint32_t));
    if (tid < N_U32) {
        reinterpret_cast<uint32_t*>(&s_grp)[tid] = reinterpret_cast<const uint32_t*>(&groups[g])[tid];
    }
}

template <GGMLType WTYPE>
struct IqGridTraits {
    static constexpr int N64 = 1;
    static constexpr int N32 = 1;
};
template <> struct IqGridTraits<GGML_TYPE_IQ2_XXS> { static constexpr int N64 = 256;  static constexpr int N32 = 1; };
template <> struct IqGridTraits<GGML_TYPE_IQ2_XS>  { static constexpr int N64 = 512;  static constexpr int N32 = 1; };
template <> struct IqGridTraits<GGML_TYPE_IQ2_S>   { static constexpr int N64 = 1024; static constexpr int N32 = 1; };
template <> struct IqGridTraits<GGML_TYPE_IQ3_XXS> { static constexpr int N64 = 1;    static constexpr int N32 = 256; };
template <> struct IqGridTraits<GGML_TYPE_IQ3_S>   { static constexpr int N64 = 1;    static constexpr int N32 = 512; };

template <GGMLType WTYPE>
__device__ __forceinline__ void load_iq_grid_to_smem(uint64_t* s_grid64, uint32_t* s_grid32, int tid) {
    if constexpr (WTYPE == GGML_TYPE_IQ2_S) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_grid64[i * 256 + tid] = __ldg(&C_IQ2S_GRID[i * 256 + tid]);
    } else if constexpr (WTYPE == GGML_TYPE_IQ2_XS) {
        s_grid64[tid]       = __ldg(&C_IQ2XS_GRID[tid]);
        s_grid64[256 + tid] = __ldg(&C_IQ2XS_GRID[256 + tid]);
    } else if constexpr (WTYPE == GGML_TYPE_IQ2_XXS) {
        s_grid64[tid] = __ldg(&C_IQ2XXS_GRID[tid]);
    } else if constexpr (WTYPE == GGML_TYPE_IQ3_S) {
        s_grid32[tid]       = __ldg(&C_IQ3S_GRID[tid]);
        s_grid32[256 + tid] = __ldg(&C_IQ3S_GRID[256 + tid]);
    } else if constexpr (WTYPE == GGML_TYPE_IQ3_XXS) {
        s_grid32[tid] = __ldg(&C_IQ3XXS_GRID[tid]);
    } else {
        (void)s_grid64; (void)s_grid32; (void)tid;
    }
}

// 4-Superblock BCF-SMEM + SMEM-Codebook dot for ALL 6 IQ routed Gate+Up types!
template <GGMLType WTYPE, int CUR_N>
__device__ __forceinline__ void coop4_iq_smem_grid_dot(const void* __restrict__ w_base,
                                                       int row, int b0, int nb_w,
                                                       const SmemBCF<4>& sm,
                                                       const uint64_t* __restrict__ s_grid64,
                                                       const uint32_t* __restrict__ s_grid32,
                                                       int lane, float* acc) {
    int b  = b0 + (lane >> 3);
    int ib = lane & 7;
    if (b >= nb_w) return;
    (void)s_grid64; (void)s_grid32;

    if constexpr (WTYPE == GGML_TYPE_IQ4_XS) {
        const block_iq4_xs& w = (reinterpret_cast<const block_iq4_xs*>(w_base) + (size_t)row * nb_w)[b];
        float d = half_u16_to_f32(ldg_moe(&w.d));
        int ls = ((ldg_moe(&w.scales_l[ib >> 1]) >> (4 * (ib & 1))) & 0xF) | (((ldg_moe(&w.scales_h) >> (2 * ib)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        const uint2* qp = reinterpret_cast<const uint2*>(w.qs + ib * 16);
        uint2 q01 = ldg_moe(qp + 0);
        uint2 q23 = ldg_moe(qp + 1);
        int wl0 = decode_iq4nl_4x(pack4_lo_nibbles(q01.x)), wl1 = decode_iq4nl_4x(pack4_lo_nibbles(q01.y));
        int wl2 = decode_iq4nl_4x(pack4_lo_nibbles(q23.x)), wl3 = decode_iq4nl_4x(pack4_lo_nibbles(q23.y));
        int wh0 = decode_iq4nl_4x(pack4_hi_nibbles(q01.x)), wh1 = decode_iq4nl_4x(pack4_hi_nibbles(q01.y));
        int wh2 = decode_iq4nl_4x(pack4_hi_nibbles(q23.x)), wh3 = decode_iq4nl_4x(pack4_hi_nibbles(q23.y));
        #pragma unroll
        for (int t = 0; t < CUR_N; ++t) {
            int4 xlo = sm.q0[t][lane], xhi = sm.q1[t][lane];
            int s = dp4a(wl0, xlo.x, 0); s = dp4a(wl1, xlo.y, s); s = dp4a(wl2, xlo.z, s); s = dp4a(wl3, xlo.w, s);
            s     = dp4a(wh0, xhi.x, s); s = dp4a(wh1, xhi.y, s); s = dp4a(wh2, xhi.z, s); s = dp4a(wh3, xhi.w, s);
            acc[t] += dl * sm.ds0[t][lane].x * (float)s;
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ2_XXS) {
        const block_iq2_xxs& w = (reinterpret_cast<const block_iq2_xxs*>(w_base) + (size_t)row * nb_w)[b];
        uint32_t aux0 = (uint32_t)ldg_moe_i32_u(w.qs + 4 * ib + 0);
        uint32_t aux1 = (uint32_t)ldg_moe_i32_u(w.qs + 4 * ib + 2);
        float db = half_u16_to_f32(ldg_moe_u16_u(&w.d)) * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        uint64_t g0 = s_grid64[(aux0 >>  0) & 0xFFu], g1 = s_grid64[(aux0 >>  8) & 0xFFu];
        uint64_t g2 = s_grid64[(aux0 >> 16) & 0xFFu], g3 = s_grid64[(aux0 >> 24) & 0xFFu];
        uint32_t s0 = ksigns_iq2xs_popc((aux1 >>  0) & 127u), s1 = ksigns_iq2xs_popc((aux1 >>  7) & 127u);
        uint32_t s2 = ksigns_iq2xs_popc((aux1 >> 14) & 127u), s3 = ksigns_iq2xs_popc((aux1 >> 21) & 127u);
        int wl0 = apply_iq_signs_4x((uint32_t)g0, s0 & 0xFu), wl1 = apply_iq_signs_4x((uint32_t)(g0 >> 32), s0 >> 4);
        int wl2 = apply_iq_signs_4x((uint32_t)g1, s1 & 0xFu), wl3 = apply_iq_signs_4x((uint32_t)(g1 >> 32), s1 >> 4);
        int wh0 = apply_iq_signs_4x((uint32_t)g2, s2 & 0xFu), wh1 = apply_iq_signs_4x((uint32_t)(g2 >> 32), s2 >> 4);
        int wh2 = apply_iq_signs_4x((uint32_t)g3, s3 & 0xFu), wh3 = apply_iq_signs_4x((uint32_t)(g3 >> 32), s3 >> 4);
        #pragma unroll
        for (int t = 0; t < CUR_N; ++t) {
            int4 xlo = sm.q0[t][lane], xhi = sm.q1[t][lane];
            int s = dp4a(wl0, xlo.x, 0); s = dp4a(wl1, xlo.y, s); s = dp4a(wl2, xlo.z, s); s = dp4a(wl3, xlo.w, s);
            s     = dp4a(wh0, xhi.x, s); s = dp4a(wh1, xhi.y, s); s = dp4a(wh2, xhi.z, s); s = dp4a(wh3, xhi.w, s);
            acc[t] += db * sm.ds0[t][lane].x * (float)s;
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ2_XS) {
        const block_iq2_xs& w = (reinterpret_cast<const block_iq2_xs*>(w_base) + (size_t)row * nb_w)[b];
        float d    = half_u16_to_f32(ldg_moe_u16_u(&w.d));
        uint8_t sc = ldg_moe(&w.scales[ib]);
        float db0  = d * (0.5f + (float)(sc & 0xFu)) * 0.25f;
        float db1  = d * (0.5f + (float)(sc >>  4)) * 0.25f;
        uint16_t q0 = ldg_moe_u16_u(w.qs + 4 * ib + 0), q1 = ldg_moe_u16_u(w.qs + 4 * ib + 1);
        uint16_t q2 = ldg_moe_u16_u(w.qs + 4 * ib + 2), q3 = ldg_moe_u16_u(w.qs + 4 * ib + 3);
        uint64_t g0 = s_grid64[q0 & 511u], g1 = s_grid64[q1 & 511u];
        uint64_t g2 = s_grid64[q2 & 511u], g3 = s_grid64[q3 & 511u];
        uint32_t s0 = ksigns_iq2xs_popc(q0 >> 9), s1 = ksigns_iq2xs_popc(q1 >> 9);
        uint32_t s2 = ksigns_iq2xs_popc(q2 >> 9), s3 = ksigns_iq2xs_popc(q3 >> 9);
        int wl0 = apply_iq_signs_4x((uint32_t)g0, s0 & 0xFu), wl1 = apply_iq_signs_4x((uint32_t)(g0 >> 32), s0 >> 4);
        int wl2 = apply_iq_signs_4x((uint32_t)g1, s1 & 0xFu), wl3 = apply_iq_signs_4x((uint32_t)(g1 >> 32), s1 >> 4);
        int wh0 = apply_iq_signs_4x((uint32_t)g2, s2 & 0xFu), wh1 = apply_iq_signs_4x((uint32_t)(g2 >> 32), s2 >> 4);
        int wh2 = apply_iq_signs_4x((uint32_t)g3, s3 & 0xFu), wh3 = apply_iq_signs_4x((uint32_t)(g3 >> 32), s3 >> 4);
        #pragma unroll
        for (int t = 0; t < CUR_N; ++t) {
            int4 xlo = sm.q0[t][lane], xhi = sm.q1[t][lane];
            int sl = dp4a(wl0, xlo.x, 0); sl = dp4a(wl1, xlo.y, sl); sl = dp4a(wl2, xlo.z, sl); sl = dp4a(wl3, xlo.w, sl);
            int sh = dp4a(wh0, xhi.x, 0); sh = dp4a(wh1, xhi.y, sh); sh = dp4a(wh2, xhi.z, sh); sh = dp4a(wh3, xhi.w, sh);
            acc[t] += sm.ds0[t][lane].x * (db0 * (float)sl + db1 * (float)sh);
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ2_S) {
        const block_iq2_s& w = (reinterpret_cast<const block_iq2_s*>(w_base) + (size_t)row * nb_w)[b];
        float d    = half_u16_to_f32(ldg_moe_u16_u(&w.d));
        uint8_t sc = ldg_moe(&w.scales[ib]);
        float db0  = d * (0.5f + (float)(sc & 0xFu)) * 0.25f;
        float db1  = d * (0.5f + (float)(sc >>  4)) * 0.25f;
        uint32_t q4 = (uint32_t)ldg_moe_i32_u(w.qs + 4 * ib);
        uint32_t s4 = (uint32_t)ldg_moe_i32_u(w.qs + 32 + 4 * ib);
        uint32_t qh = ldg_moe(&w.qh[ib]);
        uint64_t g0 = s_grid64[((q4 >>  0) & 0xFFu) | ((qh << 8) & 0x300u)];
        uint64_t g1 = s_grid64[((q4 >>  8) & 0xFFu) | ((qh << 6) & 0x300u)];
        uint64_t g2 = s_grid64[((q4 >> 16) & 0xFFu) | ((qh << 4) & 0x300u)];
        uint64_t g3 = s_grid64[((q4 >> 24) & 0xFFu) | ((qh << 2) & 0x300u)];
        int wl0 = apply_iq_signs_4x((uint32_t)g0, (s4 >>  0) & 0xFu), wl1 = apply_iq_signs_4x((uint32_t)(g0 >> 32), (s4 >>  4) & 0xFu);
        int wl2 = apply_iq_signs_4x((uint32_t)g1, (s4 >>  8) & 0xFu), wl3 = apply_iq_signs_4x((uint32_t)(g1 >> 32), (s4 >> 12) & 0xFu);
        int wh0 = apply_iq_signs_4x((uint32_t)g2, (s4 >> 16) & 0xFu), wh1 = apply_iq_signs_4x((uint32_t)(g2 >> 32), (s4 >> 20) & 0xFu);
        int wh2 = apply_iq_signs_4x((uint32_t)g3, (s4 >> 24) & 0xFu), wh3 = apply_iq_signs_4x((uint32_t)(g3 >> 32), (s4 >> 28) & 0xFu);
        #pragma unroll
        for (int t = 0; t < CUR_N; ++t) {
            int4 xlo = sm.q0[t][lane], xhi = sm.q1[t][lane];
            int sl = dp4a(wl0, xlo.x, 0); sl = dp4a(wl1, xlo.y, sl); sl = dp4a(wl2, xlo.z, sl); sl = dp4a(wl3, xlo.w, sl);
            int sh = dp4a(wh0, xhi.x, 0); sh = dp4a(wh1, xhi.y, sh); sh = dp4a(wh2, xhi.z, sh); sh = dp4a(wh3, xhi.w, sh);
            acc[t] += sm.ds0[t][lane].x * (db0 * (float)sl + db1 * (float)sh);
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ3_XXS) {
        const block_iq3_xxs& w = (reinterpret_cast<const block_iq3_xxs*>(w_base) + (size_t)row * nb_w)[b];
        uint32_t aux32 = (uint32_t)ldg_moe_i32_u(w.qs + 64 + 4 * ib);
        float db = half_u16_to_f32(ldg_moe_u16_u(&w.d)) * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        uint32_t qlo = (uint32_t)ldg_moe_i32_u(w.qs + 8 * ib + 0);
        uint32_t qhi = (uint32_t)ldg_moe_i32_u(w.qs + 8 * ib + 4);
        uint32_t s0 = ksigns_iq2xs_popc((aux32 >>  0) & 127u), s1 = ksigns_iq2xs_popc((aux32 >>  7) & 127u);
        uint32_t s2 = ksigns_iq2xs_popc((aux32 >> 14) & 127u), s3 = ksigns_iq2xs_popc((aux32 >> 21) & 127u);
        int wl0 = apply_iq_signs_4x(s_grid32[(qlo >>  0) & 0xFFu], s0 & 0xFu);
        int wl1 = apply_iq_signs_4x(s_grid32[(qlo >>  8) & 0xFFu], s0 >> 4);
        int wl2 = apply_iq_signs_4x(s_grid32[(qlo >> 16) & 0xFFu], s1 & 0xFu);
        int wl3 = apply_iq_signs_4x(s_grid32[(qlo >> 24) & 0xFFu], s1 >> 4);
        int wh0 = apply_iq_signs_4x(s_grid32[(qhi >>  0) & 0xFFu], s2 & 0xFu);
        int wh1 = apply_iq_signs_4x(s_grid32[(qhi >>  8) & 0xFFu], s2 >> 4);
        int wh2 = apply_iq_signs_4x(s_grid32[(qhi >> 16) & 0xFFu], s3 & 0xFu);
        int wh3 = apply_iq_signs_4x(s_grid32[(qhi >> 24) & 0xFFu], s3 >> 4);
        #pragma unroll
        for (int t = 0; t < CUR_N; ++t) {
            int4 xlo = sm.q0[t][lane], xhi = sm.q1[t][lane];
            int s = dp4a(wl0, xlo.x, 0); s = dp4a(wl1, xlo.y, s); s = dp4a(wl2, xlo.z, s); s = dp4a(wl3, xlo.w, s);
            s     = dp4a(wh0, xhi.x, s); s = dp4a(wh1, xhi.y, s); s = dp4a(wh2, xhi.z, s); s = dp4a(wh3, xhi.w, s);
            acc[t] += db * sm.ds0[t][lane].x * (float)s;
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ3_S) {
        const block_iq3_s& w = (reinterpret_cast<const block_iq3_s*>(w_base) + (size_t)row * nb_w)[b];
        uint8_t sc4 = (ib & 1) ? (ldg_moe(&w.scales[ib >> 1]) >> 4) : (ldg_moe(&w.scales[ib >> 1]) & 0xFu);
        float db = half_u16_to_f32(ldg_moe_u16_u(&w.d)) * (float)(1 + 2 * sc4);
        uint32_t qlo = (uint32_t)ldg_moe_i32_u(w.qs + 8 * ib + 0);
        uint32_t qhi = (uint32_t)ldg_moe_i32_u(w.qs + 8 * ib + 4);
        uint32_t s4  = (uint32_t)ldg_moe_i32_u(w.signs + 4 * ib);
        uint32_t qh  = ldg_moe(&w.qh[ib]);
        int wl0 = apply_iq_signs_4x(s_grid32[((qlo >>  0) & 0xFFu) | ((qh << 8) & 256u)], (s4 >>  0) & 0xFu);
        int wl1 = apply_iq_signs_4x(s_grid32[((qlo >>  8) & 0xFFu) | ((qh << 7) & 256u)], (s4 >>  4) & 0xFu);
        int wl2 = apply_iq_signs_4x(s_grid32[((qlo >> 16) & 0xFFu) | ((qh << 6) & 256u)], (s4 >>  8) & 0xFu);
        int wl3 = apply_iq_signs_4x(s_grid32[((qlo >> 24) & 0xFFu) | ((qh << 5) & 256u)], (s4 >> 12) & 0xFu);
        int wh0 = apply_iq_signs_4x(s_grid32[((qhi >>  0) & 0xFFu) | ((qh << 4) & 256u)], (s4 >> 16) & 0xFu);
        int wh1 = apply_iq_signs_4x(s_grid32[((qhi >>  8) & 0xFFu) | ((qh << 3) & 256u)], (s4 >> 20) & 0xFu);
        int wh2 = apply_iq_signs_4x(s_grid32[((qhi >> 16) & 0xFFu) | ((qh << 2) & 256u)], (s4 >> 24) & 0xFu);
        int wh3 = apply_iq_signs_4x(s_grid32[((qhi >> 24) & 0xFFu) | ((qh << 1) & 256u)], (s4 >> 28) & 0xFu);
        #pragma unroll
        for (int t = 0; t < CUR_N; ++t) {
            int4 xlo = sm.q0[t][lane], xhi = sm.q1[t][lane];
            int s = dp4a(wl0, xlo.x, 0); s = dp4a(wl1, xlo.y, s); s = dp4a(wl2, xlo.z, s); s = dp4a(wl3, xlo.w, s);
            s     = dp4a(wh0, xhi.x, s); s = dp4a(wh1, xhi.y, s); s = dp4a(wh2, xhi.z, s); s = dp4a(wh3, xhi.w, s);
            acc[t] += db * sm.ds0[t][lane].x * (float)s;
        }
    }
}

// 2-Stage Parallel float4 Greedy Argmax (64 CTAs x 256T -> 1 CTA x 64T, ~7 us vs 133 us!)
__global__ void argmax_f32_stage1_kernel(const float* __restrict__ logits,
                                         float* __restrict__ part_v,
                                         int32_t* __restrict__ part_i,
                                         int V, int n_blocks) {
    int m   = blockIdx.y;
    int bx  = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int v4  = V >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(logits + (size_t)m * V);

    float bv = -FLT_MAX;
    int   bi = 0;
    int stride = n_blocks * 256;
    for (int i = bx * 256 + tid; i < v4; i += stride) {
        float4 f = __ldg(row4 + i);
        int base = i << 2;
        if (f.x > bv || (f.x == bv && base + 0 < bi)) { bv = f.x; bi = base + 0; }
        if (f.y > bv || (f.y == bv && base + 1 < bi)) { bv = f.y; bi = base + 1; }
        if (f.z > bv || (f.z == bv && base + 2 < bi)) { bv = f.z; bi = base + 2; }
        if (f.w > bv || (f.w == bv && base + 3 < bi)) { bv = f.w; bi = base + 3; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int   si[8];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 8) ? sv[lane] : -FLT_MAX;
        bi = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            part_v[m * n_blocks + bx] = bv;
            part_i[m * n_blocks + bx] = bi;
        }
    }
}

__global__ void argmax_f32_stage2_kernel(const float* __restrict__ part_v,
                                         const int32_t* __restrict__ part_i,
                                         int32_t* __restrict__ out_ids,
                                         int n_blocks) {
    int m = blockIdx.x;
    int tid = threadIdx.x; // 0..63
    int lane = tid & 31;
    int warp = tid >> 5;
    float bv = (tid < n_blocks) ? part_v[m * n_blocks + tid] : -FLT_MAX;
    int   bi = (tid < n_blocks) ? part_i[m * n_blocks + tid] : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[2];
    __shared__ int   si[2];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        if (sv[1] > sv[0] || (sv[1] == sv[0] && si[1] < si[0])) out_ids[m] = si[1];
        else out_ids[m] = si[0];
    }
}

// Greedy argmax fallback per row (1 block = 256 threads per token)
__global__ void argmax_f32_kernel(const float* __restrict__ logits,
                                  int32_t* __restrict__ out_ids,
                                  int M, int V) {
    int m = blockIdx.x;
    if (m >= M) return;
    const float* row = logits + (size_t)m * V;

    float best_v = -FLT_MAX;
    int best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float sv[256];
    __shared__ int   si[256];
    sv[threadIdx.x] = best_v;
    si[threadIdx.x] = best_i;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (sv[threadIdx.x + s] > sv[threadIdx.x]) {
                sv[threadIdx.x] = sv[threadIdx.x + s];
                si[threadIdx.x] = si[threadIdx.x + s];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out_ids[m] = si[0];
}

// =========================================================================
// 9. Pure-VRAM RTX 5090 (sm_120, 170-SM) Fused & 170-SM Kernels
// =========================================================================

__device__ __forceinline__ float decode_iq4nl_1x(uint32_t nib) {
    // Branchless register-only IQ4_NL lookup via 32-bit constants + byte_perm (0 memory accesses!)
    const uint32_t LO0 = 0xbfad9881u;
    const uint32_t LO1 = 0xf6eaddcfu;
    const uint32_t HI0 = 0x26190d01u;
    const uint32_t HI1 = 0x71594535u;
    uint32_t sel = nib & 7u;
    uint32_t b = (nib < 8u) ? __byte_perm(LO0, LO1, sel) : __byte_perm(HI0, HI1, sel);
    return (float)(int8_t)(b & 0xFFu);
}

// Decode element `d = blk32 * 32 + lane` of row `row_id` from a GPU-resident quantized embedding table
__device__ __forceinline__ float dequant_embd_elem(GGMLType type, const uint8_t* __restrict__ table,
                                                   int64_t row_id, int D, int blk32, int lane) {
    if (type == GGML_TYPE_IQ4_NL) {
        int nb = D >> 5;
        const block_iq4_nl& blk = reinterpret_cast<const block_iq4_nl*>(table)[(size_t)row_id * nb + blk32];
        float d = half_u16_to_f32(__ldg(&blk.d));
        uint8_t q = __ldg(&blk.qs[lane & 15]);
        uint32_t nib = (lane < 16) ? (q & 0xFu) : (q >> 4);
        return d * decode_iq4nl_1x(nib);
    } else if (type == GGML_TYPE_Q5_K) {
        int nb = D >> 8;
        int b  = blk32 >> 3;
        int is = blk32 & 7;
        int pair = is >> 1;
        int sub  = is & 1;
        const block_q5_K& w = reinterpret_cast<const block_q5_K*>(table)[(size_t)row_id * nb + b];
        uint8_t sc, mn;
        get_scale_min_k4(is, w.scales, sc, mn);
        uint8_t ql = __ldg(&w.qs[pair * 32 + lane]);
        uint8_t qh = __ldg(&w.qh[lane]);
        int nib = sub ? (ql >> 4) : (ql & 0xF);
        int hb  = ((qh >> is) & 1) << 4;
        return half_u16_to_f32(__ldg(&w.d)) * (float)sc * (float)(nib + hb)
             - half_u16_to_f32(__ldg(&w.dmin)) * (float)mn;
    } else if (type == GGML_TYPE_Q4_K) {
        int nb = D >> 8;
        int b  = blk32 >> 3;
        int is = blk32 & 7;
        int pair = is >> 1;
        int sub  = is & 1;
        const block_q4_K& w = reinterpret_cast<const block_q4_K*>(table)[(size_t)row_id * nb + b];
        uint8_t sc, mn;
        get_scale_min_k4(is, w.scales, sc, mn);
        uint8_t ql = __ldg(&w.qs[pair * 32 + lane]);
        int nib = sub ? (ql >> 4) : (ql & 0xF);
        return half_u16_to_f32(__ldg(&w.d)) * (float)sc * (float)nib
             - half_u16_to_f32(__ldg(&w.dmin)) * (float)mn;
    } else if (type == GGML_TYPE_Q6_K) {
        int nb = D >> 8;
        int b  = blk32 >> 3;
        int is = blk32 & 7;
        int half_i = is >> 2;
        int q_i    = is & 3;
        int sub16  = lane >> 4;
        const block_q6_K& w = reinterpret_cast<const block_q6_K*>(table)[(size_t)row_id * nb + b];
        uint8_t ql = __ldg(&w.ql[half_i * 64 + ((q_i & 1) ? 32 : 0) + lane]);
        uint8_t qh = __ldg(&w.qh[half_i * 32 + lane]);
        int8_t  sc = __ldg(&w.scales[half_i * 8 + q_i * 2 + sub16]);
        int q = (((ql >> ((q_i >= 2) ? 4 : 0)) & 0xF) | (((qh >> (q_i * 2)) & 3) << 4)) - 32;
        return half_u16_to_f32(load_u16_u(&w.d)) * (float)sc * (float)q;
    } else if (type == GGML_TYPE_Q8_0) {
        int nb = D >> 5;
        const block_q8_0& w = reinterpret_cast<const block_q8_0*>(table)[(size_t)row_id * nb + blk32];
        return half_u16_to_f32(load_u16_u(&w.d)) * (float)__ldg(&w.qs[lane]);
    } else if (type == GGML_TYPE_F16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(table) + (size_t)row_id * D;
        return half_u16_to_f32(__ldg(p + blk32 * 32 + lane));
    } else if (type == GGML_TYPE_BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(table) + (size_t)row_id * D;
        return bf16_u16_to_f32(__ldg(p + blk32 * 32 + lane));
    } else {
        const float* p = reinterpret_cast<const float*>(table) + (size_t)row_id * D;
        return __ldg(p + blk32 * 32 + lane);
    }
}

__global__ void tok_embd_hc_broadcast_kernel(GGMLType type,
                                             const uint8_t* __restrict__ table,
                                             const int32_t* __restrict__ d_tok_ids,
                                             int32_t* __restrict__ d_tok_history,
                                             const int32_t* __restrict__ d_pos_start,
                                             float* __restrict__ d_res_hc,
                                             float* __restrict__ d_embd_out,
                                             int M, int hc, int D, int vocab_size) {
    int blk32 = blockIdx.x; // 0 .. D/32 - 1
    int m     = blockIdx.y; // 0 .. M - 1
    int lane  = threadIdx.x;
    if (m >= M) return;

    int32_t raw_tid = d_tok_ids[m];
    if (d_tok_history && blk32 == 0 && lane == 0) {
        d_tok_history[*d_pos_start + m] = raw_tid;
    }
    int32_t tid = max(0, min(raw_tid, vocab_size - 1));
    float val = dequant_embd_elem(type, table, tid, D, blk32, lane);
    int d = blk32 * 32 + lane;
    if (d_embd_out) d_embd_out[(size_t)m * D + d] = val;
    if (d_res_hc) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < hc) d_res_hc[((size_t)m * hc + c) * D + d] = val;
        }
    }
}

__global__ void ple_engram_lookup_gpu_kernel(const uint8_t* __restrict__ d_ple_table,
                                             const int32_t* __restrict__ d_tok_history,
                                             const int32_t* __restrict__ d_pos_start,
                                             const uint64_t* __restrict__ d_multipliers,
                                             const uint32_t* __restrict__ d_head_offsets,
                                             const uint32_t* __restrict__ d_head_vocab_sz,
                                             float* __restrict__ d_ple_out,
                                             int M, int ngram_size, int per_gram,
                                             int n_heads, int head_dim, int eos_id) {
    int h_i  = blockIdx.x; // 0 .. 15
    int m    = blockIdx.y; // 0 .. M - 1
    int lane = threadIdx.x; // 0 .. 31
    if (m >= M || h_i >= n_heads) return;

    int pos = (*d_pos_start) + m;
    int64_t ctx[4];
    ctx[0] = (int64_t)d_tok_history[pos];
    bool cut = false;
    for (int s = 1; s < ngram_size; ++s) {
        int p = pos - s;
        int32_t t = (cut || p < 0) ? -1 : d_tok_history[p];
        cut = cut || (t < 0) || (t == eos_id);
        ctx[s] = cut ? (int64_t)eos_id : (int64_t)t;
    }

    int n = 2 + (h_i / per_gram); // 2 for heads 0..7, 3 for heads 8..15
    uint64_t mixed = (uint64_t)ctx[0] * d_multipliers[0];
    for (int j = 1; j < n; ++j) {
        mixed ^= (uint64_t)ctx[j] * d_multipliers[j];
    }
    uint64_t row_idx = (mixed % (uint64_t)d_head_vocab_sz[h_i]) + (uint64_t)d_head_offsets[h_i];

    // IQ4_NL row of head_dim=128 = 4 blocks x 18 bytes = 72 bytes
    int nb = head_dim >> 5;
    const block_iq4_nl* row_ptr = reinterpret_cast<const block_iq4_nl*>(d_ple_table) + row_idx * (uint64_t)nb;
    float* dst = d_ple_out + ((size_t)m * n_heads + h_i) * head_dim;

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        if (b < nb) {
            const block_iq4_nl& blk = row_ptr[b];
            float d = half_u16_to_f32(__ldg(&blk.d));
            uint8_t q = __ldg(&blk.qs[lane & 15]);
            uint32_t nib = (lane < 16) ? (q & 0xFu) : (q >> 4);
            dst[b * 32 + lane] = d * decode_iq4nl_1x(nib);
        }
    }
}

// -------------------------------------------------------------------------
// 170-SM 4-Row/CTA Quantized Linear Kernel (N=2048 -> 512 CTAs = 3.01 waves on 170 SMs!)
// Eliminates the 1.51-wave 50%-idle tail of 8-row/CTA on RTX 5090!
// -------------------------------------------------------------------------
template <GGMLType WTYPE, int TILE_M, bool EXACT_M>
__global__ void __launch_bounds__(128, 4) matmul_q8_4row_kernel(const uint8_t* __restrict__ W,
                                                                const block_q8_1* __restrict__ X,
                                                                float* __restrict__ Y,
                                                                int M, int N, int K) {
    int row = blockIdx.x * 4 + threadIdx.y;
    bool row_valid = (row < N);
    int m_base = blockIdx.y * TILE_M;
    int lane = threadIdx.x;
    int tid  = threadIdx.y * 32 + lane;
    int n_toks = EXACT_M ? TILE_M : min(TILE_M, M - m_base);
    int32_t tok_idx[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) tok_idx[t] = m_base + t;

    int nb_x = K >> 5;
    int nb_w = K >> 8;
    float acc[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    if constexpr (WTYPE == GGML_TYPE_Q8_0) {
        __shared__ SmemBCF_Q8<TILE_M> sm_q8;
        const block_q8_0* w_row = reinterpret_cast<const block_q8_0*>(W) + (size_t)row * nb_x;
        coop16_q8_0_smem<TILE_M, EXACT_M>(w_row, nb_x, X, tok_idx, sm_q8, n_toks, lane, tid, 128, row_valid, acc);
    } else if constexpr (WTYPE == GGML_TYPE_Q6_K) {
        if (nb_w >= 4) {
            __shared__ SmemBCF<TILE_M> sm;
            const block_q6_K* w_row = reinterpret_cast<const block_q6_K*>(W) + (size_t)row * nb_w;
            coop4_q6_K_smem<TILE_M, EXACT_M>(w_row, nb_w, X, tok_idx, sm, n_toks, nb_x, lane, tid, 128, row_valid, acc);
        } else if (row_valid) {
            const block_q6_K* w_row = reinterpret_cast<const block_q6_K*>(W) + (size_t)row * nb_w;
            for (int b = 0; b < nb_w; ++b) coop_q6_K_block_multi<TILE_M>(w_row[b], X, tok_idx, n_toks, nb_x, b, lane, acc);
        }
    } else if constexpr (WTYPE == GGML_TYPE_Q5_K) {
        if (nb_w >= 4) {
            __shared__ SmemBCF<TILE_M> sm;
            const block_q5_K* w_row = reinterpret_cast<const block_q5_K*>(W) + (size_t)row * nb_w;
            coop4_q5_K_smem<TILE_M, EXACT_M>(w_row, nb_w, X, tok_idx, sm, n_toks, nb_x, lane, tid, 128, row_valid, acc);
        } else if (row_valid) {
            const block_q5_K* w_row = reinterpret_cast<const block_q5_K*>(W) + (size_t)row * nb_w;
            for (int b = 0; b < nb_w; ++b) coop_q5_K_block_multi<TILE_M>(w_row[b], X, tok_idx, n_toks, nb_x, b, lane, acc);
        }
    } else if constexpr (WTYPE == GGML_TYPE_Q4_K) {
        if (nb_w >= 4) {
            __shared__ SmemBCF<TILE_M> sm;
            const block_q4_K* w_row = reinterpret_cast<const block_q4_K*>(W) + (size_t)row * nb_w;
            coop4_q4_K_smem<TILE_M, EXACT_M>(w_row, nb_w, X, tok_idx, sm, n_toks, nb_x, lane, tid, 128, row_valid, acc);
        } else if (row_valid) {
            const block_q4_K* w_row = reinterpret_cast<const block_q4_K*>(W) + (size_t)row * nb_w;
            for (int b = 0; b < nb_w; ++b) coop_q4_K_block_multi<TILE_M>(w_row[b], X, tok_idx, n_toks, nb_x, b, lane, acc);
        }
    }

    if (!row_valid) return;
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (EXACT_M || t < n_toks) {
            float res = warp_reduce_sum(acc[t]);
            if (lane == 0) Y[(size_t)(m_base + t) * N + row] = res;
        }
    }
}

// -------------------------------------------------------------------------
// Fused HC Down + Scale + SiLU + Inject (8 warps/CTA = 256T -> 2 iterations for K=8192!)
// Paired with hc_up_from_f32 -> DELETES all 81 hc_split_scale_silu_q8 launches/step!
// -------------------------------------------------------------------------
template <int TILE_M, bool EXACT_M>
__global__ void __launch_bounds__(256, 2) hc_down_silu_inject_q8_0_kernel(
        const block_q8_0* __restrict__ W,
        const block_q8_1* __restrict__ X,
        float* __restrict__ lo_f32,
        float* __restrict__ inject_out,
        int M, int N, int K, int lr, int hc, float scale) {
    int row = blockIdx.x;
    if (row >= N) return;
    int m_base = blockIdx.y * TILE_M;
    int lane   = threadIdx.x; // 0..31
    int ks     = threadIdx.y; // 0..7 (8 K-split warps!)
    int n_toks = EXACT_M ? TILE_M : min(TILE_M, M - m_base);
    int nb_x   = K >> 5;      // 256 for K=8192
    int b_off  = lane >> 1;   // 0..15
    int half16 = lane & 1;

    const block_q8_0* w_row = W + (size_t)row * nb_x;
    float acc[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    for (int b0 = ks * 16; b0 < nb_x; b0 += 128) {
        int bi = b0 + b_off;
        if (bi < nb_x) {
            float wd;
            int4  wq;
            load_q8_0_half16(w_row[bi], half16, wd, wq);
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (EXACT_M || t < n_toks) {
                    const block_q8_1& xb = X[(size_t)(m_base + t) * nb_x + bi];
                    const int2* xp = reinterpret_cast<const int2*>(xb.qs + half16 * 16);
                    int2 x01 = __ldg(xp + 0);
                    int2 x23 = __ldg(xp + 1);
                    int s = dp4a(wq.x, x01.x, 0);
                    s     = dp4a(wq.y, x01.y, s);
                    s     = dp4a(wq.z, x23.x, s);
                    s     = dp4a(wq.w, x23.y, s);
                    acc[t] += wd * __ldg(&xb.d) * (float)s;
                }
            }
        }
    }

    __shared__ float s_red[8][TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (EXACT_M || t < n_toks) {
            float v = warp_reduce_sum(acc[t]);
            if (lane == 0) s_red[ks][t] = v;
        }
    }
    __syncthreads();

    if (ks == 0 && lane < n_toks) {
        float sum = (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane])
                  + (s_red[4][lane] + s_red[5][lane]) + (s_red[6][lane] + s_red[7][lane]);
        float v = sum * scale;
        if (row < lr) {
            lo_f32[(size_t)(m_base + lane) * lr + row] = v / (1.0f + expf(-v));
        } else if (inject_out && (row - lr) < hc) {
            inject_out[(size_t)(m_base + lane) * hc + (row - lr)] = v;
        }
    }
}

// -------------------------------------------------------------------------
// Inline-Quantizing 170-SM HC Up (Q6_K & Q8_0, K=256, 16 rows/CTA -> 512 CTAs = 3.01 waves!)
// Reads lo_f32 [M, 256] straight from L2 cache, quantizes to Q8_1 inside SMEM!
// -------------------------------------------------------------------------
template <int TILE_M, bool EXACT_M>
__global__ void __launch_bounds__(128, 4) hc_up_from_f32_q6_K_kernel(
        const block_q6_K* __restrict__ W,
        const float* __restrict__ lo_f32,
        float* __restrict__ Y,
        int M, int N) {
    // 4 warps/CTA x 4 rows/warp = 16 rows/CTA -> 8192/16 = 512 CTAs (3.01 waves on 170 SMs!)
    int warp    = threadIdx.y; // 0..3
    int lane    = threadIdx.x; // 0..31
    int sub_row = lane >> 3;   // 0..3
    int sl      = lane & 7;    // 0..7
    int row     = blockIdx.x * 16 + warp * 4 + sub_row;
    bool row_valid = (row < N);
    int m_base  = blockIdx.y * TILE_M;
    int n_toks  = EXACT_M ? TILE_M : min(TILE_M, M - m_base);

    __shared__ int8_t sm_qs[TILE_M][8][32];
    __shared__ float  sm_d[TILE_M][8];

    // Cooperatively quantize all (n_toks * 8) 32-float blocks directly into SMEM!
    int tot_blks = n_toks * 8;
    for (int bid = warp; bid < tot_blks; bid += 4) {
        int t  = bid >> 3;
        int ib = bid & 7;
        float v = __ldg(lo_f32 + (size_t)(m_base + t) * 256 + ib * 32 + lane);
        float amax  = warp_reduce_max_abs(v);
        float d     = amax / 127.0f;
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q       = max(-127, min(127, __float2int_rn(v * inv_d)));
        sm_qs[t][ib][lane] = (int8_t)q;
        if (lane == 0) sm_d[t][ib] = d;
    }
    __syncthreads();

    int half_i = sl >> 2;
    int p1     = (sl >> 1) & 1;
    int half16 = sl & 1;
    int ib0    = half_i * 4 + p1;
    int ib1    = ib0 + 2;
    int boff   = half16 * 16;
    int sh0    = p1 * 2;
    int sh1    = (p1 + 2) * 2;

    auto sign6 = [](uint32_t q) -> int {
        uint32_t m = (~q) & 0x20202020u;
        return (int)((q & 0x1F1F1F1Fu) | (m | (m << 1) | (m << 2)));
    };

    float acc[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    if (row_valid) {
        const block_q6_K& w = W[row]; // nb_w == 1 for K == 256
        float d_blk = half_u16_to_f32(__ldg(&w.d));
        const uint16_t* ql16 = reinterpret_cast<const uint16_t*>(w.ql + half_i * 64 + p1 * 32 + boff);
        const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(w.qh + half_i * 32 + boff);
        uint32_t ql[4], qh[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            ql[i] = (uint32_t)__ldg(&ql16[2 * i]) | ((uint32_t)__ldg(&ql16[2 * i + 1]) << 16);
            qh[i] = (uint32_t)__ldg(&qh16[2 * i]) | ((uint32_t)__ldg(&qh16[2 * i + 1]) << 16);
        }
        {
            float d0 = d_blk * (float)__ldg(&w.scales[ib0 * 2 + half16]);
            int w0 = sign6((ql[0] & 0x0F0F0F0Fu) | (((qh[0] >> sh0) & 0x03030303u) << 4));
            int w1 = sign6((ql[1] & 0x0F0F0F0Fu) | (((qh[1] >> sh0) & 0x03030303u) << 4));
            int w2 = sign6((ql[2] & 0x0F0F0F0Fu) | (((qh[2] >> sh0) & 0x03030303u) << 4));
            int w3 = sign6((ql[3] & 0x0F0F0F0Fu) | (((qh[3] >> sh0) & 0x03030303u) << 4));
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (EXACT_M || t < n_toks) {
                    const int* xp = reinterpret_cast<const int*>(sm_qs[t][ib0] + boff);
                    int s = dp4a(w0, xp[0], 0);
                    s     = dp4a(w1, xp[1], s);
                    s     = dp4a(w2, xp[2], s);
                    s     = dp4a(w3, xp[3], s);
                    acc[t] += d0 * sm_d[t][ib0] * (float)s;
                }
            }
        }
        {
            float d1 = d_blk * (float)__ldg(&w.scales[ib1 * 2 + half16]);
            int w0 = sign6(((ql[0] >> 4) & 0x0F0F0F0Fu) | (((qh[0] >> sh1) & 0x03030303u) << 4));
            int w1 = sign6(((ql[1] >> 4) & 0x0F0F0F0Fu) | (((qh[1] >> sh1) & 0x03030303u) << 4));
            int w2 = sign6(((ql[2] >> 4) & 0x0F0F0F0Fu) | (((qh[2] >> sh1) & 0x03030303u) << 4));
            int w3 = sign6(((ql[3] >> 4) & 0x0F0F0F0Fu) | (((qh[3] >> sh1) & 0x03030303u) << 4));
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                if (EXACT_M || t < n_toks) {
                    const int* xp = reinterpret_cast<const int*>(sm_qs[t][ib1] + boff);
                    int s = dp4a(w0, xp[0], 0);
                    s     = dp4a(w1, xp[1], s);
                    s     = dp4a(w2, xp[2], s);
                    s     = dp4a(w3, xp[3], s);
                    acc[t] += d1 * sm_d[t][ib1] * (float)s;
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (EXACT_M || t < n_toks) {
            float v = acc[t];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            if (row_valid && sl == 0) Y[(size_t)(m_base + t) * N + row] = v;
        }
    }
}

template <int TILE_M, bool EXACT_M>
__global__ void __launch_bounds__(128, 4) hc_up_from_f32_q8_0_kernel(
        const block_q8_0* __restrict__ W,
        const float* __restrict__ lo_f32,
        float* __restrict__ Y,
        int M, int N) {
    // 4 warps/CTA x 2 rows/warp (16 lanes/row, 8 blocks x 2 halves = 16 lanes!) = 8 rows/CTA -> 1024 CTAs!
    int warp    = threadIdx.y; // 0..3
    int lane    = threadIdx.x; // 0..31
    int sub_row = lane >> 4;   // 0..1
    int sl      = lane & 15;   // 0..15 (8 blocks x 2 halves)
    int row     = blockIdx.x * 8 + warp * 2 + sub_row;
    bool row_valid = (row < N);
    int m_base  = blockIdx.y * TILE_M;
    int n_toks  = EXACT_M ? TILE_M : min(TILE_M, M - m_base);

    __shared__ int8_t sm_qs[TILE_M][8][32];
    __shared__ float  sm_d[TILE_M][8];

    int tot_blks = n_toks * 8;
    for (int bid = warp; bid < tot_blks; bid += 4) {
        int t  = bid >> 3;
        int ib = bid & 7;
        float v = __ldg(lo_f32 + (size_t)(m_base + t) * 256 + ib * 32 + lane);
        float amax  = warp_reduce_max_abs(v);
        float d     = amax / 127.0f;
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q       = max(-127, min(127, __float2int_rn(v * inv_d)));
        sm_qs[t][ib][lane] = (int8_t)q;
        if (lane == 0) sm_d[t][ib] = d;
    }
    __syncthreads();

    int bi     = sl >> 1; // 0..7
    int half16 = sl & 1;  // 0..1
    float acc[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    if (row_valid) {
        const block_q8_0* w_row = W + (size_t)row * 8;
        float wd;
        int4 wq;
        load_q8_0_half16(w_row[bi], half16, wd, wq);
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            if (EXACT_M || t < n_toks) {
                const int* xp = reinterpret_cast<const int*>(sm_qs[t][bi] + half16 * 16);
                int s = dp4a(wq.x, xp[0], 0);
                s     = dp4a(wq.y, xp[1], s);
                s     = dp4a(wq.z, xp[2], s);
                s     = dp4a(wq.w, xp[3], s);
                acc[t] += wd * sm_d[t][bi] * (float)s;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (EXACT_M || t < n_toks) {
            float v = acc[t];
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            if (row_valid && sl == 0) Y[(size_t)(m_base + t) * N + row] = v;
        }
    }
}

// -------------------------------------------------------------------------
// Fused Gated DeltaNet: conv1d(K=4) + SiLU + L2-norm Q/K + beta/gate + ALL 6 Replay Traces!
// Collapses 8 serial graph nodes into 1 single kernel (deletes 210 nodes/step in DFlash2!)
// -------------------------------------------------------------------------
__global__ void gdn_conv1d_prep_qk_bg_kernel(const float* __restrict__ qkvz,
                                             const float* __restrict__ ba,
                                             const float* __restrict__ conv_w,
                                             const float* __restrict__ ssm_dt,
                                             const float* __restrict__ ssm_a,
                                             float* __restrict__ conv_state,
                                             float* __restrict__ q_norm,
                                             float* __restrict__ k_norm,
                                             float* __restrict__ v_out,
                                             float* __restrict__ beta_out,
                                             float* __restrict__ gate_out,
                                             float* __restrict__ trace_qkv_pre,
                                             float* __restrict__ trace_q,
                                             float* __restrict__ trace_k,
                                             float* __restrict__ trace_v,
                                             float* __restrict__ trace_g,
                                             float* __restrict__ trace_b,
                                             int M, float eps) {
    int head = blockIdx.x;  // 0..15 = Q, 16..31 = K, 32..63 = V (64 heads x 128 = 8192)
    int lane = threadIdx.x; // 0..31 (4 contiguous channels per lane -> float4 coalesced!)
    int c_base = head * 128 + lane * 4;

    float4 w0 = *reinterpret_cast<const float4*>(conv_w + (size_t)(c_base + 0) * 4);
    float4 w1 = *reinterpret_cast<const float4*>(conv_w + (size_t)(c_base + 1) * 4);
    float4 w2 = *reinterpret_cast<const float4*>(conv_w + (size_t)(c_base + 2) * 4);
    float4 w3 = *reinterpret_cast<const float4*>(conv_w + (size_t)(c_base + 3) * 4);

    float4 h0 = *reinterpret_cast<const float4*>(conv_state + (size_t)0 * 8192 + c_base);
    float4 h1 = *reinterpret_cast<const float4*>(conv_state + (size_t)1 * 8192 + c_base);
    float4 h2 = *reinterpret_cast<const float4*>(conv_state + (size_t)2 * 8192 + c_base);

    for (int m = 0; m < M; ++m) {
        float4 xv = *reinterpret_cast<const float4*>(qkvz + (size_t)m * 12288 + c_base);
        if (trace_qkv_pre) {
            *reinterpret_cast<float4*>(trace_qkv_pre + (size_t)m * 8192 + c_base) = xv;
        }

        float a0 = w0.x * h0.x + w0.y * h1.x + w0.z * h2.x + w0.w * xv.x;
        float a1 = w1.x * h0.y + w1.y * h1.y + w1.z * h2.y + w1.w * xv.y;
        float a2 = w2.x * h0.z + w2.y * h1.z + w2.z * h2.z + w2.w * xv.z;
        float a3 = w3.x * h0.w + w3.y * h1.w + w3.z * h2.w + w3.w * xv.w;

        float y0 = a0 / (1.0f + expf(-a0));
        float y1 = a1 / (1.0f + expf(-a1));
        float y2 = a2 / (1.0f + expf(-a2));
        float y3 = a3 / (1.0f + expf(-a3));

        h0 = h1;
        h1 = h2;
        h2 = xv;

        if (head < 32) {
            // Q (0..15) or K (16..31): L2-norm directly in registers -> zero conv_out Q/K traffic!
            float sum2 = warp_reduce_sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3);
            float inv  = rsqrtf(sum2 + eps);
            float4 yn  = make_float4(y0 * inv, y1 * inv, y2 * inv, y3 * inv);
            int qk_off = (head & 15) * 128 + lane * 4;
            if (head < 16) {
                *reinterpret_cast<float4*>(q_norm + (size_t)m * 2048 + qk_off) = yn;
                if (trace_q) *reinterpret_cast<float4*>(trace_q + (size_t)m * 2048 + qk_off) = yn;
            } else {
                *reinterpret_cast<float4*>(k_norm + (size_t)m * 2048 + qk_off) = yn;
                if (trace_k) *reinterpret_cast<float4*>(trace_k + (size_t)m * 2048 + qk_off) = yn;
            }
        } else {
            // V (32..63 -> vh 0..31) + beta/gate!
            int vh = head - 32;
            float4 yv = make_float4(y0, y1, y2, y3);
            int v_off = vh * 128 + lane * 4;
            *reinterpret_cast<float4*>(v_out + (size_t)m * 4096 + v_off) = yv;
            if (trace_v) *reinterpret_cast<float4*>(trace_v + (size_t)m * 4096 + v_off) = yv;

            if (lane == 0) {
                float b_raw = ba[(size_t)m * 64 + vh];
                float a_raw = ba[(size_t)m * 64 + 32 + vh] + ssm_dt[vh];
                float bv    = 1.0f / (1.0f + expf(-b_raw));
                float sp    = (a_raw > 20.0f) ? a_raw : log1pf(expf(a_raw));
                float gv    = sp * ssm_a[vh];
                beta_out[(size_t)m * 32 + vh] = bv;
                gate_out[(size_t)m * 32 + vh] = gv;
                if (trace_b) trace_b[(size_t)m * 32 + vh] = bv;
                if (trace_g) trace_g[(size_t)m * 32 + vh] = gv;
            }
        }
    }

    *reinterpret_cast<float4*>(conv_state + (size_t)0 * 8192 + c_base) = h0;
    *reinterpret_cast<float4*>(conv_state + (size_t)1 * 8192 + c_base) = h1;
    *reinterpret_cast<float4*>(conv_state + (size_t)2 * 8192 + c_base) = h2;
}

__global__ void gdn_recurrent_v_kernel(const float* __restrict__ q_norm,
                                       const float* __restrict__ k_norm,
                                       const float* __restrict__ v_in, // contiguous [M, 4096]
                                       const float* __restrict__ gate_log,
                                       const float* __restrict__ beta,
                                       float* __restrict__ state,
                                       float* __restrict__ attn_out,
                                       int M) {
    int h    = blockIdx.x;                             // 0..31
    int col  = blockIdx.y * blockDim.y + threadIdx.y;  // 0..127
    int lane = threadIdx.x;                            // 0..31
    if (col >= 128) return;

    int kh = h & 15;
    float* s_col = state + ((size_t)h * 128 + col) * 128;

    // 128-bit LDG.128 / STG.128 coalesced state load/store (4 contiguous floats per lane -> 4x fewer LSU ops!)
    float4 sv = *reinterpret_cast<const float4*>(s_col + lane * 4);
    const float scale = 0.08838834764831845f;

    for (int m = 0; m < M; ++m) {
        const float4 qt = *reinterpret_cast<const float4*>(q_norm + (size_t)m * 2048 + kh * 128 + lane * 4);
        const float4 kt = *reinterpret_cast<const float4*>(k_norm + (size_t)m * 2048 + kh * 128 + lane * 4);
        float vt = v_in[(size_t)m * 4096 + h * 128 + col];
        float gv = expf(gate_log[(size_t)m * 32 + h]);
        float bv = beta[(size_t)m * 32 + h];

        float kv = warp_reduce_sum(sv.x * kt.x + sv.y * kt.y + sv.z * kt.z + sv.w * kt.w);
        float delta = (vt - gv * kv) * bv;

        sv.x = gv * sv.x + kt.x * delta;
        sv.y = gv * sv.y + kt.y * delta;
        sv.z = gv * sv.z + kt.z * delta;
        sv.w = gv * sv.w + kt.w * delta;

        float out_v = warp_reduce_sum(sv.x * qt.x + sv.y * qt.y + sv.z * qt.z + sv.w * qt.w);
        if (lane == 0) {
            attn_out[(size_t)m * 4096 + h * 128 + col] = out_v * scale;
        }
    }

    *reinterpret_cast<float4*>(s_col + lane * 4) = sv;
}

// Fused Multi-Layer Restore + Replay for ALL 30 Gated DeltaNet Layers (2 launches total, 3x less GDDR7 traffic!)
__global__ void gdn_conv_restore_replay_all_layers_kernel(
        const float* __restrict__ d_conv_state_snap,
        float* __restrict__ d_conv_state,
        const float* __restrict__ d_trace_qkv_pre,
        int max_batch, int n_accept) {
    int c    = blockIdx.x * blockDim.x + threadIdx.x; // 0..8191
    int ridx = blockIdx.y;                             // 0..n_recr-1
    if (c >= 8192) return;

    const float* snap = d_conv_state_snap + (size_t)ridx * 3 * 8192;
    float*       dst  = d_conv_state      + (size_t)ridx * 3 * 8192;
    const float* tr   = d_trace_qkv_pre   + (size_t)ridx * max_batch * 8192;

    float h0 = snap[0 * 8192 + c];
    float h1 = snap[1 * 8192 + c];
    float h2 = snap[2 * 8192 + c];
    for (int m = 0; m < n_accept; ++m) {
        h0 = h1;
        h1 = h2;
        h2 = tr[(size_t)m * 8192 + c];
    }
    dst[0 * 8192 + c] = h0;
    dst[1 * 8192 + c] = h1;
    dst[2 * 8192 + c] = h2;
}

__global__ void gdn_state_restore_replay_all_layers_kernel(
        const float* __restrict__ d_state_snap,
        float* __restrict__ d_state,
        const float* __restrict__ d_trace_q,
        const float* __restrict__ d_trace_k,
        const float* __restrict__ d_trace_v,
        const float* __restrict__ d_trace_g,
        const float* __restrict__ d_trace_b,
        int max_batch, int n_accept) {
    int h    = blockIdx.x;                            // 0..31
    int col  = blockIdx.y * blockDim.y + threadIdx.y; // 0..127
    int ridx = blockIdx.z;                            // 0..n_recr-1
    int lane = threadIdx.x;
    if (col >= 128) return;

    int kh = h & 15;
    size_t state_off = ((size_t)ridx * 32 * 128 + (size_t)h * 128 + col) * 128 + lane * 4;
    float4 sv = *reinterpret_cast<const float4*>(d_state_snap + state_off);

    (void)d_trace_q;
    const float* tk = d_trace_k + (size_t)ridx * max_batch * 2048;
    const float* tv = d_trace_v + (size_t)ridx * max_batch * 4096;
    const float* tg = d_trace_g + (size_t)ridx * max_batch * 32;
    const float* tb = d_trace_b + (size_t)ridx * max_batch * 32;

    for (int m = 0; m < n_accept; ++m) {
        const float4 kt = *reinterpret_cast<const float4*>(tk + (size_t)m * 2048 + kh * 128 + lane * 4);
        float vt = tv[(size_t)m * 4096 + h * 128 + col];
        float gv = expf(tg[(size_t)m * 32 + h]);
        float bv = tb[(size_t)m * 32 + h];

        float kv = warp_reduce_sum(sv.x * kt.x + sv.y * kt.y + sv.z * kt.z + sv.w * kt.w);
        float delta = (vt - gv * kv) * bv;

        sv.x = gv * sv.x + kt.x * delta;
        sv.y = gv * sv.y + kt.y * delta;
        sv.z = gv * sv.z + kt.z * delta;
        sv.w = gv * sv.w + kt.w * delta;
    }

    *reinterpret_cast<float4*>(d_state + state_off) = sv;
}

// -------------------------------------------------------------------------
// Fused Pure-VRAM Router Top-8 + Direct Contiguous ExpertGroupTask Builder!
// Deletes 40 serial moe_build_vram_groups_gpu kernels + global topk round-trip!
// -------------------------------------------------------------------------
__global__ void moe_router_topk_and_build_groups_kernel(
        const float* __restrict__ logits,
        const uint8_t* __restrict__ gate_base,
        const uint8_t* __restrict__ up_base,
        const uint8_t* __restrict__ down_base,
        size_t gate_exp_bytes, size_t up_exp_bytes, size_t down_exp_bytes,
        GGMLType gate_type, GGMLType up_type, GGMLType down_type,
        ExpertGroupTask* __restrict__ groups_out,
        int32_t* __restrict__ n_groups_out,
        int M, int n_experts, int K) {
    int m    = threadIdx.y; // 0 .. M-1 (M <= 8)
    int lane = threadIdx.x; // 0 .. 31

    __shared__ int32_t s_ids[8][16];
    __shared__ float   s_w[8][16];
    __shared__ int16_t s_gidx[256];

    if (m < M && n_experts == 256 && K <= 16) {
        const float* row = logits + (size_t)m * 256;
        float v[8];
        float lmax = -FLT_MAX;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float x = __ldg(row + lane + j * 32);
            v[j] = x;
            lmax = fmaxf(lmax, x);
        }
        lmax = warp_reduce_max(lmax);

        float lsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float ex = expf(v[j] - lmax);
            v[j] = ex;
            lsum += ex;
        }
        lsum = warp_reduce_sum(lsum);
        float inv_s = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] *= inv_s;

        float sel_w[16];
        int   sel_id[16];
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float bv = -1.0f;
            int   bi = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (v[j] > bv) { bv = v[j]; bi = lane + j * 32; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if ((bi & 31) == lane) v[bi >> 5] = -2.0f;
            if (lane == 0) { sel_id[k] = bi; sel_w[k] = bv; wsum += bv; }
        }
        if (lane == 0) {
            float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : (1.0f / (float)K);
            for (int k = 0; k < K; ++k) {
                s_ids[m][k] = sel_id[k];
                s_w[m][k]   = sel_w[k] * inv_w;
            }
        }
    }

    if (m == 0) {
        #pragma unroll
        for (int i = lane; i < 256; i += 32) s_gidx[i] = -1;
    }
    __syncthreads();

    if (m == 0 && lane == 0) {
        int ng = 0;
        for (int tm = 0; tm < M; ++tm) {
            for (int k = 0; k < K; ++k) {
                int exp = s_ids[tm][k];
                float w = s_w[tm][k];
                int16_t gi = s_gidx[exp];
                if (gi < 0) {
                    gi = (int16_t)(ng++);
                    s_gidx[exp] = gi;
                    ExpertGroupTask& g = groups_out[gi];
                    g.gate_ptr   = gate_base + (size_t)exp * gate_exp_bytes;
                    g.up_ptr     = up_base   + (size_t)exp * up_exp_bytes;
                    g.down_ptr   = down_base + (size_t)exp * down_exp_bytes;
                    g.gate_type  = gate_type;
                    g.up_type    = up_type;
                    g.down_type  = down_type;
                    g.n_toks     = 0;
                    g.inter_base = 0;
                }
                ExpertGroupTask& g = groups_out[gi];
                if (g.n_toks < 8) {
                    g.tok_idx[g.n_toks] = tm;
                    g.weight[g.n_toks]  = w;
                    g.slot_k[g.n_toks]  = (uint8_t)k;
                    g.n_toks++;
                }
            }
        }
        int cursor = 0;
        for (int i = 0; i < ng; ++i) {
            groups_out[i].inter_base = cursor;
            cursor += groups_out[i].n_toks;
        }
        *n_groups_out = ng;
    }
}

// -------------------------------------------------------------------------
// 170-SM Pure-VRAM MoE Phase 1: 8 rows/CTA (512 CTAs at M=1 = 3.01 waves!)
// Outputs L2-resident inter_f32 (16-128 KB << 96 MB L2) -> 4x more CTAs & 4x lower regs/warp!
// -------------------------------------------------------------------------
template <GGMLType WTYPE, int CUR_N>
__device__ __forceinline__ void moe_gate_up_f32_pass(
        const void* __restrict__ wg_ptr,
        const void* __restrict__ wu_ptr,
        const block_q8_1* __restrict__ x_q8,
        const int32_t* ti,
        SmemBCF<4>& sm,
        const uint64_t* __restrict__ s_grid64,
        const uint32_t* __restrict__ s_grid32,
        float* __restrict__ inter_f32,
        int row, int inter_base, int inter, int nb_w, int nb_x,
        int lane, int tid) {
    float gv[CUR_N], uv[CUR_N];
    #pragma unroll
    for (int t = 0; t < CUR_N; ++t) { gv[t] = 0.0f; uv[t] = 0.0f; }

    for (int b0 = 0; b0 < nb_w; b0 += 4) {
        load_x4_bcf_iq4xs<4>(x_q8, ti, sm, CUR_N, nb_x, b0, nb_w, tid, 256);
        __syncthreads();
        coop4_iq_smem_grid_dot<WTYPE, CUR_N>(wg_ptr, row, b0, nb_w, sm, s_grid64, s_grid32, lane, gv);
        coop4_iq_smem_grid_dot<WTYPE, CUR_N>(wu_ptr, row, b0, nb_w, sm, s_grid64, s_grid32, lane, uv);
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < CUR_N; ++t) {
        float g = warp_reduce_sum(gv[t]);
        float u = warp_reduce_sum(uv[t]);
        if (lane == 0) {
            inter_f32[(size_t)(inter_base + t) * inter + row] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

template <GGMLType WTYPE>
__global__ void __launch_bounds__(256, 3) moe_gate_up_silu_f32_typed_kernel(
        const ExpertGroupTask* __restrict__ groups,
        int max_groups,
        const int32_t* __restrict__ d_n_groups,
        const block_q8_1* __restrict__ x_q8,
        float* __restrict__ inter_f32,
        int K, int inter) {
    int g = blockIdx.y;
    int n_groups = d_n_groups ? (*d_n_groups) : max_groups;
    if (g >= n_groups) return;

    int warp = threadIdx.y; // 0..7 (1 row/warp -> 8 rows/CTA -> 64*8 = 512 CTAs at M=1!)
    int lane = threadIdx.x;
    int tid  = warp * 32 + lane;
    int row  = blockIdx.x * 8 + warp;
    int nb_x = K >> 5;
    int nb_w = K >> 8;

    __shared__ ExpertGroupTask s_grp;
    __shared__ SmemBCF<4> sm;
    __shared__ uint64_t s_grid64[IqGridTraits<WTYPE>::N64];
    __shared__ uint32_t s_grid32[IqGridTraits<WTYPE>::N32];

    load_grp_to_smem(s_grp, groups, g, tid);
    load_iq_grid_to_smem<WTYPE>(s_grid64, s_grid32, tid);
    __syncthreads();

    int n_toks = s_grp.n_toks;
    for (int t0 = 0; t0 < n_toks; t0 += 4) {
        int cur_n = min(4, n_toks - t0);
        const int32_t* ti = s_grp.tok_idx + t0;
        int ibase = s_grp.inter_base + t0;
        if (cur_n == 1)      moe_gate_up_f32_pass<WTYPE, 1>(s_grp.gate_ptr, s_grp.up_ptr, x_q8, ti, sm, s_grid64, s_grid32, inter_f32, row, ibase, inter, nb_w, nb_x, lane, tid);
        else if (cur_n == 2) moe_gate_up_f32_pass<WTYPE, 2>(s_grp.gate_ptr, s_grp.up_ptr, x_q8, ti, sm, s_grid64, s_grid32, inter_f32, row, ibase, inter, nb_w, nb_x, lane, tid);
        else if (cur_n == 3) moe_gate_up_f32_pass<WTYPE, 3>(s_grp.gate_ptr, s_grp.up_ptr, x_q8, ti, sm, s_grid64, s_grid32, inter_f32, row, ibase, inter, nb_w, nb_x, lane, tid);
        else                 moe_gate_up_f32_pass<WTYPE, 4>(s_grp.gate_ptr, s_grp.up_ptr, x_q8, ti, sm, s_grid64, s_grid32, inter_f32, row, ibase, inter, nb_w, nb_x, lane, tid);
    }
}

__global__ void __launch_bounds__(256, 2) moe_gate_up_silu_f32_generic_kernel(
        const ExpertGroupTask* __restrict__ groups,
        int max_groups,
        const int32_t* __restrict__ d_n_groups,
        const block_q8_1* __restrict__ x_q8,
        float* __restrict__ inter_f32,
        int K, int inter) {
    int g = blockIdx.y;
    int n_groups = d_n_groups ? (*d_n_groups) : max_groups;
    if (g >= n_groups) return;

    int warp = threadIdx.y;
    int lane = threadIdx.x;
    int tid  = warp * 32 + lane;
    int row  = blockIdx.x * 8 + warp;

    __shared__ ExpertGroupTask s_grp;
    load_grp_to_smem(s_grp, groups, g, tid);
    __syncthreads();

    if (row >= inter) return;
    int n_toks = s_grp.n_toks;
    for (int t0 = 0; t0 < n_toks; t0 += 4) {
        int cur_n = min(4, n_toks - t0);
        const int32_t* ti = s_grp.tok_idx + t0;
        float gv[4], uv[4];
        dot_row_multi_dispatch<4>(s_grp.gate_type, s_grp.gate_ptr, row, x_q8, ti, cur_n, K, lane, gv);
        dot_row_multi_dispatch<4>(s_grp.up_type,   s_grp.up_ptr,   row, x_q8, ti, cur_n, K, lane, uv);
        if (lane == 0) {
            for (int t = 0; t < cur_n; ++t) {
                inter_f32[(size_t)(s_grp.inter_base + t0 + t) * inter + row] =
                    (gv[t] / (1.0f + expf(-gv[t]))) * uv[t];
            }
        }
    }
}

// -------------------------------------------------------------------------
// 170-SM Pure-VRAM MoE Phase 2: 32 rows/CTA (512 CTAs at M=1 = 3.01 waves!)
// Quantizes L2-resident inter_f32 inline into SmemBCFDown -> 100% bit-exact, 0 spills!
// -------------------------------------------------------------------------
struct SmemBCFDown {
    int   q[2][8][4][8]; // 2,048 B
    float d[2][8][4];    // 256 B
    float s[2][8][4];    // 256 B (Q4_K dmin)
};

template <GGMLType WTYPE, int CUR_N>
__device__ __forceinline__ void moe_down_typed_rows4(
        const ExpertGroupTask& s_grp,
        const SmemBCFDown& sm,
        const uint64_t* __restrict__ s_grid64,
        const uint32_t* __restrict__ s_grid32,
        float* __restrict__ part_out,
        int base_row, int t0, int cur_n,
        int D, int K_experts, int lane) {
    int sb    = lane >> 2;
    int sub   = lane & 3;
    int is_hi = (sub >= 2) ? 1 : 0;
    int ig    = sb * 4 + sub;
    (void)s_grid64; (void)s_grid32; (void)is_hi; (void)ig;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = base_row + r;
        if (row >= D) break;
        float acc[CUR_N];
        #pragma unroll
        for (int t = 0; t < CUR_N; ++t) acc[t] = 0.0f;

        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            if constexpr (WTYPE == GGML_TYPE_IQ2_S) {
                const block_iq2_s& blk = (reinterpret_cast<const block_iq2_s*>(s_grp.down_ptr) + (size_t)row * 2)[b];
                float d     = half_u16_to_f32(ldg_moe(&blk.d)) * 0.125f;
                uint8_t scb = ldg_moe(&blk.scales[sb]);
                float dl    = d * (float)(2 * (is_hi ? (scb >> 4) : (scb & 0xF)) + 1);
                uint32_t gidx = (uint32_t)ldg_moe(&blk.qs[ig]) | ((((uint32_t)ldg_moe(&blk.qh[sb]) >> (2 * sub)) & 3u) << 8);
                uint64_t g64  = s_grid64[gidx];
                uint8_t  sgn  = ldg_moe(&blk.qs[32 + ig]);
                int w0 = apply_iq_signs_4x((uint32_t)g64,         sgn & 0xFu);
                int w1 = apply_iq_signs_4x((uint32_t)(g64 >> 32), sgn >> 4);
                #pragma unroll
                for (int t = 0; t < CUR_N; ++t) {
                    if (CUR_N < 4 || t < cur_n) {
                        int id = dp4a(w0, sm.q[b][sb][t][sub * 2 + 0], 0);
                        id     = dp4a(w1, sm.q[b][sb][t][sub * 2 + 1], id);
                        acc[t] += (dl * sm.d[b][sb][t]) * (float)id;
                    }
                }
            } else if constexpr (WTYPE == GGML_TYPE_IQ2_XS) {
                const block_iq2_xs& blk = (reinterpret_cast<const block_iq2_xs*>(s_grp.down_ptr) + (size_t)row * 2)[b];
                uint16_t q   = ldg_moe_u16_u(blk.qs + ig);
                uint64_t g64 = s_grid64[q & 511u];
                uint32_t sgn = ksigns_iq2xs_popc(q >> 9);
                int w0 = apply_iq_signs_4x((uint32_t)g64,         sgn & 0xFu);
                int w1 = apply_iq_signs_4x((uint32_t)(g64 >> 32), sgn >> 4);
                uint8_t scb = ldg_moe(&blk.scales[sb]);
                float dl = half_u16_to_f32(ldg_moe_u16_u(&blk.d)) * (0.5f + (float)(is_hi ? (scb >> 4) : (scb & 0xFu))) * 0.25f;
                #pragma unroll
                for (int t = 0; t < CUR_N; ++t) {
                    if (CUR_N < 4 || t < cur_n) {
                        int id = dp4a(w0, sm.q[b][sb][t][sub * 2 + 0], 0);
                        id     = dp4a(w1, sm.q[b][sb][t][sub * 2 + 1], id);
                        acc[t] += (dl * sm.d[b][sb][t]) * (float)id;
                    }
                }
            } else if constexpr (WTYPE == GGML_TYPE_IQ2_XXS) {
                const block_iq2_xxs& blk = (reinterpret_cast<const block_iq2_xxs*>(s_grp.down_ptr) + (size_t)row * 2)[b];
                uint32_t aux0 = (uint32_t)ldg_moe_i32_u(blk.qs + 4 * sb + 0);
                uint32_t aux1 = (uint32_t)ldg_moe_i32_u(blk.qs + 4 * sb + 2);
                uint64_t g64  = s_grid64[(aux0 >> (8 * sub)) & 0xFFu];
                uint32_t sgn  = ksigns_iq2xs_popc((aux1 >> (7 * sub)) & 127u);
                int w0 = apply_iq_signs_4x((uint32_t)g64,         sgn & 0xFu);
                int w1 = apply_iq_signs_4x((uint32_t)(g64 >> 32), sgn >> 4);
                float dl = half_u16_to_f32(ldg_moe_u16_u(&blk.d)) * (0.5f + (float)(aux1 >> 28)) * 0.25f;
                #pragma unroll
                for (int t = 0; t < CUR_N; ++t) {
                    if (CUR_N < 4 || t < cur_n) {
                        int id = dp4a(w0, sm.q[b][sb][t][sub * 2 + 0], 0);
                        id     = dp4a(w1, sm.q[b][sb][t][sub * 2 + 1], id);
                        acc[t] += (dl * sm.d[b][sb][t]) * (float)id;
                    }
                }
            } else if constexpr (WTYPE == GGML_TYPE_IQ3_XXS) {
                const block_iq3_xxs& blk = (reinterpret_cast<const block_iq3_xxs*>(s_grp.down_ptr) + (size_t)row * 2)[b];
                uint32_t aux32 = (uint32_t)ldg_moe_i32_u(blk.qs + 64 + 4 * sb);
                uint32_t sgn   = ksigns_iq2xs_popc((aux32 >> (7 * sub)) & 127u);
                int w0 = apply_iq_signs_4x(s_grid32[ldg_moe(&blk.qs[8 * sb + 2 * sub + 0])], sgn & 0xFu);
                int w1 = apply_iq_signs_4x(s_grid32[ldg_moe(&blk.qs[8 * sb + 2 * sub + 1])], sgn >> 4);
                float dl = half_u16_to_f32(ldg_moe_u16_u(&blk.d)) * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                #pragma unroll
                for (int t = 0; t < CUR_N; ++t) {
                    if (CUR_N < 4 || t < cur_n) {
                        int id = dp4a(w0, sm.q[b][sb][t][sub * 2 + 0], 0);
                        id     = dp4a(w1, sm.q[b][sb][t][sub * 2 + 1], id);
                        acc[t] += (dl * sm.d[b][sb][t]) * (float)id;
                    }
                }
            } else if constexpr (WTYPE == GGML_TYPE_IQ3_S) {
                const block_iq3_s& blk = (reinterpret_cast<const block_iq3_s*>(s_grp.down_ptr) + (size_t)row * 2)[b];
                uint32_t qh  = ldg_moe(&blk.qh[sb]);
                uint32_t g0  = (uint32_t)ldg_moe(&blk.qs[8 * sb + 2 * sub + 0]) | (((qh >> (2 * sub))     & 1u) << 8);
                uint32_t g1  = (uint32_t)ldg_moe(&blk.qs[8 * sb + 2 * sub + 1]) | (((qh >> (2 * sub + 1)) & 1u) << 8);
                uint8_t  sgn = ldg_moe(&blk.signs[ig]);
                int w0 = apply_iq_signs_4x(s_grid32[g0], sgn & 0xFu);
                int w1 = apply_iq_signs_4x(s_grid32[g1], sgn >> 4);
                uint8_t sc4 = (sb & 1) ? (ldg_moe(&blk.scales[sb >> 1]) >> 4) : (ldg_moe(&blk.scales[sb >> 1]) & 0xFu);
                float dl = half_u16_to_f32(ldg_moe_u16_u(&blk.d)) * (float)(1 + 2 * sc4);
                #pragma unroll
                for (int t = 0; t < CUR_N; ++t) {
                    if (CUR_N < 4 || t < cur_n) {
                        int id = dp4a(w0, sm.q[b][sb][t][sub * 2 + 0], 0);
                        id     = dp4a(w1, sm.q[b][sb][t][sub * 2 + 1], id);
                        acc[t] += (dl * sm.d[b][sb][t]) * (float)id;
                    }
                }
            } else if constexpr (WTYPE == GGML_TYPE_IQ4_XS) {
                const block_iq4_xs& blk = (reinterpret_cast<const block_iq4_xs*>(s_grp.down_ptr) + (size_t)row * 2)[b];
                float d = half_u16_to_f32(ldg_moe(&blk.d));
                int ls  = ((ldg_moe(&blk.scales_l[sb >> 1]) >> (4 * (sb & 1))) & 0xF) | (((ldg_moe(&blk.scales_h) >> (2 * sb)) & 3) << 4);
                float dl = d * (float)(ls - 32);
                uint32_t q4 = ldg_moe(reinterpret_cast<const uint32_t*>(blk.qs + lane * 4));
                int w0 = decode_iq4nl_4x(pack4_lo_nibbles(q4));
                int w1 = decode_iq4nl_4x(pack4_hi_nibbles(q4));
                #pragma unroll
                for (int t = 0; t < CUR_N; ++t) {
                    if (CUR_N < 4 || t < cur_n) {
                        int id = dp4a(w0, sm.q[b][sb][t][sub],     0);
                        id     = dp4a(w1, sm.q[b][sb][t][sub + 4], id);
                        acc[t] += (dl * sm.d[b][sb][t]) * (float)id;
                    }
                }
            } else if constexpr (WTYPE == GGML_TYPE_Q4_K) {
                const block_q4_K& blk = (reinterpret_cast<const block_q4_K*>(s_grp.down_ptr) + (size_t)row * 2)[b];
                uint8_t sc, mn;
                get_scale_min_k4(sb, blk.scales, sc, mn);
                uint2 q2 = ldg_moe(reinterpret_cast<const uint2*>(blk.qs + (sb >> 1) * 32 + sub * 8));
                int sh = (sb & 1) * 4;
                int w0 = (int)((q2.x >> sh) & 0x0F0F0F0Fu);
                int w1 = (int)((q2.y >> sh) & 0x0F0F0F0Fu);
                float dl = half_u16_to_f32(ldg_moe(&blk.d)) * (float)sc;
                float dm = (sub == 0) ? (half_u16_to_f32(ldg_moe(&blk.dmin)) * (float)mn) : 0.0f;
                #pragma unroll
                for (int t = 0; t < CUR_N; ++t) {
                    if (CUR_N < 4 || t < cur_n) {
                        int id = dp4a(w0, sm.q[b][sb][t][sub * 2 + 0], 0);
                        id     = dp4a(w1, sm.q[b][sb][t][sub * 2 + 1], id);
                        acc[t] += (dl * sm.d[b][sb][t]) * (float)id - dm * sm.s[b][sb][t];
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < CUR_N; ++t) {
            if (CUR_N < 4 || t < cur_n) {
                float v = warp_reduce_sum(acc[t]);
                if (lane == 0) {
                    size_t ri = (size_t)s_grp.tok_idx[t0 + t] * K_experts + s_grp.slot_k[t0 + t];
                    part_out[ri * D + row] = v * s_grp.weight[t0 + t];
                }
            }
        }
    }
}

template <GGMLType WTYPE>
__global__ void __launch_bounds__(256, 3) moe_down_part_from_f32_typed_kernel(
        const ExpertGroupTask* __restrict__ groups,
        int max_groups,
        const int32_t* __restrict__ d_n_groups,
        const float* __restrict__ inter_f32,
        float* __restrict__ part_out,
        int D, int K_experts) {
    int g = blockIdx.y;
    int n_groups = d_n_groups ? (*d_n_groups) : max_groups;
    if (g >= n_groups) return;

    int warp = threadIdx.y; // 0..7 (4 rows/warp -> 32 rows/CTA -> 64*8 = 512 CTAs at M=1!)
    int lane = threadIdx.x;
    int tid  = warp * 32 + lane;

    __shared__ ExpertGroupTask s_grp;
    __shared__ SmemBCFDown sm;
    __shared__ int8_t sm_tmp_q[8][32];
    __shared__ uint64_t s_grid64[IqGridTraits<WTYPE>::N64];
    __shared__ uint32_t s_grid32[IqGridTraits<WTYPE>::N32];

    load_grp_to_smem(s_grp, groups, g, tid);
    load_iq_grid_to_smem<WTYPE>(s_grid64, s_grid32, tid);
    __syncthreads();

    int n_toks   = s_grp.n_toks;
    int base_row = blockIdx.x * 32 + warp * 4;
    const float* f_base = inter_f32 + (size_t)s_grp.inter_base * 512;

    for (int t0 = 0; t0 < n_toks; t0 += 4) {
        int cur_n    = min(4, n_toks - t0);
        int tot_blks = cur_n * 16; // 16 blocks of 32 floats per token (inter == 512)
        for (int bid = warp; bid < tot_blks; bid += 8) {
            int t   = bid >> 4;
            int blk = bid & 15;
            int b   = blk >> 3;
            int sbi = blk & 7;
            float v     = __ldg(f_base + (size_t)(t0 + t) * 512 + blk * 32 + lane);
            float amax  = warp_reduce_max_abs(v);
            float d     = amax / 127.0f;
            float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q       = max(-127, min(127, __float2int_rn(v * inv_d)));
            sm_tmp_q[warp][lane] = (int8_t)q;
            if constexpr (WTYPE == GGML_TYPE_Q4_K) {
                float sum_q = (float)warp_reduce_sum_i32(q);
                if (lane == 0) sm.s[b][sbi][t] = d * sum_q;
            }
            __syncwarp();
            if (lane < 8) {
                sm.q[b][sbi][t][lane] = reinterpret_cast<const int*>(sm_tmp_q[warp])[lane];
            }
            if (lane == 0) sm.d[b][sbi][t] = d;
        }
        __syncthreads();

        if (cur_n == 1)      moe_down_typed_rows4<WTYPE, 1>(s_grp, sm, s_grid64, s_grid32, part_out, base_row, t0, 1,     D, K_experts, lane);
        else if (cur_n == 2) moe_down_typed_rows4<WTYPE, 2>(s_grp, sm, s_grid64, s_grid32, part_out, base_row, t0, 2,     D, K_experts, lane);
        else                 moe_down_typed_rows4<WTYPE, 4>(s_grp, sm, s_grid64, s_grid32, part_out, base_row, t0, cur_n, D, K_experts, lane);
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2) moe_down_part_from_f32_generic_kernel(
        const ExpertGroupTask* __restrict__ groups,
        int max_groups,
        const int32_t* __restrict__ d_n_groups,
        const float* __restrict__ inter_f32,
        float* __restrict__ part_out,
        int inter, int D, int K_experts) {
    int g = blockIdx.y;
    int n_groups = d_n_groups ? (*d_n_groups) : max_groups;
    if (g >= n_groups) return;

    int warp = threadIdx.y;
    int lane = threadIdx.x;
    int tid  = warp * 32 + lane;
    int row  = blockIdx.x * 8 + warp;

    __shared__ ExpertGroupTask s_grp;
    __shared__ block_q8_1 s_inter[64];
    load_grp_to_smem(s_grp, groups, g, tid);
    __syncthreads();

    int n_toks = s_grp.n_toks;
    int nb_i   = inter >> 5;
    const float* f_base = inter_f32 + (size_t)s_grp.inter_base * inter;

    for (int t0 = 0; t0 < n_toks; t0 += 4) {
        int cur_n = min(4, n_toks - t0);
        int tot_blks = cur_n * nb_i;
        for (int bid = warp; bid < tot_blks; bid += 8) {
            int t   = bid / nb_i;
            int blk = bid - t * nb_i;
            float v = __ldg(f_base + (size_t)(t0 + t) * inter + blk * 32 + lane);
            warp_store_q8_1(v, &s_inter[bid], lane);
        }
        __syncthreads();

        if (row < D) {
            int32_t seq4[4] = {0, 1, 2, 3};
            float v4[4];
            dot_row_multi_dispatch<4>(s_grp.down_type, s_grp.down_ptr, row, s_inter, seq4, cur_n, inter, lane, v4);
            if (lane == 0) {
                for (int i = 0; i < cur_n; ++i) {
                    size_t ri = (size_t)s_grp.tok_idx[t0 + i] * K_experts + s_grp.slot_k[t0 + i];
                    part_out[ri * D + row] = v4[i] * s_grp.weight[t0 + i];
                }
            }
        }
        __syncthreads();
    }
}

// -------------------------------------------------------------------------
// Fused Shared Expert Gate+Up+SiLU+Q8_1 (Q8_0, 512x2048 -> 16 blocks of 32!)
// Reads x_q8 ONCE, eliminates d_sh_gate + d_sh_up global traffic, runs parallel with Routed MoE!
// -------------------------------------------------------------------------
template <int TILE_M, bool EXACT_M>
__global__ void __launch_bounds__(256, 2) shexp_gate_up_silu_q8_q8_0_kernel(
        const block_q8_0* __restrict__ W_gate,
        const block_q8_0* __restrict__ W_up,
        const block_q8_1* __restrict__ X,
        block_q8_1* __restrict__ out_q8,
        int M, int N, int K) {
    int blk_out = blockIdx.x; // 0 .. N/32 - 1 (16)
    int m_base  = blockIdx.y * TILE_M;
    int warp    = threadIdx.y; // 0..7 (4 rows/warp -> 32 rows/CTA = 1 block_q8_1!)
    int lane    = threadIdx.x;
    int tid     = warp * 32 + lane;
    int n_toks  = EXACT_M ? TILE_M : min(TILE_M, M - m_base);
    int nb_x    = K >> 5;
    int b_off   = lane >> 1;
    int half16  = lane & 1;

    __shared__ SmemBCF_Q8<TILE_M> sm;
    __shared__ float s_act[TILE_M][32];

    float gv[4][TILE_M];
    float uv[4][TILE_M];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) { gv[r][t] = 0.0f; uv[r][t] = 0.0f; }
    }

    int tot = n_toks << 5;
    for (int b0 = 0; b0 < nb_x; b0 += 16) {
        for (int idx = tid; idx < tot; idx += 256) {
            int t  = idx >> 5;
            int l  = idx & 31;
            int bi = b0 + (l >> 1);
            if (bi < nb_x) {
                const block_q8_1& xb = X[(size_t)(m_base + t) * nb_x + bi];
                const int2* p = reinterpret_cast<const int2*>(xb.qs + (l & 1) * 16);
                sm.xq[t][l] = make_int4(p[0].x, p[0].y, p[1].x, p[1].y);
                sm.xd[t][l] = xb.d;
            }
        }
        __syncthreads();

        int bi = b0 + b_off;
        if (bi < nb_x) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int row = blk_out * 32 + warp * 4 + r;
                if (row < N) {
                    float wdg, wdu;
                    int4 wqg, wqu;
                    load_q8_0_half16(W_gate[(size_t)row * nb_x + bi], half16, wdg, wqg);
                    load_q8_0_half16(W_up  [(size_t)row * nb_x + bi], half16, wdu, wqu);
                    #pragma unroll
                    for (int t = 0; t < TILE_M; ++t) {
                        if (EXACT_M || t < n_toks) {
                            int4 xv = sm.xq[t][lane];
                            float xd = sm.xd[t][lane];
                            int sg = dp4a(wqg.x, xv.x, 0); sg = dp4a(wqg.y, xv.y, sg);
                            sg     = dp4a(wqg.z, xv.z, sg); sg = dp4a(wqg.w, xv.w, sg);
                            int su = dp4a(wqu.x, xv.x, 0); su = dp4a(wqu.y, xv.y, su);
                            su     = dp4a(wqu.z, xv.z, su); su = dp4a(wqu.w, xv.w, su);
                            gv[r][t] += wdg * xd * (float)sg;
                            uv[r][t] += wdu * xd * (float)su;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            if (EXACT_M || t < n_toks) {
                float g = warp_reduce_sum(gv[r][t]);
                float u = warp_reduce_sum(uv[r][t]);
                if (lane == 0) s_act[t][warp * 4 + r] = (g / (1.0f + expf(-g))) * u;
            }
        }
    }
    __syncthreads();

    if (warp < n_toks) {
        warp_store_q8_1(s_act[warp][lane], &out_q8[(size_t)(m_base + warp) * (N >> 5) + blk_out], lane);
    }
}

// -------------------------------------------------------------------------
// Blackwell Pure-VRAM MoE Reduce (LDG.256/STG.256) + Fused MoE-Reduce-HC-RMSNorm-Q8!
// -------------------------------------------------------------------------
__global__ void moe_reduce_shexp_pure_kernel(const float* __restrict__ part_out,
                                             const float* __restrict__ sh_out,
                                             const float* __restrict__ sh_scalar,
                                             float* __restrict__ out,
                                             int M, int D, int K_experts) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    int vidx = blockIdx.x * blockDim.x + threadIdx.x;
    int D8 = D >> 3;
    if (vidx >= M * D8) return;
    int m = vidx / D8;
    int d = (vidx - m * D8) << 3;
    size_t base_idx = (size_t)m * D + d;

    float g = 1.0f / (1.0f + expf(-sh_scalar[m]));
    float acc[8];
    ldg256_f32(sh_out + base_idx, acc);
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] *= g;

    const float* pbase = part_out + (size_t)m * K_experts * D + d;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < K_experts) {
            float pv[8];
            ldg256_f32(pbase + (size_t)k * D, pv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] += pv[i];
        }
    }
    stg256_f32(out + base_idx, acc);
#else
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * D) return;
    int m = idx / D;
    int d = idx % D;
    float g = 1.0f / (1.0f + expf(-sh_scalar[m]));
    float acc = sh_out[idx] * g;
    const float* pbase = part_out + (size_t)m * K_experts * D + d;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < K_experts) acc += pbase[(size_t)k * D];
    }
    out[idx] = acc;
#endif
}

__global__ void moe_reduce_shexp_hc_rmsnorm_q8_kernel(
        const float* __restrict__ part_out,
        const float* __restrict__ sh_out,
        const float* __restrict__ sh_scalar,
        float* __restrict__ res_hc,
        const float* __restrict__ inject,
        const float* __restrict__ gamma,
        float* __restrict__ out_f32,
        block_q8_1* __restrict__ out_q8,
        int M, int hc, int D, int K_experts, float eps) {
    int row  = blockIdx.x; // 0 .. M*hc - 1
    int m    = row / hc;
    int c    = row % hc;
    int nb   = D >> 5;
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    float*       rr    = res_hc + (size_t)row * D;
    const float* sr    = sh_out + (size_t)m * D;
    const float* pbase = part_out + (size_t)m * K_experts * D;
    const float* gr    = gamma + (size_t)c * D;
    float*       yr    = out_f32 ? (out_f32 + (size_t)row * D) : nullptr;
    block_q8_1*  qb    = out_q8 + (size_t)row * nb;

    float sh_g = 1.0f / (1.0f + expf(-sh_scalar[m]));
    float hc_w = 2.0f / (1.0f + expf(-inject[m * hc + c]));

    float reg_x[8];
    float sum2 = 0.0f;
    int it = 0;
    for (int b = warp; b < nb; b += 8, ++it) {
        int idx = b * 32 + lane;
        float bo = __ldg(sr + idx) * sh_g;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < K_experts) bo += __ldg(pbase + (size_t)k * D + idx);
        }
        float xv = rr[idx] + bo * hc_w;
        rr[idx] = xv;
        if (it < 8) reg_x[it] = xv;
        sum2 += xv * xv;
    }

    __shared__ float smem[8];
    sum2 = warp_reduce_sum(sum2);
    if (lane == 0) smem[warp] = sum2;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float scale = smem[0];

    it = 0;
    for (int b = warp; b < nb; b += 8, ++it) {
        int idx = b * 32 + lane;
        float xv = (it < 8) ? reg_x[it] : rr[idx];
        float yv = xv * scale * __ldg(gr + idx);
        if (yr) yr[idx] = yv;
        warp_store_q8_1(yv, &qb[b], lane);
    }
}

} // namespace

// =========================================================================
// Public C++ Launch Wrappers
// =========================================================================
namespace q4k {

KernelTuning& kernel_tuning() {
    static KernelTuning t;
    return t;
}

void tok_embd_hc_broadcast(const DeviceTensor& tok_embd_w,
                           const int32_t* d_tok_ids,
                           int32_t* d_tok_history,
                           const int32_t* d_pos_start,
                           float* d_res_hc,
                           float* d_embd_out,
                           int M, int hc, int D, int vocab_size,
                           cudaStream_t stream) {
    dim3 grid(D >> 5, M);
    tok_embd_hc_broadcast_kernel<<<grid, 32, 0, stream>>>(
        tok_embd_w.type, (const uint8_t*)tok_embd_w.ptr,
        d_tok_ids, d_tok_history, d_pos_start, d_res_hc, d_embd_out,
        M, hc, D, vocab_size);
}

void tok_embd_lookup_rows(const DeviceTensor& tok_embd_w,
                          const int32_t* d_tok_ids,
                          float* d_out,
                          int M, int D, int vocab_size,
                          cudaStream_t stream) {
    dim3 grid(D >> 5, M);
    tok_embd_hc_broadcast_kernel<<<grid, 32, 0, stream>>>(
        tok_embd_w.type, (const uint8_t*)tok_embd_w.ptr,
        d_tok_ids, nullptr, nullptr, nullptr, d_out,
        M, 0, D, vocab_size);
}

void ple_engram_lookup_gpu(const uint8_t* d_ple_table,
                           const int32_t* d_tok_history,
                           const int32_t* d_pos_start,
                           const uint64_t* d_multipliers,
                           const uint32_t* d_head_offsets,
                           const uint32_t* d_head_vocab_sz,
                           float* d_ple_out,
                           int M, int ngram_size, int per_gram,
                           int n_heads, int head_dim, int eos_id,
                           cudaStream_t stream) {
    dim3 grid(n_heads, M);
    ple_engram_lookup_gpu_kernel<<<grid, 32, 0, stream>>>(
        d_ple_table, d_tok_history, d_pos_start,
        d_multipliers, d_head_offsets, d_head_vocab_sz,
        d_ple_out, M, ngram_size, per_gram, n_heads, head_dim, eos_id);
}

void quantize_f32_to_q8_1(const float* x, block_q8_1* y, int M, int K, cudaStream_t stream) {
    int total_blocks = M * (K / 32);
    dim3 block(32, 4);
    dim3 grid((total_blocks + 3) / 4);
    quantize_f32_to_q8_1_kernel<<<grid, block, 0, stream>>>(x, y, total_blocks);
}

void linear_forward(const DeviceTensor& W, const float* x_f32, const block_q8_1* x_q8,
                    float* y, int M, cudaStream_t stream) {
    int K = (int)W.ne0;
    int N = (int)W.ne1;
    const uint8_t* wp = (const uint8_t*)W.ptr;
    const auto& kt = kernel_tuning();

    auto launch_4row = [&](auto tag) {
        constexpr GGMLType T = decltype(tag)::value;
        dim3 block(32, 4);
        int gx = (N + 3) / 4;
        switch (M) {
            case 1: matmul_q8_4row_kernel<T, 1, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            case 2: matmul_q8_4row_kernel<T, 2, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            case 3: matmul_q8_4row_kernel<T, 3, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            case 4: matmul_q8_4row_kernel<T, 4, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            case 5: matmul_q8_4row_kernel<T, 5, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            case 6: matmul_q8_4row_kernel<T, 6, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            case 7: matmul_q8_4row_kernel<T, 7, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            case 8: matmul_q8_4row_kernel<T, 8, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            default:
                matmul_q8_4row_kernel<T, 8, false><<<dim3(gx, (M + 7) / 8), block, 0, stream>>>(wp, x_q8, y, M, N, K);
                break;
        }
    };

    auto launch_q = [&](auto tag) {
        constexpr GGMLType T = decltype(tag)::value;
        if constexpr (T == GGML_TYPE_Q8_0) {
            if (N <= 1024 && K >= 1024) {
                const block_q8_0* wq8 = reinterpret_cast<const block_q8_0*>(wp);
                dim3 block(32, 4);
                switch (M) {
                    case 1: matmul_q8_0_splitk_kernel<1, true><<<dim3(N, 1), block, 0, stream>>>(wq8, x_q8, y, M, N, K); break;
                    case 2: matmul_q8_0_splitk_kernel<2, true><<<dim3(N, 1), block, 0, stream>>>(wq8, x_q8, y, M, N, K); break;
                    case 3: matmul_q8_0_splitk_kernel<3, true><<<dim3(N, 1), block, 0, stream>>>(wq8, x_q8, y, M, N, K); break;
                    case 4: matmul_q8_0_splitk_kernel<4, true><<<dim3(N, 1), block, 0, stream>>>(wq8, x_q8, y, M, N, K); break;
                    case 5: matmul_q8_0_splitk_kernel<5, true><<<dim3(N, 1), block, 0, stream>>>(wq8, x_q8, y, M, N, K); break;
                    case 6: matmul_q8_0_splitk_kernel<6, true><<<dim3(N, 1), block, 0, stream>>>(wq8, x_q8, y, M, N, K); break;
                    case 7: matmul_q8_0_splitk_kernel<7, true><<<dim3(N, 1), block, 0, stream>>>(wq8, x_q8, y, M, N, K); break;
                    case 8: matmul_q8_0_splitk_kernel<8, true><<<dim3(N, 1), block, 0, stream>>>(wq8, x_q8, y, M, N, K); break;
                    default:
                        matmul_q8_0_splitk_kernel<8, false><<<dim3(N, (M + 7) / 8), block, 0, stream>>>(wq8, x_q8, y, M, N, K);
                        break;
                }
                return;
            }
            if (kt.use_q8_4row_medn && N <= 4096 && M <= 8) {
                launch_4row(tag);
                return;
            }
            if (M > 8 && (K & 31) == 0 && N > 1024) {
                static const bool q8_sm80 = []() {
                    cudaFuncAttributes attr{};
                    return (cudaFuncGetAttributes(&attr, matmul_q8_0_imma_kernel) == cudaSuccess) && (attr.binaryVersion >= 80);
                }();
                matmul_q8_0_imma_kernel<<<dim3((N + 63) / 64, (M + 7) / 8), q8_sm80 ? dim3(32, 4) : dim3(32, 8), 0, stream>>>(
                    reinterpret_cast<const block_q8_0*>(wp), x_q8, y, M, N, K);
                return;
            }
        }
        if constexpr (T == GGML_TYPE_Q4_K) {
            if (kt.use_q4k_coop4_small && N <= 4096) {
                launch_4row(tag);
                return;
            }
            if (!kt.use_q4k_coop4_small && (K & 255) == 0 && N >= 1024) {
                matmul_q4_K_imma_kernel<<<dim3((N + 63) / 64, (M + 7) / 8), dim3(32, 8), 0, stream>>>(
                    reinterpret_cast<const block_q4_K*>(wp), x_q8, y, M, N, K);
                return;
            }
            // For N == 6144 (DFlash2 gate/up), 8-row coop4 = 768 CTAs vs 96-CTA IMMA!
            if (kt.use_q4k_coop4_small && N <= 8192) {
                // fall through to 8-row matmul_q8_kernel (768 CTAs!)
            } else if ((K & 255) == 0 && N >= 1024) {
                matmul_q4_K_imma_kernel<<<dim3((N + 63) / 64, (M + 7) / 8), dim3(32, 8), 0, stream>>>(
                    reinterpret_cast<const block_q4_K*>(wp), x_q8, y, M, N, K);
                return;
            }
        }
        if constexpr (T == GGML_TYPE_Q5_K) {
            // On 170 SMs, Q5_K 12288x2048 IMMA (64 rows/CTA) launches only 192 CTAs (1.13 waves -> 46% tail waste!).
            // 8-row coop4 launches 1,536 CTAs (9.04 waves, 100% SM saturation, bit-exact M=1..8)!
            if (!kt.use_q5k_coop4 && (K & 255) == 0 && N >= 1024) {
                matmul_q5_K_imma_kernel<<<dim3((N + 63) / 64, (M + 7) / 8), dim3(32, 8), 0, stream>>>(
                    reinterpret_cast<const block_q5_K*>(wp), x_q8, y, M, N, K);
                return;
            }
            if (kt.use_q8_4row_medn && N <= 4096) {
                launch_4row(tag);
                return;
            }
        }
        if constexpr (T == GGML_TYPE_Q6_K) {
            if ((K >> 8) < 4) {
                const block_q6_K* wq6 = reinterpret_cast<const block_q6_K*>(wp);
                dim3 block(32, 8);
                int gx = (N + 31) / 32;
                switch (M) {
                    case 1: matmul_q6_K_smallk_kernel<1, true><<<dim3(gx, 1), block, 0, stream>>>(wq6, x_q8, y, M, N, K); break;
                    case 2: matmul_q6_K_smallk_kernel<2, true><<<dim3(gx, 1), block, 0, stream>>>(wq6, x_q8, y, M, N, K); break;
                    case 3: matmul_q6_K_smallk_kernel<3, true><<<dim3(gx, 1), block, 0, stream>>>(wq6, x_q8, y, M, N, K); break;
                    case 4: matmul_q6_K_smallk_kernel<4, true><<<dim3(gx, 1), block, 0, stream>>>(wq6, x_q8, y, M, N, K); break;
                    case 5: matmul_q6_K_smallk_kernel<5, true><<<dim3(gx, 1), block, 0, stream>>>(wq6, x_q8, y, M, N, K); break;
                    case 6: matmul_q6_K_smallk_kernel<6, true><<<dim3(gx, 1), block, 0, stream>>>(wq6, x_q8, y, M, N, K); break;
                    case 7: matmul_q6_K_smallk_kernel<7, true><<<dim3(gx, 1), block, 0, stream>>>(wq6, x_q8, y, M, N, K); break;
                    case 8: matmul_q6_K_smallk_kernel<8, true><<<dim3(gx, 1), block, 0, stream>>>(wq6, x_q8, y, M, N, K); break;
                    default:
                        matmul_q6_K_smallk_kernel<8, false><<<dim3(gx, (M + 7) / 8), block, 0, stream>>>(wq6, x_q8, y, M, N, K);
                        break;
                }
                return;
            }
            if (kt.use_lmhead_imma && (K & 255) == 0 && N >= 16384) {
                matmul_q6_K_imma_kernel<<<dim3((N + 31) / 32, (M + 7) / 8), dim3(32, 4), 0, stream>>>(
                    reinterpret_cast<const block_q6_K*>(wp), x_q8, y, M, N, K);
                return;
            }
            if (kt.use_q8_4row_medn && N <= 4096) {
                launch_4row(tag);
                return;
            }
        }
        dim3 block(32, 8);
        int gx = (N + 7) / 8;
        switch (M) {
            case 1: matmul_q8_kernel<T, 1, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            case 2: matmul_q8_kernel<T, 2, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            case 3: matmul_q8_kernel<T, 3, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            case 4: matmul_q8_kernel<T, 4, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            case 5: matmul_q8_kernel<T, 5, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            case 6: matmul_q8_kernel<T, 6, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            case 7: matmul_q8_kernel<T, 7, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            case 8: matmul_q8_kernel<T, 8, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_q8, y, M, N, K); break;
            default:
                matmul_q8_kernel<T, 8, false><<<dim3(gx, (M + 7) / 8), block, 0, stream>>>(wp, x_q8, y, M, N, K);
                break;
        }
    };

    auto launch_fp = [&](auto tag) {
        constexpr GGMLType T = decltype(tag)::value;
        bool aligned16 = ((reinterpret_cast<uintptr_t>(wp) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0u);
        if constexpr (T == GGML_TYPE_F32) {
            if (aligned16 && N <= 4 && (K & 3) == 0) {
                matmul_f32_smalln_kernel<<<dim3(N, M), 256, 0, stream>>>(
                    reinterpret_cast<const float*>(wp), x_f32, y, M, N, K);
                return;
            }
        }
        if (aligned16 && (K & 7) == 0) {
            if (N <= 512 && K >= 1024) {
                dim3 block(32, 4);
                switch (M) {
                    case 1: matmul_fp_splitk_vec_kernel<T, 1, true><<<dim3(N, 1), block, 0, stream>>>(wp, x_f32, y, M, N, K); break;
                    case 2: matmul_fp_splitk_vec_kernel<T, 2, true><<<dim3(N, 1), block, 0, stream>>>(wp, x_f32, y, M, N, K); break;
                    case 3: matmul_fp_splitk_vec_kernel<T, 3, true><<<dim3(N, 1), block, 0, stream>>>(wp, x_f32, y, M, N, K); break;
                    case 4: matmul_fp_splitk_vec_kernel<T, 4, true><<<dim3(N, 1), block, 0, stream>>>(wp, x_f32, y, M, N, K); break;
                    case 5: matmul_fp_splitk_vec_kernel<T, 5, true><<<dim3(N, 1), block, 0, stream>>>(wp, x_f32, y, M, N, K); break;
                    case 6: matmul_fp_splitk_vec_kernel<T, 6, true><<<dim3(N, 1), block, 0, stream>>>(wp, x_f32, y, M, N, K); break;
                    case 7: matmul_fp_splitk_vec_kernel<T, 7, true><<<dim3(N, 1), block, 0, stream>>>(wp, x_f32, y, M, N, K); break;
                    case 8: matmul_fp_splitk_vec_kernel<T, 8, true><<<dim3(N, 1), block, 0, stream>>>(wp, x_f32, y, M, N, K); break;
                    default:
                        matmul_fp_splitk_vec_kernel<T, 8, false><<<dim3(N, (M + 7) / 8), block, 0, stream>>>(wp, x_f32, y, M, N, K);
                        break;
                }
                return;
            }
            dim3 block(32, 4);
            int gx = (N + 3) / 4;
            switch (M) {
                case 1: matmul_fp_vec_kernel<T, 1, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_f32, y, M, N, K); break;
                case 2: matmul_fp_vec_kernel<T, 2, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_f32, y, M, N, K); break;
                case 3: matmul_fp_vec_kernel<T, 3, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_f32, y, M, N, K); break;
                case 4: matmul_fp_vec_kernel<T, 4, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_f32, y, M, N, K); break;
                case 5: matmul_fp_vec_kernel<T, 5, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_f32, y, M, N, K); break;
                case 6: matmul_fp_vec_kernel<T, 6, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_f32, y, M, N, K); break;
                case 7: matmul_fp_vec_kernel<T, 7, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_f32, y, M, N, K); break;
                case 8: matmul_fp_vec_kernel<T, 8, true><<<dim3(gx, 1), block, 0, stream>>>(wp, x_f32, y, M, N, K); break;
                default:
                    matmul_fp_vec_kernel<T, 8, false><<<dim3(gx, (M + 7) / 8), block, 0, stream>>>(wp, x_f32, y, M, N, K);
                    break;
            }
            return;
        }
        dim3 block(32, 4);
        int gx = (N + 3) / 4;
        if (M == 1)      matmul_fp_kernel<T, 1><<<dim3(gx, 1), block, 0, stream>>>(wp, x_f32, y, M, N, K);
        else if (M <= 4) matmul_fp_kernel<T, 4><<<dim3(gx, 1), block, 0, stream>>>(wp, x_f32, y, M, N, K);
        else             matmul_fp_kernel<T, 8><<<dim3(gx, (M + 7) / 8), block, 0, stream>>>(wp, x_f32, y, M, N, K);
    };

    switch (W.type) {
        case GGML_TYPE_Q8_0:    launch_q(std::integral_constant<GGMLType, GGML_TYPE_Q8_0>{}); break;
        case GGML_TYPE_IQ4_XS:  launch_q(std::integral_constant<GGMLType, GGML_TYPE_IQ4_XS>{}); break;
        case GGML_TYPE_IQ2_XXS: launch_q(std::integral_constant<GGMLType, GGML_TYPE_IQ2_XXS>{}); break;
        case GGML_TYPE_IQ2_XS:  launch_q(std::integral_constant<GGMLType, GGML_TYPE_IQ2_XS>{}); break;
        case GGML_TYPE_IQ2_S:   launch_q(std::integral_constant<GGMLType, GGML_TYPE_IQ2_S>{}); break;
        case GGML_TYPE_IQ3_XXS: launch_q(std::integral_constant<GGMLType, GGML_TYPE_IQ3_XXS>{}); break;
        case GGML_TYPE_IQ3_S:   launch_q(std::integral_constant<GGMLType, GGML_TYPE_IQ3_S>{}); break;
        case GGML_TYPE_Q4_K:    launch_q(std::integral_constant<GGMLType, GGML_TYPE_Q4_K>{}); break;
        case GGML_TYPE_Q5_K:    launch_q(std::integral_constant<GGMLType, GGML_TYPE_Q5_K>{}); break;
        case GGML_TYPE_Q6_K:    launch_q(std::integral_constant<GGMLType, GGML_TYPE_Q6_K>{}); break;
        case GGML_TYPE_F32:     launch_fp(std::integral_constant<GGMLType, GGML_TYPE_F32>{}); break;
        case GGML_TYPE_F16:     launch_fp(std::integral_constant<GGMLType, GGML_TYPE_F16>{}); break;
        case GGML_TYPE_BF16:    launch_fp(std::integral_constant<GGMLType, GGML_TYPE_BF16>{}); break;
        default:
            std::fprintf(stderr, "[q4k] Unsupported weight type %d in linear_forward\n", (int)W.type);
            std::abort();
    }
}

void linear_forward_auto(const DeviceTensor& W, const float* x_f32, block_q8_1* scratch_q8,
                         float* y, int M, cudaStream_t stream) {
    bool is_fp = (W.type == GGML_TYPE_F32 || W.type == GGML_TYPE_F16 || W.type == GGML_TYPE_BF16);
    if (!is_fp) {
        quantize_f32_to_q8_1(x_f32, scratch_q8, M, (int)W.ne0, stream);
    }
    linear_forward(W, x_f32, scratch_q8, y, M, stream);
}

void hc_init_broadcast(const float* embd, float* res_hc, int M, int hc, int D, cudaStream_t stream) {
    int total = M * hc * D;
    hc_init_broadcast_kernel<<<(total + 255) / 256, 256, 0, stream>>>(embd, res_hc, M, hc, D);
}

void rmsnorm_grouped(const float* x, const float* gamma, float* out,
                     int M, int hc, int D, float eps, cudaStream_t stream) {
    rmsnorm_grouped_kernel<<<M * hc, 256, 0, stream>>>(x, gamma, out, M, hc, D, eps);
}

void rmsnorm_grouped_q8(const float* x, const float* gamma, float* out_f32, block_q8_1* out_q8,
                        int M, int hc, int D, float eps, cudaStream_t stream) {
    rmsnorm_grouped_q8_kernel<<<M * hc, 256, 0, stream>>>(x, gamma, out_f32, out_q8, M, hc, D, eps);
}

void hc_post_combine_rmsnorm_q8(float* res_hc, const float* block_out, const float* inject,
                                const float* gamma, float* out_f32, block_q8_1* out_q8,
                                int M, int hc, int D, float eps, cudaStream_t stream) {
    hc_post_combine_rmsnorm_q8_kernel<<<M * hc, 256, 0, stream>>>(
        res_hc, block_out, inject, gamma, out_f32, out_q8, M, hc, D, eps);
}

void hc_down_silu_inject(const DeviceTensor& W, const block_q8_1* x_q8,
                         float* lo_f32, float* inject_out,
                         int M, int lr, int hc, float scale, cudaStream_t stream) {
    int K = (int)W.ne0;
    int N = (int)W.ne1;
    const block_q8_0* wq8 = reinterpret_cast<const block_q8_0*>(W.ptr);
    dim3 block(32, 8);
    switch (M) {
        case 1: hc_down_silu_inject_q8_0_kernel<1, true><<<dim3(N, 1), block, 0, stream>>>(wq8, x_q8, lo_f32, inject_out, M, N, K, lr, hc, scale); break;
        case 2: hc_down_silu_inject_q8_0_kernel<2, true><<<dim3(N, 1), block, 0, stream>>>(wq8, x_q8, lo_f32, inject_out, M, N, K, lr, hc, scale); break;
        case 3: hc_down_silu_inject_q8_0_kernel<3, true><<<dim3(N, 1), block, 0, stream>>>(wq8, x_q8, lo_f32, inject_out, M, N, K, lr, hc, scale); break;
        case 4: hc_down_silu_inject_q8_0_kernel<4, true><<<dim3(N, 1), block, 0, stream>>>(wq8, x_q8, lo_f32, inject_out, M, N, K, lr, hc, scale); break;
        case 5: hc_down_silu_inject_q8_0_kernel<5, true><<<dim3(N, 1), block, 0, stream>>>(wq8, x_q8, lo_f32, inject_out, M, N, K, lr, hc, scale); break;
        case 6: hc_down_silu_inject_q8_0_kernel<6, true><<<dim3(N, 1), block, 0, stream>>>(wq8, x_q8, lo_f32, inject_out, M, N, K, lr, hc, scale); break;
        case 7: hc_down_silu_inject_q8_0_kernel<7, true><<<dim3(N, 1), block, 0, stream>>>(wq8, x_q8, lo_f32, inject_out, M, N, K, lr, hc, scale); break;
        case 8: hc_down_silu_inject_q8_0_kernel<8, true><<<dim3(N, 1), block, 0, stream>>>(wq8, x_q8, lo_f32, inject_out, M, N, K, lr, hc, scale); break;
        default:
            hc_down_silu_inject_q8_0_kernel<8, false><<<dim3(N, (M + 7) / 8), block, 0, stream>>>(wq8, x_q8, lo_f32, inject_out, M, N, K, lr, hc, scale);
            break;
    }
}

void hc_up_from_f32(const DeviceTensor& W, const float* lo_f32, float* gate_out, int M, cudaStream_t stream) {
    int N = (int)W.ne1;
    if (W.type == GGML_TYPE_Q6_K) {
        const block_q6_K* wq6 = reinterpret_cast<const block_q6_K*>(W.ptr);
        dim3 block(32, 4);
        int gx = (N + 15) / 16; // 512 CTAs = 3.01 waves on 170 SMs!
        switch (M) {
            case 1: hc_up_from_f32_q6_K_kernel<1, true><<<dim3(gx, 1), block, 0, stream>>>(wq6, lo_f32, gate_out, M, N); break;
            case 2: hc_up_from_f32_q6_K_kernel<2, true><<<dim3(gx, 1), block, 0, stream>>>(wq6, lo_f32, gate_out, M, N); break;
            case 3: hc_up_from_f32_q6_K_kernel<3, true><<<dim3(gx, 1), block, 0, stream>>>(wq6, lo_f32, gate_out, M, N); break;
            case 4: hc_up_from_f32_q6_K_kernel<4, true><<<dim3(gx, 1), block, 0, stream>>>(wq6, lo_f32, gate_out, M, N); break;
            case 5: hc_up_from_f32_q6_K_kernel<5, true><<<dim3(gx, 1), block, 0, stream>>>(wq6, lo_f32, gate_out, M, N); break;
            case 6: hc_up_from_f32_q6_K_kernel<6, true><<<dim3(gx, 1), block, 0, stream>>>(wq6, lo_f32, gate_out, M, N); break;
            case 7: hc_up_from_f32_q6_K_kernel<7, true><<<dim3(gx, 1), block, 0, stream>>>(wq6, lo_f32, gate_out, M, N); break;
            case 8: hc_up_from_f32_q6_K_kernel<8, true><<<dim3(gx, 1), block, 0, stream>>>(wq6, lo_f32, gate_out, M, N); break;
            default:
                hc_up_from_f32_q6_K_kernel<8, false><<<dim3(gx, (M + 7) / 8), block, 0, stream>>>(wq6, lo_f32, gate_out, M, N);
                break;
        }
        return;
    }
    if (W.type == GGML_TYPE_Q8_0) {
        const block_q8_0* wq8 = reinterpret_cast<const block_q8_0*>(W.ptr);
        dim3 block(32, 4);
        int gx = (N + 7) / 8; // 1024 CTAs
        switch (M) {
            case 1: hc_up_from_f32_q8_0_kernel<1, true><<<dim3(gx, 1), block, 0, stream>>>(wq8, lo_f32, gate_out, M, N); break;
            case 2: hc_up_from_f32_q8_0_kernel<2, true><<<dim3(gx, 1), block, 0, stream>>>(wq8, lo_f32, gate_out, M, N); break;
            case 3: hc_up_from_f32_q8_0_kernel<3, true><<<dim3(gx, 1), block, 0, stream>>>(wq8, lo_f32, gate_out, M, N); break;
            case 4: hc_up_from_f32_q8_0_kernel<4, true><<<dim3(gx, 1), block, 0, stream>>>(wq8, lo_f32, gate_out, M, N); break;
            case 5: hc_up_from_f32_q8_0_kernel<5, true><<<dim3(gx, 1), block, 0, stream>>>(wq8, lo_f32, gate_out, M, N); break;
            case 6: hc_up_from_f32_q8_0_kernel<6, true><<<dim3(gx, 1), block, 0, stream>>>(wq8, lo_f32, gate_out, M, N); break;
            case 7: hc_up_from_f32_q8_0_kernel<7, true><<<dim3(gx, 1), block, 0, stream>>>(wq8, lo_f32, gate_out, M, N); break;
            case 8: hc_up_from_f32_q8_0_kernel<8, true><<<dim3(gx, 1), block, 0, stream>>>(wq8, lo_f32, gate_out, M, N); break;
            default:
                hc_up_from_f32_q8_0_kernel<8, false><<<dim3(gx, (M + 7) / 8), block, 0, stream>>>(wq8, lo_f32, gate_out, M, N);
                break;
        }
        return;
    }
    std::fprintf(stderr, "[q4k] Unsupported weight type %d in hc_up_from_f32\n", (int)W.type);
    std::abort();
}

void rmsnorm_flat(const float* x, const float* gamma, float* out,
                  int M, int N, float eps, cudaStream_t stream) {
    rmsnorm_flat_kernel<<<M, 256, 0, stream>>>(x, gamma, out, M, N, eps);
}

void rmsnorm_flat_q8(const float* x, const float* gamma, float* out_f32, block_q8_1* out_q8,
                     int M, int N, float eps, cudaStream_t stream) {
    rmsnorm_flat_q8_kernel<<<M, 256, 0, stream>>>(x, gamma, out_f32, out_q8, M, N, eps);
}

void hc_split_scale_silu_q8(const float* lo_inject, float* lo_f32, block_q8_1* lo_q8, float* inject,
                            int M, int lr, int hc, float scale, cudaStream_t stream) {
    hc_split_scale_silu_q8_kernel<<<M, 256, 0, stream>>>(lo_inject, lo_f32, lo_q8, inject, M, lr, hc, scale);
}

void scale_silu_inplace(float* x, int n, float scale, cudaStream_t stream) {
    scale_silu_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(x, n, scale);
}

void hc_pre_gated_q8(const float* xn, const float* gate, float* mixed_f32, block_q8_1* mixed_q8,
                     int M, int hc, int D, cudaStream_t stream) {
    dim3 grid((D + 255) / 256, M);
    hc_pre_gated_q8_kernel<<<grid, 256, 0, stream>>>(xn, gate, mixed_f32, mixed_q8, M, hc, D);
}

void hc_post_combine(float* res_hc, const float* block_out, const float* inject,
                     int M, int hc, int D, cudaStream_t stream) {
    int total = M * hc * D;
    hc_post_combine_kernel<<<(total + 255) / 256, 256, 0, stream>>>(res_hc, block_out, inject, M, hc, D);
}

void ple_gate_value(const float* key, const float* query, const float* value, float* gated,
                    int M, int hc, int D, cudaStream_t stream) {
    ple_gate_value_kernel<<<M * hc, 256, 0, stream>>>(key, query, value, gated, M, hc, D);
}

void ple_dilated_conv_silu_add(const float* normed, const float* gated, const half* conv_w_f16,
                               float* conv_state, float* hidden,
                               int M, int C, int K, int dil, cudaStream_t stream) {
    ple_dilated_conv_silu_add_kernel<<<(C + 255) / 256, 256, 0, stream>>>(
        normed, gated, conv_w_f16, conv_state, hidden, M, C, K, dil);
}

void gdn_conv1d_prep_qk_bg(const float* qkvz, const float* ba, const float* conv_w,
                           const float* ssm_dt, const float* ssm_a,
                           float* conv_state, float* q_norm, float* k_norm, float* v_out,
                           float* beta_out, float* gate_out,
                           float* trace_qkv_pre, float* trace_q, float* trace_k,
                           float* trace_v, float* trace_g, float* trace_b,
                           int M, float eps, cudaStream_t stream) {
    gdn_conv1d_prep_qk_bg_kernel<<<64, 32, 0, stream>>>(
        qkvz, ba, conv_w, ssm_dt, ssm_a, conv_state,
        q_norm, k_norm, v_out, beta_out, gate_out,
        trace_qkv_pre, trace_q, trace_k, trace_v, trace_g, trace_b, M, eps);
}

void gdn_recurrent_step_v(const float* q_norm, const float* k_norm, const float* v_in,
                          const float* gate_log, const float* beta,
                          float* state, float* attn_out, int M, cudaStream_t stream) {
    dim3 block(32, 4);
    dim3 grid(32, 32);
    gdn_recurrent_v_kernel<<<grid, block, 0, stream>>>(
        q_norm, k_norm, v_in, gate_log, beta, state, attn_out, M);
}

void gdn_restore_replay_all_layers(const float* d_state_snap, float* d_state,
                                   const float* d_conv_state_snap, float* d_conv_state,
                                   const float* d_trace_qkv_pre, const float* d_trace_q,
                                   const float* d_trace_k, const float* d_trace_v,
                                   const float* d_trace_g, const float* d_trace_b,
                                   int n_recr, int max_batch, int n_accept,
                                   cudaStream_t stream) {
    gdn_conv_restore_replay_all_layers_kernel<<<dim3(32, n_recr), 256, 0, stream>>>(
        d_conv_state_snap, d_conv_state, d_trace_qkv_pre, max_batch, n_accept);
    gdn_state_restore_replay_all_layers_kernel<<<dim3(32, 32, n_recr), dim3(32, 4), 0, stream>>>(
        d_state_snap, d_state, d_trace_q, d_trace_k, d_trace_v, d_trace_g, d_trace_b,
        max_batch, n_accept);
}

void gdn_norm_gated_q8(const float* attn_out, const float* ssm_norm, const float* qkvz,
                       int stride_qkvz, float* out_f32, block_q8_1* out_q8,
                       int M, float eps, cudaStream_t stream) {
    dim3 block(32, 4);
    dim3 grid(8, M);
    gdn_norm_gated_q8_kernel<<<grid, block, 0, stream>>>(
        attn_out, ssm_norm, qkvz, stride_qkvz, out_f32, out_q8, M, eps);
}

void attn_q_split_norm_rope(const float* q_full, const float* q_norm_w,
                            float* q_out, float* gate_out,
                            int M, int pos_start, int n_heads, int head_dim, int rope_dims,
                            float freq_base, float eps, cudaStream_t stream,
                            const int32_t* d_pos_start) {
    dim3 grid(n_heads, M);
    attn_q_split_norm_rope_kernel<<<grid, 32, 0, stream>>>(
        q_full, q_norm_w, q_out, gate_out, M, pos_start, d_pos_start, n_heads, head_dim, rope_dims, freq_base, eps);
}

void attn_kv_norm_rope_store_i8(const float* k_in, const float* v_in, const float* k_norm_w,
                                int8_t* k_cache_i8, half* k_scale,
                                int8_t* v_cache_i8, half* v_scale,
                                int M, int pos_start, int n_kv_heads, int head_dim, int rope_dims,
                                float freq_base, float eps, cudaStream_t stream,
                                const int32_t* d_pos_start) {
    dim3 grid(n_kv_heads, M);
    attn_kv_norm_rope_store_i8_kernel<<<grid, 32, 0, stream>>>(
        k_in, v_in, k_norm_w, k_cache_i8, k_scale, v_cache_i8, v_scale,
        M, pos_start, d_pos_start, n_kv_heads, head_dim, rope_dims, freq_base, eps);
}

void attn_gqa_gated_i8(const float* q, const int8_t* k_cache_i8, const half* k_scale,
                       const int8_t* v_cache_i8, const half* v_scale,
                       const float* gate, const int32_t* sel_blocks,
                       int n_top_blocks, int kpool, float* out,
                       int M, int pos_start, int n_heads, int n_kv_heads, int head_dim,
                       cudaStream_t stream, const int32_t* d_pos_start) {
    dim3 block(32, n_heads / n_kv_heads);
    dim3 grid(n_kv_heads, M);
    attn_gqa_gated_i8_kernel<<<grid, block, 0, stream>>>(
        q, k_cache_i8, k_scale, v_cache_i8, v_scale, gate, sel_blocks, n_top_blocks, kpool, out,
        M, pos_start, d_pos_start, n_heads, n_kv_heads, head_dim);
}

void qsa_indexer_update_and_select(const float* q_idx_raw, const float* k_idx_raw,
                                   const float* q_norm_w, const float* k_norm_w,
                                   half* k_raw_cache, half* k_pool_cache,
                                   int32_t* sel_blocks,
                                   int M, int pos_start, int n_idx_heads, int idx_dim,
                                   int kpool, int top_k_blocks,
                                   int rope_dims, float freq_base, float eps, cudaStream_t stream,
                                   const int32_t* d_pos_start,
                                   float* d_scores_tmp, int scores_stride) {
    qsa_store_pool_k_kernel<<<1, 32, 0, stream>>>(
        k_idx_raw, k_norm_w, k_raw_cache, k_pool_cache, M, pos_start, d_pos_start, idx_dim, kpool, rope_dims, freq_base, eps);
    if (sel_blocks != nullptr && d_scores_tmp != nullptr) {
        qsa_score_topk_kernel<<<M, dim3(32, 8), 0, stream>>>(
            q_idx_raw, q_norm_w, k_pool_cache, d_scores_tmp, scores_stride, sel_blocks,
            M, pos_start, n_idx_heads, idx_dim, kpool, top_k_blocks, rope_dims, freq_base, eps);
    }
}

void moe_router_topk_and_build_groups(const float* logits,
                                      const LayerRoutedExperts& exps,
                                      ExpertGroupTask* d_groups_out,
                                      int32_t* d_n_groups,
                                      int M, int n_experts, int K,
                                      cudaStream_t stream) {
    dim3 block(32, M);
    moe_router_topk_and_build_groups_kernel<<<1, block, 0, stream>>>(
        logits,
        (const uint8_t*)exps.gate_ptr, (const uint8_t*)exps.up_ptr, (const uint8_t*)exps.down_ptr,
        exps.gate_exp_bytes, exps.up_exp_bytes, exps.down_exp_bytes,
        exps.gate_type, exps.up_type, exps.down_type,
        d_groups_out, d_n_groups, M, n_experts, K);
}

void moe_gate_up_silu_f32(const ExpertGroupTask* d_groups, int max_groups,
                          const int32_t* d_n_groups, const block_q8_1* x_q8,
                          float* inter_f32, int K, int inter, cudaStream_t stream,
                          GGMLType known_gate_type, GGMLType known_up_type) {
    if (max_groups <= 0) return;
    dim3 block(32, 8);
    dim3 grid(inter / 8, max_groups); // 64 x 8 = 512 CTAs at M=1 (3.01 waves on 170 SMs!)
    if (known_gate_type == known_up_type && (K >> 8) >= 4 && (K & 255) == 0) {
        switch (known_gate_type) {
            case GGML_TYPE_IQ2_XS:
                moe_gate_up_silu_f32_typed_kernel<GGML_TYPE_IQ2_XS><<<grid, block, 0, stream>>>(d_groups, max_groups, d_n_groups, x_q8, inter_f32, K, inter);
                return;
            case GGML_TYPE_IQ2_S:
                moe_gate_up_silu_f32_typed_kernel<GGML_TYPE_IQ2_S><<<grid, block, 0, stream>>>(d_groups, max_groups, d_n_groups, x_q8, inter_f32, K, inter);
                return;
            case GGML_TYPE_IQ2_XXS:
                moe_gate_up_silu_f32_typed_kernel<GGML_TYPE_IQ2_XXS><<<grid, block, 0, stream>>>(d_groups, max_groups, d_n_groups, x_q8, inter_f32, K, inter);
                return;
            case GGML_TYPE_IQ3_XXS:
                moe_gate_up_silu_f32_typed_kernel<GGML_TYPE_IQ3_XXS><<<grid, block, 0, stream>>>(d_groups, max_groups, d_n_groups, x_q8, inter_f32, K, inter);
                return;
            case GGML_TYPE_IQ3_S:
                moe_gate_up_silu_f32_typed_kernel<GGML_TYPE_IQ3_S><<<grid, block, 0, stream>>>(d_groups, max_groups, d_n_groups, x_q8, inter_f32, K, inter);
                return;
            case GGML_TYPE_IQ4_XS:
                moe_gate_up_silu_f32_typed_kernel<GGML_TYPE_IQ4_XS><<<grid, block, 0, stream>>>(d_groups, max_groups, d_n_groups, x_q8, inter_f32, K, inter);
                return;
            default: break;
        }
    }
    moe_gate_up_silu_f32_generic_kernel<<<grid, block, 0, stream>>>(
        d_groups, max_groups, d_n_groups, x_q8, inter_f32, K, inter);
}

void moe_down_part_from_f32(const ExpertGroupTask* d_groups, int max_groups,
                            const int32_t* d_n_groups, const float* inter_f32,
                            float* part_out, int inter, int D, int K_experts,
                            cudaStream_t stream, GGMLType known_down_type) {
    if (max_groups <= 0) return;
    dim3 block(32, 8);
    if (inter == 512) {
        dim3 grid32((D + 31) / 32, max_groups); // 64 x 8 = 512 CTAs at M=1 (3.01 waves on 170 SMs!)
        switch (known_down_type) {
            case GGML_TYPE_IQ2_S:
                moe_down_part_from_f32_typed_kernel<GGML_TYPE_IQ2_S><<<grid32, block, 0, stream>>>(d_groups, max_groups, d_n_groups, inter_f32, part_out, D, K_experts);
                return;
            case GGML_TYPE_IQ2_XS:
                moe_down_part_from_f32_typed_kernel<GGML_TYPE_IQ2_XS><<<grid32, block, 0, stream>>>(d_groups, max_groups, d_n_groups, inter_f32, part_out, D, K_experts);
                return;
            case GGML_TYPE_IQ2_XXS:
                moe_down_part_from_f32_typed_kernel<GGML_TYPE_IQ2_XXS><<<grid32, block, 0, stream>>>(d_groups, max_groups, d_n_groups, inter_f32, part_out, D, K_experts);
                return;
            case GGML_TYPE_IQ3_XXS:
                moe_down_part_from_f32_typed_kernel<GGML_TYPE_IQ3_XXS><<<grid32, block, 0, stream>>>(d_groups, max_groups, d_n_groups, inter_f32, part_out, D, K_experts);
                return;
            case GGML_TYPE_IQ3_S:
                moe_down_part_from_f32_typed_kernel<GGML_TYPE_IQ3_S><<<grid32, block, 0, stream>>>(d_groups, max_groups, d_n_groups, inter_f32, part_out, D, K_experts);
                return;
            case GGML_TYPE_IQ4_XS:
                moe_down_part_from_f32_typed_kernel<GGML_TYPE_IQ4_XS><<<grid32, block, 0, stream>>>(d_groups, max_groups, d_n_groups, inter_f32, part_out, D, K_experts);
                return;
            case GGML_TYPE_Q4_K:
                moe_down_part_from_f32_typed_kernel<GGML_TYPE_Q4_K><<<grid32, block, 0, stream>>>(d_groups, max_groups, d_n_groups, inter_f32, part_out, D, K_experts);
                return;
            default: break;
        }
    }
    dim3 grid((D + 7) / 8, max_groups);
    moe_down_part_from_f32_generic_kernel<<<grid, block, 0, stream>>>(
        d_groups, max_groups, d_n_groups, inter_f32, part_out, inter, D, K_experts);
}

void shexp_gate_up_silu_q8_q8_0(const DeviceTensor& W_gate, const DeviceTensor& W_up,
                                const block_q8_1* x_q8, block_q8_1* out_q8,
                                int M, cudaStream_t stream) {
    int K = (int)W_gate.ne0;
    int N = (int)W_gate.ne1;
    const block_q8_0* wg = reinterpret_cast<const block_q8_0*>(W_gate.ptr);
    const block_q8_0* wu = reinterpret_cast<const block_q8_0*>(W_up.ptr);
    dim3 block(32, 8);
    int gx = (N + 31) / 32;
    switch (M) {
        case 1: shexp_gate_up_silu_q8_q8_0_kernel<1, true><<<dim3(gx, 1), block, 0, stream>>>(wg, wu, x_q8, out_q8, M, N, K); break;
        case 2: shexp_gate_up_silu_q8_q8_0_kernel<2, true><<<dim3(gx, 1), block, 0, stream>>>(wg, wu, x_q8, out_q8, M, N, K); break;
        case 3: shexp_gate_up_silu_q8_q8_0_kernel<3, true><<<dim3(gx, 1), block, 0, stream>>>(wg, wu, x_q8, out_q8, M, N, K); break;
        case 4: shexp_gate_up_silu_q8_q8_0_kernel<4, true><<<dim3(gx, 1), block, 0, stream>>>(wg, wu, x_q8, out_q8, M, N, K); break;
        case 5: shexp_gate_up_silu_q8_q8_0_kernel<5, true><<<dim3(gx, 1), block, 0, stream>>>(wg, wu, x_q8, out_q8, M, N, K); break;
        case 6: shexp_gate_up_silu_q8_q8_0_kernel<6, true><<<dim3(gx, 1), block, 0, stream>>>(wg, wu, x_q8, out_q8, M, N, K); break;
        case 7: shexp_gate_up_silu_q8_q8_0_kernel<7, true><<<dim3(gx, 1), block, 0, stream>>>(wg, wu, x_q8, out_q8, M, N, K); break;
        case 8: shexp_gate_up_silu_q8_q8_0_kernel<8, true><<<dim3(gx, 1), block, 0, stream>>>(wg, wu, x_q8, out_q8, M, N, K); break;
        default:
            shexp_gate_up_silu_q8_q8_0_kernel<8, false><<<dim3(gx, (M + 7) / 8), block, 0, stream>>>(wg, wu, x_q8, out_q8, M, N, K);
            break;
    }
}

void silu_mul_q8(const float* gate, const float* up, block_q8_1* out_q8, int n, cudaStream_t stream) {
    int total_blocks = n >> 5;
    dim3 block(32, 8);
    dim3 grid((total_blocks + 7) / 8);
    silu_mul_q8_kernel<<<grid, block, 0, stream>>>(gate, up, out_q8, total_blocks);
}

void moe_reduce_shexp(const float* part_out, const float* sh_out, const float* sh_scalar,
                      float* out, int M, int D, int K_experts, cudaStream_t stream) {
    static const bool use_sm100_v8 = []() {
        cudaFuncAttributes attr{};
        return (cudaFuncGetAttributes(&attr, moe_reduce_shexp_pure_kernel) == cudaSuccess) && (attr.binaryVersion >= 100);
    }();
    int total = use_sm100_v8 ? (M * (D >> 3)) : (M * D);
    moe_reduce_shexp_pure_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        part_out, sh_out, sh_scalar, out, M, D, K_experts);
}

void moe_reduce_shexp_hc_rmsnorm_q8(const float* part_out, const float* sh_out, const float* sh_scalar,
                                    float* res_hc, const float* inject, const float* gamma,
                                    float* out_f32, block_q8_1* out_q8,
                                    int M, int hc, int D, int K_experts, float eps,
                                    cudaStream_t stream) {
    moe_reduce_shexp_hc_rmsnorm_q8_kernel<<<M * hc, 256, 0, stream>>>(
        part_out, sh_out, sh_scalar, res_hc, inject, gamma, out_f32, out_q8,
        M, hc, D, K_experts, eps);
}

void argmax_f32(const float* logits, int32_t* out_ids, int M, int V, cudaStream_t stream) {
    constexpr int N_BLK = 64;
    if (M >= 1 && M <= 8 && V >= 4096 && (V & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u)) {
        static float*   s_part_v = nullptr;
        static int32_t* s_part_i = nullptr;
        if (!s_part_v) {
            CUDA_CHECK(cudaMalloc(&s_part_v, 8 * N_BLK * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&s_part_i, 8 * N_BLK * sizeof(int32_t)));
        }
        argmax_f32_stage1_kernel<<<dim3(N_BLK, M), 256, 0, stream>>>(logits, s_part_v, s_part_i, V, N_BLK);
        argmax_f32_stage2_kernel<<<M, N_BLK, 0, stream>>>(s_part_v, s_part_i, out_ids, N_BLK);
        return;
    }
    argmax_f32_kernel<<<M, 256, 0, stream>>>(logits, out_ids, M, V);
}

} // namespace q4k
