#define Q4K_DEFINE_IQ_DEVICE_TABLES
#include "kernels.cuh"
#include <cuda_fp8.h>
#include <cooperative_groups.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <cfloat>
#include <algorithm>

namespace {

template <typename Kernel>
static inline void ensure_smem_carveout_100(Kernel k) {
    cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}

// Blackwell sm_90+/sm_120 Programmatic Dependent Launch (PDL) primitives:
// Overlaps next kernel's CTA launch & setup with previous kernel's tail wave inside CUDA Graphs!
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define PDL_WAIT()    asm volatile("griddepcontrol.wait;\n" ::: "memory")
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory")
#else
#define PDL_WAIT()    do {} while (0)
#define PDL_TRIGGER() do {} while (0)
#endif

template <typename Kernel, typename... Args>
static inline void launch_pdl(dim3 grid, dim3 block, cudaStream_t stream, Kernel k, Args... args) {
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ void ldg256_na_u32(const void* ptr, uint32_t out[8]) {
    asm volatile(
        "ld.global.nc.L1::no_allocate.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]),
          "=r"(out[4]), "=r"(out[5]), "=r"(out[6]), "=r"(out[7])
        : "l"(ptr));
}
#endif

// PTX lop3.b32 + 3-op signed 6-bit (0..63 -> -32..31) Q6_K 4-weight unpack (3 ALU ops vs 11!)
__device__ __forceinline__ int pack_q6_ptx(uint32_t ql, uint32_t qh_sh, bool hi_nib) {
    uint32_t q_lo = hi_nib ? (ql >> 4) : ql;
    uint32_t hi   = (qh_sh & 0x03030303u) << 4;
    uint32_t v;
    asm("lop3.b32 %0, %1, 0x0F0F0F0F, %2, 0xEA;" : "=r"(v) : "r"(q_lo), "r"(hi));
    return (int)(((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
}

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

// 8-lane (4 floats/lane = 32 floats) vectorized Q8_1 store: 3 XOR shuffles + 1 coalesced uint32_t store!
__device__ __forceinline__ void group8_store_q8_1(float4 v, block_q8_1* dst, int sub8) {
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

// 4-lane (8 floats/lane = 32 floats) vectorized Q8_1 store: 2 XOR shuffles + 1 coalesced uint2 (64-bit) store!
__device__ __forceinline__ void group4_store_q8_1(const float v[8], block_q8_1* dst, int sub4) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    float d = amax / 127.0f;
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q[8];
    int sum_q = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = max(-127, min(127, __float2int_rn(v[i] * inv_d)));
        sum_q += q[i];
    }
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
    sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);
    uint32_t p0 = (uint32_t)(uint8_t)(int8_t)q[0] | ((uint32_t)(uint8_t)(int8_t)q[1] << 8)
                | ((uint32_t)(uint8_t)(int8_t)q[2] << 16) | ((uint32_t)(uint8_t)(int8_t)q[3] << 24);
    uint32_t p1 = (uint32_t)(uint8_t)(int8_t)q[4] | ((uint32_t)(uint8_t)(int8_t)q[5] << 8)
                | ((uint32_t)(uint8_t)(int8_t)q[6] << 16) | ((uint32_t)(uint8_t)(int8_t)q[7] << 24);
    reinterpret_cast<uint2*>(dst->qs)[sub4] = make_uint2(p0, p1);
    if (sub4 == 0) {
        dst->d = d;
        dst->s = d * (float)sum_q;
    }
}

// Inline MXFP8 (e4m3 + ue8m0 block-32) & NVFP4 (e2m1 + ue4m3 block-16) epilogue helpers
// Eliminates standalone mxfp8_quantize / nvfp4_quantize kernel launches across GDN, GQA, PLE, and MoE!
__device__ __forceinline__ void k_ue8m0_scale(float amax, float max_repr, uint8_t& sf_u8, float& inv_scale) {
    if (amax <= 1e-35f) {
        sf_u8     = 1u;
        inv_scale = 0.0f;
        return;
    }
    uint32_t bits = __float_as_uint(amax / max_repr);
    int e = max(1, min(254, (int)((bits + 0x007FFFFFu) >> 23)));
    sf_u8     = (uint8_t)e;
    inv_scale = __uint_as_float((uint32_t)(254 - e) << 23);
}

__device__ __forceinline__ uint8_t k_f32_to_e4m3(float v) {
    __nv_fp8_e4m3 f(v);
    return (uint8_t)f.__x;
}

__device__ __forceinline__ uint16_t k_f32x2_to_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
    return out;
#else
    return (uint16_t)k_f32_to_e4m3(lo) | ((uint16_t)k_f32_to_e4m3(hi) << 8);
#endif
}

__device__ __forceinline__ void k_warp_store_mxfp8(float v, uint32_t* dst_q8, uint8_t* dst_sf, int lane) {
    float amax = warp_reduce_max_abs(v);
    uint8_t sf_b; float inv;
    k_ue8m0_scale(amax, 448.0f, sf_b, inv);
    uint32_t b  = (uint32_t)k_f32_to_e4m3(v * inv);
    uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b, 1);
    uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b, 2);
    uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b, 3);
    if ((lane & 3) == 0) dst_q8[lane >> 2] = b | (b1 << 8) | (b2 << 16) | (b3 << 24);
    if (lane == 0) *dst_sf = sf_b;
}

__device__ __forceinline__ void k_group4_store_mxfp8(const float v[8], uint32_t* dst_q8, uint8_t* dst_sf, int sub4) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    uint8_t sf_b; float inv;
    k_ue8m0_scale(amax, 448.0f, sf_b, inv);
    uint32_t p0 = (uint32_t)k_f32x2_to_e4m3x2(v[0] * inv, v[1] * inv)
                | ((uint32_t)k_f32x2_to_e4m3x2(v[2] * inv, v[3] * inv) << 16);
    uint32_t p1 = (uint32_t)k_f32x2_to_e4m3x2(v[4] * inv, v[5] * inv)
                | ((uint32_t)k_f32x2_to_e4m3x2(v[6] * inv, v[7] * inv) << 16);
    reinterpret_cast<uint2*>(dst_q8)[sub4] = make_uint2(p0, p1);
    if (sub4 == 0) *dst_sf = sf_b;
}

__device__ __forceinline__ uint8_t k_f32x2_to_e2m1x2(float lo, float hi) {
#if defined(Q4K_ENABLE_NVFP4_PTX) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t out;
    asm volatile("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u32.u8 %0, t; }"
                 : "=r"(out) : "f"(lo), "f"(hi));
    return (uint8_t)out;
#else
    auto q1 = [](float x) -> uint8_t {
        uint8_t s = (x < 0.0f) ? 8u : 0u;
        float a = fabsf(x);
        uint8_t c = (a < 0.25f) ? 0 : (a < 0.75f) ? 1 : (a < 1.25f) ? 2 : (a < 1.75f) ? 3
                  : (a < 2.50f) ? 4 : (a < 3.50f) ? 5 : (a < 5.00f) ? 6 : 7;
        return s | c;
    };
    return (uint8_t)(q1(lo) | (q1(hi) << 4));
#endif
}

// 1-warp (32-elem = two 16-elem NVFP4 blocks) inline NVFP4MoEInter epilogue using 2-step tree shuffle!
__device__ __forceinline__ void k_warp_store_nvfp4_inter(
        float v, uint32_t* dst_q4, uint8_t* dst_sf2, float* dst_s, int blk_x, int lane) {
    constexpr float S_GU = 0.03125f;
    float bmax = fabsf(v);
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 8));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 4));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
    __nv_fp8_e4m3 sf_f(fmaxf(0.0f, fminf(448.0f, bmax / (6.0f * S_GU))));
    uint8_t sf_byte = (uint8_t)sf_f.__x;
    float sf_eff = (float)sf_f * S_GU;
    float inv = (sf_eff > 0.0f) ? (1.0f / sf_eff) : 0.0f;

    float v_hi = __shfl_down_sync(0xFFFFFFFFu, v, 1);
    uint32_t w = (uint32_t)k_f32x2_to_e2m1x2(v * inv, v_hi * inv);
    w |= (__shfl_down_sync(0xFFFFFFFFu, w, 2) << 8);
    w |= (__shfl_down_sync(0xFFFFFFFFu, w, 4) << 16);
    if ((lane & 7) == 0) dst_q4[lane >> 3] = w;
    if (lane == 0)  dst_sf2[0] = sf_byte;
    if (lane == 16) dst_sf2[1] = sf_byte;
    if (blk_x == 0 && lane == 0) *dst_s = S_GU;
}

// Streaming (.cs) FP16x4 Gated DeltaNet state load/store + canonical step-boundary rounding
__device__ __forceinline__ float4 ld_gdn_f16x4_cs(const half* p) {
    uint2 u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(u.x), "=r"(u.y) : "l"(p));
#else
    u = *reinterpret_cast<const uint2*>(p);
#endif
    half2 h0, h1;
    memcpy(&h0, &u.x, 4);
    memcpy(&h1, &u.y, 4);
    float2 f0 = __half22float2(h0);
    float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ void st_gdn_f16x4_cs(half* p, float4 sv) {
    half2 h0 = __floats2half2_rn(sv.x, sv.y);
    half2 h1 = __floats2half2_rn(sv.z, sv.w);
    uint2 u;
    memcpy(&u.x, &h0, 4);
    memcpy(&u.y, &h1, 4);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(p), "r"(u.x), "r"(u.y) : "memory");
#else
    *reinterpret_cast<uint2*>(p) = u;
#endif
}

__device__ __forceinline__ void gdn_round_f16_canonical(float4& sv) {
    float2 f0 = __half22float2(__floats2half2_rn(sv.x, sv.y));
    float2 f1 = __half22float2(__floats2half2_rn(sv.z, sv.w));
    sv = make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ float ld_global_cg_f32(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ int2 ld_global_cg_i2(const int2* p) {
    int2 v;
    asm volatile("ld.global.cg.v2.s32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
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

template <int TILE_M>
__device__ __forceinline__ void coop_iq1_s_block_multi(const block_iq1_s& w,
                                                       const block_q8_1* x_base,
                                                       const int32_t* tok_idx, int n_toks,
                                                       int nb_x, int b, int lane, float* acc) {
    int ib = lane >> 2;
    int l  = lane & 3;
    uint16_t qh   = load_u16_u(&w.qh[ib]);
    uint32_t gidx = (uint32_t)w.qs[4 * ib + l] | (((uint32_t)(qh >> (3 * l)) & 7u) << 8);
    uint32_t sel  = __ldg(&C_IQ1S_SEL32[gidx]);
    uint32_t lut  = (qh & 0x8000u) ? 0x0007FFF7u : 0x000901F9u;
    int w0 = (int)__byte_perm(lut, 0u, sel);
    int w1 = (int)__byte_perm(lut, 0u, sel >> 16);
    float dl = half_u16_to_f32(load_u16_u(&w.d)) * (float)(2 * ((qh >> 12) & 7) + 1) * 0.125f;
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < n_toks) {
            const block_q8_1& xb = x_base[(size_t)tok_idx[t] * nb_x + b * 8 + ib];
            const int* xi = reinterpret_cast<const int*>(xb.qs + l * 8);
            int s = dp4a(w0, xi[0], 0);
            s     = dp4a(w1, xi[1], s);
            acc[t] += dl * xb.d * (float)s;
        }
    }
}

template <int TILE_M>
__device__ __forceinline__ void coop_iq1_m_block_multi(const block_iq1_m& w,
                                                       const block_q8_1* x_base,
                                                       const int32_t* tok_idx, int n_toks,
                                                       int nb_x, int b, int lane, float* acc) {
    int ib = lane >> 2;
    int l  = lane & 3;
    uint16_t sc0 = load_u16_u(w.scales + 0), sc1 = load_u16_u(w.scales + 2);
    uint16_t sc2 = load_u16_u(w.scales + 4), sc3 = load_u16_u(w.scales + 6);
    uint16_t d16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
    uint16_t sci = load_u16_u(w.scales + 2 * (ib >> 1));
    int sh_sc = 6 * (ib & 1) + ((l >= 2) ? 3 : 0);
    float dl = half_u16_to_f32(d16) * (float)(2 * ((sci >> sh_sc) & 7) + 1) * 0.125f;

    uint32_t qhb  = w.qh[2 * ib + (l >> 1)];
    uint32_t gidx = (uint32_t)w.qs[4 * ib + l] | (((l & 1) ? (qhb << 4) : (qhb << 8)) & 0x700u);
    uint32_t sel  = __ldg(&C_IQ1S_SEL32[gidx]);
    uint32_t lut  = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? 0x0007FFF7u : 0x000901F9u;
    int w0 = (int)__byte_perm(lut, 0u, sel);
    int w1 = (int)__byte_perm(lut, 0u, sel >> 16);
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (t < n_toks) {
            const block_q8_1& xb = x_base[(size_t)tok_idx[t] * nb_x + b * 8 + ib];
            const int* xi = reinterpret_cast<const int*>(xb.qs + l * 8);
            int s = dp4a(w0, xi[0], 0);
            s     = dp4a(w1, xi[1], s);
            acc[t] += dl * xb.d * (float)s;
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
__device__ __forceinline__ void coop4_iq1_s_dot_from_smem(const block_iq1_s* __restrict__ w_row,
                                                          int b0, int nb_w,
                                                          const SmemBCF<TILE_M>& sm,
                                                          int n_toks, int lane, float* acc) {
    int b  = b0 + (lane >> 3);
    int ib = lane & 7;
    if (b >= nb_w) return;
    const block_iq1_s& w = w_row[b];
    uint16_t qh  = load_u16_u(&w.qh[ib]);
    float db     = half_u16_to_f32(load_u16_u(&w.d)) * (float)(2 * ((qh >> 12) & 7) + 1) * 0.125f;
    uint32_t lut = (qh & 0x8000u) ? 0x0007FFF7u : 0x000901F9u;
    uint32_t q4  = (uint32_t)load_i32_u(w.qs + 4 * ib);

    uint32_t sel0 = __ldg(&C_IQ1S_SEL32[((q4 >>  0) & 0xFFu) | (((uint32_t)(qh >> 0) & 7u) << 8)]);
    uint32_t sel1 = __ldg(&C_IQ1S_SEL32[((q4 >>  8) & 0xFFu) | (((uint32_t)(qh >> 3) & 7u) << 8)]);
    uint32_t sel2 = __ldg(&C_IQ1S_SEL32[((q4 >> 16) & 0xFFu) | (((uint32_t)(qh >> 6) & 7u) << 8)]);
    uint32_t sel3 = __ldg(&C_IQ1S_SEL32[((q4 >> 24) & 0xFFu) | (((uint32_t)(qh >> 9) & 7u) << 8)]);

    int wl0 = (int)__byte_perm(lut, 0u, sel0), wl1 = (int)__byte_perm(lut, 0u, sel0 >> 16);
    int wl2 = (int)__byte_perm(lut, 0u, sel1), wl3 = (int)__byte_perm(lut, 0u, sel1 >> 16);
    int wh0 = (int)__byte_perm(lut, 0u, sel2), wh1 = (int)__byte_perm(lut, 0u, sel2 >> 16);
    int wh2 = (int)__byte_perm(lut, 0u, sel3), wh3 = (int)__byte_perm(lut, 0u, sel3 >> 16);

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
__device__ __forceinline__ void coop4_iq1_m_dot_from_smem(const block_iq1_m* __restrict__ w_row,
                                                          int b0, int nb_w,
                                                          const SmemBCF<TILE_M>& sm,
                                                          int n_toks, int lane, float* acc) {
    int b  = b0 + (lane >> 3);
    int ib = lane & 7;
    if (b >= nb_w) return;
    const block_iq1_m& w = w_row[b];
    uint16_t sc0 = load_u16_u(w.scales + 0), sc1 = load_u16_u(w.scales + 2);
    uint16_t sc2 = load_u16_u(w.scales + 4), sc3 = load_u16_u(w.scales + 6);
    uint16_t d16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
    float d      = half_u16_to_f32(d16) * 0.125f;
    uint16_t sci = load_u16_u(w.scales + 2 * (ib >> 1));
    int sh_sc    = 6 * (ib & 1);
    float db0    = d * (float)(2 * ((sci >> (sh_sc + 0)) & 7) + 1);
    float db1    = d * (float)(2 * ((sci >> (sh_sc + 3)) & 7) + 1);

    uint32_t q4  = (uint32_t)load_i32_u(w.qs + 4 * ib);
    uint16_t qh2 = load_u16_u(w.qh + 2 * ib);
    uint32_t qh0 = qh2 & 0xFFu, qh1 = qh2 >> 8;

    uint32_t sel0 = __ldg(&C_IQ1S_SEL32[((q4 >>  0) & 0xFFu) | ((qh0 << 8) & 0x700u)]);
    uint32_t sel1 = __ldg(&C_IQ1S_SEL32[((q4 >>  8) & 0xFFu) | ((qh0 << 4) & 0x700u)]);
    uint32_t sel2 = __ldg(&C_IQ1S_SEL32[((q4 >> 16) & 0xFFu) | ((qh1 << 8) & 0x700u)]);
    uint32_t sel3 = __ldg(&C_IQ1S_SEL32[((q4 >> 24) & 0xFFu) | ((qh1 << 4) & 0x700u)]);

    uint32_t lut0 = (qh0 & 0x08u) ? 0x0007FFF7u : 0x000901F9u;
    uint32_t lut1 = (qh0 & 0x80u) ? 0x0007FFF7u : 0x000901F9u;
    uint32_t lut2 = (qh1 & 0x08u) ? 0x0007FFF7u : 0x000901F9u;
    uint32_t lut3 = (qh1 & 0x80u) ? 0x0007FFF7u : 0x000901F9u;

    int wl0 = (int)__byte_perm(lut0, 0u, sel0), wl1 = (int)__byte_perm(lut0, 0u, sel0 >> 16);
    int wl2 = (int)__byte_perm(lut1, 0u, sel1), wl3 = (int)__byte_perm(lut1, 0u, sel1 >> 16);
    int wh0 = (int)__byte_perm(lut2, 0u, sel2), wh1 = (int)__byte_perm(lut2, 0u, sel2 >> 16);
    int wh2 = (int)__byte_perm(lut3, 0u, sel3), wh3 = (int)__byte_perm(lut3, 0u, sel3 >> 16);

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

// Zero-extra-VRAM Aligned SOA Q6_K helper: 2x LDG.128 (ql + qh) instead of 16x LDG.16!
template <int TILE_M, bool EXACT_M>
__device__ __forceinline__ void coop4_q6_K_soa_smem(const uint8_t* __restrict__ W_ql,
                                                    const uint8_t* __restrict__ W_qh,
                                                    const int8_t*  __restrict__ W_sc,
                                                    const uint16_t* __restrict__ W_d,
                                                    int row, int nb_w,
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
            size_t bi = (size_t)row * nb_w + b;
            float d_blk = half_u16_to_f32(__ldg(W_d + bi));
            uint4 qlv = __ldg(reinterpret_cast<const uint4*>(W_ql + bi * 128 + half_i * 64 + p1 * 32 + boff));
            uint4 qhv = __ldg(reinterpret_cast<const uint4*>(W_qh + bi * 64  + half_i * 32 + boff));
            {
                float d0 = d_blk * (float)__ldg(W_sc + bi * 16 + ib0 * 2 + half16);
                int w0 = pack_q6_ptx(qlv.x, qhv.x >> sh0, false);
                int w1 = pack_q6_ptx(qlv.y, qhv.y >> sh0, false);
                int w2 = pack_q6_ptx(qlv.z, qhv.z >> sh0, false);
                int w3 = pack_q6_ptx(qlv.w, qhv.w >> sh0, false);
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
                float d1 = d_blk * (float)__ldg(W_sc + bi * 16 + ib1 * 2 + half16);
                int w0 = pack_q6_ptx(qlv.x, qhv.x >> sh1, true);
                int w1 = pack_q6_ptx(qlv.y, qhv.y >> sh1, true);
                int w2 = pack_q6_ptx(qlv.z, qhv.z >> sh1, true);
                int w3 = pack_q6_ptx(qlv.w, qhv.w >> sh1, true);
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

// Zero-divergence, 0-extra-VRAM Aligned SOA Q8_0 helper (1x LDG.128 + 1x LDG.16, 0 funnelshifts!)
template <int TILE_M, bool EXACT_M>
__device__ __forceinline__ void coop16_q8_0_soa_smem(const int8_t* __restrict__ qs_row,
                                                     const uint16_t* __restrict__ d_row,
                                                     int nb_x,
                                                     const block_q8_1* __restrict__ X,
                                                     const int32_t* tok_idx,
                                                     SmemBCF_Q8<TILE_M>& sm,
                                                     int n_toks, int lane, int tid, int nthreads,
                                                     bool row_valid, float* acc) {
    int b_off  = lane >> 1;
    int half16 = lane & 1;
    int tot    = n_toks << 5;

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
            float wd = half_u16_to_f32(__ldg(d_row + bi));
            int4  wq = __ldg(reinterpret_cast<const int4*>(qs_row + (size_t)bi * 32 + half16 * 16));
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

template <int TILE_M, bool EXACT_M>
__global__ void __launch_bounds__(128, 4) matmul_q8_0_splitk_soa_kernel(const int8_t* __restrict__ W_qs,
                                                                        const uint16_t* __restrict__ W_d,
                                                                        const block_q8_1* __restrict__ X,
                                                                        float* __restrict__ Y,
                                                                        int M, int N, int K) {
    int row = blockIdx.x;
    if (row >= N) return;
    int m_base = blockIdx.y * TILE_M;
    int lane   = threadIdx.x;
    int ks     = threadIdx.y;
    int n_toks = EXACT_M ? TILE_M : min(TILE_M, M - m_base);
    int nb_x   = K >> 5;
    int b_off  = lane >> 1;
    int half16 = lane & 1;

    const int8_t*   qs_row = W_qs + (size_t)row * K;
    const uint16_t* d_row  = W_d  + (size_t)row * nb_x;
    float acc[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    PDL_WAIT();
    for (int b0 = ks * 16; b0 < nb_x; b0 += 64) {
        int bi = b0 + b_off;
        if (bi < nb_x) {
            float wd = half_u16_to_f32(__ldg(d_row + bi));
            int4  wq = __ldg(reinterpret_cast<const int4*>(qs_row + (size_t)bi * 32 + half16 * 16));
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
    PDL_TRIGGER();
    if (ks == 0 && lane < n_toks) {
        Y[(size_t)(m_base + lane) * N + row] =
            s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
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
    PDL_WAIT();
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
    PDL_TRIGGER();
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
    PDL_WAIT();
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
    PDL_TRIGGER();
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

    PDL_WAIT();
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
    PDL_TRIGGER();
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

    PDL_WAIT();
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
    } else if constexpr (WTYPE == GGML_TYPE_IQ1_S) {
        if (nb_w >= 4) {
            __shared__ SmemBCF<TILE_M> sm;
            const block_iq1_s* w_row = reinterpret_cast<const block_iq1_s*>(W) + (size_t)row * nb_w;
            for (int b0 = 0; b0 < nb_w; b0 += 4) {
                load_x4_bcf_iq4xs<TILE_M>(X, tok_idx, sm, n_toks, nb_x, b0, nb_w, tid, nthreads);
                __syncthreads();
                if (row_valid) coop4_iq1_s_dot_from_smem<TILE_M, EXACT_M>(w_row, b0, nb_w, sm, n_toks, lane, acc);
                __syncthreads();
            }
        } else {
            if (!row_valid) return;
            const block_iq1_s* w_row = reinterpret_cast<const block_iq1_s*>(W) + (size_t)row * nb_w;
            for (int b = 0; b < nb_w; ++b) coop_iq1_s_block_multi<TILE_M>(w_row[b], X, tok_idx, n_toks, nb_x, b, lane, acc);
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ1_M) {
        if (nb_w >= 4) {
            __shared__ SmemBCF<TILE_M> sm;
            const block_iq1_m* w_row = reinterpret_cast<const block_iq1_m*>(W) + (size_t)row * nb_w;
            for (int b0 = 0; b0 < nb_w; b0 += 4) {
                load_x4_bcf_iq4xs<TILE_M>(X, tok_idx, sm, n_toks, nb_x, b0, nb_w, tid, nthreads);
                __syncthreads();
                if (row_valid) coop4_iq1_m_dot_from_smem<TILE_M, EXACT_M>(w_row, b0, nb_w, sm, n_toks, lane, acc);
                __syncthreads();
            }
        } else {
            if (!row_valid) return;
            const block_iq1_m* w_row = reinterpret_cast<const block_iq1_m*>(W) + (size_t)row * nb_w;
            for (int b = 0; b < nb_w; ++b) coop_iq1_m_block_multi<TILE_M>(w_row[b], X, tok_idx, n_toks, nb_x, b, lane, acc);
        }
    }

    if (!row_valid) return;
    PDL_TRIGGER();
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (EXACT_M || t < n_toks) {
            float res = warp_reduce_sum(acc[t]);
            if (lane == 0) Y[(size_t)(m_base + t) * N + row] = res;
        }
    }
}

// Aligned SOA 4-row & 8-row Quantized Linear Kernels for Q8_0 and Q6_K (0 extra VRAM, LDG.128, PDL!)
template <GGMLType WTYPE, int NROWS, int TILE_M, bool EXACT_M>
__global__ void __launch_bounds__(NROWS * 32, 4) matmul_q8_soa_kernel(
        const uint8_t* __restrict__ W,
        const block_q8_1* __restrict__ X,
        float* __restrict__ Y,
        int M, int N, int K) {
    int row = blockIdx.x * NROWS + threadIdx.y;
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

    PDL_WAIT();
    if constexpr (WTYPE == GGML_TYPE_Q8_0) {
        __shared__ SmemBCF_Q8<TILE_M> sm_q8;
        const int8_t*   qs_row = reinterpret_cast<const int8_t*>(W) + (size_t)row * K;
        const uint16_t* d_row  = reinterpret_cast<const uint16_t*>(W + (size_t)N * K) + (size_t)row * nb_x;
        coop16_q8_0_soa_smem<TILE_M, EXACT_M>(qs_row, d_row, nb_x, X, tok_idx, sm_q8, n_toks, lane, tid, NROWS * 32, row_valid, acc);
    } else if constexpr (WTYPE == GGML_TYPE_Q6_K) {
        __shared__ SmemBCF<TILE_M> sm;
        size_t tot = (size_t)N * nb_w;
        const uint8_t*  W_ql = W;
        const uint8_t*  W_qh = W_ql + tot * 128;
        const int8_t*   W_sc = reinterpret_cast<const int8_t*>(W_qh + tot * 64);
        const uint16_t* W_d  = reinterpret_cast<const uint16_t*>(W_sc + tot * 16);
        coop4_q6_K_soa_smem<TILE_M, EXACT_M>(W_ql, W_qh, W_sc, W_d, row, nb_w, X, tok_idx, sm, n_toks, nb_x, lane, tid, NROWS * 32, row_valid, acc);
    }

    if (!row_valid) return;
    PDL_TRIGGER();
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (EXACT_M || t < n_toks) {
            float res = warp_reduce_sum(acc[t]);
            if (lane == 0) Y[(size_t)(m_base + t) * N + row] = res;
        }
    }
}

// Zero-Divergence SOA Q8_0 HC Down + Scale + SiLU + Inject (1x LDG.128 + 1x LDG.16, PDL!)
template <int TILE_M, bool EXACT_M>
__global__ void __launch_bounds__(256, 2) hc_down_silu_inject_q8_0_soa_kernel(
        const int8_t* __restrict__ W_qs,
        const uint16_t* __restrict__ W_d,
        const block_q8_1* __restrict__ X,
        float* __restrict__ lo_f32,
        float* __restrict__ inject_out,
        int M, int N, int K, int lr, int hc, float scale) {
    int row = blockIdx.x;
    if (row >= N) return;
    int m_base = blockIdx.y * TILE_M;
    int lane   = threadIdx.x;
    int ks     = threadIdx.y; // 0..7
    int n_toks = EXACT_M ? TILE_M : min(TILE_M, M - m_base);
    int nb_x   = K >> 5;
    int b_off  = lane >> 1;
    int half16 = lane & 1;

    const int8_t*   qs_row = W_qs + (size_t)row * K;
    const uint16_t* d_row  = W_d  + (size_t)row * nb_x;
    float acc[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    PDL_WAIT();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if (nb_x == 256) {
        // Blackwell LDG.256 zero-loop: 1 full 32B Q8_0 block per thread (256 threads = all 8,192 elems!)
        int bi = ks * 32 + lane;
        uint32_t wq[8];
        ldg256_na_u32(qs_row + (size_t)bi * 32, wq);
        float wd = half_u16_to_f32(__ldg(d_row + bi));
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            if (EXACT_M || t < n_toks) {
                const block_q8_1& xb = X[(size_t)(m_base + t) * 256 + bi];
                const int2* xp = reinterpret_cast<const int2*>(xb.qs);
                int2 x0 = __ldg(xp + 0), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
                int s = dp4a((int)wq[0], x0.x, 0); s = dp4a((int)wq[1], x0.y, s);
                s     = dp4a((int)wq[2], x1.x, s); s = dp4a((int)wq[3], x1.y, s);
                s     = dp4a((int)wq[4], x2.x, s); s = dp4a((int)wq[5], x2.y, s);
                s     = dp4a((int)wq[6], x3.x, s); s = dp4a((int)wq[7], x3.y, s);
                acc[t] = wd * __ldg(&xb.d) * (float)s;
            }
        }
    } else
#endif
    for (int b0 = ks * 16; b0 < nb_x; b0 += 128) {
        int bi = b0 + b_off;
        if (bi < nb_x) {
            float wd = half_u16_to_f32(__ldg(d_row + bi));
            int4  wq = __ldg(reinterpret_cast<const int4*>(qs_row + (size_t)bi * 32 + half16 * 16));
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
    PDL_TRIGGER();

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

// 4-CTA/Token x 512-Thread (16 warps, 1 float4/thread = ZERO loop!) Vectorized HC Post-Combine + RMSNorm + Q8_1
// Launches 4*M CTAs (1 per HC stream), 100% LDG.128/STG.128 + hoisted hc_w + packed uint32_t Q8_1 stores!
__global__ void __launch_bounds__(512, 2) hc_post_combine_rmsnorm_q8_512_kernel(
        float* __restrict__ res_hc,
        const float* __restrict__ block_out,
        const float* __restrict__ inject,
        const float* __restrict__ gamma,
        float* __restrict__ out_f32,
        block_q8_1* __restrict__ out_q8,
        float eps) {
    constexpr int D4 = 512; // 2048 / 4
    constexpr int NB = 64;
    int c    = blockIdx.x; // 0..3
    int m    = blockIdx.y; // 0..M-1
    int tid  = threadIdx.x; // 0..511
    int warp = tid >> 5;    // 0..15
    int lane = tid & 31;
    int sub8 = lane & 7;
    int blk  = warp * 4 + (lane >> 3); // 0..63

    PDL_WAIT();
    float w = 0.0f;
    if (lane == 0) w = 2.0f / (1.0f + expf(-__ldg(inject + m * 4 + c)));
    w = __shfl_sync(0xFFFFFFFFu, w, 0);

    int row = m * 4 + c;
    float4*       rr4 = reinterpret_cast<float4*>(res_hc) + (size_t)row * D4;
    const float4* bo4 = reinterpret_cast<const float4*>(block_out) + (size_t)m * D4;
    const float4* gr4 = reinterpret_cast<const float4*>(gamma) + (size_t)c * D4;

    float4 r = rr4[tid];
    float4 b = __ldg(bo4 + tid);
    float4 x = make_float4(r.x + b.x * w, r.y + b.y * w, r.z + b.z * w, r.w + b.w * w);
    rr4[tid] = x;

    float s2 = warp_reduce_sum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
    __shared__ float smem[16];
    if (lane == 0) smem[warp] = s2;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 16) ? smem[lane] : 0.0f;
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0) smem[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float sc = smem[0];

    float4 g = __ldg(gr4 + tid);
    float4 y = make_float4(x.x * sc * g.x, x.y * sc * g.y, x.z * sc * g.z, x.w * sc * g.w);
    PDL_TRIGGER();
    if (out_f32) {
        reinterpret_cast<float4*>(out_f32)[(size_t)row * D4 + tid] = y;
    }
    group8_store_q8_1(y, &out_q8[(size_t)row * NB + blk], sub8);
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

    PDL_WAIT();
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

    PDL_TRIGGER();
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
        const float*   __restrict__ normed,
        const float*   __restrict__ gated,
        const half*    __restrict__ conv_w,
        float*         __restrict__ conv_state,    // [hist, C]
        const float*   __restrict__ conv_state_in, // optional double-buffer read [hist, C]
        float*         __restrict__ hidden,        // [M, C]
        const int32_t* __restrict__ d_M_actual,
        int M_in, int C, int K, int dil) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int M = d_M_actual ? min(M_in, max(0, *d_M_actual)) : M_in;

    int hist = (K - 1) * dil; // 9 for K=4, dil=3
    float w[8];
    for (int k = 0; k < K; ++k) {
        w[k] = __half2float(conv_w[(size_t)c * K + k]);
    }
    const float* cs_src = conv_state_in ? conv_state_in : conv_state;
    // Load local ring of history into registers (hist <= 16)
    float hbuf[16];
    for (int i = 0; i < hist; ++i) {
        hbuf[i] = cs_src[(size_t)i * C + c];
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

    PDL_WAIT();
    float v0 = x[0  + lane], v1 = x[32 + lane], v2 = x[64 + lane], v3 = x[96 + lane];
    float sum2 = warp_reduce_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3);
    float inv = rsqrtf(sum2 / 128.0f + eps);

    PDL_TRIGGER();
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

// Fused 1-Launch Full-Attention Q Split+Norm+RoPE + KV Norm+RoPE+INT8 Store + Optional QSA Store+Pool!
// Deletes 20 launches/step across 10 Full-Attention layers and supports zero-sync d_M_actual & strided [wk;wv;wk_idx;wq_idx]!
__global__ void attn_qkv_idx_prep_kernel(
        const float*   __restrict__ q_full,
        const float*   __restrict__ q_norm_w,
        float*         __restrict__ q_out,
        float*         __restrict__ gate_out,
        const float*   __restrict__ k_in,
        const float*   __restrict__ v_in,
        int                         kv_stride,
        const float*   __restrict__ k_norm_w,
        int8_t*        __restrict__ k_cache_i8,
        half*          __restrict__ k_scale,
        int8_t*        __restrict__ v_cache_i8,
        half*          __restrict__ v_scale,
        const float*   __restrict__ k_idx_raw,
        int                         k_idx_stride,
        const float*   __restrict__ idx_k_norm_w,
        half*          __restrict__ k_raw_cache,
        half*          __restrict__ k_pool_cache,
        int M, int pos_start_val, const int32_t* __restrict__ d_pos_start,
        const int32_t* __restrict__ d_M_actual,
        int n_heads, int n_kv_heads, int head_dim,
        int idx_dim, int kpool, int rope_dims, float freq_base, float eps) {
    int bx   = blockIdx.x;
    int m    = blockIdx.y;
    int lane = threadIdx.x;
    int M_act = d_M_actual ? min(M, max(0, *d_M_actual)) : M;
    int pos_start = d_pos_start ? *d_pos_start : pos_start_val;

    PDL_WAIT();
    if (bx < n_heads) {
        if (m >= M_act) return;
        int h = bx;
        const float* src_q = q_full + ((size_t)m * n_heads + h) * (2 * head_dim);
        const float* src_g = src_q + head_dim;
        float* dst_q = q_out + ((size_t)m * n_heads + h) * head_dim;
        float* dst_g = gate_out + ((size_t)m * n_heads + h) * head_dim;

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
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane + i * 32;
            qv[i] = qv[i] * inv * q_norm_w[d];
        }
        int half_r = rope_dims / 2;
        if (lane < half_r) {
            float freq = powf(freq_base, -2.0f * (float)lane / (float)rope_dims);
            float ang  = (float)(pos_start + m) * freq;
            float c = cosf(ang), s = sinf(ang);
            float x0 = qv[0], x1 = qv[1];
            qv[0] = x0 * c - x1 * s;
            qv[1] = x0 * s + x1 * c;
        }
        PDL_TRIGGER();
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst_q[lane + i * 32] = qv[i];
        return;
    }

    if (bx < n_heads + n_kv_heads) {
        if (m >= M_act) return;
        int h = bx - n_heads;
        int pos = pos_start + m;
        int kvs = (kv_stride > 0) ? kv_stride : (n_kv_heads * head_dim);
        const float* src_k = k_in + (size_t)m * kvs + (size_t)h * head_dim;
        const float* src_v = v_in + (size_t)m * kvs + (size_t)h * head_dim;
        int8_t* dst_k = k_cache_i8 + ((size_t)pos * n_kv_heads + h) * head_dim;
        int8_t* dst_v = v_cache_i8 + ((size_t)pos * n_kv_heads + h) * head_dim;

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
            float ang  = (float)pos * freq;
            float c = cosf(ang), s = sinf(ang);
            float x0 = kv[0], x1 = kv[1];
            kv[0] = x0 * c - x1 * s;
            kv[1] = x0 * s + x1 * c;
        }
        float kamax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) kamax = fmaxf(kamax, fabsf(kv[i]));
        kamax = warp_reduce_max(kamax);
        float kd = kamax / 127.0f, vd = vamax / 127.0f;
        float inv_kd = (kamax > 0.0f) ? (127.0f / kamax) : 0.0f;
        float inv_vd = (vamax > 0.0f) ? (127.0f / vamax) : 0.0f;
        PDL_TRIGGER();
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
        return;
    }

    // bx == n_heads + n_kv_heads: sequential QSA raw-K store + completed-block pooling on m == 0
    if (m == 0 && k_idx_raw != nullptr && k_raw_cache != nullptr && k_pool_cache != nullptr) {
        int kis = (k_idx_stride > 0) ? k_idx_stride : idx_dim;
        for (int tm = 0; tm < M_act; ++tm) {
            int pos = pos_start + tm;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int d = lane + i * 32;
                k_raw_cache[(size_t)pos * idx_dim + d] = __float2half(k_idx_raw[(size_t)tm * kis + d]);
            }
            __syncwarp();
            if ((pos % kpool) == (kpool - 1)) {
                int b  = pos / kpool;
                int p0 = b * kpool;
                float kv[4] = {0, 0, 0, 0};
                for (int k = 0; k < kpool; ++k) {
                    const half* rk = k_raw_cache + (size_t)(p0 + k) * idx_dim;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) kv[i] += __half2float(rk[lane + i * 32]);
                }
                float inv_k = 1.0f / (float)kpool;
                float sum2  = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) { kv[i] *= inv_k; sum2 += kv[i] * kv[i]; }
                sum2 = warp_reduce_sum(sum2);
                float inv = rsqrtf(sum2 / (float)idx_dim + eps);
                #pragma unroll
                for (int i = 0; i < 4; ++i) kv[i] = kv[i] * inv * idx_k_norm_w[lane + i * 32];
                if (lane < rope_dims / 2) {
                    float freq = powf(freq_base, -2.0f * (float)lane / (float)rope_dims);
                    float ang  = (float)p0 * freq;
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
        PDL_TRIGGER();
    }
}

// 8-Warp Split-KV FlashDecoding GQA Attention (ZERO inner barriers + inline Q8_1 / MXFP8 epilogue!)
__global__ void __launch_bounds__(256, 2) attn_gqa_gated_i8_kernel(
                                         const float* __restrict__ q,
                                         const int8_t* __restrict__ k_cache_i8,
                                         const half*   __restrict__ k_scale,
                                         const int8_t* __restrict__ v_cache_i8,
                                         const half*   __restrict__ v_scale,
                                         const float*  __restrict__ gate,
                                         const int32_t* __restrict__ sel_blocks,
                                         int n_top_blocks, int kpool,
                                         float* __restrict__ out,
                                         block_q8_1* __restrict__ out_q8,
                                         uint32_t* __restrict__ out_mxq,
                                         uint8_t*  __restrict__ out_mxs,
                                         int M, int pos_start_val, const int32_t* __restrict__ d_pos_start,
                                         const int32_t* __restrict__ d_M_actual,
                                         int n_heads, int n_kv_heads, int head_dim) {
    int h = blockIdx.x;
    int m = blockIdx.y;
    if (h >= n_heads) return;
    int M_act = d_M_actual ? min(M, max(0, *d_M_actual)) : M;
    if (m >= M_act) {
        if (out_mxs && threadIdx.y == 0 && threadIdx.x < 8) {
            out_mxs[((size_t)m * n_heads + h) * 8 + threadIdx.x] = 0u;
        }
        return;
    }

    int gqa_ratio = n_heads / n_kv_heads; // 8
    int kvh  = h / gqa_ratio;
    int warp = threadIdx.y; // 0..7 (8-way Split-KV over seq_len!)
    int lane = threadIdx.x; // 0..31 (8 dims/lane = 256 dims)

    int cur_pos = (d_pos_start ? *d_pos_start : pos_start_val) + m;
    int seq_len = cur_pos + 1;

    __shared__ int   s_q0[32];
    __shared__ int   s_q1[32];
    __shared__ float s_qd;
    __shared__ float s_max[8];
    __shared__ float s_sum[8];
    __shared__ float s_acc[8][256];

    PDL_WAIT();
    // Warp 0 quantizes Q_h [256] once into SMEM for all 8 Split-KV warps
    if (warp == 0) {
        const float* q_ptr = q + ((size_t)m * n_heads + h) * head_dim;
        float qf[8];
        float qamax = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
        ldg256_f32(q_ptr + lane * 8, qf);
        #pragma unroll
        for (int i = 0; i < 8; ++i) qamax = fmaxf(qamax, fabsf(qf[i]));
#else
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            qf[i] = __ldg(q_ptr + lane * 8 + i);
            qamax = fmaxf(qamax, fabsf(qf[i]));
        }
#endif
        qamax = warp_reduce_max_abs(qamax);
        float qd_v = (qamax / 127.0f) * rsqrtf((float)head_dim);
        float inv_qd = (qamax > 0.0f) ? (127.0f / qamax) : 0.0f;
        int qi0 = 0, qi1 = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int8_t v0 = (int8_t)max(-127, min(127, __float2int_rn(qf[k]     * inv_qd)));
            int8_t v1 = (int8_t)max(-127, min(127, __float2int_rn(qf[4 + k] * inv_qd)));
            qi0 |= ((int)(uint8_t)v0 << (8 * k));
            qi1 |= ((int)(uint8_t)v1 << (8 * k));
        }
        s_q0[lane] = qi0;
        s_q1[lane] = qi1;
        if (lane == 0) s_qd = qd_v;
    }
    __syncthreads();

    int   q_i32_0 = s_q0[lane];
    int   q_i32_1 = s_q1[lane];
    float qd      = s_qd;

    float max_l = -FLT_MAX;
    float sum_e = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    auto attend_pos = [&](int p) {
        size_t kv_row = (size_t)p * n_kv_heads + kvh;
        const int2 kv_k = __ldg(reinterpret_cast<const int2*>(k_cache_i8 + kv_row * 256 + lane * 8));
        const int2 kv_v = __ldg(reinterpret_cast<const int2*>(v_cache_i8 + kv_row * 256 + lane * 8));
        float ks = __half2float(__ldg(&k_scale[kv_row]));
        float vs = __half2float(__ldg(&v_scale[kv_row]));

        int idot = dp4a(q_i32_0, kv_k.x, 0);
        idot     = dp4a(q_i32_1, kv_k.y, idot);
        float dot = (float)warp_reduce_sum_i32(idot) * (qd * ks);

        float new_max = fmaxf(max_l, dot);
        float alpha = (sum_e == 0.0f) ? 0.0f : expf(max_l - new_max);
        float w = expf(dot - new_max);
        sum_e = sum_e * alpha + w;
        float wv = w * vs;

        int vx = kv_v.x, vy = kv_v.y;
        acc[0] = acc[0] * alpha + wv * (float)(int8_t)(uint8_t)(vx);
        acc[1] = acc[1] * alpha + wv * (float)(int8_t)(uint8_t)(vx >> 8);
        acc[2] = acc[2] * alpha + wv * (float)(int8_t)(uint8_t)(vx >> 16);
        acc[3] = acc[3] * alpha + wv * (float)(int8_t)(uint8_t)(vx >> 24);
        acc[4] = acc[4] * alpha + wv * (float)(int8_t)(uint8_t)(vy);
        acc[5] = acc[5] * alpha + wv * (float)(int8_t)(uint8_t)(vy >> 8);
        acc[6] = acc[6] * alpha + wv * (float)(int8_t)(uint8_t)(vy >> 16);
        acc[7] = acc[7] * alpha + wv * (float)(int8_t)(uint8_t)(vy >> 24);
        max_l = new_max;
    };

    if (sel_blocks == nullptr) {
        for (int p = warp; p < seq_len; p += 8) attend_pos(p);
    } else {
        const int32_t* blks = sel_blocks + (size_t)m * n_top_blocks;
        int n_blk_pos  = n_top_blocks * kpool;
        int tail_start = (seq_len / kpool) * kpool;
        int total_pos  = n_blk_pos + (seq_len - tail_start);
        for (int idx = warp; idx < total_pos; idx += 8) {
            int p;
            if (idx < n_blk_pos) {
                int bi = idx / kpool;
                int b  = blks[bi];
                if (b < 0) continue;
                p = b * kpool + (idx - bi * kpool);
                if (p >= seq_len) continue;
            } else {
                p = tail_start + (idx - n_blk_pos);
            }
            attend_pos(p);
        }
    }

    if (lane == 0) {
        s_max[warp] = max_l;
        s_sum[warp] = sum_e;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_acc[warp][lane * 8 + i] = acc[i];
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
        float inv_s = (tot_sum > 0.0f) ? (1.0f / tot_sum) : 0.0f;

        const float* g_ptr = gate + ((size_t)m * n_heads + h) * head_dim;
        float gv[8], ov[8];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
        ldg256_f32(g_ptr + lane * 8, gv);
#else
        #pragma unroll
        for (int i = 0; i < 8; ++i) gv[i] = __ldg(g_ptr + lane * 8 + i);
#endif
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float comb = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) comb += s_acc[w][lane * 8 + i] * wsc[w];
            float sig = 1.0f / (1.0f + expf(-gv[i]));
            ov[i] = comb * inv_s * sig;
        }
        if (out) {
            float* o_ptr = out + ((size_t)m * n_heads + h) * head_dim;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            stg256_f32(o_ptr + lane * 8, ov);
#else
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_ptr[lane * 8 + i] = ov[i];
#endif
        }
        PDL_TRIGGER();
        if (out_q8) {
            block_q8_1* qb = out_q8 + ((size_t)m * n_heads + h) * 8 + (lane >> 2);
            group4_store_q8_1(ov, qb, lane & 3);
        }
        if (out_mxq && out_mxs) {
            size_t blk_idx = ((size_t)m * n_heads + h) * 8 + (lane >> 2);
            k_group4_store_mxfp8(ov, out_mxq + blk_idx * 8, out_mxs + blk_idx, lane & 3);
        }
    }
}

// QSA Indexer key store + pooling kernel
__global__ void qsa_store_pool_k_kernel(const float* __restrict__ k_idx_raw,
                                        int          k_idx_stride,
                                        const float* __restrict__ k_norm_w,
                                        half* __restrict__ k_raw_cache,
                                        half* __restrict__ k_pool_cache,
                                        int M, int pos_start_val, const int32_t* __restrict__ d_pos_start,
                                        const int32_t* __restrict__ d_M_actual,
                                        int idx_dim,
                                        int kpool, int rope_dims,
                                        float freq_base, float eps) {
    int lane = threadIdx.x; // 0..31, 4 dims/lane = 128
    int pos_start = d_pos_start ? *d_pos_start : pos_start_val;
    int M_act = d_M_actual ? min(M, max(0, *d_M_actual)) : M;
    int kis = (k_idx_stride > 0) ? k_idx_stride : idx_dim;
    for (int m = 0; m < M_act; ++m) {
        int pos = pos_start + m;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = lane + i * 32;
            k_raw_cache[(size_t)pos * idx_dim + d] = __float2half(k_idx_raw[(size_t)m * kis + d]);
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
                                      int          q_idx_stride,
                                      const float* __restrict__ q_norm_w,
                                      const half*  __restrict__ k_pool_cache,
                                      float*       __restrict__ scores_buf,
                                      int          scores_stride,
                                      int32_t*     __restrict__ sel_blocks,
                                      int M, int pos_start_val, const int32_t* __restrict__ d_pos_start,
                                      const int32_t* __restrict__ d_M_actual,
                                      int n_idx_heads, int idx_dim,
                                      int kpool, int top_k_blocks,
                                      int rope_dims, float freq_base, float eps) {
    int m = blockIdx.x;
    int M_act = d_M_actual ? min(M, max(0, *d_M_actual)) : M;
    if (m >= M_act) return;
    int lane = threadIdx.x;        // 0..31
    int warp = threadIdx.y;        // 0..7
    int tid  = warp * 32 + lane;   // 0..255
    int pos = (d_pos_start ? *d_pos_start : pos_start_val) + m;
    int n_blocks = (pos + 1) / kpool;
    int qis = (q_idx_stride > 0) ? q_idx_stride : (n_idx_heads * idx_dim);

    // 1. Warp 0 norms + RoPEs all 4 indexer query heads into shared memory [4, 128]
    __shared__ float sq[4 * 128];
    if (warp == 0) {
        for (int h = 0; h < n_idx_heads; ++h) {
            const float* qr = q_idx_raw + (size_t)m * qis + (size_t)h * idx_dim;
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
    PDL_WAIT();
    float g = __ldg(gate + idx);
    float v = (g / (1.0f + expf(-g))) * __ldg(up + idx);
    PDL_TRIGGER();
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
    } else if (type == GGML_TYPE_IQ1_S) {
        const block_iq1_s* w_row = reinterpret_cast<const block_iq1_s*>(base) + (size_t)row * nb_w;
        for (int b = 0; b < nb_w; ++b) coop_iq1_s_block_multi<MAX_T>(w_row[b], x_base, tok_idx, n_toks, nb_x, b, lane, acc);
    } else if (type == GGML_TYPE_IQ1_M) {
        const block_iq1_m* w_row = reinterpret_cast<const block_iq1_m*>(base) + (size_t)row * nb_w;
        for (int b = 0; b < nb_w; ++b) coop_iq1_m_block_multi<MAX_T>(w_row[b], x_base, tok_idx, n_toks, nb_x, b, lane, acc);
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
template <> struct IqGridTraits<GGML_TYPE_IQ1_S>   { static constexpr int N64 = 1;    static constexpr int N32 = 2048; };
template <> struct IqGridTraits<GGML_TYPE_IQ1_M>   { static constexpr int N64 = 1;    static constexpr int N32 = 2048; };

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
    } else if constexpr (WTYPE == GGML_TYPE_IQ1_S || WTYPE == GGML_TYPE_IQ1_M) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_grid32[i * 256 + tid] = __ldg(&C_IQ1S_SEL32[i * 256 + tid]);
    } else {
        (void)s_grid64; (void)s_grid32; (void)tid;
    }
}

template <GGMLType WTYPE, bool USE_LDG_GRID>
__device__ __forceinline__ uint64_t iq_lut64(const uint64_t* __restrict__ s_grid64, uint32_t idx) {
    if constexpr (!USE_LDG_GRID) {
        return s_grid64[idx];
    } else if constexpr (WTYPE == GGML_TYPE_IQ2_S) {
        return __ldg(&C_IQ2S_GRID[idx]);
    } else if constexpr (WTYPE == GGML_TYPE_IQ2_XS) {
        return __ldg(&C_IQ2XS_GRID[idx]);
    } else {
        return __ldg(&C_IQ2XXS_GRID[idx]);
    }
}

template <GGMLType WTYPE, bool USE_LDG_GRID>
__device__ __forceinline__ uint32_t iq_lut32(const uint32_t* __restrict__ s_grid32, uint32_t idx) {
    if constexpr (!USE_LDG_GRID) {
        return s_grid32[idx];
    } else if constexpr (WTYPE == GGML_TYPE_IQ3_S) {
        return __ldg(&C_IQ3S_GRID[idx]);
    } else if constexpr (WTYPE == GGML_TYPE_IQ1_S || WTYPE == GGML_TYPE_IQ1_M) {
        return __ldg(&C_IQ1S_SEL32[idx]);
    } else {
        return __ldg(&C_IQ3XXS_GRID[idx]);
    }
}

// 4-Superblock BCF-SMEM + SMEM/L1-Direct Codebook dot for ALL 6 IQ routed Gate+Up types!
template <GGMLType WTYPE, int CUR_N, bool USE_LDG_GRID = false>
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
        float d = half_u16_to_f32(__ldg(&w.d));
        int ls = ((__ldg(&w.scales_l[ib >> 1]) >> (4 * (ib & 1))) & 0xF) | (((__ldg(&w.scales_h) >> (2 * ib)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        const uint2* qp = reinterpret_cast<const uint2*>(w.qs + ib * 16);
        uint2 q01 = __ldg(qp + 0);
        uint2 q23 = __ldg(qp + 1);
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
        const uint16_t* a0p = reinterpret_cast<const uint16_t*>(w.qs + 4 * ib + 0);
        const uint16_t* a1p = reinterpret_cast<const uint16_t*>(w.qs + 4 * ib + 2);
        uint32_t aux0 = (uint32_t)__ldg(a0p) | ((uint32_t)__ldg(a0p + 1) << 16);
        uint32_t aux1 = (uint32_t)__ldg(a1p) | ((uint32_t)__ldg(a1p + 1) << 16);
        float db = half_u16_to_f32(__ldg(&w.d)) * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        uint64_t g0 = iq_lut64<WTYPE, USE_LDG_GRID>(s_grid64, (aux0 >>  0) & 0xFFu);
        uint64_t g1 = iq_lut64<WTYPE, USE_LDG_GRID>(s_grid64, (aux0 >>  8) & 0xFFu);
        uint64_t g2 = iq_lut64<WTYPE, USE_LDG_GRID>(s_grid64, (aux0 >> 16) & 0xFFu);
        uint64_t g3 = iq_lut64<WTYPE, USE_LDG_GRID>(s_grid64, (aux0 >> 24) & 0xFFu);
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
        float d    = half_u16_to_f32(__ldg(&w.d));
        uint8_t sc = __ldg(&w.scales[ib]);
        float db0  = d * (0.5f + (float)(sc & 0xFu)) * 0.25f;
        float db1  = d * (0.5f + (float)(sc >>  4)) * 0.25f;
        uint16_t q0 = __ldg(w.qs + 4 * ib + 0), q1 = __ldg(w.qs + 4 * ib + 1);
        uint16_t q2 = __ldg(w.qs + 4 * ib + 2), q3 = __ldg(w.qs + 4 * ib + 3);
        uint64_t g0 = iq_lut64<WTYPE, USE_LDG_GRID>(s_grid64, q0 & 511u);
        uint64_t g1 = iq_lut64<WTYPE, USE_LDG_GRID>(s_grid64, q1 & 511u);
        uint64_t g2 = iq_lut64<WTYPE, USE_LDG_GRID>(s_grid64, q2 & 511u);
        uint64_t g3 = iq_lut64<WTYPE, USE_LDG_GRID>(s_grid64, q3 & 511u);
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
        float d    = half_u16_to_f32(__ldg(&w.d));
        uint8_t sc = __ldg(&w.scales[ib]);
        float db0  = d * (0.5f + (float)(sc & 0xFu)) * 0.25f;
        float db1  = d * (0.5f + (float)(sc >>  4)) * 0.25f;
        const uint16_t* qp = reinterpret_cast<const uint16_t*>(w.qs + 4 * ib);
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(w.qs + 32 + 4 * ib);
        uint32_t q4 = (uint32_t)__ldg(qp) | ((uint32_t)__ldg(qp + 1) << 16);
        uint32_t s4 = (uint32_t)__ldg(sp) | ((uint32_t)__ldg(sp + 1) << 16);
        uint32_t qh = __ldg(&w.qh[ib]);
        uint64_t g0 = iq_lut64<WTYPE, USE_LDG_GRID>(s_grid64, ((q4 >>  0) & 0xFFu) | ((qh << 8) & 0x300u));
        uint64_t g1 = iq_lut64<WTYPE, USE_LDG_GRID>(s_grid64, ((q4 >>  8) & 0xFFu) | ((qh << 6) & 0x300u));
        uint64_t g2 = iq_lut64<WTYPE, USE_LDG_GRID>(s_grid64, ((q4 >> 16) & 0xFFu) | ((qh << 4) & 0x300u));
        uint64_t g3 = iq_lut64<WTYPE, USE_LDG_GRID>(s_grid64, ((q4 >> 24) & 0xFFu) | ((qh << 2) & 0x300u));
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
        const uint16_t* ap = reinterpret_cast<const uint16_t*>(w.qs + 64 + 4 * ib);
        uint32_t aux32 = (uint32_t)__ldg(ap) | ((uint32_t)__ldg(ap + 1) << 16);
        float db = half_u16_to_f32(__ldg(&w.d)) * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        const uint16_t* qlp = reinterpret_cast<const uint16_t*>(w.qs + 8 * ib + 0);
        const uint16_t* qhp = reinterpret_cast<const uint16_t*>(w.qs + 8 * ib + 4);
        uint32_t qlo = (uint32_t)__ldg(qlp) | ((uint32_t)__ldg(qlp + 1) << 16);
        uint32_t qhi = (uint32_t)__ldg(qhp) | ((uint32_t)__ldg(qhp + 1) << 16);
        uint32_t s0 = ksigns_iq2xs_popc((aux32 >>  0) & 127u), s1 = ksigns_iq2xs_popc((aux32 >>  7) & 127u);
        uint32_t s2 = ksigns_iq2xs_popc((aux32 >> 14) & 127u), s3 = ksigns_iq2xs_popc((aux32 >> 21) & 127u);
        int wl0 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, (qlo >>  0) & 0xFFu), s0 & 0xFu);
        int wl1 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, (qlo >>  8) & 0xFFu), s0 >> 4);
        int wl2 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, (qlo >> 16) & 0xFFu), s1 & 0xFu);
        int wl3 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, (qlo >> 24) & 0xFFu), s1 >> 4);
        int wh0 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, (qhi >>  0) & 0xFFu), s2 & 0xFu);
        int wh1 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, (qhi >>  8) & 0xFFu), s2 >> 4);
        int wh2 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, (qhi >> 16) & 0xFFu), s3 & 0xFu);
        int wh3 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, (qhi >> 24) & 0xFFu), s3 >> 4);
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
        int wl0 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, ((qlo >>  0) & 0xFFu) | ((qh << 8) & 256u)), (s4 >>  0) & 0xFu);
        int wl1 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, ((qlo >>  8) & 0xFFu) | ((qh << 7) & 256u)), (s4 >>  4) & 0xFu);
        int wl2 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, ((qlo >> 16) & 0xFFu) | ((qh << 6) & 256u)), (s4 >>  8) & 0xFu);
        int wl3 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, ((qlo >> 24) & 0xFFu) | ((qh << 5) & 256u)), (s4 >> 12) & 0xFu);
        int wh0 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, ((qhi >>  0) & 0xFFu) | ((qh << 4) & 256u)), (s4 >> 16) & 0xFu);
        int wh1 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, ((qhi >>  8) & 0xFFu) | ((qh << 3) & 256u)), (s4 >> 20) & 0xFu);
        int wh2 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, ((qhi >> 16) & 0xFFu) | ((qh << 2) & 256u)), (s4 >> 24) & 0xFu);
        int wh3 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, ((qhi >> 24) & 0xFFu) | ((qh << 1) & 256u)), (s4 >> 28) & 0xFu);
        #pragma unroll
        for (int t = 0; t < CUR_N; ++t) {
            int4 xlo = sm.q0[t][lane], xhi = sm.q1[t][lane];
            int s = dp4a(wl0, xlo.x, 0); s = dp4a(wl1, xlo.y, s); s = dp4a(wl2, xlo.z, s); s = dp4a(wl3, xlo.w, s);
            s     = dp4a(wh0, xhi.x, s); s = dp4a(wh1, xhi.y, s); s = dp4a(wh2, xhi.z, s); s = dp4a(wh3, xhi.w, s);
            acc[t] += db * sm.ds0[t][lane].x * (float)s;
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ1_S) {
        const block_iq1_s& w = (reinterpret_cast<const block_iq1_s*>(w_base) + (size_t)row * nb_w)[b];
        uint16_t qh  = ldg_moe_u16_u(&w.qh[ib]);
        float db     = half_u16_to_f32(ldg_moe_u16_u(&w.d)) * (float)(2 * ((qh >> 12) & 7) + 1) * 0.125f;
        uint32_t lut = (qh & 0x8000u) ? 0x0007FFF7u : 0x000901F9u;
        uint32_t q4  = (uint32_t)ldg_moe_i32_u(w.qs + 4 * ib);
        uint32_t sel0 = iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, ((q4 >>  0) & 0xFFu) | (((uint32_t)(qh >> 0) & 7u) << 8));
        uint32_t sel1 = iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, ((q4 >>  8) & 0xFFu) | (((uint32_t)(qh >> 3) & 7u) << 8));
        uint32_t sel2 = iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, ((q4 >> 16) & 0xFFu) | (((uint32_t)(qh >> 6) & 7u) << 8));
        uint32_t sel3 = iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, ((q4 >> 24) & 0xFFu) | (((uint32_t)(qh >> 9) & 7u) << 8));
        int wl0 = (int)__byte_perm(lut, 0u, sel0), wl1 = (int)__byte_perm(lut, 0u, sel0 >> 16);
        int wl2 = (int)__byte_perm(lut, 0u, sel1), wl3 = (int)__byte_perm(lut, 0u, sel1 >> 16);
        int wh0 = (int)__byte_perm(lut, 0u, sel2), wh1 = (int)__byte_perm(lut, 0u, sel2 >> 16);
        int wh2 = (int)__byte_perm(lut, 0u, sel3), wh3 = (int)__byte_perm(lut, 0u, sel3 >> 16);
        #pragma unroll
        for (int t = 0; t < CUR_N; ++t) {
            int4 xlo = sm.q0[t][lane], xhi = sm.q1[t][lane];
            int s = dp4a(wl0, xlo.x, 0); s = dp4a(wl1, xlo.y, s); s = dp4a(wl2, xlo.z, s); s = dp4a(wl3, xlo.w, s);
            s     = dp4a(wh0, xhi.x, s); s = dp4a(wh1, xhi.y, s); s = dp4a(wh2, xhi.z, s); s = dp4a(wh3, xhi.w, s);
            acc[t] += db * sm.ds0[t][lane].x * (float)s;
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ1_M) {
        const block_iq1_m& w = (reinterpret_cast<const block_iq1_m*>(w_base) + (size_t)row * nb_w)[b];
        uint16_t sc0 = ldg_moe_u16_u(w.scales + 0), sc1 = ldg_moe_u16_u(w.scales + 2);
        uint16_t sc2 = ldg_moe_u16_u(w.scales + 4), sc3 = ldg_moe_u16_u(w.scales + 6);
        uint16_t d16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
        float d      = half_u16_to_f32(d16) * 0.125f;
        uint16_t sci = (ib < 4) ? ((ib < 2) ? sc0 : sc1) : ((ib < 6) ? sc2 : sc3);
        int sh_sc    = 6 * (ib & 1);
        float db0    = d * (float)(2 * ((sci >> (sh_sc + 0)) & 7) + 1);
        float db1    = d * (float)(2 * ((sci >> (sh_sc + 3)) & 7) + 1);
        uint32_t q4  = (uint32_t)ldg_moe_i32_u(w.qs + 4 * ib);
        uint16_t qh2 = ldg_moe_u16_u(w.qh + 2 * ib);
        uint32_t qh0 = qh2 & 0xFFu, qh1 = qh2 >> 8;
        uint32_t sel0 = iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, ((q4 >>  0) & 0xFFu) | ((qh0 << 8) & 0x700u));
        uint32_t sel1 = iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, ((q4 >>  8) & 0xFFu) | ((qh0 << 4) & 0x700u));
        uint32_t sel2 = iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, ((q4 >> 16) & 0xFFu) | ((qh1 << 8) & 0x700u));
        uint32_t sel3 = iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, ((q4 >> 24) & 0xFFu) | ((qh1 << 4) & 0x700u));
        uint32_t lut0 = (qh0 & 0x08u) ? 0x0007FFF7u : 0x000901F9u;
        uint32_t lut1 = (qh0 & 0x80u) ? 0x0007FFF7u : 0x000901F9u;
        uint32_t lut2 = (qh1 & 0x08u) ? 0x0007FFF7u : 0x000901F9u;
        uint32_t lut3 = (qh1 & 0x80u) ? 0x0007FFF7u : 0x000901F9u;
        int wl0 = (int)__byte_perm(lut0, 0u, sel0), wl1 = (int)__byte_perm(lut0, 0u, sel0 >> 16);
        int wl2 = (int)__byte_perm(lut1, 0u, sel1), wl3 = (int)__byte_perm(lut1, 0u, sel1 >> 16);
        int wh0 = (int)__byte_perm(lut2, 0u, sel2), wh1 = (int)__byte_perm(lut2, 0u, sel2 >> 16);
        int wh2 = (int)__byte_perm(lut3, 0u, sel3), wh3 = (int)__byte_perm(lut3, 0u, sel3 >> 16);
        #pragma unroll
        for (int t = 0; t < CUR_N; ++t) {
            int4 xlo = sm.q0[t][lane], xhi = sm.q1[t][lane];
            int sl = dp4a(wl0, xlo.x, 0); sl = dp4a(wl1, xlo.y, sl); sl = dp4a(wl2, xlo.z, sl); sl = dp4a(wl3, xlo.w, sl);
            int sh = dp4a(wh0, xhi.x, 0); sh = dp4a(wh1, xhi.y, sh); sh = dp4a(wh2, xhi.z, sh); sh = dp4a(wh3, xhi.w, sh);
            acc[t] += sm.ds0[t][lane].x * (db0 * (float)sl + db1 * (float)sh);
        }
    }
}

// 2-Stage Parallel float4 Greedy Argmax (64 CTAs x 256T -> 1 CTA x 64T, ~7 us vs 133 us!)
// Static __device__ scratch avoids any cudaMalloc during CUDA Graph capture.
__device__ static float   g_argmax_part_v[8 * 64];
__device__ static int32_t g_argmax_part_i[8 * 64];

__global__ void argmax_f32_stage1_kernel(const float* __restrict__ logits,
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
            g_argmax_part_v[m * n_blocks + bx] = bv;
            g_argmax_part_i[m * n_blocks + bx] = bi;
        }
    }
}

__global__ void argmax_f32_stage2_kernel(int32_t* __restrict__ out_ids,
                                         int n_blocks) {
    int m = blockIdx.x;
    int tid = threadIdx.x; // 0..63
    int lane = tid & 31;
    int warp = tid >> 5;
    float bv = (tid < n_blocks) ? g_argmax_part_v[m * n_blocks + tid] : -FLT_MAX;
    int   bi = (tid < n_blocks) ? g_argmax_part_i[m * n_blocks + tid] : 0;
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
                                             const int32_t* __restrict__ d_M_actual,
                                             float* __restrict__ d_res_hc,
                                             float* __restrict__ d_embd_out,
                                             int M, int hc, int D, int vocab_size) {
    int blk32 = blockIdx.x; // 0 .. D/32 - 1
    int m     = blockIdx.y; // 0 .. M - 1
    int lane  = threadIdx.x;
    int M_act = d_M_actual ? min(M, max(0, *d_M_actual)) : M;
    if (m >= M_act) return;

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
                                             uint32_t* __restrict__ out_mxq,
                                             uint8_t*  __restrict__ out_mxs,
                                             const int32_t* __restrict__ d_M_actual,
                                             int M, int ngram_size, int per_gram,
                                             int n_heads, int head_dim, int eos_id) {
    int h_i  = blockIdx.x; // 0 .. 15
    int m    = blockIdx.y; // 0 .. M_pad - 1
    int lane = threadIdx.x; // 0 .. 31
    if (h_i >= n_heads) return;
    int M_act = d_M_actual ? min(M, max(0, *d_M_actual)) : M;
    if (m >= M_act) {
        if (out_mxs && lane < (head_dim >> 5)) {
            out_mxs[((size_t)m * n_heads + h_i) * (head_dim >> 5) + lane] = 0u;
        }
        return;
    }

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
    float* dst = d_ple_out ? (d_ple_out + ((size_t)m * n_heads + h_i) * head_dim) : nullptr;

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        if (b < nb) {
            const block_iq4_nl& blk = row_ptr[b];
            float d = half_u16_to_f32(__ldg(&blk.d));
            uint8_t q = __ldg(&blk.qs[lane & 15]);
            uint32_t nib = (lane < 16) ? (q & 0xFu) : (q >> 4);
            float val = d * decode_iq4nl_1x(nib);
            if (dst) dst[b * 32 + lane] = val;
            if (out_mxq && out_mxs) {
                size_t blk_idx = ((size_t)m * n_heads + h_i) * nb + b;
                k_warp_store_mxfp8(val, out_mxq + blk_idx * 8, out_mxs + blk_idx, lane);
            }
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

    PDL_WAIT();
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
    PDL_TRIGGER();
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
// Fused HC Up + Pre-Gated Combine + Inline Q8_1 (Q6_K & Q8_0, K=256, hc=4)
// Grid: (D/32, M) -> 64 CTAs (M=1) / 320 CTAs (M=5) / 512 CTAs (M=8)
// DELETES all 81 hc_pre_gated_q8 launches + 81x d_gate_hc global R/W!
// -------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) hc_up_pre_gated_q8_q6_K_kernel(
        const block_q6_K* __restrict__ W,
        const float* __restrict__ lo_f32,
        const float* __restrict__ xn,
        float* __restrict__ cur_f32,
        block_q8_1* __restrict__ cur_q8,
        int hc, int D) {
    int blk  = blockIdx.x;  // 0 .. D/32 - 1 (64)
    int m    = blockIdx.y;  // 0 .. M - 1
    int warp = threadIdx.y; // 0..7
    int lane = threadIdx.x; // 0..31

    __shared__ int8_t sm_qs[8][32];
    __shared__ float  sm_d[8];
    __shared__ float  s_cur[32];

    {
        float v     = __ldg(lo_f32 + (size_t)m * 256 + warp * 32 + lane);
        float amax  = warp_reduce_max_abs(v);
        float d     = amax / 127.0f;
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        sm_qs[warp][lane] = (int8_t)max(-127, min(127, __float2int_rn(v * inv_d)));
        if (lane == 0) sm_d[warp] = d;
    }
    __syncthreads();

    int sub_row = lane >> 3; // 0..3
    int sl      = lane & 7;  // 0..7
    int d_local = warp * 4 + sub_row;
    int d_idx   = blk * 32 + d_local;

    int half_i = sl >> 2;
    int p1     = (sl >> 1) & 1;
    int half16 = sl & 1;
    int ib0    = half_i * 4 + p1;
    int ib1    = ib0 + 2;
    int boff   = half16 * 16;
    int sh0    = p1 * 2;
    int sh1    = (p1 + 2) * 2;

    auto sign6 = [](uint32_t q) -> int {
        uint32_t ms = (~q) & 0x20202020u;
        return (int)((q & 0x1F1F1F1Fu) | (ms | (ms << 1) | (ms << 2)));
    };

    const int* xp0 = reinterpret_cast<const int*>(sm_qs[ib0] + boff);
    const int* xp1 = reinterpret_cast<const int*>(sm_qs[ib1] + boff);
    int x00 = xp0[0], x01 = xp0[1], x02 = xp0[2], x03 = xp0[3];
    int x10 = xp1[0], x11 = xp1[1], x12 = xp1[2], x13 = xp1[3];
    float xd0 = sm_d[ib0], xd1 = sm_d[ib1];

    float acc_cur = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < hc) {
            int row = c * D + d_idx;
            const block_q6_K& w = W[row];
            float d_blk = half_u16_to_f32(__ldg(&w.d));
            const uint16_t* ql16 = reinterpret_cast<const uint16_t*>(w.ql + half_i * 64 + p1 * 32 + boff);
            const uint16_t* qh16 = reinterpret_cast<const uint16_t*>(w.qh + half_i * 32 + boff);
            uint32_t ql0 = (uint32_t)__ldg(&ql16[0]) | ((uint32_t)__ldg(&ql16[1]) << 16);
            uint32_t ql1 = (uint32_t)__ldg(&ql16[2]) | ((uint32_t)__ldg(&ql16[3]) << 16);
            uint32_t ql2 = (uint32_t)__ldg(&ql16[4]) | ((uint32_t)__ldg(&ql16[5]) << 16);
            uint32_t ql3 = (uint32_t)__ldg(&ql16[6]) | ((uint32_t)__ldg(&ql16[7]) << 16);
            uint32_t qh0 = (uint32_t)__ldg(&qh16[0]) | ((uint32_t)__ldg(&qh16[1]) << 16);
            uint32_t qh1 = (uint32_t)__ldg(&qh16[2]) | ((uint32_t)__ldg(&qh16[3]) << 16);
            uint32_t qh2 = (uint32_t)__ldg(&qh16[4]) | ((uint32_t)__ldg(&qh16[5]) << 16);
            uint32_t qh3 = (uint32_t)__ldg(&qh16[6]) | ((uint32_t)__ldg(&qh16[7]) << 16);

            float d0 = d_blk * (float)__ldg(&w.scales[ib0 * 2 + half16]);
            int s0 = dp4a(sign6((ql0 & 0x0F0F0F0Fu) | (((qh0 >> sh0) & 0x03030303u) << 4)), x00, 0);
            s0     = dp4a(sign6((ql1 & 0x0F0F0F0Fu) | (((qh1 >> sh0) & 0x03030303u) << 4)), x01, s0);
            s0     = dp4a(sign6((ql2 & 0x0F0F0F0Fu) | (((qh2 >> sh0) & 0x03030303u) << 4)), x02, s0);
            s0     = dp4a(sign6((ql3 & 0x0F0F0F0Fu) | (((qh3 >> sh0) & 0x03030303u) << 4)), x03, s0);

            float d1 = d_blk * (float)__ldg(&w.scales[ib1 * 2 + half16]);
            int s1 = dp4a(sign6(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> sh1) & 0x03030303u) << 4)), x10, 0);
            s1     = dp4a(sign6(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh1 >> sh1) & 0x03030303u) << 4)), x11, s1);
            s1     = dp4a(sign6(((ql2 >> 4) & 0x0F0F0F0Fu) | (((qh2 >> sh1) & 0x03030303u) << 4)), x12, s1);
            s1     = dp4a(sign6(((ql3 >> 4) & 0x0F0F0F0Fu) | (((qh3 >> sh1) & 0x03030303u) << 4)), x13, s1);

            float gv = d0 * xd0 * (float)s0 + d1 * xd1 * (float)s1;
            gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 4);
            gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 2);
            gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 1);
            if (sl == 0) {
                float gate = 1.0f / (1.0f + expf(-gv));
                acc_cur += __ldg(&xn[((size_t)m * hc + c) * D + d_idx]) * gate;
            }
        }
    }

    if (sl == 0) s_cur[d_local] = acc_cur;
    __syncthreads();

    if (warp == 0) {
        float out_v = s_cur[lane] / (float)hc;
        if (cur_f32) cur_f32[(size_t)m * D + blk * 32 + lane] = out_v;
        warp_store_q8_1(out_v, &cur_q8[(size_t)m * (D >> 5) + blk], lane);
    }
}

__global__ void __launch_bounds__(256, 4) hc_up_pre_gated_q8_q8_0_kernel(
        const block_q8_0* __restrict__ W,
        const float* __restrict__ lo_f32,
        const float* __restrict__ xn,
        float* __restrict__ cur_f32,
        block_q8_1* __restrict__ cur_q8,
        int hc, int D) {
    int blk  = blockIdx.x;
    int m    = blockIdx.y;
    int warp = threadIdx.y; // 0..7
    int lane = threadIdx.x;

    __shared__ int8_t sm_qs[8][32];
    __shared__ float  sm_d[8];
    __shared__ float  s_cur[32];

    {
        float v     = __ldg(lo_f32 + (size_t)m * 256 + warp * 32 + lane);
        float amax  = warp_reduce_max_abs(v);
        float d     = amax / 127.0f;
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        sm_qs[warp][lane] = (int8_t)max(-127, min(127, __float2int_rn(v * inv_d)));
        if (lane == 0) sm_d[warp] = d;
    }
    __syncthreads();

    int sub_row = lane >> 4; // 0..1
    int sl      = lane & 15; // 0..15 (8 blocks x 2 halves)
    int bi      = sl >> 1;
    int half16  = sl & 1;

    const int* xp = reinterpret_cast<const int*>(sm_qs[bi] + half16 * 16);
    int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    float xd = sm_d[bi];

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int d_local = warp * 4 + p * 2 + sub_row;
        int d_idx   = blk * 32 + d_local;
        float acc_cur = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < hc) {
                int row = c * D + d_idx;
                float wd;
                int4 wq;
                load_q8_0_half16(W[(size_t)row * 8 + bi], half16, wd, wq);
                int s = dp4a(wq.x, x0, 0);
                s     = dp4a(wq.y, x1, s);
                s     = dp4a(wq.z, x2, s);
                s     = dp4a(wq.w, x3, s);
                float gv = wd * xd * (float)s;
                gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 8);
                gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 4);
                gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 2);
                gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 1);
                if (sl == 0) {
                    float gate = 1.0f / (1.0f + expf(-gv));
                    acc_cur += __ldg(&xn[((size_t)m * hc + c) * D + d_idx]) * gate;
                }
            }
        }
        if (sl == 0) s_cur[d_local] = acc_cur;
    }
    __syncthreads();

    if (warp == 0) {
        float out_v = s_cur[lane] / (float)hc;
        if (cur_f32) cur_f32[(size_t)m * D + blk * 32 + lane] = out_v;
        warp_store_q8_1(out_v, &cur_q8[(size_t)m * (D >> 5) + blk], lane);
    }
}

// Batched 256-CTA Split-C SOA Q6_K HC_up+pre for M=1..8 (grid(64, 4) -> 256 CTAs, reads W ONCE across M!)
static __device__ float        g_hc_part[8 * 4 * 2048];
static __device__ unsigned int g_hc_ctr[64];

// =========================================================================
// 1-Wave 130-CTA Cooperative Mega-HC: Fuses [Optional hc_post_combine_rmsnorm_q8]
// + 1-Wave hc_down_silu_inject (2 rows/CTA, 2x X reuse!) + hc_up_pre_gated_q8!
// Deletes 119 kernel launches/step on >=130-SM GPUs (RTX 5090 170 SMs), 0.000000e+00 bit-exact M=1..8!
// =========================================================================
static __device__ float        g_mhc_pair[2 * 2048];
static __device__ unsigned int g_mhc_ctr[64];

template <int TILE_M>
__global__ void __launch_bounds__(256, 1) mega_hc_mix_q8_q6_K_soa_kernel(
        float*        res_hc,         // [M, 4, 2048]
        const float*  prev_block_out, // optional [M, 2048]
        const float*  prev_inject,    // optional [M, 4] (may alias inject_out!)
        const float* __restrict__ gamma, // optional [4, 2048]
        float*        xn,             // [M, 4, 2048]
        block_q8_1*   xn_q8,          // [M, 256] (may alias cur_q8!)
        const int8_t*   __restrict__ Wd_qs, // [260, 8192]
        const uint16_t* __restrict__ Wd_d,  // [260, 256]
        float*        lo_f32,         // [M, 256]
        float*        inject_out,     // [M, 4] (may alias prev_inject!)
        const uint8_t*  __restrict__ Wu_ql, // [8192, 128] interleaved row = d_idx*4 + c
        const uint8_t*  __restrict__ Wu_qh, // [8192, 64]
        const int8_t*   __restrict__ Wu_sc, // [8192, 16]
        const uint16_t* __restrict__ Wu_d,  // [8192]
        float*        cur_f32,        // [M, 2048]
        block_q8_1*   cur_q8,         // [M, 64] (may alias xn_q8!)
        float scale, float eps) {
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();

    int bid  = blockIdx.x;  // 0..129 (130 CTAs = 1 wave on 170 SMs!)
    int warp = threadIdx.y; // 0..7
    int lane = threadIdx.x; // 0..31
    int tid  = warp * 32 + lane;

    // ---------------------------------------------------------------------
    // Phase 0 (Optional): Fused hc_post_combine + grouped RMSNorm + Q8_1
    // First 4*TILE_M CTAs (<=32 of 130) update res_hc & write xn + xn_q8!
    // ---------------------------------------------------------------------
    if (prev_block_out != nullptr && prev_inject != nullptr) {
        if (bid < TILE_M * 4) {
            int m = bid >> 2;
            int c = bid & 3;
            float inj = 2.0f / (1.0f + expf(-prev_inject[(size_t)m * 4 + c]));
            float*       r_ptr  = res_hc + ((size_t)m * 4 + c) * 2048;
            const float* b_ptr  = prev_block_out + (size_t)m * 2048;
            const float* g_ptr  = gamma + (size_t)c * 2048;
            float*       x_ptr  = xn + ((size_t)m * 4 + c) * 2048;
            block_q8_1*  q_ptr  = xn_q8 + ((size_t)m * 4 + c) * 64;

            float vals[8];
            float s2 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int blk = warp * 8 + j;
                int idx = blk * 32 + lane;
                float v = r_ptr[idx] + b_ptr[idx] * inj;
                r_ptr[idx] = v;
                vals[j] = v;
                s2 += v * v;
            }
            s2 = warp_reduce_sum(s2);
            __shared__ float s_norm[8];
            if (lane == 0) s_norm[warp] = s2;
            __syncthreads();
            float tot = (s_norm[0] + s_norm[1]) + (s_norm[2] + s_norm[3])
                      + (s_norm[4] + s_norm[5]) + (s_norm[6] + s_norm[7]);
            float inv = rsqrtf(tot / 2048.0f + eps);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int blk = warp * 8 + j;
                int idx = blk * 32 + lane;
                float nv = vals[j] * inv * __ldg(g_ptr + idx);
                x_ptr[idx] = nv;
                warp_store_q8_1(nv, &q_ptr[blk], lane);
            }
        }
        grid.sync();
    }

    // ---------------------------------------------------------------------
    // Phase 1: 1-Wave 130-CTA hc_down_silu_inject (2 rows/CTA = 260 rows, 2x xn_q8 reuse!)
    // ---------------------------------------------------------------------
    {
        int r0 = bid * 2;
        int r1 = r0 + 1;
        int bi = warp * 32 + lane; // 0..255 -> 1 full 32B Q8_0 block per thread (all 8,192 elems!)

        uint32_t w0[8], w1[8];
        const int8_t* qs0 = Wd_qs + (size_t)r0 * 8192 + (size_t)bi * 32;
        const int8_t* qs1 = Wd_qs + (size_t)r1 * 8192 + (size_t)bi * 32;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
        ldg256_na_u32(qs0, w0);
        ldg256_na_u32(qs1, w1);
#else
        int4 a0 = __ldg(reinterpret_cast<const int4*>(qs0)),      b0 = __ldg(reinterpret_cast<const int4*>(qs0 + 16));
        int4 a1 = __ldg(reinterpret_cast<const int4*>(qs1)),      b1 = __ldg(reinterpret_cast<const int4*>(qs1 + 16));
        w0[0]=a0.x; w0[1]=a0.y; w0[2]=a0.z; w0[3]=a0.w; w0[4]=b0.x; w0[5]=b0.y; w0[6]=b0.z; w0[7]=b0.w;
        w1[0]=a1.x; w1[1]=a1.y; w1[2]=a1.z; w1[3]=a1.w; w1[4]=b1.x; w1[5]=b1.y; w1[6]=b1.z; w1[7]=b1.w;
#endif
        float wd0 = half_u16_to_f32(__ldg(Wd_d + (size_t)r0 * 256 + bi));
        float wd1 = half_u16_to_f32(__ldg(Wd_d + (size_t)r1 * 256 + bi));

        float acc0[TILE_M], acc1[TILE_M];
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            const block_q8_1& xb = xn_q8[(size_t)t * 256 + bi];
            const int2* xp = reinterpret_cast<const int2*>(xb.qs);
            int2 x0 = ld_global_cg_i2(xp + 0), x1 = ld_global_cg_i2(xp + 1);
            int2 x2 = ld_global_cg_i2(xp + 2), x3 = ld_global_cg_i2(xp + 3);
            float xd = ld_global_cg_f32(&xb.d);
            int s0 = dp4a((int)w0[0], x0.x, 0); s0 = dp4a((int)w0[1], x0.y, s0);
            s0     = dp4a((int)w0[2], x1.x, s0); s0 = dp4a((int)w0[3], x1.y, s0);
            s0     = dp4a((int)w0[4], x2.x, s0); s0 = dp4a((int)w0[5], x2.y, s0);
            s0     = dp4a((int)w0[6], x3.x, s0); s0 = dp4a((int)w0[7], x3.y, s0);
            acc0[t] = wd0 * xd * (float)s0;

            int s1 = dp4a((int)w1[0], x0.x, 0); s1 = dp4a((int)w1[1], x0.y, s1);
            s1     = dp4a((int)w1[2], x1.x, s1); s1 = dp4a((int)w1[3], x1.y, s1);
            s1     = dp4a((int)w1[4], x2.x, s1); s1 = dp4a((int)w1[5], x2.y, s1);
            s1     = dp4a((int)w1[6], x3.x, s1); s1 = dp4a((int)w1[7], x3.y, s1);
            acc1[t] = wd1 * xd * (float)s1;
        }

        __shared__ float s_red[2][8][TILE_M];
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            float v0 = warp_reduce_sum(acc0[t]);
            float v1 = warp_reduce_sum(acc1[t]);
            if (lane == 0) { s_red[0][warp][t] = v0; s_red[1][warp][t] = v1; }
        }
        __syncthreads();

        if (warp < 2 && lane < TILE_M) {
            int row = r0 + warp;
            float sum = (s_red[warp][0][lane] + s_red[warp][1][lane])
                      + (s_red[warp][2][lane] + s_red[warp][3][lane])
                      + (s_red[warp][4][lane] + s_red[warp][5][lane])
                      + (s_red[warp][6][lane] + s_red[warp][7][lane]);
            float v = sum * scale;
            if (row < 256) {
                lo_f32[(size_t)lane * 256 + row] = v / (1.0f + expf(-v));
            } else {
                inject_out[(size_t)lane * 4 + (row - 256)] = v;
            }
        }
    }

    grid.sync();

    // ---------------------------------------------------------------------
    // Phase 2: 128-CTA SOA Q6_K hc_up_pre_gated_q8 (0.000000e+00 bit-exact M=1 vs M=2..8!)
    // - M == 1: 64 dim-blocks x 2 stream-pairs ((c=0,2) and (c=1,3)) -> 2-CTA combine -> ((v0+v2)+(v1+v3))/4
    // - M >= 2: 64 dim-blocks x 2 token-halves (all 4 streams c=0..3, ZERO fences, reads W only 2x!)
    // ---------------------------------------------------------------------
    if (bid >= 128) return;
    int blk     = bid & 63; // 0..63 (32 dims/blk)
    int half_id = bid >> 6; // 0..1

    __shared__ int8_t sm_qs[4][8][32]; // up to 4 tokens per half (TILE_M <= 8!)
    __shared__ float  sm_d[4][8];
    __shared__ float  s_cur[4][32];

    int t_start = (TILE_M == 1) ? 0 : (half_id == 0 ? 0 : (TILE_M >> 1));
    int t_end   = (TILE_M == 1) ? 1 : (half_id == 0 ? (TILE_M >> 1) : TILE_M);
    int n_loc   = t_end - t_start;

    for (int lt = 0; lt < n_loc; ++lt) {
        int m = t_start + lt;
        float v     = ld_global_cg_f32(lo_f32 + (size_t)m * 256 + warp * 32 + lane);
        float amax  = warp_reduce_max_abs(v);
        float d     = amax / 127.0f;
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        sm_qs[lt][warp][lane] = (int8_t)max(-127, min(127, __float2int_rn(v * inv_d)));
        if (lane == 0) sm_d[lt][warp] = d;
    }
    __syncthreads();

    int c_lane = lane >> 3; // 0..3
    int sl     = lane & 7;
    int half_i = sl >> 2;
    int p1     = (sl >> 1) & 1;
    int half16 = sl & 1;
    int ib0    = half_i * 4 + p1;
    int ib1    = ib0 + 2;
    int boff   = half16 * 16;
    int sh0    = p1 * 2;
    int sh1    = (p1 + 2) * 2;

    if constexpr (TILE_M == 1) {
        // 2 streams per CTA: half_id=0 -> c in {0, 2}, half_id=1 -> c in {1, 3}
        // Lanes 0..7 = c0, lanes 8..15 = c1 -> 2 dims per warp in parallel!
        int sub_d  = lane >> 4; // 0..1 (2 dims/warp per iter -> 2 iters = 4 dims/warp!)
        int c_sel  = half_id + ((lane >> 3) & 1) * 2; // half_id=0: {0,2}; half_id=1: {1,3}
        const int* xp0 = reinterpret_cast<const int*>(sm_qs[0][ib0] + boff);
        const int* xp1 = reinterpret_cast<const int*>(sm_qs[0][ib1] + boff);
        int x00 = xp0[0], x01 = xp0[1], x02 = xp0[2], x03 = xp0[3];
        int x10 = xp1[0], x11 = xp1[1], x12 = xp1[2], x13 = xp1[3];
        float xd0 = sm_d[0][ib0], xd1 = sm_d[0][ib1];

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int d_local = warp * 4 + p * 2 + sub_d;
            int d_idx   = blk * 32 + d_local;
            int row     = d_idx * 4 + c_sel;
            float d_blk = half_u16_to_f32(__ldg(Wu_d + row));
            uint4 qlv = __ldg(reinterpret_cast<const uint4*>(Wu_ql + (size_t)row * 128 + half_i * 64 + p1 * 32 + boff));
            uint4 qhv = __ldg(reinterpret_cast<const uint4*>(Wu_qh + (size_t)row * 64  + half_i * 32 + boff));
            float d0 = d_blk * (float)__ldg(Wu_sc + (size_t)row * 16 + ib0 * 2 + half16);
            int s0 = dp4a(pack_q6_ptx(qlv.x, qhv.x >> sh0, false), x00, 0);
            s0     = dp4a(pack_q6_ptx(qlv.y, qhv.y >> sh0, false), x01, s0);
            s0     = dp4a(pack_q6_ptx(qlv.z, qhv.z >> sh0, false), x02, s0);
            s0     = dp4a(pack_q6_ptx(qlv.w, qhv.w >> sh0, false), x03, s0);
            float d1 = d_blk * (float)__ldg(Wu_sc + (size_t)row * 16 + ib1 * 2 + half16);
            int s1 = dp4a(pack_q6_ptx(qlv.x, qhv.x >> sh1, true), x10, 0);
            s1     = dp4a(pack_q6_ptx(qlv.y, qhv.y >> sh1, true), x11, s1);
            s1     = dp4a(pack_q6_ptx(qlv.z, qhv.z >> sh1, true), x12, s1);
            s1     = dp4a(pack_q6_ptx(qlv.w, qhv.w >> sh1, true), x13, s1);
            float gv = d0 * xd0 * (float)s0 + d1 * xd1 * (float)s1;
            gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 4);
            gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 2);
            gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 1);
            float contrib = 0.0f;
            if (sl == 0) {
                float gate = 1.0f / (1.0f + expf(-gv));
                contrib = ld_global_cg_f32(&xn[(size_t)c_sel * 2048 + d_idx]) * gate;
            }
            // Combine (c0, c2) or (c1, c3) across lane^8 -> exact pair sum!
            contrib += __shfl_xor_sync(0xFFFFFFFFu, contrib, 8);
            if ((lane & 15) == 0) g_mhc_pair[half_id * 2048 + d_idx] = contrib;
        }
        __syncthreads();
        __shared__ int s_last;
        if (tid == 0) {
            __threadfence();
            unsigned int d = atomicAdd(&g_mhc_ctr[blk], 1u) + 1u;
            s_last = (d == 2u) ? 1 : 0;
            if (d == 2u) g_mhc_ctr[blk] = 0u;
        }
        __syncthreads();
        if (!s_last) return;
        if (warp == 0) {
            int d_idx = blk * 32 + lane;
            float p0 = ld_global_cg_f32(&g_mhc_pair[0 * 2048 + d_idx]);
            float p1 = ld_global_cg_f32(&g_mhc_pair[1 * 2048 + d_idx]);
            float out_v = (p0 + p1) / 4.0f;
            if (cur_f32) cur_f32[d_idx] = out_v;
            warp_store_q8_1(out_v, &cur_q8[blk], lane);
        }
    } else {
        // TILE_M >= 2: Each CTA handles all 4 streams c=0..3 for its token slice [t_start..t_end), reads W ONCE!
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int d_local = warp * 4 + r;
            int d_idx   = blk * 32 + d_local;
            int row     = d_idx * 4 + c_lane;
            float d_blk = half_u16_to_f32(__ldg(Wu_d + row));
            uint4 qlv = __ldg(reinterpret_cast<const uint4*>(Wu_ql + (size_t)row * 128 + half_i * 64 + p1 * 32 + boff));
            uint4 qhv = __ldg(reinterpret_cast<const uint4*>(Wu_qh + (size_t)row * 64  + half_i * 32 + boff));
            float d0 = d_blk * (float)__ldg(Wu_sc + (size_t)row * 16 + ib0 * 2 + half16);
            int w00 = pack_q6_ptx(qlv.x, qhv.x >> sh0, false), w01 = pack_q6_ptx(qlv.y, qhv.y >> sh0, false);
            int w02 = pack_q6_ptx(qlv.z, qhv.z >> sh0, false), w03 = pack_q6_ptx(qlv.w, qhv.w >> sh0, false);
            float d1 = d_blk * (float)__ldg(Wu_sc + (size_t)row * 16 + ib1 * 2 + half16);
            int w10 = pack_q6_ptx(qlv.x, qhv.x >> sh1, true),  w11 = pack_q6_ptx(qlv.y, qhv.y >> sh1, true);
            int w12 = pack_q6_ptx(qlv.z, qhv.z >> sh1, true),  w13 = pack_q6_ptx(qlv.w, qhv.w >> sh1, true);

            for (int lt = 0; lt < n_loc; ++lt) {
                int m = t_start + lt;
                const int* xp0 = reinterpret_cast<const int*>(sm_qs[lt][ib0] + boff);
                const int* xp1 = reinterpret_cast<const int*>(sm_qs[lt][ib1] + boff);
                int s0 = dp4a(w00, xp0[0], 0); s0 = dp4a(w01, xp0[1], s0);
                s0     = dp4a(w02, xp0[2], s0); s0 = dp4a(w03, xp0[3], s0);
                int s1 = dp4a(w10, xp1[0], 0); s1 = dp4a(w11, xp1[1], s1);
                s1     = dp4a(w12, xp1[2], s1); s1 = dp4a(w13, xp1[3], s1);
                float gv = d0 * sm_d[lt][ib0] * (float)s0 + d1 * sm_d[lt][ib1] * (float)s1;
                gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 4);
                gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 2);
                gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 1);
                float contrib = 0.0f;
                if (sl == 0) {
                    float gate = 1.0f / (1.0f + expf(-gv));
                    contrib = ld_global_cg_f32(&xn[((size_t)m * 4 + c_lane) * 2048 + d_idx]) * gate;
                }
                contrib += __shfl_xor_sync(0xFFFFFFFFu, contrib, 16); // (c0+c2) and (c1+c3)
                contrib += __shfl_xor_sync(0xFFFFFFFFu, contrib, 8);  // (c0+c2)+(c1+c3)
                if (lane == 0) s_cur[lt][d_local] = contrib;
            }
        }
        __syncthreads();
        if (warp < n_loc) {
            int m = t_start + warp;
            float out_v = s_cur[warp][lane] / 4.0f;
            if (cur_f32) cur_f32[(size_t)m * 2048 + blk * 32 + lane] = out_v;
            warp_store_q8_1(out_v, &cur_q8[(size_t)m * 64 + blk], lane);
        }
    }
}

template <int TILE_M>
__global__ void __launch_bounds__(128, 6) hc_up_pre_gated_q8_q6_K_soa_splitc_kernel(
        const uint8_t* __restrict__ W_ql,    // [8192, 128] row = d_idx*4 + c
        const uint8_t* __restrict__ W_qh,    // [8192, 64]
        const int8_t*  __restrict__ W_sc,    // [8192, 16]
        const uint16_t* __restrict__ W_d,    // [8192]
        const float* __restrict__ lo_f32,
        const float* __restrict__ xn,
        float* __restrict__ cur_f32,
        block_q8_1* __restrict__ cur_q8,
        int D) {
    int blk  = blockIdx.x; // 0..63
    int c    = blockIdx.y; // 0..3 -> 256 CTAs!
    int warp = threadIdx.y; // 0..3 (4 warps = 128T -> 8 dims/warp!)
    int lane = threadIdx.x;
    int tid  = warp * 32 + lane;

    __shared__ int8_t sm_qs[TILE_M][8][32];
    __shared__ float  sm_d[TILE_M][8];
    __shared__ int    s_is_last;

    PDL_WAIT();
    int tot_blks = TILE_M * 8;
    for (int bid = warp; bid < tot_blks; bid += 4) {
        int t       = bid >> 3;
        int ib      = bid & 7;
        float v     = __ldg(lo_f32 + (size_t)t * 256 + ib * 32 + lane);
        float amax  = warp_reduce_max_abs(v);
        float d     = amax / 127.0f;
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        sm_qs[t][ib][lane] = (int8_t)max(-127, min(127, __float2int_rn(v * inv_d)));
        if (lane == 0) sm_d[t][ib] = d;
    }
    __syncthreads();

    int sub_row = lane >> 3;
    int sl      = lane & 7;
    int half_i  = sl >> 2;
    int p1      = (sl >> 1) & 1;
    int half16  = sl & 1;
    int ib0     = half_i * 4 + p1;
    int ib1     = ib0 + 2;
    int boff    = half16 * 16;
    int sh0     = p1 * 2;
    int sh1     = (p1 + 2) * 2;

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int d_local = warp * 8 + p * 4 + sub_row;
        int d_idx   = blk * 32 + d_local;
        int row     = d_idx * 4 + c;
        float d_blk = half_u16_to_f32(__ldg(W_d + row));
        uint4 qlv = __ldg(reinterpret_cast<const uint4*>(W_ql + (size_t)row * 128 + half_i * 64 + p1 * 32 + boff));
        uint4 qhv = __ldg(reinterpret_cast<const uint4*>(W_qh + (size_t)row * 64  + half_i * 32 + boff));
        float d0  = d_blk * (float)__ldg(W_sc + (size_t)row * 16 + ib0 * 2 + half16);
        int w00 = pack_q6_ptx(qlv.x, qhv.x >> sh0, false);
        int w01 = pack_q6_ptx(qlv.y, qhv.y >> sh0, false);
        int w02 = pack_q6_ptx(qlv.z, qhv.z >> sh0, false);
        int w03 = pack_q6_ptx(qlv.w, qhv.w >> sh0, false);

        float d1  = d_blk * (float)__ldg(W_sc + (size_t)row * 16 + ib1 * 2 + half16);
        int w10 = pack_q6_ptx(qlv.x, qhv.x >> sh1, true);
        int w11 = pack_q6_ptx(qlv.y, qhv.y >> sh1, true);
        int w12 = pack_q6_ptx(qlv.z, qhv.z >> sh1, true);
        int w13 = pack_q6_ptx(qlv.w, qhv.w >> sh1, true);

        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            const int* xp0 = reinterpret_cast<const int*>(sm_qs[t][ib0] + boff);
            int s0 = dp4a(w00, xp0[0], 0);
            s0     = dp4a(w01, xp0[1], s0);
            s0     = dp4a(w02, xp0[2], s0);
            s0     = dp4a(w03, xp0[3], s0);

            const int* xp1 = reinterpret_cast<const int*>(sm_qs[t][ib1] + boff);
            int s1 = dp4a(w10, xp1[0], 0);
            s1     = dp4a(w11, xp1[1], s1);
            s1     = dp4a(w12, xp1[2], s1);
            s1     = dp4a(w13, xp1[3], s1);

            float gv = d0 * sm_d[t][ib0] * (float)s0 + d1 * sm_d[t][ib1] * (float)s1;
            gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 4);
            gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 2);
            gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 1);
            if (sl == 0) {
                float gate = 1.0f / (1.0f + expf(-gv));
                g_hc_part[((size_t)t * 4 + c) * D + d_idx] =
                    __ldg(&xn[((size_t)t * 4 + c) * D + d_idx]) * gate;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        unsigned int done = atomicAdd(&g_hc_ctr[blk], 1u) + 1u;
        s_is_last = (done == 4u) ? 1 : 0;
        if (done == 4u) g_hc_ctr[blk] = 0u;
    }
    __syncthreads();
    if (!s_is_last) return;

    PDL_TRIGGER();
    for (int t = warp; t < TILE_M; t += 4) {
        int d_idx = blk * 32 + lane;
        size_t base = (size_t)t * 4 * D + d_idx;
        float v0 = ld_global_cg_f32(&g_hc_part[base + 0 * D]);
        float v1 = ld_global_cg_f32(&g_hc_part[base + 1 * D]);
        float v2 = ld_global_cg_f32(&g_hc_part[base + 2 * D]);
        float v3 = ld_global_cg_f32(&g_hc_part[base + 3 * D]);
        float out_v = ((v0 + v2) + (v1 + v3)) / 4.0f;
        if (cur_f32) cur_f32[(size_t)t * D + d_idx] = out_v;
        warp_store_q8_1(out_v, &cur_q8[(size_t)t * (D >> 5) + blk], lane);
    }
}

// Contiguous-C Interleaved SOA Q6_K HC_up+pre (32 lanes = 4 contiguous c=0..3 rows + PTX lop3, PDL!)
__global__ void __launch_bounds__(256, 4) hc_up_pre_gated_q8_q6_K_soa_kernel(
        const uint8_t* __restrict__ W_ql,    // [8192, 128] row = d_idx*4 + c
        const uint8_t* __restrict__ W_qh,    // [8192, 64]
        const int8_t*  __restrict__ W_sc,    // [8192, 16]
        const uint16_t* __restrict__ W_d,    // [8192]
        const float* __restrict__ lo_f32,
        const float* __restrict__ xn,
        float* __restrict__ cur_f32,
        block_q8_1* __restrict__ cur_q8,
        int hc, int D) {
    int blk  = blockIdx.x;
    int m    = blockIdx.y;
    int warp = threadIdx.y;
    int lane = threadIdx.x;

    __shared__ int8_t sm_qs[8][32];
    __shared__ float  sm_d[8];
    __shared__ float  s_cur[32];

    PDL_WAIT();
    {
        float v     = __ldg(lo_f32 + (size_t)m * 256 + warp * 32 + lane);
        float amax  = warp_reduce_max_abs(v);
        float d     = amax / 127.0f;
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        sm_qs[warp][lane] = (int8_t)max(-127, min(127, __float2int_rn(v * inv_d)));
        if (lane == 0) sm_d[warp] = d;
    }
    __syncthreads();

    int c      = lane >> 3; // 0..3 -> ALL 32 lanes read 4 CONTIGUOUS c-rows for the same d_idx!
    int sl     = lane & 7;
    int half_i = sl >> 2;
    int p1     = (sl >> 1) & 1;
    int half16 = sl & 1;
    int ib0    = half_i * 4 + p1;
    int ib1    = ib0 + 2;
    int boff   = half16 * 16;
    int sh0    = p1 * 2;
    int sh1    = (p1 + 2) * 2;

    const int* xp0 = reinterpret_cast<const int*>(sm_qs[ib0] + boff);
    const int* xp1 = reinterpret_cast<const int*>(sm_qs[ib1] + boff);
    int x00 = xp0[0], x01 = xp0[1], x02 = xp0[2], x03 = xp0[3];
    int x10 = xp1[0], x11 = xp1[1], x12 = xp1[2], x13 = xp1[3];
    float xd0 = sm_d[ib0], xd1 = sm_d[ib1];

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int d_local = warp * 4 + r;
        int d_idx   = blk * 32 + d_local;
        float contrib = 0.0f;
        if (c < hc) {
            int row = d_idx * 4 + c;
            float d_blk = half_u16_to_f32(__ldg(W_d + row));
            uint4 qlv = __ldg(reinterpret_cast<const uint4*>(W_ql + (size_t)row * 128 + half_i * 64 + p1 * 32 + boff));
            uint4 qhv = __ldg(reinterpret_cast<const uint4*>(W_qh + (size_t)row * 64  + half_i * 32 + boff));
            float d0 = d_blk * (float)__ldg(W_sc + (size_t)row * 16 + ib0 * 2 + half16);
            int s0 = dp4a(pack_q6_ptx(qlv.x, qhv.x >> sh0, false), x00, 0);
            s0     = dp4a(pack_q6_ptx(qlv.y, qhv.y >> sh0, false), x01, s0);
            s0     = dp4a(pack_q6_ptx(qlv.z, qhv.z >> sh0, false), x02, s0);
            s0     = dp4a(pack_q6_ptx(qlv.w, qhv.w >> sh0, false), x03, s0);

            float d1 = d_blk * (float)__ldg(W_sc + (size_t)row * 16 + ib1 * 2 + half16);
            int s1 = dp4a(pack_q6_ptx(qlv.x, qhv.x >> sh1, true), x10, 0);
            s1     = dp4a(pack_q6_ptx(qlv.y, qhv.y >> sh1, true), x11, s1);
            s1     = dp4a(pack_q6_ptx(qlv.z, qhv.z >> sh1, true), x12, s1);
            s1     = dp4a(pack_q6_ptx(qlv.w, qhv.w >> sh1, true), x13, s1);

            float gv = d0 * xd0 * (float)s0 + d1 * xd1 * (float)s1;
            gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 4);
            gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 2);
            gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 1);
            if (sl == 0) {
                float gate = 1.0f / (1.0f + expf(-gv));
                contrib = __ldg(&xn[((size_t)m * hc + c) * D + d_idx]) * gate;
            }
        }
        contrib += __shfl_xor_sync(0xFFFFFFFFu, contrib, 16);
        contrib += __shfl_xor_sync(0xFFFFFFFFu, contrib, 8);
        if (lane == 0) s_cur[d_local] = contrib;
    }
    __syncthreads();
    PDL_TRIGGER();

    if (warp == 0) {
        float out_v = s_cur[lane] / (float)hc;
        if (cur_f32) cur_f32[(size_t)m * D + blk * 32 + lane] = out_v;
        warp_store_q8_1(out_v, &cur_q8[(size_t)m * (D >> 5) + blk], lane);
    }
}

// Aligned SOA Q8_0 HC_up+pre (for output_hc_up & Q8_0 HC_up layers, 1x LDG.128, PDL!)
__global__ void __launch_bounds__(256, 4) hc_up_pre_gated_q8_q8_0_soa_kernel(
        const int8_t* __restrict__ W_qs,   // [hc*D, 256]
        const uint16_t* __restrict__ W_d,  // [hc*D, 8]
        const float* __restrict__ lo_f32,
        const float* __restrict__ xn,
        float* __restrict__ cur_f32,
        block_q8_1* __restrict__ cur_q8,
        int hc, int D) {
    int blk  = blockIdx.x;
    int m    = blockIdx.y;
    int warp = threadIdx.y;
    int lane = threadIdx.x;

    __shared__ int8_t sm_qs[8][32];
    __shared__ float  sm_d[8];
    __shared__ float  s_cur[32];

    PDL_WAIT();
    {
        float v     = __ldg(lo_f32 + (size_t)m * 256 + warp * 32 + lane);
        float amax  = warp_reduce_max_abs(v);
        float d     = amax / 127.0f;
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        sm_qs[warp][lane] = (int8_t)max(-127, min(127, __float2int_rn(v * inv_d)));
        if (lane == 0) sm_d[warp] = d;
    }
    __syncthreads();

    int sub_row = lane >> 4;
    int sl      = lane & 15;
    int bi      = sl >> 1;
    int half16  = sl & 1;

    const int* xp = reinterpret_cast<const int*>(sm_qs[bi] + half16 * 16);
    int x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    float xd = sm_d[bi];

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int d_local = warp * 4 + p * 2 + sub_row;
        int d_idx   = blk * 32 + d_local;
        float acc_cur = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < hc) {
                int row = c * D + d_idx;
                float wd = half_u16_to_f32(__ldg(W_d + (size_t)row * 8 + bi));
                int4  wq = __ldg(reinterpret_cast<const int4*>(W_qs + (size_t)row * 256 + bi * 32 + half16 * 16));
                int s = dp4a(wq.x, x0, 0);
                s     = dp4a(wq.y, x1, s);
                s     = dp4a(wq.z, x2, s);
                s     = dp4a(wq.w, x3, s);
                float gv = wd * xd * (float)s;
                gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 8);
                gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 4);
                gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 2);
                gv += __shfl_xor_sync(0xFFFFFFFFu, gv, 1);
                if (sl == 0) {
                    float gate = 1.0f / (1.0f + expf(-gv));
                    acc_cur += __ldg(&xn[((size_t)m * hc + c) * D + d_idx]) * gate;
                }
            }
        }
        if (sl == 0) s_cur[d_local] = acc_cur;
    }
    __syncthreads();
    PDL_TRIGGER();

    if (warp == 0) {
        float out_v = s_cur[lane] / (float)hc;
        if (cur_f32) cur_f32[(size_t)m * D + blk * 32 + lane] = out_v;
        warp_store_q8_1(out_v, &cur_q8[(size_t)m * (D >> 5) + blk], lane);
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
                                             const float* __restrict__ conv_state_in,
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

    const float* cs_rd = conv_state_in ? conv_state_in : conv_state;
    PDL_WAIT();
    float4 h0 = *reinterpret_cast<const float4*>(cs_rd + (size_t)0 * 8192 + c_base);
    float4 h1 = *reinterpret_cast<const float4*>(cs_rd + (size_t)1 * 8192 + c_base);
    float4 h2 = *reinterpret_cast<const float4*>(cs_rd + (size_t)2 * 8192 + c_base);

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

    PDL_TRIGGER();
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
                                       const float* __restrict__ state_in,
                                       float* __restrict__ attn_out,
                                       int M) {
    int h    = blockIdx.x;                             // 0..31
    int col  = blockIdx.y * blockDim.y + threadIdx.y;  // 0..127
    int lane = threadIdx.x;                            // 0..31
    if (col >= 128) return;

    int kh = h & 15;
    size_t col_off = ((size_t)h * 128 + col) * 128;
    const float* s_in  = (state_in ? state_in : state) + col_off;
    float*       s_out = state + col_off;

    // 128-bit LDG.128 / STG.128 coalesced state load/store (4 contiguous floats per lane -> 4x fewer LSU ops!)
    PDL_WAIT();
    float4 sv = *reinterpret_cast<const float4*>(s_in + lane * 4);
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

    PDL_TRIGGER();
    *reinterpret_cast<float4*>(s_out + lane * 4) = sv;
}

// =========================================================================
// Mega-GDN Kernel: Collapses gdn_conv1d_prep_qk_bg + gdn_recurrent_v + gdn_norm_gated_q8 into 1 launch!
// Grid: (32 heads, 4 col-blocks) = 128 CTAs (1 wave on 170 SMs), Block: (32, 8) = 256T (4 cols/warp)
// Deletes 60 launches/step + ALL Q/K/V/beta/gate/attn_out global traffic; 0.000000e+00 bit-exact!
// =========================================================================
static __device__ float        g_gdn_mega_out[32 * 16 * 128];
static __device__ unsigned int g_gdn_qk_ctr[16];
static __device__ unsigned int g_gdn_v_ctr[32];
static __device__ unsigned int g_gdn_norm_ctr[32];

template <int MAX_M>
__global__ void __launch_bounds__(256, 3) gdn_mega_step_q8_kernel(
        const float* __restrict__ qkvz,          // [M, 12288]
        const float* __restrict__ ba,            // [M, 64]
        const float* __restrict__ conv_w,        // [8192, 4]
        const float* __restrict__ ssm_dt,        // [32]
        const float* __restrict__ ssm_a,         // [32]
        const float* __restrict__ ssm_norm,      // [128]
        float* __restrict__ conv_state,          // [3, 8192]
        const float* __restrict__ conv_state_in, // optional separate read buffer
        float* __restrict__ ssm_state,           // [32, 128, 128] (or nullptr if FP16)
        const float* __restrict__ ssm_state_in,  // optional separate read buffer
        half*  __restrict__ ssm_state_f16,       // optional [32, 128, 128] canonicalized FP16!
        const half* __restrict__ ssm_state_in_f16,
        float* __restrict__ out_f32,             // optional [M, 4096]
        block_q8_1* __restrict__ out_q8,         // optional [M, 128]
        uint32_t*   __restrict__ out_mxq,        // optional [M, 1024] inline MXFP8!
        uint8_t*    __restrict__ out_mxs,        // optional [M_pad, 128] inline MXFP8!
        float* __restrict__ trace_qkv_pre,
        float* __restrict__ trace_q,
        float* __restrict__ trace_k,
        float* __restrict__ trace_v,
        float* __restrict__ trace_g,
        float* __restrict__ trace_b,
        const int32_t* __restrict__ d_M_actual,
        int M, int M_pad_mx, float eps) {
    int h     = blockIdx.x; // 0..31
    int c_blk = blockIdx.y; // 0..3 -> 32 cols/CTA -> 128 CTAs total!
    int warp  = threadIdx.y; // 0..7
    int lane  = threadIdx.x; // 0..31
    int tid   = warp * 32 + lane;
    int kh    = h & 15;
    int M_act = d_M_actual ? min(M, max(0, *d_M_actual)) : M;

    __shared__ float s_q[MAX_M][128];
    __shared__ float s_k[MAX_M][128];
    __shared__ float s_v[MAX_M][128];
    __shared__ float s_g[MAX_M];
    __shared__ float s_b[MAX_M];
    __shared__ float s_out[MAX_M][32];
    __shared__ int   s_write_qk;
    __shared__ int   s_write_v;
    __shared__ int   s_is_last;

    const float* cs_rd = conv_state_in ? conv_state_in : conv_state;
    PDL_WAIT();

    // Step 1: Warps 0, 1, 2 compute Q[kh], K[kh], V[h] Conv1d+SiLU+L2Norm+beta/gate in parallel!
    float4 ch0{}, ch1{}, ch2{};
    int my_c_base = 0;
    if (warp < 3) {
        int head_c = (warp == 0) ? kh : ((warp == 1) ? (16 + kh) : (32 + h));
        my_c_base = head_c * 128 + lane * 4;
        float4 w0 = *reinterpret_cast<const float4*>(conv_w + (size_t)(my_c_base + 0) * 4);
        float4 w1 = *reinterpret_cast<const float4*>(conv_w + (size_t)(my_c_base + 1) * 4);
        float4 w2 = *reinterpret_cast<const float4*>(conv_w + (size_t)(my_c_base + 2) * 4);
        float4 w3 = *reinterpret_cast<const float4*>(conv_w + (size_t)(my_c_base + 3) * 4);

        ch0 = *reinterpret_cast<const float4*>(cs_rd + (size_t)0 * 8192 + my_c_base);
        ch1 = *reinterpret_cast<const float4*>(cs_rd + (size_t)1 * 8192 + my_c_base);
        ch2 = *reinterpret_cast<const float4*>(cs_rd + (size_t)2 * 8192 + my_c_base);

        bool wr_trace = (c_blk == 0) && (warp == 2 || h < 16);
        for (int m = 0; m < M_act; ++m) {
            float4 xv = *reinterpret_cast<const float4*>(qkvz + (size_t)m * 12288 + my_c_base);
            if (wr_trace && trace_qkv_pre) {
                *reinterpret_cast<float4*>(trace_qkv_pre + (size_t)m * 8192 + my_c_base) = xv;
            }
            float a0 = w0.x * ch0.x + w0.y * ch1.x + w0.z * ch2.x + w0.w * xv.x;
            float a1 = w1.x * ch0.y + w1.y * ch1.y + w1.z * ch2.y + w1.w * xv.y;
            float a2 = w2.x * ch0.z + w2.y * ch1.z + w2.z * ch2.z + w2.w * xv.z;
            float a3 = w3.x * ch0.w + w3.y * ch1.w + w3.z * ch2.w + w3.w * xv.w;

            float y0 = a0 / (1.0f + expf(-a0));
            float y1 = a1 / (1.0f + expf(-a1));
            float y2 = a2 / (1.0f + expf(-a2));
            float y3 = a3 / (1.0f + expf(-a3));

            ch0 = ch1;
            ch1 = ch2;
            ch2 = xv;

            if (warp < 2) {
                float sum2 = warp_reduce_sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3);
                float inv  = rsqrtf(sum2 + eps);
                float4 yn  = make_float4(y0 * inv, y1 * inv, y2 * inv, y3 * inv);
                if (warp == 0) {
                    *reinterpret_cast<float4*>(&s_q[m][lane * 4]) = yn;
                    if (wr_trace && trace_q) *reinterpret_cast<float4*>(trace_q + (size_t)m * 2048 + kh * 128 + lane * 4) = yn;
                } else {
                    *reinterpret_cast<float4*>(&s_k[m][lane * 4]) = yn;
                    if (wr_trace && trace_k) *reinterpret_cast<float4*>(trace_k + (size_t)m * 2048 + kh * 128 + lane * 4) = yn;
                }
            } else {
                float4 yv = make_float4(y0, y1, y2, y3);
                *reinterpret_cast<float4*>(&s_v[m][lane * 4]) = yv;
                if (wr_trace && trace_v) *reinterpret_cast<float4*>(trace_v + (size_t)m * 4096 + h * 128 + lane * 4) = yv;
                if (lane == 0) {
                    float b_raw = ba[(size_t)m * 64 + h];
                    float a_raw = ba[(size_t)m * 64 + 32 + h] + ssm_dt[h];
                    float bv    = 1.0f / (1.0f + expf(-b_raw));
                    float sp    = (a_raw > 20.0f) ? a_raw : log1pf(expf(a_raw));
                    float gv_lg = sp * ssm_a[h];
                    s_b[m] = bv;
                    s_g[m] = expf(gv_lg);
                    if (wr_trace && trace_b) trace_b[(size_t)m * 32 + h] = bv;
                    if (wr_trace && trace_g) trace_g[(size_t)m * 32 + h] = gv_lg;
                }
            }
        }
    }
    __syncthreads();

    // Race-free conv_state writeback (safe even when conv_state_in == nullptr!):
    if (tid == 0) {
        if (conv_state_in != nullptr) {
            s_write_qk = (h < 16 && c_blk == 0) ? 1 : 0;
            s_write_v  = (c_blk == 0) ? 1 : 0;
        } else {
            unsigned int dqk = atomicAdd(&g_gdn_qk_ctr[kh], 1u) + 1u;
            s_write_qk = (dqk == 8u) ? 1 : 0;
            if (dqk == 8u) g_gdn_qk_ctr[kh] = 0u;
            unsigned int dv = atomicAdd(&g_gdn_v_ctr[h], 1u) + 1u;
            s_write_v = (dv == 4u) ? 1 : 0;
            if (dv == 4u) g_gdn_v_ctr[h] = 0u;
        }
    }
    __syncthreads();
    if ((warp < 2 && s_write_qk) || (warp == 2 && s_write_v)) {
        *reinterpret_cast<float4*>(conv_state + (size_t)0 * 8192 + my_c_base) = ch0;
        *reinterpret_cast<float4*>(conv_state + (size_t)1 * 8192 + my_c_base) = ch1;
        *reinterpret_cast<float4*>(conv_state + (size_t)2 * 8192 + my_c_base) = ch2;
    }

    // Step 2: All 8 warps run register-tiled DeltaNet recurrence on 32 columns (4 cols/warp)!
    int col_base = c_blk * 32 + warp * 4;
    size_t s_elem_off = ((size_t)h * 128 + col_base) * 128 + lane * 4;
    bool use_f16 = (ssm_state_f16 != nullptr);
    float4 sv0, sv1, sv2, sv3;
    if (use_f16) {
        const half* s_rd16 = (ssm_state_in_f16 ? ssm_state_in_f16 : ssm_state_f16) + s_elem_off;
        sv0 = ld_gdn_f16x4_cs(s_rd16 + 0 * 128);
        sv1 = ld_gdn_f16x4_cs(s_rd16 + 1 * 128);
        sv2 = ld_gdn_f16x4_cs(s_rd16 + 2 * 128);
        sv3 = ld_gdn_f16x4_cs(s_rd16 + 3 * 128);
    } else {
        const float* s_rd_base = (ssm_state_in ? ssm_state_in : ssm_state) + s_elem_off;
        sv0 = *reinterpret_cast<const float4*>(s_rd_base + 0 * 128);
        sv1 = *reinterpret_cast<const float4*>(s_rd_base + 1 * 128);
        sv2 = *reinterpret_cast<const float4*>(s_rd_base + 2 * 128);
        sv3 = *reinterpret_cast<const float4*>(s_rd_base + 3 * 128);
    }

    const float scale = 0.08838834764831845f;
    for (int m = 0; m < M_act; ++m) {
        float4 qt = *reinterpret_cast<const float4*>(&s_q[m][lane * 4]);
        float4 kt = *reinterpret_cast<const float4*>(&s_k[m][lane * 4]);
        float gv = s_g[m];
        float bv = s_b[m];

        auto step_col = [&](float4& sv, int r) {
            float vt = s_v[m][col_base + r];
            float kv = warp_reduce_sum(sv.x * kt.x + sv.y * kt.y + sv.z * kt.z + sv.w * kt.w);
            float delta = (vt - gv * kv) * bv;
            sv.x = gv * sv.x + kt.x * delta;
            sv.y = gv * sv.y + kt.y * delta;
            sv.z = gv * sv.z + kt.z * delta;
            sv.w = gv * sv.w + kt.w * delta;
            float ov = warp_reduce_sum(sv.x * qt.x + sv.y * qt.y + sv.z * qt.z + sv.w * qt.w);
            if (lane == 0) s_out[m][warp * 4 + r] = ov * scale;
            if (use_f16) gdn_round_f16_canonical(sv);
        };
        step_col(sv0, 0);
        step_col(sv1, 1);
        step_col(sv2, 2);
        step_col(sv3, 3);
    }

    if (use_f16) {
        half* s_wr16 = ssm_state_f16 + s_elem_off;
        st_gdn_f16x4_cs(s_wr16 + 0 * 128, sv0);
        st_gdn_f16x4_cs(s_wr16 + 1 * 128, sv1);
        st_gdn_f16x4_cs(s_wr16 + 2 * 128, sv2);
        st_gdn_f16x4_cs(s_wr16 + 3 * 128, sv3);
    } else {
        float* s_wr_base = ssm_state + s_elem_off;
        *reinterpret_cast<float4*>(s_wr_base + 0 * 128) = sv0;
        *reinterpret_cast<float4*>(s_wr_base + 1 * 128) = sv1;
        *reinterpret_cast<float4*>(s_wr_base + 2 * 128) = sv2;
        *reinterpret_cast<float4*>(s_wr_base + 3 * 128) = sv3;
    }
    __syncthreads();

    // Step 3: Write this CTA's 32 columns to L2-resident g_gdn_mega_out; last of 4 CTAs runs RMSNorm+Gate+Q8_1/MXFP8!
    for (int m = warp; m < M_act; m += 8) {
        g_gdn_mega_out[((size_t)h * MAX_M + m) * 128 + c_blk * 32 + lane] = s_out[m][lane];
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        unsigned int done = atomicAdd(&g_gdn_norm_ctr[h], 1u) + 1u;
        s_is_last = (done == 4u) ? 1 : 0;
        if (done == 4u) g_gdn_norm_ctr[h] = 0u;
    }
    __syncthreads();
    if (!s_is_last) return;

    PDL_TRIGGER();
    for (int m = warp; m < M_act; m += 8) {
        const float* x  = g_gdn_mega_out + ((size_t)h * MAX_M + m) * 128;
        const float* z  = qkvz + (size_t)m * 12288 + 8192 + h * 128;
        float*       y  = out_f32 ? (out_f32 + (size_t)m * 4096 + h * 128) : nullptr;
        block_q8_1*  qb = out_q8  ? (out_q8  + (size_t)m * 128  + h * 4)   : nullptr;

        float v0 = ld_global_cg_f32(x + 0  + lane);
        float v1 = ld_global_cg_f32(x + 32 + lane);
        float v2 = ld_global_cg_f32(x + 64 + lane);
        float v3 = ld_global_cg_f32(x + 96 + lane);
        float sum2 = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        float inv  = rsqrtf(sum2 / 128.0f + eps);

        float vals[4] = {v0, v1, v2, v3};
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            int idx = b * 32 + lane;
            float g  = 1.0f / (1.0f + expf(-z[idx]));
            float yv = vals[b] * inv * __ldg(ssm_norm + idx) * g;
            if (y) y[idx] = yv;
            if (qb) warp_store_q8_1(yv, &qb[b], lane);
            if (out_mxq && out_mxs) {
                size_t blk_idx = (size_t)m * 128 + h * 4 + b;
                k_warp_store_mxfp8(yv, out_mxq + blk_idx * 8, out_mxs + blk_idx, lane);
            }
        }
    }
    if (out_mxs && M_act < M_pad_mx) {
        for (int m = M_act + warp; m < M_pad_mx; m += 8) {
            if (lane < 4) out_mxs[(size_t)m * 128 + h * 4 + lane] = 0u;
        }
    }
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
        const half*  __restrict__ d_state_snap_f16,
        half*  __restrict__ d_state_f16,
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
    bool use_f16 = (d_state_f16 != nullptr);
    float4 sv = use_f16 ? ld_gdn_f16x4_cs(d_state_snap_f16 + state_off)
                        : *reinterpret_cast<const float4*>(d_state_snap + state_off);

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
        if (use_f16) gdn_round_f16_canonical(sv);
    }

    if (use_f16) st_gdn_f16x4_cs(d_state_f16 + state_off, sv);
    else         *reinterpret_cast<float4*>(d_state + state_off) = sv;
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
                    g.exp_id     = exp;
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
// Fused 128-CTA F32 Router GEMM (256x2048) + L2-Coherent Last-CTA Top-8 + Parallel Group Builder!
// Deletes all 40 serial moe_router_topk_and_build_groups launches & replaces 1-thread global writes with parallel writes!
// -------------------------------------------------------------------------
static __device__ unsigned int g_router_done_ctr = 0;

__device__ __forceinline__ void router_load8_f32(const float* p, float dst[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    ldg256_f32(p, dst);
#else
    float4 a = __ldg(reinterpret_cast<const float4*>(p));
    float4 b = __ldg(reinterpret_cast<const float4*>(p + 4));
    dst[0] = a.x; dst[1] = a.y; dst[2] = a.z; dst[3] = a.w;
    dst[4] = b.x; dst[5] = b.y; dst[6] = b.z; dst[7] = b.w;
#endif
}

template <int TILE_M>
__global__ void __launch_bounds__(256, 4) moe_router_f32_topk_build_groups_kernel(
        const float* __restrict__ W,          // [256, 2048] F32
        const float* __restrict__ W_shexp,    // optional [1, 2048] F32 (CTA 256!)
        const float* __restrict__ X,          // [M, 2048] F32
        float* __restrict__ logits,           // [M, 256] scratch
        float* __restrict__ sh_scalar_out,    // optional [M]
        const uint8_t* __restrict__ gate_base,
        const uint8_t* __restrict__ up_base,
        const uint8_t* __restrict__ down_base,
        size_t gate_exp_bytes, size_t up_exp_bytes, size_t down_exp_bytes,
        GGMLType gate_type, GGMLType up_type, GGMLType down_type,
        ExpertGroupTask* __restrict__ groups_out,
        int32_t* __restrict__ n_groups_out,
        int K_top) {
    int row  = blockIdx.x; // 0..255 = router rows, 256 = optional shexp_scalar!
    int tid  = threadIdx.x; // 0..255 -> 1 thread reads 8 floats via LDG.256 -> ALL 2048 floats in 1 instruction!
    int warp = tid >> 5;    // 0..7
    int lane = tid & 31;    // 0..31

    PDL_WAIT();
    const float* wrow = (row < 256) ? (W + (size_t)row * 2048) : W_shexp;
    float wv[8];
    router_load8_f32(wrow + tid * 8, wv);

    float acc[TILE_M];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        float xv[8];
        router_load8_f32(X + (size_t)m * 2048 + tid * 8, xv);
        acc[m] = (wv[0]*xv[0] + wv[1]*xv[1]) + (wv[2]*xv[2] + wv[3]*xv[3])
               + (wv[4]*xv[4] + wv[5]*xv[5]) + (wv[6]*xv[6] + wv[7]*xv[7]);
    }

    __shared__ float s_red[8][TILE_M];
    __shared__ int   s_is_last;

    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        float v = warp_reduce_sum(acc[m]);
        if (lane == 0) s_red[warp][m] = v;
    }
    __syncthreads();

    if (warp == 0 && lane < TILE_M) {
        float sum = (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane])
                  + (s_red[4][lane] + s_red[5][lane]) + (s_red[6][lane] + s_red[7][lane]);
        if (row < 256) logits[(size_t)lane * 256 + row] = sum;
        else           sh_scalar_out[lane] = sum;
    }
    if (row == 256) return;

    // Single __threadfence() in tid==0 after __syncthreads() across 256 CTAs
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        unsigned int done = atomicAdd(&g_router_done_ctr, 1u) + 1u;
        s_is_last = (done == 256u) ? 1 : 0;
        if (done == 256u) g_router_done_ctr = 0u;
    }
    __syncthreads();
    if (!s_is_last) return;

    // Last CTA (256T = 8 warps): warps 0..TILE_M-1 run L2-coherent softmax + top-K in parallel!
    __shared__ int32_t s_ids[8][8];
    __shared__ float   s_w[8][8];

    if (warp < TILE_M) {
        const float* rptr = logits + (size_t)warp * 256;
        float v[8];
        float lmax = -FLT_MAX;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float x = ld_global_cg_f32(rptr + lane + j * 32);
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

        float sel_w[8];
        int   sel_id[8];
        float wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < K_top) {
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
        }
        if (lane == 0) {
            float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : (1.0f / (float)K_top);
            for (int k = 0; k < K_top; ++k) {
                s_ids[warp][k] = sel_id[k];
                s_w[warp][k]   = sel_w[k] * inv_w;
            }
        }
    }
    __syncthreads();

    if constexpr (TILE_M == 1) {
        // M=1 ZERO-DEDUP FAST PATH: all K_top experts are distinct -> direct parallel write!
        PDL_TRIGGER();
        if (tid == 0) *n_groups_out = K_top;
        if (tid < K_top) {
            int exp = s_ids[0][tid];
            ExpertGroupTask g{};
            g.gate_ptr   = gate_base + (size_t)exp * gate_exp_bytes;
            g.up_ptr     = up_base   + (size_t)exp * up_exp_bytes;
            g.down_ptr   = down_base + (size_t)exp * down_exp_bytes;
            g.gate_type  = gate_type;
            g.up_type    = up_type;
            g.down_type  = down_type;
            g.n_toks     = 1;
            g.inter_base = tid;
            g.exp_id     = exp;
            g.tok_idx[0] = 0;
            g.weight[0]  = s_w[0][tid];
            g.slot_k[0]  = (uint8_t)tid;
            groups_out[tid] = g;
        }
        return;
    }

    // M > 1: Deterministic 256-thread LPT (multi-token-first!) warp-ballot dedup (0 atomics!)
    // Bucket 0: heavy multi-token experts (my_nt >= 2) launch FIRST in Wave 1!
    // Bucket 1: fast single-token experts (my_nt == 1) fill the tail wave (eliminates MoE straggler tails!).
    __shared__ uint8_t s_exp_id[64];
    __shared__ uint8_t s_nt[64];
    __shared__ uint8_t s_ti[64][8];
    __shared__ uint8_t s_sk[64][8];
    __shared__ float   s_wt[64][8];
    __shared__ int32_t s_ib[64];
    __shared__ int32_t s_wcnt_hi[8];
    __shared__ int32_t s_wcnt_lo[8];
    __shared__ int32_t s_woff_hi[8];
    __shared__ int32_t s_woff_lo[8];
    __shared__ int32_t s_ng;

    int my_nt = 0;
    uint8_t l_ti[8], l_sk[8];
    float   l_wt[8];
    #pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < K_top && s_ids[tm][k] == tid) {
                l_ti[my_nt] = (uint8_t)tm;
                l_sk[my_nt] = (uint8_t)k;
                l_wt[my_nt] = s_w[tm][k];
                my_nt++;
            }
        }
    }
    unsigned int bmask_hi = __ballot_sync(0xFFFFFFFFu, my_nt >= 2);
    unsigned int bmask_lo = __ballot_sync(0xFFFFFFFFu, my_nt == 1);
    if (lane == 0) {
        s_wcnt_hi[warp] = __popc(bmask_hi);
        s_wcnt_lo[warp] = __popc(bmask_lo);
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        int acc_g = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { s_woff_hi[w] = acc_g; acc_g += s_wcnt_hi[w]; }
        #pragma unroll
        for (int w = 0; w < 8; ++w) { s_woff_lo[w] = acc_g; acc_g += s_wcnt_lo[w]; }
        s_ng = acc_g;
        *n_groups_out = acc_g;
    }
    __syncthreads();
    if (my_nt > 0) {
        unsigned int lo_mask = (1u << lane) - 1u;
        int my_gi = (my_nt >= 2)
                  ? (s_woff_hi[warp] + __popc(bmask_hi & lo_mask))
                  : (s_woff_lo[warp] + __popc(bmask_lo & lo_mask));
        s_exp_id[my_gi] = (uint8_t)tid;
        s_nt[my_gi]     = (uint8_t)my_nt;
        for (int i = 0; i < my_nt; ++i) {
            s_ti[my_gi][i] = l_ti[i];
            s_sk[my_gi][i] = l_sk[i];
            s_wt[my_gi][i] = l_wt[i];
        }
    }
    __syncthreads();
    int ng = s_ng;
    if (tid == 0) {
        int cursor = 0;
        for (int i = 0; i < ng; ++i) { s_ib[i] = cursor; cursor += s_nt[i]; }
    }
    __syncthreads();

    // Parallel global write of ALL ng ExpertGroupTask structs simultaneously!
    PDL_TRIGGER();
    if (tid < ng) {
        int exp = s_exp_id[tid];
        int nt  = s_nt[tid];
        ExpertGroupTask g;
        g.gate_ptr   = gate_base + (size_t)exp * gate_exp_bytes;
        g.up_ptr     = up_base   + (size_t)exp * up_exp_bytes;
        g.down_ptr   = down_base + (size_t)exp * down_exp_bytes;
        g.gate_type  = gate_type;
        g.up_type    = up_type;
        g.down_type  = down_type;
        g.n_toks     = nt;
        g.inter_base = s_ib[tid];
        g.exp_id     = exp;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            g.tok_idx[i] = (i < nt) ? (int32_t)s_ti[tid][i] : 0;
            g.weight[i]  = (i < nt) ? s_wt[tid][i] : 0.0f;
            g.slot_k[i]  = (i < nt) ? s_sk[tid][i] : 0;
        }
        groups_out[tid] = g;
    }
}

// -------------------------------------------------------------------------
// 170-SM Pure-VRAM MoE Phase 1: 8 rows/CTA (512 CTAs at M=1 = 3.01 waves!)
// Supports SMEM codebook (USE_LDG_GRID=false) OR Blackwell L1-Direct __ldg (USE_LDG_GRID=true)!
// -------------------------------------------------------------------------
template <GGMLType WTYPE, int CUR_N, bool USE_LDG_GRID>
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
        coop4_iq_smem_grid_dot<WTYPE, CUR_N, USE_LDG_GRID>(wg_ptr, row, b0, nb_w, sm, s_grid64, s_grid32, lane, gv);
        coop4_iq_smem_grid_dot<WTYPE, CUR_N, USE_LDG_GRID>(wu_ptr, row, b0, nb_w, sm, s_grid64, s_grid32, lane, uv);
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

template <GGMLType WTYPE, bool USE_LDG_GRID = false>
__global__ void __launch_bounds__(256, 3) moe_gate_up_silu_f32_typed_kernel(
        const ExpertGroupTask* __restrict__ groups,
        int max_groups,
        const int32_t* __restrict__ d_n_groups,
        const block_q8_1* __restrict__ x_q8,
        float* __restrict__ inter_f32,
        int K, int inter) {
    int g = blockIdx.y;
    PDL_WAIT();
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
    __shared__ uint64_t s_grid64[USE_LDG_GRID ? 1 : IqGridTraits<WTYPE>::N64];
    __shared__ uint32_t s_grid32[USE_LDG_GRID ? 1 : IqGridTraits<WTYPE>::N32];

    load_grp_to_smem(s_grp, groups, g, tid);
    if constexpr (!USE_LDG_GRID) {
        load_iq_grid_to_smem<WTYPE>(s_grid64, s_grid32, tid);
    }
    __syncthreads();

    int n_toks = s_grp.n_toks;
    for (int t0 = 0; t0 < n_toks; t0 += 4) {
        int cur_n = min(4, n_toks - t0);
        const int32_t* ti = s_grp.tok_idx + t0;
        int ibase = s_grp.inter_base + t0;
        if (cur_n == 1)      moe_gate_up_f32_pass<WTYPE, 1, USE_LDG_GRID>(s_grp.gate_ptr, s_grp.up_ptr, x_q8, ti, sm, s_grid64, s_grid32, inter_f32, row, ibase, inter, nb_w, nb_x, lane, tid);
        else if (cur_n == 2) moe_gate_up_f32_pass<WTYPE, 2, USE_LDG_GRID>(s_grp.gate_ptr, s_grp.up_ptr, x_q8, ti, sm, s_grid64, s_grid32, inter_f32, row, ibase, inter, nb_w, nb_x, lane, tid);
        else if (cur_n == 3) moe_gate_up_f32_pass<WTYPE, 3, USE_LDG_GRID>(s_grp.gate_ptr, s_grp.up_ptr, x_q8, ti, sm, s_grid64, s_grid32, inter_f32, row, ibase, inter, nb_w, nb_x, lane, tid);
        else                 moe_gate_up_f32_pass<WTYPE, 4, USE_LDG_GRID>(s_grp.gate_ptr, s_grp.up_ptr, x_q8, ti, sm, s_grid64, s_grid32, inter_f32, row, ibase, inter, nb_w, nb_x, lane, tid);
    }
    PDL_TRIGGER();
}

// -------------------------------------------------------------------------
// Zero-Extra-VRAM Aligned SOA MoE GateUp (IQ2_XS LDG.64, IQ2_S LDG.32, IQ4_XS LDG.128 + L1 __ldg LUT + PDL!)
// -------------------------------------------------------------------------
template <GGMLType WTYPE, int CUR_N>
__device__ __forceinline__ void coop4_iq_soa_dot(const void* __restrict__ w_base,
                                                 int row, int b0, int nb_w, size_t tot_blk,
                                                 const SmemBCF<4>& sm,
                                                 int lane, float* acc) {
    int b  = b0 + (lane >> 3);
    int ib = lane & 7;
    if (b >= nb_w) return;
    const uint8_t* ep = reinterpret_cast<const uint8_t*>(w_base);
    size_t bi = (size_t)row * nb_w + b;

    if constexpr (WTYPE == GGML_TYPE_IQ2_XS) {
        const uint2*    qs64 = reinterpret_cast<const uint2*>(ep);
        const uint8_t*  sc_p = ep + tot_blk * 64;
        const uint16_t* d_p  = reinterpret_cast<const uint16_t*>(sc_p + tot_blk * 8);
        uint2 q64   = __ldg(qs64 + bi * 8 + ib); // SINGLE 64-bit LDG.64 (256B coalesced per warp!)
        uint8_t sc  = __ldg(sc_p + bi * 8 + ib);
        float d     = half_u16_to_f32(__ldg(d_p + bi));
        float db0   = d * (0.5f + (float)(sc & 0xFu)) * 0.25f;
        float db1   = d * (0.5f + (float)(sc >>  4)) * 0.25f;
        uint32_t q0 = q64.x & 0xFFFFu, q1 = q64.x >> 16, q2 = q64.y & 0xFFFFu, q3 = q64.y >> 16;
        uint64_t g0 = iq_lut64<WTYPE, true>(nullptr, q0 & 511u), g1 = iq_lut64<WTYPE, true>(nullptr, q1 & 511u);
        uint64_t g2 = iq_lut64<WTYPE, true>(nullptr, q2 & 511u), g3 = iq_lut64<WTYPE, true>(nullptr, q3 & 511u);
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
        const uint32_t* idx32 = reinterpret_cast<const uint32_t*>(ep);
        const uint32_t* sgn32 = reinterpret_cast<const uint32_t*>(ep + tot_blk * 32);
        const uint8_t*  qh_p  = ep + tot_blk * 64;
        const uint8_t*  sc_p  = qh_p + tot_blk * 8;
        const uint16_t* d_p   = reinterpret_cast<const uint16_t*>(sc_p + tot_blk * 8);
        uint32_t q4 = __ldg(idx32 + bi * 8 + ib); // SINGLE aligned 32-bit LDG.32 (128B coalesced!)
        uint32_t s4 = __ldg(sgn32 + bi * 8 + ib); // SINGLE aligned 32-bit LDG.32 (128B coalesced!)
        uint32_t qh = __ldg(qh_p  + bi * 8 + ib);
        uint8_t  sc = __ldg(sc_p  + bi * 8 + ib);
        float d     = half_u16_to_f32(__ldg(d_p + bi));
        float db0   = d * (0.5f + (float)(sc & 0xFu)) * 0.25f;
        float db1   = d * (0.5f + (float)(sc >>  4)) * 0.25f;
        uint64_t g0 = iq_lut64<WTYPE, true>(nullptr, ((q4 >>  0) & 0xFFu) | ((qh << 8) & 0x300u));
        uint64_t g1 = iq_lut64<WTYPE, true>(nullptr, ((q4 >>  8) & 0xFFu) | ((qh << 6) & 0x300u));
        uint64_t g2 = iq_lut64<WTYPE, true>(nullptr, ((q4 >> 16) & 0xFFu) | ((qh << 4) & 0x300u));
        uint64_t g3 = iq_lut64<WTYPE, true>(nullptr, ((q4 >> 24) & 0xFFu) | ((qh << 2) & 0x300u));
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
    } else if constexpr (WTYPE == GGML_TYPE_IQ4_XS) {
        const uint4*    qs128 = reinterpret_cast<const uint4*>(ep);
        const uint8_t*  scl_p = ep + tot_blk * 128;
        const uint16_t* sch_p = reinterpret_cast<const uint16_t*>(scl_p + tot_blk * 4);
        const uint16_t* d_p   = sch_p + tot_blk;
        uint4 qv    = __ldg(qs128 + bi * 8 + ib); // SINGLE 128-bit LDG.128 (512B coalesced!)
        float d     = half_u16_to_f32(__ldg(d_p + bi));
        uint8_t slb = __ldg(scl_p + bi * 4 + (ib >> 1));
        uint16_t sh = __ldg(sch_p + bi);
        int ls      = ((slb >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        float dl    = d * (float)(ls - 32);
        int wl0 = decode_iq4nl_4x(pack4_lo_nibbles(qv.x)), wl1 = decode_iq4nl_4x(pack4_lo_nibbles(qv.y));
        int wl2 = decode_iq4nl_4x(pack4_lo_nibbles(qv.z)), wl3 = decode_iq4nl_4x(pack4_lo_nibbles(qv.w));
        int wh0 = decode_iq4nl_4x(pack4_hi_nibbles(qv.x)), wh1 = decode_iq4nl_4x(pack4_hi_nibbles(qv.y));
        int wh2 = decode_iq4nl_4x(pack4_hi_nibbles(qv.z)), wh3 = decode_iq4nl_4x(pack4_hi_nibbles(qv.w));
        #pragma unroll
        for (int t = 0; t < CUR_N; ++t) {
            int4 xlo = sm.q0[t][lane], xhi = sm.q1[t][lane];
            int s = dp4a(wl0, xlo.x, 0); s = dp4a(wl1, xlo.y, s); s = dp4a(wl2, xlo.z, s); s = dp4a(wl3, xlo.w, s);
            s     = dp4a(wh0, xhi.x, s); s = dp4a(wh1, xhi.y, s); s = dp4a(wh2, xhi.z, s); s = dp4a(wh3, xhi.w, s);
            acc[t] += dl * sm.ds0[t][lane].x * (float)s;
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ2_XXS) {
        const uint2*    qs64 = reinterpret_cast<const uint2*>(ep);
        const uint16_t* d_p  = reinterpret_cast<const uint16_t*>(ep + tot_blk * 64);
        uint2 aux   = __ldg(qs64 + bi * 8 + ib); // SINGLE 64-bit LDG.64 (256B coalesced!)
        float db    = half_u16_to_f32(__ldg(d_p + bi)) * (0.5f + (float)(aux.y >> 28)) * 0.25f;
        uint64_t g0 = __ldg(&C_IQ2XXS_GRID[(aux.x >>  0) & 0xFFu]);
        uint64_t g1 = __ldg(&C_IQ2XXS_GRID[(aux.x >>  8) & 0xFFu]);
        uint64_t g2 = __ldg(&C_IQ2XXS_GRID[(aux.x >> 16) & 0xFFu]);
        uint64_t g3 = __ldg(&C_IQ2XXS_GRID[(aux.x >> 24) & 0xFFu]);
        uint32_t s0 = ksigns_iq2xs_popc((aux.y >>  0) & 127u), s1 = ksigns_iq2xs_popc((aux.y >>  7) & 127u);
        uint32_t s2 = ksigns_iq2xs_popc((aux.y >> 14) & 127u), s3 = ksigns_iq2xs_popc((aux.y >> 21) & 127u);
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
    } else if constexpr (WTYPE == GGML_TYPE_IQ3_XXS) {
        const uint2*    qs64 = reinterpret_cast<const uint2*>(ep);
        const uint32_t* auxp = reinterpret_cast<const uint32_t*>(ep + tot_blk * 64);
        const uint16_t* d_p  = reinterpret_cast<const uint16_t*>(ep + tot_blk * 96);
        uint2    q64   = __ldg(qs64 + bi * 8 + ib);
        uint32_t aux32 = __ldg(auxp + bi * 8 + ib);
        float    db    = half_u16_to_f32(__ldg(d_p + bi)) * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        uint32_t s0 = ksigns_iq2xs_popc((aux32 >>  0) & 127u), s1 = ksigns_iq2xs_popc((aux32 >>  7) & 127u);
        uint32_t s2 = ksigns_iq2xs_popc((aux32 >> 14) & 127u), s3 = ksigns_iq2xs_popc((aux32 >> 21) & 127u);
        int wl0 = apply_iq_signs_4x(__ldg(&C_IQ3XXS_GRID[(q64.x >>  0) & 0xFFu]), s0 & 0xFu);
        int wl1 = apply_iq_signs_4x(__ldg(&C_IQ3XXS_GRID[(q64.x >>  8) & 0xFFu]), s0 >> 4);
        int wl2 = apply_iq_signs_4x(__ldg(&C_IQ3XXS_GRID[(q64.x >> 16) & 0xFFu]), s1 & 0xFu);
        int wl3 = apply_iq_signs_4x(__ldg(&C_IQ3XXS_GRID[(q64.x >> 24) & 0xFFu]), s1 >> 4);
        int wh0 = apply_iq_signs_4x(__ldg(&C_IQ3XXS_GRID[(q64.y >>  0) & 0xFFu]), s2 & 0xFu);
        int wh1 = apply_iq_signs_4x(__ldg(&C_IQ3XXS_GRID[(q64.y >>  8) & 0xFFu]), s2 >> 4);
        int wh2 = apply_iq_signs_4x(__ldg(&C_IQ3XXS_GRID[(q64.y >> 16) & 0xFFu]), s3 & 0xFu);
        int wh3 = apply_iq_signs_4x(__ldg(&C_IQ3XXS_GRID[(q64.y >> 24) & 0xFFu]), s3 >> 4);
        #pragma unroll
        for (int t = 0; t < CUR_N; ++t) {
            int4 xlo = sm.q0[t][lane], xhi = sm.q1[t][lane];
            int s = dp4a(wl0, xlo.x, 0); s = dp4a(wl1, xlo.y, s); s = dp4a(wl2, xlo.z, s); s = dp4a(wl3, xlo.w, s);
            s     = dp4a(wh0, xhi.x, s); s = dp4a(wh1, xhi.y, s); s = dp4a(wh2, xhi.z, s); s = dp4a(wh3, xhi.w, s);
            acc[t] += db * sm.ds0[t][lane].x * (float)s;
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ3_S) {
        const uint2*    qs64 = reinterpret_cast<const uint2*>(ep);
        const uint32_t* sgnp = reinterpret_cast<const uint32_t*>(ep + tot_blk * 64);
        const uint8_t*  qh_p = ep + tot_blk * 96;
        const uint8_t*  sc_p = ep + tot_blk * 104;
        const uint16_t* d_p  = reinterpret_cast<const uint16_t*>(ep + tot_blk * 108);
        uint2    q64 = __ldg(qs64 + bi * 8 + ib);
        uint32_t s4  = __ldg(sgnp + bi * 8 + ib);
        uint32_t qh  = __ldg(qh_p + bi * 8 + ib);
        uint8_t  scb = __ldg(sc_p + bi * 4 + (ib >> 1));
        uint8_t  sc4 = (ib & 1) ? (scb >> 4) : (scb & 0xFu);
        float    db  = half_u16_to_f32(__ldg(d_p + bi)) * (float)(1 + 2 * sc4);
        int wl0 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((q64.x >>  0) & 0xFFu) | ((qh << 8) & 256u)]), (s4 >>  0) & 0xFu);
        int wl1 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((q64.x >>  8) & 0xFFu) | ((qh << 7) & 256u)]), (s4 >>  4) & 0xFu);
        int wl2 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((q64.x >> 16) & 0xFFu) | ((qh << 6) & 256u)]), (s4 >>  8) & 0xFu);
        int wl3 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((q64.x >> 24) & 0xFFu) | ((qh << 5) & 256u)]), (s4 >> 12) & 0xFu);
        int wh0 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((q64.y >>  0) & 0xFFu) | ((qh << 4) & 256u)]), (s4 >> 16) & 0xFu);
        int wh1 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((q64.y >>  8) & 0xFFu) | ((qh << 3) & 256u)]), (s4 >> 20) & 0xFu);
        int wh2 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((q64.y >> 16) & 0xFFu) | ((qh << 2) & 256u)]), (s4 >> 24) & 0xFu);
        int wh3 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((q64.y >> 24) & 0xFFu) | ((qh << 1) & 256u)]), (s4 >> 28) & 0xFu);
        #pragma unroll
        for (int t = 0; t < CUR_N; ++t) {
            int4 xlo = sm.q0[t][lane], xhi = sm.q1[t][lane];
            int s = dp4a(wl0, xlo.x, 0); s = dp4a(wl1, xlo.y, s); s = dp4a(wl2, xlo.z, s); s = dp4a(wl3, xlo.w, s);
            s     = dp4a(wh0, xhi.x, s); s = dp4a(wh1, xhi.y, s); s = dp4a(wh2, xhi.z, s); s = dp4a(wh3, xhi.w, s);
            acc[t] += db * sm.ds0[t][lane].x * (float)s;
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ1_S) {
        const uint32_t* qsp = reinterpret_cast<const uint32_t*>(ep);
        const uint16_t* qhp = reinterpret_cast<const uint16_t*>(ep + tot_blk * 32);
        const uint16_t* d_p = reinterpret_cast<const uint16_t*>(ep + tot_blk * 48);
        uint32_t q4  = __ldg(qsp + bi * 8 + ib);
        uint16_t qh  = __ldg(qhp + bi * 8 + ib);
        float    db  = half_u16_to_f32(__ldg(d_p + bi)) * (float)(2 * ((qh >> 12) & 7) + 1) * 0.125f;
        uint32_t lut = (qh & 0x8000u) ? 0x0007FFF7u : 0x000901F9u;
        uint32_t sel0 = __ldg(&C_IQ1S_SEL32[((q4 >>  0) & 0xFFu) | (((uint32_t)(qh >> 0) & 7u) << 8)]);
        uint32_t sel1 = __ldg(&C_IQ1S_SEL32[((q4 >>  8) & 0xFFu) | (((uint32_t)(qh >> 3) & 7u) << 8)]);
        uint32_t sel2 = __ldg(&C_IQ1S_SEL32[((q4 >> 16) & 0xFFu) | (((uint32_t)(qh >> 6) & 7u) << 8)]);
        uint32_t sel3 = __ldg(&C_IQ1S_SEL32[((q4 >> 24) & 0xFFu) | (((uint32_t)(qh >> 9) & 7u) << 8)]);
        int wl0 = (int)__byte_perm(lut, 0u, sel0), wl1 = (int)__byte_perm(lut, 0u, sel0 >> 16);
        int wl2 = (int)__byte_perm(lut, 0u, sel1), wl3 = (int)__byte_perm(lut, 0u, sel1 >> 16);
        int wh0 = (int)__byte_perm(lut, 0u, sel2), wh1 = (int)__byte_perm(lut, 0u, sel2 >> 16);
        int wh2 = (int)__byte_perm(lut, 0u, sel3), wh3 = (int)__byte_perm(lut, 0u, sel3 >> 16);
        #pragma unroll
        for (int t = 0; t < CUR_N; ++t) {
            int4 xlo = sm.q0[t][lane], xhi = sm.q1[t][lane];
            int s = dp4a(wl0, xlo.x, 0); s = dp4a(wl1, xlo.y, s); s = dp4a(wl2, xlo.z, s); s = dp4a(wl3, xlo.w, s);
            s     = dp4a(wh0, xhi.x, s); s = dp4a(wh1, xhi.y, s); s = dp4a(wh2, xhi.z, s); s = dp4a(wh3, xhi.w, s);
            acc[t] += db * sm.ds0[t][lane].x * (float)s;
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ1_M) {
        const uint32_t* qsp = reinterpret_cast<const uint32_t*>(ep);
        const uint16_t* qhp = reinterpret_cast<const uint16_t*>(ep + tot_blk * 32);
        const uint2*    scp = reinterpret_cast<const uint2*>(ep + tot_blk * 48);
        uint32_t q4  = __ldg(qsp + bi * 8 + ib);
        uint16_t qh2 = __ldg(qhp + bi * 8 + ib);
        uint2    scv = __ldg(scp + bi); // SINGLE 64-bit LDG.64 loads all 4 uint16_t scales!
        uint32_t sc0 = scv.x & 0xFFFFu, sc1 = scv.x >> 16, sc2 = scv.y & 0xFFFFu, sc3 = scv.y >> 16;
        uint16_t d16 = (uint16_t)((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
        float    d   = half_u16_to_f32(d16) * 0.125f;
        uint32_t sci = (ib & 4) ? ((ib & 2) ? sc3 : sc2) : ((ib & 2) ? sc1 : sc0);
        int sh_sc    = 6 * (ib & 1);
        float db0    = d * (float)(2 * ((sci >> (sh_sc + 0)) & 7) + 1);
        float db1    = d * (float)(2 * ((sci >> (sh_sc + 3)) & 7) + 1);
        uint32_t qh0 = qh2 & 0xFFu, qh1 = qh2 >> 8;
        uint32_t sel0 = __ldg(&C_IQ1S_SEL32[((q4 >>  0) & 0xFFu) | ((qh0 << 8) & 0x700u)]);
        uint32_t sel1 = __ldg(&C_IQ1S_SEL32[((q4 >>  8) & 0xFFu) | ((qh0 << 4) & 0x700u)]);
        uint32_t sel2 = __ldg(&C_IQ1S_SEL32[((q4 >> 16) & 0xFFu) | ((qh1 << 8) & 0x700u)]);
        uint32_t sel3 = __ldg(&C_IQ1S_SEL32[((q4 >> 24) & 0xFFu) | ((qh1 << 4) & 0x700u)]);
        uint32_t lut0 = (qh0 & 0x08u) ? 0x0007FFF7u : 0x000901F9u;
        uint32_t lut1 = (qh0 & 0x80u) ? 0x0007FFF7u : 0x000901F9u;
        uint32_t lut2 = (qh1 & 0x08u) ? 0x0007FFF7u : 0x000901F9u;
        uint32_t lut3 = (qh1 & 0x80u) ? 0x0007FFF7u : 0x000901F9u;
        int wl0 = (int)__byte_perm(lut0, 0u, sel0), wl1 = (int)__byte_perm(lut0, 0u, sel0 >> 16);
        int wl2 = (int)__byte_perm(lut1, 0u, sel1), wl3 = (int)__byte_perm(lut1, 0u, sel1 >> 16);
        int wh0 = (int)__byte_perm(lut2, 0u, sel2), wh1 = (int)__byte_perm(lut2, 0u, sel2 >> 16);
        int wh2 = (int)__byte_perm(lut3, 0u, sel3), wh3 = (int)__byte_perm(lut3, 0u, sel3 >> 16);
        #pragma unroll
        for (int t = 0; t < CUR_N; ++t) {
            int4 xlo = sm.q0[t][lane], xhi = sm.q1[t][lane];
            int sl = dp4a(wl0, xlo.x, 0); sl = dp4a(wl1, xlo.y, sl); sl = dp4a(wl2, xlo.z, sl); sl = dp4a(wl3, xlo.w, sl);
            int sh = dp4a(wh0, xhi.x, 0); sh = dp4a(wh1, xhi.y, sh); sh = dp4a(wh2, xhi.z, sh); sh = dp4a(wh3, xhi.w, sh);
            acc[t] += sm.ds0[t][lane].x * (db0 * (float)sl + db1 * (float)sh);
        }
    }
}

template <int CUR_N>
__device__ __forceinline__ void coop4_iq_soa_dot_runtime(
        GGMLType wt, const void* __restrict__ w_base,
        int row, int b0, int nb_w, size_t tot_blk,
        const SmemBCF<4>& sm, int lane, float* acc) {
    switch (wt) {
        case GGML_TYPE_IQ1_S:   coop4_iq_soa_dot<GGML_TYPE_IQ1_S,   CUR_N>(w_base, row, b0, nb_w, tot_blk, sm, lane, acc); break;
        case GGML_TYPE_IQ1_M:   coop4_iq_soa_dot<GGML_TYPE_IQ1_M,   CUR_N>(w_base, row, b0, nb_w, tot_blk, sm, lane, acc); break;
        case GGML_TYPE_IQ2_XXS: coop4_iq_soa_dot<GGML_TYPE_IQ2_XXS, CUR_N>(w_base, row, b0, nb_w, tot_blk, sm, lane, acc); break;
        case GGML_TYPE_IQ2_XS:  coop4_iq_soa_dot<GGML_TYPE_IQ2_XS,  CUR_N>(w_base, row, b0, nb_w, tot_blk, sm, lane, acc); break;
        case GGML_TYPE_IQ2_S:   coop4_iq_soa_dot<GGML_TYPE_IQ2_S,   CUR_N>(w_base, row, b0, nb_w, tot_blk, sm, lane, acc); break;
        case GGML_TYPE_IQ3_XXS: coop4_iq_soa_dot<GGML_TYPE_IQ3_XXS, CUR_N>(w_base, row, b0, nb_w, tot_blk, sm, lane, acc); break;
        case GGML_TYPE_IQ3_S:   coop4_iq_soa_dot<GGML_TYPE_IQ3_S,   CUR_N>(w_base, row, b0, nb_w, tot_blk, sm, lane, acc); break;
        default:                coop4_iq_soa_dot<GGML_TYPE_IQ4_XS,  CUR_N>(w_base, row, b0, nb_w, tot_blk, sm, lane, acc); break;
    }
}

template <GGMLType WTYPE, int CUR_N>
__device__ __forceinline__ void moe_gate_up_f32_soa_pass(
        const void* __restrict__ wg_ptr, const void* __restrict__ wu_ptr,
        const block_q8_1* __restrict__ x_q8, const int32_t* ti,
        SmemBCF<4>& sm,
        float* __restrict__ inter_f32, int row, int inter_base, int inter,
        int nb_w, int nb_x, size_t tot_blk, int lane, int tid) {
    float gv[CUR_N], uv[CUR_N];
    #pragma unroll
    for (int t = 0; t < CUR_N; ++t) { gv[t] = 0.0f; uv[t] = 0.0f; }

    for (int b0 = 0; b0 < nb_w; b0 += 4) {
        load_x4_bcf_iq4xs<4>(x_q8, ti, sm, CUR_N, nb_x, b0, nb_w, tid, 256);
        __syncthreads();
        coop4_iq_soa_dot<WTYPE, CUR_N>(wg_ptr, row, b0, nb_w, tot_blk, sm, lane, gv);
        coop4_iq_soa_dot<WTYPE, CUR_N>(wu_ptr, row, b0, nb_w, tot_blk, sm, lane, uv);
        __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < CUR_N; ++t) {
        float g = warp_reduce_sum(gv[t]);
        float u = warp_reduce_sum(uv[t]);
        if (lane == 0) inter_f32[(size_t)(inter_base + t) * inter + row] = (g / (1.0f + expf(-g))) * u;
    }
}

template <GGMLType WTYPE>
__global__ void __launch_bounds__(256, 4) moe_gate_up_silu_f32_soa_kernel(
        const ExpertGroupTask* __restrict__ groups,
        int max_groups, const int32_t* __restrict__ d_n_groups,
        const block_q8_1* __restrict__ x_q8, float* __restrict__ inter_f32,
        int K, int inter) {
    int g = blockIdx.y;
    PDL_WAIT();
    int n_groups = d_n_groups ? (*d_n_groups) : max_groups;
    if (g >= n_groups) return;

    int warp = threadIdx.y;
    int lane = threadIdx.x;
    int tid  = warp * 32 + lane;
    int row  = blockIdx.x * 8 + warp;
    int nb_x = K >> 5;
    int nb_w = K >> 8;
    size_t tot_blk = (size_t)inter * nb_w;

    __shared__ ExpertGroupTask s_grp;
    __shared__ SmemBCF<4> sm;
    load_grp_to_smem(s_grp, groups, g, tid);
    __syncthreads();

    int n_toks = s_grp.n_toks;
    for (int t0 = 0; t0 < n_toks; t0 += 4) {
        int cur_n = min(4, n_toks - t0);
        const int32_t* ti = s_grp.tok_idx + t0;
        int ibase = s_grp.inter_base + t0;
        if (cur_n == 1)      moe_gate_up_f32_soa_pass<WTYPE, 1>(s_grp.gate_ptr, s_grp.up_ptr, x_q8, ti, sm, inter_f32, row, ibase, inter, nb_w, nb_x, tot_blk, lane, tid);
        else if (cur_n == 2) moe_gate_up_f32_soa_pass<WTYPE, 2>(s_grp.gate_ptr, s_grp.up_ptr, x_q8, ti, sm, inter_f32, row, ibase, inter, nb_w, nb_x, tot_blk, lane, tid);
        else if (cur_n == 3) moe_gate_up_f32_soa_pass<WTYPE, 3>(s_grp.gate_ptr, s_grp.up_ptr, x_q8, ti, sm, inter_f32, row, ibase, inter, nb_w, nb_x, tot_blk, lane, tid);
        else                 moe_gate_up_f32_soa_pass<WTYPE, 4>(s_grp.gate_ptr, s_grp.up_ptr, x_q8, ti, sm, inter_f32, row, ibase, inter, nb_w, nb_x, tot_blk, lane, tid);
    }
    PDL_TRIGGER();
}

// -------------------------------------------------------------------------
// Fused 32-Row/CTA Persistent SOA MoE GateUp + SiLU + Inline Q8_1 / MXFP8 / NVFP4 Epilogue!
// Supports ALL 8 IQ types & mixed <GT, UT> pairs, persistent work-stealing grid (0 dead CTAs)!
// EPI: 0 = Q8_1, 1 = MXFP8 (e4m3+ue8m0), 2 = NVFP4 (e2m1+ue4m3+S_GU)
// -------------------------------------------------------------------------
template <int EPI>
__device__ __forceinline__ void moe_gate_up_store_epilogue(
        float v, int pair_idx, int inter, int blk_x, int lane,
        block_q8_1* __restrict__ inter_q8,
        uint32_t*   __restrict__ inter_mxq,
        uint8_t*    __restrict__ inter_mxsf,
        uint32_t*   __restrict__ inter_nvq,
        uint8_t*    __restrict__ inter_nvsf,
        float*      __restrict__ inter_nvs) {
    if constexpr (EPI == 0) {
        (void)inter_mxq; (void)inter_mxsf; (void)inter_nvq; (void)inter_nvsf; (void)inter_nvs;
        warp_store_q8_1(v, &inter_q8[(size_t)pair_idx * (inter >> 5) + blk_x], lane);
    } else if constexpr (EPI == 1) {
        (void)inter_q8; (void)inter_nvq; (void)inter_nvsf; (void)inter_nvs;
        size_t blk_idx = (size_t)pair_idx * (inter >> 5) + blk_x;
        k_warp_store_mxfp8(v, inter_mxq + blk_idx * 8, inter_mxsf + blk_idx, lane);
    } else if constexpr (EPI == 2) {
        (void)inter_q8; (void)inter_mxq; (void)inter_mxsf;
        k_warp_store_nvfp4_inter(v,
                                 inter_nvq  + (size_t)pair_idx * ((inter >> 5) * 4) + blk_x * 4,
                                 inter_nvsf + (size_t)pair_idx * ((inter >> 5) * 2) + blk_x * 2,
                                 inter_nvs  + pair_idx,
                                 blk_x, lane);
    } else {
        // EPI == 3: Coalesced FP32 output (inter_nvs holds float* inter_f32!) for exact dynamic-scale NVFP4 quant!
        (void)inter_q8; (void)inter_mxq; (void)inter_mxsf; (void)inter_nvq; (void)inter_nvsf;
        inter_nvs[(size_t)pair_idx * inter + blk_x * 32 + lane] = v;
    }
}

template <GGMLType GT, GGMLType UT, int EPI, int CUR_N>
__device__ __forceinline__ void moe_gate_up_soa_pair_pass(
        GGMLType rt_gt, GGMLType rt_ut,
        const void* __restrict__ wg_ptr, const void* __restrict__ wu_ptr,
        const block_q8_1* __restrict__ x_q8, const int32_t* ti,
        SmemBCF<4>& sm, float s_act[4][32],
        block_q8_1* __restrict__ inter_q8,
        uint32_t*   __restrict__ inter_mxq,  uint8_t* __restrict__ inter_mxsf,
        uint32_t*   __restrict__ inter_nvq,  uint8_t* __restrict__ inter_nvsf, float* __restrict__ inter_nvs,
        int base_row, int inter_base, int inter,
        int nb_w, int nb_x, size_t tot_blk, int blk_x, int warp, int lane, int tid) {
    float gv[4][CUR_N], uv[4][CUR_N];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int t = 0; t < CUR_N; ++t) { gv[r][t] = 0.0f; uv[r][t] = 0.0f; }
    }

    for (int b0 = 0; b0 < nb_w; b0 += 4) {
        load_x4_bcf_iq4xs<4>(x_q8, ti, sm, CUR_N, nb_x, b0, nb_w, tid, 256);
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if constexpr (GT == GGML_TYPE_F32) coop4_iq_soa_dot_runtime<CUR_N>(rt_gt, wg_ptr, base_row + r, b0, nb_w, tot_blk, sm, lane, gv[r]);
            else                               coop4_iq_soa_dot<GT, CUR_N>(wg_ptr, base_row + r, b0, nb_w, tot_blk, sm, lane, gv[r]);
            if constexpr (UT == GGML_TYPE_F32) coop4_iq_soa_dot_runtime<CUR_N>(rt_ut, wu_ptr, base_row + r, b0, nb_w, tot_blk, sm, lane, uv[r]);
            else                               coop4_iq_soa_dot<UT, CUR_N>(wu_ptr, base_row + r, b0, nb_w, tot_blk, sm, lane, uv[r]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int t = 0; t < CUR_N; ++t) {
            float g = warp_reduce_sum(gv[r][t]);
            float u = warp_reduce_sum(uv[r][t]);
            if (lane == 0) s_act[t][warp * 4 + r] = (g / (1.0f + expf(-g))) * u;
        }
    }
    __syncthreads();

    if (warp < CUR_N) {
        moe_gate_up_store_epilogue<EPI>(
            s_act[warp][lane], inter_base + warp, inter, blk_x, lane,
            inter_q8, inter_mxq, inter_mxsf, inter_nvq, inter_nvsf, inter_nvs);
    }
    __syncthreads();
}

template <GGMLType GT, GGMLType UT, int EPI>
__global__ void __launch_bounds__(256, 3) moe_gate_up_silu_soa_pair_kernel(
        const ExpertGroupTask* __restrict__ groups,
        int max_groups, const int32_t* __restrict__ d_n_groups,
        const block_q8_1* __restrict__ x_q8,
        block_q8_1* __restrict__ inter_q8,
        uint32_t*   __restrict__ inter_mxq,  uint8_t* __restrict__ inter_mxsf,
        uint32_t*   __restrict__ inter_nvq,  uint8_t* __restrict__ inter_nvsf, float* __restrict__ inter_nvs,
        int K, int inter) {
    PDL_WAIT();
    int n_groups = d_n_groups ? (*d_n_groups) : max_groups;
    int tiles_x  = inter >> 5; // 16 for inter=512
    int tot_tiles = n_groups * tiles_x;
    if (blockIdx.x >= tot_tiles) return;

    int warp   = threadIdx.y;
    int lane   = threadIdx.x;
    int tid    = warp * 32 + lane;
    int nb_x   = K >> 5;
    int nb_w   = K >> 8;
    size_t tot_blk = (size_t)inter * nb_w;

    __shared__ ExpertGroupTask s_grp;
    __shared__ SmemBCF<4> sm;
    __shared__ float s_act[4][32];

    for (int tile_idx = blockIdx.x; tile_idx < tot_tiles; tile_idx += gridDim.x) {
        int g     = tile_idx / tiles_x;
        int blk_x = tile_idx - g * tiles_x;
        int base_row = blk_x * 32 + warp * 4;

        load_grp_to_smem(s_grp, groups, g, tid);
        __syncthreads();

        int n_toks = s_grp.n_toks;
        for (int t0 = 0; t0 < n_toks; t0 += 4) {
            int cur_n = min(4, n_toks - t0);
            const int32_t* ti = s_grp.tok_idx + t0;
            int ibase = s_grp.inter_base + t0;
            if (cur_n == 1)      moe_gate_up_soa_pair_pass<GT, UT, EPI, 1>(s_grp.gate_type, s_grp.up_type, s_grp.gate_ptr, s_grp.up_ptr, x_q8, ti, sm, s_act, inter_q8, inter_mxq, inter_mxsf, inter_nvq, inter_nvsf, inter_nvs, base_row, ibase, inter, nb_w, nb_x, tot_blk, blk_x, warp, lane, tid);
            else if (cur_n == 2) moe_gate_up_soa_pair_pass<GT, UT, EPI, 2>(s_grp.gate_type, s_grp.up_type, s_grp.gate_ptr, s_grp.up_ptr, x_q8, ti, sm, s_act, inter_q8, inter_mxq, inter_mxsf, inter_nvq, inter_nvsf, inter_nvs, base_row, ibase, inter, nb_w, nb_x, tot_blk, blk_x, warp, lane, tid);
            else if (cur_n == 3) moe_gate_up_soa_pair_pass<GT, UT, EPI, 3>(s_grp.gate_type, s_grp.up_type, s_grp.gate_ptr, s_grp.up_ptr, x_q8, ti, sm, s_act, inter_q8, inter_mxq, inter_mxsf, inter_nvq, inter_nvsf, inter_nvs, base_row, ibase, inter, nb_w, nb_x, tot_blk, blk_x, warp, lane, tid);
            else                 moe_gate_up_soa_pair_pass<GT, UT, EPI, 4>(s_grp.gate_type, s_grp.up_type, s_grp.gate_ptr, s_grp.up_ptr, x_q8, ti, sm, s_act, inter_q8, inter_mxq, inter_mxsf, inter_nvq, inter_nvsf, inter_nvs, base_row, ibase, inter, nb_w, nb_x, tot_blk, blk_x, warp, lane, tid);
        }
        __syncthreads();
    }
    PDL_TRIGGER();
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

template <GGMLType WTYPE, int CUR_N, int ROWS_PER_WARP, bool USE_LDG_GRID>
__device__ __forceinline__ void moe_down_typed_rows(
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
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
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
                uint64_t g64  = iq_lut64<WTYPE, USE_LDG_GRID>(s_grid64, gidx);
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
                uint64_t g64 = iq_lut64<WTYPE, USE_LDG_GRID>(s_grid64, q & 511u);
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
                uint64_t g64  = iq_lut64<WTYPE, USE_LDG_GRID>(s_grid64, (aux0 >> (8 * sub)) & 0xFFu);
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
                int w0 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, ldg_moe(&blk.qs[8 * sb + 2 * sub + 0])), sgn & 0xFu);
                int w1 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, ldg_moe(&blk.qs[8 * sb + 2 * sub + 1])), sgn >> 4);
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
                int w0 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, g0), sgn & 0xFu);
                int w1 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, g1), sgn >> 4);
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
            } else if constexpr (WTYPE == GGML_TYPE_IQ1_S) {
                const block_iq1_s& blk = (reinterpret_cast<const block_iq1_s*>(s_grp.down_ptr) + (size_t)row * 2)[b];
                uint16_t qh   = ldg_moe_u16_u(&blk.qh[sb]);
                uint32_t gidx = (uint32_t)ldg_moe(&blk.qs[ig]) | (((uint32_t)(qh >> (3 * sub)) & 7u) << 8);
                uint32_t sel  = iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, gidx);
                uint32_t lut  = (qh & 0x8000u) ? 0x0007FFF7u : 0x000901F9u;
                int w0 = (int)__byte_perm(lut, 0u, sel);
                int w1 = (int)__byte_perm(lut, 0u, sel >> 16);
                float dl = half_u16_to_f32(ldg_moe_u16_u(&blk.d)) * (float)(2 * ((qh >> 12) & 7) + 1) * 0.125f;
                #pragma unroll
                for (int t = 0; t < CUR_N; ++t) {
                    if (CUR_N < 4 || t < cur_n) {
                        int id = dp4a(w0, sm.q[b][sb][t][sub * 2 + 0], 0);
                        id     = dp4a(w1, sm.q[b][sb][t][sub * 2 + 1], id);
                        acc[t] += (dl * sm.d[b][sb][t]) * (float)id;
                    }
                }
            } else if constexpr (WTYPE == GGML_TYPE_IQ1_M) {
                const block_iq1_m& blk = (reinterpret_cast<const block_iq1_m*>(s_grp.down_ptr) + (size_t)row * 2)[b];
                uint16_t sc0 = ldg_moe_u16_u(blk.scales + 0), sc1 = ldg_moe_u16_u(blk.scales + 2);
                uint16_t sc2 = ldg_moe_u16_u(blk.scales + 4), sc3 = ldg_moe_u16_u(blk.scales + 6);
                uint16_t d16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
                uint16_t sci = (sb < 4) ? ((sb < 2) ? sc0 : sc1) : ((sb < 6) ? sc2 : sc3);
                int sh_sc = 6 * (sb & 1) + (is_hi ? 3 : 0);
                float dl = half_u16_to_f32(d16) * (float)(2 * ((sci >> sh_sc) & 7) + 1) * 0.125f;
                uint32_t qhb  = ldg_moe(&blk.qh[2 * sb + is_hi]);
                uint32_t gidx = (uint32_t)ldg_moe(&blk.qs[ig]) | (((sub & 1) ? (qhb << 4) : (qhb << 8)) & 0x700u);
                uint32_t sel  = iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, gidx);
                uint32_t lut  = (qhb & ((sub & 1) ? 0x80u : 0x08u)) ? 0x0007FFF7u : 0x000901F9u;
                int w0 = (int)__byte_perm(lut, 0u, sel);
                int w1 = (int)__byte_perm(lut, 0u, sel >> 16);
                #pragma unroll
                for (int t = 0; t < CUR_N; ++t) {
                    if (CUR_N < 4 || t < cur_n) {
                        int id = dp4a(w0, sm.q[b][sb][t][sub * 2 + 0], 0);
                        id     = dp4a(w1, sm.q[b][sb][t][sub * 2 + 1], id);
                        acc[t] += (dl * sm.d[b][sb][t]) * (float)id;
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

template <GGMLType WTYPE, int ROWS_PER_WARP = 4, bool USE_LDG_GRID = false>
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

    int warp = threadIdx.y; // 0..7
    int lane = threadIdx.x;
    int tid  = warp * 32 + lane;

    __shared__ ExpertGroupTask s_grp;
    __shared__ SmemBCFDown sm;
    __shared__ int8_t sm_tmp_q[8][32];
    __shared__ uint64_t s_grid64[USE_LDG_GRID ? 1 : IqGridTraits<WTYPE>::N64];
    __shared__ uint32_t s_grid32[USE_LDG_GRID ? 1 : IqGridTraits<WTYPE>::N32];

    load_grp_to_smem(s_grp, groups, g, tid);
    if constexpr (!USE_LDG_GRID) {
        load_iq_grid_to_smem<WTYPE>(s_grid64, s_grid32, tid);
    }
    __syncthreads();

    int n_toks   = s_grp.n_toks;
    int base_row = blockIdx.x * (ROWS_PER_WARP * 8) + warp * ROWS_PER_WARP;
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

        if (cur_n == 1)      moe_down_typed_rows<WTYPE, 1, ROWS_PER_WARP, USE_LDG_GRID>(s_grp, sm, s_grid64, s_grid32, part_out, base_row, t0, 1,     D, K_experts, lane);
        else if (cur_n == 2) moe_down_typed_rows<WTYPE, 2, ROWS_PER_WARP, USE_LDG_GRID>(s_grp, sm, s_grid64, s_grid32, part_out, base_row, t0, 2,     D, K_experts, lane);
        else                 moe_down_typed_rows<WTYPE, 4, ROWS_PER_WARP, USE_LDG_GRID>(s_grp, sm, s_grid64, s_grid32, part_out, base_row, t0, cur_n, D, K_experts, lane);
        __syncthreads();
    }
}

// -------------------------------------------------------------------------
// Pre-Quantize MoE GateUp inter_f32 [M*8, 512] -> inter_q8 [M*8, 16] ONCE
// + Coalesced-Write Normal-__ldg MoE Down (32 rows/CTA, PDL!)
// -------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4) quantize_moe_inter_f32_to_q8_1_kernel(
        const float* __restrict__ inter_f32, // [n_pairs, 512]
        block_q8_1* __restrict__ inter_q8,   // [n_pairs, 16]
        int n_pairs) {
    int pair = blockIdx.x;
    if (pair >= n_pairs) return;
    int warp = threadIdx.y; // 0..7
    int lane = threadIdx.x; // 0..31
    PDL_WAIT();
    const float* src = inter_f32 + (size_t)pair * 512;
    block_q8_1*  dst = inter_q8  + (size_t)pair * 16;
    warp_store_q8_1(__ldg(src + (warp + 0) * 32 + lane), &dst[warp + 0], lane);
    PDL_TRIGGER();
    warp_store_q8_1(__ldg(src + (warp + 8) * 32 + lane), &dst[warp + 8], lane);
}

__device__ __forceinline__ uint16_t ldg_u16_coal(const void* p) {
    return __ldg(reinterpret_cast<const uint16_t*>(p));
}
__device__ __forceinline__ int ldg_i32_coal(const void* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (int)__ldg(h) | ((int)__ldg(h + 1) << 16);
}

template <GGMLType WTYPE, int CUR_N, int ROWS_PER_WARP, bool USE_LDG_GRID>
__device__ __forceinline__ void moe_down_typed_rows_coal(
        const ExpertGroupTask& s_grp,
        const SmemBCFDown& sm,
        const uint64_t* __restrict__ s_grid64,
        const uint32_t* __restrict__ s_grid32,
        float s_out[4][ROWS_PER_WARP * 8],
        int base_cta, int t0, int cur_n,
        int D, int warp, int lane) {
    int sb    = lane >> 2;
    int sub   = lane & 3;
    int is_hi = (sub >= 2) ? 1 : 0;
    int ig    = sb * 4 + sub;
    (void)s_grid64; (void)s_grid32; (void)is_hi; (void)ig;

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        int row = base_cta + warp * ROWS_PER_WARP + r;
        if (row >= D) break;
        float acc[CUR_N];
        #pragma unroll
        for (int t = 0; t < CUR_N; ++t) acc[t] = 0.0f;

        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            if constexpr (WTYPE == GGML_TYPE_IQ2_S) {
                const block_iq2_s& blk = (reinterpret_cast<const block_iq2_s*>(s_grp.down_ptr) + (size_t)row * 2)[b];
                float d     = half_u16_to_f32(__ldg(&blk.d)) * 0.125f;
                uint8_t scb = __ldg(&blk.scales[sb]);
                float dl    = d * (float)(2 * (is_hi ? (scb >> 4) : (scb & 0xF)) + 1);
                uint32_t gidx = (uint32_t)__ldg(&blk.qs[ig]) | ((((uint32_t)__ldg(&blk.qh[sb]) >> (2 * sub)) & 3u) << 8);
                uint64_t g64  = iq_lut64<WTYPE, USE_LDG_GRID>(s_grid64, gidx);
                uint8_t  sgn  = __ldg(&blk.qs[32 + ig]);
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
                uint16_t q   = ldg_u16_coal(blk.qs + ig);
                uint64_t g64 = iq_lut64<WTYPE, USE_LDG_GRID>(s_grid64, q & 511u);
                uint32_t sgn = ksigns_iq2xs_popc(q >> 9);
                int w0 = apply_iq_signs_4x((uint32_t)g64,         sgn & 0xFu);
                int w1 = apply_iq_signs_4x((uint32_t)(g64 >> 32), sgn >> 4);
                uint8_t scb = __ldg(&blk.scales[sb]);
                float dl = half_u16_to_f32(ldg_u16_coal(&blk.d)) * (0.5f + (float)(is_hi ? (scb >> 4) : (scb & 0xFu))) * 0.25f;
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
                uint32_t aux0 = (uint32_t)ldg_i32_coal(blk.qs + 4 * sb + 0);
                uint32_t aux1 = (uint32_t)ldg_i32_coal(blk.qs + 4 * sb + 2);
                uint64_t g64  = iq_lut64<WTYPE, USE_LDG_GRID>(s_grid64, (aux0 >> (8 * sub)) & 0xFFu);
                uint32_t sgn  = ksigns_iq2xs_popc((aux1 >> (7 * sub)) & 127u);
                int w0 = apply_iq_signs_4x((uint32_t)g64,         sgn & 0xFu);
                int w1 = apply_iq_signs_4x((uint32_t)(g64 >> 32), sgn >> 4);
                float dl = half_u16_to_f32(ldg_u16_coal(&blk.d)) * (0.5f + (float)(aux1 >> 28)) * 0.25f;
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
                uint32_t aux32 = (uint32_t)ldg_i32_coal(blk.qs + 64 + 4 * sb);
                uint32_t sgn   = ksigns_iq2xs_popc((aux32 >> (7 * sub)) & 127u);
                int w0 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, __ldg(&blk.qs[8 * sb + 2 * sub + 0])), sgn & 0xFu);
                int w1 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, __ldg(&blk.qs[8 * sb + 2 * sub + 1])), sgn >> 4);
                float dl = half_u16_to_f32(ldg_u16_coal(&blk.d)) * (0.5f + (float)(aux32 >> 28)) * 0.5f;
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
                uint32_t qh  = __ldg(&blk.qh[sb]);
                uint32_t g0  = (uint32_t)__ldg(&blk.qs[8 * sb + 2 * sub + 0]) | (((qh >> (2 * sub))     & 1u) << 8);
                uint32_t g1  = (uint32_t)__ldg(&blk.qs[8 * sb + 2 * sub + 1]) | (((qh >> (2 * sub + 1)) & 1u) << 8);
                uint8_t  sgn = __ldg(&blk.signs[ig]);
                int w0 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, g0), sgn & 0xFu);
                int w1 = apply_iq_signs_4x(iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, g1), sgn >> 4);
                uint8_t sc4 = (sb & 1) ? (__ldg(&blk.scales[sb >> 1]) >> 4) : (__ldg(&blk.scales[sb >> 1]) & 0xFu);
                float dl = half_u16_to_f32(ldg_u16_coal(&blk.d)) * (float)(1 + 2 * sc4);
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
                float d = half_u16_to_f32(__ldg(&blk.d));
                int ls  = ((__ldg(&blk.scales_l[sb >> 1]) >> (4 * (sb & 1))) & 0xF) | (((__ldg(&blk.scales_h) >> (2 * sb)) & 3) << 4);
                float dl = d * (float)(ls - 32);
                uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(blk.qs + lane * 4));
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
                uint2 q2 = __ldg(reinterpret_cast<const uint2*>(blk.qs + (sb >> 1) * 32 + sub * 8));
                int sh = (sb & 1) * 4;
                int w0 = (int)((q2.x >> sh) & 0x0F0F0F0Fu);
                int w1 = (int)((q2.y >> sh) & 0x0F0F0F0Fu);
                float dl = half_u16_to_f32(__ldg(&blk.d)) * (float)sc;
                float dm = (sub == 0) ? (half_u16_to_f32(__ldg(&blk.dmin)) * (float)mn) : 0.0f;
                #pragma unroll
                for (int t = 0; t < CUR_N; ++t) {
                    if (CUR_N < 4 || t < cur_n) {
                        int id = dp4a(w0, sm.q[b][sb][t][sub * 2 + 0], 0);
                        id     = dp4a(w1, sm.q[b][sb][t][sub * 2 + 1], id);
                        acc[t] += (dl * sm.d[b][sb][t]) * (float)id - dm * sm.s[b][sb][t];
                    }
                }
            } else if constexpr (WTYPE == GGML_TYPE_IQ1_S) {
                const block_iq1_s& blk = (reinterpret_cast<const block_iq1_s*>(s_grp.down_ptr) + (size_t)row * 2)[b];
                uint16_t qh   = ldg_u16_coal(&blk.qh[sb]);
                uint32_t gidx = (uint32_t)__ldg(&blk.qs[ig]) | (((uint32_t)(qh >> (3 * sub)) & 7u) << 8);
                uint32_t sel  = iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, gidx);
                uint32_t lut  = (qh & 0x8000u) ? 0x0007FFF7u : 0x000901F9u;
                int w0 = (int)__byte_perm(lut, 0u, sel);
                int w1 = (int)__byte_perm(lut, 0u, sel >> 16);
                float dl = half_u16_to_f32(ldg_u16_coal(&blk.d)) * (float)(2 * ((qh >> 12) & 7) + 1) * 0.125f;
                #pragma unroll
                for (int t = 0; t < CUR_N; ++t) {
                    if (CUR_N < 4 || t < cur_n) {
                        int id = dp4a(w0, sm.q[b][sb][t][sub * 2 + 0], 0);
                        id     = dp4a(w1, sm.q[b][sb][t][sub * 2 + 1], id);
                        acc[t] += (dl * sm.d[b][sb][t]) * (float)id;
                    }
                }
            } else if constexpr (WTYPE == GGML_TYPE_IQ1_M) {
                const block_iq1_m& blk = (reinterpret_cast<const block_iq1_m*>(s_grp.down_ptr) + (size_t)row * 2)[b];
                uint16_t sc0 = ldg_u16_coal(blk.scales + 0), sc1 = ldg_u16_coal(blk.scales + 2);
                uint16_t sc2 = ldg_u16_coal(blk.scales + 4), sc3 = ldg_u16_coal(blk.scales + 6);
                uint16_t d16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
                uint16_t sci = (sb < 4) ? ((sb < 2) ? sc0 : sc1) : ((sb < 6) ? sc2 : sc3);
                int sh_sc = 6 * (sb & 1) + (is_hi ? 3 : 0);
                float dl = half_u16_to_f32(d16) * (float)(2 * ((sci >> sh_sc) & 7) + 1) * 0.125f;
                uint32_t qhb  = __ldg(&blk.qh[2 * sb + is_hi]);
                uint32_t gidx = (uint32_t)__ldg(&blk.qs[ig]) | (((sub & 1) ? (qhb << 4) : (qhb << 8)) & 0x700u);
                uint32_t sel  = iq_lut32<WTYPE, USE_LDG_GRID>(s_grid32, gidx);
                uint32_t lut  = (qhb & ((sub & 1) ? 0x80u : 0x08u)) ? 0x0007FFF7u : 0x000901F9u;
                int w0 = (int)__byte_perm(lut, 0u, sel);
                int w1 = (int)__byte_perm(lut, 0u, sel >> 16);
                #pragma unroll
                for (int t = 0; t < CUR_N; ++t) {
                    if (CUR_N < 4 || t < cur_n) {
                        int id = dp4a(w0, sm.q[b][sb][t][sub * 2 + 0], 0);
                        id     = dp4a(w1, sm.q[b][sb][t][sub * 2 + 1], id);
                        acc[t] += (dl * sm.d[b][sb][t]) * (float)id;
                    }
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < CUR_N; ++t) {
            if (CUR_N < 4 || t < cur_n) {
                float v = warp_reduce_sum(acc[t]);
                if (lane == 0) s_out[t][warp * ROWS_PER_WARP + r] = v * s_grp.weight[t0 + t];
            }
        }
    }
}

template <GGMLType WTYPE, int ROWS_PER_WARP = 4, bool USE_LDG_GRID = true>
__global__ void __launch_bounds__(256, 4) moe_down_part_from_q8_typed_kernel(
        const ExpertGroupTask* __restrict__ groups,
        int max_groups,
        const int32_t* __restrict__ d_n_groups,
        const block_q8_1* __restrict__ inter_q8,
        float* __restrict__ part_out,
        int D, int K_experts) {
    int g = blockIdx.y;
    PDL_WAIT();
    int n_groups = d_n_groups ? (*d_n_groups) : max_groups;
    if (g >= n_groups) return;

    int warp = threadIdx.y;
    int lane = threadIdx.x;
    int tid  = warp * 32 + lane;

    __shared__ ExpertGroupTask s_grp;
    __shared__ SmemBCFDown sm;
    __shared__ float s_out[4][ROWS_PER_WARP * 8];
    __shared__ uint64_t s_grid64[USE_LDG_GRID ? 1 : IqGridTraits<WTYPE>::N64];
    __shared__ uint32_t s_grid32[USE_LDG_GRID ? 1 : IqGridTraits<WTYPE>::N32];

    load_grp_to_smem(s_grp, groups, g, tid);
    if constexpr (!USE_LDG_GRID) {
        load_iq_grid_to_smem<WTYPE>(s_grid64, s_grid32, tid);
    }
    __syncthreads();

    int n_toks   = s_grp.n_toks;
    int base_cta = blockIdx.x * (ROWS_PER_WARP * 8);
    int n_rows   = min(ROWS_PER_WARP * 8, D - base_cta);

    for (int t0 = 0; t0 < n_toks; t0 += 4) {
        int cur_n    = min(4, n_toks - t0);
        int tot_ints = cur_n * 16 * 8;
        for (int idx = tid; idx < tot_ints; idx += 256) {
            int bid = idx >> 3;
            int w8  = idx & 7;
            int t   = bid >> 4;
            int blk = bid & 15;
            const block_q8_1& xb = inter_q8[(size_t)(s_grp.inter_base + t0 + t) * 16 + blk];
            sm.q[blk >> 3][blk & 7][t][w8] = __ldg(reinterpret_cast<const int*>(xb.qs) + w8);
            if (w8 == 0) {
                sm.d[blk >> 3][blk & 7][t] = __ldg(&xb.d);
                if constexpr (WTYPE == GGML_TYPE_Q4_K) sm.s[blk >> 3][blk & 7][t] = __ldg(&xb.s);
            }
        }
        __syncthreads();

        if (cur_n == 1)      moe_down_typed_rows_coal<WTYPE, 1, ROWS_PER_WARP, USE_LDG_GRID>(s_grp, sm, s_grid64, s_grid32, s_out, base_cta, t0, 1,     D, warp, lane);
        else if (cur_n == 2) moe_down_typed_rows_coal<WTYPE, 2, ROWS_PER_WARP, USE_LDG_GRID>(s_grp, sm, s_grid64, s_grid32, s_out, base_cta, t0, 2,     D, warp, lane);
        else                 moe_down_typed_rows_coal<WTYPE, 4, ROWS_PER_WARP, USE_LDG_GRID>(s_grp, sm, s_grid64, s_grid32, s_out, base_cta, t0, cur_n, D, warp, lane);
        __syncthreads();

        if (t0 + 4 >= n_toks) PDL_TRIGGER();
        for (int t = 0; t < cur_n; ++t) {
            size_t ri = (size_t)s_grp.tok_idx[t0 + t] * K_experts + s_grp.slot_k[t0 + t];
            if (tid < n_rows) part_out[ri * D + base_cta + tid] = s_out[t][tid];
        }
        if (t0 + 4 < n_toks) __syncthreads();
    }
}

// -------------------------------------------------------------------------
// Zero-Extra-VRAM Aligned SOA MoE Down (IQ2_S 64B, IQ3_XXS 128B, IQ4_XS 128B, IQ2_XS 128B + L1 __ldg LUT + PDL!)
// 16 lanes/block -> 32 lanes read BOTH blocks (K=512) in ONE coalesced warp load!
// -------------------------------------------------------------------------
template <GGMLType WTYPE, int CUR_N, int ROWS_PER_WARP>
__device__ __forceinline__ void moe_down_soa_rows(
        const ExpertGroupTask& s_grp, const SmemBCFDown& sm,
        float s_out[4][ROWS_PER_WARP * 8], int base_cta, int t0, int cur_n,
        int D, int warp, int lane) {
    const uint8_t* ep = reinterpret_cast<const uint8_t*>(s_grp.down_ptr);
    size_t tot = (size_t)D * 2;

    if constexpr (WTYPE == GGML_TYPE_IQ2_S) {
        const uint8_t*  E_idx = ep;
        const uint8_t*  E_sgn = E_idx + tot * 32;
        const uint8_t*  E_qh  = E_sgn + tot * 32;
        const uint8_t*  E_sc  = E_qh  + tot * 8;
        const uint16_t* E_d   = reinterpret_cast<const uint16_t*>(E_sc + tot * 8);
        int b = lane >> 4, ig2 = lane & 15, sb = ig2 >> 1, is_hi = ig2 & 1, sub0 = is_hi * 2;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int row = base_cta + warp * ROWS_PER_WARP + r;
            if (row >= D) break;
            float acc[CUR_N];
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) acc[t] = 0.0f;
            uint16_t idx2 = __ldg(reinterpret_cast<const uint16_t*>(E_idx + (size_t)row * 64) + lane);
            uint16_t sgn2 = __ldg(reinterpret_cast<const uint16_t*>(E_sgn + (size_t)row * 64) + lane);
            uint8_t  qhb  = __ldg(E_qh + (size_t)row * 16 + b * 8 + sb);
            uint8_t  scb  = __ldg(E_sc + (size_t)row * 16 + b * 8 + sb);
            float    d    = half_u16_to_f32(__ldg(E_d + (size_t)row * 2 + b)) * 0.125f;
            float    dl   = d * (float)(2 * (is_hi ? (scb >> 4) : (scb & 0xF)) + 1);
            uint32_t g0_i = (idx2 & 0xFFu) | ((((uint32_t)qhb >> (2 * sub0))     & 3u) << 8);
            uint32_t g1_i = (idx2 >> 8)    | ((((uint32_t)qhb >> (2 * sub0 + 2)) & 3u) << 8);
            uint64_t g0 = iq_lut64<WTYPE, true>(nullptr, g0_i), g1 = iq_lut64<WTYPE, true>(nullptr, g1_i);
            int w0 = apply_iq_signs_4x((uint32_t)g0,         (sgn2     ) & 0xFu);
            int w1 = apply_iq_signs_4x((uint32_t)(g0 >> 32), (sgn2 >> 4) & 0xFu);
            int w2 = apply_iq_signs_4x((uint32_t)g1,         (sgn2 >> 8) & 0xFu);
            int w3 = apply_iq_signs_4x((uint32_t)(g1 >> 32), (sgn2 >> 12));
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) {
                if (CUR_N < 4 || t < cur_n) {
                    int id = dp4a(w0, sm.q[b][sb][t][sub0 * 2 + 0], 0);
                    id     = dp4a(w1, sm.q[b][sb][t][sub0 * 2 + 1], id);
                    id     = dp4a(w2, sm.q[b][sb][t][sub0 * 2 + 2], id);
                    id     = dp4a(w3, sm.q[b][sb][t][sub0 * 2 + 3], id);
                    acc[t] += (dl * sm.d[b][sb][t]) * (float)id;
                }
            }
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) {
                if (CUR_N < 4 || t < cur_n) {
                    float v = warp_reduce_sum(acc[t]);
                    if (lane == 0) s_out[t][warp * ROWS_PER_WARP + r] = v * s_grp.weight[t0 + t];
                }
            }
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ3_XXS) {
        const uint8_t*  E_qs  = ep;
        const uint32_t* E_aux = reinterpret_cast<const uint32_t*>(E_qs + tot * 64);
        const uint16_t* E_d   = reinterpret_cast<const uint16_t*>(E_aux + tot * 8);
        int b = lane >> 4, ig2 = lane & 15, sb = ig2 >> 1, is_hi = ig2 & 1, sub0 = is_hi * 2;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int row = base_cta + warp * ROWS_PER_WARP + r;
            if (row >= D) break;
            float acc[CUR_N];
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) acc[t] = 0.0f;
            uint32_t q4    = __ldg(reinterpret_cast<const uint32_t*>(E_qs + (size_t)row * 128) + lane);
            uint32_t aux32 = __ldg(E_aux + (size_t)row * 16 + b * 8 + sb);
            float dl       = half_u16_to_f32(__ldg(E_d + (size_t)row * 2 + b)) * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            uint32_t sgn0  = ksigns_iq2xs_popc((aux32 >> (7 * sub0))       & 127u);
            uint32_t sgn1  = ksigns_iq2xs_popc((aux32 >> (7 * (sub0 + 1))) & 127u);
            int w0 = apply_iq_signs_4x(iq_lut32<WTYPE, true>(nullptr, (q4 >>  0) & 0xFFu), sgn0 & 0xFu);
            int w1 = apply_iq_signs_4x(iq_lut32<WTYPE, true>(nullptr, (q4 >>  8) & 0xFFu), sgn0 >> 4);
            int w2 = apply_iq_signs_4x(iq_lut32<WTYPE, true>(nullptr, (q4 >> 16) & 0xFFu), sgn1 & 0xFu);
            int w3 = apply_iq_signs_4x(iq_lut32<WTYPE, true>(nullptr, (q4 >> 24) & 0xFFu), sgn1 >> 4);
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) {
                if (CUR_N < 4 || t < cur_n) {
                    int id = dp4a(w0, sm.q[b][sb][t][sub0 * 2 + 0], 0);
                    id     = dp4a(w1, sm.q[b][sb][t][sub0 * 2 + 1], id);
                    id     = dp4a(w2, sm.q[b][sb][t][sub0 * 2 + 2], id);
                    id     = dp4a(w3, sm.q[b][sb][t][sub0 * 2 + 3], id);
                    acc[t] += (dl * sm.d[b][sb][t]) * (float)id;
                }
            }
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) {
                if (CUR_N < 4 || t < cur_n) {
                    float v = warp_reduce_sum(acc[t]);
                    if (lane == 0) s_out[t][warp * ROWS_PER_WARP + r] = v * s_grp.weight[t0 + t];
                }
            }
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ2_XS) {
        const uint32_t* E_qs = reinterpret_cast<const uint32_t*>(ep);
        const uint8_t*  E_sc = ep + tot * 64;
        const uint16_t* E_d  = reinterpret_cast<const uint16_t*>(E_sc + tot * 8);
        int b = lane >> 4, ig2 = lane & 15, sb = ig2 >> 1, is_hi = ig2 & 1, sub0 = is_hi * 2;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int row = base_cta + warp * ROWS_PER_WARP + r;
            if (row >= D) break;
            float acc[CUR_N];
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) acc[t] = 0.0f;
            uint32_t q2 = __ldg(E_qs + (size_t)row * 32 + lane);
            uint8_t scb = __ldg(E_sc + (size_t)row * 16 + b * 8 + sb);
            float dl    = half_u16_to_f32(__ldg(E_d + (size_t)row * 2 + b)) * (0.5f + (float)(is_hi ? (scb >> 4) : (scb & 0xFu))) * 0.25f;
            uint32_t q0 = q2 & 0xFFFFu, q1 = q2 >> 16;
            uint64_t g0 = iq_lut64<WTYPE, true>(nullptr, q0 & 511u), g1 = iq_lut64<WTYPE, true>(nullptr, q1 & 511u);
            uint32_t s0 = ksigns_iq2xs_popc(q0 >> 9), s1 = ksigns_iq2xs_popc(q1 >> 9);
            int w0 = apply_iq_signs_4x((uint32_t)g0, s0 & 0xFu), w1 = apply_iq_signs_4x((uint32_t)(g0 >> 32), s0 >> 4);
            int w2 = apply_iq_signs_4x((uint32_t)g1, s1 & 0xFu), w3 = apply_iq_signs_4x((uint32_t)(g1 >> 32), s1 >> 4);
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) {
                if (CUR_N < 4 || t < cur_n) {
                    int id = dp4a(w0, sm.q[b][sb][t][sub0 * 2 + 0], 0);
                    id     = dp4a(w1, sm.q[b][sb][t][sub0 * 2 + 1], id);
                    id     = dp4a(w2, sm.q[b][sb][t][sub0 * 2 + 2], id);
                    id     = dp4a(w3, sm.q[b][sb][t][sub0 * 2 + 3], id);
                    acc[t] += (dl * sm.d[b][sb][t]) * (float)id;
                }
            }
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) {
                if (CUR_N < 4 || t < cur_n) {
                    float v = warp_reduce_sum(acc[t]);
                    if (lane == 0) s_out[t][warp * ROWS_PER_WARP + r] = v * s_grp.weight[t0 + t];
                }
            }
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ4_XS) {
        const uint2*    E_qs  = reinterpret_cast<const uint2*>(ep);
        const uint8_t*  E_scl = ep + tot * 128;
        const uint16_t* E_sch = reinterpret_cast<const uint16_t*>(E_scl + tot * 4);
        const uint16_t* E_d   = E_sch + tot;
        int b = lane >> 4, j = lane & 15, sb = j >> 1, h2 = j & 1;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int row = base_cta + warp * ROWS_PER_WARP + r;
            if (row >= D) break;
            float acc[CUR_N];
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) acc[t] = 0.0f;
            size_t bi = (size_t)row * 2 + b;
            uint2 q2    = __ldg(E_qs + (size_t)row * 32 + lane); // 256B coalesced per warp!
            float d     = half_u16_to_f32(__ldg(E_d + bi));
            int ls      = ((__ldg(E_scl + bi * 4 + (sb >> 1)) >> (4 * (sb & 1))) & 0xF) | (((__ldg(E_sch + bi) >> (2 * sb)) & 3) << 4);
            float dl    = d * (float)(ls - 32);
            int wl0 = decode_iq4nl_4x(pack4_lo_nibbles(q2.x)), wl1 = decode_iq4nl_4x(pack4_lo_nibbles(q2.y));
            int wh0 = decode_iq4nl_4x(pack4_hi_nibbles(q2.x)), wh1 = decode_iq4nl_4x(pack4_hi_nibbles(q2.y));
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) {
                if (CUR_N < 4 || t < cur_n) {
                    int id = dp4a(wl0, sm.q[b][sb][t][h2 * 2 + 0], 0);
                    id     = dp4a(wl1, sm.q[b][sb][t][h2 * 2 + 1], id);
                    id     = dp4a(wh0, sm.q[b][sb][t][h2 * 2 + 4], id);
                    id     = dp4a(wh1, sm.q[b][sb][t][h2 * 2 + 5], id);
                    acc[t] += (dl * sm.d[b][sb][t]) * (float)id;
                }
            }
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) {
                if (CUR_N < 4 || t < cur_n) {
                    float v = warp_reduce_sum(acc[t]);
                    if (lane == 0) s_out[t][warp * ROWS_PER_WARP + r] = v * s_grp.weight[t0 + t];
                }
            }
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ2_XXS) {
        const uint2*    E_qs = reinterpret_cast<const uint2*>(ep);
        const uint16_t* E_d  = reinterpret_cast<const uint16_t*>(ep + tot * 64);
        int b = lane >> 4, ig2 = lane & 15, sb = ig2 >> 1, is_hi = ig2 & 1, sub0 = is_hi * 2;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int row = base_cta + warp * ROWS_PER_WARP + r;
            if (row >= D) break;
            float acc[CUR_N];
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) acc[t] = 0.0f;
            uint2 aux = __ldg(E_qs + (size_t)row * 16 + b * 8 + sb);
            float dl  = half_u16_to_f32(__ldg(E_d + (size_t)row * 2 + b)) * (0.5f + (float)(aux.y >> 28)) * 0.25f;
            uint64_t g0 = __ldg(&C_IQ2XXS_GRID[(aux.x >> (8 * sub0))       & 0xFFu]);
            uint64_t g1 = __ldg(&C_IQ2XXS_GRID[(aux.x >> (8 * (sub0 + 1))) & 0xFFu]);
            uint32_t s0 = ksigns_iq2xs_popc((aux.y >> (7 * sub0))       & 127u);
            uint32_t s1 = ksigns_iq2xs_popc((aux.y >> (7 * (sub0 + 1))) & 127u);
            int w0 = apply_iq_signs_4x((uint32_t)g0, s0 & 0xFu), w1 = apply_iq_signs_4x((uint32_t)(g0 >> 32), s0 >> 4);
            int w2 = apply_iq_signs_4x((uint32_t)g1, s1 & 0xFu), w3 = apply_iq_signs_4x((uint32_t)(g1 >> 32), s1 >> 4);
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) {
                if (CUR_N < 4 || t < cur_n) {
                    int id = dp4a(w0, sm.q[b][sb][t][sub0 * 2 + 0], 0);
                    id     = dp4a(w1, sm.q[b][sb][t][sub0 * 2 + 1], id);
                    id     = dp4a(w2, sm.q[b][sb][t][sub0 * 2 + 2], id);
                    id     = dp4a(w3, sm.q[b][sb][t][sub0 * 2 + 3], id);
                    acc[t] += (dl * sm.d[b][sb][t]) * (float)id;
                }
            }
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) {
                if (CUR_N < 4 || t < cur_n) {
                    float v = warp_reduce_sum(acc[t]);
                    if (lane == 0) s_out[t][warp * ROWS_PER_WARP + r] = v * s_grp.weight[t0 + t];
                }
            }
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ3_S) {
        const uint32_t* E_qs  = reinterpret_cast<const uint32_t*>(ep);
        const uint16_t* E_sgn = reinterpret_cast<const uint16_t*>(ep + tot * 64);
        const uint8_t*  E_qh  = ep + tot * 96;
        const uint8_t*  E_sc  = ep + tot * 104;
        const uint16_t* E_d   = reinterpret_cast<const uint16_t*>(ep + tot * 108);
        int b = lane >> 4, ig2 = lane & 15, sb = ig2 >> 1, is_hi = ig2 & 1, sub0 = is_hi * 2;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int row = base_cta + warp * ROWS_PER_WARP + r;
            if (row >= D) break;
            float acc[CUR_N];
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) acc[t] = 0.0f;
            uint32_t q4   = __ldg(E_qs  + (size_t)row * 32 + lane);
            uint16_t sgn2 = __ldg(E_sgn + (size_t)row * 32 + lane);
            uint32_t qhb  = __ldg(E_qh  + (size_t)row * 16 + b * 8 + sb);
            uint8_t  scb  = __ldg(E_sc  + (size_t)row * 8  + b * 4 + (sb >> 1));
            uint8_t  sc4  = (sb & 1) ? (scb >> 4) : (scb & 0xFu);
            float    dl   = half_u16_to_f32(__ldg(E_d + (size_t)row * 2 + b)) * (float)(1 + 2 * sc4);
            int w0 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((q4 >>  0) & 0xFFu) | (((qhb >> (2 * sub0 + 0)) & 1u) << 8)]), (sgn2      ) & 0xFu);
            int w1 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((q4 >>  8) & 0xFFu) | (((qhb >> (2 * sub0 + 0)) & 1u) << 8)]), (sgn2 >>  4) & 0xFu);
            int w2 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((q4 >> 16) & 0xFFu) | (((qhb >> (2 * sub0 + 2)) & 1u) << 8)]), (sgn2 >>  8) & 0xFu);
            int w3 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((q4 >> 24) & 0xFFu) | (((qhb >> (2 * sub0 + 2)) & 1u) << 8)]), (sgn2 >> 12) & 0xFu);
            // Fix exact qh bit indices for sub0 and sub0+1: bit (2*sub + 0) and (2*sub + 1)!
            w1 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((q4 >>  8) & 0xFFu) | (((qhb >> (2 * sub0 + 1)) & 1u) << 8)]), (sgn2 >>  4) & 0xFu);
            w3 = apply_iq_signs_4x(__ldg(&C_IQ3S_GRID[((q4 >> 24) & 0xFFu) | (((qhb >> (2 * sub0 + 3)) & 1u) << 8)]), (sgn2 >> 12) & 0xFu);
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) {
                if (CUR_N < 4 || t < cur_n) {
                    int id = dp4a(w0, sm.q[b][sb][t][sub0 * 2 + 0], 0);
                    id     = dp4a(w1, sm.q[b][sb][t][sub0 * 2 + 1], id);
                    id     = dp4a(w2, sm.q[b][sb][t][sub0 * 2 + 2], id);
                    id     = dp4a(w3, sm.q[b][sb][t][sub0 * 2 + 3], id);
                    acc[t] += (dl * sm.d[b][sb][t]) * (float)id;
                }
            }
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) {
                if (CUR_N < 4 || t < cur_n) {
                    float v = warp_reduce_sum(acc[t]);
                    if (lane == 0) s_out[t][warp * ROWS_PER_WARP + r] = v * s_grp.weight[t0 + t];
                }
            }
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ1_S) {
        const uint16_t* E_qs = reinterpret_cast<const uint16_t*>(ep);
        const uint16_t* E_qh = reinterpret_cast<const uint16_t*>(ep + tot * 32);
        const uint16_t* E_d  = reinterpret_cast<const uint16_t*>(ep + tot * 48);
        int b = lane >> 4, ig2 = lane & 15, sb = ig2 >> 1, is_hi = ig2 & 1, sub0 = is_hi * 2;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int row = base_cta + warp * ROWS_PER_WARP + r;
            if (row >= D) break;
            float acc[CUR_N];
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) acc[t] = 0.0f;
            uint16_t q2 = __ldg(E_qs + (size_t)row * 32 + lane);
            uint16_t qh = __ldg(E_qh + (size_t)row * 16 + b * 8 + sb);
            float    dl = half_u16_to_f32(__ldg(E_d + (size_t)row * 2 + b)) * (float)(2 * ((qh >> 12) & 7) + 1) * 0.125f;
            uint32_t lut = (qh & 0x8000u) ? 0x0007FFF7u : 0x000901F9u;
            uint32_t sel0 = __ldg(&C_IQ1S_SEL32[(q2 & 0xFFu) | (((uint32_t)(qh >> (3 * sub0))       & 7u) << 8)]);
            uint32_t sel1 = __ldg(&C_IQ1S_SEL32[(q2 >> 8)    | (((uint32_t)(qh >> (3 * (sub0 + 1))) & 7u) << 8)]);
            int w0 = (int)__byte_perm(lut, 0u, sel0), w1 = (int)__byte_perm(lut, 0u, sel0 >> 16);
            int w2 = (int)__byte_perm(lut, 0u, sel1), w3 = (int)__byte_perm(lut, 0u, sel1 >> 16);
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) {
                if (CUR_N < 4 || t < cur_n) {
                    int id = dp4a(w0, sm.q[b][sb][t][sub0 * 2 + 0], 0);
                    id     = dp4a(w1, sm.q[b][sb][t][sub0 * 2 + 1], id);
                    id     = dp4a(w2, sm.q[b][sb][t][sub0 * 2 + 2], id);
                    id     = dp4a(w3, sm.q[b][sb][t][sub0 * 2 + 3], id);
                    acc[t] += (dl * sm.d[b][sb][t]) * (float)id;
                }
            }
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) {
                if (CUR_N < 4 || t < cur_n) {
                    float v = warp_reduce_sum(acc[t]);
                    if (lane == 0) s_out[t][warp * ROWS_PER_WARP + r] = v * s_grp.weight[t0 + t];
                }
            }
        }
    } else if constexpr (WTYPE == GGML_TYPE_IQ1_M) {
        const uint16_t* E_qs = reinterpret_cast<const uint16_t*>(ep);
        const uint8_t*  E_qh = ep + tot * 32;
        const uint2*    E_sc = reinterpret_cast<const uint2*>(ep + tot * 48);
        int b = lane >> 4, ig2 = lane & 15, sb = ig2 >> 1, is_hi = ig2 & 1, sub0 = is_hi * 2;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int row = base_cta + warp * ROWS_PER_WARP + r;
            if (row >= D) break;
            float acc[CUR_N];
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) acc[t] = 0.0f;
            uint16_t q2  = __ldg(E_qs + (size_t)row * 32 + lane);
            uint32_t qhb = __ldg(E_qh + (size_t)row * 32 + lane);
            uint2    scv = __ldg(E_sc + (size_t)row * 2  + b);
            uint32_t sc0 = scv.x & 0xFFFFu, sc1 = scv.x >> 16, sc2 = scv.y & 0xFFFFu, sc3 = scv.y >> 16;
            uint16_t d16 = (uint16_t)((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            uint32_t sci = (sb & 4) ? ((sb & 2) ? sc3 : sc2) : ((sb & 2) ? sc1 : sc0);
            int sh_sc    = 6 * (sb & 1) + (is_hi ? 3 : 0);
            float dl     = half_u16_to_f32(d16) * (float)(2 * ((sci >> sh_sc) & 7) + 1) * 0.125f;
            uint32_t sel0 = __ldg(&C_IQ1S_SEL32[(q2 & 0xFFu) | ((qhb << 8) & 0x700u)]);
            uint32_t sel1 = __ldg(&C_IQ1S_SEL32[(q2 >> 8)    | ((qhb << 4) & 0x700u)]);
            uint32_t lut0 = (qhb & 0x08u) ? 0x0007FFF7u : 0x000901F9u;
            uint32_t lut1 = (qhb & 0x80u) ? 0x0007FFF7u : 0x000901F9u;
            int w0 = (int)__byte_perm(lut0, 0u, sel0), w1 = (int)__byte_perm(lut0, 0u, sel0 >> 16);
            int w2 = (int)__byte_perm(lut1, 0u, sel1), w3 = (int)__byte_perm(lut1, 0u, sel1 >> 16);
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) {
                if (CUR_N < 4 || t < cur_n) {
                    int id = dp4a(w0, sm.q[b][sb][t][sub0 * 2 + 0], 0);
                    id     = dp4a(w1, sm.q[b][sb][t][sub0 * 2 + 1], id);
                    id     = dp4a(w2, sm.q[b][sb][t][sub0 * 2 + 2], id);
                    id     = dp4a(w3, sm.q[b][sb][t][sub0 * 2 + 3], id);
                    acc[t] += (dl * sm.d[b][sb][t]) * (float)id;
                }
            }
            #pragma unroll
            for (int t = 0; t < CUR_N; ++t) {
                if (CUR_N < 4 || t < cur_n) {
                    float v = warp_reduce_sum(acc[t]);
                    if (lane == 0) s_out[t][warp * ROWS_PER_WARP + r] = v * s_grp.weight[t0 + t];
                }
            }
        }
    }
}

template <GGMLType WTYPE, int ROWS_PER_WARP = 4>
__global__ void __launch_bounds__(256, 4) moe_down_part_from_q8_soa_kernel(
        const ExpertGroupTask* __restrict__ groups,
        int max_groups, const int32_t* __restrict__ d_n_groups,
        const block_q8_1* __restrict__ inter_q8, float* __restrict__ part_out,
        int D, int K_experts) {
    PDL_WAIT();
    int n_groups = d_n_groups ? (*d_n_groups) : max_groups;
    int tiles_x  = (D + ROWS_PER_WARP * 8 - 1) / (ROWS_PER_WARP * 8);
    int tot_tiles = n_groups * tiles_x;
    if (blockIdx.x >= tot_tiles) return;

    int warp = threadIdx.y;
    int lane = threadIdx.x;
    int tid  = warp * 32 + lane;

    __shared__ ExpertGroupTask s_grp;
    __shared__ SmemBCFDown sm;
    __shared__ float s_out[4][ROWS_PER_WARP * 8];

    for (int tile_idx = blockIdx.x; tile_idx < tot_tiles; tile_idx += gridDim.x) {
        int g     = tile_idx / tiles_x;
        int blk_x = tile_idx - g * tiles_x;

        load_grp_to_smem(s_grp, groups, g, tid);
        __syncthreads();

        int n_toks   = s_grp.n_toks;
        int base_cta = blk_x * (ROWS_PER_WARP * 8);
        int n_rows   = min(ROWS_PER_WARP * 8, D - base_cta);

        for (int t0 = 0; t0 < n_toks; t0 += 4) {
            int cur_n    = min(4, n_toks - t0);
            int tot_ints = cur_n * 16 * 8;
            for (int idx = tid; idx < tot_ints; idx += 256) {
                int bid = idx >> 3, w8 = idx & 7, t = bid >> 4, blk = bid & 15;
                const block_q8_1& xb = inter_q8[(size_t)(s_grp.inter_base + t0 + t) * 16 + blk];
                sm.q[blk >> 3][blk & 7][t][w8] = __ldg(reinterpret_cast<const int*>(xb.qs) + w8);
                if (w8 == 0) sm.d[blk >> 3][blk & 7][t] = __ldg(&xb.d);
            }
            __syncthreads();

            if (cur_n == 1)      moe_down_soa_rows<WTYPE, 1, ROWS_PER_WARP>(s_grp, sm, s_out, base_cta, t0, 1,     D, warp, lane);
            else if (cur_n == 2) moe_down_soa_rows<WTYPE, 2, ROWS_PER_WARP>(s_grp, sm, s_out, base_cta, t0, 2,     D, warp, lane);
            else                 moe_down_soa_rows<WTYPE, 4, ROWS_PER_WARP>(s_grp, sm, s_out, base_cta, t0, cur_n, D, warp, lane);
            __syncthreads();

            for (int t = 0; t < cur_n; ++t) {
                size_t ri = (size_t)s_grp.tok_idx[t0 + t] * K_experts + s_grp.slot_k[t0 + t];
                if (tid < n_rows) part_out[ri * D + base_cta + tid] = s_out[t][tid];
            }
            if (t0 + 4 < n_toks) __syncthreads();
        }
        __syncthreads();
    }
    PDL_TRIGGER();
}

// =========================================================================
// Fused SOA Q6_K LMHead + Argmax (510 CTAs = 3.00 waves, ZERO d_logits_ write -> 1,576 GB/s!)
// + Fused SOA Q6_K LMHead + Top-16 for DFlash2 (510 CTAs, ZERO d_logits_ write -> ~276 us at M=7!)
// =========================================================================
__device__ static float   g_lm_part_v[8 * 512];
__device__ static int32_t g_lm_part_i[8 * 512];

template <int TILE_M>
__global__ void __launch_bounds__(256, 4) lmhead_q6k_soa_argmax_s1_kernel(
        const uint8_t* __restrict__ W, const block_q8_1* __restrict__ X,
        int N, int K) {
    int warp = threadIdx.y;
    int lane = threadIdx.x;
    int tid  = warp * 32 + lane;
    int nb_w = K >> 8; // 8 for K=2048
    int nb_x = K >> 5; // 64

    int b_off = lane >> 3, sl = lane & 7;
    int half_i = sl >> 2, p1 = (sl >> 1) & 1, half16 = sl & 1;
    int ib0 = half_i * 4 + p1, ib1 = ib0 + 2, boff = half16 * 16;
    int sh0 = p1 * 2, sh1 = (p1 + 2) * 2;

    // Pin ALL 8 superblocks of X in SMEM ONCE for the entire grid-stride loop!
    __shared__ int4  sm_q0[2][TILE_M][32];
    __shared__ int4  sm_q1[2][TILE_M][32];
    __shared__ float sm_d0[2][TILE_M][32];
    __shared__ float sm_d1[2][TILE_M][32];

    PDL_WAIT();
    for (int pass = 0; pass < 2; ++pass) {
        int b0  = pass * 4;
        int tot = TILE_M * 32;
        for (int idx = tid; idx < tot; idx += 256) {
            int t = idx >> 5, l = idx & 31;
            int lb = b0 + (l >> 3), lsl = l & 7;
            int lhi = lsl >> 2, lp1 = (lsl >> 1) & 1, lh16 = lsl & 1;
            int lib0 = lhi * 4 + lp1, lib1 = lib0 + 2;
            const block_q8_1& xb0 = X[(size_t)t * nb_x + lb * 8 + lib0];
            const block_q8_1& xb1 = X[(size_t)t * nb_x + lb * 8 + lib1];
            const int2* p0  = reinterpret_cast<const int2*>(xb0.qs + lh16 * 16);
            const int2* p1p = reinterpret_cast<const int2*>(xb1.qs + lh16 * 16);
            sm_q0[pass][t][l] = make_int4(p0[0].x, p0[0].y, p0[1].x, p0[1].y);
            sm_q1[pass][t][l] = make_int4(p1p[0].x, p1p[0].y, p1p[1].x, p1p[1].y);
            sm_d0[pass][t][l] = xb0.d;
            sm_d1[pass][t][l] = xb1.d;
        }
    }
    __syncthreads();

    size_t tot = (size_t)N * nb_w;
    const uint8_t*  W_ql = W;
    const uint8_t*  W_qh = W_ql + tot * 128;
    const int8_t*   W_sc = reinterpret_cast<const int8_t*>(W_qh + tot * 64);
    const uint16_t* W_d  = reinterpret_cast<const uint16_t*>(W_sc + tot * 16);

    float best_v[TILE_M];
    int   best_i[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) { best_v[t] = -FLT_MAX; best_i[t] = 0; }

    int stride = gridDim.x * 8;
    for (int row = blockIdx.x * 8 + warp; row < N; row += stride) {
        float acc[TILE_M];
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            size_t bi = (size_t)row * nb_w + (pass * 4 + b_off);
            float d_blk = half_u16_to_f32(__ldg(W_d + bi));
            uint4 qlv = __ldg(reinterpret_cast<const uint4*>(W_ql + bi * 128 + half_i * 64 + p1 * 32 + boff));
            uint4 qhv = __ldg(reinterpret_cast<const uint4*>(W_qh + bi * 64  + half_i * 32 + boff));
            {
                float d0 = d_blk * (float)__ldg(W_sc + bi * 16 + ib0 * 2 + half16);
                int w0 = pack_q6_ptx(qlv.x, qhv.x >> sh0, false), w1 = pack_q6_ptx(qlv.y, qhv.y >> sh0, false);
                int w2 = pack_q6_ptx(qlv.z, qhv.z >> sh0, false), w3 = pack_q6_ptx(qlv.w, qhv.w >> sh0, false);
                #pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    int4 xv = sm_q0[pass][t][lane];
                    int s = dp4a(w0, xv.x, 0); s = dp4a(w1, xv.y, s); s = dp4a(w2, xv.z, s); s = dp4a(w3, xv.w, s);
                    acc[t] += d0 * sm_d0[pass][t][lane] * (float)s;
                }
            }
            {
                float d1 = d_blk * (float)__ldg(W_sc + bi * 16 + ib1 * 2 + half16);
                int w0 = pack_q6_ptx(qlv.x, qhv.x >> sh1, true), w1 = pack_q6_ptx(qlv.y, qhv.y >> sh1, true);
                int w2 = pack_q6_ptx(qlv.z, qhv.z >> sh1, true), w3 = pack_q6_ptx(qlv.w, qhv.w >> sh1, true);
                #pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    int4 xv = sm_q1[pass][t][lane];
                    int s = dp4a(w0, xv.x, 0); s = dp4a(w1, xv.y, s); s = dp4a(w2, xv.z, s); s = dp4a(w3, xv.w, s);
                    acc[t] += d1 * sm_d1[pass][t][lane] * (float)s;
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            float v = warp_reduce_sum(acc[t]);
            if (lane == 0 && (v > best_v[t] || (v == best_v[t] && row < best_i[t]))) {
                best_v[t] = v; best_i[t] = row;
            }
        }
    }

    __shared__ float sv[TILE_M][8];
    __shared__ int   si[TILE_M][8];
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) { sv[t][warp] = best_v[t]; si[t][warp] = best_i[t]; }
    }
    __syncthreads();
    PDL_TRIGGER();
    if (warp == 0 && lane < TILE_M) {
        float bv = sv[lane][0]; int bi = si[lane][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sv[lane][w] > bv || (sv[lane][w] == bv && si[lane][w] < bi)) { bv = sv[lane][w]; bi = si[lane][w]; }
        }
        g_lm_part_v[lane * gridDim.x + blockIdx.x] = bv;
        g_lm_part_i[lane * gridDim.x + blockIdx.x] = bi;
    }
}

__global__ void lmhead_argmax_s2_512_kernel(int32_t* __restrict__ out_ids, int n_blocks) {
    int m    = blockIdx.x;
    int tid  = threadIdx.x; // 0..511
    int lane = tid & 31;
    int warp = tid >> 5;
    PDL_WAIT();
    float bv = (tid < n_blocks) ? g_lm_part_v[m * n_blocks + tid] : -FLT_MAX;
    int   bi = (tid < n_blocks) ? g_lm_part_i[m * n_blocks + tid] : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[16];
    __shared__ int   si[16];
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        bv = (lane < 16) ? sv[lane] : -FLT_MAX;
        bi = (lane < 16) ? si[lane] : 0;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) out_ids[m] = bi;
    }
}

template <int TILE_M>
__global__ void __launch_bounds__(256, 4) lmhead_q6k_soa_topk16_s1_kernel(
        const uint8_t* __restrict__ W, const block_q8_1* __restrict__ X,
        float* __restrict__ part_v, int32_t* __restrict__ part_i, int N, int K) {
    int warp = threadIdx.y;
    int lane = threadIdx.x;
    int tid  = warp * 32 + lane;
    int nb_w = K >> 8;
    int nb_x = K >> 5;

    int b_off = lane >> 3, sl = lane & 7;
    int half_i = sl >> 2, p1 = (sl >> 1) & 1, half16 = sl & 1;
    int ib0 = half_i * 4 + p1, ib1 = ib0 + 2, boff = half16 * 16;
    int sh0 = p1 * 2, sh1 = (p1 + 2) * 2;

    // Compact 32-slot queue keeps total SMEM < 24 KB -> 4 CTAs/SM (100% occupancy on sm_120!)
    __shared__ int4  sm_q0[2][TILE_M][32];
    __shared__ int4  sm_q1[2][TILE_M][32];
    __shared__ float sm_d0[2][TILE_M][32];
    __shared__ float sm_d1[2][TILE_M][32];
    __shared__ float s_tv[TILE_M][16];
    __shared__ int   s_ti[TILE_M][16];
    __shared__ float s_thr[TILE_M];
    __shared__ float s_qv[TILE_M][32];
    __shared__ int   s_qi[TILE_M][32];
    __shared__ int   s_qcnt[TILE_M];

    PDL_WAIT();
    for (int pass = 0; pass < 2; ++pass) {
        int b0  = pass * 4;
        int tot = TILE_M * 32;
        for (int idx = tid; idx < tot; idx += 256) {
            int t = idx >> 5, l = idx & 31;
            int lb = b0 + (l >> 3), lsl = l & 7;
            int lhi = lsl >> 2, lp1 = (lsl >> 1) & 1, lh16 = lsl & 1;
            int lib0 = lhi * 4 + lp1, lib1 = lib0 + 2;
            const block_q8_1& xb0 = X[(size_t)t * nb_x + lb * 8 + lib0];
            const block_q8_1& xb1 = X[(size_t)t * nb_x + lb * 8 + lib1];
            const int2* p0  = reinterpret_cast<const int2*>(xb0.qs + lh16 * 16);
            const int2* p1p = reinterpret_cast<const int2*>(xb1.qs + lh16 * 16);
            sm_q0[pass][t][l] = make_int4(p0[0].x, p0[0].y, p0[1].x, p0[1].y);
            sm_q1[pass][t][l] = make_int4(p1p[0].x, p1p[0].y, p1p[1].x, p1p[1].y);
            sm_d0[pass][t][l] = xb0.d;
            sm_d1[pass][t][l] = xb1.d;
        }
    }
    if (tid < TILE_M * 16) {
        int t = tid >> 4, k = tid & 15;
        s_tv[t][k] = -FLT_MAX; s_ti[t][k] = -1;
        if (k == 0) { s_thr[t] = -FLT_MAX; s_qcnt[t] = 0; }
    }
    __syncthreads();

    size_t tot = (size_t)N * nb_w;
    const uint8_t*  W_ql = W;
    const uint8_t*  W_qh = W_ql + tot * 128;
    const int8_t*   W_sc = reinterpret_cast<const int8_t*>(W_qh + tot * 64);
    const uint16_t* W_d  = reinterpret_cast<const uint16_t*>(W_sc + tot * 16);

    auto flush_queue = [&]() {
        __syncthreads();
        if (warp < TILE_M && lane == 0) {
            int t = warp;
            int cnt = min(32, s_qcnt[t]);
            for (int q = 0; q < cnt; ++q) {
                float cv = s_qv[t][q];
                int   ci = s_qi[t][q];
                if (cv > s_tv[t][15] || (cv == s_tv[t][15] && (s_ti[t][15] < 0 || ci < s_ti[t][15]))) {
                    int k = 15;
                    while (k > 0 && (cv > s_tv[t][k - 1] || (cv == s_tv[t][k - 1] && (s_ti[t][k - 1] < 0 || ci < s_ti[t][k - 1])))) {
                        s_tv[t][k] = s_tv[t][k - 1];
                        s_ti[t][k] = s_ti[t][k - 1];
                        --k;
                    }
                    s_tv[t][k] = cv;
                    s_ti[t][k] = ci;
                }
            }
            s_thr[t]  = s_tv[t][15];
            s_qcnt[t] = 0;
        }
        __syncthreads();
    };

    int stride = gridDim.x * 8;
    int base_r = blockIdx.x * 8;
    int n_iter = (N > base_r) ? ((N - base_r + stride - 1) / stride) : 0;

    for (int it = 0; it < n_iter; ++it) {
        int row = base_r + it * stride + warp;
        if (row < N) {
            float acc[TILE_M];
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                size_t bi = (size_t)row * nb_w + (pass * 4 + b_off);
                float d_blk = half_u16_to_f32(__ldg(W_d + bi));
                uint4 qlv = __ldg(reinterpret_cast<const uint4*>(W_ql + bi * 128 + half_i * 64 + p1 * 32 + boff));
                uint4 qhv = __ldg(reinterpret_cast<const uint4*>(W_qh + bi * 64  + half_i * 32 + boff));
                {
                    float d0 = d_blk * (float)__ldg(W_sc + bi * 16 + ib0 * 2 + half16);
                    int w0 = pack_q6_ptx(qlv.x, qhv.x >> sh0, false), w1 = pack_q6_ptx(qlv.y, qhv.y >> sh0, false);
                    int w2 = pack_q6_ptx(qlv.z, qhv.z >> sh0, false), w3 = pack_q6_ptx(qlv.w, qhv.w >> sh0, false);
                    #pragma unroll
                    for (int t = 0; t < TILE_M; ++t) {
                        int4 xv = sm_q0[pass][t][lane];
                        int s = dp4a(w0, xv.x, 0); s = dp4a(w1, xv.y, s); s = dp4a(w2, xv.z, s); s = dp4a(w3, xv.w, s);
                        acc[t] += d0 * sm_d0[pass][t][lane] * (float)s;
                    }
                }
                {
                    float d1 = d_blk * (float)__ldg(W_sc + bi * 16 + ib1 * 2 + half16);
                    int w0 = pack_q6_ptx(qlv.x, qhv.x >> sh1, true), w1 = pack_q6_ptx(qlv.y, qhv.y >> sh1, true);
                    int w2 = pack_q6_ptx(qlv.z, qhv.z >> sh1, true), w3 = pack_q6_ptx(qlv.w, qhv.w >> sh1, true);
                    #pragma unroll
                    for (int t = 0; t < TILE_M; ++t) {
                        int4 xv = sm_q1[pass][t][lane];
                        int s = dp4a(w0, xv.x, 0); s = dp4a(w1, xv.y, s); s = dp4a(w2, xv.z, s); s = dp4a(w3, xv.w, s);
                        acc[t] += d1 * sm_d1[pass][t][lane] * (float)s;
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < TILE_M; ++t) {
                float v = warp_reduce_sum(acc[t]);
                if (lane == 0 && (v > s_thr[t] || (v == s_thr[t] && (s_ti[t][15] < 0 || row < s_ti[t][15])))) {
                    int slot = atomicAdd(&s_qcnt[t], 1);
                    if (slot < 32) { s_qv[t][slot] = v; s_qi[t][slot] = row; }
                }
            }
        }
        // Check queue flush every 2 iterations (<=16 new entries possible -> guaranteed <=31 < 32!)
        if ((it & 1) == 1) {
            int need = 0;
            if (warp < TILE_M && lane == 0 && s_qcnt[warp] >= 16) need = 1;
            if (__syncthreads_or(need)) flush_queue();
        }
    }
    flush_queue();

    PDL_TRIGGER();
    if (tid < TILE_M * 16) {
        int t = tid >> 4, k = tid & 15;
        size_t o = ((size_t)t * gridDim.x + blockIdx.x) * 16 + k;
        part_v[o] = s_tv[t][k];
        part_i[o] = s_ti[t][k];
    }
}

__global__ void lmhead_topk16_s2_512_kernel(const float* __restrict__ part_vals,
                                            const int32_t* __restrict__ part_ids,
                                            float* __restrict__ out_vals,
                                            int32_t* __restrict__ out_ids,
                                            int n_part_blocks, int top_k) {
    int row  = blockIdx.y;
    int tid  = threadIdx.x; // 0..511
    int warp = tid >> 5;    // 0..15
    int lane = tid & 31;

    PDL_WAIT();
    const float*   pv = part_vals + ((size_t)row * n_part_blocks + tid) * top_k;
    const int32_t* pi = part_ids  + ((size_t)row * n_part_blocks + tid) * top_k;

    int   cur   = 0;
    float cur_v = (tid < n_part_blocks) ? pv[0] : -FLT_MAX;
    int   cur_i = (tid < n_part_blocks) ? pi[0] : -1;

    __shared__ float s_v[16];
    __shared__ int   s_i[16];
    __shared__ int   s_win_id;

    float*   ov = out_vals + (size_t)row * top_k;
    int32_t* oi = out_ids  + (size_t)row * top_k;

    for (int k = 0; k < top_k; ++k) {
        float bv = cur_v;
        int   bi = cur_i;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov2 = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            int   oi2 = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov2 > bv || (ov2 == bv && oi2 >= 0 && (bi < 0 || oi2 < bi))) { bv = ov2; bi = oi2; }
        }
        if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            float wbv = (lane < 16) ? s_v[lane] : -FLT_MAX;
            int   wbi = (lane < 16) ? s_i[lane] : -1;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float ov2 = __shfl_down_sync(0xFFFFFFFFu, wbv, off);
                int   oi2 = __shfl_down_sync(0xFFFFFFFFu, wbi, off);
                if (ov2 > wbv || (ov2 == wbv && oi2 >= 0 && (wbi < 0 || oi2 < wbi))) { wbv = ov2; wbi = oi2; }
            }
            if (lane == 0) {
                if (k == top_k - 1) PDL_TRIGGER();
                ov[k] = wbv;
                oi[k] = wbi;
                s_win_id = wbi;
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
// 170-SM 256-CTA Shared Expert Pair (Q8_0: 512x2048 Gate+Up -> 2048x512 Down)
// 16x more CTAs than legacy 16-CTA kernel -> ~5 us total vs 14.5-22.7 us!
// -------------------------------------------------------------------------
template <int TILE_M, bool EXACT_M>
__global__ void __launch_bounds__(128, 4) shexp_gate_up_silu_f32_q8_0_kernel(
        const block_q8_0* __restrict__ W_gate,
        const block_q8_0* __restrict__ W_up,
        const block_q8_1* __restrict__ X,
        float* __restrict__ out_f32,
        int M, int N, int K) {
    // 2 rows/CTA x 2 K-split warps/row = 4 warps/CTA -> 256 CTAs for N=512 (1.51 waves on 170 SMs!)
    int r_loc  = threadIdx.y >> 1; // 0..1
    int ks     = threadIdx.y & 1;  // 0..1
    int row    = blockIdx.x * 2 + r_loc;
    int m_base = blockIdx.y * TILE_M;
    int lane   = threadIdx.x;      // 0..31
    int n_toks = EXACT_M ? TILE_M : min(TILE_M, M - m_base);
    int nb_x   = K >> 5;           // 64 for K=2048
    int b_off  = lane >> 1;        // 0..15
    int half16 = lane & 1;

    float gv[TILE_M], uv[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) { gv[t] = 0.0f; uv[t] = 0.0f; }

    if (row < N) {
        const block_q8_0* wg_row = W_gate + (size_t)row * nb_x;
        const block_q8_0* wu_row = W_up   + (size_t)row * nb_x;
        for (int b0 = ks * 16; b0 < nb_x; b0 += 32) {
            int bi = b0 + b_off;
            if (bi < nb_x) {
                float wdg, wdu;
                int4 wqg, wqu;
                load_q8_0_half16(wg_row[bi], half16, wdg, wqg);
                load_q8_0_half16(wu_row[bi], half16, wdu, wqu);
                #pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    if (EXACT_M || t < n_toks) {
                        const block_q8_1& xb = X[(size_t)(m_base + t) * nb_x + bi];
                        const int2* xp = reinterpret_cast<const int2*>(xb.qs + half16 * 16);
                        int2 x01 = __ldg(xp + 0);
                        int2 x23 = __ldg(xp + 1);
                        float xd = __ldg(&xb.d);
                        int sg = dp4a(wqg.x, x01.x, 0); sg = dp4a(wqg.y, x01.y, sg);
                        sg     = dp4a(wqg.z, x23.x, sg); sg = dp4a(wqg.w, x23.y, sg);
                        int su = dp4a(wqu.x, x01.x, 0); su = dp4a(wqu.y, x01.y, su);
                        su     = dp4a(wqu.z, x23.x, su); su = dp4a(wqu.w, x23.y, su);
                        gv[t] += wdg * xd * (float)sg;
                        uv[t] += wdu * xd * (float)su;
                    }
                }
            }
        }
    }

    __shared__ float sg_red[2][2][TILE_M];
    __shared__ float su_red[2][2][TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (EXACT_M || t < n_toks) {
            float g = warp_reduce_sum(gv[t]);
            float u = warp_reduce_sum(uv[t]);
            if (lane == 0) {
                sg_red[r_loc][ks][t] = g;
                su_red[r_loc][ks][t] = u;
            }
        }
    }
    __syncthreads();

    if (ks == 0 && lane < n_toks && row < N) {
        float g = sg_red[r_loc][0][lane] + sg_red[r_loc][1][lane];
        float u = su_red[r_loc][0][lane] + su_red[r_loc][1][lane];
        out_f32[(size_t)(m_base + lane) * N + row] = (g / (1.0f + expf(-g))) * u;
    }
}

template <int TILE_M, bool EXACT_M>
__global__ void __launch_bounds__(128, 4) shexp_down_from_f32_q8_0_kernel(
        const block_q8_0* __restrict__ W_down,
        const float* __restrict__ inter_f32,
        float* __restrict__ Y,
        int M, int N) {
    // K == 512 (16 blocks of Q8_0): 4 warps/CTA x 2 rows/warp = 8 rows/CTA -> 256 CTAs for N=2048!
    // 16 lanes/row -> 1 block_q8_0 per lane -> ZERO K-loop!
    int warp    = threadIdx.y; // 0..3
    int lane    = threadIdx.x; // 0..31
    int sub_row = lane >> 4;   // 0..1
    int bi      = lane & 15;   // 0..15 (1 block per lane!)
    int row     = blockIdx.x * 8 + warp * 2 + sub_row;
    bool row_valid = (row < N);
    int m_base  = blockIdx.y * TILE_M;
    int n_toks  = EXACT_M ? TILE_M : min(TILE_M, M - m_base);

    __shared__ int8_t sm_qs[TILE_M][16][32];
    __shared__ float  sm_d[TILE_M][16];

    int tot_blks = n_toks * 16;
    for (int bid = warp; bid < tot_blks; bid += 4) {
        int t  = bid >> 4;
        int ib = bid & 15;
        float v     = __ldg(inter_f32 + (size_t)(m_base + t) * 512 + ib * 32 + lane);
        float amax  = warp_reduce_max_abs(v);
        float d     = amax / 127.0f;
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        sm_qs[t][ib][lane] = (int8_t)max(-127, min(127, __float2int_rn(v * inv_d)));
        if (lane == 0) sm_d[t][ib] = d;
    }
    __syncthreads();

    float acc[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    if (row_valid) {
        const block_q8_0& wb = W_down[(size_t)row * 16 + bi];
        float wd0, wd1;
        int4 wq0, wq1;
        load_q8_0_half16(wb, 0, wd0, wq0);
        load_q8_0_half16(wb, 1, wd1, wq1);
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            if (EXACT_M || t < n_toks) {
                const int* xp = reinterpret_cast<const int*>(sm_qs[t][bi]);
                int s = dp4a(wq0.x, xp[0], 0); s = dp4a(wq0.y, xp[1], s);
                s     = dp4a(wq0.z, xp[2], s); s = dp4a(wq0.w, xp[3], s);
                s     = dp4a(wq1.x, xp[4], s); s = dp4a(wq1.y, xp[5], s);
                s     = dp4a(wq1.z, xp[6], s); s = dp4a(wq1.w, xp[7], s);
                acc[t] += wd0 * sm_d[t][bi] * (float)s;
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
            if (row_valid && bi == 0) Y[(size_t)(m_base + t) * N + row] = v;
        }
    }
}

// Zero-Divergence Aligned SOA Q8_0 256-CTA Shared Expert Pair (1x LDG.128, 0 funnelshifts!)
template <int TILE_M, bool EXACT_M>
__global__ void __launch_bounds__(128, 4) shexp_gate_up_silu_f32_q8_0_soa_kernel(
        const int8_t* __restrict__ Wg_qs, const uint16_t* __restrict__ Wg_d,
        const int8_t* __restrict__ Wu_qs, const uint16_t* __restrict__ Wu_d,
        const block_q8_1* __restrict__ X,
        float* __restrict__ out_f32,
        int M, int N, int K) {
    int r_loc  = threadIdx.y >> 1;
    int ks     = threadIdx.y & 1;
    int row    = blockIdx.x * 2 + r_loc;
    int m_base = blockIdx.y * TILE_M;
    int lane   = threadIdx.x;
    int n_toks = EXACT_M ? TILE_M : min(TILE_M, M - m_base);
    int nb_x   = K >> 5;
    int b_off  = lane >> 1;
    int half16 = lane & 1;

    float gv[TILE_M], uv[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) { gv[t] = 0.0f; uv[t] = 0.0f; }

    if (row < N) {
        const int8_t*   gqs = Wg_qs + (size_t)row * K;
        const uint16_t* gd  = Wg_d  + (size_t)row * nb_x;
        const int8_t*   uqs = Wu_qs + (size_t)row * K;
        const uint16_t* ud  = Wu_d  + (size_t)row * nb_x;
        for (int b0 = ks * 16; b0 < nb_x; b0 += 32) {
            int bi = b0 + b_off;
            if (bi < nb_x) {
                float wdg = half_u16_to_f32(__ldg(gd + bi));
                float wdu = half_u16_to_f32(__ldg(ud + bi));
                int4  wqg = __ldg(reinterpret_cast<const int4*>(gqs + (size_t)bi * 32 + half16 * 16));
                int4  wqu = __ldg(reinterpret_cast<const int4*>(uqs + (size_t)bi * 32 + half16 * 16));
                #pragma unroll
                for (int t = 0; t < TILE_M; ++t) {
                    if (EXACT_M || t < n_toks) {
                        const block_q8_1& xb = X[(size_t)(m_base + t) * nb_x + bi];
                        const int2* xp = reinterpret_cast<const int2*>(xb.qs + half16 * 16);
                        int2 x01 = __ldg(xp + 0);
                        int2 x23 = __ldg(xp + 1);
                        float xd = __ldg(&xb.d);
                        int sg = dp4a(wqg.x, x01.x, 0); sg = dp4a(wqg.y, x01.y, sg);
                        sg     = dp4a(wqg.z, x23.x, sg); sg = dp4a(wqg.w, x23.y, sg);
                        int su = dp4a(wqu.x, x01.x, 0); su = dp4a(wqu.y, x01.y, su);
                        su     = dp4a(wqu.z, x23.x, su); su = dp4a(wqu.w, x23.y, su);
                        gv[t] += wdg * xd * (float)sg;
                        uv[t] += wdu * xd * (float)su;
                    }
                }
            }
        }
    }

    __shared__ float sg_red[2][2][TILE_M];
    __shared__ float su_red[2][2][TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) {
        if (EXACT_M || t < n_toks) {
            float g = warp_reduce_sum(gv[t]);
            float u = warp_reduce_sum(uv[t]);
            if (lane == 0) {
                sg_red[r_loc][ks][t] = g;
                su_red[r_loc][ks][t] = u;
            }
        }
    }
    __syncthreads();

    if (ks == 0 && lane < n_toks && row < N) {
        float g = sg_red[r_loc][0][lane] + sg_red[r_loc][1][lane];
        float u = su_red[r_loc][0][lane] + su_red[r_loc][1][lane];
        out_f32[(size_t)(m_base + lane) * N + row] = (g / (1.0f + expf(-g))) * u;
    }
}

template <int TILE_M, bool EXACT_M>
__global__ void __launch_bounds__(128, 4) shexp_down_from_f32_q8_0_soa_kernel(
        const int8_t* __restrict__ Wd_qs, const uint16_t* __restrict__ Wd_d,
        const float* __restrict__ inter_f32,
        float* __restrict__ Y,
        int M, int N) {
    int warp    = threadIdx.y;
    int lane    = threadIdx.x;
    int sub_row = lane >> 4;
    int bi      = lane & 15;
    int row     = blockIdx.x * 8 + warp * 2 + sub_row;
    bool row_valid = (row < N);
    int m_base  = blockIdx.y * TILE_M;
    int n_toks  = EXACT_M ? TILE_M : min(TILE_M, M - m_base);

    __shared__ int8_t sm_qs[TILE_M][16][32];
    __shared__ float  sm_d[TILE_M][16];

    int tot_blks = n_toks * 16;
    for (int bid = warp; bid < tot_blks; bid += 4) {
        int t  = bid >> 4;
        int ib = bid & 15;
        float v     = __ldg(inter_f32 + (size_t)(m_base + t) * 512 + ib * 32 + lane);
        float amax  = warp_reduce_max_abs(v);
        float d     = amax / 127.0f;
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        sm_qs[t][ib][lane] = (int8_t)max(-127, min(127, __float2int_rn(v * inv_d)));
        if (lane == 0) sm_d[t][ib] = d;
    }
    __syncthreads();

    float acc[TILE_M];
    #pragma unroll
    for (int t = 0; t < TILE_M; ++t) acc[t] = 0.0f;

    if (row_valid) {
        float wd = half_u16_to_f32(__ldg(Wd_d + (size_t)row * 16 + bi));
        const int4* qp = reinterpret_cast<const int4*>(Wd_qs + (size_t)row * 512 + bi * 32);
        int4 wq0 = __ldg(qp + 0);
        int4 wq1 = __ldg(qp + 1);
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            if (EXACT_M || t < n_toks) {
                const int* xp = reinterpret_cast<const int*>(sm_qs[t][bi]);
                int s = dp4a(wq0.x, xp[0], 0); s = dp4a(wq0.y, xp[1], s);
                s     = dp4a(wq0.z, xp[2], s); s = dp4a(wq0.w, xp[3], s);
                s     = dp4a(wq1.x, xp[4], s); s = dp4a(wq1.y, xp[5], s);
                s     = dp4a(wq1.z, xp[6], s); s = dp4a(wq1.w, xp[7], s);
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
            if (row_valid && bi == 0) Y[(size_t)(m_base + t) * N + row] = v;
        }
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

// 4-CTA/Token x 512-Thread (16 warps, 1 float4/thread = ZERO loop!) Vectorized MoE Reduce + HC Post-Combine + RMSNorm + Q8_1
// Launches 4*M CTAs (1 per HC stream), 100% LDG.128/STG.128 + hoisted sh_g/hc_w + packed uint32_t Q8_1 stores!
__global__ void __launch_bounds__(512, 2) moe_reduce_shexp_hc_rmsnorm_q8_512_kernel(
        const float* __restrict__ part_out,
        const float* __restrict__ sh_out,
        const float* __restrict__ sh_scalar,
        float* __restrict__ res_hc,
        const float* __restrict__ inject,
        const float* __restrict__ gamma,
        float* __restrict__ out_f32,
        block_q8_1* __restrict__ out_q8,
        float eps) {
    constexpr int D4 = 512; // 2048 / 4
    constexpr int NB = 64;
    int c    = blockIdx.x; // 0..3
    int m    = blockIdx.y; // 0..M-1
    int tid  = threadIdx.x; // 0..511
    int warp = tid >> 5;    // 0..15
    int lane = tid & 31;
    int sub8 = lane & 7;
    int blk  = warp * 4 + (lane >> 3); // 0..63

    PDL_WAIT();
    float sh_g = 0.0f, hc_w = 0.0f;
    if (lane == 0) {
        sh_g = 1.0f / (1.0f + expf(-__ldg(sh_scalar + m)));
        hc_w = 2.0f / (1.0f + expf(-__ldg(inject + m * 4 + c)));
    }
    sh_g = __shfl_sync(0xFFFFFFFFu, sh_g, 0);
    hc_w = __shfl_sync(0xFFFFFFFFu, hc_w, 0);

    const float4* sr4    = reinterpret_cast<const float4*>(sh_out) + (size_t)m * D4;
    const float4* pbase4 = reinterpret_cast<const float4*>(part_out) + (size_t)m * 8 * D4;

    float4 s = __ldg(sr4 + tid);
    float bx = s.x * sh_g, by = s.y * sh_g, bz = s.z * sh_g, bw = s.w * sh_g;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float4 pk = __ldg(pbase4 + (size_t)k * D4 + tid);
        bx += pk.x; by += pk.y; bz += pk.z; bw += pk.w;
    }

    int row = m * 4 + c;
    float4*       rr4 = reinterpret_cast<float4*>(res_hc) + (size_t)row * D4;
    const float4* gr4 = reinterpret_cast<const float4*>(gamma) + (size_t)c * D4;

    float4 r = rr4[tid];
    float4 x = make_float4(r.x + bx * hc_w, r.y + by * hc_w, r.z + bz * hc_w, r.w + bw * hc_w);
    rr4[tid] = x;

    float s2 = warp_reduce_sum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
    __shared__ float smem[16];
    if (lane == 0) smem[warp] = s2;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 16) ? smem[lane] : 0.0f;
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0) smem[0] = rsqrtf(v * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float sc = smem[0];

    float4 g = __ldg(gr4 + tid);
    float4 y = make_float4(x.x * sc * g.x, x.y * sc * g.y, x.z * sc * g.z, x.w * sc * g.w);
    PDL_TRIGGER();
    if (out_f32) {
        reinterpret_cast<float4*>(out_f32)[(size_t)row * D4 + tid] = y;
    }
    group8_store_q8_1(y, &out_q8[(size_t)row * NB + blk], sub8);
}

// -------------------------------------------------------------------------
// 170-SM 16-Row/CTA Tensor Core IMMA Kernels (sm_80+/sm_120 Blackwell!)
//   - Q5_K 16-row (64T, 2-stage cp.async.cg, m16n8k32): 12288x2048 -> 768 CTAs (4.52 waves!)
//   - Q4_K 16-row (64T, 2-stage cp.async.cg, m16n8k32): DFlash2 2048/6144 -> 128/384 CTAs!
//   - Q6_K 16-row (64T, m16n8k16): ssm_out/attn_q 2048/8192 -> 128/512 CTAs!
//   - Q8_0 16-row (32T = 1 warp/CTA, ZERO __syncthreads!, m16n8k32): 128/512 CTAs!
//   ALL flat latency across M=1..8 AND 100% bit-exact parity across M=1..8!
// -------------------------------------------------------------------------
__global__ void __launch_bounds__(64, 6) matmul_q5_K_imma16_kernel(
        const block_q5_K* __restrict__ W,
        const block_q8_1* __restrict__ X,
        float* __restrict__ Y,
        int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int half    = threadIdx.y; // 0..1
    int lane    = threadIdx.x; // 0..31
    int tid64   = half * 32 + lane;
    int grp     = lane >> 2;   // 0..7
    int t4      = lane & 3;    // 0..3
    int m_base  = blockIdx.y * 8;
    int cur_m   = min(8, M - m_base);
    int nb_w    = K >> 8;
    int nb_x    = K >> 5;
    int tok0    = t4 * 2, tok1 = t4 * 2 + 1;
    int wp_row0 = blockIdx.x * 16;
    int row_lo  = wp_row0 + grp;
    int row_hi  = row_lo + 8;

    __shared__ int      s_xq[2][8][8][9];       // 4,608 B
    __shared__ float    s_xd[2][8][8];          // 512 B
    __shared__ float    s_xs[2][8][8];          // 512 B
    alignas(16) __shared__ uint32_t s_w[2][16][44]; // 5,632 B (2-stage cp.async.cg!)
    __shared__ float    s_red[32][4];           // 512 B  -> Total: 11.7 KB!

    auto issue_stage = [&](int st, int b) {
        // 64 threads load 8 subblocks x cur_m tokens x 8 ints (only ~64-512 ints total!)
        int tot_toks = cur_m * 8; // sb * cur_m
        for (int sbi = tid64; sbi < tot_toks; sbi += 64) {
            int sb  = sbi / cur_m;
            int tok = sbi - sb * cur_m;
            const block_q8_1& xb = X[(size_t)(m_base + tok) * nb_x + b * 8 + sb];
            const int2* x2 = reinterpret_cast<const int2*>(xb.qs);
            int2 q0 = __ldg(x2 + 0), q1 = __ldg(x2 + 1), q2 = __ldg(x2 + 2), q3 = __ldg(x2 + 3);
            s_xq[st][sb][tok][0] = q0.x; s_xq[st][sb][tok][1] = q0.y;
            s_xq[st][sb][tok][2] = q1.x; s_xq[st][sb][tok][3] = q1.y;
            s_xq[st][sb][tok][4] = q2.x; s_xq[st][sb][tok][5] = q2.y;
            s_xq[st][sb][tok][6] = q3.x; s_xq[st][sb][tok][7] = q3.y;
            s_xd[st][sb][tok] = __ldg(&xb.d);
            s_xs[st][sb][tok] = __ldg(&xb.s);
        }
        #pragma unroll
        for (int c = tid64; c < 176; c += 64) {
            int r  = c / 11;
            int q  = c - r * 11;
            int rr = min(wp_row0 + r, N - 1);
            const uint8_t* src = reinterpret_cast<const uint8_t*>(W + (size_t)rr * nb_w + b) + q * 16;
            uint8_t* dst = reinterpret_cast<uint8_t*>(s_w[st][r]) + q * 16;
            cp_async_cg_16(dst, src);
        }
        cp_async_commit();
    };

    // Zero unused token slots once upfront so cur_m < 8 never reads uninitialized SMEM
    if (cur_m < 8) {
        for (int idx = tid64; idx < 2 * 8 * 8; idx += 64) {
            int st = idx >> 6, rem = idx & 63, sb = rem >> 3, tok = rem & 7;
            if (tok >= cur_m) {
                #pragma unroll
                for (int kw = 0; kw < 8; ++kw) s_xq[st][sb][tok][kw] = 0;
                s_xd[st][sb][tok] = 0.0f;
                s_xs[st][sb][tok] = 0.0f;
            }
        }
    }

    float acc_lo0 = 0.0f, acc_lo1 = 0.0f, acc_hi0 = 0.0f, acc_hi1 = 0.0f;
    PDL_WAIT();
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

        const uint32_t* wbl = s_w[cur][grp];
        const uint32_t* wbh = s_w[cur][grp + 8];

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
        s_red[lane][0] = acc_lo0; s_red[lane][1] = acc_lo1;
        s_red[lane][2] = acc_hi0; s_red[lane][3] = acc_hi1;
    }
    __syncthreads();
    PDL_TRIGGER();
    if (half == 0) {
        acc_lo0 += s_red[lane][0]; acc_lo1 += s_red[lane][1];
        acc_hi0 += s_red[lane][2]; acc_hi1 += s_red[lane][3];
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
    (void)W; (void)X; (void)Y; (void)M; (void)N; (void)K;
#endif
}

__global__ void __launch_bounds__(64, 6) matmul_q4_K_imma16_kernel(
        const block_q4_K* __restrict__ W,
        const block_q8_1* __restrict__ X,
        float* __restrict__ Y,
        int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int half    = threadIdx.y; // 0..1
    int lane    = threadIdx.x; // 0..31
    int tid64   = half * 32 + lane;
    int grp     = lane >> 2;
    int t4      = lane & 3;
    int m_base  = blockIdx.y * 8;
    int cur_m   = min(8, M - m_base);
    int nb_w    = K >> 8;
    int nb_x    = K >> 5;
    int tok0    = t4 * 2, tok1 = t4 * 2 + 1;
    int wp_row0 = blockIdx.x * 16;
    int row_lo  = wp_row0 + grp;
    int row_hi  = row_lo + 8;

    __shared__ int      s_xq[2][8][8][9];
    __shared__ float    s_xd[2][8][8];
    __shared__ float    s_xs[2][8][8];
    alignas(16) __shared__ uint32_t s_w[2][16][36]; // 4,608 B
    __shared__ float    s_red[32][4];

    auto issue_stage = [&](int st, int b) {
        int tot_toks = cur_m * 8;
        for (int sbi = tid64; sbi < tot_toks; sbi += 64) {
            int sb  = sbi / cur_m;
            int tok = sbi - sb * cur_m;
            const block_q8_1& xb = X[(size_t)(m_base + tok) * nb_x + b * 8 + sb];
            const int2* x2 = reinterpret_cast<const int2*>(xb.qs);
            int2 q0 = __ldg(x2 + 0), q1 = __ldg(x2 + 1), q2 = __ldg(x2 + 2), q3 = __ldg(x2 + 3);
            s_xq[st][sb][tok][0] = q0.x; s_xq[st][sb][tok][1] = q0.y;
            s_xq[st][sb][tok][2] = q1.x; s_xq[st][sb][tok][3] = q1.y;
            s_xq[st][sb][tok][4] = q2.x; s_xq[st][sb][tok][5] = q2.y;
            s_xq[st][sb][tok][6] = q3.x; s_xq[st][sb][tok][7] = q3.y;
            s_xd[st][sb][tok] = __ldg(&xb.d);
            s_xs[st][sb][tok] = __ldg(&xb.s);
        }
        #pragma unroll
        for (int c = tid64; c < 144; c += 64) {
            int r  = c / 9;
            int q  = c - r * 9;
            int rr = min(wp_row0 + r, N - 1);
            const uint8_t* src = reinterpret_cast<const uint8_t*>(W + (size_t)rr * nb_w + b) + q * 16;
            uint8_t* dst = reinterpret_cast<uint8_t*>(s_w[st][r]) + q * 16;
            cp_async_cg_16(dst, src);
        }
        cp_async_commit();
    };

    if (cur_m < 8) {
        for (int idx = tid64; idx < 2 * 8 * 8; idx += 64) {
            int st = idx >> 6, rem = idx & 63, sb = rem >> 3, tok = rem & 7;
            if (tok >= cur_m) {
                #pragma unroll
                for (int kw = 0; kw < 8; ++kw) s_xq[st][sb][tok][kw] = 0;
                s_xd[st][sb][tok] = 0.0f;
                s_xs[st][sb][tok] = 0.0f;
            }
        }
    }

    float acc_lo0 = 0.0f, acc_lo1 = 0.0f, acc_hi0 = 0.0f, acc_hi1 = 0.0f;
    PDL_WAIT();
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

        const uint32_t* wbl = s_w[cur][grp];
        const uint32_t* wbh = s_w[cur][grp + 8];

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
        s_red[lane][0] = acc_lo0; s_red[lane][1] = acc_lo1;
        s_red[lane][2] = acc_hi0; s_red[lane][3] = acc_hi1;
    }
    __syncthreads();
    PDL_TRIGGER();
    if (half == 0) {
        acc_lo0 += s_red[lane][0]; acc_lo1 += s_red[lane][1];
        acc_hi0 += s_red[lane][2]; acc_hi1 += s_red[lane][3];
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
    (void)W; (void)X; (void)Y; (void)M; (void)N; (void)K;
#endif
}

template <int SPLIT_K>
__global__ void __launch_bounds__(64, 6) q4k_imma16_splitk_kernel(
        const block_q4_K* __restrict__ W,
        const block_q8_1* __restrict__ X,
        float* __restrict__ Y_part,
        int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int half    = threadIdx.y; // 0..1
    int lane    = threadIdx.x; // 0..31
    int tid64   = half * 32 + lane;
    int grp     = lane >> 2;
    int t4      = lane & 3;
    int sk      = blockIdx.y; // 0..SPLIT_K-1
    int nb_w    = K >> 8;
    int nb_x    = K >> 5;
    int b_per   = nb_w / SPLIT_K;
    int b_start = sk * b_per;
    int b_end   = (sk == SPLIT_K - 1) ? nb_w : (b_start + b_per);
    int tok0    = t4 * 2, tok1 = t4 * 2 + 1;
    int wp_row0 = blockIdx.x * 16;
    int row_lo  = wp_row0 + grp;
    int row_hi  = row_lo + 8;

    __shared__ int      s_xq[2][8][8][9];
    __shared__ float    s_xd[2][8][8];
    __shared__ float    s_xs[2][8][8];
    alignas(16) __shared__ uint32_t s_w[2][16][36];
    __shared__ float    s_red[32][4];

    auto issue_stage = [&](int st, int b) {
        int tot_toks = M * 8;
        for (int sbi = tid64; sbi < tot_toks; sbi += 64) {
            int sb  = sbi / M;
            int tok = sbi - sb * M;
            const block_q8_1& xb = X[(size_t)tok * nb_x + b * 8 + sb];
            const int2* x2 = reinterpret_cast<const int2*>(xb.qs);
            int2 q0 = __ldg(x2 + 0), q1 = __ldg(x2 + 1), q2 = __ldg(x2 + 2), q3 = __ldg(x2 + 3);
            s_xq[st][sb][tok][0] = q0.x; s_xq[st][sb][tok][1] = q0.y;
            s_xq[st][sb][tok][2] = q1.x; s_xq[st][sb][tok][3] = q1.y;
            s_xq[st][sb][tok][4] = q2.x; s_xq[st][sb][tok][5] = q2.y;
            s_xq[st][sb][tok][6] = q3.x; s_xq[st][sb][tok][7] = q3.y;
            s_xd[st][sb][tok] = __ldg(&xb.d);
            s_xs[st][sb][tok] = __ldg(&xb.s);
        }
        #pragma unroll
        for (int c = tid64; c < 144; c += 64) {
            int r  = c / 9;
            int q  = c - r * 9;
            int rr = min(wp_row0 + r, N - 1);
            const uint8_t* src = reinterpret_cast<const uint8_t*>(W + (size_t)rr * nb_w + b) + q * 16;
            uint8_t* dst = reinterpret_cast<uint8_t*>(s_w[st][r]) + q * 16;
            cp_async_cg_16(dst, src);
        }
        cp_async_commit();
    };

    if (M < 8) {
        for (int idx = tid64; idx < 2 * 8 * 8; idx += 64) {
            int st = idx >> 6, rem = idx & 63, sb = rem >> 3, tok = rem & 7;
            if (tok >= M) {
                #pragma unroll
                for (int kw = 0; kw < 8; ++kw) s_xq[st][sb][tok][kw] = 0;
                s_xd[st][sb][tok] = 0.0f;
                s_xs[st][sb][tok] = 0.0f;
            }
        }
    }

    float acc_lo0 = 0.0f, acc_lo1 = 0.0f, acc_hi0 = 0.0f, acc_hi1 = 0.0f;
    int n_iters = b_end - b_start;
    PDL_WAIT();
    if (n_iters > 0) issue_stage(0, b_start);

    for (int bi = 0; bi < n_iters; ++bi) {
        int cur = bi & 1;
        if (bi + 1 < n_iters) {
            issue_stage(cur ^ 1, b_start + bi + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const uint32_t* wbl = s_w[cur][grp];
        const uint32_t* wbh = s_w[cur][grp + 8];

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
        s_red[lane][0] = acc_lo0; s_red[lane][1] = acc_lo1;
        s_red[lane][2] = acc_hi0; s_red[lane][3] = acc_hi1;
    }
    __syncthreads();
    PDL_TRIGGER();
    if (half == 0) {
        size_t base = (size_t)sk * M * N;
        if (row_lo < N) {
            if (tok0 < M) Y_part[base + (size_t)tok0 * N + row_lo] = acc_lo0 + s_red[lane][0];
            if (tok1 < M) Y_part[base + (size_t)tok1 * N + row_lo] = acc_lo1 + s_red[lane][1];
        }
        if (row_hi < N) {
            if (tok0 < M) Y_part[base + (size_t)tok0 * N + row_hi] = acc_hi0 + s_red[lane][2];
            if (tok1 < M) Y_part[base + (size_t)tok1 * N + row_hi] = acc_hi1 + s_red[lane][3];
        }
    }
#else
    (void)W; (void)X; (void)Y_part; (void)M; (void)N; (void)K;
#endif
}

__global__ void __launch_bounds__(64, 8) matmul_q6_K_imma16_kernel(
        const block_q6_K* __restrict__ W,
        const block_q8_1* __restrict__ X,
        float* __restrict__ Y,
        int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int half    = threadIdx.y; // 0..1
    int lane    = threadIdx.x; // 0..31
    int tid64   = half * 32 + lane;
    int grp     = lane >> 2;
    int t4      = lane & 3;
    int m_base  = blockIdx.y * 8;
    int cur_m   = min(8, M - m_base);
    int nb_w    = K >> 8;
    int nb_x    = K >> 5;
    int tok0    = t4 * 2, tok1 = t4 * 2 + 1;
    int wp_row0 = blockIdx.x * 16;
    int row_lo  = wp_row0 + grp;
    int row_hi  = row_lo + 8;

    auto pack_q6 = [](uint32_t ql4, uint32_t qh4, int qh_sh, bool hi_nib) -> int {
        uint32_t lo = hi_nib ? ((ql4 >> 4) & 0x0F0F0F0Fu) : (ql4 & 0x0F0F0F0Fu);
        uint32_t hi = ((qh4 >> qh_sh) & 0x03030303u) << 4;
        uint32_t v  = lo | hi;
        return (int)(((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
    };

    __shared__ int      s_xq[8][8][9];   // 2,304 B
    __shared__ float    s_xd[8][8];      // 256 B
    __shared__ uint16_t s_w[16][106];    // 3,392 B
    __shared__ float    s_red[32][4];    // 512 B -> Total: 6.4 KB!

    if (cur_m < 8) {
        int sb = tid64 >> 3, tok = tid64 & 7;
        if (tok >= cur_m) {
            #pragma unroll
            for (int kw = 0; kw < 8; ++kw) s_xq[sb][tok][kw] = 0;
            s_xd[sb][tok] = 0.0f;
        }
    }

    float acc_lo0 = 0.0f, acc_lo1 = 0.0f, acc_hi0 = 0.0f, acc_hi1 = 0.0f;
    for (int b = 0; b < nb_w; ++b) {
        int tot_toks = cur_m * 8;
        for (int sbi = tid64; sbi < tot_toks; sbi += 64) {
            int sb  = sbi / cur_m;
            int tok = sbi - sb * cur_m;
            const block_q8_1& xb = X[(size_t)(m_base + tok) * nb_x + b * 8 + sb];
            const int2* x2 = reinterpret_cast<const int2*>(xb.qs);
            int2 q0 = __ldg(x2 + 0), q1 = __ldg(x2 + 1), q2 = __ldg(x2 + 2), q3 = __ldg(x2 + 3);
            s_xq[sb][tok][0] = q0.x; s_xq[sb][tok][1] = q0.y;
            s_xq[sb][tok][2] = q1.x; s_xq[sb][tok][3] = q1.y;
            s_xq[sb][tok][4] = q2.x; s_xq[sb][tok][5] = q2.y;
            s_xq[sb][tok][6] = q3.x; s_xq[sb][tok][7] = q3.y;
            s_xd[sb][tok] = __ldg(&xb.d);
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            int rr = min(wp_row0 + r, N - 1);
            const uint16_t* src = reinterpret_cast<const uint16_t*>(W + (size_t)rr * nb_w + b);
            s_w[r][tid64] = ldg_moe(src + tid64);
            if (tid64 < 41) s_w[r][64 + tid64] = ldg_moe(src + 64 + tid64);
        }
        __syncthreads();

        const uint8_t* wbl = reinterpret_cast<const uint8_t*>(s_w[grp]);
        const uint8_t* wbh = reinterpret_cast<const uint8_t*>(s_w[grp + 8]);
        const int8_t*  scl = reinterpret_cast<const int8_t*>(wbl + 192);
        const int8_t*  sch = reinterpret_cast<const int8_t*>(wbh + 192);
        float d_lo = half_u16_to_f32(s_w[grp][104]);
        float d_hi = half_u16_to_f32(s_w[grp + 8][104]);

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
            acc_lo0 += dsl0 * xd0 * (float)c0; acc_lo1 += dsl0 * xd1 * (float)c1;
            acc_hi0 += dsh0 * xd0 * (float)c2; acc_hi1 += dsh0 * xd1 * (float)c3;

            c0 = 0; c1 = 0; c2 = 0; c3 = 0;
            mma_m16n8k16_s8(c0, c1, c2, c3, wl1, wh1, s_xq[sb][grp][t4 + 4], 0, 0, 0, 0);
            float dsl1 = d_lo * (float)scl[s_idx + 1], dsh1 = d_hi * (float)sch[s_idx + 1];
            acc_lo0 += dsl1 * xd0 * (float)c0; acc_lo1 += dsl1 * xd1 * (float)c1;
            acc_hi0 += dsh1 * xd0 * (float)c2; acc_hi1 += dsh1 * xd1 * (float)c3;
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
        s_red[lane][0] = acc_lo0; s_red[lane][1] = acc_lo1;
        s_red[lane][2] = acc_hi0; s_red[lane][3] = acc_hi1;
    }
    __syncthreads();
    PDL_TRIGGER();
    if (half == 0) {
        acc_lo0 += s_red[lane][0]; acc_lo1 += s_red[lane][1];
        acc_hi0 += s_red[lane][2]; acc_hi1 += s_red[lane][3];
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
    (void)W; (void)X; (void)Y; (void)M; (void)N; (void)K;
#endif
}

// 1-Warp/CTA (32 threads, ZERO __syncthreads!) 16-Row Q8_0 m16n8k32 Tensor Core Kernel!
__global__ void __launch_bounds__(32, 16) matmul_q8_0_imma16_kernel(
        const block_q8_0* __restrict__ W,
        const block_q8_1* __restrict__ X,
        float* __restrict__ Y,
        int M, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int lane   = threadIdx.x; // 0..31 (only 1 warp -> __syncwarp only!)
    int grp    = lane >> 2;
    int t4     = lane & 3;
    int m_base = blockIdx.y * 8;
    int cur_m  = min(8, M - m_base);
    int nb     = K >> 5;
    int tok0   = t4 * 2, tok1 = t4 * 2 + 1;
    int row0   = blockIdx.x * 16;
    int row_lo = row0 + grp;
    int row_hi = row_lo + 8;

    __shared__ int      s_xq[4][8][9];   // 1,152 B
    __shared__ float    s_xd[4][8];      // 128 B
    alignas(8) __shared__ uint32_t s_w[16][34]; // 2,176 B -> Total: 3.45 KB!

    if (cur_m < 8) {
        int blk = lane >> 3, tok = lane & 7;
        if (tok >= cur_m) {
            #pragma unroll
            for (int kw = 0; kw < 8; ++kw) s_xq[blk][tok][kw] = 0;
            s_xd[blk][tok] = 0.0f;
        }
    }

    float acc_lo0 = 0.0f, acc_lo1 = 0.0f, acc_hi0 = 0.0f, acc_hi1 = 0.0f;
    bool aligned64 = (((uintptr_t)W & 7u) == 0u) && ((nb & 3) == 0);

    for (int b0 = 0; b0 < nb; b0 += 4) {
        int b_lim = min(4, nb - b0);
        int tot = b_lim * cur_m;
        if (lane < tot) {
            int blk = lane / cur_m;
            int tok = lane - blk * cur_m;
            const block_q8_1& xb = X[(size_t)(m_base + tok) * nb + (b0 + blk)];
            const int2* x2 = reinterpret_cast<const int2*>(xb.qs);
            int2 q0 = __ldg(x2 + 0), q1 = __ldg(x2 + 1), q2 = __ldg(x2 + 2), q3 = __ldg(x2 + 3);
            s_xq[blk][tok][0] = q0.x; s_xq[blk][tok][1] = q0.y;
            s_xq[blk][tok][2] = q1.x; s_xq[blk][tok][3] = q1.y;
            s_xq[blk][tok][4] = q2.x; s_xq[blk][tok][5] = q2.y;
            s_xq[blk][tok][6] = q3.x; s_xq[blk][tok][7] = q3.y;
            s_xd[blk][tok] = __ldg(&xb.d);
        }
        if (aligned64 && b_lim == 4) {
            #pragma unroll
            for (int c = lane; c < 272; c += 32) {
                int r  = c / 17;
                int q  = c - r * 17;
                int rr = min(row0 + r, N - 1);
                const uint2* src64 = reinterpret_cast<const uint2*>(W + (size_t)rr * nb + b0);
                reinterpret_cast<uint2*>(s_w[r])[q] = __ldg(src64 + q);
            }
        } else {
            int n_u16 = b_lim * 17;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                int rr = min(row0 + r, N - 1);
                const uint16_t* src16 = reinterpret_cast<const uint16_t*>(W + (size_t)rr * nb + b0);
                uint16_t* dst16 = reinterpret_cast<uint16_t*>(s_w[r]);
                dst16[lane]      = (lane < n_u16)      ? __ldg(src16 + lane)      : (uint16_t)0;
                dst16[lane + 32] = (lane + 32 < n_u16) ? __ldg(src16 + lane + 32) : (uint16_t)0;
                if (lane < 4) dst16[64 + lane] = (64 + lane < n_u16) ? __ldg(src16 + 64 + lane) : (uint16_t)0;
            }
        }
        __syncwarp();

        const uint16_t* lo16 = reinterpret_cast<const uint16_t*>(s_w[grp]);
        const uint16_t* hi16 = reinterpret_cast<const uint16_t*>(s_w[grp + 8]);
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
        __syncwarp();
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
    (void)W; (void)X; (void)Y; (void)M; (void)N; (void)K;
#endif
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
                           cudaStream_t stream,
                           const int32_t* d_M_actual) {
    dim3 grid(D >> 5, M);
    tok_embd_hc_broadcast_kernel<<<grid, 32, 0, stream>>>(
        tok_embd_w.type, (const uint8_t*)tok_embd_w.ptr,
        d_tok_ids, d_tok_history, d_pos_start, d_M_actual, d_res_hc, d_embd_out,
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
        d_tok_ids, nullptr, nullptr, nullptr, nullptr, d_out,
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
                           cudaStream_t stream,
                           const int32_t* d_M_actual,
                           uint32_t* out_mxq,
                           uint8_t* out_mxs) {
    int M_grid = out_mxs ? ((M <= 8) ? 8 : ((M + 7) & ~7)) : M;
    dim3 grid(n_heads, M_grid);
    ple_engram_lookup_gpu_kernel<<<grid, 32, 0, stream>>>(
        d_ple_table, d_tok_history, d_pos_start,
        d_multipliers, d_head_offsets, d_head_vocab_sz,
        d_ple_out, out_mxq, out_mxs, d_M_actual,
        M, ngram_size, per_gram, n_heads, head_dim, eos_id);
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
        if constexpr (T == GGML_TYPE_Q8_0 || T == GGML_TYPE_Q6_K) {
            if (W.is_soa) {
                switch (M) {
                    case 1: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_soa_kernel<T, 4, 1, true>, wp, x_q8, y, M, N, K); break;
                    case 2: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_soa_kernel<T, 4, 2, true>, wp, x_q8, y, M, N, K); break;
                    case 3: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_soa_kernel<T, 4, 3, true>, wp, x_q8, y, M, N, K); break;
                    case 4: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_soa_kernel<T, 4, 4, true>, wp, x_q8, y, M, N, K); break;
                    case 5: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_soa_kernel<T, 4, 5, true>, wp, x_q8, y, M, N, K); break;
                    case 6: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_soa_kernel<T, 4, 6, true>, wp, x_q8, y, M, N, K); break;
                    case 7: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_soa_kernel<T, 4, 7, true>, wp, x_q8, y, M, N, K); break;
                    case 8: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_soa_kernel<T, 4, 8, true>, wp, x_q8, y, M, N, K); break;
                    default: launch_pdl(dim3(gx, (M + 7) / 8), block, stream, matmul_q8_soa_kernel<T, 4, 8, false>, wp, x_q8, y, M, N, K); break;
                }
                return;
            }
        }
        switch (M) {
            case 1: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_4row_kernel<T, 1, true>, wp, x_q8, y, M, N, K); break;
            case 2: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_4row_kernel<T, 2, true>, wp, x_q8, y, M, N, K); break;
            case 3: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_4row_kernel<T, 3, true>, wp, x_q8, y, M, N, K); break;
            case 4: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_4row_kernel<T, 4, true>, wp, x_q8, y, M, N, K); break;
            case 5: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_4row_kernel<T, 5, true>, wp, x_q8, y, M, N, K); break;
            case 6: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_4row_kernel<T, 6, true>, wp, x_q8, y, M, N, K); break;
            case 7: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_4row_kernel<T, 7, true>, wp, x_q8, y, M, N, K); break;
            case 8: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_4row_kernel<T, 8, true>, wp, x_q8, y, M, N, K); break;
            default:
                launch_pdl(dim3(gx, (M + 7) / 8), block, stream, matmul_q8_4row_kernel<T, 8, false>, wp, x_q8, y, M, N, K);
                break;
        }
    };

    auto launch_q = [&](auto tag) {
        constexpr GGMLType T = decltype(tag)::value;
        static const bool is_sm80 = []() {
            cudaFuncAttributes attr{};
            return (cudaFuncGetAttributes(&attr, matmul_q5_K_imma16_kernel) == cudaSuccess) && (attr.binaryVersion >= 80);
        }();
        if constexpr (T == GGML_TYPE_Q8_0) {
            if (N <= 1024 && K >= 1024) {
                dim3 block(32, 4);
                if (W.is_soa) {
                    const int8_t*   wqs = reinterpret_cast<const int8_t*>(wp);
                    const uint16_t* wd  = reinterpret_cast<const uint16_t*>(wp + (size_t)N * K);
                    switch (M) {
                        case 1: launch_pdl(dim3(N, 1), block, stream, matmul_q8_0_splitk_soa_kernel<1, true>, wqs, wd, x_q8, y, M, N, K); break;
                        case 2: launch_pdl(dim3(N, 1), block, stream, matmul_q8_0_splitk_soa_kernel<2, true>, wqs, wd, x_q8, y, M, N, K); break;
                        case 3: launch_pdl(dim3(N, 1), block, stream, matmul_q8_0_splitk_soa_kernel<3, true>, wqs, wd, x_q8, y, M, N, K); break;
                        case 4: launch_pdl(dim3(N, 1), block, stream, matmul_q8_0_splitk_soa_kernel<4, true>, wqs, wd, x_q8, y, M, N, K); break;
                        case 5: launch_pdl(dim3(N, 1), block, stream, matmul_q8_0_splitk_soa_kernel<5, true>, wqs, wd, x_q8, y, M, N, K); break;
                        case 6: launch_pdl(dim3(N, 1), block, stream, matmul_q8_0_splitk_soa_kernel<6, true>, wqs, wd, x_q8, y, M, N, K); break;
                        case 7: launch_pdl(dim3(N, 1), block, stream, matmul_q8_0_splitk_soa_kernel<7, true>, wqs, wd, x_q8, y, M, N, K); break;
                        case 8: launch_pdl(dim3(N, 1), block, stream, matmul_q8_0_splitk_soa_kernel<8, true>, wqs, wd, x_q8, y, M, N, K); break;
                        default: launch_pdl(dim3(N, (M + 7) / 8), block, stream, matmul_q8_0_splitk_soa_kernel<8, false>, wqs, wd, x_q8, y, M, N, K); break;
                    }
                    return;
                }
                const block_q8_0* wq8 = reinterpret_cast<const block_q8_0*>(wp);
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
            if (!W.is_soa && is_sm80 && kt.use_q8_imma16 && (K & 31) == 0 && N > 1024 && K >= 1024) {
                matmul_q8_0_imma16_kernel<<<dim3((N + 15) / 16, (M + 7) / 8), 32, 0, stream>>>(
                    reinterpret_cast<const block_q8_0*>(wp), x_q8, y, M, N, K);
                return;
            }
            if (kt.use_q8_4row_medn && N <= 4096 && M <= 8) {
                launch_4row(tag);
                return;
            }
            if (!W.is_soa && M > 8 && (K & 31) == 0 && N > 1024) {
                matmul_q8_0_imma_kernel<<<dim3((N + 63) / 64, (M + 7) / 8), is_sm80 ? dim3(32, 4) : dim3(32, 8), 0, stream>>>(
                    reinterpret_cast<const block_q8_0*>(wp), x_q8, y, M, N, K);
                return;
            }
        }
        if constexpr (T == GGML_TYPE_Q4_K) {
            if (is_sm80 && kt.use_q4k_imma16 && (K & 255) == 0 && N >= 6144) {
                launch_pdl(dim3((N + 15) / 16, (M + 7) / 8), dim3(32, 2), stream,
                           matmul_q4_K_imma16_kernel,
                           reinterpret_cast<const block_q4_K*>(wp), x_q8, y, M, N, K);
                return;
            }
            if (kt.use_q4k_coop4_small && N <= 4096) {
                launch_4row(tag);
                return;
            }
            if (!kt.use_q4k_coop4_small && (K & 255) == 0 && N >= 1024) {
                matmul_q4_K_imma_kernel<<<dim3((N + 63) / 64, (M + 7) / 8), dim3(32, 8), 0, stream>>>(
                    reinterpret_cast<const block_q4_K*>(wp), x_q8, y, M, N, K);
                return;
            }
        }
        if constexpr (T == GGML_TYPE_Q5_K) {
            if (is_sm80 && kt.use_q5k_imma16 && (K & 255) == 0 && N >= 6144) {
                launch_pdl(dim3((N + 15) / 16, (M + 7) / 8), dim3(32, 2), stream,
                           matmul_q5_K_imma16_kernel,
                           reinterpret_cast<const block_q5_K*>(wp), x_q8, y, M, N, K);
                return;
            }
            if (!kt.use_q5k_coop4 && !kt.use_q5k_imma16 && (K & 255) == 0 && N >= 1024) {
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
            if (!W.is_soa && (K >> 8) < 4) {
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
            if (!W.is_soa && kt.use_lmhead_imma && (K & 255) == 0 && N >= 16384) {
                launch_pdl(dim3((N + 31) / 32, (M + 7) / 8), dim3(32, 4), stream,
                           matmul_q6_K_imma_kernel,
                           reinterpret_cast<const block_q6_K*>(wp), x_q8, y, M, N, K);
                return;
            }
            if (!W.is_soa && is_sm80 && kt.use_q6k_imma16 && (K & 255) == 0 && N >= 6144 && N < 16384) {
                matmul_q6_K_imma16_kernel<<<dim3((N + 15) / 16, (M + 7) / 8), dim3(32, 2), 0, stream>>>(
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
        if constexpr (T == GGML_TYPE_Q8_0 || T == GGML_TYPE_Q6_K) {
            if (W.is_soa) {
                switch (M) {
                    case 1: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_soa_kernel<T, 8, 1, true>, wp, x_q8, y, M, N, K); break;
                    case 2: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_soa_kernel<T, 8, 2, true>, wp, x_q8, y, M, N, K); break;
                    case 3: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_soa_kernel<T, 8, 3, true>, wp, x_q8, y, M, N, K); break;
                    case 4: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_soa_kernel<T, 8, 4, true>, wp, x_q8, y, M, N, K); break;
                    case 5: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_soa_kernel<T, 8, 5, true>, wp, x_q8, y, M, N, K); break;
                    case 6: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_soa_kernel<T, 8, 6, true>, wp, x_q8, y, M, N, K); break;
                    case 7: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_soa_kernel<T, 8, 7, true>, wp, x_q8, y, M, N, K); break;
                    case 8: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_soa_kernel<T, 8, 8, true>, wp, x_q8, y, M, N, K); break;
                    default: launch_pdl(dim3(gx, (M + 7) / 8), block, stream, matmul_q8_soa_kernel<T, 8, 8, false>, wp, x_q8, y, M, N, K); break;
                }
                return;
            }
        }
        switch (M) {
            case 1: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_kernel<T, 1, true>, wp, x_q8, y, M, N, K); break;
            case 2: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_kernel<T, 2, true>, wp, x_q8, y, M, N, K); break;
            case 3: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_kernel<T, 3, true>, wp, x_q8, y, M, N, K); break;
            case 4: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_kernel<T, 4, true>, wp, x_q8, y, M, N, K); break;
            case 5: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_kernel<T, 5, true>, wp, x_q8, y, M, N, K); break;
            case 6: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_kernel<T, 6, true>, wp, x_q8, y, M, N, K); break;
            case 7: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_kernel<T, 7, true>, wp, x_q8, y, M, N, K); break;
            case 8: launch_pdl(dim3(gx, 1), block, stream, matmul_q8_kernel<T, 8, true>, wp, x_q8, y, M, N, K); break;
            default:
                launch_pdl(dim3(gx, (M + 7) / 8), block, stream, matmul_q8_kernel<T, 8, false>, wp, x_q8, y, M, N, K);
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
        case GGML_TYPE_IQ1_S:   launch_q(std::integral_constant<GGMLType, GGML_TYPE_IQ1_S>{}); break;
        case GGML_TYPE_IQ1_M:   launch_q(std::integral_constant<GGMLType, GGML_TYPE_IQ1_M>{}); break;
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
    if (D == 2048 && hc == 4) {
        launch_pdl(dim3(4, M), dim3(512), stream,
                   hc_post_combine_rmsnorm_q8_512_kernel,
                   res_hc, block_out, inject, gamma, out_f32, out_q8, eps);
        return;
    }
    hc_post_combine_rmsnorm_q8_kernel<<<M * hc, 256, 0, stream>>>(
        res_hc, block_out, inject, gamma, out_f32, out_q8, M, hc, D, eps);
}

void hc_down_silu_inject(const DeviceTensor& W, const block_q8_1* x_q8,
                         float* lo_f32, float* inject_out,
                         int M, int lr, int hc, float scale, cudaStream_t stream) {
    int K = (int)W.ne0;
    int N = (int)W.ne1;
    dim3 block(32, 8);
    if (W.is_soa) {
        const int8_t*   wqs = reinterpret_cast<const int8_t*>(W.ptr);
        const uint16_t* wd  = reinterpret_cast<const uint16_t*>((const uint8_t*)W.ptr + (size_t)N * K);
        switch (M) {
            case 1: launch_pdl(dim3(N, 1), block, stream, hc_down_silu_inject_q8_0_soa_kernel<1, true>, wqs, wd, x_q8, lo_f32, inject_out, M, N, K, lr, hc, scale); break;
            case 2: launch_pdl(dim3(N, 1), block, stream, hc_down_silu_inject_q8_0_soa_kernel<2, true>, wqs, wd, x_q8, lo_f32, inject_out, M, N, K, lr, hc, scale); break;
            case 3: launch_pdl(dim3(N, 1), block, stream, hc_down_silu_inject_q8_0_soa_kernel<3, true>, wqs, wd, x_q8, lo_f32, inject_out, M, N, K, lr, hc, scale); break;
            case 4: launch_pdl(dim3(N, 1), block, stream, hc_down_silu_inject_q8_0_soa_kernel<4, true>, wqs, wd, x_q8, lo_f32, inject_out, M, N, K, lr, hc, scale); break;
            case 5: launch_pdl(dim3(N, 1), block, stream, hc_down_silu_inject_q8_0_soa_kernel<5, true>, wqs, wd, x_q8, lo_f32, inject_out, M, N, K, lr, hc, scale); break;
            case 6: launch_pdl(dim3(N, 1), block, stream, hc_down_silu_inject_q8_0_soa_kernel<6, true>, wqs, wd, x_q8, lo_f32, inject_out, M, N, K, lr, hc, scale); break;
            case 7: launch_pdl(dim3(N, 1), block, stream, hc_down_silu_inject_q8_0_soa_kernel<7, true>, wqs, wd, x_q8, lo_f32, inject_out, M, N, K, lr, hc, scale); break;
            case 8: launch_pdl(dim3(N, 1), block, stream, hc_down_silu_inject_q8_0_soa_kernel<8, true>, wqs, wd, x_q8, lo_f32, inject_out, M, N, K, lr, hc, scale); break;
            default: launch_pdl(dim3(N, (M + 7) / 8), block, stream, hc_down_silu_inject_q8_0_soa_kernel<8, false>, wqs, wd, x_q8, lo_f32, inject_out, M, N, K, lr, hc, scale); break;
        }
        return;
    }
    const block_q8_0* wq8 = reinterpret_cast<const block_q8_0*>(W.ptr);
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

void hc_up_pre_gated_q8(const DeviceTensor& W, const float* lo_f32, const float* xn,
                        float* cur_f32, block_q8_1* cur_q8,
                        int M, int hc, int D, cudaStream_t stream) {
    dim3 block(32, 8);
    dim3 grid(D >> 5, M); // 64 x M CTAs
    if (W.type == GGML_TYPE_Q6_K) {
        if (W.is_soa && W.is_hc_interleaved) {
            size_t tot = (size_t)W.ne1; // 8192
            const uint8_t*  w_ql = reinterpret_cast<const uint8_t*>(W.ptr);
            const uint8_t*  w_qh = w_ql + tot * 128;
            const int8_t*   w_sc = reinterpret_cast<const int8_t*>(w_qh + tot * 64);
            const uint16_t* w_d  = reinterpret_cast<const uint16_t*>(w_sc + tot * 16);
            if (M == 1 && hc == 4 && D == 2048) {
                launch_pdl(dim3(64, 4), dim3(32, 4), stream, hc_up_pre_gated_q8_q6_K_soa_splitc_kernel<1>,
                           w_ql, w_qh, w_sc, w_d, lo_f32, xn, cur_f32, cur_q8, D);
                return;
            }
            launch_pdl(grid, block, stream, hc_up_pre_gated_q8_q6_K_soa_kernel,
                       w_ql, w_qh, w_sc, w_d, lo_f32, xn, cur_f32, cur_q8, hc, D);
            return;
        }
        hc_up_pre_gated_q8_q6_K_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const block_q6_K*>(W.ptr), lo_f32, xn, cur_f32, cur_q8, hc, D);
        return;
    }
    if (W.type == GGML_TYPE_Q8_0) {
        if (W.is_soa) {
            const int8_t*   wqs = reinterpret_cast<const int8_t*>(W.ptr);
            const uint16_t* wd  = reinterpret_cast<const uint16_t*>((const uint8_t*)W.ptr + (size_t)W.ne1 * W.ne0);
            launch_pdl(grid, block, stream, hc_up_pre_gated_q8_q8_0_soa_kernel,
                       wqs, wd, lo_f32, xn, cur_f32, cur_q8, hc, D);
            return;
        }
        hc_up_pre_gated_q8_q8_0_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const block_q8_0*>(W.ptr), lo_f32, xn, cur_f32, cur_q8, hc, D);
        return;
    }
    std::fprintf(stderr, "[q4k] Unsupported weight type %d in hc_up_pre_gated_q8\n", (int)W.type);
    std::abort();
}

bool mega_hc_mix_q8(float* res_hc, const float* prev_block_out, const float* prev_inject,
                    const float* gamma, float* xn, block_q8_1* xn_q8,
                    const DeviceTensor& W_down, float* lo_f32, float* inject_out,
                    const DeviceTensor& W_up, float* cur_f32, block_q8_1* cur_q8,
                    int M, float scale, float eps, cudaStream_t stream) {
    static const bool can_coop_130 = []() {
        int dev = 0; cudaDeviceProp p{};
        if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
        if (!p.cooperativeLaunch || p.multiProcessorCount < 130) return false;
        int max_blk = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blk, mega_hc_mix_q8_q6_K_soa_kernel<8>, 256, 0) != cudaSuccess)
            return false;
        return (max_blk * p.multiProcessorCount) >= 130;
    }();
    if (!can_coop_130 || M < 1 || M > 8 || !W_down.is_soa || !W_up.is_soa || !W_up.is_hc_interleaved) return false;
    if (W_down.type != GGML_TYPE_Q8_0 || W_down.ne0 != 8192 || W_down.ne1 != 260) return false;
    if (W_up.type != GGML_TYPE_Q6_K || W_up.ne0 != 256 || W_up.ne1 != 8192) return false;

    const int8_t*   wd_qs = reinterpret_cast<const int8_t*>(W_down.ptr);
    const uint16_t* wd_d  = reinterpret_cast<const uint16_t*>((const uint8_t*)W_down.ptr + (size_t)260 * 8192);
    size_t tot = 8192;
    const uint8_t*  wu_ql = reinterpret_cast<const uint8_t*>(W_up.ptr);
    const uint8_t*  wu_qh = wu_ql + tot * 128;
    const int8_t*   wu_sc = reinterpret_cast<const int8_t*>(wu_qh + tot * 64);
    const uint16_t* wu_d  = reinterpret_cast<const uint16_t*>(wu_sc + tot * 16);

    auto launch_mhc = [&](auto k) {
        cudaLaunchAttribute attrs[1];
        attrs[0].id = cudaLaunchAttributeCooperative;
        attrs[0].val.cooperative = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim  = dim3(130);
        cfg.blockDim = dim3(32, 8);
        cfg.stream   = stream;
        cfg.attrs    = attrs;
        cfg.numAttrs = 1;
        CUDA_CHECK(cudaLaunchKernelEx(&cfg, k,
            res_hc, prev_block_out, prev_inject, gamma, xn, xn_q8,
            wd_qs, wd_d, lo_f32, inject_out,
            wu_ql, wu_qh, wu_sc, wu_d, cur_f32, cur_q8, scale, eps));
    };
    switch (M) {
        case 1: launch_mhc(mega_hc_mix_q8_q6_K_soa_kernel<1>); return true;
        case 2: launch_mhc(mega_hc_mix_q8_q6_K_soa_kernel<2>); return true;
        case 3: launch_mhc(mega_hc_mix_q8_q6_K_soa_kernel<3>); return true;
        case 4: launch_mhc(mega_hc_mix_q8_q6_K_soa_kernel<4>); return true;
        case 5: launch_mhc(mega_hc_mix_q8_q6_K_soa_kernel<5>); return true;
        case 6: launch_mhc(mega_hc_mix_q8_q6_K_soa_kernel<6>); return true;
        case 7: launch_mhc(mega_hc_mix_q8_q6_K_soa_kernel<7>); return true;
        case 8: launch_mhc(mega_hc_mix_q8_q6_K_soa_kernel<8>); return true;
        default: return false;
    }
}

void rmsnorm_flat(const float* x, const float* gamma, float* out,
                  int M, int N, float eps, cudaStream_t stream) {
    rmsnorm_flat_kernel<<<M, 256, 0, stream>>>(x, gamma, out, M, N, eps);
}

void rmsnorm_flat_q8(const float* x, const float* gamma, float* out_f32, block_q8_1* out_q8,
                     int M, int N, float eps, cudaStream_t stream) {
    launch_pdl(dim3(M), dim3(256), stream, rmsnorm_flat_q8_kernel, x, gamma, out_f32, out_q8, M, N, eps);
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
                               int M, int C, int K, int dil, cudaStream_t stream,
                               const float* conv_state_in, const int32_t* d_M_actual) {
    ple_dilated_conv_silu_add_kernel<<<(C + 255) / 256, 256, 0, stream>>>(
        normed, gated, conv_w_f16, conv_state, conv_state_in, hidden, d_M_actual, M, C, K, dil);
}

void gdn_conv1d_prep_qk_bg(const float* qkvz, const float* ba, const float* conv_w,
                           const float* ssm_dt, const float* ssm_a,
                           float* conv_state, float* q_norm, float* k_norm, float* v_out,
                           float* beta_out, float* gate_out,
                           float* trace_qkv_pre, float* trace_q, float* trace_k,
                           float* trace_v, float* trace_g, float* trace_b,
                           int M, float eps, cudaStream_t stream,
                           const float* conv_state_in) {
    launch_pdl(dim3(64), dim3(32), stream, gdn_conv1d_prep_qk_bg_kernel,
        qkvz, ba, conv_w, ssm_dt, ssm_a, conv_state, conv_state_in,
        q_norm, k_norm, v_out, beta_out, gate_out,
        trace_qkv_pre, trace_q, trace_k, trace_v, trace_g, trace_b, M, eps);
}

void gdn_recurrent_step_v(const float* q_norm, const float* k_norm, const float* v_in,
                          const float* gate_log, const float* beta,
                          float* state, float* attn_out, int M, cudaStream_t stream,
                          const float* state_in) {
    dim3 block(32, 4);
    dim3 grid(32, 32);
    launch_pdl(grid, block, stream, gdn_recurrent_v_kernel,
        q_norm, k_norm, v_in, gate_log, beta, state, state_in, attn_out, M);
}

void gdn_restore_replay_all_layers(const float* d_state_snap, float* d_state,
                                   const float* d_conv_state_snap, float* d_conv_state,
                                   const float* d_trace_qkv_pre, const float* d_trace_q,
                                   const float* d_trace_k, const float* d_trace_v,
                                   const float* d_trace_g, const float* d_trace_b,
                                   int n_recr, int max_batch, int n_accept,
                                   cudaStream_t stream,
                                   const half* d_state_snap_f16,
                                   half* d_state_f16) {
    gdn_conv_restore_replay_all_layers_kernel<<<dim3(32, n_recr), 256, 0, stream>>>(
        d_conv_state_snap, d_conv_state, d_trace_qkv_pre, max_batch, n_accept);
    gdn_state_restore_replay_all_layers_kernel<<<dim3(32, 32, n_recr), dim3(32, 4), 0, stream>>>(
        d_state_snap, d_state, d_state_snap_f16, d_state_f16,
        d_trace_q, d_trace_k, d_trace_v, d_trace_g, d_trace_b,
        max_batch, n_accept);
}

void gdn_mega_step_q8(const float* qkvz, const float* ba, const float* conv_w,
                      const float* ssm_dt, const float* ssm_a, const float* ssm_norm,
                      float* conv_state, const float* conv_state_in,
                      float* ssm_state,  const float* ssm_state_in,
                      float* out_f32, block_q8_1* out_q8,
                      float* trace_qkv_pre, float* trace_q, float* trace_k,
                      float* trace_v, float* trace_g, float* trace_b,
                      int M, float eps, cudaStream_t stream,
                      half* ssm_state_f16, const half* ssm_state_in_f16,
                      uint32_t* out_mxq, uint8_t* out_mxs,
                      const int32_t* d_M_actual) {
    static const bool carved = []() {
        ensure_smem_carveout_100(gdn_mega_step_q8_kernel<8>);
        ensure_smem_carveout_100(gdn_mega_step_q8_kernel<16>);
        return true;
    }();
    (void)carved;
    dim3 grid(32, 4);
    dim3 block(32, 8);
    if (M <= 8) {
        int m_pad = out_mxs ? 8 : M;
        launch_pdl(grid, block, stream, gdn_mega_step_q8_kernel<8>,
            qkvz, ba, conv_w, ssm_dt, ssm_a, ssm_norm,
            conv_state, conv_state_in, ssm_state, ssm_state_in,
            ssm_state_f16, ssm_state_in_f16,
            out_f32, out_q8, out_mxq, out_mxs,
            trace_qkv_pre, trace_q, trace_k, trace_v, trace_g, trace_b,
            d_M_actual, M, m_pad, eps);
    } else if (M <= 16) {
        int m_pad = out_mxs ? 16 : M;
        launch_pdl(grid, block, stream, gdn_mega_step_q8_kernel<16>,
            qkvz, ba, conv_w, ssm_dt, ssm_a, ssm_norm,
            conv_state, conv_state_in, ssm_state, ssm_state_in,
            ssm_state_f16, ssm_state_in_f16,
            out_f32, out_q8, out_mxq, out_mxs,
            trace_qkv_pre, trace_q, trace_k, trace_v, trace_g, trace_b,
            d_M_actual, M, m_pad, eps);
    } else {
        // Chunked M=16 execution for M=17..256+ prefill (keeps static SMEM at 24.8 KB = 3 CTAs/SM!)
        for (int m0 = 0; m0 < M; m0 += 16) {
            int cur_m = std::min(16, M - m0);
            int m_pad = out_mxs ? ((cur_m + 7) & ~7) : cur_m;
            const float* cs_in  = (m0 == 0) ? conv_state_in    : nullptr;
            const float* ss_in  = (m0 == 0) ? ssm_state_in     : nullptr;
            const half*  ss_in16= (m0 == 0) ? ssm_state_in_f16 : nullptr;
            launch_pdl(grid, block, stream, gdn_mega_step_q8_kernel<16>,
                qkvz + (size_t)m0 * 12288,
                ba   + (size_t)m0 * 64,
                conv_w, ssm_dt, ssm_a, ssm_norm,
                conv_state, cs_in, ssm_state, ss_in,
                ssm_state_f16, ss_in16,
                out_f32 ? (out_f32 + (size_t)m0 * 4096) : nullptr,
                out_q8  ? (out_q8  + (size_t)m0 * 128)  : nullptr,
                out_mxq ? (out_mxq + (size_t)m0 * 1024) : nullptr,
                out_mxs ? (out_mxs + (size_t)m0 * 128)  : nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, cur_m, m_pad, eps);
        }
    }
}

void gdn_norm_gated_q8(const float* attn_out, const float* ssm_norm, const float* qkvz,
                       int stride_qkvz, float* out_f32, block_q8_1* out_q8,
                       int M, float eps, cudaStream_t stream) {
    dim3 block(32, 4);
    dim3 grid(8, M);
    launch_pdl(grid, block, stream, gdn_norm_gated_q8_kernel,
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

void attn_qkv_idx_prep(
        const float* q_full, const float* q_norm_w, float* q_out, float* gate_out,
        const float* k_in, const float* v_in, int kv_stride, const float* k_norm_w,
        int8_t* k_cache_i8, half* k_scale, int8_t* v_cache_i8, half* v_scale,
        const float* k_idx_raw, int k_idx_stride, const float* idx_k_norm_w,
        half* k_raw_cache, half* k_pool_cache,
        int M, int pos_start, int n_heads, int n_kv_heads, int head_dim,
        int idx_dim, int kpool, int rope_dims, float freq_base, float eps,
        cudaStream_t stream, const int32_t* d_pos_start, const int32_t* d_M_actual) {
    int gx = n_heads + n_kv_heads + ((k_idx_raw != nullptr) ? 1 : 0);
    launch_pdl(dim3(gx, M), dim3(32), stream, attn_qkv_idx_prep_kernel,
        q_full, q_norm_w, q_out, gate_out,
        k_in, v_in, kv_stride, k_norm_w,
        k_cache_i8, k_scale, v_cache_i8, v_scale,
        k_idx_raw, k_idx_stride, idx_k_norm_w, k_raw_cache, k_pool_cache,
        M, pos_start, d_pos_start, d_M_actual,
        n_heads, n_kv_heads, head_dim, idx_dim, kpool, rope_dims, freq_base, eps);
}

void attn_gqa_gated_i8(const float* q, const int8_t* k_cache_i8, const half* k_scale,
                       const int8_t* v_cache_i8, const half* v_scale,
                       const float* gate, const int32_t* sel_blocks,
                       int n_top_blocks, int kpool, float* out,
                       int M, int pos_start, int n_heads, int n_kv_heads, int head_dim,
                       cudaStream_t stream, const int32_t* d_pos_start,
                       block_q8_1* out_q8,
                       uint32_t* out_mxq, uint8_t* out_mxs,
                       const int32_t* d_M_actual) {
    int M_grid = out_mxs ? ((M <= 8) ? 8 : ((M + 7) & ~7)) : M;
    dim3 block(32, 8);
    dim3 grid(n_heads, M_grid);
    launch_pdl(grid, block, stream, attn_gqa_gated_i8_kernel,
        q, k_cache_i8, k_scale, v_cache_i8, v_scale, gate, sel_blocks, n_top_blocks, kpool,
        out, out_q8, out_mxq, out_mxs,
        M, pos_start, d_pos_start, d_M_actual, n_heads, n_kv_heads, head_dim);
}

void qsa_indexer_update_and_select(const float* q_idx_raw, const float* k_idx_raw,
                                   const float* q_norm_w, const float* k_norm_w,
                                   half* k_raw_cache, half* k_pool_cache,
                                   int32_t* sel_blocks,
                                   int M, int pos_start, int n_idx_heads, int idx_dim,
                                   int kpool, int top_k_blocks,
                                   int rope_dims, float freq_base, float eps, cudaStream_t stream,
                                   const int32_t* d_pos_start,
                                   float* d_scores_tmp, int scores_stride,
                                   int q_idx_stride, int k_idx_stride,
                                   bool skip_store_pool, const int32_t* d_M_actual) {
    if (!skip_store_pool) {
        qsa_store_pool_k_kernel<<<1, 32, 0, stream>>>(
            k_idx_raw, k_idx_stride, k_norm_w, k_raw_cache, k_pool_cache,
            M, pos_start, d_pos_start, d_M_actual, idx_dim, kpool, rope_dims, freq_base, eps);
    }
    if (sel_blocks != nullptr && d_scores_tmp != nullptr) {
        qsa_score_topk_kernel<<<M, dim3(32, 8), 0, stream>>>(
            q_idx_raw, q_idx_stride, q_norm_w, k_pool_cache, d_scores_tmp, scores_stride, sel_blocks,
            M, pos_start, d_pos_start, d_M_actual, n_idx_heads, idx_dim, kpool, top_k_blocks, rope_dims, freq_base, eps);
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

void moe_router_f32_topk_build_groups(const DeviceTensor& W_router,
                                      const float* x_f32,
                                      float* logits_buf,
                                      const LayerRoutedExperts& exps,
                                      ExpertGroupTask* d_groups_out,
                                      int32_t* d_n_groups,
                                      int M, int n_experts, int K,
                                      cudaStream_t stream,
                                      const float* W_shexp_scalar,
                                      float* sh_scalar_out) {
    bool fuse_sh = (W_shexp_scalar != nullptr && sh_scalar_out != nullptr);
    bool aligned32 = ((reinterpret_cast<uintptr_t>(W_router.ptr) & 31u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(x_f32) & 31u) == 0u) &&
                     (!fuse_sh || (reinterpret_cast<uintptr_t>(W_shexp_scalar) & 31u) == 0u);
    if (aligned32 && W_router.type == GGML_TYPE_F32 && n_experts == 256 && W_router.ne0 == 2048 && K <= 8 && M >= 1 && M <= 8) {
        const float* wp = reinterpret_cast<const float*>(W_router.ptr);
        const float* sp = fuse_sh ? W_shexp_scalar : nullptr;
        float*       so = fuse_sh ? sh_scalar_out  : nullptr;
        dim3 grid(fuse_sh ? 257 : 256);
        const uint8_t* gb = (const uint8_t*)exps.gate_ptr;
        const uint8_t* ub = (const uint8_t*)exps.up_ptr;
        const uint8_t* db = (const uint8_t*)exps.down_ptr;
        switch (M) {
            case 1: launch_pdl(grid, dim3(256), stream, moe_router_f32_topk_build_groups_kernel<1>, wp, sp, x_f32, logits_buf, so, gb, ub, db, exps.gate_exp_bytes, exps.up_exp_bytes, exps.down_exp_bytes, exps.gate_type, exps.up_type, exps.down_type, d_groups_out, d_n_groups, K); return;
            case 2: launch_pdl(grid, dim3(256), stream, moe_router_f32_topk_build_groups_kernel<2>, wp, sp, x_f32, logits_buf, so, gb, ub, db, exps.gate_exp_bytes, exps.up_exp_bytes, exps.down_exp_bytes, exps.gate_type, exps.up_type, exps.down_type, d_groups_out, d_n_groups, K); return;
            case 3: launch_pdl(grid, dim3(256), stream, moe_router_f32_topk_build_groups_kernel<3>, wp, sp, x_f32, logits_buf, so, gb, ub, db, exps.gate_exp_bytes, exps.up_exp_bytes, exps.down_exp_bytes, exps.gate_type, exps.up_type, exps.down_type, d_groups_out, d_n_groups, K); return;
            case 4: launch_pdl(grid, dim3(256), stream, moe_router_f32_topk_build_groups_kernel<4>, wp, sp, x_f32, logits_buf, so, gb, ub, db, exps.gate_exp_bytes, exps.up_exp_bytes, exps.down_exp_bytes, exps.gate_type, exps.up_type, exps.down_type, d_groups_out, d_n_groups, K); return;
            case 5: launch_pdl(grid, dim3(256), stream, moe_router_f32_topk_build_groups_kernel<5>, wp, sp, x_f32, logits_buf, so, gb, ub, db, exps.gate_exp_bytes, exps.up_exp_bytes, exps.down_exp_bytes, exps.gate_type, exps.up_type, exps.down_type, d_groups_out, d_n_groups, K); return;
            case 6: launch_pdl(grid, dim3(256), stream, moe_router_f32_topk_build_groups_kernel<6>, wp, sp, x_f32, logits_buf, so, gb, ub, db, exps.gate_exp_bytes, exps.up_exp_bytes, exps.down_exp_bytes, exps.gate_type, exps.up_type, exps.down_type, d_groups_out, d_n_groups, K); return;
            case 7: launch_pdl(grid, dim3(256), stream, moe_router_f32_topk_build_groups_kernel<7>, wp, sp, x_f32, logits_buf, so, gb, ub, db, exps.gate_exp_bytes, exps.up_exp_bytes, exps.down_exp_bytes, exps.gate_type, exps.up_type, exps.down_type, d_groups_out, d_n_groups, K); return;
            case 8: launch_pdl(grid, dim3(256), stream, moe_router_f32_topk_build_groups_kernel<8>, wp, sp, x_f32, logits_buf, so, gb, ub, db, exps.gate_exp_bytes, exps.up_exp_bytes, exps.down_exp_bytes, exps.gate_type, exps.up_type, exps.down_type, d_groups_out, d_n_groups, K); return;
        }
    }
    linear_forward(W_router, x_f32, nullptr, logits_buf, M, stream);
    moe_router_topk_and_build_groups(logits_buf, exps, d_groups_out, d_n_groups, M, n_experts, K, stream);
    if (fuse_sh) {
        DeviceTensor Ws{(void*)W_shexp_scalar, GGML_TYPE_F32, W_router.ne0, 1, 1, (size_t)W_router.ne0 * sizeof(float)};
        linear_forward(Ws, x_f32, nullptr, sh_scalar_out, M, stream);
    }
}

void moe_gate_up_silu_f32_soa_persistent(const ExpertGroupTask* d_groups, int max_groups,
                                         const int32_t* d_n_groups, const block_q8_1* x_q8,
                                         float* inter_f32, int K, int inter, cudaStream_t stream,
                                         GGMLType known_gate_type, GGMLType known_up_type);

void moe_gate_up_silu_f32(const ExpertGroupTask* d_groups, int max_groups,
                          const int32_t* d_n_groups, const block_q8_1* x_q8,
                          float* inter_f32, int K, int inter, cudaStream_t stream,
                          GGMLType known_gate_type, GGMLType known_up_type,
                          bool is_soa) {
    if (max_groups <= 0) return;
    if (is_soa && inter == 512 && (K & 255) == 0) {
        moe_gate_up_silu_f32_soa_persistent(d_groups, max_groups, d_n_groups, x_q8, inter_f32,
                                            K, inter, stream, known_gate_type, known_up_type);
        return;
    }
    dim3 block(32, 8);
    dim3 grid(inter / 8, max_groups); // 64 x 8 = 512 CTAs at M=1 (3.01 waves on 170 SMs!)
    bool use_ldg = kernel_tuning().use_iq_ldg_grid;
    if (known_gate_type == known_up_type && (K >> 8) >= 4 && (K & 255) == 0) {
        if (is_soa) {
            switch (known_gate_type) {
                case GGML_TYPE_IQ1_S:   launch_pdl(grid, block, stream, moe_gate_up_silu_f32_soa_kernel<GGML_TYPE_IQ1_S>,   d_groups, max_groups, d_n_groups, x_q8, inter_f32, K, inter); return;
                case GGML_TYPE_IQ1_M:   launch_pdl(grid, block, stream, moe_gate_up_silu_f32_soa_kernel<GGML_TYPE_IQ1_M>,   d_groups, max_groups, d_n_groups, x_q8, inter_f32, K, inter); return;
                case GGML_TYPE_IQ2_XXS: launch_pdl(grid, block, stream, moe_gate_up_silu_f32_soa_kernel<GGML_TYPE_IQ2_XXS>, d_groups, max_groups, d_n_groups, x_q8, inter_f32, K, inter); return;
                case GGML_TYPE_IQ2_XS:  launch_pdl(grid, block, stream, moe_gate_up_silu_f32_soa_kernel<GGML_TYPE_IQ2_XS>,  d_groups, max_groups, d_n_groups, x_q8, inter_f32, K, inter); return;
                case GGML_TYPE_IQ2_S:   launch_pdl(grid, block, stream, moe_gate_up_silu_f32_soa_kernel<GGML_TYPE_IQ2_S>,   d_groups, max_groups, d_n_groups, x_q8, inter_f32, K, inter); return;
                case GGML_TYPE_IQ3_XXS: launch_pdl(grid, block, stream, moe_gate_up_silu_f32_soa_kernel<GGML_TYPE_IQ3_XXS>, d_groups, max_groups, d_n_groups, x_q8, inter_f32, K, inter); return;
                case GGML_TYPE_IQ3_S:   launch_pdl(grid, block, stream, moe_gate_up_silu_f32_soa_kernel<GGML_TYPE_IQ3_S>,   d_groups, max_groups, d_n_groups, x_q8, inter_f32, K, inter); return;
                case GGML_TYPE_IQ4_XS:  launch_pdl(grid, block, stream, moe_gate_up_silu_f32_soa_kernel<GGML_TYPE_IQ4_XS>,  d_groups, max_groups, d_n_groups, x_q8, inter_f32, K, inter); return;
                default: break;
            }
        }
        auto launch_gu = [&](auto tag) {
            constexpr GGMLType WT = decltype(tag)::value;
            if (use_ldg) launch_pdl(grid, block, stream, moe_gate_up_silu_f32_typed_kernel<WT, true>,  d_groups, max_groups, d_n_groups, x_q8, inter_f32, K, inter);
            else         launch_pdl(grid, block, stream, moe_gate_up_silu_f32_typed_kernel<WT, false>, d_groups, max_groups, d_n_groups, x_q8, inter_f32, K, inter);
        };
        switch (known_gate_type) {
            case GGML_TYPE_IQ1_S:   launch_gu(std::integral_constant<GGMLType, GGML_TYPE_IQ1_S>{});   return;
            case GGML_TYPE_IQ1_M:   launch_gu(std::integral_constant<GGMLType, GGML_TYPE_IQ1_M>{});   return;
            case GGML_TYPE_IQ2_XS:  launch_gu(std::integral_constant<GGMLType, GGML_TYPE_IQ2_XS>{});  return;
            case GGML_TYPE_IQ2_S:   launch_gu(std::integral_constant<GGMLType, GGML_TYPE_IQ2_S>{});   return;
            case GGML_TYPE_IQ2_XXS: launch_gu(std::integral_constant<GGMLType, GGML_TYPE_IQ2_XXS>{}); return;
            case GGML_TYPE_IQ3_XXS: launch_gu(std::integral_constant<GGMLType, GGML_TYPE_IQ3_XXS>{}); return;
            case GGML_TYPE_IQ3_S:   launch_gu(std::integral_constant<GGMLType, GGML_TYPE_IQ3_S>{});   return;
            case GGML_TYPE_IQ4_XS:  launch_gu(std::integral_constant<GGMLType, GGML_TYPE_IQ4_XS>{});  return;
            default: break;
        }
    }
    moe_gate_up_silu_f32_generic_kernel<<<grid, block, 0, stream>>>(
        d_groups, max_groups, d_n_groups, x_q8, inter_f32, K, inter);
}

namespace {
template <int EPI>
static inline void dispatch_moe_gate_up_soa_epi(
        const ExpertGroupTask* d_groups, int max_groups, const int32_t* d_n_groups,
        const block_q8_1* x_q8,
        block_q8_1* inter_q8,
        uint32_t* inter_mxq, uint8_t* inter_mxsf,
        uint32_t* inter_nvq, uint8_t* inter_nvsf, float* inter_nvs,
        int K, int inter, cudaStream_t stream,
        GGMLType gt, GGMLType ut) {
    if (max_groups <= 0) return;
    if (ut == GGML_TYPE_F32) ut = gt;
    int tiles_x = inter >> 5;
    int max_tiles = max_groups * tiles_x;
    // M=1 (max_groups<=8 -> 128 tiles) runs 1 tile/CTA; M>1 caps at 510 CTAs (170 SMs x 3 blocks/SM = 100% resident wave!)
    dim3 grid((max_groups <= 8) ? max_tiles : std::min(max_tiles, 510));
    dim3 block(32, 8);

    #define LAUNCH_SOA_PAIR(G_T, U_T) \
        if (gt == G_T && ut == U_T) { \
            launch_pdl(grid, block, stream, moe_gate_up_silu_soa_pair_kernel<G_T, U_T, EPI>, \
                       d_groups, max_groups, d_n_groups, x_q8, \
                       inter_q8, inter_mxq, inter_mxsf, inter_nvq, inter_nvsf, inter_nvs, K, inter); \
            return; \
        }
    LAUNCH_SOA_PAIR(GGML_TYPE_IQ1_S,   GGML_TYPE_IQ1_S)
    LAUNCH_SOA_PAIR(GGML_TYPE_IQ1_M,   GGML_TYPE_IQ1_M)
    LAUNCH_SOA_PAIR(GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS)
    LAUNCH_SOA_PAIR(GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ2_XS)
    LAUNCH_SOA_PAIR(GGML_TYPE_IQ2_S,   GGML_TYPE_IQ2_S)
    LAUNCH_SOA_PAIR(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS)
    LAUNCH_SOA_PAIR(GGML_TYPE_IQ3_S,   GGML_TYPE_IQ3_S)
    LAUNCH_SOA_PAIR(GGML_TYPE_IQ4_XS,  GGML_TYPE_IQ4_XS)
    LAUNCH_SOA_PAIR(GGML_TYPE_IQ1_S,   GGML_TYPE_IQ1_M)
    LAUNCH_SOA_PAIR(GGML_TYPE_IQ1_S,   GGML_TYPE_IQ2_XXS)
    LAUNCH_SOA_PAIR(GGML_TYPE_IQ1_S,   GGML_TYPE_IQ2_XS)
    LAUNCH_SOA_PAIR(GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS)
    LAUNCH_SOA_PAIR(GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XS)
    LAUNCH_SOA_PAIR(GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_S)
    LAUNCH_SOA_PAIR(GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS)
    LAUNCH_SOA_PAIR(GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ2_S)
    LAUNCH_SOA_PAIR(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S)
    #undef LAUNCH_SOA_PAIR

    // CTA-uniform runtime SOA fallback handles ALL remaining 64 <GT, UT> SOA pairs!
    launch_pdl(grid, block, stream, moe_gate_up_silu_soa_pair_kernel<GGML_TYPE_F32, GGML_TYPE_F32, EPI>,
               d_groups, max_groups, d_n_groups, x_q8,
               inter_q8, inter_mxq, inter_mxsf, inter_nvq, inter_nvsf, inter_nvs, K, inter);
}
} // namespace

void moe_gate_up_silu_q8_soa(const ExpertGroupTask* d_groups, int max_groups,
                             const int32_t* d_n_groups, const block_q8_1* x_q8,
                             block_q8_1* inter_q8, int K, int inter, cudaStream_t stream,
                             GGMLType known_gate_type, GGMLType known_up_type) {
    dispatch_moe_gate_up_soa_epi<0>(d_groups, max_groups, d_n_groups, x_q8,
                                    inter_q8, nullptr, nullptr, nullptr, nullptr, nullptr,
                                    K, inter, stream, known_gate_type, known_up_type);
}

void moe_gate_up_silu_mxfp8_soa(const ExpertGroupTask* d_groups, int max_groups,
                                const int32_t* d_n_groups, const block_q8_1* x_q8,
                                uint32_t* inter_mxq, uint8_t* inter_mxsf,
                                int K, int inter, cudaStream_t stream,
                                GGMLType known_gate_type, GGMLType known_up_type) {
    dispatch_moe_gate_up_soa_epi<1>(d_groups, max_groups, d_n_groups, x_q8,
                                    nullptr, inter_mxq, inter_mxsf, nullptr, nullptr, nullptr,
                                    K, inter, stream, known_gate_type, known_up_type);
}

void moe_gate_up_silu_nvfp4_soa(const ExpertGroupTask* d_groups, int max_groups,
                                const int32_t* d_n_groups, const block_q8_1* x_q8,
                                uint32_t* inter_nvq, uint8_t* inter_nvsf, float* inter_nvs,
                                int K, int inter, cudaStream_t stream,
                                GGMLType known_gate_type, GGMLType known_up_type) {
    dispatch_moe_gate_up_soa_epi<2>(d_groups, max_groups, d_n_groups, x_q8,
                                    nullptr, nullptr, nullptr, inter_nvq, inter_nvsf, inter_nvs,
                                    K, inter, stream, known_gate_type, known_up_type);
}

void moe_gate_up_silu_f32_soa_persistent(const ExpertGroupTask* d_groups, int max_groups,
                                         const int32_t* d_n_groups, const block_q8_1* x_q8,
                                         float* inter_f32, int K, int inter, cudaStream_t stream,
                                         GGMLType known_gate_type, GGMLType known_up_type) {
    dispatch_moe_gate_up_soa_epi<3>(d_groups, max_groups, d_n_groups, x_q8,
                                    nullptr, nullptr, nullptr, nullptr, nullptr, inter_f32,
                                    K, inter, stream, known_gate_type, known_up_type);
}

void moe_down_part_from_f32(const ExpertGroupTask* d_groups, int max_groups,
                            const int32_t* d_n_groups, const float* inter_f32,
                            float* part_out, int inter, int D, int K_experts,
                            cudaStream_t stream, GGMLType known_down_type) {
    if (max_groups <= 0) return;
    dim3 block(32, 8);
    if (inter == 512) {
        const auto& kt = kernel_tuning();
        bool use_ldg   = kt.use_iq_ldg_grid;
        bool use_64    = kt.use_moe_down_64row && (max_groups >= 16);
        dim3 grid32((D + 31) / 32, max_groups);
        dim3 grid64((D + 63) / 64, max_groups);
        auto launch_dn = [&](auto tag) {
            constexpr GGMLType WT = decltype(tag)::value;
            if (use_64) {
                if (use_ldg) moe_down_part_from_f32_typed_kernel<WT, 8, true> <<<grid64, block, 0, stream>>>(d_groups, max_groups, d_n_groups, inter_f32, part_out, D, K_experts);
                else         moe_down_part_from_f32_typed_kernel<WT, 8, false><<<grid64, block, 0, stream>>>(d_groups, max_groups, d_n_groups, inter_f32, part_out, D, K_experts);
            } else {
                if (use_ldg) moe_down_part_from_f32_typed_kernel<WT, 4, true> <<<grid32, block, 0, stream>>>(d_groups, max_groups, d_n_groups, inter_f32, part_out, D, K_experts);
                else         moe_down_part_from_f32_typed_kernel<WT, 4, false><<<grid32, block, 0, stream>>>(d_groups, max_groups, d_n_groups, inter_f32, part_out, D, K_experts);
            }
        };
        switch (known_down_type) {
            case GGML_TYPE_IQ1_S:   launch_dn(std::integral_constant<GGMLType, GGML_TYPE_IQ1_S>{});   return;
            case GGML_TYPE_IQ1_M:   launch_dn(std::integral_constant<GGMLType, GGML_TYPE_IQ1_M>{});   return;
            case GGML_TYPE_IQ2_S:   launch_dn(std::integral_constant<GGMLType, GGML_TYPE_IQ2_S>{});   return;
            case GGML_TYPE_IQ2_XS:  launch_dn(std::integral_constant<GGMLType, GGML_TYPE_IQ2_XS>{});  return;
            case GGML_TYPE_IQ2_XXS: launch_dn(std::integral_constant<GGMLType, GGML_TYPE_IQ2_XXS>{}); return;
            case GGML_TYPE_IQ3_XXS: launch_dn(std::integral_constant<GGMLType, GGML_TYPE_IQ3_XXS>{}); return;
            case GGML_TYPE_IQ3_S:   launch_dn(std::integral_constant<GGMLType, GGML_TYPE_IQ3_S>{});   return;
            case GGML_TYPE_IQ4_XS:  launch_dn(std::integral_constant<GGMLType, GGML_TYPE_IQ4_XS>{});  return;
            case GGML_TYPE_Q4_K:    launch_dn(std::integral_constant<GGMLType, GGML_TYPE_Q4_K>{});    return;
            default: break;
        }
    }
    dim3 grid((D + 7) / 8, max_groups);
    moe_down_part_from_f32_generic_kernel<<<grid, block, 0, stream>>>(
        d_groups, max_groups, d_n_groups, inter_f32, part_out, inter, D, K_experts);
}

void quantize_moe_inter_f32_to_q8_1(const ExpertGroupTask* d_groups, int max_groups,
                                    const int32_t* d_n_groups, const float* inter_f32,
                                    block_q8_1* inter_q8, int M_pairs_max, int inter,
                                    cudaStream_t stream) {
    (void)d_groups; (void)max_groups; (void)d_n_groups;
    if (M_pairs_max <= 0) return;
    if (inter == 512) {
        launch_pdl(dim3(M_pairs_max), dim3(32, 8), stream,
                   quantize_moe_inter_f32_to_q8_1_kernel,
                   inter_f32, inter_q8, M_pairs_max);
        return;
    }
    quantize_f32_to_q8_1(inter_f32, inter_q8, M_pairs_max, inter, stream);
}

void moe_down_part_from_q8(const ExpertGroupTask* d_groups, int max_groups,
                           const int32_t* d_n_groups, const block_q8_1* inter_q8,
                           float* part_out, int inter, int D, int K_experts,
                           cudaStream_t stream, GGMLType known_down_type,
                           bool is_soa) {
    if (max_groups <= 0) return;
    dim3 block(32, 8);
    if (inter == 512) {
        if (is_soa) {
            if (max_groups <= 8) {
                dim3 g1d(((D + 31) / 32) * max_groups); // 64 * 8 = 512 CTAs at M=1
                switch (known_down_type) {
                    case GGML_TYPE_IQ1_S:   launch_pdl(g1d, block, stream, moe_down_part_from_q8_soa_kernel<GGML_TYPE_IQ1_S, 4>,   d_groups, max_groups, d_n_groups, inter_q8, part_out, D, K_experts); return;
                    case GGML_TYPE_IQ1_M:   launch_pdl(g1d, block, stream, moe_down_part_from_q8_soa_kernel<GGML_TYPE_IQ1_M, 4>,   d_groups, max_groups, d_n_groups, inter_q8, part_out, D, K_experts); return;
                    case GGML_TYPE_IQ2_XXS: launch_pdl(g1d, block, stream, moe_down_part_from_q8_soa_kernel<GGML_TYPE_IQ2_XXS, 4>, d_groups, max_groups, d_n_groups, inter_q8, part_out, D, K_experts); return;
                    case GGML_TYPE_IQ2_S:   launch_pdl(g1d, block, stream, moe_down_part_from_q8_soa_kernel<GGML_TYPE_IQ2_S, 4>,   d_groups, max_groups, d_n_groups, inter_q8, part_out, D, K_experts); return;
                    case GGML_TYPE_IQ3_XXS: launch_pdl(g1d, block, stream, moe_down_part_from_q8_soa_kernel<GGML_TYPE_IQ3_XXS, 4>, d_groups, max_groups, d_n_groups, inter_q8, part_out, D, K_experts); return;
                    case GGML_TYPE_IQ3_S:   launch_pdl(g1d, block, stream, moe_down_part_from_q8_soa_kernel<GGML_TYPE_IQ3_S, 4>,   d_groups, max_groups, d_n_groups, inter_q8, part_out, D, K_experts); return;
                    case GGML_TYPE_IQ2_XS:  launch_pdl(g1d, block, stream, moe_down_part_from_q8_soa_kernel<GGML_TYPE_IQ2_XS, 4>,  d_groups, max_groups, d_n_groups, inter_q8, part_out, D, K_experts); return;
                    case GGML_TYPE_IQ4_XS:  launch_pdl(g1d, block, stream, moe_down_part_from_q8_soa_kernel<GGML_TYPE_IQ4_XS, 4>,  d_groups, max_groups, d_n_groups, inter_q8, part_out, D, K_experts); return;
                    default: break;
                }
            } else {
                // M > 1: persistent 510-CTA (170 SMs x 3 blocks/SM!) work-stealing grid -> ZERO dead early-exit CTAs!
                int max_tiles = ((D + 63) / 64) * max_groups;
                dim3 g1d(std::min(max_tiles, 510));
                switch (known_down_type) {
                    case GGML_TYPE_IQ1_S:   launch_pdl(g1d, block, stream, moe_down_part_from_q8_soa_kernel<GGML_TYPE_IQ1_S, 8>,   d_groups, max_groups, d_n_groups, inter_q8, part_out, D, K_experts); return;
                    case GGML_TYPE_IQ1_M:   launch_pdl(g1d, block, stream, moe_down_part_from_q8_soa_kernel<GGML_TYPE_IQ1_M, 8>,   d_groups, max_groups, d_n_groups, inter_q8, part_out, D, K_experts); return;
                    case GGML_TYPE_IQ2_XXS: launch_pdl(g1d, block, stream, moe_down_part_from_q8_soa_kernel<GGML_TYPE_IQ2_XXS, 8>, d_groups, max_groups, d_n_groups, inter_q8, part_out, D, K_experts); return;
                    case GGML_TYPE_IQ2_S:   launch_pdl(g1d, block, stream, moe_down_part_from_q8_soa_kernel<GGML_TYPE_IQ2_S, 8>,   d_groups, max_groups, d_n_groups, inter_q8, part_out, D, K_experts); return;
                    case GGML_TYPE_IQ3_XXS: launch_pdl(g1d, block, stream, moe_down_part_from_q8_soa_kernel<GGML_TYPE_IQ3_XXS, 8>, d_groups, max_groups, d_n_groups, inter_q8, part_out, D, K_experts); return;
                    case GGML_TYPE_IQ3_S:   launch_pdl(g1d, block, stream, moe_down_part_from_q8_soa_kernel<GGML_TYPE_IQ3_S, 8>,   d_groups, max_groups, d_n_groups, inter_q8, part_out, D, K_experts); return;
                    case GGML_TYPE_IQ2_XS:  launch_pdl(g1d, block, stream, moe_down_part_from_q8_soa_kernel<GGML_TYPE_IQ2_XS, 8>,  d_groups, max_groups, d_n_groups, inter_q8, part_out, D, K_experts); return;
                    case GGML_TYPE_IQ4_XS:  launch_pdl(g1d, block, stream, moe_down_part_from_q8_soa_kernel<GGML_TYPE_IQ4_XS, 8>,  d_groups, max_groups, d_n_groups, inter_q8, part_out, D, K_experts); return;
                    default: break;
                }
            }
        }
        dim3 grid32((D + 31) / 32, max_groups);
        bool use_ldg = kernel_tuning().use_iq_ldg_grid;
        auto launch_dn = [&](auto tag) {
            constexpr GGMLType WT = decltype(tag)::value;
            if (use_ldg) launch_pdl(grid32, block, stream, moe_down_part_from_q8_typed_kernel<WT, 4, true>,  d_groups, max_groups, d_n_groups, inter_q8, part_out, D, K_experts);
            else         launch_pdl(grid32, block, stream, moe_down_part_from_q8_typed_kernel<WT, 4, false>, d_groups, max_groups, d_n_groups, inter_q8, part_out, D, K_experts);
        };
        switch (known_down_type) {
            case GGML_TYPE_IQ1_S:   launch_dn(std::integral_constant<GGMLType, GGML_TYPE_IQ1_S>{});   return;
            case GGML_TYPE_IQ1_M:   launch_dn(std::integral_constant<GGMLType, GGML_TYPE_IQ1_M>{});   return;
            case GGML_TYPE_IQ2_S:   launch_dn(std::integral_constant<GGMLType, GGML_TYPE_IQ2_S>{});   return;
            case GGML_TYPE_IQ2_XS:  launch_dn(std::integral_constant<GGMLType, GGML_TYPE_IQ2_XS>{});  return;
            case GGML_TYPE_IQ2_XXS: launch_dn(std::integral_constant<GGMLType, GGML_TYPE_IQ2_XXS>{}); return;
            case GGML_TYPE_IQ3_XXS: launch_dn(std::integral_constant<GGMLType, GGML_TYPE_IQ3_XXS>{}); return;
            case GGML_TYPE_IQ3_S:   launch_dn(std::integral_constant<GGMLType, GGML_TYPE_IQ3_S>{});   return;
            case GGML_TYPE_IQ4_XS:  launch_dn(std::integral_constant<GGMLType, GGML_TYPE_IQ4_XS>{});  return;
            case GGML_TYPE_Q4_K:    launch_dn(std::integral_constant<GGMLType, GGML_TYPE_Q4_K>{});    return;
            default: break;
        }
    }
    std::fprintf(stderr, "[q4k] Unsupported type %d / inter %d in moe_down_part_from_q8\n", (int)known_down_type, inter);
    std::abort();
}

void shexp_gate_up_silu_f32_q8_0(const DeviceTensor& W_gate, const DeviceTensor& W_up,
                                 const block_q8_1* x_q8, float* out_f32,
                                 int M, cudaStream_t stream) {
    int K = (int)W_gate.ne0;
    int N = (int)W_gate.ne1;
    dim3 block(32, 4);
    int gx = (N + 1) / 2; // 256 CTAs for N=512 (1.51 waves on 170 SMs!)
    if (W_gate.is_soa && W_up.is_soa) {
        const int8_t*   gqs = reinterpret_cast<const int8_t*>(W_gate.ptr);
        const uint16_t* gd  = reinterpret_cast<const uint16_t*>((const uint8_t*)W_gate.ptr + (size_t)N * K);
        const int8_t*   uqs = reinterpret_cast<const int8_t*>(W_up.ptr);
        const uint16_t* ud  = reinterpret_cast<const uint16_t*>((const uint8_t*)W_up.ptr + (size_t)N * K);
        switch (M) {
            case 1: shexp_gate_up_silu_f32_q8_0_soa_kernel<1, true><<<dim3(gx, 1), block, 0, stream>>>(gqs, gd, uqs, ud, x_q8, out_f32, M, N, K); break;
            case 2: shexp_gate_up_silu_f32_q8_0_soa_kernel<2, true><<<dim3(gx, 1), block, 0, stream>>>(gqs, gd, uqs, ud, x_q8, out_f32, M, N, K); break;
            case 3: shexp_gate_up_silu_f32_q8_0_soa_kernel<3, true><<<dim3(gx, 1), block, 0, stream>>>(gqs, gd, uqs, ud, x_q8, out_f32, M, N, K); break;
            case 4: shexp_gate_up_silu_f32_q8_0_soa_kernel<4, true><<<dim3(gx, 1), block, 0, stream>>>(gqs, gd, uqs, ud, x_q8, out_f32, M, N, K); break;
            case 5: shexp_gate_up_silu_f32_q8_0_soa_kernel<5, true><<<dim3(gx, 1), block, 0, stream>>>(gqs, gd, uqs, ud, x_q8, out_f32, M, N, K); break;
            case 6: shexp_gate_up_silu_f32_q8_0_soa_kernel<6, true><<<dim3(gx, 1), block, 0, stream>>>(gqs, gd, uqs, ud, x_q8, out_f32, M, N, K); break;
            case 7: shexp_gate_up_silu_f32_q8_0_soa_kernel<7, true><<<dim3(gx, 1), block, 0, stream>>>(gqs, gd, uqs, ud, x_q8, out_f32, M, N, K); break;
            case 8: shexp_gate_up_silu_f32_q8_0_soa_kernel<8, true><<<dim3(gx, 1), block, 0, stream>>>(gqs, gd, uqs, ud, x_q8, out_f32, M, N, K); break;
            default: shexp_gate_up_silu_f32_q8_0_soa_kernel<8, false><<<dim3(gx, (M + 7) / 8), block, 0, stream>>>(gqs, gd, uqs, ud, x_q8, out_f32, M, N, K); break;
        }
        return;
    }
    const block_q8_0* wg = reinterpret_cast<const block_q8_0*>(W_gate.ptr);
    const block_q8_0* wu = reinterpret_cast<const block_q8_0*>(W_up.ptr);
    switch (M) {
        case 1: shexp_gate_up_silu_f32_q8_0_kernel<1, true><<<dim3(gx, 1), block, 0, stream>>>(wg, wu, x_q8, out_f32, M, N, K); break;
        case 2: shexp_gate_up_silu_f32_q8_0_kernel<2, true><<<dim3(gx, 1), block, 0, stream>>>(wg, wu, x_q8, out_f32, M, N, K); break;
        case 3: shexp_gate_up_silu_f32_q8_0_kernel<3, true><<<dim3(gx, 1), block, 0, stream>>>(wg, wu, x_q8, out_f32, M, N, K); break;
        case 4: shexp_gate_up_silu_f32_q8_0_kernel<4, true><<<dim3(gx, 1), block, 0, stream>>>(wg, wu, x_q8, out_f32, M, N, K); break;
        case 5: shexp_gate_up_silu_f32_q8_0_kernel<5, true><<<dim3(gx, 1), block, 0, stream>>>(wg, wu, x_q8, out_f32, M, N, K); break;
        case 6: shexp_gate_up_silu_f32_q8_0_kernel<6, true><<<dim3(gx, 1), block, 0, stream>>>(wg, wu, x_q8, out_f32, M, N, K); break;
        case 7: shexp_gate_up_silu_f32_q8_0_kernel<7, true><<<dim3(gx, 1), block, 0, stream>>>(wg, wu, x_q8, out_f32, M, N, K); break;
        case 8: shexp_gate_up_silu_f32_q8_0_kernel<8, true><<<dim3(gx, 1), block, 0, stream>>>(wg, wu, x_q8, out_f32, M, N, K); break;
        default:
            shexp_gate_up_silu_f32_q8_0_kernel<8, false><<<dim3(gx, (M + 7) / 8), block, 0, stream>>>(wg, wu, x_q8, out_f32, M, N, K);
            break;
    }
}

void shexp_down_from_f32_q8_0(const DeviceTensor& W_down, const float* inter_f32,
                              float* out, int M, cudaStream_t stream) {
    int N = (int)W_down.ne1;
    dim3 block(32, 4);
    int gx = (N + 7) / 8; // 256 CTAs for N=2048 (1.51 waves on 170 SMs!)
    if (W_down.is_soa) {
        const int8_t*   dqs = reinterpret_cast<const int8_t*>(W_down.ptr);
        const uint16_t* dd  = reinterpret_cast<const uint16_t*>((const uint8_t*)W_down.ptr + (size_t)N * W_down.ne0);
        switch (M) {
            case 1: shexp_down_from_f32_q8_0_soa_kernel<1, true><<<dim3(gx, 1), block, 0, stream>>>(dqs, dd, inter_f32, out, M, N); break;
            case 2: shexp_down_from_f32_q8_0_soa_kernel<2, true><<<dim3(gx, 1), block, 0, stream>>>(dqs, dd, inter_f32, out, M, N); break;
            case 3: shexp_down_from_f32_q8_0_soa_kernel<3, true><<<dim3(gx, 1), block, 0, stream>>>(dqs, dd, inter_f32, out, M, N); break;
            case 4: shexp_down_from_f32_q8_0_soa_kernel<4, true><<<dim3(gx, 1), block, 0, stream>>>(dqs, dd, inter_f32, out, M, N); break;
            case 5: shexp_down_from_f32_q8_0_soa_kernel<5, true><<<dim3(gx, 1), block, 0, stream>>>(dqs, dd, inter_f32, out, M, N); break;
            case 6: shexp_down_from_f32_q8_0_soa_kernel<6, true><<<dim3(gx, 1), block, 0, stream>>>(dqs, dd, inter_f32, out, M, N); break;
            case 7: shexp_down_from_f32_q8_0_soa_kernel<7, true><<<dim3(gx, 1), block, 0, stream>>>(dqs, dd, inter_f32, out, M, N); break;
            case 8: shexp_down_from_f32_q8_0_soa_kernel<8, true><<<dim3(gx, 1), block, 0, stream>>>(dqs, dd, inter_f32, out, M, N); break;
            default: shexp_down_from_f32_q8_0_soa_kernel<8, false><<<dim3(gx, (M + 7) / 8), block, 0, stream>>>(dqs, dd, inter_f32, out, M, N); break;
        }
        return;
    }
    const block_q8_0* wd = reinterpret_cast<const block_q8_0*>(W_down.ptr);
    switch (M) {
        case 1: shexp_down_from_f32_q8_0_kernel<1, true><<<dim3(gx, 1), block, 0, stream>>>(wd, inter_f32, out, M, N); break;
        case 2: shexp_down_from_f32_q8_0_kernel<2, true><<<dim3(gx, 1), block, 0, stream>>>(wd, inter_f32, out, M, N); break;
        case 3: shexp_down_from_f32_q8_0_kernel<3, true><<<dim3(gx, 1), block, 0, stream>>>(wd, inter_f32, out, M, N); break;
        case 4: shexp_down_from_f32_q8_0_kernel<4, true><<<dim3(gx, 1), block, 0, stream>>>(wd, inter_f32, out, M, N); break;
        case 5: shexp_down_from_f32_q8_0_kernel<5, true><<<dim3(gx, 1), block, 0, stream>>>(wd, inter_f32, out, M, N); break;
        case 6: shexp_down_from_f32_q8_0_kernel<6, true><<<dim3(gx, 1), block, 0, stream>>>(wd, inter_f32, out, M, N); break;
        case 7: shexp_down_from_f32_q8_0_kernel<7, true><<<dim3(gx, 1), block, 0, stream>>>(wd, inter_f32, out, M, N); break;
        case 8: shexp_down_from_f32_q8_0_kernel<8, true><<<dim3(gx, 1), block, 0, stream>>>(wd, inter_f32, out, M, N); break;
        default:
            shexp_down_from_f32_q8_0_kernel<8, false><<<dim3(gx, (M + 7) / 8), block, 0, stream>>>(wd, inter_f32, out, M, N);
            break;
    }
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
    launch_pdl(grid, block, stream, silu_mul_q8_kernel, gate, up, out_q8, total_blocks);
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
    if (D == 2048 && hc == 4 && K_experts == 8) {
        launch_pdl(dim3(4, M), dim3(512), stream,
                   moe_reduce_shexp_hc_rmsnorm_q8_512_kernel,
                   part_out, sh_out, sh_scalar, res_hc, inject, gamma, out_f32, out_q8, eps);
        return;
    }
    moe_reduce_shexp_hc_rmsnorm_q8_kernel<<<M * hc, 256, 0, stream>>>(
        part_out, sh_out, sh_scalar, res_hc, inject, gamma, out_f32, out_q8,
        M, hc, D, K_experts, eps);
}

void argmax_f32(const float* logits, int32_t* out_ids, int M, int V, cudaStream_t stream) {
    constexpr int N_BLK = 64;
    if (M >= 1 && M <= 8 && V >= 4096 && (V & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u)) {
        argmax_f32_stage1_kernel<<<dim3(N_BLK, M), 256, 0, stream>>>(logits, V, N_BLK);
        argmax_f32_stage2_kernel<<<M, N_BLK, 0, stream>>>(out_ids, N_BLK);
        return;
    }
    argmax_f32_kernel<<<M, 256, 0, stream>>>(logits, out_ids, M, V);
}

void lmhead_q6k_soa_argmax(const DeviceTensor& W, const block_q8_1* x_q8,
                           int32_t* out_ids, int M, cudaStream_t stream) {
    static const bool carved = []() {
        ensure_smem_carveout_100(lmhead_q6k_soa_argmax_s1_kernel<1>);
        ensure_smem_carveout_100(lmhead_q6k_soa_argmax_s1_kernel<2>);
        ensure_smem_carveout_100(lmhead_q6k_soa_argmax_s1_kernel<3>);
        ensure_smem_carveout_100(lmhead_q6k_soa_argmax_s1_kernel<4>);
        ensure_smem_carveout_100(lmhead_q6k_soa_argmax_s1_kernel<5>);
        ensure_smem_carveout_100(lmhead_q6k_soa_argmax_s1_kernel<6>);
        ensure_smem_carveout_100(lmhead_q6k_soa_argmax_s1_kernel<7>);
        ensure_smem_carveout_100(lmhead_q6k_soa_argmax_s1_kernel<8>);
        return true;
    }();
    (void)carved;
    int K = (int)W.ne0;
    int N = (int)W.ne1;
    const uint8_t* wp = (const uint8_t*)W.ptr;
    constexpr int N_BLK = 510; // exact 3.00 waves on 170-SM RTX 5090 (<=512 for 1-CTA Stage 2!)
    dim3 block(32, 8);
    switch (M) {
        case 1: launch_pdl(dim3(N_BLK), block, stream, lmhead_q6k_soa_argmax_s1_kernel<1>, wp, x_q8, N, K); break;
        case 2: launch_pdl(dim3(N_BLK), block, stream, lmhead_q6k_soa_argmax_s1_kernel<2>, wp, x_q8, N, K); break;
        case 3: launch_pdl(dim3(N_BLK), block, stream, lmhead_q6k_soa_argmax_s1_kernel<3>, wp, x_q8, N, K); break;
        case 4: launch_pdl(dim3(N_BLK), block, stream, lmhead_q6k_soa_argmax_s1_kernel<4>, wp, x_q8, N, K); break;
        case 5: launch_pdl(dim3(N_BLK), block, stream, lmhead_q6k_soa_argmax_s1_kernel<5>, wp, x_q8, N, K); break;
        case 6: launch_pdl(dim3(N_BLK), block, stream, lmhead_q6k_soa_argmax_s1_kernel<6>, wp, x_q8, N, K); break;
        case 7: launch_pdl(dim3(N_BLK), block, stream, lmhead_q6k_soa_argmax_s1_kernel<7>, wp, x_q8, N, K); break;
        case 8: launch_pdl(dim3(N_BLK), block, stream, lmhead_q6k_soa_argmax_s1_kernel<8>, wp, x_q8, N, K); break;
        default: std::fprintf(stderr, "[q4k] Invalid M=%d in lmhead_q6k_soa_argmax\n", M); std::abort();
    }
    launch_pdl(dim3(M), dim3(512), stream, lmhead_argmax_s2_512_kernel, out_ids, N_BLK);
}

void lmhead_q6k_soa_topk16(const DeviceTensor& W, const block_q8_1* x_q8,
                           float* part_vals, int32_t* part_ids,
                           float* out_vals, int32_t* out_ids,
                           int M, int top_k, cudaStream_t stream) {
    static const bool carved = []() {
        ensure_smem_carveout_100(lmhead_q6k_soa_topk16_s1_kernel<1>);
        ensure_smem_carveout_100(lmhead_q6k_soa_topk16_s1_kernel<2>);
        ensure_smem_carveout_100(lmhead_q6k_soa_topk16_s1_kernel<3>);
        ensure_smem_carveout_100(lmhead_q6k_soa_topk16_s1_kernel<4>);
        ensure_smem_carveout_100(lmhead_q6k_soa_topk16_s1_kernel<5>);
        ensure_smem_carveout_100(lmhead_q6k_soa_topk16_s1_kernel<6>);
        ensure_smem_carveout_100(lmhead_q6k_soa_topk16_s1_kernel<7>);
        ensure_smem_carveout_100(lmhead_q6k_soa_topk16_s1_kernel<8>);
        return true;
    }();
    (void)carved;
    int K = (int)W.ne0;
    int N = (int)W.ne1;
    const uint8_t* wp = (const uint8_t*)W.ptr;
    constexpr int N_BLK = 510;
    dim3 block(32, 8);
    switch (M) {
        case 1: launch_pdl(dim3(N_BLK), block, stream, lmhead_q6k_soa_topk16_s1_kernel<1>, wp, x_q8, part_vals, part_ids, N, K); break;
        case 2: launch_pdl(dim3(N_BLK), block, stream, lmhead_q6k_soa_topk16_s1_kernel<2>, wp, x_q8, part_vals, part_ids, N, K); break;
        case 3: launch_pdl(dim3(N_BLK), block, stream, lmhead_q6k_soa_topk16_s1_kernel<3>, wp, x_q8, part_vals, part_ids, N, K); break;
        case 4: launch_pdl(dim3(N_BLK), block, stream, lmhead_q6k_soa_topk16_s1_kernel<4>, wp, x_q8, part_vals, part_ids, N, K); break;
        case 5: launch_pdl(dim3(N_BLK), block, stream, lmhead_q6k_soa_topk16_s1_kernel<5>, wp, x_q8, part_vals, part_ids, N, K); break;
        case 6: launch_pdl(dim3(N_BLK), block, stream, lmhead_q6k_soa_topk16_s1_kernel<6>, wp, x_q8, part_vals, part_ids, N, K); break;
        case 7: launch_pdl(dim3(N_BLK), block, stream, lmhead_q6k_soa_topk16_s1_kernel<7>, wp, x_q8, part_vals, part_ids, N, K); break;
        case 8: launch_pdl(dim3(N_BLK), block, stream, lmhead_q6k_soa_topk16_s1_kernel<8>, wp, x_q8, part_vals, part_ids, N, K); break;
        default: std::fprintf(stderr, "[q4k] Invalid M=%d in lmhead_q6k_soa_topk16\n", M); std::abort();
    }
    launch_pdl(dim3(1, M), dim3(512), stream, lmhead_topk16_s2_512_kernel,
               (const float*)part_vals, (const int32_t*)part_ids, out_vals, out_ids, N_BLK, top_k);
}

void q4k_imma16_splitk(const DeviceTensor& W, const block_q8_1* x_q8,
                       float* y_part, int M, int split_k, cudaStream_t stream) {
    int K = (int)W.ne0;
    int N = (int)W.ne1;
    static const int sm_major = []() {
        int dev = 0; cudaDeviceProp p{};
        cudaGetDevice(&dev); cudaGetDeviceProperties(&p, dev);
        return p.major;
    }();
    if (sm_major >= 8 && W.type == GGML_TYPE_Q4_K && (K & 255) == 0 && M >= 1 && M <= 8) {
        const block_q4_K* wp = reinterpret_cast<const block_q4_K*>(W.ptr);
        dim3 grid((N + 15) / 16, split_k);
        dim3 block(32, 2);
        if (split_k == 4) {
            launch_pdl(grid, block, stream, q4k_imma16_splitk_kernel<4>, wp, x_q8, y_part, M, N, K);
            return;
        }
        if (split_k == 5) {
            launch_pdl(grid, block, stream, q4k_imma16_splitk_kernel<5>, wp, x_q8, y_part, M, N, K);
            return;
        }
    }
    // Clean portable fallback (e.g., Turing sm_75): slice 0 holds full GEMM, remaining slices zeroed
    linear_forward(W, nullptr, x_q8, y_part, M, stream);
    if (split_k > 1) {
        CUDA_CHECK(cudaMemsetAsync(y_part + (size_t)M * N, 0,
                                   (size_t)(split_k - 1) * M * N * sizeof(float), stream));
    }
}


} // namespace q4k
