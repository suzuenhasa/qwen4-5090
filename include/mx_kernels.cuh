#pragma once
#include "kernels.cuh"
#include "nvfp4_kernels.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// =========================================================================
// Blackwell sm_120a Native MXFP8/MXFP4 Mixed-Precision Tensor Core Kernels
// Uses PTX 8.7+ kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.ue8m0:
//   - W4A8 (e2m1 weights x e4m3 FP8 activations, 4.25 bpw = 0.53125 B/w!)
//   - W8A8 (e4m3 weights x e4m3 FP8 activations, 8.25 bpw = 1.03125 B/w, 0.9% err!)
// Zero global scale needed (ue8m0 covers 2^-126..2^+127 per 32-elem block!)
// =========================================================================

struct MXW4Tensor {
    void*     ptr    = nullptr; // contiguous [q_bytes | sf_bytes]
    uint4*    q_ptr  = nullptr; // [N_pad/16, K/64, 32] uint4  (lo nibs = k0..31, hi nibs = k32..63)
    uint16_t* sf_ptr = nullptr; // [N_pad/16, K/64, 16] u16    (lo byte = sf_k0, hi byte = sf_k1)
    int       N      = 0;
    int       N_pad  = 0;
    int       K      = 0;       // multiple of 64
    size_t    nbytes = 0;
};

struct MXW8Tensor {
    void*    ptr    = nullptr; // contiguous [q_bytes | sf_bytes]
    uint4*   q_ptr  = nullptr; // [N_pad/16, K/32, 32] uint4  (e4m3 bytes)
    uint8_t* sf_ptr = nullptr; // [N_pad/16, K/32, 16] uint8  (ue8m0)
    int      N      = 0;
    int      N_pad  = 0;
    int      K      = 0;       // multiple of 32
    size_t   nbytes = 0;
};

struct LayerMXW4Experts {
    void*  gate_up_ptr     = nullptr; // [256] paired 16-row Gate+Up W4 (1024 x 2048)
    void*  down_ptr        = nullptr; // [256] Down W4 (2048 x 512)
    size_t gate_up_stride  = 0;
    size_t down_stride     = 0;
    size_t gate_up_q_bytes = 0;
    size_t down_q_bytes    = 0;
    bool   enabled         = false;
};

// 8-bit FP8 (e4m3 + ue8m0 block-32) activations for M <= 8 tokens (zero global scale!)
struct MXFP8Act {
    uint32_t* q  = nullptr; // [8, K/4]  packed 4x e4m3 bytes
    uint8_t*  sf = nullptr; // [8, K/32] ue8m0 byte per 32 elems (0 for unused tokens t >= M!)
};

// MoE intermediate 8-bit FP8 activations for up to M*8 pairs (K = 512 -> 16 blocks of 32!)
struct MXFP8MoEInter {
    uint32_t* q  = nullptr; // [max_pairs, 128] u32 = 32 KB
    uint8_t*  sf = nullptr; // [max_pairs, 16]  u8  = 1 KB
};

namespace q4k {

size_t mx_w4_matrix_bytes(int N, int K, size_t* out_q_bytes = nullptr);
size_t mx_w8_matrix_bytes(int N, int K, size_t* out_q_bytes = nullptr);

// GPU Load-Time Packers (zero global scale, 1-pass per tile!)
void mx_pack_w4_from_f32(const float* d_f32, int N, int K, void* dst_buf, cudaStream_t stream);
void mx_pack_w4_gate_up_paired(const float* d_gate, const float* d_up, int inter, int K, void* dst_buf, cudaStream_t stream);
void mx_pack_w8_from_f32(const float* d_f32, int N, int K, void* dst_buf, cudaStream_t stream);
void mx_pack_w8_hc_up_interleaved(const float* d_f32_c_d_k, int D, int K, void* dst_buf, cudaStream_t stream);

// Ultra-fast 1-pass FP32 [M, K] -> MXFP8Act (zero __syncthreads__, 1 warp per 32 elems!)
void mxfp8_quantize_f32(const float* x_f32, const MXFP8Act& dst, int M, int K, cudaStream_t stream);

// Fused HC Post-Combine + Grouped RMSNorm -> xn_f32 + MXFP8Act (8192) + optional Q8_1!
void hc_post_combine_rmsnorm_mxfp8(
    float* res_hc, const float* block_out, const float* inject,
    const float* gamma, float* out_f32, const MXFP8Act& out_mx, block_q8_1* out_q8,
    int M, int hc, int D, float eps, cudaStream_t stream);

void rmsnorm_grouped_mxfp8(
    const float* x, const float* gamma, float* out_f32, const MXFP8Act& out_mx, block_q8_1* out_q8,
    int M, int hc, int D, float eps, cudaStream_t stream);

// Fused MoE Reduce + Next-Layer HC Post-Combine + Grouped RMSNorm -> xn_f32 + MXFP8Act (8192)!
void moe_reduce_shexp_hc_rmsnorm_mxfp8(
    const float* part_out, const float* sh_out, const float* sh_scalar,
    float* res_hc, const float* inject, const float* gamma,
    float* out_f32, const MXFP8Act& out_mx, block_q8_1* out_q8,
    int M, int hc, int D, int K_experts, float eps, cudaStream_t stream);

// W8A8 MoE Router (0.54 MB, M=1..8 in 1 cycle -> ~4.3 us vs 11.0 us FP32!) + LPT sort + fused shexp_scalar!
void w8a8_moe_router_topk_build_groups(
    const MXW8Tensor&         W_router_w8,    // [256, 2048] W8
    const MXFP8Act&           X_mx,           // [M, 2048] e4m3
    const float*              x_f32,          // [M, 2048] only used if W_shexp_scalar != nullptr
    float*                    d_part_scratch, // [8, 8, 256] deterministic Split-K=8 scratch
    float*                    logits_buf,     // [M, 256]
    const LayerRoutedExperts& exps,
    ExpertGroupTask*          d_groups_out,
    int32_t*                  d_n_groups,
    int M, int K_top,
    cudaStream_t              stream,
    const float*              W_shexp_scalar = nullptr,
    float*                    sh_scalar_out  = nullptr);

// W8A8 HC Down (260->272 x 8192, deterministic Split-K=8 -> ~4.5 us for M=1..8!)
void w8a8_hc_down_silu_inject(
    const MXW8Tensor& W, const MXFP8Act& X,
    float* d_part_scratch, // [8, 8, 272]
    float* lo_f32, float* inject_out,
    int M, float scale, cudaStream_t stream);

// W8A8 HC Up + Pre-Gated Combine -> cur_f32 + inline MXFP8Act + optional Q8_1 + optional NVFP4Act!
void w8a8_hc_up_pre_gated(
    const MXW8Tensor& W_interleaved, // [8192, 256] row = d*4 + c
    const float*      lo_f32,        // [M, 256]
    const float*      xn,            // [M, 4, 2048]
    float*            cur_f32,       // [M, 2048]
    const MXFP8Act*   cur_mx,        // optional [M, 2048] inline e4m3!
    block_q8_1*       cur_q8,        // optional [M, 64] inline Q8_1!
    int M, cudaStream_t stream,
    const NVFP4Act*   cur_nv = nullptr); // optional [M, 2048] inline NVFP4 (deletes 40x quantize launches!)

// General W4A8 Linear Forward (M=1..8 in 1 cycle! Split-K=4 for N<=2048, K>=4096!)
void w4a8_linear_forward(
    const MXW4Tensor& W, const MXFP8Act& X, float* Y,
    float* d_splitk_scratch, // optional [4, 8, 2048] for K=4096 Split-K!
    int M, cudaStream_t stream);

// High-precision W8A8 Linear Forward for K=2048 (ssm_beta_alpha, wk, wv — Split-K=8 on aux stream!)
void w8a8_linear_forward(
    const MXW8Tensor& W, const MXFP8Act& X, float* Y,
    float* d_splitk_scratch, // optional [8, 8, 512] for Split-K=8 (N <= 512)
    int M, cudaStream_t stream);

// Fused W4A8 Shared Expert / DFlash2 FFN: Gate+Up+SiLU+MXFP8 (K=2048, inter multiple of 32!)
void w4a8_shexp_gate_up_silu_quant(
    const MXW4Tensor& W_gu_paired, const MXFP8Act& X, const MXFP8Act& inter_mx,
    int M, cudaStream_t stream);

// Pure Split-K=6 W4A8 Linear for DFlash2 w_down (2048 x 6144 -> [6, M, 2048] partial, zero barrier!)
void w4a8_linear_6k_splitk6_part(
    const MXW4Tensor& W, const MXFP8Act& X, float* Y_part, int M, cudaStream_t stream);

// Fused W4A8 Routed MoE Gate+Up + SiLU + Inline MXFP8 Quant (ZERO inter_f32, 8-bit FP8 inter!)
void w4a8_moe_gate_up_silu_quant(
    const ExpertGroupTask*  d_groups, int max_groups, const int32_t* d_n_groups,
    const LayerMXW4Experts& mx_exps, const MXFP8Act& X, const MXFP8MoEInter& inter,
    cudaStream_t stream);

// W4A8 Routed MoE Down (12.68 us COLD M=1..8, 4.85 us M=1, 8-bit FP8 activations!)
void w4a8_moe_down_part(
    const ExpertGroupTask*  d_groups, int max_groups, const int32_t* d_n_groups,
    const LayerMXW4Experts& mx_exps, const MXFP8MoEInter& inter,
    float* part_out, int K_experts, cudaStream_t stream);

// Standalone quantize of MoE inter_f32 -> MXFP8MoEInter (for hybrid IQ2 GateUp + W4A8 Down!)
void mxfp8_quantize_moe_inter_f32(
    const float* inter_f32, const MXFP8MoEInter& inter, int M_pairs_max, cudaStream_t stream);

// Fused 510-CTA W4A8 LMHead + Argmax & Top-16 (270 MB -> ~165 us, 8-bit FP8 activations!)
void w4a8_lmhead_argmax(
    const MXW4Tensor& W, const MXFP8Act& X, int32_t* out_ids, int M, cudaStream_t stream);

void w4a8_lmhead_topk16(
    const MXW4Tensor& W, const MXFP8Act& X,
    float* part_vals, int32_t* part_ids,
    float* out_vals, int32_t* out_ids,
    int M, int top_k, cudaStream_t stream);

} // namespace q4k
