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

// 8-bit FP8 (e4m3 + ue8m0 block-32) activations for M=1..64+ tokens (zero global scale!)
struct MXFP8Act {
    uint32_t* q  = nullptr; // [M_pad, K/4]  packed 4x e4m3 bytes
    uint8_t*  sf = nullptr; // [M_pad, K/32] ue8m0 byte per 32 elems (0 for unused tokens t >= M!)
};

// MoE intermediate 8-bit FP8 activations for up to M*8 pairs (K = 512 -> 16 blocks of 32!)
struct MXFP8MoEInter {
    uint32_t* q  = nullptr; // [max_pairs, 128] u32
    uint8_t*  sf = nullptr; // [max_pairs, 16]  u8
};

namespace q4k {

size_t mx_w4_matrix_bytes(int N, int K, size_t* out_q_bytes = nullptr);
size_t mx_w8_matrix_bytes(int N, int K, size_t* out_q_bytes = nullptr);

// GPU Load-Time Packers (zero global scale, 1-pass per tile!)
void mx_pack_w4_from_f32(const float* d_f32, int N, int K, void* dst_buf, cudaStream_t stream);
void mx_pack_w4_gate_up_paired(const float* d_gate, const float* d_up, int inter, int K, void* dst_buf, cudaStream_t stream);
void mx_pack_w8_from_f32(const float* d_f32, int N, int K, void* dst_buf, cudaStream_t stream);
void mx_pack_w8_gate_up_paired(const float* d_gate, const float* d_up, int inter, int K, void* dst_buf, cudaStream_t stream);
void mx_pack_w8_hc_up_interleaved(const float* d_f32_c_d_k, int D, int K, void* dst_buf, cudaStream_t stream);

// Ultra-fast 1-pass FP32 [M, K] -> MXFP8Act (zero __syncthreads__, 1 warp per 32 elems!)
void mxfp8_quantize_f32(
    const float* x_f32, const MXFP8Act& dst, int M, int K, cudaStream_t stream,
    const int32_t* d_M_actual = nullptr);

// Fused Final Flat RMSNorm + Inline MXFP8Act (1 launch instead of rmsnorm_flat + mxfp8_quantize_f32!)
void rmsnorm_flat_mxfp8(
    const float* x, const float* gamma, float* out_f32, const MXFP8Act& out_mx,
    int M, int D, float eps, cudaStream_t stream,
    const int32_t* d_M_actual = nullptr);

// Fused HC Post-Combine + Grouped RMSNorm -> xn_f32 + MXFP8Act (8192) + optional Q8_1!
void hc_post_combine_rmsnorm_mxfp8(
    float* res_hc, const float* block_out, const float* inject,
    const float* gamma, float* out_f32, const MXFP8Act& out_mx, block_q8_1* out_q8,
    int M, int hc, int D, float eps, cudaStream_t stream,
    const int32_t* d_M_actual = nullptr);

void rmsnorm_grouped_mxfp8(
    const float* x, const float* gamma, float* out_f32, const MXFP8Act& out_mx, block_q8_1* out_q8,
    int M, int hc, int D, float eps, cudaStream_t stream,
    const int32_t* d_M_actual = nullptr);

// Fused MoE Reduce + Next-Layer HC Post-Combine + Grouped RMSNorm -> xn_f32 + MXFP8Act (8192)!
void moe_reduce_shexp_hc_rmsnorm_mxfp8(
    const float* part_out, const float* sh_out, const float* sh_scalar,
    float* res_hc, const float* inject, const float* gamma,
    float* out_f32, const MXFP8Act& out_mx, block_q8_1* out_q8,
    int M, int hc, int D, int K_experts, float eps, cudaStream_t stream,
    const int32_t* d_M_actual = nullptr);

// Single-Launch Fused 16-CTA W8A8 MoE Router (SMEM Split-K=8 + Top-8 + LPT + M<=64 chunk-split + CASD group counter!)
void w8a8_moe_router_topk_build_groups(
    const MXW8Tensor&         W_router_w8,    // [256, 2048] W8
    const MXFP8Act&           X_mx,           // [M, 2048] e4m3
    const float*              x_f32,          // [M, 2048] only used if W_shexp_scalar != nullptr
    float*                    d_part_scratch, // unused (kept for API compatibility; reduced in SMEM!)
    float*                    logits_buf,     // [M, 256]
    const LayerRoutedExperts& exps,
    ExpertGroupTask*          d_groups_out,
    int32_t*                  d_n_groups,
    int M, int K_top,
    cudaStream_t              stream,
    const float*              W_shexp_scalar    = nullptr,
    float*                    sh_scalar_out     = nullptr,
    const int32_t*            d_M_actual        = nullptr,
    int32_t*                  d_step_moe_groups = nullptr);

// Single-Launch Fused Split-K=16 W8A8 HC Down (260->272 x 8192 -> deletes 81 s2 launches/step!)
void w8a8_hc_down_silu_inject(
    const MXW8Tensor& W, const MXFP8Act& X,
    float* d_part_scratch, // [16, 16, 272]
    float* lo_f32, float* inject_out,
    int M, float scale, cudaStream_t stream,
    const int32_t* d_M_actual = nullptr);

// W8A8 HC Up + Pre-Gated Combine -> cur_f32 + inline MXFP8Act + optional Q8_1 + optional NVFP4Act!
void w8a8_hc_up_pre_gated(
    const MXW8Tensor& W_interleaved, // [8192, 256] row = d*4 + c
    const float*      lo_f32,        // [M, 256]
    const float*      xn,            // [M, 4, 2048]
    float*            cur_f32,       // [M, 2048]
    const MXFP8Act*   cur_mx,        // optional [M, 2048] inline e4m3!
    block_q8_1*       cur_q8,        // optional [M, 64] inline Q8_1!
    int M, cudaStream_t stream,
    const NVFP4Act*   cur_nv     = nullptr,
    const int32_t*    d_M_actual = nullptr);

// Combined Single-Wave Gated DeltaNet Projections: W4A8 wqkv_z (12288x2048) + W8A8 ssm_ba (64x2048 Split-K=8)!
// Deletes 30 launches + 60 stream event fork/join nodes per step!
void w4a8_wqkvz_w8_ba_forward(
    const MXW4Tensor& W_qkvz, // [12288, 2048] W4
    const MXW8Tensor& W_ba,   // [64, 2048] W8
    const MXFP8Act&   X,      // [M, 2048]
    float*            Y_qkvz, // [M, 12288]
    float*            Y_ba,   // [M, 64]
    float*            d_ba_part_scratch, // [8, 16, 64] (or d_mx_splitk_part_)
    int M, cudaStream_t stream,
    const int32_t*    d_M_actual = nullptr);

// Combined <1-Wave (146/154-CTA!) Full-Attention Projections:
// W4A8 wq (8192x2048) + W8A8 wkvi ([wk(512); wv(512); wk_idx(128); wq_idx(512)] = 1152/1664 x 2048)!
// Deletes 30-40 launches + 40 stream fork/joins + all d_x_q8_ writes on Full-Attention layers!
void w4a8_wq_w8_kvi_forward(
    const MXW4Tensor& W_q,     // [8192, 2048] W4
    const MXW8Tensor& W_kvi,   // [1664, 2048] W8
    const MXFP8Act&   X,       // [M, 2048]
    float*            Y_q,     // [M, 8192]
    float*            Y_kvi,   // [M, 1664] (stride 1664!)
    int               kvi_active_rows, // 1152 normally, 1664 when sparse QSA needs index_q_proj
    int M, cudaStream_t stream,
    const int32_t*    d_M_actual = nullptr);

// General W4A8 Linear Forward (M=1..64+, NT=4 32-tok dynamic-SMEM tiling for M>=25 prefill!)
void w4a8_linear_forward(
    const MXW4Tensor& W, const MXFP8Act& X, float* Y,
    float* d_splitk_scratch,
    int M, cudaStream_t stream,
    const int32_t* d_M_actual = nullptr);

// High-precision W8A8 Linear Forward for K=2048 (M=1..64+!)
void w8a8_linear_forward(
    const MXW8Tensor& W, const MXFP8Act& X, float* Y,
    float* d_splitk_scratch,
    int M, cudaStream_t stream,
    const int32_t* d_M_actual = nullptr);

// Fused W4A8 / W8A8 Shared Expert / DFlash2 FFN: Gate+Up+SiLU+MXFP8 (K=2048, inter multiple of 32!)
void w4a8_shexp_gate_up_silu_quant(
    const MXW4Tensor& W_gu_paired, const MXFP8Act& X, const MXFP8Act& inter_mx,
    int M, cudaStream_t stream);

void w8a8_shexp_gate_up_silu_quant(
    const MXW8Tensor& W_gu_paired, const MXFP8Act& X, const MXFP8Act& inter_mx,
    int M, cudaStream_t stream);

// Pure Split-K=6 W4A8 / W8A8 Linear for DFlash2 w_down (2048 x 6144 -> [6, M, 2048] partial, zero barrier!)
void w4a8_linear_6k_splitk6_part(
    const MXW4Tensor& W, const MXFP8Act& X, float* Y_part, int M, cudaStream_t stream);

void w8a8_linear_6k_splitk6_part(
    const MXW8Tensor& W, const MXFP8Act& X, float* Y_part, int M, cudaStream_t stream);

// Pure Split-K=5 W4A8 Linear for DFlash2 fc_w (2048 x 10240 -> [5, M, 2048] partial, zero barrier!)
void w4a8_linear_10k_splitk5_part(
    const MXW4Tensor& W, const MXFP8Act& X, float* Y_part, int M, cudaStream_t stream);

// Persistent Work-Stealing W4A8 Routed MoE + Optional Fused Virtual Shared Expert (0 dead CTAs, .cs hints!)
void w4a8_moe_gate_up_silu_quant(
    const ExpertGroupTask*  d_groups, int max_groups, const int32_t* d_n_groups,
    const LayerMXW4Experts& mx_exps, const MXFP8Act& X, const MXFP8MoEInter& inter,
    cudaStream_t stream,
    const int32_t*          d_M_actual     = nullptr,
    const MXW4Tensor*       shexp_gu_w4    = nullptr,
    const MXFP8Act*         shexp_inter_mx = nullptr,
    int                     M_max          = 0);

void w4a8_moe_down_part(
    const ExpertGroupTask*  d_groups, int max_groups, const int32_t* d_n_groups,
    const LayerMXW4Experts& mx_exps, const MXFP8MoEInter& inter,
    float* part_out, int K_experts, cudaStream_t stream,
    const int32_t*          d_M_actual     = nullptr,
    const MXW4Tensor*       shexp_dn_w4    = nullptr,
    const MXFP8Act*         shexp_inter_mx = nullptr,
    float*                  shexp_out      = nullptr,
    int                     M_max          = 0);

// Standalone quantize of MoE inter_f32 -> MXFP8MoEInter (for hybrid IQ2 GateUp + W4A8 Down!)
void mxfp8_quantize_moe_inter_f32(
    const float* inter_f32, const MXFP8MoEInter& inter, int M_pairs_max, cudaStream_t stream);

// Fused 510-CTA W4A8 LMHead + Argmax (.cs streaming loads, M=1..64!) & Zero-Barrier Top-16
void w4a8_lmhead_argmax(
    const MXW4Tensor& W, const MXFP8Act& X, int32_t* out_ids, int M, cudaStream_t stream,
    const int32_t* d_M_actual = nullptr);

void w4a8_lmhead_topk16(
    const MXW4Tensor& W, const MXFP8Act& X,
    float* part_vals, int32_t* part_ids,
    float* out_vals, int32_t* out_ids,
    int M, int top_k, cudaStream_t stream);

} // namespace q4k
