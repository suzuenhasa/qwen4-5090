#pragma once
#include "kernels.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// =========================================================================
// Blackwell sm_120a Native Hardware NVFP4 (e2m1 + ue4m3 block-16) Kernels
// Uses PTX 8.7+: mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X
//                .m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
// Layout: A = 16 weight rows (pre-swizzled for 1x LDG.128 per warp),
//         B = up to 8 tokens simultaneously (1 cycle for M=1..8!)
// =========================================================================

struct NVFP4Tensor {
    void*     ptr          = nullptr; // single contiguous GPU buffer: [q_bytes | sf_bytes]
    uint4*    q_ptr        = nullptr; // [N_pad/16, K/64, 32] uint4  (N_pad * K / 2 bytes)
    uint32_t* sf_ptr       = nullptr; // [N_pad/16, K/64, 16] uint32 (N_pad * K / 16 bytes)
    float     global_scale = 1.0f;    // S_W = max(|W|) / (6.0 * 448.0)
    int       N            = 0;       // logical output rows
    int       N_pad        = 0;       // padded to multiple of 16
    int       K            = 0;       // input dim (multiple of 64)
    size_t    nbytes       = 0;
};

// Per-layer 256-expert NVFP4 descriptor (single contiguous slab for Gate+Up and Down)
struct LayerNVFP4Experts {
    void*     gate_up_ptr     = nullptr; // [256] interleaved Gate(512) + Up(512) = 1024 rows x 2048 K
    void*     down_ptr        = nullptr; // [256] Down 2048 rows x 512 K
    float*    d_gate_up_scale = nullptr; // [256] per-expert FP32 global scale S_W for Gate+Up
    float*    d_down_scale    = nullptr; // [256] per-expert FP32 global scale S_W for Down
    size_t    gate_up_stride  = 0;       // bytes per expert (q + sf)
    size_t    down_stride     = 0;       // bytes per expert (q + sf)
    size_t    gate_up_q_bytes = 0;       // offset to sf within each Gate+Up expert
    size_t    down_q_bytes    = 0;       // offset to sf within each Down expert
    bool      enabled         = false;
};

// Compact online-quantized NVFP4 activations for M <= 8 tokens (padded to 8)
struct NVFP4Act {
    uint32_t* q  = nullptr; // [8, K/8]  packed e2m1 nibbles (0-padded for t >= M)
    uint32_t* sf = nullptr; // [8, K/64] packed 4x ue4m3 scales
    float*    s  = nullptr; // [8]       per-token global FP32 scale S_X
};

// MoE intermediate NVFP4 buffer for up to M*8 token-expert pairs (dynamic per-pair global scale s!)
struct NVFP4MoEInter {
    uint32_t* q  = nullptr; // [max_pairs, 512/8]  = [64, 64] u32 = 16 KB
    uint32_t* sf = nullptr; // [max_pairs, 512/64] = [64, 8]  u32 = 2 KB
    float*    s  = nullptr; // [max_pairs]         = [64]     f32 = 256 B (dynamic per-pair scale!)
};

namespace q4k {

// Returns true iff compiled for sm_120a AND running on a compute capability >= 12.0 GPU.
bool nvfp4_runtime_supported();

// Compute exact byte size of an MMA-pre-swizzled NVFP4 matrix [N, K].
size_t nvfp4_matrix_bytes(int N, int K, size_t* out_q_bytes = nullptr);

// GPU load-time dequantization of any supported GGUF matrix [N, K] into FP32 [N, K].
void gguf_dequant_matrix_to_f32(
    const void* d_raw, GGMLType type, float* d_f32, int N, int K, cudaStream_t stream);

// GPU load-time conversion of FP32 [N, K] -> MMA-pre-swizzled NVFP4 [N_pad, K] + global scale S_W.
// Writes directly into pre-allocated dst_buf (size nvfp4_matrix_bytes(N, K)) and writes *d_scale_out (or returns host scale if d_scale_out==nullptr).
float nvfp4_pack_from_f32(
    const float* d_f32, int N, int K, void* dst_buf, float* d_scale_out, cudaStream_t stream);

// Convenience: pack interleaved HC W_up [4, D, 256] FP32 -> [D*4, 256] NVFP4 (row = d_idx*4 + c).
float nvfp4_pack_hc_up_interleaved(
    const float* d_f32_c_d_k, int D, int K, void* dst_buf, cudaStream_t stream);

// Pack Gate [inter, K] + Up [inter, K] into interleaved 16-row blocks:
// For each m16 in 0..inter/16-1: tile (2*m16) = Gate rows [m16*16..+15], tile (2*m16+1) = Up rows [m16*16..+15].
// Returns global scale S_W (and writes to *d_scale_out if non-null).
float nvfp4_pack_gate_up_paired(
    const float* d_gate_f32, const float* d_up_f32, int inter, int K,
    void* dst_buf, float* d_scale_out, cudaStream_t stream);

// Convert FP32 [N, K] -> FP16 [N, K] (for qheat-gpu FP16 MoE Router!)
void f32_to_f16_matrix(const float* d_f32, half* d_f16, int64_t n_elems, cudaStream_t stream);

// Online FP32 [M, K] -> NVFP4Act (M=1..8, zero-pads t=M..7).
void nvfp4_quantize_f32(
    const float* x_f32, const NVFP4Act& dst, int M, int K, cudaStream_t stream);

// General NVFP4 m16n8k64 linear forward: Y [M, N] = X_nvfp4 [M, K] @ W_nvfp4^T [N, K], M=1..8.
void nvfp4_linear_forward(
    const NVFP4Tensor& W, const NVFP4Act& X, float* Y, int M, cudaStream_t stream);

// Fused Split-K NVFP4 HC Down + Scale + SiLU + Inject:
// W [260 -> 272, 8192] NVFP4, X [M, 8192] NVFP4 -> lo_f32 [M, 256] + inject_out [M, 4]!
void nvfp4_hc_down_silu_inject(
    const NVFP4Tensor& W, const NVFP4Act& X,
    float* d_part_scratch, // [M, 272] zeroed/accumulated internally
    float* lo_f32, float* inject_out,
    int M, float scale, cudaStream_t stream);

// Fused Inline-Quantizing NVFP4 HC Up + Pre-Gated Combine -> cur_f32 [M, 2048] + inline cur_nvfp4 + optional cur_q8!
void nvfp4_hc_up_pre_gated(
    const NVFP4Tensor& W_interleaved, // [8192, 256] row = d*4 + c
    const float*       lo_f32,        // [M, 256]
    const float*       xn,            // [M, 4, 2048]
    float*             cur_f32,       // [M, 2048]
    const NVFP4Act*    cur_nvfp4,     // optional [M, 2048] inline NVFP4 quant!
    block_q8_1*        cur_q8,        // optional [M, 64] inline Q8_1 quant!
    int M, cudaStream_t stream);

// Fused NVFP4 Shared Expert: Gate+Up+SiLU+Inline NVFP4 -> Down (2 ultra-fast Tensor Core launches!)
void nvfp4_shexp_gate_up_silu_quant(
    const NVFP4Tensor& W_gate_up_paired, // [1024, 2048] paired 16-row tiles
    const NVFP4Act&    X,                // [M, 2048]
    const NVFP4Act&    inter_nvfp4,      // [M, 512]
    int M, cudaStream_t stream);

void nvfp4_shexp_down(
    const NVFP4Tensor& W_down,           // [2048, 512]
    const NVFP4Act&    inter_nvfp4,      // [M, 512]
    float*             sh_out,           // [M, 2048]
    int M, cudaStream_t stream);

// Fused NVFP4 Routed MoE Gate+Up + SiLU + In-Register NVFP4 Quant (ZERO inter_f32 write, ZERO quant launch!)
void nvfp4_moe_gate_up_silu_quant(
    const ExpertGroupTask*    d_groups,
    int                       max_groups,
    const int32_t*            d_n_groups,
    const LayerNVFP4Experts&  nv_exps,
    const NVFP4Act&           X,          // [M, 2048]
    const NVFP4MoEInter&      inter,      // [max_pairs, 512]
    cudaStream_t              stream);

// NVFP4 Routed MoE Down: 1 m16n8k64 cycle for ALL n_toks <= 8 -> part_out [M*8, 2048]!
void nvfp4_moe_down_part(
    const ExpertGroupTask*    d_groups,
    int                       max_groups,
    const int32_t*            d_n_groups,
    const LayerNVFP4Experts&  nv_exps,
    const NVFP4MoEInter&      inter,      // [max_pairs, 512]
    float*                    part_out,   // [M * 8 * 2048]
    int                       K_experts,
    cudaStream_t              stream);

// Standalone quantize of MoE inter_f32 -> NVFP4MoEInter (for hybrid IQ2 GateUp + NVFP4 Down!)
void nvfp4_quantize_moe_inter_f32(
    const float*         inter_f32, // [M_pairs_max, 512]
    const NVFP4MoEInter& inter,
    int                  M_pairs_max,
    cudaStream_t         stream);

// Fused NVFP4 LMHead + Greedy Argmax (510 CTAs, ZERO logits write -> ~165 us for M=1..8!)
void nvfp4_lmhead_argmax(
    const NVFP4Tensor& W, const NVFP4Act& X, int32_t* out_ids, int M, cudaStream_t stream);

// Fused NVFP4 LMHead + Top-16 for DFlash2 (510 CTAs, ZERO logits write -> ~175 us for M=1..8!)
void nvfp4_lmhead_topk16(
    const NVFP4Tensor& W, const NVFP4Act& X,
    float* part_vals, int32_t* part_ids,
    float* out_vals, int32_t* out_ids,
    int M, int top_k, cudaStream_t stream);

// qheat-gpu FP16 MoE Router (1.05 MB vs 2.09 MB FP32 -> 2x less traffic, LPT multi-token-first sort!)
void moe_router_f16_topk_build_groups(
    const half*               W_router_f16,   // [256, 2048] FP16
    const float*              x_f32,          // [M, 2048]
    float*                    logits_buf,     // [M, 256]
    const LayerRoutedExperts& exps,
    ExpertGroupTask*          d_groups_out,
    int32_t*                  d_n_groups,
    int M, int K_top,
    cudaStream_t              stream,
    const float*              W_shexp_scalar = nullptr,
    float*                    sh_scalar_out  = nullptr);

} // namespace q4k
