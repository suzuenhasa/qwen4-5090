#pragma once
#include "kernels.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

struct MXW4Tensor;
struct MXFP8Act;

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
    bool      is_nv2          = false;   // true = both Gate+Up and Down use 2-bit NV2 -> m16n8k64
    bool      is_nv3          = false;   // true = both Gate+Up and Down use 3-bit NV3 -> m16n8k64
    int       gu_bits         = 4;       // 4 = NVFP4 (1.125 MiB), 3 = NV3 (0.875 MiB), 2 = NV2 (0.625 MiB)
    int       dn_bits         = 4;       // 4 = NVFP4 (0.5625 MiB), 3 = NV3 (0.4375 MiB), 2 = NV2 (0.3125 MiB)
    bool      enabled         = false;
};

// Compact online-quantized NVFP4 activations for M=1..64+ tokens (padded to multiple of 8)
struct NVFP4Act {
    uint32_t* q  = nullptr; // [M_pad, K/8]  packed e2m1 nibbles
    uint32_t* sf = nullptr; // [M_pad, K/64] packed 4x ue4m3 scales
    float*    s  = nullptr; // [M_pad]       per-token global FP32 scale S_X
};

// MoE intermediate NVFP4 buffer for up to M*8 token-expert pairs (dynamic per-pair global scale s!)
struct NVFP4MoEInter {
    uint32_t* q  = nullptr; // [max_pairs, 512/8]  = [max_pairs, 64] u32
    uint32_t* sf = nullptr; // [max_pairs, 512/64] = [max_pairs, 8]  u32
    float*    s  = nullptr; // [max_pairs]         f32
};

namespace q4k {

bool nvfp4_runtime_supported();

size_t nvfp4_matrix_bytes(int N, int K, size_t* out_q_bytes = nullptr);
size_t nv3_matrix_bytes(int N, int K, size_t* out_q_bytes = nullptr);
size_t nv2_matrix_bytes(int N, int K, size_t* out_q_bytes = nullptr);

void gguf_dequant_matrix_to_f32(
    const void* d_raw, GGMLType type, float* d_f32, int N, int K, cudaStream_t stream);

float nvfp4_pack_from_f32(
    const float* d_f32, int N, int K, void* dst_buf, float* d_scale_out, cudaStream_t stream);

float nv3_pack_from_f32(
    const float* d_f32, int N, int K, void* dst_buf, float* d_scale_out, cudaStream_t stream);

float nv2_pack_from_f32(
    const float* d_f32, int N, int K, void* dst_buf, float* d_scale_out, cudaStream_t stream);

float nvfp4_pack_hc_up_interleaved(
    const float* d_f32_c_d_k, int D, int K, void* dst_buf, cudaStream_t stream);

float nvfp4_pack_gate_up_paired(
    const float* d_gate_f32, const float* d_up_f32, int inter, int K,
    void* dst_buf, float* d_scale_out, cudaStream_t stream);

float nv3_pack_gate_up_paired(
    const float* d_gate_f32, const float* d_up_f32, int inter, int K,
    void* dst_buf, float* d_scale_out, cudaStream_t stream);

float nv2_pack_gate_up_paired(
    const float* d_gate_f32, const float* d_up_f32, int inter, int K,
    void* dst_buf, float* d_scale_out, cudaStream_t stream);

void f32_to_f16_matrix(const float* d_f32, half* d_f16, int64_t n_elems, cudaStream_t stream);

void nvfp4_quantize_f32(
    const float* x_f32, const NVFP4Act& dst, int M, int K, cudaStream_t stream);

void nvfp4_linear_forward(
    const NVFP4Tensor& W, const NVFP4Act& X, float* Y, int M, cudaStream_t stream);

void nvfp4_hc_down_silu_inject(
    const NVFP4Tensor& W, const NVFP4Act& X,
    float* d_part_scratch,
    float* lo_f32, float* inject_out,
    int M, float scale, cudaStream_t stream);

void nvfp4_hc_up_pre_gated(
    const NVFP4Tensor& W_interleaved,
    const float*       lo_f32,
    const float*       xn,
    float*             cur_f32,
    const NVFP4Act*    cur_nvfp4,
    block_q8_1*        cur_q8,
    int M, cudaStream_t stream);

void nvfp4_shexp_gate_up_silu_quant(
    const NVFP4Tensor& W_gate_up_paired,
    const NVFP4Act&    X,
    const NVFP4Act&    inter_nvfp4,
    int M, cudaStream_t stream);

void nvfp4_shexp_down(
    const NVFP4Tensor& W_down,
    const NVFP4Act&    inter_nvfp4,
    float*             sh_out,
    int M, cudaStream_t stream);

// Persistent Work-Stealing NVFP4 Routed MoE + Optional Fused MX W4A8 Virtual Shared Expert!
// Eliminates all 80 Shared-Expert launches, all 40 MoE fork/join events, and all dead early-exit CTAs!
void nvfp4_moe_gate_up_silu_quant(
    const ExpertGroupTask*    d_groups,
    int                       max_groups,
    const int32_t*            d_n_groups,
    const LayerNVFP4Experts&  nv_exps,
    const NVFP4Act&           X,
    const NVFP4MoEInter&      inter,
    cudaStream_t              stream,
    const int32_t*            d_M_actual     = nullptr,
    const MXW4Tensor*         shexp_gu_w4    = nullptr,
    const MXFP8Act*           shexp_x_mx     = nullptr,
    const MXFP8Act*           shexp_inter_mx = nullptr,
    int                       M_max          = 0);

void nvfp4_moe_down_part(
    const ExpertGroupTask*    d_groups,
    int                       max_groups,
    const int32_t*            d_n_groups,
    const LayerNVFP4Experts&  nv_exps,
    const NVFP4MoEInter&      inter,
    float*                    part_out,
    int                       K_experts,
    cudaStream_t              stream,
    const int32_t*            d_M_actual     = nullptr,
    const MXW4Tensor*         shexp_dn_w4    = nullptr,
    const MXFP8Act*           shexp_inter_mx = nullptr,
    float*                    shexp_out      = nullptr,
    int                       M_max          = 0);

void nvfp4_quantize_moe_inter_f32(
    const float*         inter_f32,
    const NVFP4MoEInter& inter,
    int                  M_pairs_max,
    cudaStream_t         stream);

void nvfp4_lmhead_argmax(
    const NVFP4Tensor& W, const NVFP4Act& X, int32_t* out_ids, int M, cudaStream_t stream,
    const int32_t* d_M_actual = nullptr);

void nvfp4_lmhead_topk16(
    const NVFP4Tensor& W, const NVFP4Act& X,
    float* part_vals, int32_t* part_ids,
    float* out_vals, int32_t* out_ids,
    int M, int top_k, cudaStream_t stream);

void moe_router_f16_topk_build_groups(
    const half*               W_router_f16,
    const float*              x_f32,
    float*                    logits_buf,
    const LayerRoutedExperts& exps,
    ExpertGroupTask*          d_groups_out,
    int32_t*                  d_n_groups,
    int M, int K_top,
    cudaStream_t              stream,
    const float*              W_shexp_scalar = nullptr,
    float*                    sh_scalar_out  = nullptr);

} // namespace q4k
