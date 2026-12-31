#pragma once
#include "ggml_quants.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::abort(); \
    } \
} while (0)

struct DeviceTensor {
    void*    ptr    = nullptr;
    GGMLType type   = GGML_TYPE_F32;
    int64_t  ne0    = 0; // inner / K dim
    int64_t  ne1    = 0; // outer / N dim (rows)
    int64_t  ne2    = 1;
    size_t   nbytes = 0;
    bool     is_soa = false;             // zero-overhead SOA repacked layout (Q8_0: qs then d; Q6_K: ql,qh,sc,d)
    bool     is_hc_interleaved = false;  // HC up Q6_K [4, D] repacked as [D, 4] for adjacent stream loads
};

// Direct contiguous pure-VRAM routed expert descriptor per layer (zero slot table, zero misses!)
struct LayerRoutedExperts {
    void*    gate_ptr = nullptr;
    void*    up_ptr   = nullptr;
    void*    down_ptr = nullptr;
    GGMLType gate_type = GGML_TYPE_IQ2_XS;
    GGMLType up_type   = GGML_TYPE_IQ2_XS;
    GGMLType down_type = GGML_TYPE_IQ2_S;
    size_t   gate_exp_bytes = 0;
    size_t   up_exp_bytes   = 0;
    size_t   down_exp_bytes = 0;
    bool     gate_is_soa    = false;
    bool     up_is_soa      = false;
    bool     down_is_soa    = false;
};

// Grouped descriptor for batched MoE execution (read each unique expert ONCE from GDDR7 across M=1..8 tokens)
struct ExpertGroupTask {
    const void* gate_ptr;
    const void* up_ptr;
    const void* down_ptr;
    GGMLType    gate_type;
    GGMLType    up_type;
    GGMLType    down_type;
    int32_t     n_toks;      // 1..8
    int32_t     tok_idx[8];
    float       weight[8];
    int32_t     inter_base;  // offset into inter_f32 [total_pairs, inter]
    uint8_t     slot_k[8];   // exact router rank [0..7] for deterministic atomic-free reduction
    int32_t     exp_id;      // expert index [0..255] (used by Blackwell NVFP4 MoE!)
};

namespace q4k {

// -------------------------------------------------------------------------
// 1. GPU-Resident Token Embedding & Engram/PLE Lookup (Zero CPU Decode!)
// -------------------------------------------------------------------------
// Look up M token IDs from GPU-resident token_embd.weight, optionally write d_tok_history[pos..pos+M-1],
// and broadcast directly into d_res_hc [M, hc, D] (and optionally d_embd_out [M, D]).
void tok_embd_hc_broadcast(
    const DeviceTensor& tok_embd_w,
    const int32_t*      d_tok_ids,      // [M]
    int32_t*            d_tok_history,  // optional [max_ctx], writes history[pos+m] = d_tok_ids[m]
    const int32_t*      d_pos_start,    // [1] device pos_start
    float*              d_res_hc,       // [M, hc, D]
    float*              d_embd_out,     // optional [M, D]
    int M, int hc, int D, int vocab_size,
    cudaStream_t stream,
    const int32_t*      d_M_actual = nullptr);

// Single-row GPU dequant of a quantized embedding table row into float dst[D] (for DFlash2 anchor)
void tok_embd_lookup_rows(
    const DeviceTensor& tok_embd_w,
    const int32_t*      d_tok_ids, // [M]
    float*              d_out,     // [M, D]
    int M, int D, int vocab_size,
    cudaStream_t stream);

// 100% GPU-resident Engram/PLE n-gram hash + IQ4_NL lookup (0 CPU work, ~4 us inside CUDA Graph!)
void ple_engram_lookup_gpu(
    const uint8_t*  d_ple_table,      // IQ4_NL [total_rows, 128]
    const int32_t*  d_tok_history,    // [max_ctx] already updated with [pos..pos+M-1]
    const int32_t*  d_pos_start,      // [1]
    const uint64_t* d_multipliers,    // [ngram_size]
    const uint32_t* d_head_offsets,   // [n_heads]
    const uint32_t* d_head_vocab_sz,  // [n_heads]
    float*          d_ple_out,        // [M, n_heads * head_dim]
    int M, int ngram_size, int per_gram, int n_heads, int head_dim, int eos_id,
    cudaStream_t stream,
    const int32_t*  d_M_actual = nullptr,
    uint32_t*       out_mxq    = nullptr,
    uint8_t*        out_mxs    = nullptr);

// -------------------------------------------------------------------------
// 2. Activation Quantization & 170-SM Quantized / FP Linear Projections
// -------------------------------------------------------------------------
void quantize_f32_to_q8_1(const float* x, block_q8_1* y, int M, int K, cudaStream_t stream);

void linear_forward(
    const DeviceTensor& W,
    const float*        x_f32,
    const block_q8_1*   x_q8,
    float*              y,
    int                 M,
    cudaStream_t        stream);

void linear_forward_auto(
    const DeviceTensor& W,
    const float*        x_f32,
    block_q8_1*         scratch_q8,
    float*              y,
    int                 M,
    cudaStream_t        stream);

// Tuning knobs for live RTX 5090 microbenchmarking (defaults chosen for 170 SMs)
struct KernelTuning {
    bool use_q5k_imma16      = true;  // 16-row/CTA m16n8k32 for N>=6144 (768 CTAs, 8.0-9.2 us M=1..8!)
    bool use_q5k_coop4       = false;
    bool use_q4k_imma16      = true;  // 16-row/CTA m16n8k32 for N>=6144 (384 CTAs, 7.08 us M=8!)
    bool use_q4k_coop4_small = true;  // 4-row/CTA (512 CTAs) for N<=4096 (2.75-5.46 us!)
    bool use_q6k_imma16      = false; // 8-row beats imma16 on cold GDDR7 at BOTH M=1 (10.39 vs 11.41 us) & M=5 (11.43 vs 12.40 us)!
    bool use_q8_imma16       = false; // coop16 4-row/8-row beats IMMA16 by 2-4x on Q8_0 M<=8!
    bool use_lmhead_imma     = true;  // Q6_K LMHead 32-row IMMA (7,760 CTAs, 255-268 us!)
    bool use_q8_4row_medn    = true;  // 4 rows/CTA (512 CTAs = 3.01 waves) for N<=4096 on 170 SMs
    bool use_iq_ldg_grid     = true;  // Blackwell 128KB L1 __ldg IQ codebooks (0 SMEM copy, 0 64-bit bank conflicts)
    bool use_moe_down_64row  = false; // 32 rows/CTA + pre-quantized inter_q8 + coalesced part_out wins at ALL M!
    bool use_pdl             = true;  // Blackwell sm_120 Programmatic Dependent Launch (overlaps tail waves in CUDA Graphs!)
};
KernelTuning& kernel_tuning();

// -------------------------------------------------------------------------
// 3. Normalization & Fused Hyper-Connection Ops (Eliminates 81 + 38 Kernels/Step!)
// -------------------------------------------------------------------------
void hc_init_broadcast(const float* embd, float* res_hc, int M, int hc, int D, cudaStream_t stream);

void rmsnorm_grouped(const float* x, const float* gamma, float* out,
                     int M, int hc, int D, float eps, cudaStream_t stream);

void rmsnorm_grouped_q8(const float* x, const float* gamma, float* out_f32, block_q8_1* out_q8,
                        int M, int hc, int D, float eps, cudaStream_t stream);

void hc_post_combine_rmsnorm_q8(float* res_hc, const float* block_out, const float* inject,
                                const float* gamma, float* out_f32, block_q8_1* out_q8,
                                int M, int hc, int D, float eps, cudaStream_t stream);

// Fused HC Down + Scale + SiLU (rows 0..lr-1 -> lo_f32) + Scale Inject (rows lr..lr+hc-1 -> inject_out)!
// Eliminates all 81 hc_split_scale_silu_q8 launches when paired with hc_up_from_f32!
void hc_down_silu_inject(
    const DeviceTensor& W,          // Q8_0 [lr+hc, 8192] or [lr, 8192]
    const block_q8_1*   x_q8,       // [M, 8192/32]
    float*              lo_f32,     // [M, lr]
    float*              inject_out, // optional [M, hc]
    int M, int lr, int hc, float scale,
    cudaStream_t stream);

// Fused Inline-Quantizing 170-SM HC Up: reads lo_f32 [M, 256] directly from L2, quantizes to Q8_1
// inside SMEM, and computes W [8192, 256] @ lo^T with 16 rows/CTA (512 CTAs = 3.01 waves on 170 SMs)!
void hc_up_from_f32(
    const DeviceTensor& W,          // Q6_K or Q8_0 [8192, 256]
    const float*        lo_f32,     // [M, 256]
    float*              gate_out,   // [M, 8192]
    int M,
    cudaStream_t stream);

// Fused HC Up + Pre-Gated Combine + Inline Q8_1 (DELETES all 81 hc_pre_gated_q8 launches + d_gate_hc R/W!)
void hc_up_pre_gated_q8(
    const DeviceTensor& W,          // Q6_K or Q8_0 [hc*D, 256]
    const float*        lo_f32,     // [M, 256]
    const float*        xn,         // [M, hc, D]
    float*              cur_f32,    // [M, D]
    block_q8_1*         cur_q8,     // [M, D/32]
    int M, int hc, int D,
    cudaStream_t stream);

// 1-Wave 130-CTA Cooperative Mega-HC: Fuses [Optional hc_post_combine_rmsnorm_q8] + hc_down_silu_inject + hc_up_pre_gated_q8!
// Deletes 119 kernel launches/step on >=130-SM GPUs (RTX 5090 170 SMs); falls back cleanly on smaller GPUs!
bool mega_hc_mix_q8(
    float*              res_hc,         // [M, 4, 2048]
    const float*        prev_block_out, // optional [M, 2048] (when non-null, runs Phase 0 post_combine+rmsnorm_q8!)
    const float*        prev_inject,    // optional [M, 4]
    const float*        gamma,          // optional [4, 2048] (when prev_block_out != nullptr)
    float*              xn,             // [M, 4, 2048]
    block_q8_1*         xn_q8,          // [M, 256]
    const DeviceTensor& W_down,         // SOA Q8_0 [260, 8192]
    float*              lo_f32,         // [M, 256]
    float*              inject_out,     // [M, 4]
    const DeviceTensor& W_up,           // Interleaved SOA Q6_K [8192, 256]
    float*              cur_f32,        // [M, 2048]
    block_q8_1*         cur_q8,         // [M, 64]
    int M, float scale, float eps,
    cudaStream_t stream);

void rmsnorm_flat(const float* x, const float* gamma, float* out,
                  int M, int N, float eps, cudaStream_t stream);

void rmsnorm_flat_q8(const float* x, const float* gamma, float* out_f32, block_q8_1* out_q8,
                     int M, int N, float eps, cudaStream_t stream);

void hc_split_scale_silu_q8(const float* lo_inject, float* lo_f32, block_q8_1* lo_q8, float* inject,
                            int M, int lr, int hc, float scale, cudaStream_t stream);

void scale_silu_inplace(float* x, int n, float scale, cudaStream_t stream);

void hc_pre_gated_q8(const float* xn, const float* gate, float* mixed_f32, block_q8_1* mixed_q8,
                     int M, int hc, int D, cudaStream_t stream);

void hc_post_combine(float* res_hc, const float* block_out, const float* inject,
                     int M, int hc, int D, cudaStream_t stream);

// -------------------------------------------------------------------------
// 4. PLE / Engram Layer 1 Ops
// -------------------------------------------------------------------------
void ple_gate_value(const float* key, const float* query, const float* value, float* gated,
                    int M, int hc, int D, cudaStream_t stream);

void ple_dilated_conv_silu_add(
    const float*   normed,
    const float*   gated,
    const half*    conv_w_f16,
    float*         conv_state,
    float*         hidden,
    int M, int C, int K, int dil, cudaStream_t stream,
    const float*   conv_state_in = nullptr,
    const int32_t* d_M_actual    = nullptr);

// -------------------------------------------------------------------------
// 5. Gated DeltaNet Ops (Fused Conv1d+Prep+Trace & Fused Multi-Layer Replay!)
// -------------------------------------------------------------------------
// Collapses conv1d_silu + prep_qk_bg + 6 trace D2D copies into ONE single kernel!
// Writes Q [M, 2048], K [M, 2048], V [M, 4096], beta [M, 32], gate [M, 32] and optional replay traces!
void gdn_conv1d_prep_qk_bg(
    const float* qkvz,          // [M, 12288]
    const float* ba,            // [M, 64]
    const float* conv_w,        // [8192, 4]
    const float* ssm_dt,        // [32]
    const float* ssm_a,         // [32]
    float*       conv_state,    // [3, 8192] updated in-place
    float*       q_norm,        // [M, 2048]
    float*       k_norm,        // [M, 2048]
    float*       v_out,         // [M, 4096]
    float*       beta_out,      // [M, 32]
    float*       gate_out,      // [M, 32]
    // Optional replay trace destinations (all nullptr when save_trace=false)
    float*       trace_qkv_pre, // [MAX_BATCH, 8192]
    float*       trace_q,       // [MAX_BATCH, 2048]
    float*       trace_k,       // [MAX_BATCH, 2048]
    float*       trace_v,       // [MAX_BATCH, 4096]
    float*       trace_g,       // [MAX_BATCH, 32]
    float*       trace_b,       // [MAX_BATCH, 32]
    int M, float eps, cudaStream_t stream,
    const float* conv_state_in = nullptr); // optional separate read buffer for zero-copy double-buffered speculation!

// Register-tiled Gated DeltaNet state update & output (reads contiguous V [M, 4096])
void gdn_recurrent_step_v(
    const float* q_norm,      // [M, 16, 128]
    const float* k_norm,      // [M, 16, 128]
    const float* v_in,        // [M, 32, 128] (contiguous 4096!)
    const float* gate_log,    // [M, 32]
    const float* beta,        // [M, 32]
    float*       state,       // [32, 128, 128] updated in-place (or written from state_in!)
    float*       attn_out,    // [M, 32, 128]
    int M, cudaStream_t stream,
    const float* state_in = nullptr); // optional separate read buffer (deletes 62.9 MB snapshot memcpy!)

// Fused Multi-Layer Restore + Accepted-Token Replay for ALL 30 Gated DeltaNet layers in 2 launches!
// Reads directly from snapshot -> replays n_accept tokens in registers -> writes final state ONCE (3x less traffic!).
void gdn_restore_replay_all_layers(
    const float* d_state_snap,       // [n_recr, 32, 128, 128] (or nullptr when using FP16 state)
    float*       d_state,            // [n_recr, 32, 128, 128] (or nullptr when using FP16 state)
    const float* d_conv_state_snap,  // [n_recr, 3, 8192]
    float*       d_conv_state,       // [n_recr, 3, 8192]
    const float* d_trace_qkv_pre,    // [n_recr, max_batch, 8192]
    const float* d_trace_q,          // [n_recr, max_batch, 2048]
    const float* d_trace_k,          // [n_recr, max_batch, 2048]
    const float* d_trace_v,          // [n_recr, max_batch, 4096]
    const float* d_trace_g,          // [n_recr, max_batch, 32]
    const float* d_trace_b,          // [n_recr, max_batch, 32]
    int n_recr, int max_batch, int n_accept,
    cudaStream_t stream,
    const half*  d_state_snap_f16 = nullptr,
    half*        d_state_f16      = nullptr);

// Fused Mega-GDN: Collapses gdn_conv1d_prep_qk_bg + gdn_recurrent_v + gdn_norm_gated_q8 into 1 kernel!
// Supports FP32 or canonicalized FP16 recurrent state, inline MXFP8 epilogue, M=1..64+, and device d_M_actual!
void gdn_mega_step_q8(
    const float* qkvz,          // [M, 12288]
    const float* ba,            // [M, 64]
    const float* conv_w,        // [8192, 4]
    const float* ssm_dt,        // [32]
    const float* ssm_a,         // [32]
    const float* ssm_norm,      // [128]
    float*       conv_state,    // [3, 8192]
    const float* conv_state_in, // optional double-buffer read
    float*       ssm_state,     // [32, 128, 128] (or nullptr if FP16 state)
    const float* ssm_state_in,  // optional double-buffer read
    float*       out_f32,       // optional [M, 4096]
    block_q8_1*  out_q8,        // optional [M, 128]
    float*       trace_qkv_pre, // optional replay traces
    float*       trace_q,
    float*       trace_k,
    float*       trace_v,
    float*       trace_g,
    float*       trace_b,
    int M, float eps, cudaStream_t stream,
    half*          ssm_state_f16    = nullptr,
    const half*    ssm_state_in_f16 = nullptr,
    uint32_t*      out_mxq          = nullptr,
    uint8_t*       out_mxs          = nullptr,
    const int32_t* d_M_actual       = nullptr);

void gdn_norm_gated_q8(
    const float* attn_out,
    const float* ssm_norm,
    const float* qkvz,
    int          stride_qkvz,
    float*       out_f32,
    block_q8_1*  out_q8,
    int M, float eps, cudaStream_t stream);

// -------------------------------------------------------------------------
// 6. Full / QSA Attention Ops (10 full layers)
// -------------------------------------------------------------------------
void attn_q_split_norm_rope(
    const float* q_full,
    const float* q_norm_w,
    float*       q_out,
    float*       gate_out,
    int M, int pos_start, int n_heads, int head_dim, int rope_dims,
    float freq_base, float eps, cudaStream_t stream,
    const int32_t* d_pos_start = nullptr);

void attn_kv_norm_rope_store_i8(
    const float* k_in,
    const float* v_in,
    const float* k_norm_w,
    int8_t*      k_cache_i8,
    half*        k_scale,
    int8_t*      v_cache_i8,
    half*        v_scale,
    int M, int pos_start, int n_kv_heads, int head_dim, int rope_dims,
    float freq_base, float eps, cudaStream_t stream,
    const int32_t* d_pos_start = nullptr);

// Fused Full-Attention Q Split+Norm+RoPE + KV Norm+RoPE+INT8 Store + Optional QSA Indexer Store+Pool (1 launch!)
void attn_qkv_idx_prep(
    const float*   q_full,
    const float*   q_norm_w,
    float*         q_out,
    float*         gate_out,
    const float*   k_in,
    const float*   v_in,
    int            kv_stride,
    const float*   k_norm_w,
    int8_t*        k_cache_i8,
    half*          k_scale,
    int8_t*        v_cache_i8,
    half*          v_scale,
    const float*   k_idx_raw,
    int            k_idx_stride,
    const float*   idx_k_norm_w,
    half*          k_raw_cache,
    half*          k_pool_cache,
    int M, int pos_start, int n_heads, int n_kv_heads, int head_dim,
    int idx_dim, int kpool, int rope_dims, float freq_base, float eps,
    cudaStream_t stream,
    const int32_t* d_pos_start = nullptr,
    const int32_t* d_M_actual  = nullptr);

void attn_gqa_gated_i8(
    const float*   q,
    const int8_t*  k_cache_i8,
    const half*    k_scale,
    const int8_t*  v_cache_i8,
    const half*    v_scale,
    const float*   gate,
    const int32_t* sel_blocks,
    int            n_top_blocks,
    int            kpool,
    float*         out,
    int M, int pos_start, int n_heads, int n_kv_heads, int head_dim,
    cudaStream_t stream,
    const int32_t* d_pos_start = nullptr,
    block_q8_1*    out_q8      = nullptr,
    uint32_t*      out_mxq     = nullptr,
    uint8_t*       out_mxs     = nullptr,
    const int32_t* d_M_actual  = nullptr);

void qsa_indexer_update_and_select(
    const float* q_idx_raw,
    const float* k_idx_raw,
    const float* q_norm_w,
    const float* k_norm_w,
    half*        k_raw_cache,
    half*        k_pool_cache,
    int32_t*     sel_blocks,
    int M, int pos_start, int n_idx_heads, int idx_dim, int kpool, int top_k_blocks,
    int rope_dims, float freq_base, float eps, cudaStream_t stream,
    const int32_t* d_pos_start = nullptr,
    float*       d_scores_tmp = nullptr,
    int          scores_stride = 0,
    int          q_idx_stride = 0,
    int          k_idx_stride = 0,
    bool         skip_store_pool = false,
    const int32_t* d_M_actual = nullptr);

// -------------------------------------------------------------------------
// 7. Pure-VRAM 170-SM MoE & Fused Shared Expert Ops
// -------------------------------------------------------------------------
// Fused Router Softmax + Top-8 + Contiguous Pure-VRAM ExpertGroupTask Builder (1 launch!)
void moe_router_topk_and_build_groups(
    const float*              logits,      // [M, 256]
    const LayerRoutedExperts& exps,
    ExpertGroupTask*          d_groups_out,// [M * 8]
    int32_t*                  d_n_groups,  // [1]
    int M, int n_experts, int K,
    cudaStream_t stream);

// Fused F32 Router GEMM (256x2048) + L2-Coherent Last-CTA Softmax + Top-8 + Parallel Group Builder!
// Collapses router linear_forward + moe_router_topk_and_build_groups into 1 single kernel (deletes 40 launches/step!)
void moe_router_f32_topk_build_groups(
    const DeviceTensor&       W_router,    // F32 [256, 2048]
    const float*              x_f32,       // [M, 2048]
    float*                    logits_buf,  // [M, 256] scratch
    const LayerRoutedExperts& exps,
    ExpertGroupTask*          d_groups_out,// [M * 8]
    int32_t*                  d_n_groups,  // [1]
    int M, int n_experts, int K,
    cudaStream_t stream,
    const float*              W_shexp_scalar = nullptr, // optional F32 [2048] fused into CTA 256!
    float*                    sh_scalar_out  = nullptr); // optional [M]

// 170-SM Phase 1: 8 rows/CTA (512 CTAs at M=1 = 3.01 waves!) -> L2-resident inter_f32 [total_pairs, 512]
void moe_gate_up_silu_f32(
    const ExpertGroupTask* d_groups,
    int                    max_groups,
    const int32_t*         d_n_groups,
    const block_q8_1*      x_q8,       // [M, K/32]
    float*                 inter_f32,  // [total_pairs, inter] (16-128 KB, 100% L2-resident!)
    int                    K,          // 2048
    int                    inter,      // 512
    cudaStream_t           stream,
    GGMLType               known_gate_type,
    GGMLType               known_up_type,
    bool                   is_soa = false);

// Fused 32-row/CTA Mixed-Pair SOA MoE GateUp + SiLU + Inline Q8_1 / MXFP8 / NVFP4 Epilogue!
// Deletes all 40 standalone quantize_moe_inter launches + supports all Unsloth v3.5 mixed <GT, UT> pairs!
void moe_gate_up_silu_q8_soa(
    const ExpertGroupTask* d_groups,
    int                    max_groups,
    const int32_t*         d_n_groups,
    const block_q8_1*      x_q8,       // [M, K/32]
    block_q8_1*            inter_q8,   // [total_pairs, inter/32]
    int                    K,          // 2048
    int                    inter,      // 512
    cudaStream_t           stream,
    GGMLType               known_gate_type,
    GGMLType               known_up_type = GGML_TYPE_F32);

void moe_gate_up_silu_mxfp8_soa(
    const ExpertGroupTask* d_groups,
    int                    max_groups,
    const int32_t*         d_n_groups,
    const block_q8_1*      x_q8,
    uint32_t*              inter_mxq,
    uint8_t*               inter_mxsf,
    int                    K,
    int                    inter,
    cudaStream_t           stream,
    GGMLType               known_gate_type,
    GGMLType               known_up_type);

void moe_gate_up_silu_nvfp4_soa(
    const ExpertGroupTask* d_groups,
    int                    max_groups,
    const int32_t*         d_n_groups,
    const block_q8_1*      x_q8,
    uint32_t*              inter_nvq,
    uint8_t*               inter_nvsf,
    float*                 inter_nvs,
    int                    K,
    int                    inter,
    cudaStream_t           stream,
    GGMLType               known_gate_type,
    GGMLType               known_up_type);

// 170-SM Phase 2: 32 rows/CTA (512 CTAs at M=1 = 3.01 waves!), inline SMEM Q8_1 quant of inter_f32 -> atomic-free part_out!
void moe_down_part_from_f32(
    const ExpertGroupTask* d_groups,
    int                    max_groups,
    const int32_t*         d_n_groups,
    const float*           inter_f32,  // [total_pairs, inter]
    float*                 part_out,   // [M * 8 * D]
    int                    inter,      // 512
    int                    D,          // 2048
    int                    K_experts,  // 8
    cudaStream_t           stream,
    GGMLType               known_down_type);

// Quantize MoE GateUp inter_f32 ONCE into L2-resident inter_q8 + Coalesced-Write Pre-Quantized MoE Down!
void quantize_moe_inter_f32_to_q8_1(
    const ExpertGroupTask* d_groups,
    int                    max_groups,
    const int32_t*         d_n_groups,
    const float*           inter_f32,  // [M*8, 512]
    block_q8_1*            inter_q8,   // [M*8, 16]
    int                    M_pairs_max,
    int                    inter,      // 512
    cudaStream_t           stream);

void moe_down_part_from_q8(
    const ExpertGroupTask* d_groups,
    int                    max_groups,
    const int32_t*         d_n_groups,
    const block_q8_1*      inter_q8,   // [M*8, 16]
    float*                 part_out,   // [M * 8 * D]
    int                    inter,      // 512
    int                    D,          // 2048
    int                    K_experts,  // 8
    cudaStream_t           stream,
    GGMLType               known_down_type,
    bool                   is_soa = false);

// Fused Shared Expert Gate+Up+SiLU+Q8_1 for Q8_0 (legacy 16-CTA version)
void shexp_gate_up_silu_q8_q8_0(
    const DeviceTensor& W_gate, // Q8_0 [512, 2048]
    const DeviceTensor& W_up,   // Q8_0 [512, 2048]
    const block_q8_1*   x_q8,   // [M, 64]
    block_q8_1*         out_q8, // [M, 16]
    int M,
    cudaStream_t stream);

// 170-SM 256-CTA Shared Expert Pair (256 CTAs vs 16 CTAs -> 3-4.5x faster, 100% L2-resident!)
void shexp_gate_up_silu_f32_q8_0(
    const DeviceTensor& W_gate,  // Q8_0 [512, 2048]
    const DeviceTensor& W_up,    // Q8_0 [512, 2048]
    const block_q8_1*   x_q8,    // [M, 64]
    float*              out_f32, // [M, 512]
    int M,
    cudaStream_t stream);

void shexp_down_from_f32_q8_0(
    const DeviceTensor& W_down,    // Q8_0 [2048, 512]
    const float*        inter_f32, // [M, 512]
    float*              out,       // [M, 2048]
    int M,
    cudaStream_t stream);

void silu_mul_q8(const float* gate, const float* up, block_q8_1* out_q8, int n, cudaStream_t stream);

// Deterministic Blackwell LDG.256/STG.256 MoE + Shared Expert Reduction
void moe_reduce_shexp(
    const float* part_out,
    const float* sh_out,
    const float* sh_scalar,
    float*       out,
    int M, int D, int K_experts,
    cudaStream_t stream);

// Fused MoE Reduce + Next Layer HC Post-Combine + Grouped RMSNorm + Inline Q8_1!
// Eliminates 38 serial kernels + 38 d_block_out round-trips per step!
void moe_reduce_shexp_hc_rmsnorm_q8(
    const float* part_out,   // [M, 8, D]
    const float* sh_out,     // [M, D]
    const float* sh_scalar,  // [M]
    float*       res_hc,     // [M, hc, D] updated in-place
    const float* inject,     // [M, hc]
    const float* gamma,      // [hc, D]
    float*       out_f32,    // [M, hc, D]
    block_q8_1*  out_q8,     // [M, hc * D/32]
    int M, int hc, int D, int K_experts, float eps,
    cudaStream_t stream);

// 2-stage 64-CTA float4 Greedy Argmax (also supports optional writeback to d_tok_in_out[0] for zero-copy M=1 loop)
void argmax_f32(const float* logits, int32_t* out_ids, int M, int V, cudaStream_t stream);

// Fused SOA Q6_K LMHead + Argmax (510 CTAs = 3.00 waves on 170 SMs, ZERO d_logits_ GDDR7 write -> 1,576 GB/s!)
void lmhead_q6k_soa_argmax(const DeviceTensor& W, const block_q8_1* x_q8,
                           int32_t* out_ids, int M, cudaStream_t stream);

// Fused SOA Q6_K LMHead + Top-16 for DFlash2 (510 CTAs, ZERO d_logits_ GDDR7 write!)
void lmhead_q6k_soa_topk16(const DeviceTensor& W, const block_q8_1* x_q8,
                           float* part_vals, int32_t* part_ids,
                           float* out_vals, int32_t* out_ids,
                           int M, int top_k, cudaStream_t stream);

// Split-K Q4_K IMMA16 for wide-K DFlash2 projections (w_down 2048x6144 sk=4, fc_w 2048x10240 sk=5!)
void q4k_imma16_splitk(const DeviceTensor& W, const block_q8_1* x_q8,
                       float* y_part, int M, int split_k, cudaStream_t stream);

} // namespace q4k
