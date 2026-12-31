#pragma once
#include "gguf.h"
#include "kernels.cuh"
#include "nvfp4_kernels.cuh"
#include "mx_kernels.cuh"
#include "casd.h"
#include <vector>
#include <string>
#include <cstdint>
#include <unordered_map>
#include <cuda_fp16.h>

struct DFlash2Config {
    int   n_layers         = 5;
    int   hidden_size      = 2048;
    int   ff_size          = 6144;
    int   n_heads          = 16;
    int   n_kv_heads       = 2;
    int   head_dim         = 128;
    int   rope_dims        = 128;
    float rope_theta       = 10000000.0f;
    float rms_eps          = 1e-6f;
    int   block_size       = 8;     // 1 anchor + 7 draft proposals
    int   conv_kernel_size = 2;     // 2-tap grouped dynamic conv
    int   conv_group_size  = 16;    // 128 groups for hidden=2048
    int   selector_rank    = 256;
    int   selector_top_k   = 16;
    int   sliding_window   = 2048;
    bool  causal           = true;
    int   mask_token_id    = 248077;
    int   vocab_size       = 248320;
    float logit_softcap    = 0.0f;
    std::vector<int> target_layers; // e.g. {20, 24, 28, 32, 36}
};

struct DFlash2LayerWeights {
    DeviceTensor attn_norm;
    DeviceTensor ffn_norm;
    DeviceTensor attn_q_norm;
    DeviceTensor attn_k_norm;
    DeviceTensor wq;
    DeviceTensor wk;
    DeviceTensor wv;
    DeviceTensor wqkv; // zero-extra-VRAM concatenated [wq; wk; wv] for single-launch propose!
    DeviceTensor wo;
    DeviceTensor w_gate;
    DeviceTensor w_up;
    DeviceTensor w_down;
    DeviceTensor attn_conv_base;
    DeviceTensor attn_conv_proj;
    DeviceTensor ffn_conv_base;
    DeviceTensor ffn_conv_proj;

    // Optional Blackwell sm_120a W4A8 / Lossless 8-bit W8A8 Tensor-Core weights for DFlash2 (0% Trunk parity impact!)
    MXW4Tensor mx_wqkv;
    MXW8Tensor mx8_wqkv;
    MXW8Tensor mx_wkv;            // [512, 2048] combined [wk; wv] for single-launch W8A8 inject!
    MXW4Tensor mx_wo;
    MXW8Tensor mx8_wo;
    MXW4Tensor mx_ffn_gu;
    MXW8Tensor mx8_ffn_gu;
    MXW4Tensor mx_w_down;
    MXW8Tensor mx8_w_down;
    MXW8Tensor mx_attn_conv_proj; // [512, 2048] W8A8 Split-K=8
    MXW8Tensor mx_ffn_conv_proj;  // [512, 2048] W8A8 Split-K=8
};

// Pure-VRAM RTX 5090 DFlash2 Drafter:
//   - Selector codebooks (71.6 MiB Q4_K) live 100% in GDDR7 VRAM!
//   - Anchor token embedding lookup, 5-layer parallel DAG (wq||wk||wv, gate||up, LMHead||sel_hid),
//     vectorized float4 Top-16, and 1-CTA GPU Candidate Selector Walk ALL execute in ONE CUDA Graph!
//   - inject() is captured into static per-M CUDA Graphs (1..8) with parallel wk||wv!
class DFlash2Drafter {
public:
    DFlash2Drafter() = default;
    ~DFlash2Drafter();

    bool load(const std::string& gguf_path,
              const DeviceTensor& target_tok_embd_gpu,
              int target_vocab_size,
              bool use_w4a8 = false,
              bool use_w8a8 = false);

    void reset();

    int target_tap_index(int il) const;

    void capture_feature(const float* d_cur, float* d_feats_out, int M, int tap_idx, cudaStream_t stream) const;

    // Graphed KV injection into sliding-window cache (1 cudaGraphLaunch instead of 17 eager calls!)
    void inject(const float* d_target_feats, int pos_start, int n_tokens,
                cudaStream_t stream, cudaStream_t aux_stream = nullptr);

    // Zero-sync 100% GPU propose + GPU Candidate Selector Walk + optional CASD-5090 Renewal-Reward horizon!
    // Populates d_verify_toks_out[0..cur_k] and *d_M_actual_out = cur_k + 1 directly on GPU AND queues a
    // 40-byte async D2H copy to h_draft_out_pin_ WITHOUT synchronizing the stream!
    void propose_async(int32_t anchor_token,
                       int pos,
                       int n_draft,
                       float min_cum_conf,
                       const DeviceTensor& target_output_w,
                       const DeviceTensor& target_tok_embd_gpu,
                       float* d_shared_logits,
                       int32_t* d_verify_toks_out,
                       int32_t* d_M_actual_out,
                       cudaStream_t stream,
                       cudaStream_t aux_stream = nullptr,
                       const NVFP4Tensor* nvfp4_output_w = nullptr,
                       const NVFP4Act* nvfp4_act = nullptr,
                       const MXW4Tensor* mx_output_w = nullptr,
                       const MXFP8Act* mx_act = nullptr,
                       int valid_ctx_override = -1,
                       bool write_prov_kv = false,
                       const CASDDeviceParams* d_casd_params = nullptr,
                       const int32_t* d_casd_recent_tags = nullptr);

    // Read h_draft_out_pin_ after the downstream verify stream has synchronized.
    int read_last_propose(int max_n_draft,
                          std::vector<int32_t>& out_draft_tokens,
                          float* out_cum_conf = nullptr) const;

    // Synchronous convenience wrapper (propose_async + cudaStreamSynchronize + read_last_propose).
    void propose(int32_t anchor_token,
                 int pos,
                 int n_draft,
                 float min_cum_conf,
                 const DeviceTensor& target_output_w,
                 const DeviceTensor& target_tok_embd_gpu,
                 float* d_shared_logits,
                 int32_t* d_verify_toks_out, // optional [8] on GPU: [anchor, d0..d_{cur_k-1}]
                 std::vector<int32_t>& out_draft_tokens,
                 cudaStream_t stream,
                 cudaStream_t aux_stream = nullptr,
                 const NVFP4Tensor* nvfp4_output_w = nullptr,
                 const NVFP4Act* nvfp4_act = nullptr,
                 const MXW4Tensor* mx_output_w = nullptr,
                 const MXFP8Act* mx_act = nullptr,
                 float* out_cum_conf = nullptr,
                 int valid_ctx_override = -1,
                 bool write_prov_kv = false,
                 const CASDDeviceParams* d_casd_params = nullptr,
                 const int32_t* d_casd_recent_tags = nullptr,
                 int32_t* d_M_actual_out = nullptr);

    // Emit inject ops directly onto `stream` (for overlapping inside Trunk CUDA Graph right after last tap layer!)
    void emit_inject_ops(const float* d_target_feats, const int32_t* d_pos_ptr,
                         int n_tokens, cudaStream_t stream, cudaStream_t aux_stream = nullptr);

    void set_valid_ctx_len(int n) { valid_ctx_len_ = n; }
    int  last_tap_layer() const { return cfg_.target_layers.empty() ? -1 : cfg_.target_layers.back(); }

    const DFlash2Config& config() const { return cfg_; }
    size_t vram_bytes() const { return vram_bytes_; }
    int n_taps() const { return (int)cfg_.target_layers.size(); }

private:
    GGUFFile gguf_;
    DFlash2Config cfg_;
    std::vector<DFlash2LayerWeights> layers_;
    DeviceTensor fc_w_;
    MXW4Tensor   mx_fc_w_;         // [2048, 10240] Split-K=5 W4A8 inject encoder!
    DeviceTensor enc_norm_;
    DeviceTensor out_norm_;
    DeviceTensor sel_hidden_w_;
    MXW8Tensor   mx_sel_hidden_w_; // [256, 2048] Split-K=8 W8A8 selector hidden projection!
    DeviceTensor sel_pred_w_;      // GPU-resident Q4_K fallback [248320, 256]
    DeviceTensor sel_succ_w_;      // GPU-resident Q4_K fallback [248320, 256]
    uint8_t*     d_sel_pred_fp8_ = nullptr; // Fast coalesced FP8 E4M3 [248320, 256]
    half*        d_sel_pred_sc_  = nullptr; // Per-row FP16 scale [248320]
    uint8_t*     d_sel_succ_fp8_ = nullptr; // Fast coalesced FP8 E4M3 [248320, 256] (1x LDG.128/thread!)
    half*        d_sel_succ_sc_  = nullptr; // Per-row FP16 scale [248320]

    // Sliding-window FP16 KV cache on GPU (~10 MiB)
    half* d_k_cache_ = nullptr;
    half* d_v_cache_ = nullptr;
    int   valid_ctx_len_ = 0;

    static constexpr int MAX_ROWS = 8;
    float*      d_x_         = nullptr;
    float*      d_h_         = nullptr;
    float*      d_hconv_     = nullptr;
    float*      d_y_         = nullptr;
    float*      d_y_part_    = nullptr; // [5, MAX_ROWS, D] for Split-K Q4_K w_down / fc_w!
    float*      d_coef_      = nullptr;
    float*      d_qkv_       = nullptr; // [MAX_ROWS, q_dim + 2*kv_dim] fused wqkv output!
    float*      d_q_         = nullptr;
    float*      d_k_         = nullptr;
    float*      d_v_         = nullptr;
    float*      d_attn_out_  = nullptr;
    float*      d_gate_      = nullptr;
    float*      d_up_        = nullptr;
    float*      d_sel_hid_   = nullptr;
    block_q8_1* d_q8_        = nullptr;
    bool        use_w4a8_    = false;
    bool        use_w8a8_    = false;
    MXFP8Act    d_mx_2k_;
    MXFP8Act    d_mx_6k_;
    MXFP8Act    d_mx_10k_;
    float*      d_w8_part_   = nullptr; // [8, 16, 512] Split-K=8 scratch for W8A8 conv_proj / wkv / sel_hidden!

    static constexpr int TOPK_BLOCKS = 512;
    float*   d_tk_part_vals_ = nullptr;
    int32_t* d_tk_part_ids_  = nullptr;
    float*   d_tk_vals_      = nullptr;
    int32_t* d_tk_ids_       = nullptr;

    // GPU parameters & outputs for 100% graphed propose + inject
    static constexpr int INJECT_RING  = 1024;
    static constexpr int PROPOSE_RING = 16;
    int      inject_slot_    = 0;
    int      propose_slot_   = 0;
    float*   d_mask_embd_    = nullptr; // [D]
    int32_t* d_df_params_    = nullptr; // [5] = {pos, valid_ctx_len, anchor_token, write_prov_kv, inject_pos}
    float*   d_min_conf_     = nullptr; // [1]
    int32_t* d_draft_out_    = nullptr; // [10] = {cur_k, anchor, d0..d6, acc_cum_conf_bits}
    int32_t* h_df_params_pin_= nullptr; // [4 * PROPOSE_RING + INJECT_RING]
    float*   h_min_conf_pin_ = nullptr; // [PROPOSE_RING]
    int32_t* h_draft_out_pin_= nullptr; // [10]

    // Events for parallel fork/join inside CUDA Graph capture
    cudaEvent_t ev_fork_  = nullptr;
    cudaEvent_t ev_join_  = nullptr;

    // Static CUDA Graphs (multi-entry propose map supports zero-thrash Block 1 + Block 2 chaining!)
    std::unordered_map<uint64_t, cudaGraphExec_t> propose_graphs_;
    std::unordered_map<uint64_t, cudaGraphExec_t> inject_graphs_;

    std::vector<void*> gpu_allocs_;
    size_t vram_bytes_ = 0;

    DeviceTensor upload_tensor(const std::string& name);
};
