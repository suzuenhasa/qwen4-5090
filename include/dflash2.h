#pragma once
#include "gguf.h"
#include "kernels.cuh"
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
              int target_vocab_size);

    void reset();

    int target_tap_index(int il) const;

    void capture_feature(const float* d_cur, float* d_feats_out, int M, int tap_idx, cudaStream_t stream) const;

    // Graphed KV injection into sliding-window cache (1 cudaGraphLaunch instead of 17 eager calls!)
    void inject(const float* d_target_feats, int pos_start, int n_tokens,
                cudaStream_t stream, cudaStream_t aux_stream = nullptr);

    // 100% GPU propose + GPU Candidate Selector Walk!
    // Writes verify_toks[0..cur_k] directly into d_verify_toks_out on GPU AND downloads tiny 36-byte
    // [cur_k, anchor, draft_0..draft_6] to host so host launches exact forward_trunk graph M=cur_k+1!
    void propose(int32_t anchor_token,
                 int pos,
                 int n_draft,
                 float min_cum_conf,
                 const DeviceTensor& target_output_w,
                 const DeviceTensor& target_tok_embd_gpu,
                 float* d_shared_logits,
                 int32_t* d_verify_toks_out, // [8] on GPU: [anchor, d0..d_{cur_k-1}]
                 std::vector<int32_t>& out_draft_tokens,
                 cudaStream_t stream,
                 cudaStream_t aux_stream = nullptr);

    const DFlash2Config& config() const { return cfg_; }
    size_t vram_bytes() const { return vram_bytes_; }
    int n_taps() const { return (int)cfg_.target_layers.size(); }

private:
    GGUFFile gguf_;
    DFlash2Config cfg_;
    std::vector<DFlash2LayerWeights> layers_;
    DeviceTensor fc_w_;
    DeviceTensor enc_norm_;
    DeviceTensor out_norm_;
    DeviceTensor sel_hidden_w_;
    DeviceTensor sel_pred_w_; // GPU-resident Q4_K [248320, 256] (35.8 MiB)
    DeviceTensor sel_succ_w_; // GPU-resident Q4_K [248320, 256] (35.8 MiB)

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

    static constexpr int TOPK_BLOCKS = 512;
    float*   d_tk_part_vals_ = nullptr;
    int32_t* d_tk_part_ids_  = nullptr;
    float*   d_tk_vals_      = nullptr;
    int32_t* d_tk_ids_       = nullptr;

    // GPU parameters & outputs for 100% graphed propose + inject
    static constexpr int INJECT_RING = 1024;
    int      inject_slot_    = 0;
    float*   d_mask_embd_    = nullptr; // [D]
    int32_t* d_df_params_    = nullptr; // [4] = {pos, valid_ctx_len, anchor_token, inject_pos}
    float*   d_min_conf_     = nullptr; // [1]
    int32_t* d_draft_out_    = nullptr; // [9] = {cur_k, anchor, d0..d6}
    int32_t* h_df_params_pin_= nullptr; // [4 + INJECT_RING]
    float*   h_min_conf_pin_ = nullptr; // [1]
    int32_t* h_draft_out_pin_= nullptr; // [9]

    // Events for parallel fork/join inside CUDA Graph capture
    cudaEvent_t ev_fork_  = nullptr;
    cudaEvent_t ev_join_  = nullptr;

    // Static CUDA Graphs
    cudaGraphExec_t propose_graph_exec_  = nullptr;
    int             graph_n_draft_       = -1;
    float*          graph_logits_ptr_    = nullptr;
    const void*     graph_out_w_ptr_     = nullptr;
    const int32_t*  graph_vtoks_ptr_     = nullptr;
    std::unordered_map<uint64_t, cudaGraphExec_t> inject_graphs_;

    std::vector<void*> gpu_allocs_;
    size_t vram_bytes_ = 0;

    DeviceTensor upload_tensor(const std::string& name);
};
