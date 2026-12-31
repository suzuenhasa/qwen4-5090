#pragma once
#include "gguf.h"
#include "tokenizer.h"
#include "kernels.cuh"
#include "nvfp4_kernels.cuh"
#include "mx_kernels.cuh"
#include "dflash2.h"
#include "casd.h"
#include <vector>
#include <string>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <array>

struct Qwen4Config {
    int n_layers_trunk = 40;
    int n_layers_all   = 41;
    int hidden_size    = 2048;
    int hc_count       = 4;
    int hc_dim         = 8192;
    int hc_low_rank    = 256;
    int vocab_size     = 248320;
    float rms_eps      = 1e-6f;

    // Attention (QSA / Full)
    int n_heads        = 16;
    int n_kv_heads     = 2;
    int head_dim       = 256;
    int rope_dims      = 64;
    float rope_theta   = 10000000.0f;
    int indexer_heads  = 4;
    int indexer_dim    = 128;
    int indexer_budget = 2048;
    int indexer_kpool  = 4;

    // DeltaNet (Linear Attention)
    int ssm_conv_k     = 4;
    int ssm_state_size = 128;
    int ssm_n_k_heads  = 16;
    int ssm_n_v_heads  = 32;
    int ssm_inner_size = 4096;

    // MoE
    int n_experts      = 256;
    int n_experts_used = 8;
    int moe_inter      = 512;
    int shexp_inter    = 512;

    // PLE / Engram
    int ple_layer           = 1;
    int ple_ngram_size      = 3;
    int ple_heads_per_ngram = 8;
    int ple_n_heads         = 16;
    int ple_head_dim        = 128;
    int ple_conv_k          = 4;
    int ple_eos_id          = 248044;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint32_t> ple_head_offsets;
    std::vector<uint32_t> ple_head_vocab_sizes;

    std::vector<bool> is_recurrent;
    bool has_engram     = false;
    bool engram_in_vram = false;
};

struct NVFP4Options {
    bool enable        = false; // Master switch: Blackwell sm_120a native NVFP4 Tensor Cores!
    bool quant_moe_gu  = true;  // Convert MoE Gate+Up to NVFP4/NV2 (false = keep 2-bit IQ2_XS Gate+Up!)
    bool quant_moe_dn  = true;  // Convert MoE Down to NVFP4/NV2 (2x faster than IQ2_S/IQ4_XS!)
    bool use_nv2_moe   = false; // Force 2-bit pre-swizzled NV2 Tensor-Core MoE (0.94 MiB/exp, 50% less GDDR7!)
    bool use_nv3_moe   = false; // Force 3-bit pre-swizzled NV3 Tensor-Core MoE (1.31 MiB/exp, +-{0.5,1.5,3,6}!)
    bool auto_nv_moe   = false; // Per-tensor auto NV3 (<=3.5-bpw IQ1/IQ2/IQ3 GGUF) + NVFP4 (>=4-bpw GGUF)!
    bool quant_dense   = false; // Optional: convert qkvz/ssm_out/wq/wk/wv/wo/shexp (exact SOA is faster on 5090!)
    bool quant_hc      = false; // Optional: convert 80x HC down/up (exact SOA Q8_0/Q6_K is faster & higher parity!)
    bool quant_lmhead  = true;  // Convert LMHead (Trunk + DFlash2) to NVFP4 (-150 us/step!)
    bool dflash_nv_lm  = false; // Exact GGUF Trunk + NVFP4 LMHead ONLY inside DFlash2 (100% exact parity!)
    bool fp16_router   = false; // qheat-gpu FP16 MoE router (auto-enabled when enable=true!)
};

struct MXOptions {
    bool enable        = false; // Master switch: Blackwell sm_120a native MX W4A8 + W8A8 Tensor Cores!
    bool quant_moe_gu  = true;  // W4A8 Routed MoE Gate+Up (false = keep exact 2-bit IQ2_XS Gate+Up!)
    bool quant_moe_dn  = true;  // W4A8 Routed MoE Down (12.68 us cold vs 20.5 us IQ2_S!)
    bool quant_dense   = true;  // W4A8 qkvz/ssm_out/wq/wo/shexp + W8A8 ssm_ba/wk/wv!
    bool quant_hc      = true;  // W8A8 81x HC Down+Up (fused RMSNorm->MXFP8, 0 standalone quantizes!)
    bool quant_router  = true;  // W8A8 40x MoE Router (4.28 us vs 11.04 us FP32!)
    bool quant_lmhead  = true;  // W4A8 LMHead (Trunk + DFlash2, 270 MB -> ~160 us!)
    bool dflash_mx_lm  = false; // Optional: W4A8 LMHead ONLY inside DFlash2 (with exact Trunk LMHead!)
    bool dflash_w4a8   = false; // Optional: Blackwell W4A8 5-layer DFlash2 drafter (-140 us/step, 0% Trunk parity impact!)
    bool dflash_w8a8   = false; // Lossless 8-bit W8A8 5-layer DFlash2 drafter (auto in --super, 0% acceptance loss!)
};

struct Qwen4LayerWeights {
    bool is_recurrent = true;
    bool is_ple       = false;

    // Hyper-Connections
    DeviceTensor hc_attn_norm;
    DeviceTensor hc_attn_down_inject;
    DeviceTensor hc_attn_down;
    DeviceTensor hc_attn_inject;
    DeviceTensor hc_attn_up;

    DeviceTensor hc_ffn_norm;
    DeviceTensor hc_ffn_down_inject;
    DeviceTensor hc_ffn_down;
    DeviceTensor hc_ffn_inject;
    DeviceTensor hc_ffn_up;

    // Linear Attention (Gated DeltaNet)
    DeviceTensor wqkv_z;
    DeviceTensor wqkv;
    DeviceTensor wqkv_gate;
    DeviceTensor ssm_conv1d;
    DeviceTensor ssm_dt;
    DeviceTensor ssm_a;
    DeviceTensor ssm_beta_alpha;
    DeviceTensor ssm_beta;
    DeviceTensor ssm_alpha;
    DeviceTensor ssm_norm;
    DeviceTensor ssm_out;

    // Full / QSA Attention
    bool         has_indexer = false;
    DeviceTensor wq;
    DeviceTensor wk;
    DeviceTensor wv;
    DeviceTensor wo;
    DeviceTensor attn_q_norm;
    DeviceTensor attn_k_norm;
    DeviceTensor index_q_proj;
    DeviceTensor index_k_proj;
    DeviceTensor index_q_norm;
    DeviceTensor index_k_norm;

    // PLE / Engram (layer 1)
    DeviceTensor ple_key;
    DeviceTensor ple_value;
    DeviceTensor ple_norm_key;
    DeviceTensor ple_norm_query;
    DeviceTensor ple_norm_conv;
    DeviceTensor ple_conv1d;

    // MoE Router, Shared Expert & Contiguous All-in-VRAM Routed Experts!
    DeviceTensor ffn_gate_inp;
    DeviceTensor ffn_gate_inp_shexp;
    DeviceTensor ffn_gate_shexp;
    DeviceTensor ffn_up_shexp;
    DeviceTensor ffn_down_shexp;
    LayerRoutedExperts routed_exps;

    // Optional Blackwell sm_120a Native NVFP4 + qheat-gpu FP16 Router weights!
    NVFP4Tensor nv_hc_attn_down;
    NVFP4Tensor nv_hc_attn_up;
    NVFP4Tensor nv_hc_ffn_down;
    NVFP4Tensor nv_hc_ffn_up;
    NVFP4Tensor nv_wqkv_z;
    NVFP4Tensor nv_ssm_ba;
    NVFP4Tensor nv_ssm_out;
    NVFP4Tensor nv_wq;
    NVFP4Tensor nv_wk;
    NVFP4Tensor nv_wv;
    NVFP4Tensor nv_wo;
    NVFP4Tensor nv_shexp_gu;
    NVFP4Tensor nv_shexp_down;
    LayerNVFP4Experts nv_exps;
    half*       d_router_f16 = nullptr;

    // Optional Blackwell sm_120a Native MX W4A8 + W8A8 weights!
    MXW8Tensor       mx_hc_attn_down;
    MXW8Tensor       mx_hc_attn_up;
    MXW8Tensor       mx_hc_ffn_down;
    MXW8Tensor       mx_hc_ffn_up;
    MXW8Tensor       mx_router;
    MXW4Tensor       mx_wqkv_z;
    MXW8Tensor       mx_ssm_ba;
    MXW4Tensor       mx_ssm_out;
    MXW4Tensor       mx_wq;
    MXW8Tensor       mx_wk;
    MXW8Tensor       mx_wv;
    MXW8Tensor       mx_wkvi;     // Combined [wk(512); wv(512); idx_k(128); idx_q(512)] (1664x2048) <1-wave W8A8!
    MXW4Tensor       mx_wo;
    MXW8Tensor       mx_ple_key;  // Layer-1 PLE key (8192x2048) Lossless 8-bit W8A8
    MXW8Tensor       mx_ple_val;  // Layer-1 PLE val (8192x2048) Lossless 8-bit W8A8
    MXW4Tensor       mx_shexp_gu;
    MXW4Tensor       mx_shexp_down;
    LayerMXW4Experts mx_exps;
};

struct GenerateOptions {
    int   max_tokens      = 128;
    float temperature     = 0.0f; // 0.0 = greedy
    float top_p           = 0.95f;
    int   top_k           = 20;
    bool  use_dflash      = true;
    int   draft_k         = 7;
    float dflash_min_conf = 0.25f; // pure-VRAM optimum (0 = fixed K)
    bool  use_casd        = false; // CASD-5090: L2-aware & MoE-fanout Renewal-Reward horizon controller
    bool  use_tail_pld    = true;  // Zero-cost neural-anchored Tail-PLD extension (M<=16, 100% exact greedy!)
    bool  use_pld         = false; // Zero-cost 4-gram Prompt Lookup Drafting (100% exact greedy!)
    int   pld_max_k       = 15;    // Max PLD draft tokens (up to 15 in --super/--mx, 7 otherwise)
    bool  chain_dflash    = false; // Adaptive 2-block chained DFlash2 (M<=15 verify in 1 pass!)
    float chain_min_conf  = 0.30f; // Trigger Block 2 when Block 1 hits K=7 with cum_conf >= threshold
    int   prefill_batch   = 0;     // 0 = auto (64 in --super/--mx, 8 otherwise)
    bool  use_engram      = true;
    bool  stream_stdout   = true;
    bool  profile         = false;
};

struct StageProfile {
    double embd_ple_ms = 0.0;
    double hc_ms       = 0.0;
    double attn_gdn_ms = 0.0;
    double moe_ms      = 0.0;
    double lm_head_ms  = 0.0;
    double dflash_ms   = 0.0;
    double replay_ms   = 0.0;
    int    n_calls     = 0;
    void reset() { *this = StageProfile{}; }
};

struct GenerateStats {
    int    prompt_tokens = 0;
    int    gen_tokens    = 0;
    double prefill_ms    = 0.0;
    double decode_ms     = 0.0;
    int    spec_steps    = 0;
    int    spec_drafted  = 0;
    int    spec_accepted = 0;
    int    pld_steps     = 0;
    int    pld_accepted  = 0;
    int    chain_steps   = 0;
    int    casd_steps    = 0;
    float  casd_T_base   = 0.0f;
    float  casd_c_group  = 0.0f;
    float  casd_gamma    = 0.0f;
    double mean_moe_grps = 0.0;
    StageProfile profile;
};

class Qwen4Model {
public:
    Qwen4Model() = default;
    ~Qwen4Model();

    bool load(const std::string& model_shard1_path,
              const std::string& engram_shard2_path = "",
              int max_ctx = 8192,
              const std::string& dflash_gguf_path = "",
              bool allow_vram_engram = true,
              bool zerocopy_host_engram = false,
              const NVFP4Options& nvfp4_opts = NVFP4Options{},
              const MXOptions& mx_opts = MXOptions{});

    void reset_state();

    std::vector<int32_t> generate(const std::vector<int32_t>& prompt_tokens,
                                  const GenerateOptions& opts,
                                  GenerateStats& stats);

    const Qwen4Config& config() const { return cfg_; }
    const Qwen4Tokenizer& tokenizer() const { return tok_; }
    bool has_dflash() const { return dflash_ != nullptr; }
    bool can_batch16() const {
        return mx_opts_.enable && mx_opts_.quant_hc && mx_opts_.quant_router &&
               mx_opts_.quant_dense && (mx_opts_.quant_lmhead || nv_opts_.quant_lmhead);
    }
    bool can_prefill64() const {
        return mx_opts_.enable && mx_opts_.quant_hc && mx_opts_.quant_router && mx_opts_.quant_dense;
    }
    bool can_zero_sync_verify() const {
        return mx_opts_.enable && mx_opts_.quant_hc && mx_opts_.quant_router &&
               mx_opts_.quant_dense && (mx_opts_.quant_lmhead || nv_opts_.quant_lmhead);
    }
    int max_ctx() const { return max_ctx_; }

private:
    GGUFFile       gguf_;
    Qwen4Config    cfg_;
    Qwen4Tokenizer tok_;
    std::unique_ptr<DFlash2Drafter> dflash_;
    CacheAwareSpecController5090    casd_;

    int max_ctx_ = 8192;
    static constexpr int MAX_BATCH         = 16; // Speculative / replay trace max batch
    static constexpr int MAX_PREFILL_BATCH = 64; // Tiled NT=4 prefill batch size!

    // Contiguous 84.4 MiB 96 MB L2-persisting arena for [40x mx_router + 40x mx_shexp_gu + 40x mx_shexp_down]
    uint8_t* d_l2_persist_slab_ = nullptr;
    size_t   l2_slab_bytes_     = 0;

    // 4 CUDA streams for parallel DAG fork/join + async DFlash2 inject inside CUDA Graph capture!
    cudaStream_t stream_main_   = nullptr;
    cudaStream_t stream_aux1_   = nullptr;
    cudaStream_t stream_aux2_   = nullptr;
    cudaStream_t stream_dflash_ = nullptr;
    cudaEvent_t  ev_fork1_      = nullptr;
    cudaEvent_t  ev_fork2_      = nullptr;
    cudaEvent_t  ev_join1_      = nullptr;
    cudaEvent_t  ev_join2_      = nullptr;
    cudaEvent_t  ev_df_tap_     = nullptr;
    cudaEvent_t  ev_df_done_    = nullptr;
    void*        h_ple_zerocopy_ = nullptr;

    // GPU-resident global weights (token_embd + output HC + LM head + optional GPU Engram!)
    DeviceTensor tok_embd_w_;
    DeviceTensor hc_head_norm_;
    DeviceTensor hc_head_down_;
    DeviceTensor hc_head_up_;
    DeviceTensor output_w_;
    NVFP4Tensor  nv_output_w_;
    NVFP4Options nv_opts_;
    NVFP4Act     nv_act_8k_;
    NVFP4Act     nv_act_4k_;
    NVFP4Act     nv_act_2k_;
    NVFP4Act     nv_sh_inter_;
    NVFP4Act     nv_act_df_;
    NVFP4MoEInter nv_moe_inter_;
    float*       d_nv_hc_part_ = nullptr; // [16, 8, 272] deterministic Split-K scratch for NVFP4 HC down!
    MXW8Tensor   mx_hc_head_down_;
    MXW8Tensor   mx_hc_head_up_;
    MXW4Tensor   mx_output_w_;
    MXOptions    mx_opts_;
    MXFP8Act     mx_act_8k_;
    MXFP8Act     mx_act_4k_;
    MXFP8Act     mx_act_2k_;
    MXFP8Act     mx_ple_act_;
    MXFP8Act     mx_sh_inter_;
    MXFP8Act     mx_act_df_;
    MXFP8MoEInter mx_moe_inter_;
    float*       d_mx_part_     = nullptr; // [4, 16, 2048] scratch for W8A8 Router/HC & W4A8 Split-K=4!
    float*       d_mx_aux_part_ = nullptr; // [8, 16, 512] dedicated Split-K=8 scratch for aux stream W8A8!
    std::vector<Qwen4LayerWeights> layers_;
    std::vector<void*> gpu_allocs_;

    // Engram: GPU-resident when VRAM permits (0 CPU work!), else host mmap fallback
    const GGUFTensorInfo* ti_ple_embd_ = nullptr;
    uint8_t*  d_ple_table_          = nullptr;
    uint64_t* d_ple_multipliers_    = nullptr;
    uint32_t* d_ple_head_offsets_   = nullptr;
    uint32_t* d_ple_head_vocab_sz_  = nullptr;
    std::vector<int32_t> tok_history_host_;
    int32_t*  d_tok_history_        = nullptr; // [max_ctx] on GPU!

    // Recurrent & KV State on GPU
    int n_recr_layers_ = 0;
    int n_full_layers_ = 0;
    std::vector<int> layer_to_recr_idx_;
    std::vector<int> layer_to_full_idx_;

    float* d_gdn_state_           = nullptr; // [n_recr, 32, 128, 128] full-precision FP32 GDN state (buffer 0)
    half*  d_gdn_state_f16_       = nullptr; // [n_recr, 32, 128, 128] canonicalized FP16 fallback (buffer 0)
    float* d_gdn_conv_state_      = nullptr; // [n_recr, 3, 8192]      (buffer 0)
    float* d_ple_conv_state_      = nullptr; // [9, 8192]              (buffer 0)

    // Speculative rollback double-buffers & traces (buffer 1 = zero-copy ping-pong snapshot!)
    float* d_gdn_state_snap_      = nullptr; // [n_recr, 32, 128, 128] full-precision FP32 GDN state (buffer 1)
    half*  d_gdn_state_snap_f16_  = nullptr; // [n_recr, 32, 128, 128] canonicalized FP16 fallback (buffer 1)
    float* d_gdn_conv_state_snap_ = nullptr; // [n_recr, 3, 8192]      (buffer 1)
    float* d_ple_conv_state_snap_ = nullptr; // [9, 8192]              (buffer 1)
    int    gdn_state_buf_         = 0;       // active GDN state buffer index (0 or 1, 0-copy ping-pong!)
    float* d_trace_q_             = nullptr; // [n_recr, MAX_BATCH, 2048]
    float* d_trace_k_             = nullptr; // [n_recr, MAX_BATCH, 2048]
    float* d_trace_v_             = nullptr; // [n_recr, MAX_BATCH, 4096]
    float* d_trace_qkv_pre_       = nullptr; // [n_recr, MAX_BATCH, 8192]
    float* d_trace_g_             = nullptr; // [n_recr, MAX_BATCH, 32]
    float* d_trace_b_             = nullptr; // [n_recr, MAX_BATCH, 32]
    float* d_trace_ple_normed_    = nullptr; // [MAX_BATCH, 8192]
    float* d_dflash_feats_        = nullptr; // [MAX_BATCH, n_taps * 2048]

    // INT8 Shared-KV Cache + QSA Indexer Cache for full/QSA layers
    int8_t*  d_k_cache_i8_  = nullptr;
    half*    d_k_scale_     = nullptr;
    int8_t*  d_v_cache_i8_  = nullptr;
    half*    d_v_scale_     = nullptr;
    half*    d_idx_k_raw_   = nullptr;
    half*    d_idx_k_pool_  = nullptr;
    int32_t* d_sel_blocks_  = nullptr;
    float*   d_idx_scores_  = nullptr;

    // GPU Scratch buffers
    int32_t*    d_tok_ids_     = nullptr; // [MAX_BATCH]
    int32_t*    d_pos_dev_     = nullptr; // [1]
    float*      d_ple_embd_    = nullptr; // [MAX_BATCH, 2048]
    float*      d_res_hc_      = nullptr; // [MAX_BATCH, 8192]
    float*      d_xn_          = nullptr; // [MAX_BATCH, 8192]
    float*      d_lo_          = nullptr; // [MAX_BATCH, 256]
    float*      d_inject_      = nullptr; // [MAX_BATCH, 4]
    float*      d_gate_hc_     = nullptr; // [MAX_BATCH, 8192]
    float*      d_cur_         = nullptr; // [MAX_BATCH, 2048]
    float*      d_block_out_   = nullptr; // [MAX_BATCH, 2048]
    float*      d_qkvz_        = nullptr; // [MAX_BATCH, 12288]
    float*      d_ba_          = nullptr; // [MAX_BATCH, 64]
    float*      d_gdn_q_       = nullptr; // [MAX_BATCH, 2048]
    float*      d_gdn_k_       = nullptr; // [MAX_BATCH, 2048]
    float*      d_gdn_v_       = nullptr; // [MAX_BATCH, 4096]
    float*      d_gdn_beta_    = nullptr; // [MAX_BATCH, 32]
    float*      d_gdn_gate_    = nullptr; // [MAX_BATCH, 32]
    float*      d_gdn_out_     = nullptr; // [MAX_BATCH, 4096]
    float*      d_gdn_normed_  = nullptr; // [MAX_BATCH, 4096]
    float*      d_attn_qfull_  = nullptr; // [MAX_BATCH, 8192]
    float*      d_attn_q_      = nullptr; // [MAX_BATCH, 4096]
    float*      d_attn_gate_   = nullptr; // [MAX_BATCH, 4096]
    float*      d_attn_k_      = nullptr; // [MAX_PREFILL_BATCH, 512]
    float*      d_attn_v_      = nullptr; // [MAX_PREFILL_BATCH, 512]
    float*      d_kvi_         = nullptr; // [MAX_PREFILL_BATCH, 1664] combined [wk; wv; idx_k; idx_q]
    float*      d_attn_out_    = nullptr; // [MAX_PREFILL_BATCH, 4096]
    float*      d_idx_q_       = nullptr; // [MAX_BATCH, 512]
    float*      d_idx_k_       = nullptr; // [MAX_BATCH, 128]
    float*      d_ple_key_     = nullptr; // [MAX_BATCH, 8192]
    float*      d_ple_val_     = nullptr; // [MAX_BATCH, 2048]
    float*      d_ple_q_       = nullptr; // [MAX_BATCH, 8192]
    float*      d_ple_gated_   = nullptr; // [MAX_BATCH, 8192]
    float*      d_router_log_  = nullptr; // [MAX_BATCH, 256]
    float*      d_sh_gate_     = nullptr; // [MAX_BATCH, 512]
    float*      d_sh_up_       = nullptr; // [MAX_BATCH, 512]
    float*      d_sh_out_      = nullptr; // [MAX_BATCH, 2048]
    float*      d_sh_scalar_   = nullptr; // [MAX_BATCH]
    block_q8_1* d_x_q8_        = nullptr; // [MAX_BATCH, 8192/32]
    block_q8_1* d_sh_inter_q8_ = nullptr; // [MAX_BATCH, 512/32] (dedicated so Shared Expert runs parallel with Routed MoE!)
    float*      d_moe_inter_f32_= nullptr;// [MAX_BATCH * 8, 512] (16-128 KB, 100% L2-resident!)
    block_q8_1* d_moe_inter_q8_ = nullptr;// [MAX_BATCH * 8, 16]  (5-40 KB, pre-quantized ONCE for coalesced MoE Down!)
    float*      d_moe_part_    = nullptr; // [MAX_BATCH * 8, 2048]
    ExpertGroupTask* d_groups_ = nullptr; // [MAX_PREFILL_BATCH * 8]
    int32_t*    d_n_groups_    = nullptr; // [1]
    float*      d_logits_      = nullptr; // [MAX_BATCH, vocab_size]
    int32_t*    d_argmax_      = nullptr; // [MAX_PREFILL_BATCH]

    // Zero-sync device-masked verify + GPU-resident CASD-5090 buffers
    int32_t*          d_M_actual_            = nullptr; // [1] written on GPU by DFlash2 propose_async
    int32_t*          d_step_moe_groups_     = nullptr; // [1] accumulated across 40 routers per verify step
    CASDDeviceParams* d_casd_params_         = nullptr; // [1] 64-byte Renewal-Reward horizon params
    int32_t*          d_casd_tags_           = nullptr; // [1024] 4 KB L2 residency token tag filter
    static constexpr int CASD_RING = 8;
    int               casd_slot_             = 0;
    CASDDeviceParams* h_casd_params_pin_     = nullptr; // [CASD_RING]
    int32_t*          h_casd_tags_pin_       = nullptr; // [CASD_RING * 1024]
    int32_t*          h_step_moe_groups_pin_ = nullptr; // [1]

    // Tiny pinned host buffers (< 100 KB total; 1024-slot ring avoids async prefill overwrites!)
    static constexpr int PIN_RING = 1024;
    int         pin_slot_      = 0;
    int32_t*    h_tok_ids_pin_ = nullptr; // [PIN_RING * MAX_BATCH]
    int32_t*    h_pos_pin_     = nullptr; // [PIN_RING]
    int32_t*    h_argmax_pin_  = nullptr; // [MAX_BATCH]
    float*      h_ple_pin_     = nullptr; // [MAX_BATCH, 2048] (only used if Engram falls back to host mmap)

    // Static Full-Trunk Concurrent-DAG CUDA Graphs + Replay Graphs!
    std::unordered_map<uint32_t, cudaGraphExec_t> trunk_graphs_;
    std::unordered_map<int, cudaGraphExec_t>      replay_graphs_;

    bool         profile_active_ = false;
    StageProfile prof_;

    DeviceTensor upload_tensor(const std::string& name, bool required = true);
    void compute_ple_embeddings_host(const std::vector<int32_t>& tokens, int pos_start, float* h_dst);

    void emit_hc_mix(float* d_res_hc, const DeviceTensor& w_norm,
                     const DeviceTensor& w_down_inject, const DeviceTensor& w_down,
                     const DeviceTensor& w_inject, const DeviceTensor& w_up,
                     float* d_cur_out, float* d_inject_out, int M,
                     const float* d_prev_block_out = nullptr,
                     const float* d_prev_inject    = nullptr,
                     bool already_normed_q8        = false,
                     const NVFP4Tensor* nv_down    = nullptr,
                     const NVFP4Tensor* nv_up      = nullptr,
                     bool need_cur_nvfp4           = false,
                     bool need_cur_q8              = true,
                     const MXW8Tensor* mx_down     = nullptr,
                     const MXW8Tensor* mx_up       = nullptr,
                     bool need_cur_mx              = false,
                     const int32_t* d_M_act        = nullptr);

    void emit_layer_delta_net(int il, const float* d_cur, float* d_out, int M, bool save_trace, bool parallel_dag,
                              bool split_state_io = false, const int32_t* d_M_act = nullptr);
    void emit_layer_full_attn(int il, const float* d_cur, float* d_out, int M, int pos_start,
                              const int32_t* d_pos_start, bool parallel_dag, const int32_t* d_M_act = nullptr);
    void emit_layer_moe(int il, const float* d_cur, float* d_out, int M, bool parallel_dag,
                        bool fuse_next_hc_norm = false, int next_il = -1, const int32_t* d_M_act = nullptr,
                        int32_t* d_step_moe_groups = nullptr);

    void emit_full_trunk_body(int M, int pos_start, const int32_t* d_pos_ptr,
                              bool only_last_logits, bool save_replay_trace,
                              bool need_logits, bool run_argmax, bool snapshot_first,
                              bool capture_dflash, bool parallel_dag,
                              bool async_dflash_inject = false,
                              const int32_t* d_M_act = nullptr,
                              bool count_moe_groups = false);

    void forward_trunk(const std::vector<int32_t>& tokens,
                       int pos_start,
                       bool only_last_logits,
                       bool save_replay_trace,
                       bool need_logits,
                       bool run_argmax,
                       bool snapshot_first,
                       bool tokens_already_on_gpu = false,
                       bool async_dflash_inject = false,
                       int device_masked_M_max = 0,
                       bool count_moe_groups = false);

    void restore_and_replay_recurrent_states(int n_accept, int src_buf, cudaStream_t stream = nullptr);
};
