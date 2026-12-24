#include "qwen4_model.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <chrono>
#include <random>
#include <algorithm>

namespace {

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static std::string blk_name(int il, const char* suffix) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "blk.%d.%s", il, suffix);
    return std::string(buf);
}

static int32_t sample_logits_host(const float* logits, int V, float temp, int top_k, float top_p, std::mt19937& rng) {
    if (temp <= 1e-5f) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        }
        return best;
    }

    int k = std::max(1, std::min(top_k, V));
    std::vector<std::pair<float, int>> top;
    top.reserve(k + 1);
    float min_in_top = -1e30f;

    for (int i = 0; i < V; ++i) {
        float v = logits[i];
        if ((int)top.size() < k) {
            top.push_back({v, i});
            if ((int)top.size() == k) {
                std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                min_in_top = top.back().first;
            }
        } else if (v > min_in_top) {
            top.back() = {v, i};
            for (int j = k - 1; j > 0 && top[j].first > top[j - 1].first; --j) {
                std::swap(top[j], top[j - 1]);
            }
            min_in_top = top.back().first;
        }
    }
    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    float max_l = top[0].first;
    float sum = 0.0f;
    std::vector<float> probs(top.size());
    for (size_t i = 0; i < top.size(); ++i) {
        probs[i] = std::exp((top[i].first - max_l) / temp);
        sum += probs[i];
    }
    float cum = 0.0f;
    size_t cut = top.size();
    for (size_t i = 0; i < top.size(); ++i) {
        probs[i] /= sum;
        cum += probs[i];
        if (cum >= top_p) { cut = i + 1; break; }
    }
    probs.resize(cut);
    float renorm = 0.0f;
    for (float p : probs) renorm += p;
    std::uniform_real_distribution<float> dist(0.0f, renorm);
    float r = dist(rng);
    float acc = 0.0f;
    for (size_t i = 0; i < cut; ++i) {
        acc += probs[i];
        if (r <= acc) return top[i].second;
    }
    return top[cut - 1].second;
}

} // namespace

Qwen4Model::~Qwen4Model() {
    for (auto& kv : trunk_graphs_)  if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto& kv : replay_graphs_) if (kv.second) cudaGraphExecDestroy(kv.second);
    if (ev_fork1_)    cudaEventDestroy(ev_fork1_);
    if (ev_fork2_)    cudaEventDestroy(ev_fork2_);
    if (ev_join1_)    cudaEventDestroy(ev_join1_);
    if (ev_join2_)    cudaEventDestroy(ev_join2_);
    if (stream_main_) cudaStreamDestroy(stream_main_);
    if (stream_aux1_) cudaStreamDestroy(stream_aux1_);
    if (stream_aux2_) cudaStreamDestroy(stream_aux2_);
    for (void* p : gpu_allocs_) cudaFree(p);
    if (h_tok_ids_pin_) cudaFreeHost(h_tok_ids_pin_);
    if (h_pos_pin_)     cudaFreeHost(h_pos_pin_);
    if (h_argmax_pin_)  cudaFreeHost(h_argmax_pin_);
    if (h_ple_pin_)     cudaFreeHost(h_ple_pin_);
}

DeviceTensor Qwen4Model::upload_tensor(const std::string& name, bool required) {
    DeviceTensor dt;
    const GGUFTensorInfo* ti = gguf_.find_tensor(name);
    if (!ti) {
        if (required) {
            std::fprintf(stderr, "[qwen4-5090] Missing required tensor: %s\n", name.c_str());
            std::abort();
        }
        return dt;
    }
    dt.type   = ti->type;
    dt.ne0    = ti->ne[0];
    dt.ne1    = ti->ne[1];
    dt.ne2    = ti->ne[2];
    dt.nbytes = ti->nbytes;

    CUDA_CHECK(cudaMalloc(&dt.ptr, dt.nbytes));
    gpu_allocs_.push_back(dt.ptr);

    const uint8_t* mptr = gguf_.tensor_ptr(*ti);

    // Zero-extra-VRAM host SOA repacking for Q8_0 (qs then d -> LDG.128, 0 warp divergence!)
    // and Q6_K (ql, qh, scales, d -> LDG.128+LDG.128, plus [4,2048]->[2048,4] interleaving for hc_*_up!)
    bool repack_q8_soa = (dt.type == GGML_TYPE_Q8_0 && dt.ne2 == 1 && (dt.ne0 & 31) == 0 && dt.ne1 >= 1 &&
                          name != "token_embd.weight");
    bool repack_hc_up_q6k = (dt.type == GGML_TYPE_Q6_K && dt.ne2 == 1 && dt.ne0 == 256 && dt.ne1 == 8192 &&
                             (name.find("hc_attn_up") != std::string::npos ||
                              name.find("hc_ffn_up")  != std::string::npos ||
                              name.find("output_hc_up") != std::string::npos));
    bool repack_q6k_soa = (!repack_hc_up_q6k && dt.type == GGML_TYPE_Q6_K && dt.ne2 == 1 &&
                           (dt.ne0 & 255) == 0 && dt.ne0 >= 1024 &&
                           name != "token_embd.weight");
    bool repack_moe_iq_soa = (dt.ne2 > 1 && (dt.ne0 & 255) == 0 && dt.ne0 >= 512 &&
                              (dt.type == GGML_TYPE_IQ2_XS || dt.type == GGML_TYPE_IQ2_S ||
                               dt.type == GGML_TYPE_IQ3_XXS || dt.type == GGML_TYPE_IQ4_XS));

    if (repack_q8_soa || repack_hc_up_q6k || repack_q6k_soa) {
        std::vector<uint8_t> raw(dt.nbytes);
        if (mptr) {
            std::memcpy(raw.data(), mptr, dt.nbytes);
        } else if (!gguf_.read_tensor_slice(*ti, 0, raw.data(), dt.nbytes)) {
            std::fprintf(stderr, "[qwen4-5090] Failed reading tensor %s for SOA repack\n", name.c_str());
            std::abort();
        }
        std::vector<uint8_t> soa(dt.nbytes);
        if (repack_q8_soa) {
            size_t N = (size_t)dt.ne1, K = (size_t)dt.ne0, nb = K >> 5;
            const block_q8_0* src = reinterpret_cast<const block_q8_0*>(raw.data());
            int8_t*   dst_qs = reinterpret_cast<int8_t*>(soa.data());
            uint16_t* dst_d  = reinterpret_cast<uint16_t*>(soa.data() + N * K);
            for (size_t r = 0; r < N; ++r) {
                for (size_t b = 0; b < nb; ++b) {
                    const block_q8_0& blk = src[r * nb + b];
                    std::memcpy(dst_qs + r * K + b * 32, blk.qs, 32);
                    dst_d[r * nb + b] = blk.d;
                }
            }
            dt.is_soa = true;
        } else if (repack_hc_up_q6k) {
            // [hc=4, D=2048] -> interleaved [D=2048, hc=4] SOA: ql[8192*128], qh[8192*64], sc[8192*16], d[8192]
            const block_q6_K* src = reinterpret_cast<const block_q6_K*>(raw.data());
            uint8_t*  dst_ql = soa.data();
            uint8_t*  dst_qh = dst_ql + (size_t)8192 * 128;
            int8_t*   dst_sc = reinterpret_cast<int8_t*>(dst_qh + (size_t)8192 * 64);
            uint16_t* dst_d  = reinterpret_cast<uint16_t*>(dst_sc + (size_t)8192 * 16);
            for (size_t d = 0; d < 2048; ++d) {
                for (size_t c = 0; c < 4; ++c) {
                    const block_q6_K& blk = src[c * 2048 + d];
                    size_t dst_row = d * 4 + c;
                    std::memcpy(dst_ql + dst_row * 128, blk.ql, 128);
                    std::memcpy(dst_qh + dst_row * 64,  blk.qh, 64);
                    std::memcpy(dst_sc + dst_row * 16,  blk.scales, 16);
                    dst_d[dst_row] = blk.d;
                }
            }
            dt.is_soa = true;
            dt.is_hc_interleaved = true;
        } else {
            // Regular Q6_K [N, K] SOA: ql[N*nb*128], qh[N*nb*64], sc[N*nb*16], d[N*nb]
            size_t N = (size_t)dt.ne1, nb = (size_t)dt.ne0 >> 8, tot = N * nb;
            const block_q6_K* src = reinterpret_cast<const block_q6_K*>(raw.data());
            uint8_t*  dst_ql = soa.data();
            uint8_t*  dst_qh = dst_ql + tot * 128;
            int8_t*   dst_sc = reinterpret_cast<int8_t*>(dst_qh + tot * 64);
            uint16_t* dst_d  = reinterpret_cast<uint16_t*>(dst_sc + tot * 16);
            for (size_t i = 0; i < tot; ++i) {
                std::memcpy(dst_ql + i * 128, src[i].ql, 128);
                std::memcpy(dst_qh + i * 64,  src[i].qh, 64);
                std::memcpy(dst_sc + i * 16,  src[i].scales, 16);
                dst_d[i] = src[i].d;
            }
            dt.is_soa = true;
        }
        CUDA_CHECK(cudaMemcpy(dt.ptr, soa.data(), dt.nbytes, cudaMemcpyHostToDevice));
        gguf_.drop_page_cache(*ti);
        return dt;
    }

    if (repack_moe_iq_soa) {
        // Zero-extra-VRAM per-expert SOA repacking for 3D routed MoE tensors (IQ2_XS/IQ2_S/IQ3_XXS/IQ4_XS)!
        // Turns unaligned 74B/82B/98B/136B blocks into coalesced 64B/128B/LDG.64/LDG.128 per-expert streams.
        size_t n_exp = (size_t)dt.ne2;
        size_t N     = (size_t)dt.ne1;
        size_t nb_w  = (size_t)dt.ne0 >> 8;
        size_t tot   = N * nb_w;
        size_t exp_bytes = dt.nbytes / n_exp;
        constexpr size_t BATCH_EXP = 16;
        std::vector<uint8_t> raw_buf(std::min(BATCH_EXP, n_exp) * exp_bytes);
        std::vector<uint8_t> soa_buf(std::min(BATCH_EXP, n_exp) * exp_bytes);
        for (size_t e0 = 0; e0 < n_exp; e0 += BATCH_EXP) {
            size_t cnt = std::min(BATCH_EXP, n_exp - e0);
            size_t chunk_bytes = cnt * exp_bytes;
            const uint8_t* src_base = nullptr;
            if (mptr) {
                src_base = mptr + e0 * exp_bytes;
            } else {
                if (!gguf_.read_tensor_slice(*ti, e0 * exp_bytes, raw_buf.data(), chunk_bytes)) {
                    std::fprintf(stderr, "[qwen4-5090] Failed reading MoE tensor %s at e=%zu\n", name.c_str(), e0);
                    std::abort();
                }
                src_base = raw_buf.data();
            }
            for (size_t j = 0; j < cnt; ++j) {
                const uint8_t* sp = src_base + j * exp_bytes;
                uint8_t*       dp = soa_buf.data() + j * exp_bytes;
                if (dt.type == GGML_TYPE_IQ2_XS) {
                    const block_iq2_xs* sb = reinterpret_cast<const block_iq2_xs*>(sp);
                    uint16_t* d_qs = reinterpret_cast<uint16_t*>(dp);
                    uint8_t*  d_sc = dp + tot * 64;
                    uint16_t* d_d  = reinterpret_cast<uint16_t*>(d_sc + tot * 8);
                    for (size_t i = 0; i < tot; ++i) {
                        std::memcpy(d_qs + i * 32, sb[i].qs, 64);
                        std::memcpy(d_sc + i * 8,  sb[i].scales, 8);
                        d_d[i] = sb[i].d;
                    }
                } else if (dt.type == GGML_TYPE_IQ2_S) {
                    const block_iq2_s* sb = reinterpret_cast<const block_iq2_s*>(sp);
                    uint8_t*  d_idx = dp;
                    uint8_t*  d_sgn = d_idx + tot * 32;
                    uint8_t*  d_qh  = d_sgn + tot * 32;
                    uint8_t*  d_sc  = d_qh  + tot * 8;
                    uint16_t* d_d   = reinterpret_cast<uint16_t*>(d_sc + tot * 8);
                    for (size_t i = 0; i < tot; ++i) {
                        std::memcpy(d_idx + i * 32, sb[i].qs, 32);
                        std::memcpy(d_sgn + i * 32, sb[i].qs + 32, 32);
                        std::memcpy(d_qh  + i * 8,  sb[i].qh, 8);
                        std::memcpy(d_sc  + i * 8,  sb[i].scales, 8);
                        d_d[i] = sb[i].d;
                    }
                } else if (dt.type == GGML_TYPE_IQ3_XXS) {
                    const block_iq3_xxs* sb = reinterpret_cast<const block_iq3_xxs*>(sp);
                    uint8_t*  d_qs  = dp;
                    uint8_t*  d_aux = d_qs + tot * 64;
                    uint16_t* d_d   = reinterpret_cast<uint16_t*>(d_aux + tot * 32);
                    for (size_t i = 0; i < tot; ++i) {
                        std::memcpy(d_qs  + i * 64, sb[i].qs, 64);
                        std::memcpy(d_aux + i * 32, sb[i].qs + 64, 32);
                        d_d[i] = sb[i].d;
                    }
                } else if (dt.type == GGML_TYPE_IQ4_XS) {
                    const block_iq4_xs* sb = reinterpret_cast<const block_iq4_xs*>(sp);
                    uint8_t*  d_qs  = dp;
                    uint8_t*  d_scl = d_qs + tot * 128;
                    uint16_t* d_sch = reinterpret_cast<uint16_t*>(d_scl + tot * 4);
                    uint16_t* d_d   = d_sch + tot;
                    for (size_t i = 0; i < tot; ++i) {
                        std::memcpy(d_qs  + i * 128, sb[i].qs, 128);
                        std::memcpy(d_scl + i * 4,   sb[i].scales_l, 4);
                        d_sch[i] = sb[i].scales_h;
                        d_d[i]   = sb[i].d;
                    }
                }
            }
            CUDA_CHECK(cudaMemcpy((uint8_t*)dt.ptr + e0 * exp_bytes, soa_buf.data(), chunk_bytes, cudaMemcpyHostToDevice));
        }
        dt.is_soa = true;
        gguf_.drop_page_cache(*ti);
        return dt;
    }

    if (mptr) {
        CUDA_CHECK(cudaMemcpy(dt.ptr, mptr, dt.nbytes, cudaMemcpyHostToDevice));
    } else {
        // Chunked 128 MiB streaming copy avoids gigantic temporary host allocations for 3D expert tensors!
        constexpr size_t CHUNK = 128ULL << 20;
        size_t buf_sz = std::min(CHUNK, dt.nbytes);
        std::vector<uint8_t> tmp(buf_sz);
        size_t off = 0;
        while (off < dt.nbytes) {
            size_t cur = std::min(buf_sz, dt.nbytes - off);
            if (!gguf_.read_tensor_slice(*ti, off, tmp.data(), cur)) {
                std::fprintf(stderr, "[qwen4-5090] Failed reading tensor %s at off=%zu\n", name.c_str(), off);
                std::abort();
            }
            CUDA_CHECK(cudaMemcpy((uint8_t*)dt.ptr + off, tmp.data(), cur, cudaMemcpyHostToDevice));
            off += cur;
        }
    }
    gguf_.drop_page_cache(*ti);
    return dt;
}

bool Qwen4Model::load(const std::string& model_shard1_path,
                      const std::string& engram_shard2_path,
                      int max_ctx,
                      const std::string& dflash_gguf_path,
                      bool allow_vram_engram) {
    double t0 = now_ms();
    max_ctx_ = max_ctx;

    if (!gguf_.open_shard(model_shard1_path, /*use_mmap=*/false, false)) {
        return false;
    }
    if (!engram_shard2_path.empty()) {
        bool mmap_engram = (engram_shard2_path.rfind("/mnt/", 0) != 0);
        (void)gguf_.open_shard(engram_shard2_path, /*use_mmap=*/mmap_engram, /*madvise_random=*/mmap_engram);
    }

    // Parse architecture hparams from GGUF KV
    cfg_.n_layers_all   = (int)gguf_.get_u32("qwen4exp.block_count", 41);
    int nextn_layers    = (int)gguf_.get_u32("qwen4exp.nextn_predict_layers", 1);
    cfg_.n_layers_trunk = cfg_.n_layers_all - nextn_layers;
    cfg_.hidden_size    = (int)gguf_.get_u32("qwen4exp.embedding_length", 2048);
    cfg_.hc_count       = (int)gguf_.get_u32("qwen4exp.hyper_connection.count", 4);
    cfg_.hc_dim         = cfg_.hc_count * cfg_.hidden_size;
    cfg_.hc_low_rank    = (int)gguf_.get_u32("qwen4exp.hyper_connection.low_rank", 256);
    cfg_.rms_eps        = gguf_.get_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);

    cfg_.n_heads        = (int)gguf_.get_u32("qwen4exp.attention.head_count", 16);
    cfg_.n_kv_heads     = (int)gguf_.get_u32("qwen4exp.attention.head_count_kv", 2);
    cfg_.head_dim       = (int)gguf_.get_u32("qwen4exp.attention.key_length", 256);
    cfg_.rope_dims      = (int)gguf_.get_u32("qwen4exp.rope.dimension_count", 64);
    cfg_.rope_theta     = gguf_.get_f32("qwen4exp.rope.freq_base", 10000000.0f);
    cfg_.indexer_heads  = (int)gguf_.get_u32("qwen4exp.attention.indexer.head_count", 4);
    cfg_.indexer_dim    = (int)gguf_.get_u32("qwen4exp.attention.indexer.key_length", 128);
    cfg_.indexer_budget = (int)gguf_.get_u32("qwen4exp.attention.indexer.top_k", 2048);
    cfg_.indexer_kpool  = 4;
    if (auto it = gguf_.kv_arr_i32.find("qwen4exp.attention.compress_ratios"); it != gguf_.kv_arr_i32.end()) {
        for (int r : it->second) if (r > 0) { cfg_.indexer_kpool = r; break; }
    }

    cfg_.ssm_conv_k     = (int)gguf_.get_u32("qwen4exp.ssm.conv_kernel", 4);
    cfg_.ssm_state_size = (int)gguf_.get_u32("qwen4exp.ssm.state_size", 128);
    cfg_.ssm_n_k_heads  = (int)gguf_.get_u32("qwen4exp.ssm.group_count", 16);
    cfg_.ssm_n_v_heads  = (int)gguf_.get_u32("qwen4exp.ssm.time_step_rank", 32);
    cfg_.ssm_inner_size = (int)gguf_.get_u32("qwen4exp.ssm.inner_size", 4096);

    cfg_.n_experts      = (int)gguf_.get_u32("qwen4exp.expert_count", 256);
    cfg_.n_experts_used = (int)gguf_.get_u32("qwen4exp.expert_used_count", 8);
    cfg_.moe_inter      = (int)gguf_.get_u32("qwen4exp.expert_feed_forward_length", 512);
    cfg_.shexp_inter    = (int)gguf_.get_u32("qwen4exp.expert_shared_feed_forward_length", 512);

    cfg_.is_recurrent.assign(cfg_.n_layers_trunk, false);
    if (auto it = gguf_.kv_arr_bool.find("qwen4exp.attention.recurrent_layers");
        it != gguf_.kv_arr_bool.end() && (int)it->second.size() >= cfg_.n_layers_trunk) {
        for (int i = 0; i < cfg_.n_layers_trunk; ++i) cfg_.is_recurrent[i] = it->second[i];
    } else {
        int interval = (int)gguf_.get_u32("qwen4exp.full_attention_interval", 4);
        for (int i = 0; i < cfg_.n_layers_trunk; ++i) cfg_.is_recurrent[i] = ((i + 1) % interval != 0);
    }

    // PLE / Engram metadata
    if (auto it = gguf_.kv_arr_u32.find("qwen4exp.ple.layers"); it != gguf_.kv_arr_u32.end() && !it->second.empty()) {
        cfg_.ple_layer = (int)it->second[0];
    } else if (auto it2 = gguf_.kv_arr_i32.find("qwen4exp.ple.layers"); it2 != gguf_.kv_arr_i32.end() && !it2->second.empty()) {
        cfg_.ple_layer = it2->second[0];
    }
    cfg_.ple_ngram_size      = (int)gguf_.get_u32("qwen4exp.ple.ngram_size", 3);
    cfg_.ple_heads_per_ngram = (int)gguf_.get_u32("qwen4exp.ple.heads_per_ngram", 8);
    cfg_.ple_n_heads         = (cfg_.ple_ngram_size - 1) * cfg_.ple_heads_per_ngram;
    cfg_.ple_head_dim        = (int)gguf_.get_u32("qwen4exp.embedding_length_per_layer_input", 128);
    cfg_.ple_conv_k          = (int)gguf_.get_u32("qwen4exp.ple.conv_kernel", 4);
    cfg_.ple_eos_id          = (int)gguf_.get_u32("qwen4exp.ple.eos_token_id", 248044);
    if (auto it = gguf_.kv_arr_u64.find("qwen4exp.ple.layer_multipliers"); it != gguf_.kv_arr_u64.end()) {
        cfg_.ple_multipliers = it->second;
    }
    if (auto it = gguf_.kv_arr_u64.find("qwen4exp.ple.head_offsets"); it != gguf_.kv_arr_u64.end()) {
        cfg_.ple_head_offsets.resize(it->second.size());
        for (size_t i = 0; i < it->second.size(); ++i) cfg_.ple_head_offsets[i] = (uint32_t)it->second[i];
    }
    if (auto it = gguf_.kv_arr_u64.find("qwen4exp.ple.head_vocab_sizes"); it != gguf_.kv_arr_u64.end()) {
        cfg_.ple_head_vocab_sizes.resize(it->second.size());
        for (size_t i = 0; i < it->second.size(); ++i) cfg_.ple_head_vocab_sizes[i] = (uint32_t)it->second[i];
    }

    if (!tok_.load(gguf_)) return false;
    cfg_.vocab_size = tok_.vocab_size();

    ti_ple_embd_ = gguf_.find_tensor("per_layer_token_embd.weight");
    cfg_.has_engram = (ti_ple_embd_ != nullptr && !cfg_.ple_multipliers.empty());

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("[qwen4-5090] GPU: %s (sm_%d%d, %d SMs, %.2f GiB VRAM)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    std::fflush(stdout);

    CUDA_CHECK(cudaStreamCreate(&stream_main_));
    CUDA_CHECK(cudaStreamCreate(&stream_aux1_));
    CUDA_CHECK(cudaStreamCreate(&stream_aux2_));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork1_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork2_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_join1_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_join2_, cudaEventDisableTiming));

    // Upload global tensors (INCLUDING token_embd.weight 100% into VRAM!)
    tok_embd_w_   = upload_tensor("token_embd.weight");
    hc_head_norm_ = upload_tensor("output_hc_norm.weight");
    hc_head_down_ = upload_tensor("output_hc_down.weight");
    hc_head_up_   = upload_tensor("output_hc_up.weight");
    output_w_     = upload_tensor("output.weight");

    // Upload ALL 40 trunk layers INCLUDING all 10,240 routed experts contiguously into VRAM!
    layers_.resize(cfg_.n_layers_trunk);
    layer_to_recr_idx_.assign(cfg_.n_layers_trunk, -1);
    layer_to_full_idx_.assign(cfg_.n_layers_trunk, -1);

    size_t total_exp_bytes = 0;
    for (int il = 0; il < cfg_.n_layers_trunk; ++il) {
        auto& L = layers_[il];
        L.is_recurrent = cfg_.is_recurrent[il];
        L.is_ple       = (il == cfg_.ple_layer && cfg_.has_engram);

        if (L.is_recurrent) layer_to_recr_idx_[il] = n_recr_layers_++;
        else                layer_to_full_idx_[il] = n_full_layers_++;

        L.hc_attn_norm        = upload_tensor(blk_name(il, "hc_attn_norm.weight"));
        L.hc_attn_up          = upload_tensor(blk_name(il, "hc_attn_up.weight"));
        L.hc_attn_down_inject = upload_tensor(blk_name(il, "hc_attn_down_inject.weight"), false);
        if (!L.hc_attn_down_inject.ptr) {
            L.hc_attn_down   = upload_tensor(blk_name(il, "hc_attn_down.weight"));
            L.hc_attn_inject = upload_tensor(blk_name(il, "hc_attn_inject.weight"));
        }

        L.hc_ffn_norm        = upload_tensor(blk_name(il, "hc_ffn_norm.weight"));
        L.hc_ffn_up          = upload_tensor(blk_name(il, "hc_ffn_up.weight"));
        L.hc_ffn_down_inject = upload_tensor(blk_name(il, "hc_ffn_down_inject.weight"), false);
        if (!L.hc_ffn_down_inject.ptr) {
            L.hc_ffn_down   = upload_tensor(blk_name(il, "hc_ffn_down.weight"));
            L.hc_ffn_inject = upload_tensor(blk_name(il, "hc_ffn_inject.weight"));
        }

        if (L.is_recurrent) {
            L.wqkv_z = upload_tensor(blk_name(il, "attn_qkv_gate.weight"), false);
            if (!L.wqkv_z.ptr) {
                L.wqkv      = upload_tensor(blk_name(il, "attn_qkv.weight"));
                L.wqkv_gate = upload_tensor(blk_name(il, "attn_gate.weight"));
            }
            L.ssm_conv1d     = upload_tensor(blk_name(il, "ssm_conv1d.weight"));
            L.ssm_dt         = upload_tensor(blk_name(il, "ssm_dt.bias"));
            L.ssm_a          = upload_tensor(blk_name(il, "ssm_a"));
            L.ssm_beta_alpha = upload_tensor(blk_name(il, "ssm_beta_alpha.weight"), false);
            if (!L.ssm_beta_alpha.ptr) {
                L.ssm_beta  = upload_tensor(blk_name(il, "ssm_beta.weight"));
                L.ssm_alpha = upload_tensor(blk_name(il, "ssm_alpha.weight"));
            }
            L.ssm_norm = upload_tensor(blk_name(il, "ssm_norm.weight"));
            L.ssm_out  = upload_tensor(blk_name(il, "ssm_out.weight"));
        } else {
            L.wq           = upload_tensor(blk_name(il, "attn_q.weight"));
            L.wk           = upload_tensor(blk_name(il, "attn_k.weight"));
            L.wv           = upload_tensor(blk_name(il, "attn_v.weight"));
            L.wo           = upload_tensor(blk_name(il, "attn_output.weight"));
            L.attn_q_norm  = upload_tensor(blk_name(il, "attn_q_norm.weight"));
            L.attn_k_norm  = upload_tensor(blk_name(il, "attn_k_norm.weight"));
            L.index_q_proj = upload_tensor(blk_name(il, "indexer.q_proj.weight"), false);
            L.index_k_proj = upload_tensor(blk_name(il, "indexer.k_proj.weight"), false);
            L.index_q_norm = upload_tensor(blk_name(il, "indexer.q_norm.weight"), false);
            L.index_k_norm = upload_tensor(blk_name(il, "indexer.k_norm.weight"), false);
        }

        if (L.is_ple) {
            L.ple_key        = upload_tensor(blk_name(il, "ple_key.weight"));
            L.ple_value      = upload_tensor(blk_name(il, "ple_value.weight"));
            L.ple_norm_key   = upload_tensor(blk_name(il, "ple_norm_key.weight"));
            L.ple_norm_query = upload_tensor(blk_name(il, "ple_norm_query.weight"));
            L.ple_norm_conv  = upload_tensor(blk_name(il, "ple_norm_conv.weight"));
            L.ple_conv1d     = upload_tensor(blk_name(il, "ple_conv1d.weight"));
        }

        L.ffn_gate_inp       = upload_tensor(blk_name(il, "ffn_gate_inp.weight"));
        L.ffn_gate_inp_shexp = upload_tensor(blk_name(il, "ffn_gate_inp_shexp.weight"));
        L.ffn_gate_shexp     = upload_tensor(blk_name(il, "ffn_gate_shexp.weight"));
        L.ffn_up_shexp       = upload_tensor(blk_name(il, "ffn_up_shexp.weight"));
        L.ffn_down_shexp     = upload_tensor(blk_name(il, "ffn_down_shexp.weight"));

        // Upload ALL 256 routed experts contiguously directly to GDDR7!
        DeviceTensor eg = upload_tensor(blk_name(il, "ffn_gate_exps.weight"));
        DeviceTensor eu = upload_tensor(blk_name(il, "ffn_up_exps.weight"));
        DeviceTensor ed = upload_tensor(blk_name(il, "ffn_down_exps.weight"));
        L.routed_exps.gate_ptr       = eg.ptr;
        L.routed_exps.up_ptr         = eu.ptr;
        L.routed_exps.down_ptr       = ed.ptr;
        L.routed_exps.gate_type      = eg.type;
        L.routed_exps.up_type        = eu.type;
        L.routed_exps.down_type      = ed.type;
        L.routed_exps.gate_exp_bytes = eg.nbytes / (size_t)cfg_.n_experts;
        L.routed_exps.up_exp_bytes   = eu.nbytes / (size_t)cfg_.n_experts;
        L.routed_exps.down_exp_bytes = ed.nbytes / (size_t)cfg_.n_experts;
        L.routed_exps.gate_is_soa    = eg.is_soa;
        L.routed_exps.up_is_soa      = eu.is_soa;
        L.routed_exps.down_is_soa    = ed.is_soa;
        total_exp_bytes += eg.nbytes + eu.nbytes + ed.nbytes;
    }

    auto alloc_gpu = [&](auto*& ptr, size_t count) {
        size_t nb = count * sizeof(*ptr);
        CUDA_CHECK(cudaMalloc(&ptr, nb));
        CUDA_CHECK(cudaMemset(ptr, 0, nb));
        gpu_allocs_.push_back(ptr);
    };

    alloc_gpu(d_gdn_state_,      (size_t)n_recr_layers_ * 32 * 128 * 128);
    alloc_gpu(d_gdn_conv_state_, (size_t)n_recr_layers_ * 3 * 8192);
    alloc_gpu(d_ple_conv_state_, (size_t)9 * 8192);
    alloc_gpu(d_tok_history_,    (size_t)max_ctx_ + 16);

    if (!dflash_gguf_path.empty()) {
        dflash_ = std::make_unique<DFlash2Drafter>();
        if (!dflash_->load(dflash_gguf_path, tok_embd_w_, cfg_.vocab_size)) {
            dflash_.reset();
            return false;
        }
        alloc_gpu(d_gdn_state_snap_,      (size_t)n_recr_layers_ * 32 * 128 * 128);
        alloc_gpu(d_gdn_conv_state_snap_, (size_t)n_recr_layers_ * 3 * 8192);
        alloc_gpu(d_ple_conv_state_snap_, (size_t)9 * 8192);
        alloc_gpu(d_trace_q_,             (size_t)n_recr_layers_ * MAX_BATCH * 2048);
        alloc_gpu(d_trace_k_,             (size_t)n_recr_layers_ * MAX_BATCH * 2048);
        alloc_gpu(d_trace_v_,             (size_t)n_recr_layers_ * MAX_BATCH * 4096);
        alloc_gpu(d_trace_qkv_pre_,       (size_t)n_recr_layers_ * MAX_BATCH * 8192);
        alloc_gpu(d_trace_g_,             (size_t)n_recr_layers_ * MAX_BATCH * 32);
        alloc_gpu(d_trace_b_,             (size_t)n_recr_layers_ * MAX_BATCH * 32);
        alloc_gpu(d_trace_ple_normed_,    (size_t)MAX_BATCH * 8192);
        alloc_gpu(d_dflash_feats_,        (size_t)MAX_BATCH * dflash_->n_taps() * cfg_.hidden_size);
    }

    alloc_gpu(d_k_cache_i8_, (size_t)n_full_layers_ * max_ctx_ * cfg_.n_kv_heads * cfg_.head_dim);
    alloc_gpu(d_k_scale_,    (size_t)n_full_layers_ * max_ctx_ * cfg_.n_kv_heads);
    alloc_gpu(d_v_cache_i8_, (size_t)n_full_layers_ * max_ctx_ * cfg_.n_kv_heads * cfg_.head_dim);
    alloc_gpu(d_v_scale_,    (size_t)n_full_layers_ * max_ctx_ * cfg_.n_kv_heads);
    alloc_gpu(d_idx_k_raw_,  (size_t)n_full_layers_ * max_ctx_ * cfg_.indexer_dim);
    alloc_gpu(d_idx_k_pool_, (size_t)n_full_layers_ * (max_ctx_ / cfg_.indexer_kpool + 1) * cfg_.indexer_dim);
    alloc_gpu(d_sel_blocks_, (size_t)MAX_BATCH * (cfg_.indexer_budget / cfg_.indexer_kpool));
    alloc_gpu(d_idx_scores_, (size_t)MAX_BATCH * (max_ctx_ / cfg_.indexer_kpool + 2));

    alloc_gpu(d_tok_ids_,      MAX_BATCH);
    alloc_gpu(d_pos_dev_,      1);
    alloc_gpu(d_ple_embd_,     (size_t)MAX_BATCH * cfg_.hidden_size);
    alloc_gpu(d_res_hc_,       (size_t)MAX_BATCH * cfg_.hc_dim);
    alloc_gpu(d_xn_,           (size_t)MAX_BATCH * cfg_.hc_dim);
    alloc_gpu(d_lo_,           (size_t)MAX_BATCH * cfg_.hc_low_rank);
    alloc_gpu(d_inject_,       (size_t)MAX_BATCH * cfg_.hc_count);
    alloc_gpu(d_gate_hc_,      (size_t)MAX_BATCH * cfg_.hc_dim);
    alloc_gpu(d_cur_,          (size_t)MAX_BATCH * cfg_.hidden_size);
    alloc_gpu(d_block_out_,    (size_t)MAX_BATCH * cfg_.hidden_size);
    alloc_gpu(d_qkvz_,         (size_t)MAX_BATCH * 12288);
    alloc_gpu(d_ba_,           (size_t)MAX_BATCH * 64);
    alloc_gpu(d_gdn_q_,        (size_t)MAX_BATCH * 2048);
    alloc_gpu(d_gdn_k_,        (size_t)MAX_BATCH * 2048);
    alloc_gpu(d_gdn_v_,        (size_t)MAX_BATCH * 4096);
    alloc_gpu(d_gdn_beta_,     (size_t)MAX_BATCH * 32);
    alloc_gpu(d_gdn_gate_,     (size_t)MAX_BATCH * 32);
    alloc_gpu(d_gdn_out_,      (size_t)MAX_BATCH * 4096);
    alloc_gpu(d_gdn_normed_,   (size_t)MAX_BATCH * 4096);
    alloc_gpu(d_attn_qfull_,   (size_t)MAX_BATCH * 8192);
    alloc_gpu(d_attn_q_,       (size_t)MAX_BATCH * 4096);
    alloc_gpu(d_attn_gate_,    (size_t)MAX_BATCH * 4096);
    alloc_gpu(d_attn_k_,       (size_t)MAX_BATCH * 512);
    alloc_gpu(d_attn_v_,       (size_t)MAX_BATCH * 512);
    alloc_gpu(d_attn_out_,     (size_t)MAX_BATCH * 4096);
    alloc_gpu(d_idx_q_,        (size_t)MAX_BATCH * 512);
    alloc_gpu(d_idx_k_,        (size_t)MAX_BATCH * 128);
    alloc_gpu(d_ple_key_,      (size_t)MAX_BATCH * 8192);
    alloc_gpu(d_ple_val_,      (size_t)MAX_BATCH * 2048);
    alloc_gpu(d_ple_q_,        (size_t)MAX_BATCH * 8192);
    alloc_gpu(d_ple_gated_,    (size_t)MAX_BATCH * 8192);
    alloc_gpu(d_router_log_,   (size_t)MAX_BATCH * cfg_.n_experts);
    alloc_gpu(d_sh_gate_,      (size_t)MAX_BATCH * cfg_.shexp_inter);
    alloc_gpu(d_sh_up_,        (size_t)MAX_BATCH * cfg_.shexp_inter);
    alloc_gpu(d_sh_out_,       (size_t)MAX_BATCH * cfg_.hidden_size);
    alloc_gpu(d_sh_scalar_,    (size_t)MAX_BATCH);
    alloc_gpu(d_x_q8_,         (size_t)MAX_BATCH * (cfg_.hc_dim / 32));
    alloc_gpu(d_sh_inter_q8_,  (size_t)MAX_BATCH * (cfg_.shexp_inter / 32));
    alloc_gpu(d_moe_inter_f32_,(size_t)MAX_BATCH * cfg_.n_experts_used * cfg_.moe_inter);
    alloc_gpu(d_moe_inter_q8_, (size_t)MAX_BATCH * cfg_.n_experts_used * (cfg_.moe_inter / 32));
    alloc_gpu(d_moe_part_,     (size_t)MAX_BATCH * cfg_.n_experts_used * cfg_.hidden_size);
    alloc_gpu(d_groups_,       (size_t)MAX_BATCH * cfg_.n_experts_used);
    alloc_gpu(d_n_groups_,     1);
    alloc_gpu(d_logits_,       (size_t)MAX_BATCH * cfg_.vocab_size);
    alloc_gpu(d_argmax_,       (size_t)MAX_BATCH);

    CUDA_CHECK(cudaHostAlloc(&h_tok_ids_pin_, (size_t)PIN_RING * MAX_BATCH * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pos_pin_,     (size_t)PIN_RING * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_argmax_pin_,  (size_t)MAX_BATCH * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_ple_pin_,     (size_t)MAX_BATCH * cfg_.hidden_size * sizeof(float), cudaHostAllocDefault));

    // Upload the 10.73 GiB Engram table directly to VRAM when free VRAM permits (0 CPU decode work!)
    size_t vram_free = 0, vram_total = 0;
    CUDA_CHECK(cudaMemGetInfo(&vram_free, &vram_total));
    if (cfg_.has_engram && allow_vram_engram && ti_ple_embd_->type == GGML_TYPE_IQ4_NL &&
        vram_free >= ti_ple_embd_->nbytes + (512ULL << 20)) {
        DeviceTensor ple_dt = upload_tensor("per_layer_token_embd.weight");
        d_ple_table_ = (uint8_t*)ple_dt.ptr;
        alloc_gpu(d_ple_multipliers_,   cfg_.ple_multipliers.size());
        alloc_gpu(d_ple_head_offsets_,  cfg_.ple_head_offsets.size());
        alloc_gpu(d_ple_head_vocab_sz_, cfg_.ple_head_vocab_sizes.size());
        CUDA_CHECK(cudaMemcpy(d_ple_multipliers_,   cfg_.ple_multipliers.data(),
                              cfg_.ple_multipliers.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ple_head_offsets_,  cfg_.ple_head_offsets.data(),
                              cfg_.ple_head_offsets.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ple_head_vocab_sz_, cfg_.ple_head_vocab_sizes.data(),
                              cfg_.ple_head_vocab_sizes.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        cfg_.engram_in_vram = true;
    }

    CUDA_CHECK(cudaMemGetInfo(&vram_free, &vram_total));
    std::printf("[qwen4-5090] Loaded 100%% Pure-VRAM Qwen4-35B-A3B in %.2f s | Experts: 10,240/10,240 (%.2f GiB) | Engram: %s | VRAM used: %.2f / %.2f GiB\n",
                (now_ms() - t0) / 1000.0,
                total_exp_bytes / (1024.0 * 1024.0 * 1024.0),
                !cfg_.has_engram ? "OFF" : (cfg_.engram_in_vram ? "100% GPU VRAM (0 CPU work)" : "Host mmap fallback"),
                (vram_total - vram_free) / (1024.0 * 1024.0 * 1024.0),
                vram_total / (1024.0 * 1024.0 * 1024.0));
    std::fflush(stdout);
    return true;
}

void Qwen4Model::reset_state() {
    CUDA_CHECK(cudaMemset(d_gdn_state_, 0, (size_t)n_recr_layers_ * 32 * 128 * 128 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_gdn_conv_state_, 0, (size_t)n_recr_layers_ * 3 * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_ple_conv_state_, 0, (size_t)9 * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_tok_history_, 0, (size_t)max_ctx_ * sizeof(int32_t)));
    gdn_state_buf_ = 0;
    pin_slot_ = 0;
    tok_history_host_.clear();
    if (dflash_) dflash_->reset();
}

void Qwen4Model::compute_ple_embeddings_host(const std::vector<int32_t>& tokens, int pos_start, float* h_dst) {
    int M = (int)tokens.size();
    int n_gram   = cfg_.ple_ngram_size;
    int per_gram = cfg_.ple_heads_per_ngram;
    int n_heads  = cfg_.ple_n_heads;
    int hdim     = cfg_.ple_head_dim;
    int eos      = cfg_.ple_eos_id;

    if ((int)tok_history_host_.size() < pos_start + M) {
        tok_history_host_.resize(pos_start + M, eos);
    }
    for (int i = 0; i < M; ++i) tok_history_host_[pos_start + i] = tokens[i];

    size_t row_bytes = ggml_row_nbytes(ti_ple_embd_->type, hdim);
    uint8_t row_buf[256];

    for (int i = 0; i < M; ++i) {
        int pos = pos_start + i;
        int64_t ctx[8];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            int p = pos - s;
            int32_t t = (cut || p < 0) ? -1 : tok_history_host_[p];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        float* tok_out = h_dst + (size_t)i * (n_heads * hdim);
        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t)ctx[0] * cfg_.ple_multipliers[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * cfg_.ple_multipliers[j];
            int base = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                int h_i = base + g;
                uint64_t row_idx = (mixed % cfg_.ple_head_vocab_sizes[h_i]) + cfg_.ple_head_offsets[h_i];
                gguf_.read_tensor_slice(*ti_ple_embd_, row_idx * row_bytes, row_buf, row_bytes);
                dequant_row_host(ti_ple_embd_->type, row_buf, tok_out + h_i * hdim, hdim);
            }
        }
    }
}

void Qwen4Model::emit_hc_mix(float* d_res_hc, const DeviceTensor& w_norm,
                             const DeviceTensor& w_down_inject, const DeviceTensor& w_down,
                             const DeviceTensor& w_inject, const DeviceTensor& w_up,
                             float* d_cur_out, float* d_inject_out, int M,
                             const float* d_prev_block_out,
                             const float* d_prev_inject,
                             bool already_normed_q8) {
    float inv_hc = 1.0f / (float)cfg_.hc_count;
    if (!already_normed_q8) {
        if (d_prev_block_out != nullptr && d_prev_inject != nullptr) {
            q4k::hc_post_combine_rmsnorm_q8(d_res_hc, d_prev_block_out, d_prev_inject,
                                            (const float*)w_norm.ptr, d_xn_, d_x_q8_,
                                            M, cfg_.hc_count, cfg_.hidden_size, cfg_.rms_eps, stream_main_);
        } else {
            q4k::rmsnorm_grouped_q8(d_res_hc, (const float*)w_norm.ptr, d_xn_, d_x_q8_,
                                    M, cfg_.hc_count, cfg_.hidden_size, cfg_.rms_eps, stream_main_);
        }
    }

    // Fused HC Down+SiLU+Inject + Fused HC Up+Pre-Gated+Q8_1 (DELETES 81 split + 81 pre_gated launches!)
    bool fast_up = (w_up.type == GGML_TYPE_Q6_K || w_up.type == GGML_TYPE_Q8_0) && (w_up.ne0 == 256);
    bool fuse_up_pre = fast_up && (cfg_.hc_count == 4) && ((cfg_.hidden_size & 31) == 0);
    if (w_down_inject.ptr && d_inject_out != nullptr && w_down_inject.type == GGML_TYPE_Q8_0 && fuse_up_pre) {
        q4k::hc_down_silu_inject(w_down_inject, d_x_q8_, d_lo_, d_inject_out,
                                 M, cfg_.hc_low_rank, cfg_.hc_count, inv_hc, stream_main_);
        q4k::hc_up_pre_gated_q8(w_up, d_lo_, d_xn_, d_cur_out, d_x_q8_,
                                M, cfg_.hc_count, cfg_.hidden_size, stream_main_);
        return;
    } else if (!w_down_inject.ptr && d_inject_out == nullptr && w_down.type == GGML_TYPE_Q8_0 && fuse_up_pre) {
        // Output HC head (256x8192 Q8_0 -> 8192x256 Q8_0, no inject)
        q4k::hc_down_silu_inject(w_down, d_x_q8_, d_lo_, nullptr,
                                 M, cfg_.hc_low_rank, 0, inv_hc, stream_main_);
        q4k::hc_up_pre_gated_q8(w_up, d_lo_, d_xn_, d_cur_out, d_x_q8_,
                                M, cfg_.hc_count, cfg_.hidden_size, stream_main_);
        return;
    } else if (w_down_inject.ptr && d_inject_out != nullptr && w_down_inject.type == GGML_TYPE_Q8_0 && fast_up) {
        q4k::hc_down_silu_inject(w_down_inject, d_x_q8_, d_lo_, d_inject_out,
                                 M, cfg_.hc_low_rank, cfg_.hc_count, inv_hc, stream_main_);
        q4k::hc_up_from_f32(w_up, d_lo_, d_gate_hc_, M, stream_main_);
    } else if (!w_down_inject.ptr && d_inject_out == nullptr && w_down.type == GGML_TYPE_Q8_0 && fast_up) {
        // Output HC head (256x8192 Q8_0 -> 8192x256 Q8_0, no inject)
        q4k::hc_down_silu_inject(w_down, d_x_q8_, d_lo_, nullptr,
                                 M, cfg_.hc_low_rank, 0, inv_hc, stream_main_);
        q4k::hc_up_from_f32(w_up, d_lo_, d_gate_hc_, M, stream_main_);
    } else if (w_down_inject.ptr && d_inject_out != nullptr) {
        q4k::linear_forward(w_down_inject, d_xn_, d_x_q8_, d_gate_hc_, M, stream_main_);
        q4k::hc_split_scale_silu_q8(d_gate_hc_, d_lo_, d_x_q8_, d_inject_out,
                                    M, cfg_.hc_low_rank, cfg_.hc_count, inv_hc, stream_main_);
        q4k::linear_forward(w_up, d_lo_, d_x_q8_, d_gate_hc_, M, stream_main_);
    } else {
        q4k::linear_forward(w_down, d_xn_, d_x_q8_, d_lo_, M, stream_main_);
        q4k::scale_silu_inplace(d_lo_, M * cfg_.hc_low_rank, inv_hc, stream_main_);
        if (w_inject.ptr && d_inject_out != nullptr) {
            q4k::linear_forward(w_inject, d_xn_, d_x_q8_, d_inject_out, M, stream_main_);
        }
        q4k::linear_forward_auto(w_up, d_lo_, d_x_q8_, d_gate_hc_, M, stream_main_);
    }

    q4k::hc_pre_gated_q8(d_xn_, d_gate_hc_, d_cur_out, d_x_q8_,
                         M, cfg_.hc_count, cfg_.hidden_size, stream_main_);
}

void Qwen4Model::emit_layer_delta_net(int il, const float* d_cur, float* d_out, int M,
                                      bool save_trace, bool parallel_dag, bool split_state_io) {
    const auto& L = layers_[il];
    int ridx = layer_to_recr_idx_[il];
    float* s_buf0 = d_gdn_state_;
    float* s_buf1 = d_gdn_state_snap_ ? d_gdn_state_snap_ : d_gdn_state_;
    float* c_buf0 = d_gdn_conv_state_;
    float* c_buf1 = d_gdn_conv_state_snap_ ? d_gdn_conv_state_snap_ : d_gdn_conv_state_;

    float* src_s_base = (gdn_state_buf_ == 0) ? s_buf0 : s_buf1;
    float* dst_s_base = split_state_io ? ((gdn_state_buf_ == 0) ? s_buf1 : s_buf0) : src_s_base;
    float* src_c_base = (gdn_state_buf_ == 0) ? c_buf0 : c_buf1;
    float* dst_c_base = split_state_io ? ((gdn_state_buf_ == 0) ? c_buf1 : c_buf0) : src_c_base;

    const float* ssm_state_in   = src_s_base + (size_t)ridx * 32 * 128 * 128;
    float*       ssm_state_out  = dst_s_base + (size_t)ridx * 32 * 128 * 128;
    const float* conv_state_in  = src_c_base + (size_t)ridx * 3 * 8192;
    float*       conv_state_out = dst_c_base + (size_t)ridx * 3 * 8192;

    // 2-way parallel fork: wqkv_z (12288x2048 Q5_K) || ssm_beta_alpha (64x2048 Q8_0)!
    if (parallel_dag && L.wqkv_z.ptr && L.ssm_beta_alpha.ptr) {
        CUDA_CHECK(cudaEventRecord(ev_fork1_, stream_main_));
        CUDA_CHECK(cudaStreamWaitEvent(stream_aux1_, ev_fork1_, 0));
        q4k::linear_forward(L.wqkv_z,         d_cur, d_x_q8_, d_qkvz_, M, stream_main_);
        q4k::linear_forward(L.ssm_beta_alpha, d_cur, d_x_q8_, d_ba_,   M, stream_aux1_);
        CUDA_CHECK(cudaEventRecord(ev_join1_, stream_aux1_));
        CUDA_CHECK(cudaStreamWaitEvent(stream_main_, ev_join1_, 0));
    } else {
        if (L.wqkv_z.ptr) q4k::linear_forward(L.wqkv_z, d_cur, d_x_q8_, d_qkvz_, M, stream_main_);
        if (L.ssm_beta_alpha.ptr) q4k::linear_forward(L.ssm_beta_alpha, d_cur, d_x_q8_, d_ba_, M, stream_main_);
    }

    // Fused conv1d + SiLU + L2-norm Q/K + beta/gate + ALL 6 optional replay traces in 1 kernel!
    bool tr = (save_trace && d_trace_q_ != nullptr);
    q4k::gdn_conv1d_prep_qk_bg(
        d_qkvz_, d_ba_, (const float*)L.ssm_conv1d.ptr,
        (const float*)L.ssm_dt.ptr, (const float*)L.ssm_a.ptr,
        conv_state_out, d_gdn_q_, d_gdn_k_, d_gdn_v_, d_gdn_beta_, d_gdn_gate_,
        tr ? (d_trace_qkv_pre_ + (size_t)ridx * MAX_BATCH * 8192) : nullptr,
        tr ? (d_trace_q_       + (size_t)ridx * MAX_BATCH * 2048) : nullptr,
        tr ? (d_trace_k_       + (size_t)ridx * MAX_BATCH * 2048) : nullptr,
        tr ? (d_trace_v_       + (size_t)ridx * MAX_BATCH * 4096) : nullptr,
        tr ? (d_trace_g_       + (size_t)ridx * MAX_BATCH * 32)   : nullptr,
        tr ? (d_trace_b_       + (size_t)ridx * MAX_BATCH * 32)   : nullptr,
        M, cfg_.rms_eps, stream_main_,
        split_state_io ? conv_state_in : nullptr);

    q4k::gdn_recurrent_step_v(d_gdn_q_, d_gdn_k_, d_gdn_v_, d_gdn_gate_, d_gdn_beta_,
                              ssm_state_out, d_gdn_out_, M, stream_main_,
                              split_state_io ? ssm_state_in : nullptr);

    bool ssm_out_fp = (L.ssm_out.type == GGML_TYPE_F32 || L.ssm_out.type == GGML_TYPE_F16 || L.ssm_out.type == GGML_TYPE_BF16);
    q4k::gdn_norm_gated_q8(d_gdn_out_, (const float*)L.ssm_norm.ptr, d_qkvz_, 12288,
                           ssm_out_fp ? d_gdn_normed_ : nullptr, d_x_q8_, M, cfg_.rms_eps, stream_main_);

    q4k::linear_forward(L.ssm_out, d_gdn_normed_, d_x_q8_, d_out, M, stream_main_);
}

void Qwen4Model::emit_layer_full_attn(int il, const float* d_cur, float* d_out, int M,
                                      int pos_start, const int32_t* d_pos_start, bool parallel_dag) {
    const auto& L = layers_[il];
    int fidx = layer_to_full_idx_[il];
    size_t kv_layer_stride    = (size_t)max_ctx_ * cfg_.n_kv_heads * cfg_.head_dim;
    size_t scale_layer_stride = (size_t)max_ctx_ * cfg_.n_kv_heads;
    int8_t* k_cache = d_k_cache_i8_ + (size_t)fidx * kv_layer_stride;
    half*   k_scale = d_k_scale_    + (size_t)fidx * scale_layer_stride;
    int8_t* v_cache = d_v_cache_i8_ + (size_t)fidx * kv_layer_stride;
    half*   v_scale = d_v_scale_    + (size_t)fidx * scale_layer_stride;

    int32_t* sel_ptr = nullptr;
    int top_k_blocks = cfg_.indexer_budget / cfg_.indexer_kpool;
    bool has_idx = (L.index_k_proj.ptr && L.index_q_proj.ptr);
    bool do_sparse = (has_idx && d_pos_start == nullptr && pos_start + M > cfg_.indexer_budget);
    if (do_sparse) sel_ptr = d_sel_blocks_;

    size_t raw_stride  = (size_t)max_ctx_ * cfg_.indexer_dim;
    size_t pool_stride = (size_t)(max_ctx_ / cfg_.indexer_kpool + 1) * cfg_.indexer_dim;
    half* k_raw_c  = d_idx_k_raw_  + (size_t)fidx * raw_stride;
    half* k_pool_c = d_idx_k_pool_ + (size_t)fidx * pool_stride;
    int scores_stride = max_ctx_ / cfg_.indexer_kpool + 2;

    // 3-way parallel fork:
    //   stream_main_: wq -> attn_q_split_norm_rope
    //   stream_aux1_: wk -> wv -> attn_kv_norm_rope_store_i8
    //   stream_aux2_: index_k_proj (+ index_q_proj) -> qsa_indexer_update_and_select
    if (parallel_dag) {
        CUDA_CHECK(cudaEventRecord(ev_fork1_, stream_main_));
        CUDA_CHECK(cudaStreamWaitEvent(stream_aux1_, ev_fork1_, 0));
        if (has_idx) CUDA_CHECK(cudaStreamWaitEvent(stream_aux2_, ev_fork1_, 0));

        // Branch A (main)
        q4k::linear_forward(L.wq, d_cur, d_x_q8_, d_attn_qfull_, M, stream_main_);
        q4k::attn_q_split_norm_rope(
            d_attn_qfull_, (const float*)L.attn_q_norm.ptr, d_attn_q_, d_attn_gate_,
            M, pos_start, cfg_.n_heads, cfg_.head_dim, cfg_.rope_dims, cfg_.rope_theta, cfg_.rms_eps,
            stream_main_, d_pos_start);

        // Branch B (aux1)
        q4k::linear_forward(L.wk, d_cur, d_x_q8_, d_attn_k_, M, stream_aux1_);
        q4k::linear_forward(L.wv, d_cur, d_x_q8_, d_attn_v_, M, stream_aux1_);
        q4k::attn_kv_norm_rope_store_i8(
            d_attn_k_, d_attn_v_, (const float*)L.attn_k_norm.ptr,
            k_cache, k_scale, v_cache, v_scale,
            M, pos_start, cfg_.n_kv_heads, cfg_.head_dim, cfg_.rope_dims, cfg_.rope_theta, cfg_.rms_eps,
            stream_aux1_, d_pos_start);
        CUDA_CHECK(cudaEventRecord(ev_join1_, stream_aux1_));

        // Branch C (aux2)
        if (has_idx) {
            q4k::linear_forward(L.index_k_proj, d_cur, d_x_q8_, d_idx_k_, M, stream_aux2_);
            if (do_sparse) q4k::linear_forward(L.index_q_proj, d_cur, d_x_q8_, d_idx_q_, M, stream_aux2_);
            q4k::qsa_indexer_update_and_select(
                d_idx_q_, d_idx_k_, (const float*)L.index_q_norm.ptr, (const float*)L.index_k_norm.ptr,
                k_raw_c, k_pool_c, sel_ptr, M, pos_start, cfg_.indexer_heads, cfg_.indexer_dim,
                cfg_.indexer_kpool, top_k_blocks, cfg_.rope_dims, cfg_.rope_theta, cfg_.rms_eps,
                stream_aux2_, d_pos_start, d_idx_scores_, scores_stride);
            CUDA_CHECK(cudaEventRecord(ev_join2_, stream_aux2_));
        }

        CUDA_CHECK(cudaStreamWaitEvent(stream_main_, ev_join1_, 0));
        if (has_idx) CUDA_CHECK(cudaStreamWaitEvent(stream_main_, ev_join2_, 0));
    } else {
        if (has_idx) {
            q4k::linear_forward(L.index_k_proj, d_cur, d_x_q8_, d_idx_k_, M, stream_main_);
            if (do_sparse) q4k::linear_forward(L.index_q_proj, d_cur, d_x_q8_, d_idx_q_, M, stream_main_);
            q4k::qsa_indexer_update_and_select(
                d_idx_q_, d_idx_k_, (const float*)L.index_q_norm.ptr, (const float*)L.index_k_norm.ptr,
                k_raw_c, k_pool_c, sel_ptr, M, pos_start, cfg_.indexer_heads, cfg_.indexer_dim,
                cfg_.indexer_kpool, top_k_blocks, cfg_.rope_dims, cfg_.rope_theta, cfg_.rms_eps,
                stream_main_, d_pos_start, d_idx_scores_, scores_stride);
        }
        q4k::linear_forward(L.wq, d_cur, d_x_q8_, d_attn_qfull_, M, stream_main_);
        q4k::linear_forward(L.wk, d_cur, d_x_q8_, d_attn_k_, M, stream_main_);
        q4k::linear_forward(L.wv, d_cur, d_x_q8_, d_attn_v_, M, stream_main_);
        q4k::attn_q_split_norm_rope(
            d_attn_qfull_, (const float*)L.attn_q_norm.ptr, d_attn_q_, d_attn_gate_,
            M, pos_start, cfg_.n_heads, cfg_.head_dim, cfg_.rope_dims, cfg_.rope_theta, cfg_.rms_eps,
            stream_main_, d_pos_start);
        q4k::attn_kv_norm_rope_store_i8(
            d_attn_k_, d_attn_v_, (const float*)L.attn_k_norm.ptr,
            k_cache, k_scale, v_cache, v_scale,
            M, pos_start, cfg_.n_kv_heads, cfg_.head_dim, cfg_.rope_dims, cfg_.rope_theta, cfg_.rms_eps,
            stream_main_, d_pos_start);
    }

    bool wo_fp = (L.wo.type == GGML_TYPE_F32 || L.wo.type == GGML_TYPE_F16 || L.wo.type == GGML_TYPE_BF16);
    q4k::attn_gqa_gated_i8(
        d_attn_q_, k_cache, k_scale, v_cache, v_scale, d_attn_gate_,
        sel_ptr, top_k_blocks, cfg_.indexer_kpool, wo_fp ? d_attn_out_ : nullptr,
        M, pos_start, cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim, stream_main_, d_pos_start,
        wo_fp ? nullptr : d_x_q8_);

    q4k::linear_forward(L.wo, wo_fp ? d_attn_out_ : nullptr, d_x_q8_, d_out, M, stream_main_);
}

void Qwen4Model::emit_layer_moe(int il, const float* d_cur, float* d_out, int M,
                                bool parallel_dag, bool fuse_next_hc_norm, int next_il) {
    const auto& L = layers_[il];
    int max_g = M * cfg_.n_experts_used;
    DeviceTensor sh_g_w = L.ffn_gate_inp_shexp;
    sh_g_w.ne1 = 1;
    bool fused_sh_q8 = (L.ffn_gate_shexp.type == GGML_TYPE_Q8_0 &&
                        L.ffn_up_shexp.type   == GGML_TYPE_Q8_0 &&
                        L.ffn_down_shexp.type == GGML_TYPE_Q8_0 &&
                        cfg_.shexp_inter == 512);

    auto emit_shexp_on = [&](cudaStream_t st) {
        if (fused_sh_q8) {
            // 256-CTA 170-SM Shared Expert Pair (~5 us total vs 14.5-22.7 us -> 100% hidden behind Routed MoE!)
            q4k::shexp_gate_up_silu_f32_q8_0(L.ffn_gate_shexp, L.ffn_up_shexp, d_x_q8_, d_sh_gate_, M, st);
            q4k::shexp_down_from_f32_q8_0(L.ffn_down_shexp, d_sh_gate_, d_sh_out_, M, st);
        } else {
            q4k::linear_forward(L.ffn_gate_shexp, d_cur, d_x_q8_, d_sh_gate_, M, st);
            q4k::linear_forward(L.ffn_up_shexp,   d_cur, d_x_q8_, d_sh_up_,   M, st);
            q4k::silu_mul_q8(d_sh_gate_, d_sh_up_, d_sh_inter_q8_, M * cfg_.shexp_inter, st);
            q4k::linear_forward(L.ffn_down_shexp, nullptr, d_sh_inter_q8_, d_sh_out_, M, st);
        }
    };

    // 2-way parallel fork (shexp_scalar fused into CTA 256 of router -> DELETES 40 smalln launches + 40 stream_aux2_ joins!):
    //   stream_main_: 257-CTA LDG.256 router (+shexp_scalar!) -> 512-CTA SOA MoE GateUp -> quant -> 512-CTA SOA MoE Down
    //   stream_aux1_: 256-CTA SOA shexp_gate_up -> shexp_down
    bool fuse_sh_sc = (L.ffn_gate_inp.type == GGML_TYPE_F32 && sh_g_w.type == GGML_TYPE_F32 &&
                       cfg_.n_experts == 256 && cfg_.hidden_size == 2048 && M <= 8);
    if (parallel_dag) {
        CUDA_CHECK(cudaEventRecord(ev_fork1_, stream_main_));
        CUDA_CHECK(cudaStreamWaitEvent(stream_aux1_, ev_fork1_, 0));
        if (!fuse_sh_sc) CUDA_CHECK(cudaStreamWaitEvent(stream_aux2_, ev_fork1_, 0));

        // Branch B: Shared Expert
        emit_shexp_on(stream_aux1_);
        CUDA_CHECK(cudaEventRecord(ev_join1_, stream_aux1_));

        // Branch C: Shared Expert scalar gate (only if not fused into router!)
        if (!fuse_sh_sc) {
            q4k::linear_forward(sh_g_w, d_cur, nullptr, d_sh_scalar_, M, stream_aux2_);
            CUDA_CHECK(cudaEventRecord(ev_join2_, stream_aux2_));
        }

        // Branch A: Routed MoE (100% Pure-VRAM contiguous + Fused 257-CTA LDG.256 Router+TopK+GroupBuild+shexp_scalar!)
        if (L.ffn_gate_inp.type == GGML_TYPE_F32 && cfg_.n_experts == 256 && cfg_.hidden_size == 2048 && M <= 8) {
            q4k::moe_router_f32_topk_build_groups(L.ffn_gate_inp, d_cur, d_router_log_, L.routed_exps,
                                                  d_groups_, d_n_groups_, M, cfg_.n_experts, cfg_.n_experts_used, stream_main_,
                                                  fuse_sh_sc ? (const float*)sh_g_w.ptr : nullptr,
                                                  fuse_sh_sc ? d_sh_scalar_ : nullptr);
        } else {
            q4k::linear_forward(L.ffn_gate_inp, d_cur, nullptr, d_router_log_, M, stream_main_);
            q4k::moe_router_topk_and_build_groups(d_router_log_, L.routed_exps, d_groups_, d_n_groups_,
                                                  M, cfg_.n_experts, cfg_.n_experts_used, stream_main_);
        }
        bool gu_soa = L.routed_exps.gate_is_soa && L.routed_exps.up_is_soa;
        q4k::moe_gate_up_silu_f32(d_groups_, max_g, d_n_groups_, d_x_q8_, d_moe_inter_f32_,
                                  cfg_.hidden_size, cfg_.moe_inter, stream_main_,
                                  L.routed_exps.gate_type, L.routed_exps.up_type, gu_soa);
        q4k::quantize_moe_inter_f32_to_q8_1(d_groups_, max_g, d_n_groups_, d_moe_inter_f32_, d_moe_inter_q8_,
                                            max_g, cfg_.moe_inter, stream_main_);
        q4k::moe_down_part_from_q8(d_groups_, max_g, d_n_groups_, d_moe_inter_q8_, d_moe_part_,
                                   cfg_.moe_inter, cfg_.hidden_size, cfg_.n_experts_used, stream_main_,
                                   L.routed_exps.down_type, L.routed_exps.down_is_soa);

        CUDA_CHECK(cudaStreamWaitEvent(stream_main_, ev_join1_, 0));
        if (!fuse_sh_sc) CUDA_CHECK(cudaStreamWaitEvent(stream_main_, ev_join2_, 0));
    } else {
        if (L.ffn_gate_inp.type == GGML_TYPE_F32 && cfg_.n_experts == 256 && cfg_.hidden_size == 2048 && M <= 8) {
            q4k::moe_router_f32_topk_build_groups(L.ffn_gate_inp, d_cur, d_router_log_, L.routed_exps,
                                                  d_groups_, d_n_groups_, M, cfg_.n_experts, cfg_.n_experts_used, stream_main_,
                                                  fuse_sh_sc ? (const float*)sh_g_w.ptr : nullptr,
                                                  fuse_sh_sc ? d_sh_scalar_ : nullptr);
        } else {
            q4k::linear_forward(L.ffn_gate_inp, d_cur, nullptr, d_router_log_, M, stream_main_);
            q4k::moe_router_topk_and_build_groups(d_router_log_, L.routed_exps, d_groups_, d_n_groups_,
                                                  M, cfg_.n_experts, cfg_.n_experts_used, stream_main_);
        }
        emit_shexp_on(stream_main_);
        if (!fuse_sh_sc) q4k::linear_forward(sh_g_w, d_cur, nullptr, d_sh_scalar_, M, stream_main_);
        bool gu_soa = L.routed_exps.gate_is_soa && L.routed_exps.up_is_soa;
        q4k::moe_gate_up_silu_f32(d_groups_, max_g, d_n_groups_, d_x_q8_, d_moe_inter_f32_,
                                  cfg_.hidden_size, cfg_.moe_inter, stream_main_,
                                  L.routed_exps.gate_type, L.routed_exps.up_type, gu_soa);
        q4k::quantize_moe_inter_f32_to_q8_1(d_groups_, max_g, d_n_groups_, d_moe_inter_f32_, d_moe_inter_q8_,
                                            max_g, cfg_.moe_inter, stream_main_);
        q4k::moe_down_part_from_q8(d_groups_, max_g, d_n_groups_, d_moe_inter_q8_, d_moe_part_,
                                   cfg_.moe_inter, cfg_.hidden_size, cfg_.n_experts_used, stream_main_,
                                   L.routed_exps.down_type, L.routed_exps.down_is_soa);
    }

    // Fused Epilogue: combine MoE + Shared Expert + Next Layer HC Post-Combine + RMSNorm + Q8_1!
    if (fuse_next_hc_norm && next_il >= 0) {
        q4k::moe_reduce_shexp_hc_rmsnorm_q8(
            d_moe_part_, d_sh_out_, d_sh_scalar_,
            d_res_hc_, d_inject_, (const float*)layers_[next_il].hc_attn_norm.ptr,
            d_xn_, d_x_q8_,
            M, cfg_.hc_count, cfg_.hidden_size, cfg_.n_experts_used, cfg_.rms_eps, stream_main_);
    } else {
        q4k::moe_reduce_shexp(d_moe_part_, d_sh_out_, d_sh_scalar_,
                              d_out, M, cfg_.hidden_size, cfg_.n_experts_used, stream_main_);
    }
}

void Qwen4Model::emit_full_trunk_body(int M, int pos_start, const int32_t* d_pos_ptr,
                                      bool only_last_logits, bool save_replay_trace,
                                      bool need_logits, bool run_argmax, bool snapshot_first,
                                      bool capture_dflash, bool parallel_dag) {
    // 0. Zero-Copy Double-Buffered GDN State: GDN reads buf[gdn_state_buf_] & writes buf[gdn_state_buf_^1]!
    // Eliminates the 62.9 MB (125.8 MB R+W) d_gdn_state_ snapshot memcpy completely! Only copy tiny 294 KB PLE conv state!
    bool split_gdn_io = (snapshot_first && d_gdn_state_snap_ != nullptr);
    if (snapshot_first && d_ple_conv_state_snap_) {
        CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_state_snap_, d_ple_conv_state_,
                                   (size_t)9 * 8192 * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream_main_));
    }

    // 1. GPU Token Embedding + History Update + HC Broadcast (0 CPU work!)
    double te0 = profile_active_ ? now_ms() : 0.0;
    q4k::tok_embd_hc_broadcast(tok_embd_w_, d_tok_ids_, d_tok_history_, d_pos_dev_,
                               d_res_hc_, nullptr, M, cfg_.hc_count, cfg_.hidden_size, cfg_.vocab_size, stream_main_);

    // 2. GPU Engram/PLE n-gram lookup (0 CPU work when Engram is in VRAM!)
    if (cfg_.has_engram && cfg_.engram_in_vram) {
        q4k::ple_engram_lookup_gpu(
            d_ple_table_, d_tok_history_, d_pos_dev_,
            d_ple_multipliers_, d_ple_head_offsets_, d_ple_head_vocab_sz_,
            d_ple_embd_, M, cfg_.ple_ngram_size, cfg_.ple_heads_per_ngram,
            cfg_.ple_n_heads, cfg_.ple_head_dim, cfg_.ple_eos_id, stream_main_);
    }
    if (profile_active_) {
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        prof_.embd_ple_ms += (now_ms() - te0);
    }

    // 3. All 40 Trunk Layers with Fused Epilogues & Concurrent Multi-Stream DAG!
    bool next_already_normed = false;
    for (int il = 0; il < cfg_.n_layers_trunk; ++il) {
        const auto& L = layers_[il];

        if (L.is_ple) {
            double tp0 = profile_active_ ? now_ms() : 0.0;
            if (parallel_dag) {
                CUDA_CHECK(cudaEventRecord(ev_fork1_, stream_main_));
                CUDA_CHECK(cudaStreamWaitEvent(stream_aux1_, ev_fork1_, 0));
                CUDA_CHECK(cudaStreamWaitEvent(stream_aux2_, ev_fork1_, 0));

                q4k::linear_forward(L.ple_key, d_ple_embd_, nullptr, d_ple_key_, M, stream_main_);
                q4k::rmsnorm_grouped(d_ple_key_, (const float*)L.ple_norm_key.ptr, d_ple_key_,
                                     M, cfg_.hc_count, cfg_.hidden_size, cfg_.rms_eps, stream_main_);

                q4k::linear_forward(L.ple_value, d_ple_embd_, nullptr, d_ple_val_, M, stream_aux1_);
                CUDA_CHECK(cudaEventRecord(ev_join1_, stream_aux1_));

                q4k::rmsnorm_grouped(d_res_hc_, (const float*)L.ple_norm_query.ptr, d_ple_q_,
                                     M, cfg_.hc_count, cfg_.hidden_size, cfg_.rms_eps, stream_aux2_);
                CUDA_CHECK(cudaEventRecord(ev_join2_, stream_aux2_));

                CUDA_CHECK(cudaStreamWaitEvent(stream_main_, ev_join1_, 0));
                CUDA_CHECK(cudaStreamWaitEvent(stream_main_, ev_join2_, 0));
            } else {
                q4k::linear_forward(L.ple_key,   d_ple_embd_, nullptr, d_ple_key_, M, stream_main_);
                q4k::linear_forward(L.ple_value, d_ple_embd_, nullptr, d_ple_val_, M, stream_main_);
                q4k::rmsnorm_grouped(d_ple_key_, (const float*)L.ple_norm_key.ptr, d_ple_key_,
                                     M, cfg_.hc_count, cfg_.hidden_size, cfg_.rms_eps, stream_main_);
                q4k::rmsnorm_grouped(d_res_hc_,  (const float*)L.ple_norm_query.ptr, d_ple_q_,
                                     M, cfg_.hc_count, cfg_.hidden_size, cfg_.rms_eps, stream_main_);
            }
            q4k::ple_gate_value(d_ple_key_, d_ple_q_, d_ple_val_, d_ple_gated_,
                                M, cfg_.hc_count, cfg_.hidden_size, stream_main_);
            q4k::rmsnorm_grouped(d_ple_gated_, (const float*)L.ple_norm_conv.ptr, d_xn_,
                                 M, cfg_.hc_count, cfg_.hidden_size, cfg_.rms_eps, stream_main_);
            if (save_replay_trace && d_trace_ple_normed_) {
                CUDA_CHECK(cudaMemcpyAsync(d_trace_ple_normed_, d_xn_, (size_t)M * cfg_.hc_dim * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream_main_));
            }
            q4k::ple_dilated_conv_silu_add(
                d_xn_, d_ple_gated_, (const half*)L.ple_conv1d.ptr,
                d_ple_conv_state_, d_res_hc_,
                M, cfg_.hc_dim, cfg_.ple_conv_k, cfg_.ple_ngram_size, stream_main_);
            if (profile_active_) {
                CUDA_CHECK(cudaStreamSynchronize(stream_main_));
                prof_.embd_ple_ms += (now_ms() - tp0);
            }
        }

        double th0 = profile_active_ ? now_ms() : 0.0;
        emit_hc_mix(d_res_hc_, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_down,
                    L.hc_attn_inject, L.hc_attn_up, d_cur_, d_inject_, M,
                    nullptr, nullptr, /*already_normed_q8=*/next_already_normed);
        next_already_normed = false;
        if (profile_active_) {
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            prof_.hc_ms += (now_ms() - th0);
        }

        if (capture_dflash && dflash_ && d_dflash_feats_) {
            int tap = dflash_->target_tap_index(il);
            if (tap >= 0) dflash_->capture_feature(d_cur_, d_dflash_feats_, M, tap, stream_main_);
        }

        double ta0 = profile_active_ ? now_ms() : 0.0;
        if (L.is_recurrent) {
            emit_layer_delta_net(il, d_cur_, d_block_out_, M, save_replay_trace, parallel_dag, split_gdn_io);
        } else {
            emit_layer_full_attn(il, d_cur_, d_block_out_, M, pos_start, d_pos_ptr, parallel_dag);
        }
        if (profile_active_) {
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            prof_.attn_gdn_ms += (now_ms() - ta0);
        }

        double th1 = profile_active_ ? now_ms() : 0.0;
        emit_hc_mix(d_res_hc_, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_down,
                    L.hc_ffn_inject, L.hc_ffn_up, d_cur_, d_inject_, M,
                    d_block_out_, d_inject_, /*already_normed_q8=*/false);
        if (profile_active_) {
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            prof_.hc_ms += (now_ms() - th1);
        }

        double tm0 = profile_active_ ? now_ms() : 0.0;
        bool fuse_next = (il + 1 < cfg_.n_layers_trunk) && !layers_[il + 1].is_ple;
        emit_layer_moe(il, d_cur_, d_block_out_, M, parallel_dag, fuse_next, fuse_next ? (il + 1) : -1);
        if (fuse_next) {
            next_already_normed = true;
        } else {
            q4k::hc_post_combine(d_res_hc_, d_block_out_, d_inject_,
                                 M, cfg_.hc_count, cfg_.hidden_size, stream_main_);
        }
        if (profile_active_) {
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            prof_.moe_ms += (now_ms() - tm0);
        }
    }

    // 4. Output HC + LM Head + Optional Argmax (ALL INSIDE THE SAME CUDA GRAPH!)
    if (need_logits) {
        double tl0 = profile_active_ ? now_ms() : 0.0;
        float* hc_in = only_last_logits ? (d_res_hc_ + (size_t)(M - 1) * cfg_.hc_dim) : d_res_hc_;
        int M_out = only_last_logits ? 1 : M;
        DeviceTensor empty_t;
        emit_hc_mix(hc_in, hc_head_norm_, empty_t, hc_head_down_, empty_t, hc_head_up_,
                    d_cur_, nullptr, M_out);
        if (run_argmax && output_w_.is_soa && output_w_.type == GGML_TYPE_Q6_K && M_out <= 8) {
            q4k::lmhead_q6k_soa_argmax(output_w_, d_x_q8_, d_argmax_, M_out, stream_main_);
            CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_, (size_t)M_out * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_main_));
        } else {
            q4k::linear_forward(output_w_, d_cur_, d_x_q8_, d_logits_, M_out, stream_main_);
            if (run_argmax) {
                q4k::argmax_f32(d_logits_, d_argmax_, M_out, cfg_.vocab_size, stream_main_);
                CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_, (size_t)M_out * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream_main_));
            }
        }
        if (profile_active_) {
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            prof_.lm_head_ms += (now_ms() - tl0);
        }
    }
}

void Qwen4Model::forward_trunk(const std::vector<int32_t>& tokens,
                               int pos_start,
                               bool only_last_logits,
                               bool save_replay_trace,
                               bool need_logits,
                               bool run_argmax,
                               bool snapshot_first,
                               bool tokens_already_on_gpu) {
    int M = (int)tokens.size();
    if (M <= 0 || M > MAX_BATCH) {
        std::fprintf(stderr, "[qwen4-5090] Invalid batch M=%d\n", M);
        std::abort();
    }
    if (profile_active_) prof_.n_calls++;

    // Upload tiny 4..32-byte token IDs & pos via pinned ring slot (never races with queued prefill chunks!)
    int slot = pin_slot_;
    pin_slot_ = (pin_slot_ + 1) & (PIN_RING - 1);
    if (!tokens_already_on_gpu) {
        int32_t* h_tok_slot = h_tok_ids_pin_ + (size_t)slot * MAX_BATCH;
        std::memcpy(h_tok_slot, tokens.data(), (size_t)M * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, h_tok_slot, (size_t)M * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_main_));
    }
    h_pos_pin_[slot] = pos_start;
    CUDA_CHECK(cudaMemcpyAsync(d_pos_dev_, h_pos_pin_ + slot, sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_main_));

    // Host fallback for Engram ONLY if VRAM was too small to hold the 10.73 GiB Engram table
    if (cfg_.has_engram && !cfg_.engram_in_vram) {
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        compute_ple_embeddings_host(tokens, pos_start, h_ple_pin_);
        CUDA_CHECK(cudaMemcpyAsync(d_ple_embd_, h_ple_pin_, (size_t)M * cfg_.hidden_size * sizeof(float),
                                   cudaMemcpyHostToDevice, stream_main_));
    }

    bool can_graph = !profile_active_ && (pos_start + M <= cfg_.indexer_budget);
    bool capture_dflash = (dflash_ != nullptr && d_dflash_feats_ != nullptr);

    if (can_graph) {
        uint32_t gkey = (uint32_t)M
                      | ((only_last_logits  ? 1u : 0u) << 4)
                      | ((save_replay_trace ? 1u : 0u) << 5)
                      | ((need_logits       ? 1u : 0u) << 6)
                      | ((run_argmax        ? 1u : 0u) << 7)
                      | ((snapshot_first    ? 1u : 0u) << 8)
                      | ((capture_dflash    ? 1u : 0u) << 9)
                      | ((cfg_.has_engram   ? 1u : 0u) << 10)
                      | ((uint32_t)(gdn_state_buf_ & 1) << 11);
        auto it = trunk_graphs_.find(gkey);
        if (it == trunk_graphs_.end()) {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            CUDA_CHECK(cudaStreamBeginCapture(stream_main_, cudaStreamCaptureModeThreadLocal));
            emit_full_trunk_body(M, pos_start, d_pos_dev_,
                                 only_last_logits, save_replay_trace,
                                 need_logits, run_argmax, snapshot_first,
                                 capture_dflash, /*parallel_dag=*/true);
            CUDA_CHECK(cudaStreamEndCapture(stream_main_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            it = trunk_graphs_.emplace(gkey, exec).first;
        }
        CUDA_CHECK(cudaGraphLaunch(it->second, stream_main_));
    } else {
        emit_full_trunk_body(M, pos_start, nullptr,
                             only_last_logits, save_replay_trace,
                             need_logits, run_argmax, snapshot_first,
                             capture_dflash, /*parallel_dag=*/!profile_active_);
    }
}

void Qwen4Model::restore_and_replay_recurrent_states(int n_accept, int src_buf, cudaStream_t stream) {
    if (n_accept <= 0 || !d_gdn_state_snap_) return;
    cudaStream_t st = stream ? stream : stream_main_;
    const float* s_src = (src_buf == 0) ? d_gdn_state_      : d_gdn_state_snap_;
    float*       s_dst = (src_buf == 0) ? d_gdn_state_snap_ : d_gdn_state_;
    const float* c_src = (src_buf == 0) ? d_gdn_conv_state_      : d_gdn_conv_state_snap_;
    float*       c_dst = (src_buf == 0) ? d_gdn_conv_state_snap_ : d_gdn_conv_state_;

    auto emit_replay = [&](cudaStream_t s) {
        // 1. ALL 30 Gated DeltaNet layers restored + replayed in 2 fused multi-layer launches (src_buf -> src_buf^1!)
        q4k::gdn_restore_replay_all_layers(
            s_src, s_dst,
            c_src, c_dst,
            d_trace_qkv_pre_, d_trace_q_, d_trace_k_, d_trace_v_, d_trace_g_, d_trace_b_,
            n_recr_layers_, MAX_BATCH, n_accept, s);

        // 2. Layer-1 PLE dilated conv restore + replay (294 KB)
        if (cfg_.has_engram && cfg_.ple_layer >= 0 && layers_[cfg_.ple_layer].is_ple) {
            CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_state_, d_ple_conv_state_snap_,
                                       (size_t)9 * 8192 * sizeof(float),
                                       cudaMemcpyDeviceToDevice, s));
            q4k::ple_dilated_conv_silu_add(
                d_trace_ple_normed_, d_ple_gated_,
                (const half*)layers_[cfg_.ple_layer].ple_conv1d.ptr,
                d_ple_conv_state_, d_xn_,
                n_accept, cfg_.hc_dim, cfg_.ple_conv_k, cfg_.ple_ngram_size, s);
        }
    };

    if (!profile_active_) {
        int rkey = (n_accept << 1) | (src_buf & 1);
        auto it = replay_graphs_.find(rkey);
        if (it == replay_graphs_.end()) {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            emit_replay(st);
            CUDA_CHECK(cudaStreamEndCapture(st, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            it = replay_graphs_.emplace(rkey, exec).first;
        }
        CUDA_CHECK(cudaGraphLaunch(it->second, st));
    } else {
        emit_replay(st);
    }
}

std::vector<int32_t> Qwen4Model::generate(const std::vector<int32_t>& prompt_tokens,
                                          const GenerateOptions& opts,
                                          GenerateStats& stats) {
    stats = GenerateStats{};
    stats.prompt_tokens = (int)prompt_tokens.size();
    reset_state();

    bool saved_engram = cfg_.has_engram;
    if (!opts.use_engram) cfg_.has_engram = false;

    std::mt19937 rng(42);
    std::vector<float> h_logits;
    bool is_greedy = (opts.temperature <= 1e-5f);
    if (!is_greedy) h_logits.resize(cfg_.vocab_size);

    bool do_dflash = (opts.use_dflash && dflash_ != nullptr && is_greedy);

    // 1. PREFILL (chunked by MAX_BATCH = 8)
    double t_pf0 = now_ms();
    int pos = 0;
    int n_prompt = (int)prompt_tokens.size();
    while (pos < n_prompt) {
        int chunk = std::min(MAX_BATCH, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        std::vector<int32_t> sub(prompt_tokens.begin() + pos, prompt_tokens.begin() + pos + chunk);
        forward_trunk(sub, pos,
                      /*only_last_logits=*/true,
                      /*save_replay_trace=*/false,
                      /*need_logits=*/is_last,
                      /*run_argmax=*/(is_last && is_greedy),
                      /*snapshot_first=*/false,
                      /*tokens_already_on_gpu=*/false);
        if (do_dflash) {
            dflash_->inject(d_dflash_feats_, pos, chunk, stream_main_, stream_aux1_);
        }
        pos += chunk;
    }

    int32_t next_tok = 0;
    if (is_greedy) {
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        next_tok = h_argmax_pin_[0];
    } else {
        CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), d_logits_, (size_t)cfg_.vocab_size * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_main_));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        next_tok = sample_logits_host(h_logits.data(), cfg_.vocab_size, opts.temperature, opts.top_k, opts.top_p, rng);
    }
    stats.prefill_ms = now_ms() - t_pf0;

    // 2. DECODE LOOP
    prof_.reset();
    profile_active_ = opts.profile;
    double t_dec0 = now_ms();
    std::vector<int32_t> generated;
    generated.reserve(opts.max_tokens);

    auto emit_tok = [&](int32_t t) -> bool {
        if (t == tok_.eos_id() || t == tok_.im_end_id()) return false;
        generated.push_back(t);
        if (opts.stream_stdout) {
            std::string s = tok_.decode_token(t);
            std::fwrite(s.data(), 1, s.size(), stdout);
            std::fflush(stdout);
        }
        return true;
    };

    if (!emit_tok(next_tok)) {
        stats.decode_ms = now_ms() - t_dec0;
        stats.gen_tokens = (int)generated.size();
        cfg_.has_engram = saved_engram;
        return generated;
    }

    int draft_k = do_dflash ? std::min(dflash_->config().block_size - 1, std::max(1, opts.draft_k)) : 0;
    std::vector<int32_t> one_tok(1);
    std::vector<int32_t> drafted;
    std::vector<int32_t> verify_toks;
    verify_toks.reserve(MAX_BATCH);
    bool replay_in_flight = false;

    while ((int)generated.size() < opts.max_tokens && pos + draft_k + 2 < max_ctx_) {
        if (!do_dflash) {
            // --- PURE-VRAM 1-GRAPH M=1 DECODE (0 CPU WORK, 1 4-BYTE SYNC!) ---
            one_tok[0] = next_tok;
            forward_trunk(one_tok, pos,
                          /*only_last_logits=*/true,
                          /*save_replay_trace=*/false,
                          /*need_logits=*/true,
                          /*run_argmax=*/is_greedy,
                          /*snapshot_first=*/false,
                          /*tokens_already_on_gpu=*/false);
            pos += 1;
            if (is_greedy) {
                CUDA_CHECK(cudaStreamSynchronize(stream_main_));
                next_tok = h_argmax_pin_[0];
            } else {
                CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), d_logits_, (size_t)cfg_.vocab_size * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream_main_));
                CUDA_CHECK(cudaStreamSynchronize(stream_main_));
                next_tok = sample_logits_host(h_logits.data(), cfg_.vocab_size, opts.temperature, opts.top_k, opts.top_p, rng);
            }
            if (!emit_tok(next_tok)) break;
        } else {
            // --- 100% GPU DFLASH2 SPECULATIVE DECODE (OVERLAPPED REPLAY + 0 CPU COMPUTE!) ---
            double td0 = profile_active_ ? now_ms() : 0.0;
            dflash_->propose(next_tok, pos, draft_k, opts.dflash_min_conf,
                             output_w_, tok_embd_w_, d_logits_,
                             d_tok_ids_, // writes [anchor, d0..d_{cur_k-1}] straight into GPU d_tok_ids_!
                             drafted, stream_main_, stream_aux1_);
            if (profile_active_) prof_.dflash_ms += (now_ms() - td0);

            int cur_k = (int)drafted.size();
            verify_toks.clear();
            verify_toks.push_back(next_tok);
            for (int32_t dt : drafted) verify_toks.push_back(dt);
            int M_v = (int)verify_toks.size();

            // Wait for any overlapped replay on stream_aux2_ (already completed during propose!)
            if (replay_in_flight) {
                CUDA_CHECK(cudaStreamWaitEvent(stream_main_, ev_fork2_, 0));
                replay_in_flight = false;
            }

            // Verify ALL (cur_k + 1) tokens in ONE concurrent-DAG CUDA Graph (snapshot + 40L + LMHead + argmax)!
            // Tokens are ALREADY in GPU d_tok_ids_ (zero H2D token copy)!
            forward_trunk(verify_toks, pos,
                          /*only_last_logits=*/false,
                          /*save_replay_trace=*/true,
                          /*need_logits=*/true,
                          /*run_argmax=*/true,
                          /*snapshot_first=*/true,
                          /*tokens_already_on_gpu=*/true);
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));

            int n_accept = 0;
            for (int d = 0; d < cur_k; ++d) {
                if (h_argmax_pin_[d] == verify_toks[d + 1]) n_accept++;
                else break;
            }
            stats.spec_steps++;
            stats.spec_drafted  += cur_k;
            stats.spec_accepted += n_accept;

            int32_t bonus_tok = h_argmax_pin_[n_accept];
            bool stopped = false;
            for (int d = 0; d < n_accept; ++d) {
                if ((int)generated.size() >= opts.max_tokens) { stopped = true; break; }
                if (!emit_tok(verify_toks[d + 1])) { stopped = true; break; }
            }
            if (!stopped && (int)generated.size() < opts.max_tokens) {
                if (!emit_tok(bonus_tok)) stopped = true;
            }

            int committed = n_accept + 1;
            if (!stopped) {
                double tr0 = profile_active_ ? now_ms() : 0.0;
                int prev_buf = gdn_state_buf_;
                // Both branches land the clean post-commit state in prev_buf ^ 1 (0-copy ping-pong!)
                if (committed < M_v) {
                    // Overlap trunk state replay (prev_buf -> prev_buf^1) on stream_aux2_ with DFlash2 inject+propose!
                    if (!profile_active_) {
                        restore_and_replay_recurrent_states(committed, prev_buf, stream_aux2_);
                        CUDA_CHECK(cudaEventRecord(ev_fork2_, stream_aux2_));
                        replay_in_flight = true;
                    } else {
                        restore_and_replay_recurrent_states(committed, prev_buf, stream_main_);
                    }
                    if (!cfg_.engram_in_vram) tok_history_host_.resize(pos + committed);
                }
                gdn_state_buf_ = prev_buf ^ 1;
                if (profile_active_) {
                    CUDA_CHECK(cudaStreamSynchronize(stream_main_));
                    prof_.replay_ms += (now_ms() - tr0);
                }
                double ti0 = profile_active_ ? now_ms() : 0.0;
                dflash_->inject(d_dflash_feats_, pos, committed, stream_main_, stream_aux1_);
                if (profile_active_) {
                    CUDA_CHECK(cudaStreamSynchronize(stream_main_));
                    prof_.dflash_ms += (now_ms() - ti0);
                }
            }
            if (stopped) break;

            pos += committed;
            next_tok = bonus_tok;
        }
    }
    if (replay_in_flight) {
        CUDA_CHECK(cudaStreamSynchronize(stream_aux2_));
        replay_in_flight = false;
    }

    CUDA_CHECK(cudaStreamSynchronize(stream_main_));
    profile_active_ = false;
    stats.decode_ms = now_ms() - t_dec0;
    stats.gen_tokens = (int)generated.size();
    stats.profile = prof_;
    cfg_.has_engram = saved_engram;
    return generated;
}
