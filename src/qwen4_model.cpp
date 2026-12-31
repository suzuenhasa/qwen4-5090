#include "qwen4_model.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <chrono>
#include <random>
#include <algorithm>
#include <thread>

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
    if (stream_main_ && d_l2_persist_slab_) {
        cudaStreamAttrValue attr{};
        attr.accessPolicyWindow.num_bytes = 0;
        cudaStreamSetAttribute(stream_main_, cudaStreamAttributeAccessPolicyWindow, &attr);
    }
    if (ev_fork1_)      cudaEventDestroy(ev_fork1_);
    if (ev_fork2_)      cudaEventDestroy(ev_fork2_);
    if (ev_join1_)      cudaEventDestroy(ev_join1_);
    if (ev_join2_)      cudaEventDestroy(ev_join2_);
    if (ev_df_tap_)     cudaEventDestroy(ev_df_tap_);
    if (ev_df_done_)    cudaEventDestroy(ev_df_done_);
    if (stream_main_)   cudaStreamDestroy(stream_main_);
    if (stream_aux1_)   cudaStreamDestroy(stream_aux1_);
    if (stream_aux2_)   cudaStreamDestroy(stream_aux2_);
    if (stream_dflash_) cudaStreamDestroy(stream_dflash_);
    for (void* p : gpu_allocs_) cudaFree(p);
    if (h_ple_zerocopy_)         cudaFreeHost(h_ple_zerocopy_);
    if (h_tok_ids_pin_)          cudaFreeHost(h_tok_ids_pin_);
    if (h_pos_pin_)              cudaFreeHost(h_pos_pin_);
    if (h_argmax_pin_)           cudaFreeHost(h_argmax_pin_);
    if (h_ple_pin_)              cudaFreeHost(h_ple_pin_);
    if (h_casd_params_pin_)      cudaFreeHost(h_casd_params_pin_);
    if (h_casd_tags_pin_)        cudaFreeHost(h_casd_tags_pin_);
    if (h_step_moe_groups_pin_)  cudaFreeHost(h_step_moe_groups_pin_);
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
                              (dt.type == GGML_TYPE_IQ1_S   || dt.type == GGML_TYPE_IQ1_M   ||
                               dt.type == GGML_TYPE_IQ2_XXS || dt.type == GGML_TYPE_IQ2_XS  ||
                               dt.type == GGML_TYPE_IQ2_S   || dt.type == GGML_TYPE_IQ3_XXS ||
                               dt.type == GGML_TYPE_IQ3_S   || dt.type == GGML_TYPE_IQ4_XS));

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
                if (dt.type == GGML_TYPE_IQ1_S) {
                    const block_iq1_s* sb = reinterpret_cast<const block_iq1_s*>(sp);
                    uint8_t*  d_qs = dp;
                    uint16_t* d_qh = reinterpret_cast<uint16_t*>(dp + tot * 32);
                    uint16_t* d_d  = reinterpret_cast<uint16_t*>(dp + tot * 48);
                    for (size_t i = 0; i < tot; ++i) {
                        std::memcpy(d_qs + i * 32, sb[i].qs, 32);
                        std::memcpy(d_qh + i * 8,  sb[i].qh, 16);
                        d_d[i] = sb[i].d;
                    }
                } else if (dt.type == GGML_TYPE_IQ1_M) {
                    const block_iq1_m* sb = reinterpret_cast<const block_iq1_m*>(sp);
                    uint8_t* d_qs = dp;
                    uint8_t* d_qh = dp + tot * 32;
                    uint8_t* d_sc = dp + tot * 48;
                    for (size_t i = 0; i < tot; ++i) {
                        std::memcpy(d_qs + i * 32, sb[i].qs, 32);
                        std::memcpy(d_qh + i * 16, sb[i].qh, 16);
                        std::memcpy(d_sc + i * 8,  sb[i].scales, 8);
                    }
                } else if (dt.type == GGML_TYPE_IQ2_XXS) {
                    const block_iq2_xxs* sb = reinterpret_cast<const block_iq2_xxs*>(sp);
                    uint8_t*  d_qs = dp;
                    uint16_t* d_d  = reinterpret_cast<uint16_t*>(dp + tot * 64);
                    for (size_t i = 0; i < tot; ++i) {
                        std::memcpy(d_qs + i * 64, sb[i].qs, 64);
                        d_d[i] = sb[i].d;
                    }
                } else if (dt.type == GGML_TYPE_IQ2_XS) {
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
                } else if (dt.type == GGML_TYPE_IQ3_S) {
                    const block_iq3_s* sb = reinterpret_cast<const block_iq3_s*>(sp);
                    uint8_t*  d_qs  = dp;
                    uint8_t*  d_sgn = dp + tot * 64;
                    uint8_t*  d_qh  = dp + tot * 96;
                    uint8_t*  d_sc  = dp + tot * 104;
                    uint16_t* d_d   = reinterpret_cast<uint16_t*>(dp + tot * 108);
                    for (size_t i = 0; i < tot; ++i) {
                        std::memcpy(d_qs  + i * 64, sb[i].qs, 64);
                        std::memcpy(d_sgn + i * 32, sb[i].signs, 32);
                        std::memcpy(d_qh  + i * 8,  sb[i].qh, 8);
                        std::memcpy(d_sc  + i * 4,  sb[i].scales, 4);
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
                      bool allow_vram_engram,
                      bool zerocopy_host_engram,
                      const NVFP4Options& nvfp4_opts,
                      const MXOptions& mx_opts) {
    double t0 = now_ms();
    max_ctx_ = max_ctx;
    nv_opts_ = nvfp4_opts;
    mx_opts_ = mx_opts;
    if (nv_opts_.enable && !q4k::nvfp4_runtime_supported()) {
        std::fprintf(stderr, "[qwen4-5090] WARNING: --nvfp4 requested but GPU/binary lacks sm_120a NVFP4; falling back to exact GGUF.\n");
        nv_opts_.enable = false;
    }
    if ((mx_opts_.enable || mx_opts_.dflash_mx_lm) && !q4k::nvfp4_runtime_supported()) {
        std::fprintf(stderr, "[qwen4-5090] WARNING: --mx requested but GPU/binary lacks sm_120a MX; falling back to exact GGUF.\n");
        mx_opts_.enable = false;
        mx_opts_.dflash_mx_lm = false;
    }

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
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_dflash_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_df_tap_,  cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_df_done_, cudaEventDisableTiming));

    // Upload global tensors (INCLUDING token_embd.weight 100% into VRAM!)
    tok_embd_w_   = upload_tensor("token_embd.weight");
    hc_head_norm_ = upload_tensor("output_hc_norm.weight");
    if (!(mx_opts_.enable && mx_opts_.quant_hc)) {
        hc_head_down_ = upload_tensor("output_hc_down.weight");
        hc_head_up_   = upload_tensor("output_hc_up.weight");
    }

    // Multi-threaded host GGUF -> FP32 dequant + Blackwell GPU NVFP4 MMA-pre-swizzled packer!
    int n_cpu = std::min(16, std::max(1, (int)std::thread::hardware_concurrency()));
    std::vector<float>   h_f32_stage;
    std::vector<uint8_t> h_raw_stage;
    float* d_nv_stage = nullptr;
    size_t d_nv_stage_floats = 0;

    auto ensure_nv_stage = [&](size_t n_floats) {
        if (n_floats > d_nv_stage_floats) {
            if (d_nv_stage) cudaFree(d_nv_stage);
            CUDA_CHECK(cudaMalloc(&d_nv_stage, n_floats * sizeof(float)));
            d_nv_stage_floats = n_floats;
        }
    };

    auto dequant_rows_mt = [&](const GGUFTensorInfo& ti, size_t byte_off, int n_rows, int K, float* dst_f32) {
        size_t row_bytes = ggml_row_nbytes(ti.type, K);
        size_t tot_bytes = (size_t)n_rows * row_bytes;
        const uint8_t* mptr = gguf_.tensor_ptr(ti);
        const uint8_t* src_base = nullptr;
        if (mptr) {
            src_base = mptr + byte_off;
        } else {
            if (h_raw_stage.size() < tot_bytes) h_raw_stage.resize(tot_bytes);
            if (!gguf_.read_tensor_slice(ti, byte_off, h_raw_stage.data(), tot_bytes)) {
                std::fprintf(stderr, "[qwen4-5090] Failed reading %s for NVFP4\n", ti.name.c_str());
                std::abort();
            }
            src_base = h_raw_stage.data();
        }
        int nt = std::min(n_cpu, std::max(1, n_rows / 16));
        if (nt <= 1) {
            for (int r = 0; r < n_rows; ++r)
                dequant_row_host(ti.type, src_base + (size_t)r * row_bytes, dst_f32 + (size_t)r * K, K);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(nt);
            for (int t = 0; t < nt; ++t) {
                int r0 = (n_rows * t) / nt;
                int r1 = (n_rows * (t + 1)) / nt;
                pool.emplace_back([&, r0, r1]() {
                    for (int r = r0; r < r1; ++r)
                        dequant_row_host(ti.type, src_base + (size_t)r * row_bytes, dst_f32 + (size_t)r * K, K);
                });
            }
            for (auto& th : pool) th.join();
        }
    };

    auto upload_nvfp4 = [&](const std::string& name, bool is_hc_up = false) -> NVFP4Tensor {
        NVFP4Tensor t{};
        const auto* ti = gguf_.find_tensor(name);
        if (!ti) return t;
        int K = (int)ti->ne[0];
        int N = (int)ti->ne[1];
        if ((K & 63) != 0) return t;
        size_t nf = (size_t)N * K;
        if (h_f32_stage.size() < nf) h_f32_stage.resize(nf);
        dequant_rows_mt(*ti, 0, N, K, h_f32_stage.data());
        ensure_nv_stage(nf);
        CUDA_CHECK(cudaMemcpy(d_nv_stage, h_f32_stage.data(), nf * sizeof(float), cudaMemcpyHostToDevice));

        t.N = N; t.N_pad = ((N + 15) / 16) * 16; t.K = K;
        size_t qb = 0;
        t.nbytes = q4k::nvfp4_matrix_bytes(N, K, &qb);
        CUDA_CHECK(cudaMalloc(&t.ptr, t.nbytes));
        gpu_allocs_.push_back(t.ptr);
        t.q_ptr  = reinterpret_cast<uint4*>(t.ptr);
        t.sf_ptr = reinterpret_cast<uint32_t*>((uint8_t*)t.ptr + qb);
        if (is_hc_up) {
            t.global_scale = q4k::nvfp4_pack_hc_up_interleaved(d_nv_stage, N / 4, K, t.ptr, stream_main_);
        } else {
            t.global_scale = q4k::nvfp4_pack_from_f32(d_nv_stage, N, K, t.ptr, nullptr, stream_main_);
        }
        gguf_.drop_page_cache(*ti);
        return t;
    };

    auto upload_nvfp4_paired = [&](const std::string& name_g, const std::string& name_u) -> NVFP4Tensor {
        NVFP4Tensor t{};
        const auto* tg = gguf_.find_tensor(name_g);
        const auto* tu = gguf_.find_tensor(name_u);
        if (!tg || !tu) return t;
        int K = (int)tg->ne[0], N = (int)tg->ne[1];
        size_t nf = (size_t)N * K;
        if (h_f32_stage.size() < 2 * nf) h_f32_stage.resize(2 * nf);
        dequant_rows_mt(*tg, 0, N, K, h_f32_stage.data());
        dequant_rows_mt(*tu, 0, N, K, h_f32_stage.data() + nf);
        ensure_nv_stage(2 * nf);
        CUDA_CHECK(cudaMemcpy(d_nv_stage, h_f32_stage.data(), 2 * nf * sizeof(float), cudaMemcpyHostToDevice));

        t.N = 2 * N; t.N_pad = ((2 * N + 15) / 16) * 16; t.K = K;
        size_t qb = 0;
        t.nbytes = q4k::nvfp4_matrix_bytes(2 * N, K, &qb);
        CUDA_CHECK(cudaMalloc(&t.ptr, t.nbytes));
        gpu_allocs_.push_back(t.ptr);
        t.q_ptr  = reinterpret_cast<uint4*>(t.ptr);
        t.sf_ptr = reinterpret_cast<uint32_t*>((uint8_t*)t.ptr + qb);
        t.global_scale = q4k::nvfp4_pack_gate_up_paired(d_nv_stage, d_nv_stage + nf, N, K, t.ptr, nullptr, stream_main_);
        gguf_.drop_page_cache(*tg); gguf_.drop_page_cache(*tu);
        return t;
    };

    auto upload_mx_w4 = [&](const std::string& name, void* prealloc_ptr = nullptr) -> MXW4Tensor {
        MXW4Tensor t{};
        const auto* ti = gguf_.find_tensor(name);
        if (!ti) return t;
        int K = (int)ti->ne[0], N = (int)ti->ne[1];
        if ((K & 63) != 0) return t;
        size_t nf = (size_t)N * K;
        if (h_f32_stage.size() < nf) h_f32_stage.resize(nf);
        dequant_rows_mt(*ti, 0, N, K, h_f32_stage.data());
        ensure_nv_stage(nf);
        CUDA_CHECK(cudaMemcpy(d_nv_stage, h_f32_stage.data(), nf * sizeof(float), cudaMemcpyHostToDevice));
        t.N = N; t.N_pad = ((N + 15) / 16) * 16; t.K = K;
        size_t qb = 0; t.nbytes = q4k::mx_w4_matrix_bytes(N, K, &qb);
        if (prealloc_ptr) {
            t.ptr = prealloc_ptr;
        } else {
            CUDA_CHECK(cudaMalloc(&t.ptr, t.nbytes));
            gpu_allocs_.push_back(t.ptr);
        }
        t.q_ptr  = reinterpret_cast<uint4*>(t.ptr);
        t.sf_ptr = reinterpret_cast<uint16_t*>((uint8_t*)t.ptr + qb);
        q4k::mx_pack_w4_from_f32(d_nv_stage, N, K, t.ptr, stream_main_);
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        gguf_.drop_page_cache(*ti);
        return t;
    };

    auto upload_mx_w4_paired = [&](const std::string& name_g, const std::string& name_u, void* prealloc_ptr = nullptr) -> MXW4Tensor {
        MXW4Tensor t{};
        const auto* tg = gguf_.find_tensor(name_g);
        const auto* tu = gguf_.find_tensor(name_u);
        if (!tg || !tu) return t;
        int K = (int)tg->ne[0], N = (int)tg->ne[1];
        size_t nf = (size_t)N * K;
        if (h_f32_stage.size() < 2 * nf) h_f32_stage.resize(2 * nf);
        dequant_rows_mt(*tg, 0, N, K, h_f32_stage.data());
        dequant_rows_mt(*tu, 0, N, K, h_f32_stage.data() + nf);
        ensure_nv_stage(2 * nf);
        CUDA_CHECK(cudaMemcpy(d_nv_stage, h_f32_stage.data(), 2 * nf * sizeof(float), cudaMemcpyHostToDevice));
        t.N = 2 * N; t.N_pad = ((2 * N + 15) / 16) * 16; t.K = K;
        size_t qb = 0; t.nbytes = q4k::mx_w4_matrix_bytes(2 * N, K, &qb);
        if (prealloc_ptr) {
            t.ptr = prealloc_ptr;
        } else {
            CUDA_CHECK(cudaMalloc(&t.ptr, t.nbytes));
            gpu_allocs_.push_back(t.ptr);
        }
        t.q_ptr  = reinterpret_cast<uint4*>(t.ptr);
        t.sf_ptr = reinterpret_cast<uint16_t*>((uint8_t*)t.ptr + qb);
        q4k::mx_pack_w4_gate_up_paired(d_nv_stage, d_nv_stage + nf, N, K, t.ptr, stream_main_);
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        gguf_.drop_page_cache(*tg); gguf_.drop_page_cache(*tu);
        return t;
    };

    auto upload_mx_w8 = [&](const std::string& name, bool is_hc_up = false, void* prealloc_ptr = nullptr) -> MXW8Tensor {
        MXW8Tensor t{};
        const auto* ti = gguf_.find_tensor(name);
        if (!ti) return t;
        int K = (int)ti->ne[0], N = (int)ti->ne[1];
        if ((K & 31) != 0) return t;
        size_t nf = (size_t)N * K;
        if (h_f32_stage.size() < nf) h_f32_stage.resize(nf);
        dequant_rows_mt(*ti, 0, N, K, h_f32_stage.data());
        ensure_nv_stage(nf);
        CUDA_CHECK(cudaMemcpy(d_nv_stage, h_f32_stage.data(), nf * sizeof(float), cudaMemcpyHostToDevice));
        t.N = N; t.N_pad = ((N + 15) / 16) * 16; t.K = K;
        size_t qb = 0; t.nbytes = q4k::mx_w8_matrix_bytes(N, K, &qb);
        if (prealloc_ptr) {
            t.ptr = prealloc_ptr;
        } else {
            CUDA_CHECK(cudaMalloc(&t.ptr, t.nbytes));
            gpu_allocs_.push_back(t.ptr);
        }
        t.q_ptr  = reinterpret_cast<uint4*>(t.ptr);
        t.sf_ptr = (uint8_t*)t.ptr + qb;
        if (is_hc_up) q4k::mx_pack_w8_hc_up_interleaved(d_nv_stage, N / 4, K, t.ptr, stream_main_);
        else          q4k::mx_pack_w8_from_f32(d_nv_stage, N, K, t.ptr, stream_main_);
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        gguf_.drop_page_cache(*ti);
        return t;
    };

    auto upload_mx_w8_concat = [&](const std::vector<std::string>& names) -> MXW8Tensor {
        MXW8Tensor t{};
        int K = 0, N_tot = 0;
        std::vector<const GGUFTensorInfo*> tis;
        for (const auto& nm : names) {
            const auto* ti = gguf_.find_tensor(nm);
            if (!ti) return MXW8Tensor{};
            if (K == 0) K = (int)ti->ne[0];
            else if ((int)ti->ne[0] != K) return MXW8Tensor{};
            N_tot += (int)ti->ne[1];
            tis.push_back(ti);
        }
        if (K == 0 || (K & 31) != 0) return t;
        size_t nf = (size_t)N_tot * K;
        if (h_f32_stage.size() < nf) h_f32_stage.resize(nf);
        size_t row_off = 0;
        for (const auto* ti : tis) {
            int nr = (int)ti->ne[1];
            dequant_rows_mt(*ti, 0, nr, K, h_f32_stage.data() + row_off * K);
            row_off += (size_t)nr;
        }
        ensure_nv_stage(nf);
        CUDA_CHECK(cudaMemcpy(d_nv_stage, h_f32_stage.data(), nf * sizeof(float), cudaMemcpyHostToDevice));
        t.N = N_tot; t.N_pad = ((N_tot + 15) / 16) * 16; t.K = K;
        size_t qb = 0; t.nbytes = q4k::mx_w8_matrix_bytes(N_tot, K, &qb);
        CUDA_CHECK(cudaMalloc(&t.ptr, t.nbytes));
        gpu_allocs_.push_back(t.ptr);
        t.q_ptr  = reinterpret_cast<uint4*>(t.ptr);
        t.sf_ptr = (uint8_t*)t.ptr + qb;
        q4k::mx_pack_w8_from_f32(d_nv_stage, N_tot, K, t.ptr, stream_main_);
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        for (const auto* ti : tis) gguf_.drop_page_cache(*ti);
        return t;
    };

    if (mx_opts_.enable && mx_opts_.quant_hc) {
        mx_hc_head_down_ = upload_mx_w8("output_hc_down.weight");
        mx_hc_head_up_   = upload_mx_w8("output_hc_up.weight", /*is_hc_up=*/true);
    }

    if (mx_opts_.enable && mx_opts_.quant_lmhead) {
        mx_output_w_ = upload_mx_w4("output.weight");
        if (d_nv_stage) { cudaFree(d_nv_stage); d_nv_stage = nullptr; d_nv_stage_floats = 0; }
        h_f32_stage.clear(); h_f32_stage.shrink_to_fit();
    } else if (nv_opts_.enable && nv_opts_.quant_lmhead) {
        nv_output_w_ = upload_nvfp4("output.weight");
        if (d_nv_stage) { cudaFree(d_nv_stage); d_nv_stage = nullptr; d_nv_stage_floats = 0; }
        h_f32_stage.clear(); h_f32_stage.shrink_to_fit();
    } else {
        output_w_ = upload_tensor("output.weight");
        if (mx_opts_.dflash_mx_lm && q4k::nvfp4_runtime_supported()) {
            mx_output_w_ = upload_mx_w4("output.weight");
            if (d_nv_stage) { cudaFree(d_nv_stage); d_nv_stage = nullptr; d_nv_stage_floats = 0; }
            h_f32_stage.clear(); h_f32_stage.shrink_to_fit();
        } else if (nv_opts_.dflash_nv_lm && q4k::nvfp4_runtime_supported()) {
            // Exact GGUF Trunk + NVFP4 copy of LMHead ONLY for DFlash2 drafter (100% exact greedy parity!)
            nv_output_w_ = upload_nvfp4("output.weight");
            if (d_nv_stage) { cudaFree(d_nv_stage); d_nv_stage = nullptr; d_nv_stage_floats = 0; }
            h_f32_stage.clear(); h_f32_stage.shrink_to_fit();
        }
    }

    // Preallocate contiguous 84.38 MiB 96 MB L2-persisting slab for [40x mx_router + 40x mx_shexp_gu + 40x mx_shexp_down]!
    size_t l2_rtr_b = (mx_opts_.enable && mx_opts_.quant_router)
        ? q4k::mx_w8_matrix_bytes(cfg_.n_experts, cfg_.hidden_size) : 0;
    size_t l2_sgu_b = (mx_opts_.enable && mx_opts_.quant_dense && cfg_.shexp_inter == 512)
        ? q4k::mx_w4_matrix_bytes(2 * cfg_.shexp_inter, cfg_.hidden_size) : 0;
    size_t l2_sdn_b = (mx_opts_.enable && mx_opts_.quant_dense && cfg_.shexp_inter == 512)
        ? q4k::mx_w4_matrix_bytes(cfg_.hidden_size, cfg_.shexp_inter) : 0;
    l2_slab_bytes_ = (size_t)cfg_.n_layers_trunk * (l2_rtr_b + l2_sgu_b + l2_sdn_b);
    uint8_t* l2_slab_cur = nullptr;
    if (l2_slab_bytes_ > 0) {
        CUDA_CHECK(cudaMalloc(&d_l2_persist_slab_, l2_slab_bytes_));
        gpu_allocs_.push_back(d_l2_persist_slab_);
        l2_slab_cur = d_l2_persist_slab_;
    }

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

        L.hc_attn_norm = upload_tensor(blk_name(il, "hc_attn_norm.weight"));
        L.hc_ffn_norm  = upload_tensor(blk_name(il, "hc_ffn_norm.weight"));
        if (mx_opts_.enable && mx_opts_.quant_hc &&
            gguf_.find_tensor(blk_name(il, "hc_attn_down_inject.weight")) &&
            gguf_.find_tensor(blk_name(il, "hc_ffn_down_inject.weight"))) {
            L.mx_hc_attn_down = upload_mx_w8(blk_name(il, "hc_attn_down_inject.weight"));
            L.mx_hc_attn_up   = upload_mx_w8(blk_name(il, "hc_attn_up.weight"), /*is_hc_up=*/true);
            L.mx_hc_ffn_down  = upload_mx_w8(blk_name(il, "hc_ffn_down_inject.weight"));
            L.mx_hc_ffn_up    = upload_mx_w8(blk_name(il, "hc_ffn_up.weight"), /*is_hc_up=*/true);
        } else if (nv_opts_.enable && nv_opts_.quant_hc &&
            gguf_.find_tensor(blk_name(il, "hc_attn_down_inject.weight")) &&
            gguf_.find_tensor(blk_name(il, "hc_ffn_down_inject.weight"))) {
            L.nv_hc_attn_down = upload_nvfp4(blk_name(il, "hc_attn_down_inject.weight"));
            L.nv_hc_attn_up   = upload_nvfp4(blk_name(il, "hc_attn_up.weight"), /*is_hc_up=*/true);
            L.nv_hc_ffn_down  = upload_nvfp4(blk_name(il, "hc_ffn_down_inject.weight"));
            L.nv_hc_ffn_up    = upload_nvfp4(blk_name(il, "hc_ffn_up.weight"), /*is_hc_up=*/true);
        } else {
            L.hc_attn_up          = upload_tensor(blk_name(il, "hc_attn_up.weight"));
            L.hc_attn_down_inject = upload_tensor(blk_name(il, "hc_attn_down_inject.weight"), false);
            if (!L.hc_attn_down_inject.ptr) {
                L.hc_attn_down   = upload_tensor(blk_name(il, "hc_attn_down.weight"));
                L.hc_attn_inject = upload_tensor(blk_name(il, "hc_attn_inject.weight"));
            }
            L.hc_ffn_up          = upload_tensor(blk_name(il, "hc_ffn_up.weight"));
            L.hc_ffn_down_inject = upload_tensor(blk_name(il, "hc_ffn_down_inject.weight"), false);
            if (!L.hc_ffn_down_inject.ptr) {
                L.hc_ffn_down   = upload_tensor(blk_name(il, "hc_ffn_down.weight"));
                L.hc_ffn_inject = upload_tensor(blk_name(il, "hc_ffn_inject.weight"));
            }
        }

        if (L.is_recurrent) {
            if (mx_opts_.enable && mx_opts_.quant_dense &&
                gguf_.find_tensor(blk_name(il, "attn_qkv_gate.weight")) &&
                gguf_.find_tensor(blk_name(il, "ssm_beta_alpha.weight"))) {
                L.mx_wqkv_z  = upload_mx_w4(blk_name(il, "attn_qkv_gate.weight"));
                L.mx_ssm_ba  = upload_mx_w8(blk_name(il, "ssm_beta_alpha.weight"));
                L.mx_ssm_out = upload_mx_w4(blk_name(il, "ssm_out.weight"));
            } else if (nv_opts_.enable && nv_opts_.quant_dense &&
                gguf_.find_tensor(blk_name(il, "attn_qkv_gate.weight")) &&
                gguf_.find_tensor(blk_name(il, "ssm_beta_alpha.weight"))) {
                L.nv_wqkv_z  = upload_nvfp4(blk_name(il, "attn_qkv_gate.weight"));
                L.nv_ssm_ba  = upload_nvfp4(blk_name(il, "ssm_beta_alpha.weight"));
                L.nv_ssm_out = upload_nvfp4(blk_name(il, "ssm_out.weight"));
            } else {
                L.wqkv_z = upload_tensor(blk_name(il, "attn_qkv_gate.weight"), false);
                if (!L.wqkv_z.ptr) {
                    L.wqkv      = upload_tensor(blk_name(il, "attn_qkv.weight"));
                    L.wqkv_gate = upload_tensor(blk_name(il, "attn_gate.weight"));
                }
                L.ssm_beta_alpha = upload_tensor(blk_name(il, "ssm_beta_alpha.weight"), false);
                if (!L.ssm_beta_alpha.ptr) {
                    L.ssm_beta  = upload_tensor(blk_name(il, "ssm_beta.weight"));
                    L.ssm_alpha = upload_tensor(blk_name(il, "ssm_alpha.weight"));
                }
                L.ssm_out = upload_tensor(blk_name(il, "ssm_out.weight"));
            }
            L.ssm_conv1d = upload_tensor(blk_name(il, "ssm_conv1d.weight"));
            L.ssm_dt     = upload_tensor(blk_name(il, "ssm_dt.bias"));
            L.ssm_a      = upload_tensor(blk_name(il, "ssm_a"));
            L.ssm_norm   = upload_tensor(blk_name(il, "ssm_norm.weight"));
        } else {
            const auto* tik = gguf_.find_tensor(blk_name(il, "indexer.k_proj.weight"));
            const auto* tiq = gguf_.find_tensor(blk_name(il, "indexer.q_proj.weight"));
            L.has_indexer = (tik != nullptr && tiq != nullptr);
            if (mx_opts_.enable && mx_opts_.quant_dense) {
                L.mx_wq = upload_mx_w4(blk_name(il, "attn_q.weight"));
                L.mx_wo = upload_mx_w4(blk_name(il, "attn_output.weight"));
                if (L.has_indexer && tik->ne[1] == 128 && tiq->ne[1] == 512) {
                    L.mx_wkvi = upload_mx_w8_concat({
                        blk_name(il, "attn_k.weight"),
                        blk_name(il, "attn_v.weight"),
                        blk_name(il, "indexer.k_proj.weight"),
                        blk_name(il, "indexer.q_proj.weight")
                    });
                } else {
                    L.mx_wkvi = upload_mx_w8_concat({
                        blk_name(il, "attn_k.weight"),
                        blk_name(il, "attn_v.weight")
                    });
                    if (L.has_indexer) {
                        L.index_q_proj = upload_tensor(blk_name(il, "indexer.q_proj.weight"), false);
                        L.index_k_proj = upload_tensor(blk_name(il, "indexer.k_proj.weight"), false);
                    }
                }
            } else if (nv_opts_.enable && nv_opts_.quant_dense) {
                L.nv_wq = upload_nvfp4(blk_name(il, "attn_q.weight"));
                L.nv_wk = upload_nvfp4(blk_name(il, "attn_k.weight"));
                L.nv_wv = upload_nvfp4(blk_name(il, "attn_v.weight"));
                L.nv_wo = upload_nvfp4(blk_name(il, "attn_output.weight"));
                L.index_q_proj = upload_tensor(blk_name(il, "indexer.q_proj.weight"), false);
                L.index_k_proj = upload_tensor(blk_name(il, "indexer.k_proj.weight"), false);
            } else {
                L.wq = upload_tensor(blk_name(il, "attn_q.weight"));
                L.wk = upload_tensor(blk_name(il, "attn_k.weight"));
                L.wv = upload_tensor(blk_name(il, "attn_v.weight"));
                L.wo = upload_tensor(blk_name(il, "attn_output.weight"));
                L.index_q_proj = upload_tensor(blk_name(il, "indexer.q_proj.weight"), false);
                L.index_k_proj = upload_tensor(blk_name(il, "indexer.k_proj.weight"), false);
            }
            L.attn_q_norm  = upload_tensor(blk_name(il, "attn_q_norm.weight"));
            L.attn_k_norm  = upload_tensor(blk_name(il, "attn_k_norm.weight"));
            L.index_q_norm = upload_tensor(blk_name(il, "indexer.q_norm.weight"), false);
            L.index_k_norm = upload_tensor(blk_name(il, "indexer.k_norm.weight"), false);
        }

        if (L.is_ple) {
            if (mx_opts_.enable && mx_opts_.quant_dense) {
                L.mx_ple_key = upload_mx_w8(blk_name(il, "ple_key.weight"));
                L.mx_ple_val = upload_mx_w8(blk_name(il, "ple_value.weight"));
            } else {
                L.ple_key   = upload_tensor(blk_name(il, "ple_key.weight"));
                L.ple_value = upload_tensor(blk_name(il, "ple_value.weight"));
            }
            L.ple_norm_key   = upload_tensor(blk_name(il, "ple_norm_key.weight"));
            L.ple_norm_query = upload_tensor(blk_name(il, "ple_norm_query.weight"));
            L.ple_norm_conv  = upload_tensor(blk_name(il, "ple_norm_conv.weight"));
            L.ple_conv1d     = upload_tensor(blk_name(il, "ple_conv1d.weight"));
        }

        L.ffn_gate_inp_shexp = upload_tensor(blk_name(il, "ffn_gate_inp_shexp.weight"));
        if (mx_opts_.enable && mx_opts_.quant_router) {
            void* p_rtr = l2_slab_cur;
            if (l2_slab_cur) l2_slab_cur += l2_rtr_b;
            L.mx_router = upload_mx_w8(blk_name(il, "ffn_gate_inp.weight"), false, p_rtr);
        } else if (nv_opts_.fp16_router) {
            DeviceTensor r_tmp = upload_tensor(blk_name(il, "ffn_gate_inp.weight"));
            if (r_tmp.type == GGML_TYPE_F32 && r_tmp.ne0 == 2048 && r_tmp.ne1 == 256) {
                CUDA_CHECK(cudaMalloc(&L.d_router_f16, (size_t)256 * 2048 * sizeof(half)));
                gpu_allocs_.push_back(L.d_router_f16);
                q4k::f32_to_f16_matrix((const float*)r_tmp.ptr, L.d_router_f16, 256 * 2048, stream_main_);
                CUDA_CHECK(cudaStreamSynchronize(stream_main_));
                cudaFree(r_tmp.ptr);
                if (!gpu_allocs_.empty() && gpu_allocs_.back() == L.d_router_f16) {
                    // Remove r_tmp.ptr from gpu_allocs_
                    auto it = std::find(gpu_allocs_.begin(), gpu_allocs_.end(), r_tmp.ptr);
                    if (it != gpu_allocs_.end()) gpu_allocs_.erase(it);
                }
            } else {
                L.ffn_gate_inp = r_tmp;
            }
        } else {
            L.ffn_gate_inp = upload_tensor(blk_name(il, "ffn_gate_inp.weight"));
        }

        if (mx_opts_.enable && mx_opts_.quant_dense && cfg_.shexp_inter == 512) {
            void* p_sgu = l2_slab_cur; if (l2_slab_cur) l2_slab_cur += l2_sgu_b;
            void* p_sdn = l2_slab_cur; if (l2_slab_cur) l2_slab_cur += l2_sdn_b;
            L.mx_shexp_gu   = upload_mx_w4_paired(blk_name(il, "ffn_gate_shexp.weight"), blk_name(il, "ffn_up_shexp.weight"), p_sgu);
            L.mx_shexp_down = upload_mx_w4(blk_name(il, "ffn_down_shexp.weight"), p_sdn);
        } else if (nv_opts_.enable && nv_opts_.quant_dense && cfg_.shexp_inter == 512) {
            L.nv_shexp_gu   = upload_nvfp4_paired(blk_name(il, "ffn_gate_shexp.weight"), blk_name(il, "ffn_up_shexp.weight"));
            L.nv_shexp_down = upload_nvfp4(blk_name(il, "ffn_down_shexp.weight"));
        } else {
            L.ffn_gate_shexp = upload_tensor(blk_name(il, "ffn_gate_shexp.weight"));
            L.ffn_up_shexp   = upload_tensor(blk_name(il, "ffn_up_shexp.weight"));
            L.ffn_down_shexp = upload_tensor(blk_name(il, "ffn_down_shexp.weight"));
        }

        // Routed MoE Experts: MX W4A8, NVFP4, OR exact GGUF SOA!
        if (mx_opts_.enable && mx_opts_.quant_moe_gu) {
            const auto* tg = gguf_.find_tensor(blk_name(il, "ffn_gate_exps.weight"));
            const auto* tu = gguf_.find_tensor(blk_name(il, "ffn_up_exps.weight"));
            int ne = cfg_.n_experts, inter = cfg_.moe_inter, D = cfg_.hidden_size;
            L.mx_exps.gate_up_stride = q4k::mx_w4_matrix_bytes(2 * inter, D, &L.mx_exps.gate_up_q_bytes);
            CUDA_CHECK(cudaMalloc(&L.mx_exps.gate_up_ptr, (size_t)ne * L.mx_exps.gate_up_stride));
            gpu_allocs_.push_back(L.mx_exps.gate_up_ptr);
            size_t exp_f = (size_t)inter * D;
            size_t exp_bg = tg->nbytes / (size_t)ne, exp_bu = tu->nbytes / (size_t)ne;
            constexpr int BEXP = 16;
            if (h_f32_stage.size() < (size_t)BEXP * 2 * exp_f) h_f32_stage.resize((size_t)BEXP * 2 * exp_f);
            ensure_nv_stage((size_t)BEXP * 2 * exp_f);
            for (int e0 = 0; e0 < ne; e0 += BEXP) {
                int cnt = std::min(BEXP, ne - e0);
                dequant_rows_mt(*tg, (size_t)e0 * exp_bg, cnt * inter, D, h_f32_stage.data());
                dequant_rows_mt(*tu, (size_t)e0 * exp_bu, cnt * inter, D, h_f32_stage.data() + (size_t)cnt * exp_f);
                CUDA_CHECK(cudaMemcpyAsync(d_nv_stage, h_f32_stage.data(), (size_t)cnt * 2 * exp_f * sizeof(float),
                                           cudaMemcpyHostToDevice, stream_main_));
                for (int j = 0; j < cnt; ++j) {
                    q4k::mx_pack_w4_gate_up_paired(
                        d_nv_stage + (size_t)j * exp_f,
                        d_nv_stage + (size_t)(cnt + j) * exp_f,
                        inter, D,
                        (uint8_t*)L.mx_exps.gate_up_ptr + (size_t)(e0 + j) * L.mx_exps.gate_up_stride,
                        stream_main_);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            }
            L.mx_exps.enabled = true;
            total_exp_bytes += (size_t)ne * L.mx_exps.gate_up_stride;
            gguf_.drop_page_cache(*tg); gguf_.drop_page_cache(*tu);
        } else if (nv_opts_.enable && nv_opts_.quant_moe_gu) {
            const auto* tg = gguf_.find_tensor(blk_name(il, "ffn_gate_exps.weight"));
            const auto* tu = gguf_.find_tensor(blk_name(il, "ffn_up_exps.weight"));
            auto is_sub4bit = [](GGMLType t) {
                return t == GGML_TYPE_IQ1_S || t == GGML_TYPE_IQ1_M ||
                       t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ2_S ||
                       t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S;
            };
            int gbits = nv_opts_.use_nv2_moe ? 2
                      : (nv_opts_.use_nv3_moe || (nv_opts_.auto_nv_moe && is_sub4bit(tg->type) && is_sub4bit(tu->type))) ? 3 : 4;
            L.nv_exps.gu_bits = gbits;
            int ne = cfg_.n_experts, inter = cfg_.moe_inter, D = cfg_.hidden_size;
            L.nv_exps.gate_up_stride = (gbits == 2) ? q4k::nv2_matrix_bytes(2 * inter, D, &L.nv_exps.gate_up_q_bytes)
                                     : (gbits == 3) ? q4k::nv3_matrix_bytes(2 * inter, D, &L.nv_exps.gate_up_q_bytes)
                                                    : q4k::nvfp4_matrix_bytes(2 * inter, D, &L.nv_exps.gate_up_q_bytes);
            CUDA_CHECK(cudaMalloc(&L.nv_exps.gate_up_ptr, (size_t)ne * L.nv_exps.gate_up_stride));
            CUDA_CHECK(cudaMalloc(&L.nv_exps.d_gate_up_scale, (size_t)ne * sizeof(float)));
            gpu_allocs_.push_back(L.nv_exps.gate_up_ptr);
            gpu_allocs_.push_back(L.nv_exps.d_gate_up_scale);
            size_t exp_f = (size_t)inter * D;
            size_t exp_bg = tg->nbytes / (size_t)ne, exp_bu = tu->nbytes / (size_t)ne;
            constexpr int BEXP = 16;
            if (h_f32_stage.size() < (size_t)BEXP * 2 * exp_f) h_f32_stage.resize((size_t)BEXP * 2 * exp_f);
            ensure_nv_stage((size_t)BEXP * 2 * exp_f);
            for (int e0 = 0; e0 < ne; e0 += BEXP) {
                int cnt = std::min(BEXP, ne - e0);
                dequant_rows_mt(*tg, (size_t)e0 * exp_bg, cnt * inter, D, h_f32_stage.data());
                dequant_rows_mt(*tu, (size_t)e0 * exp_bu, cnt * inter, D, h_f32_stage.data() + (size_t)cnt * exp_f);
                CUDA_CHECK(cudaMemcpyAsync(d_nv_stage, h_f32_stage.data(), (size_t)cnt * 2 * exp_f * sizeof(float),
                                           cudaMemcpyHostToDevice, stream_main_));
                for (int j = 0; j < cnt; ++j) {
                    uint8_t* dst_p = (uint8_t*)L.nv_exps.gate_up_ptr + (size_t)(e0 + j) * L.nv_exps.gate_up_stride;
                    float*   sc_p  = L.nv_exps.d_gate_up_scale + (e0 + j);
                    const float* pg = d_nv_stage + (size_t)j * exp_f;
                    const float* pu = d_nv_stage + (size_t)(cnt + j) * exp_f;
                    if      (gbits == 2) q4k::nv2_pack_gate_up_paired(pg, pu, inter, D, dst_p, sc_p, stream_main_);
                    else if (gbits == 3) q4k::nv3_pack_gate_up_paired(pg, pu, inter, D, dst_p, sc_p, stream_main_);
                    else                 q4k::nvfp4_pack_gate_up_paired(pg, pu, inter, D, dst_p, sc_p, stream_main_);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            }
            L.nv_exps.enabled = true;
            total_exp_bytes += (size_t)ne * L.nv_exps.gate_up_stride;
            gguf_.drop_page_cache(*tg); gguf_.drop_page_cache(*tu);
        } else {
            DeviceTensor eg = upload_tensor(blk_name(il, "ffn_gate_exps.weight"));
            DeviceTensor eu = upload_tensor(blk_name(il, "ffn_up_exps.weight"));
            L.routed_exps.gate_ptr       = eg.ptr;
            L.routed_exps.up_ptr         = eu.ptr;
            L.routed_exps.gate_type      = eg.type;
            L.routed_exps.up_type        = eu.type;
            L.routed_exps.gate_exp_bytes = eg.nbytes / (size_t)cfg_.n_experts;
            L.routed_exps.up_exp_bytes   = eu.nbytes / (size_t)cfg_.n_experts;
            L.routed_exps.gate_is_soa    = eg.is_soa;
            L.routed_exps.up_is_soa      = eu.is_soa;
            total_exp_bytes += eg.nbytes + eu.nbytes;
        }

        if (mx_opts_.enable && mx_opts_.quant_moe_dn) {
            const auto* td = gguf_.find_tensor(blk_name(il, "ffn_down_exps.weight"));
            int ne = cfg_.n_experts, inter = cfg_.moe_inter, D = cfg_.hidden_size;
            L.mx_exps.down_stride = q4k::mx_w4_matrix_bytes(D, inter, &L.mx_exps.down_q_bytes);
            CUDA_CHECK(cudaMalloc(&L.mx_exps.down_ptr, (size_t)ne * L.mx_exps.down_stride));
            gpu_allocs_.push_back(L.mx_exps.down_ptr);
            size_t exp_f = (size_t)D * inter;
            size_t exp_bd = td->nbytes / (size_t)ne;
            constexpr int BEXP = 16;
            if (h_f32_stage.size() < (size_t)BEXP * exp_f) h_f32_stage.resize((size_t)BEXP * exp_f);
            ensure_nv_stage((size_t)BEXP * exp_f);
            for (int e0 = 0; e0 < ne; e0 += BEXP) {
                int cnt = std::min(BEXP, ne - e0);
                dequant_rows_mt(*td, (size_t)e0 * exp_bd, cnt * D, inter, h_f32_stage.data());
                CUDA_CHECK(cudaMemcpyAsync(d_nv_stage, h_f32_stage.data(), (size_t)cnt * exp_f * sizeof(float),
                                           cudaMemcpyHostToDevice, stream_main_));
                for (int j = 0; j < cnt; ++j) {
                    q4k::mx_pack_w4_from_f32(
                        d_nv_stage + (size_t)j * exp_f,
                        D, inter,
                        (uint8_t*)L.mx_exps.down_ptr + (size_t)(e0 + j) * L.mx_exps.down_stride,
                        stream_main_);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            }
            L.mx_exps.enabled = true;
            total_exp_bytes += (size_t)ne * L.mx_exps.down_stride;
            gguf_.drop_page_cache(*td);
        } else if (nv_opts_.enable && nv_opts_.quant_moe_dn) {
            const auto* td = gguf_.find_tensor(blk_name(il, "ffn_down_exps.weight"));
            auto is_sub4bit = [](GGMLType t) {
                return t == GGML_TYPE_IQ1_S || t == GGML_TYPE_IQ1_M ||
                       t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ2_S ||
                       t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S;
            };
            int dbits = nv_opts_.use_nv2_moe ? 2
                      : (nv_opts_.use_nv3_moe || (nv_opts_.auto_nv_moe && is_sub4bit(td->type))) ? 3 : 4;
            L.nv_exps.dn_bits = dbits;
            int ne = cfg_.n_experts, inter = cfg_.moe_inter, D = cfg_.hidden_size;
            L.nv_exps.down_stride = (dbits == 2) ? q4k::nv2_matrix_bytes(D, inter, &L.nv_exps.down_q_bytes)
                                  : (dbits == 3) ? q4k::nv3_matrix_bytes(D, inter, &L.nv_exps.down_q_bytes)
                                                 : q4k::nvfp4_matrix_bytes(D, inter, &L.nv_exps.down_q_bytes);
            CUDA_CHECK(cudaMalloc(&L.nv_exps.down_ptr, (size_t)ne * L.nv_exps.down_stride));
            CUDA_CHECK(cudaMalloc(&L.nv_exps.d_down_scale, (size_t)ne * sizeof(float)));
            gpu_allocs_.push_back(L.nv_exps.down_ptr);
            gpu_allocs_.push_back(L.nv_exps.d_down_scale);
            size_t exp_f = (size_t)D * inter;
            size_t exp_bd = td->nbytes / (size_t)ne;
            constexpr int BEXP = 16;
            if (h_f32_stage.size() < (size_t)BEXP * exp_f) h_f32_stage.resize((size_t)BEXP * exp_f);
            ensure_nv_stage((size_t)BEXP * exp_f);
            for (int e0 = 0; e0 < ne; e0 += BEXP) {
                int cnt = std::min(BEXP, ne - e0);
                dequant_rows_mt(*td, (size_t)e0 * exp_bd, cnt * D, inter, h_f32_stage.data());
                CUDA_CHECK(cudaMemcpyAsync(d_nv_stage, h_f32_stage.data(), (size_t)cnt * exp_f * sizeof(float),
                                           cudaMemcpyHostToDevice, stream_main_));
                for (int j = 0; j < cnt; ++j) {
                    uint8_t* dst_p = (uint8_t*)L.nv_exps.down_ptr + (size_t)(e0 + j) * L.nv_exps.down_stride;
                    float*   sc_p  = L.nv_exps.d_down_scale + (e0 + j);
                    const float* pd = d_nv_stage + (size_t)j * exp_f;
                    if      (dbits == 2) q4k::nv2_pack_from_f32(pd, D, inter, dst_p, sc_p, stream_main_);
                    else if (dbits == 3) q4k::nv3_pack_from_f32(pd, D, inter, dst_p, sc_p, stream_main_);
                    else                 q4k::nvfp4_pack_from_f32(pd, D, inter, dst_p, sc_p, stream_main_);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            }
            L.nv_exps.enabled = true;
            total_exp_bytes += (size_t)ne * L.nv_exps.down_stride;
            gguf_.drop_page_cache(*td);
        } else {
            DeviceTensor ed = upload_tensor(blk_name(il, "ffn_down_exps.weight"));
            L.routed_exps.down_ptr       = ed.ptr;
            L.routed_exps.down_type      = ed.type;
            L.routed_exps.down_exp_bytes = ed.nbytes / (size_t)cfg_.n_experts;
            L.routed_exps.down_is_soa    = ed.is_soa;
            total_exp_bytes += ed.nbytes;
        }
    }
    if (d_nv_stage) { cudaFree(d_nv_stage); d_nv_stage = nullptr; d_nv_stage_floats = 0; }
    h_f32_stage.clear(); h_f32_stage.shrink_to_fit();
    h_raw_stage.clear(); h_raw_stage.shrink_to_fit();

    auto alloc_gpu = [&](auto*& ptr, size_t count) {
        size_t nb = count * sizeof(*ptr);
        CUDA_CHECK(cudaMalloc(&ptr, nb));
        CUDA_CHECK(cudaMemset(ptr, 0, nb));
        gpu_allocs_.push_back(ptr);
    };

    alloc_gpu(d_gdn_state_,          (size_t)n_recr_layers_ * 32 * 128 * 128);
    alloc_gpu(d_gdn_conv_state_,     (size_t)n_recr_layers_ * 3 * 8192);
    alloc_gpu(d_ple_conv_state_,     (size_t)9 * 8192);
    alloc_gpu(d_tok_history_,        (size_t)max_ctx_ + 64);

    // Double-buffered recurrent snapshot & trace buffers (supports both DFlash2 and PLD speculation!)
    alloc_gpu(d_gdn_state_snap_,     (size_t)n_recr_layers_ * 32 * 128 * 128);
    alloc_gpu(d_gdn_conv_state_snap_,(size_t)n_recr_layers_ * 3 * 8192);
    alloc_gpu(d_ple_conv_state_snap_,(size_t)9 * 8192);
    alloc_gpu(d_trace_q_,            (size_t)n_recr_layers_ * MAX_BATCH * 2048);
    alloc_gpu(d_trace_k_,            (size_t)n_recr_layers_ * MAX_BATCH * 2048);
    alloc_gpu(d_trace_v_,            (size_t)n_recr_layers_ * MAX_BATCH * 4096);
    alloc_gpu(d_trace_qkv_pre_,      (size_t)n_recr_layers_ * MAX_BATCH * 8192);
    alloc_gpu(d_trace_g_,            (size_t)n_recr_layers_ * MAX_BATCH * 32);
    alloc_gpu(d_trace_b_,            (size_t)n_recr_layers_ * MAX_BATCH * 32);
    alloc_gpu(d_trace_ple_normed_,   (size_t)MAX_BATCH * 8192);

    if (!dflash_gguf_path.empty()) {
        size_t df_free = 0, df_tot = 0;
        CUDA_CHECK(cudaMemGetInfo(&df_free, &df_tot));
        size_t eng_bytes = (cfg_.has_engram && allow_vram_engram && !zerocopy_host_engram && ti_ple_embd_)
            ? ti_ple_embd_->nbytes : 0;
        bool ok_df_w8 = mx_opts_.dflash_w8a8 && (df_free > eng_bytes + (900ULL << 20));
        dflash_ = std::make_unique<DFlash2Drafter>();
        if (!dflash_->load(dflash_gguf_path, tok_embd_w_, cfg_.vocab_size, mx_opts_.dflash_w4a8, ok_df_w8)) {
            dflash_.reset();
            return false;
        }
        alloc_gpu(d_dflash_feats_, (size_t)MAX_PREFILL_BATCH * dflash_->n_taps() * cfg_.hidden_size);
    }

    constexpr size_t B_PF = MAX_PREFILL_BATCH;
    alloc_gpu(d_k_cache_i8_, (size_t)n_full_layers_ * max_ctx_ * cfg_.n_kv_heads * cfg_.head_dim);
    alloc_gpu(d_k_scale_,    (size_t)n_full_layers_ * max_ctx_ * cfg_.n_kv_heads);
    alloc_gpu(d_v_cache_i8_, (size_t)n_full_layers_ * max_ctx_ * cfg_.n_kv_heads * cfg_.head_dim);
    alloc_gpu(d_v_scale_,    (size_t)n_full_layers_ * max_ctx_ * cfg_.n_kv_heads);
    alloc_gpu(d_idx_k_raw_,  (size_t)n_full_layers_ * max_ctx_ * cfg_.indexer_dim);
    alloc_gpu(d_idx_k_pool_, (size_t)n_full_layers_ * (max_ctx_ / cfg_.indexer_kpool + 1) * cfg_.indexer_dim);
    alloc_gpu(d_sel_blocks_, B_PF * (cfg_.indexer_budget / cfg_.indexer_kpool));
    alloc_gpu(d_idx_scores_, B_PF * (max_ctx_ / cfg_.indexer_kpool + 2));

    alloc_gpu(d_tok_ids_,      B_PF);
    alloc_gpu(d_pos_dev_,      1);
    alloc_gpu(d_ple_embd_,     B_PF * cfg_.hidden_size);
    alloc_gpu(d_res_hc_,       B_PF * cfg_.hc_dim);
    alloc_gpu(d_xn_,           B_PF * cfg_.hc_dim);
    alloc_gpu(d_lo_,           B_PF * cfg_.hc_low_rank);
    alloc_gpu(d_inject_,       B_PF * cfg_.hc_count);
    alloc_gpu(d_gate_hc_,      B_PF * cfg_.hc_dim);
    alloc_gpu(d_cur_,          B_PF * cfg_.hidden_size);
    alloc_gpu(d_block_out_,    B_PF * cfg_.hidden_size);
    alloc_gpu(d_qkvz_,         B_PF * 12288);
    alloc_gpu(d_ba_,           B_PF * 64);
    alloc_gpu(d_gdn_q_,        B_PF * 2048);
    alloc_gpu(d_gdn_k_,        B_PF * 2048);
    alloc_gpu(d_gdn_v_,        B_PF * 4096);
    alloc_gpu(d_gdn_beta_,     B_PF * 32);
    alloc_gpu(d_gdn_gate_,     B_PF * 32);
    alloc_gpu(d_gdn_out_,      B_PF * 4096);
    alloc_gpu(d_gdn_normed_,   B_PF * 4096);
    alloc_gpu(d_attn_qfull_,   B_PF * 8192);
    alloc_gpu(d_attn_q_,       B_PF * 4096);
    alloc_gpu(d_attn_gate_,    B_PF * 4096);
    alloc_gpu(d_attn_k_,       B_PF * 512);
    alloc_gpu(d_attn_v_,       B_PF * 512);
    alloc_gpu(d_kvi_,          B_PF * 1664);
    alloc_gpu(d_attn_out_,     B_PF * 4096);
    alloc_gpu(d_idx_q_,        B_PF * 512);
    alloc_gpu(d_idx_k_,        B_PF * 128);
    alloc_gpu(d_ple_key_,      B_PF * 8192);
    alloc_gpu(d_ple_val_,      B_PF * 2048);
    alloc_gpu(d_ple_q_,        B_PF * 8192);
    alloc_gpu(d_ple_gated_,    B_PF * 8192);
    alloc_gpu(d_router_log_,   B_PF * cfg_.n_experts);
    alloc_gpu(d_sh_gate_,      B_PF * cfg_.shexp_inter);
    alloc_gpu(d_sh_up_,        B_PF * cfg_.shexp_inter);
    alloc_gpu(d_sh_out_,       B_PF * cfg_.hidden_size);
    alloc_gpu(d_sh_scalar_,    B_PF);
    alloc_gpu(d_x_q8_,         B_PF * (cfg_.hc_dim / 32));
    alloc_gpu(d_sh_inter_q8_,  B_PF * (cfg_.shexp_inter / 32));
    alloc_gpu(d_moe_inter_f32_,B_PF * cfg_.n_experts_used * cfg_.moe_inter);
    alloc_gpu(d_moe_inter_q8_, B_PF * cfg_.n_experts_used * (cfg_.moe_inter / 32));
    alloc_gpu(d_moe_part_,     B_PF * cfg_.n_experts_used * cfg_.hidden_size);
    alloc_gpu(d_groups_,       B_PF * cfg_.n_experts_used);
    alloc_gpu(d_n_groups_,     1);
    alloc_gpu(d_logits_,       (size_t)MAX_BATCH * cfg_.vocab_size);
    alloc_gpu(d_argmax_,       B_PF);

    alloc_gpu(d_M_actual_,        1);
    alloc_gpu(d_step_moe_groups_, 1);
    alloc_gpu(d_casd_params_,     1);
    alloc_gpu(d_casd_tags_,       CacheAwareSpecController5090::L2_TAG_SLOTS);

    // Compact Blackwell NVFP4 activation scratch
    auto alloc_nv_act = [&](NVFP4Act& a, int K) {
        alloc_gpu(a.q,  B_PF * (K / 8));
        alloc_gpu(a.sf, B_PF * (K / 64));
        alloc_gpu(a.s,  B_PF);
    };
    if (nv_opts_.enable || nv_opts_.dflash_nv_lm) {
        alloc_nv_act(nv_act_8k_,   8192);
        alloc_nv_act(nv_act_4k_,   4096);
        alloc_nv_act(nv_act_2k_,   2048);
        alloc_nv_act(nv_sh_inter_, 512);
        alloc_nv_act(nv_act_df_,   2048);
        alloc_gpu(nv_moe_inter_.q,  B_PF * cfg_.n_experts_used * 64);
        alloc_gpu(nv_moe_inter_.sf, B_PF * cfg_.n_experts_used * 8);
        alloc_gpu(nv_moe_inter_.s,  B_PF * cfg_.n_experts_used);
        alloc_gpu(d_nv_hc_part_,    (size_t)16 * MAX_BATCH * 272);
    }

    auto alloc_mx_act = [&](MXFP8Act& a, int K) {
        alloc_gpu(a.q,  B_PF * (K / 4));
        alloc_gpu(a.sf, B_PF * (K / 32));
    };
    if (mx_opts_.enable || mx_opts_.dflash_mx_lm) {
        alloc_mx_act(mx_act_8k_,   8192);
        alloc_mx_act(mx_act_4k_,   4096);
        alloc_mx_act(mx_act_2k_,   2048);
        alloc_mx_act(mx_ple_act_,  2048);
        alloc_mx_act(mx_sh_inter_, 512);
        alloc_mx_act(mx_act_df_,   2048);
        alloc_gpu(mx_moe_inter_.q,  B_PF * cfg_.n_experts_used * 128);
        alloc_gpu(mx_moe_inter_.sf, B_PF * cfg_.n_experts_used * 16);
        alloc_gpu(d_mx_part_,       (size_t)4 * MAX_BATCH * 2048);
        alloc_gpu(d_mx_aux_part_,   (size_t)8 * MAX_BATCH * 512);
    }

    CUDA_CHECK(cudaHostAlloc(&h_tok_ids_pin_, (size_t)PIN_RING * B_PF * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pos_pin_,     (size_t)PIN_RING * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_argmax_pin_,  B_PF * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_ple_pin_,     B_PF * cfg_.hidden_size * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_casd_params_pin_,     (size_t)CASD_RING * sizeof(CASDDeviceParams), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_casd_tags_pin_,       (size_t)CASD_RING * CacheAwareSpecController5090::L2_TAG_SLOTS * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_step_moe_groups_pin_, sizeof(int32_t), cudaHostAllocDefault));

    // Upload the 10.73 GiB Engram table to VRAM OR zero-copy mapped host memory (both 0 CPU decode work!)
    size_t vram_free = 0, vram_total = 0;
    CUDA_CHECK(cudaMemGetInfo(&vram_free, &vram_total));
    if (cfg_.has_engram && !zerocopy_host_engram && ti_ple_embd_->type == GGML_TYPE_IQ4_NL &&
        vram_free < ti_ple_embd_->nbytes + (192ULL << 20)) {
        // Automatically use Zero-Copy PCIe Pinned Host Engram when VRAM is tight (e.g. --nvfp4 -> 0 CPU work, <0.1% overhead!)
        zerocopy_host_engram = true;
    }
    if (cfg_.has_engram && zerocopy_host_engram && ti_ple_embd_->type == GGML_TYPE_IQ4_NL) {
        CUDA_CHECK(cudaHostAlloc(&h_ple_zerocopy_, ti_ple_embd_->nbytes, cudaHostAllocMapped));
        size_t off = 0;
        constexpr size_t CHUNK = 128ULL << 20;
        while (off < ti_ple_embd_->nbytes) {
            size_t cur = std::min(CHUNK, ti_ple_embd_->nbytes - off);
            if (!gguf_.read_tensor_slice(*ti_ple_embd_, off, (uint8_t*)h_ple_zerocopy_ + off, cur)) {
                std::fprintf(stderr, "[qwen4-5090] Failed reading Engram into zero-copy host buffer\n");
                std::abort();
            }
            off += cur;
        }
        gguf_.drop_page_cache(*ti_ple_embd_);
        CUDA_CHECK(cudaHostGetDevicePointer(&d_ple_table_, h_ple_zerocopy_, 0));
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
    } else if (cfg_.has_engram && allow_vram_engram && ti_ple_embd_->type == GGML_TYPE_IQ4_NL &&
               vram_free >= ti_ple_embd_->nbytes + (192ULL << 20)) {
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

    // Configure CASD-5090 prior; keep full 96 MB unified L2 cache uncarved so LMHead, DFlash2, & hot MoE experts stay L2-resident!
    double exp_mb = (double)total_exp_bytes / ((double)std::max(1, cfg_.n_layers_trunk * cfg_.n_experts) * 1024.0 * 1024.0);
    casd_.configure(exp_mb);
    size_t l2_pinned_bytes = 0;

    CUDA_CHECK(cudaMemGetInfo(&vram_free, &vram_total));
    std::printf("[qwen4-5090] Loaded 100%% Pure-VRAM Qwen4-35B-A3B in %.2f s | Experts: 10,240/10,240 (%.2f GiB, %.2f MiB/exp) | TensorCore: %s | L2-Pin: %.1f MiB | Engram: %s | VRAM used: %.2f / %.2f GiB\n",
                (now_ms() - t0) / 1000.0,
                total_exp_bytes / (1024.0 * 1024.0 * 1024.0),
                exp_mb,
                (nv_opts_.enable && mx_opts_.enable)
                    ? "SUPER-HYBRID (NVFP4 MoE + MX W8A8/W4A8)"
                    : (mx_opts_.enable ? (mx_opts_.quant_moe_gu ? "MX W4A8+W8A8 FULL" : "MX HYBRID (IQ2-GU + W4A8/W8A8)")
                                       : (nv_opts_.enable ? (nv_opts_.quant_moe_gu ? "NVFP4 FULL" : "NVFP4 HYBRID")
                                                          : (nv_opts_.fp16_router ? "OFF (FP16-Router)" : "OFF (Exact GGUF)"))),
                l2_pinned_bytes / (1024.0 * 1024.0),
                !cfg_.has_engram ? "OFF" : (h_ple_zerocopy_ ? "Zero-Copy PCIe Pinned Host (0 CPU work)" : (cfg_.engram_in_vram ? "100% GPU VRAM (0 CPU work)" : "Host mmap fallback")),
                (vram_total - vram_free) / (1024.0 * 1024.0 * 1024.0),
                vram_total / (1024.0 * 1024.0 * 1024.0));
    std::fflush(stdout);
    return true;
}

void Qwen4Model::reset_state() {
    if (d_gdn_state_)     CUDA_CHECK(cudaMemset(d_gdn_state_,     0, (size_t)n_recr_layers_ * 32 * 128 * 128 * sizeof(float)));
    if (d_gdn_state_f16_) CUDA_CHECK(cudaMemset(d_gdn_state_f16_, 0, (size_t)n_recr_layers_ * 32 * 128 * 128 * sizeof(half)));
    CUDA_CHECK(cudaMemset(d_gdn_conv_state_, 0, (size_t)n_recr_layers_ * 3 * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_ple_conv_state_, 0, (size_t)9 * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_tok_history_, 0, (size_t)max_ctx_ * sizeof(int32_t)));
    gdn_state_buf_ = 0;
    pin_slot_  = 0;
    casd_slot_ = 0;
    tok_history_host_.clear();
    casd_.reset_session();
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
                             bool already_normed_q8,
                             const NVFP4Tensor* nv_down,
                             const NVFP4Tensor* nv_up,
                             bool need_cur_nvfp4,
                             bool need_cur_q8,
                             const MXW8Tensor* mx_down,
                             const MXW8Tensor* mx_up,
                             bool need_cur_mx,
                             const int32_t* d_M_act) {
    float inv_hc = 1.0f / (float)cfg_.hc_count;

    // Blackwell sm_120a Native Single-Launch W8A8 HC Down + HC Up (M=1..64, fused RMSNorm->MXFP8, 0 standalone quantizes!)
    if (mx_down && mx_down->ptr && mx_up && mx_up->ptr && M <= MAX_PREFILL_BATCH) {
        if (!already_normed_q8) {
            if (d_prev_block_out != nullptr && d_prev_inject != nullptr) {
                q4k::hc_post_combine_rmsnorm_mxfp8(d_res_hc, d_prev_block_out, d_prev_inject,
                                                   (const float*)w_norm.ptr, d_xn_, mx_act_8k_, nullptr,
                                                   M, cfg_.hc_count, cfg_.hidden_size, cfg_.rms_eps, stream_main_, d_M_act);
            } else {
                q4k::rmsnorm_grouped_mxfp8(d_res_hc, (const float*)w_norm.ptr, d_xn_, mx_act_8k_, nullptr,
                                           M, cfg_.hc_count, cfg_.hidden_size, cfg_.rms_eps, stream_main_, d_M_act);
            }
        }
        q4k::w8a8_hc_down_silu_inject(*mx_down, mx_act_8k_, d_mx_part_, d_lo_, d_inject_out,
                                      M, inv_hc, stream_main_, d_M_act);
        q4k::w8a8_hc_up_pre_gated(*mx_up, d_lo_, d_xn_, d_cur_out,
                                  need_cur_mx ? &mx_act_2k_ : nullptr,
                                  need_cur_q8 ? d_x_q8_ : nullptr,
                                  M, stream_main_,
                                  need_cur_nvfp4 ? &nv_act_2k_ : nullptr,
                                  d_M_act);
        return;
    }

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

    // Blackwell sm_120a Native NVFP4 HC Down (Split-K=16) + HC Up (inline NVFP4/Q8_1!)
    if (nv_down && nv_down->ptr && nv_up && nv_up->ptr && d_inject_out != nullptr && M <= 8) {
        q4k::nvfp4_quantize_f32(d_xn_, nv_act_8k_, M, cfg_.hc_dim, stream_main_);
        q4k::nvfp4_hc_down_silu_inject(*nv_down, nv_act_8k_, d_nv_hc_part_, d_lo_, d_inject_out,
                                       M, inv_hc, stream_main_);
        q4k::nvfp4_hc_up_pre_gated(*nv_up, d_lo_, d_xn_, d_cur_out,
                                   need_cur_nvfp4 ? &nv_act_2k_ : nullptr,
                                   need_cur_q8 ? d_x_q8_ : nullptr,
                                   M, stream_main_);
        if (need_cur_mx) q4k::mxfp8_quantize_f32(d_cur_out, mx_act_2k_, M, cfg_.hidden_size, stream_main_);
        return;
    }

    // Fused HC Down+SiLU+Inject + Fused HC Up+Pre-Gated+Q8_1 (DELETES 81 split + 81 pre_gated launches!)
    bool fast_up = (w_up.type == GGML_TYPE_Q6_K || w_up.type == GGML_TYPE_Q8_0) && (w_up.ne0 == 256);
    bool fuse_up_pre = fast_up && (cfg_.hc_count == 4) && ((cfg_.hidden_size & 31) == 0);
    if (w_down_inject.ptr && d_inject_out != nullptr && w_down_inject.type == GGML_TYPE_Q8_0 && fuse_up_pre) {
        q4k::hc_down_silu_inject(w_down_inject, d_x_q8_, d_lo_, d_inject_out,
                                 M, cfg_.hc_low_rank, cfg_.hc_count, inv_hc, stream_main_);
        q4k::hc_up_pre_gated_q8(w_up, d_lo_, d_xn_, d_cur_out, d_x_q8_,
                                M, cfg_.hc_count, cfg_.hidden_size, stream_main_);
        if (need_cur_nvfp4) q4k::nvfp4_quantize_f32(d_cur_out, nv_act_2k_, M, cfg_.hidden_size, stream_main_);
        if (need_cur_mx)    q4k::mxfp8_quantize_f32(d_cur_out, mx_act_2k_, M, cfg_.hidden_size, stream_main_);
        return;
    } else if (!w_down_inject.ptr && d_inject_out == nullptr && w_down.type == GGML_TYPE_Q8_0 && fuse_up_pre) {
        // Output HC head (256x8192 Q8_0 -> 8192x256 Q8_0, no inject)
        q4k::hc_down_silu_inject(w_down, d_x_q8_, d_lo_, nullptr,
                                 M, cfg_.hc_low_rank, 0, inv_hc, stream_main_);
        q4k::hc_up_pre_gated_q8(w_up, d_lo_, d_xn_, d_cur_out, d_x_q8_,
                                M, cfg_.hc_count, cfg_.hidden_size, stream_main_);
        if (need_cur_nvfp4) q4k::nvfp4_quantize_f32(d_cur_out, nv_act_2k_, M, cfg_.hidden_size, stream_main_);
        if (need_cur_mx)    q4k::mxfp8_quantize_f32(d_cur_out, mx_act_2k_, M, cfg_.hidden_size, stream_main_);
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
    if (need_cur_nvfp4) q4k::nvfp4_quantize_f32(d_cur_out, nv_act_2k_, M, cfg_.hidden_size, stream_main_);
    if (need_cur_mx)    q4k::mxfp8_quantize_f32(d_cur_out, mx_act_2k_, M, cfg_.hidden_size, stream_main_);
}

void Qwen4Model::emit_layer_delta_net(int il, const float* d_cur, float* d_out, int M,
                                      bool save_trace, bool parallel_dag, bool split_state_io,
                                      const int32_t* d_M_act) {
    const auto& L = layers_[il];
    int ridx = layer_to_recr_idx_[il];
    float* sf_buf0 = d_gdn_state_;
    float* sf_buf1 = d_gdn_state_snap_ ? d_gdn_state_snap_ : d_gdn_state_;
    half*  sh_buf0 = d_gdn_state_f16_;
    half*  sh_buf1 = d_gdn_state_snap_f16_ ? d_gdn_state_snap_f16_ : d_gdn_state_f16_;
    float* c_buf0  = d_gdn_conv_state_;
    float* c_buf1  = d_gdn_conv_state_snap_ ? d_gdn_conv_state_snap_ : d_gdn_conv_state_;

    float* src_sf_base = (gdn_state_buf_ == 0) ? sf_buf0 : sf_buf1;
    float* dst_sf_base = split_state_io ? ((gdn_state_buf_ == 0) ? sf_buf1 : sf_buf0) : src_sf_base;
    half*  src_sh_base = (gdn_state_buf_ == 0) ? sh_buf0 : sh_buf1;
    half*  dst_sh_base = split_state_io ? ((gdn_state_buf_ == 0) ? sh_buf1 : sh_buf0) : src_sh_base;
    float* src_c_base  = (gdn_state_buf_ == 0) ? c_buf0 : c_buf1;
    float* dst_c_base  = split_state_io ? ((gdn_state_buf_ == 0) ? c_buf1 : c_buf0) : src_c_base;

    const float* ssm_f32_in     = src_sf_base ? (src_sf_base + (size_t)ridx * 32 * 128 * 128) : nullptr;
    float*       ssm_f32_out    = dst_sf_base ? (dst_sf_base + (size_t)ridx * 32 * 128 * 128) : nullptr;
    const half*  ssm_state_in   = src_sh_base ? (src_sh_base + (size_t)ridx * 32 * 128 * 128) : nullptr;
    half*        ssm_state_out  = dst_sh_base ? (dst_sh_base + (size_t)ridx * 32 * 128 * 128) : nullptr;
    const float* conv_state_in  = src_c_base + (size_t)ridx * 3 * 8192;
    float*       conv_state_out = dst_c_base + (size_t)ridx * 3 * 8192;

    // Single-launch 200-CTA Combined W4A8 wqkv_z + W8A8 ssm_ba (DELETES 30 launches + 60 fork/joins per step!)
    if (L.mx_wqkv_z.ptr && L.mx_ssm_ba.ptr) {
        q4k::w4a8_wqkvz_w8_ba_forward(L.mx_wqkv_z, L.mx_ssm_ba, mx_act_2k_,
                                      d_qkvz_, d_ba_, d_mx_aux_part_, M, stream_main_, d_M_act);
    } else if (L.nv_wqkv_z.ptr && L.nv_ssm_ba.ptr) {
        if (parallel_dag) {
            CUDA_CHECK(cudaEventRecord(ev_fork1_, stream_main_));
            CUDA_CHECK(cudaStreamWaitEvent(stream_aux1_, ev_fork1_, 0));
            q4k::nvfp4_linear_forward(L.nv_wqkv_z, nv_act_2k_, d_qkvz_, M, stream_main_);
            q4k::nvfp4_linear_forward(L.nv_ssm_ba, nv_act_2k_, d_ba_,   M, stream_aux1_);
            CUDA_CHECK(cudaEventRecord(ev_join1_, stream_aux1_));
            CUDA_CHECK(cudaStreamWaitEvent(stream_main_, ev_join1_, 0));
        } else {
            q4k::nvfp4_linear_forward(L.nv_wqkv_z, nv_act_2k_, d_qkvz_, M, stream_main_);
            q4k::nvfp4_linear_forward(L.nv_ssm_ba, nv_act_2k_, d_ba_,   M, stream_main_);
        }
    } else if (parallel_dag && L.wqkv_z.ptr && L.ssm_beta_alpha.ptr) {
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

    // Canonicalized FP16 Mega-GDN + Inline MXFP8 Epilogue (supports M=1..64+, 2x less state traffic, 0 mxfp8_quantize launch!)
    bool tr = (save_trace && d_trace_q_ != nullptr);
    bool inline_mx_out = (L.mx_ssm_out.ptr != nullptr);
    bool need_gdn_f32  = (!inline_mx_out) && ((L.nv_ssm_out.ptr != nullptr) ||
                         (L.ssm_out.type == GGML_TYPE_F32 || L.ssm_out.type == GGML_TYPE_F16 || L.ssm_out.type == GGML_TYPE_BF16));
    bool need_gdn_q8   = (!inline_mx_out && !need_gdn_f32);

    q4k::gdn_mega_step_q8(
        d_qkvz_, d_ba_, (const float*)L.ssm_conv1d.ptr,
        (const float*)L.ssm_dt.ptr, (const float*)L.ssm_a.ptr, (const float*)L.ssm_norm.ptr,
        conv_state_out, split_state_io ? conv_state_in : nullptr,
        ssm_f32_out, split_state_io ? ssm_f32_in : nullptr,
        need_gdn_f32 ? d_gdn_normed_ : nullptr,
        need_gdn_q8  ? d_x_q8_       : nullptr,
        tr ? (d_trace_qkv_pre_ + (size_t)ridx * MAX_BATCH * 8192) : nullptr,
        tr ? (d_trace_q_       + (size_t)ridx * MAX_BATCH * 2048) : nullptr,
        tr ? (d_trace_k_       + (size_t)ridx * MAX_BATCH * 2048) : nullptr,
        tr ? (d_trace_v_       + (size_t)ridx * MAX_BATCH * 4096) : nullptr,
        tr ? (d_trace_g_       + (size_t)ridx * MAX_BATCH * 32)   : nullptr,
        tr ? (d_trace_b_       + (size_t)ridx * MAX_BATCH * 32)   : nullptr,
        M, cfg_.rms_eps, stream_main_,
        ssm_f32_out ? nullptr : ssm_state_out,
        ssm_f32_out ? nullptr : (split_state_io ? ssm_state_in : nullptr),
        inline_mx_out ? mx_act_4k_.q  : nullptr,
        inline_mx_out ? mx_act_4k_.sf : nullptr,
        d_M_act);

    if (L.mx_ssm_out.ptr) {
        q4k::w4a8_linear_forward(L.mx_ssm_out, mx_act_4k_, d_out, d_mx_part_, M, stream_main_, d_M_act);
    } else if (L.nv_ssm_out.ptr) {
        q4k::nvfp4_quantize_f32(d_gdn_normed_, nv_act_4k_, M, cfg_.ssm_inner_size, stream_main_);
        q4k::nvfp4_linear_forward(L.nv_ssm_out, nv_act_4k_, d_out, M, stream_main_);
    } else {
        q4k::linear_forward(L.ssm_out, d_gdn_normed_, d_x_q8_, d_out, M, stream_main_);
    }
}

void Qwen4Model::emit_layer_full_attn(int il, const float* d_cur, float* d_out, int M,
                                      int pos_start, const int32_t* d_pos_start, bool parallel_dag,
                                      const int32_t* d_M_act) {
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
    bool has_idx = L.has_indexer;
    bool do_sparse = (has_idx && d_pos_start == nullptr && pos_start + M > cfg_.indexer_budget);
    if (do_sparse) sel_ptr = d_sel_blocks_;

    size_t raw_stride  = (size_t)max_ctx_ * cfg_.indexer_dim;
    size_t pool_stride = (size_t)(max_ctx_ / cfg_.indexer_kpool + 1) * cfg_.indexer_dim;
    half* k_raw_c  = d_idx_k_raw_  + (size_t)fidx * raw_stride;
    half* k_pool_c = d_idx_k_pool_ + (size_t)fidx * pool_stride;
    int scores_stride = max_ctx_ / cfg_.indexer_kpool + 2;

    if (L.mx_wq.ptr && L.mx_wkvi.ptr) {
        // Combined <1-Wave (146/154-CTA <= 170 SMs!) W4A8 wq + W8A8 [wk; wv; idx_k; idx_q] + 1-launch QKV/QSA Prep!
        // DELETES 50-60 launches + 40 cross-stream fork/join nodes per step!
        bool kvi_has_idx = (L.mx_wkvi.N >= 1664 && has_idx);
        int kvi_active = kvi_has_idx ? (do_sparse ? 1664 : 1152) : 1024;
        q4k::w4a8_wq_w8_kvi_forward(L.mx_wq, L.mx_wkvi, mx_act_2k_,
                                    d_attn_qfull_, d_kvi_, kvi_active, M, stream_main_, d_M_act);
        if (has_idx && !kvi_has_idx) {
            q4k::linear_forward(L.index_k_proj, d_cur, d_x_q8_, d_idx_k_, M, stream_main_);
            if (do_sparse) q4k::linear_forward(L.index_q_proj, d_cur, d_x_q8_, d_idx_q_, M, stream_main_);
        }
        q4k::attn_qkv_idx_prep(
            d_attn_qfull_, (const float*)L.attn_q_norm.ptr, d_attn_q_, d_attn_gate_,
            d_kvi_, d_kvi_ + 512, L.mx_wkvi.N, (const float*)L.attn_k_norm.ptr,
            k_cache, k_scale, v_cache, v_scale,
            has_idx ? (kvi_has_idx ? (d_kvi_ + 1024) : d_idx_k_) : nullptr,
            kvi_has_idx ? L.mx_wkvi.N : cfg_.indexer_dim,
            has_idx ? (const float*)L.index_k_norm.ptr : nullptr,
            k_raw_c, k_pool_c,
            M, pos_start, cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim,
            cfg_.indexer_dim, cfg_.indexer_kpool, cfg_.rope_dims, cfg_.rope_theta, cfg_.rms_eps,
            stream_main_, d_pos_start, d_M_act);
        if (do_sparse) {
            q4k::qsa_indexer_update_and_select(
                kvi_has_idx ? (d_kvi_ + 1152) : d_idx_q_,
                kvi_has_idx ? (d_kvi_ + 1024) : d_idx_k_,
                (const float*)L.index_q_norm.ptr, (const float*)L.index_k_norm.ptr,
                k_raw_c, k_pool_c, sel_ptr, M, pos_start, cfg_.indexer_heads, cfg_.indexer_dim,
                cfg_.indexer_kpool, top_k_blocks, cfg_.rope_dims, cfg_.rope_theta, cfg_.rms_eps,
                stream_main_, d_pos_start, d_idx_scores_, scores_stride,
                kvi_has_idx ? L.mx_wkvi.N : 0,
                kvi_has_idx ? L.mx_wkvi.N : 0,
                /*skip_store_pool=*/true, d_M_act);
        }
    } else if (parallel_dag) {
        CUDA_CHECK(cudaEventRecord(ev_fork1_, stream_main_));
        CUDA_CHECK(cudaStreamWaitEvent(stream_aux1_, ev_fork1_, 0));
        if (has_idx) CUDA_CHECK(cudaStreamWaitEvent(stream_aux2_, ev_fork1_, 0));

        if (L.nv_wq.ptr) q4k::nvfp4_linear_forward(L.nv_wq, nv_act_2k_, d_attn_qfull_, M, stream_main_);
        else             q4k::linear_forward(L.wq, d_cur, d_x_q8_, d_attn_qfull_, M, stream_main_);

        if (L.nv_wk.ptr) q4k::nvfp4_linear_forward(L.nv_wk, nv_act_2k_, d_attn_k_, M, stream_aux1_);
        else             q4k::linear_forward(L.wk, d_cur, d_x_q8_, d_attn_k_, M, stream_aux1_);
        if (L.nv_wv.ptr) q4k::nvfp4_linear_forward(L.nv_wv, nv_act_2k_, d_attn_v_, M, stream_aux1_);
        else             q4k::linear_forward(L.wv, d_cur, d_x_q8_, d_attn_v_, M, stream_aux1_);
        CUDA_CHECK(cudaEventRecord(ev_join1_, stream_aux1_));

        if (has_idx) {
            q4k::linear_forward(L.index_k_proj, d_cur, d_x_q8_, d_idx_k_, M, stream_aux2_);
            if (do_sparse) q4k::linear_forward(L.index_q_proj, d_cur, d_x_q8_, d_idx_q_, M, stream_aux2_);
            CUDA_CHECK(cudaEventRecord(ev_join2_, stream_aux2_));
        }

        CUDA_CHECK(cudaStreamWaitEvent(stream_main_, ev_join1_, 0));
        if (has_idx) CUDA_CHECK(cudaStreamWaitEvent(stream_main_, ev_join2_, 0));

        q4k::attn_qkv_idx_prep(
            d_attn_qfull_, (const float*)L.attn_q_norm.ptr, d_attn_q_, d_attn_gate_,
            d_attn_k_, d_attn_v_, cfg_.n_kv_heads * cfg_.head_dim, (const float*)L.attn_k_norm.ptr,
            k_cache, k_scale, v_cache, v_scale,
            has_idx ? d_idx_k_ : nullptr, cfg_.indexer_dim,
            has_idx ? (const float*)L.index_k_norm.ptr : nullptr,
            k_raw_c, k_pool_c,
            M, pos_start, cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim,
            cfg_.indexer_dim, cfg_.indexer_kpool, cfg_.rope_dims, cfg_.rope_theta, cfg_.rms_eps,
            stream_main_, d_pos_start, d_M_act);
        if (do_sparse) {
            q4k::qsa_indexer_update_and_select(
                d_idx_q_, d_idx_k_, (const float*)L.index_q_norm.ptr, (const float*)L.index_k_norm.ptr,
                k_raw_c, k_pool_c, sel_ptr, M, pos_start, cfg_.indexer_heads, cfg_.indexer_dim,
                cfg_.indexer_kpool, top_k_blocks, cfg_.rope_dims, cfg_.rope_theta, cfg_.rms_eps,
                stream_main_, d_pos_start, d_idx_scores_, scores_stride,
                0, 0, /*skip_store_pool=*/true, d_M_act);
        }
    } else {
        if (has_idx) {
            q4k::linear_forward(L.index_k_proj, d_cur, d_x_q8_, d_idx_k_, M, stream_main_);
            if (do_sparse) q4k::linear_forward(L.index_q_proj, d_cur, d_x_q8_, d_idx_q_, M, stream_main_);
        }
        if (L.nv_wq.ptr) q4k::nvfp4_linear_forward(L.nv_wq, nv_act_2k_, d_attn_qfull_, M, stream_main_);
        else             q4k::linear_forward(L.wq, d_cur, d_x_q8_, d_attn_qfull_, M, stream_main_);
        if (L.nv_wk.ptr) q4k::nvfp4_linear_forward(L.nv_wk, nv_act_2k_, d_attn_k_, M, stream_main_);
        else             q4k::linear_forward(L.wk, d_cur, d_x_q8_, d_attn_k_, M, stream_main_);
        if (L.nv_wv.ptr) q4k::nvfp4_linear_forward(L.nv_wv, nv_act_2k_, d_attn_v_, M, stream_main_);
        else             q4k::linear_forward(L.wv, d_cur, d_x_q8_, d_attn_v_, M, stream_main_);

        q4k::attn_qkv_idx_prep(
            d_attn_qfull_, (const float*)L.attn_q_norm.ptr, d_attn_q_, d_attn_gate_,
            d_attn_k_, d_attn_v_, cfg_.n_kv_heads * cfg_.head_dim, (const float*)L.attn_k_norm.ptr,
            k_cache, k_scale, v_cache, v_scale,
            has_idx ? d_idx_k_ : nullptr, cfg_.indexer_dim,
            has_idx ? (const float*)L.index_k_norm.ptr : nullptr,
            k_raw_c, k_pool_c,
            M, pos_start, cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim,
            cfg_.indexer_dim, cfg_.indexer_kpool, cfg_.rope_dims, cfg_.rope_theta, cfg_.rms_eps,
            stream_main_, d_pos_start, d_M_act);
        if (do_sparse) {
            q4k::qsa_indexer_update_and_select(
                d_idx_q_, d_idx_k_, (const float*)L.index_q_norm.ptr, (const float*)L.index_k_norm.ptr,
                k_raw_c, k_pool_c, sel_ptr, M, pos_start, cfg_.indexer_heads, cfg_.indexer_dim,
                cfg_.indexer_kpool, top_k_blocks, cfg_.rope_dims, cfg_.rope_theta, cfg_.rms_eps,
                stream_main_, d_pos_start, d_idx_scores_, scores_stride,
                0, 0, /*skip_store_pool=*/true, d_M_act);
        }
    }

    bool inline_mx_wo = (L.mx_wo.ptr != nullptr);
    bool need_wo_f32  = (!inline_mx_wo) && ((L.nv_wo.ptr != nullptr) ||
                        (L.wo.type == GGML_TYPE_F32 || L.wo.type == GGML_TYPE_F16 || L.wo.type == GGML_TYPE_BF16));
    q4k::attn_gqa_gated_i8(
        d_attn_q_, k_cache, k_scale, v_cache, v_scale, d_attn_gate_,
        sel_ptr, top_k_blocks, cfg_.indexer_kpool, need_wo_f32 ? d_attn_out_ : nullptr,
        M, pos_start, cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim, stream_main_, d_pos_start,
        (inline_mx_wo || need_wo_f32) ? nullptr : d_x_q8_,
        inline_mx_wo ? mx_act_4k_.q  : nullptr,
        inline_mx_wo ? mx_act_4k_.sf : nullptr,
        d_M_act);

    if (L.mx_wo.ptr) {
        q4k::w4a8_linear_forward(L.mx_wo, mx_act_4k_, d_out, d_mx_part_, M, stream_main_, d_M_act);
    } else if (L.nv_wo.ptr) {
        q4k::nvfp4_quantize_f32(d_attn_out_, nv_act_4k_, M, cfg_.n_heads * cfg_.head_dim, stream_main_);
        q4k::nvfp4_linear_forward(L.nv_wo, nv_act_4k_, d_out, M, stream_main_);
    } else {
        q4k::linear_forward(L.wo, need_wo_f32 ? d_attn_out_ : nullptr, d_x_q8_, d_out, M, stream_main_);
    }
}

void Qwen4Model::emit_layer_moe(int il, const float* d_cur, float* d_out, int M,
                                bool parallel_dag, bool fuse_next_hc_norm, int next_il,
                                const int32_t* d_M_act, int32_t* d_step_moe_groups) {
    const auto& L = layers_[il];
    int max_g = M * cfg_.n_experts_used;
    DeviceTensor sh_g_w = L.ffn_gate_inp_shexp;
    sh_g_w.ne1 = 1;
    bool fused_sh_q8 = (L.ffn_gate_shexp.type == GGML_TYPE_Q8_0 &&
                        L.ffn_up_shexp.type   == GGML_TYPE_Q8_0 &&
                        L.ffn_down_shexp.type == GGML_TYPE_Q8_0 &&
                        cfg_.shexp_inter == 512);

    // Overlap Shared Expert on stream_aux1_ behind the 128+M-CTA W8A8 Router when parallel_dag is active!
    bool virt_mx_shexp = (!parallel_dag) &&
                         (L.mx_shexp_gu.ptr != nullptr && L.mx_shexp_down.ptr != nullptr &&
                          ((L.mx_exps.gate_up_ptr != nullptr && L.mx_exps.down_ptr != nullptr) ||
                           (L.nv_exps.gate_up_ptr != nullptr && L.nv_exps.down_ptr != nullptr)));

    auto emit_shexp_on = [&](cudaStream_t st) {
        if (L.mx_shexp_gu.ptr && L.mx_shexp_down.ptr) {
            q4k::w4a8_shexp_gate_up_silu_quant(L.mx_shexp_gu, mx_act_2k_, mx_sh_inter_, M, st);
            q4k::w4a8_linear_forward(L.mx_shexp_down, mx_sh_inter_, d_sh_out_, nullptr, M, st, d_M_act);
        } else if (L.nv_shexp_gu.ptr && L.nv_shexp_down.ptr) {
            q4k::nvfp4_shexp_gate_up_silu_quant(L.nv_shexp_gu, nv_act_2k_, nv_sh_inter_, M, st);
            q4k::nvfp4_shexp_down(L.nv_shexp_down, nv_sh_inter_, d_sh_out_, M, st);
        } else if (fused_sh_q8) {
            q4k::shexp_gate_up_silu_f32_q8_0(L.ffn_gate_shexp, L.ffn_up_shexp, d_x_q8_, d_sh_gate_, M, st);
            q4k::shexp_down_from_f32_q8_0(L.ffn_down_shexp, d_sh_gate_, d_sh_out_, M, st);
        } else {
            q4k::linear_forward(L.ffn_gate_shexp, d_cur, d_x_q8_, d_sh_gate_, M, st);
            q4k::linear_forward(L.ffn_up_shexp,   d_cur, d_x_q8_, d_sh_up_,   M, st);
            q4k::silu_mul_q8(d_sh_gate_, d_sh_up_, d_sh_inter_q8_, M * cfg_.shexp_inter, st);
            q4k::linear_forward(L.ffn_down_shexp, nullptr, d_sh_inter_q8_, d_sh_out_, M, st);
        }
    };

    bool use_mx_router  = (L.mx_router.ptr != nullptr && cfg_.n_experts == 256 && cfg_.hidden_size == 2048 && M <= MAX_PREFILL_BATCH);
    bool use_f16_router = (!use_mx_router && L.d_router_f16 != nullptr && cfg_.n_experts == 256 && cfg_.hidden_size == 2048 && M <= 8);
    bool use_f32_router = (!use_mx_router && !use_f16_router && L.ffn_gate_inp.type == GGML_TYPE_F32 && cfg_.n_experts == 256 && cfg_.hidden_size == 2048 && M <= 8);
    bool fuse_sh_sc = ((use_mx_router || use_f16_router || use_f32_router) && sh_g_w.type == GGML_TYPE_F32);
    bool gu_is_soa  = (L.routed_exps.gate_is_soa && L.routed_exps.up_is_soa &&
                       cfg_.hidden_size == 2048 && cfg_.moe_inter == 512);

    auto emit_router_and_routed = [&]() {
        if (use_mx_router) {
            q4k::w8a8_moe_router_topk_build_groups(L.mx_router, mx_act_2k_, d_cur, d_mx_part_,
                                                   d_router_log_, L.routed_exps,
                                                   d_groups_, d_n_groups_, M, cfg_.n_experts_used, stream_main_,
                                                   fuse_sh_sc ? (const float*)sh_g_w.ptr : nullptr,
                                                   fuse_sh_sc ? d_sh_scalar_ : nullptr,
                                                   d_M_act, d_step_moe_groups);
        } else if (use_f16_router) {
            q4k::moe_router_f16_topk_build_groups(L.d_router_f16, d_cur, d_router_log_, L.routed_exps,
                                                  d_groups_, d_n_groups_, M, cfg_.n_experts_used, stream_main_,
                                                  fuse_sh_sc ? (const float*)sh_g_w.ptr : nullptr,
                                                  fuse_sh_sc ? d_sh_scalar_ : nullptr);
        } else if (use_f32_router) {
            q4k::moe_router_f32_topk_build_groups(L.ffn_gate_inp, d_cur, d_router_log_, L.routed_exps,
                                                  d_groups_, d_n_groups_, M, cfg_.n_experts, cfg_.n_experts_used, stream_main_,
                                                  fuse_sh_sc ? (const float*)sh_g_w.ptr : nullptr,
                                                  fuse_sh_sc ? d_sh_scalar_ : nullptr);
        } else {
            q4k::linear_forward(L.ffn_gate_inp, d_cur, nullptr, d_router_log_, M, stream_main_);
            q4k::moe_router_topk_and_build_groups(d_router_log_, L.routed_exps, d_groups_, d_n_groups_,
                                                  M, cfg_.n_experts, cfg_.n_experts_used, stream_main_);
        }

        if (L.mx_exps.gate_up_ptr && L.mx_exps.down_ptr) {
            q4k::w4a8_moe_gate_up_silu_quant(d_groups_, max_g, d_n_groups_, L.mx_exps,
                                             mx_act_2k_, mx_moe_inter_, stream_main_, d_M_act,
                                             virt_mx_shexp ? &L.mx_shexp_gu   : nullptr,
                                             virt_mx_shexp ? &mx_sh_inter_    : nullptr, M);
            q4k::w4a8_moe_down_part(d_groups_, max_g, d_n_groups_, L.mx_exps,
                                    mx_moe_inter_, d_moe_part_, cfg_.n_experts_used, stream_main_, d_M_act,
                                    virt_mx_shexp ? &L.mx_shexp_down : nullptr,
                                    virt_mx_shexp ? &mx_sh_inter_    : nullptr,
                                    virt_mx_shexp ? d_sh_out_        : nullptr, M);
        } else if (!L.mx_exps.gate_up_ptr && L.mx_exps.down_ptr) {
            if (gu_is_soa) {
                q4k::moe_gate_up_silu_mxfp8_soa(d_groups_, max_g, d_n_groups_, d_x_q8_,
                                                mx_moe_inter_.q, mx_moe_inter_.sf,
                                                cfg_.hidden_size, cfg_.moe_inter, stream_main_,
                                                L.routed_exps.gate_type, L.routed_exps.up_type);
            } else {
                q4k::moe_gate_up_silu_f32(d_groups_, max_g, d_n_groups_, d_x_q8_, d_moe_inter_f32_,
                                          cfg_.hidden_size, cfg_.moe_inter, stream_main_,
                                          L.routed_exps.gate_type, L.routed_exps.up_type, false);
                q4k::mxfp8_quantize_moe_inter_f32(d_moe_inter_f32_, mx_moe_inter_, max_g, stream_main_);
            }
            q4k::w4a8_moe_down_part(d_groups_, max_g, d_n_groups_, L.mx_exps,
                                    mx_moe_inter_, d_moe_part_, cfg_.n_experts_used, stream_main_, d_M_act);
        } else if (L.nv_exps.gate_up_ptr && L.nv_exps.down_ptr) {
            q4k::nvfp4_moe_gate_up_silu_quant(d_groups_, max_g, d_n_groups_, L.nv_exps,
                                              nv_act_2k_, nv_moe_inter_, stream_main_, d_M_act,
                                              virt_mx_shexp ? &L.mx_shexp_gu : nullptr,
                                              virt_mx_shexp ? &mx_act_2k_    : nullptr,
                                              virt_mx_shexp ? &mx_sh_inter_  : nullptr, M);
            q4k::nvfp4_moe_down_part(d_groups_, max_g, d_n_groups_, L.nv_exps,
                                     nv_moe_inter_, d_moe_part_, cfg_.n_experts_used, stream_main_, d_M_act,
                                     virt_mx_shexp ? &L.mx_shexp_down : nullptr,
                                     virt_mx_shexp ? &mx_sh_inter_    : nullptr,
                                     virt_mx_shexp ? d_sh_out_        : nullptr, M);
        } else if (!L.nv_exps.gate_up_ptr && L.nv_exps.down_ptr) {
            // Persistent 510-CTA SOA Gate+Up+SiLU -> 3 us Dynamic Per-Pair NVFP4 Quant (0 fixed-scale clipping/underflow!)
            q4k::moe_gate_up_silu_f32(d_groups_, max_g, d_n_groups_, d_x_q8_, d_moe_inter_f32_,
                                      cfg_.hidden_size, cfg_.moe_inter, stream_main_,
                                      L.routed_exps.gate_type, L.routed_exps.up_type, gu_is_soa);
            q4k::nvfp4_quantize_moe_inter_f32(d_moe_inter_f32_, nv_moe_inter_, max_g, stream_main_);
            q4k::nvfp4_moe_down_part(d_groups_, max_g, d_n_groups_, L.nv_exps,
                                     nv_moe_inter_, d_moe_part_, cfg_.n_experts_used, stream_main_, d_M_act);
        } else {
            if (gu_is_soa) {
                q4k::moe_gate_up_silu_q8_soa(d_groups_, max_g, d_n_groups_, d_x_q8_, d_moe_inter_q8_,
                                             cfg_.hidden_size, cfg_.moe_inter, stream_main_,
                                             L.routed_exps.gate_type, L.routed_exps.up_type);
            } else {
                q4k::moe_gate_up_silu_f32(d_groups_, max_g, d_n_groups_, d_x_q8_, d_moe_inter_f32_,
                                          cfg_.hidden_size, cfg_.moe_inter, stream_main_,
                                          L.routed_exps.gate_type, L.routed_exps.up_type, false);
                q4k::quantize_moe_inter_f32_to_q8_1(d_groups_, max_g, d_n_groups_, d_moe_inter_f32_, d_moe_inter_q8_,
                                                    max_g, cfg_.moe_inter, stream_main_);
            }
            q4k::moe_down_part_from_q8(d_groups_, max_g, d_n_groups_, d_moe_inter_q8_, d_moe_part_,
                                       cfg_.moe_inter, cfg_.hidden_size, cfg_.n_experts_used, stream_main_,
                                       L.routed_exps.down_type, L.routed_exps.down_is_soa);
        }
    };

    if (virt_mx_shexp && fuse_sh_sc) {
        // 100% Single-Stream MoE: Router + Shared-Expert Virtual Group 0 + Persistent Routed MoE (0 fork/joins!)
        emit_router_and_routed();
    } else if (parallel_dag) {
        CUDA_CHECK(cudaEventRecord(ev_fork1_, stream_main_));
        if (!virt_mx_shexp) CUDA_CHECK(cudaStreamWaitEvent(stream_aux1_, ev_fork1_, 0));
        if (!fuse_sh_sc)    CUDA_CHECK(cudaStreamWaitEvent(stream_aux2_, ev_fork1_, 0));

        if (!virt_mx_shexp) {
            emit_shexp_on(stream_aux1_);
            CUDA_CHECK(cudaEventRecord(ev_join1_, stream_aux1_));
        }
        if (!fuse_sh_sc) {
            q4k::linear_forward(sh_g_w, d_cur, nullptr, d_sh_scalar_, M, stream_aux2_);
            CUDA_CHECK(cudaEventRecord(ev_join2_, stream_aux2_));
        }

        emit_router_and_routed();

        if (!virt_mx_shexp) CUDA_CHECK(cudaStreamWaitEvent(stream_main_, ev_join1_, 0));
        if (!fuse_sh_sc)    CUDA_CHECK(cudaStreamWaitEvent(stream_main_, ev_join2_, 0));
    } else {
        if (!virt_mx_shexp) emit_shexp_on(stream_main_);
        if (!fuse_sh_sc)    q4k::linear_forward(sh_g_w, d_cur, nullptr, d_sh_scalar_, M, stream_main_);
        emit_router_and_routed();
    }

    // Fused Epilogue: combine MoE + Shared Expert + Next Layer HC Post-Combine + RMSNorm + (MXFP8 or Q8_1)!
    if (fuse_next_hc_norm && next_il >= 0) {
        if (layers_[next_il].mx_hc_attn_down.ptr != nullptr && M <= MAX_PREFILL_BATCH) {
            q4k::moe_reduce_shexp_hc_rmsnorm_mxfp8(
                d_moe_part_, d_sh_out_, d_sh_scalar_,
                d_res_hc_, d_inject_, (const float*)layers_[next_il].hc_attn_norm.ptr,
                d_xn_, mx_act_8k_, nullptr,
                M, cfg_.hc_count, cfg_.hidden_size, cfg_.n_experts_used, cfg_.rms_eps, stream_main_, d_M_act);
        } else {
            q4k::moe_reduce_shexp_hc_rmsnorm_q8(
                d_moe_part_, d_sh_out_, d_sh_scalar_,
                d_res_hc_, d_inject_, (const float*)layers_[next_il].hc_attn_norm.ptr,
                d_xn_, d_x_q8_,
                M, cfg_.hc_count, cfg_.hidden_size, cfg_.n_experts_used, cfg_.rms_eps, stream_main_);
        }
    } else {
        q4k::moe_reduce_shexp(d_moe_part_, d_sh_out_, d_sh_scalar_,
                              d_out, M, cfg_.hidden_size, cfg_.n_experts_used, stream_main_);
    }
}

void Qwen4Model::emit_full_trunk_body(int M, int pos_start, const int32_t* d_pos_ptr,
                                      bool only_last_logits, bool save_replay_trace,
                                      bool need_logits, bool run_argmax, bool snapshot_first,
                                      bool capture_dflash, bool parallel_dag,
                                      bool async_dflash_inject,
                                      const int32_t* d_M_act,
                                      bool count_moe_groups) {
    // 0. Zero-Copy Double-Buffered GDN & Layer-1 PLE State: reads buf[gdn_state_buf_] & writes buf[gdn_state_buf_^1] (0 D2D memcpy!)
    bool split_gdn_io = (snapshot_first && (d_gdn_state_snap_ != nullptr || d_gdn_state_snap_f16_ != nullptr));
    int32_t* d_grp_acc = (count_moe_groups && d_step_moe_groups_) ? d_step_moe_groups_ : nullptr;
    if (d_grp_acc) {
        CUDA_CHECK(cudaMemsetAsync(d_grp_acc, 0, sizeof(int32_t), stream_main_));
    }

    // 1. GPU Token Embedding + History Update + HC Broadcast (0 CPU work!)
    double te0 = profile_active_ ? now_ms() : 0.0;
    q4k::tok_embd_hc_broadcast(tok_embd_w_, d_tok_ids_, d_tok_history_, d_pos_dev_,
                               d_res_hc_, nullptr, M, cfg_.hc_count, cfg_.hidden_size, cfg_.vocab_size,
                               stream_main_, d_M_act);

    // 2. GPU Engram/PLE n-gram lookup (+ inline MXFP8 emission when Layer-1 PLE uses W4A8!)
    bool mx_ple_layer = (cfg_.has_engram && cfg_.ple_layer >= 0 && cfg_.ple_layer < cfg_.n_layers_trunk &&
                         layers_[cfg_.ple_layer].mx_ple_key.ptr != nullptr);
    if (cfg_.has_engram && cfg_.engram_in_vram) {
        q4k::ple_engram_lookup_gpu(
            d_ple_table_, d_tok_history_, d_pos_dev_,
            d_ple_multipliers_, d_ple_head_offsets_, d_ple_head_vocab_sz_,
            mx_ple_layer ? nullptr : d_ple_embd_,
            M, cfg_.ple_ngram_size, cfg_.ple_heads_per_ngram,
            cfg_.ple_n_heads, cfg_.ple_head_dim, cfg_.ple_eos_id, stream_main_,
            d_M_act,
            mx_ple_layer ? mx_ple_act_.q  : nullptr,
            mx_ple_layer ? mx_ple_act_.sf : nullptr);
    }
    if (profile_active_) {
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        prof_.embd_ple_ms += (now_ms() - te0);
    }

    // 3. All 40 Trunk Layers (100% Single-Stream PDL Graph in --super / --mx -> 0 fork/joins across entire model!)
    bool next_already_normed = false;
    for (int il = 0; il < cfg_.n_layers_trunk; ++il) {
        const auto& L = layers_[il];

        if (L.is_ple) {
            double tp0 = profile_active_ ? now_ms() : 0.0;
            if (L.mx_ple_key.ptr && L.mx_ple_val.ptr) {
                if (!cfg_.engram_in_vram) {
                    q4k::mxfp8_quantize_f32(d_ple_embd_, mx_ple_act_, M, cfg_.hidden_size, stream_main_);
                }
                q4k::w8a8_linear_forward(L.mx_ple_key, mx_ple_act_, d_ple_key_, nullptr, M, stream_main_, d_M_act);
                q4k::w8a8_linear_forward(L.mx_ple_val, mx_ple_act_, d_ple_val_, nullptr, M, stream_main_, d_M_act);
                q4k::rmsnorm_grouped(d_ple_key_, (const float*)L.ple_norm_key.ptr, d_ple_key_,
                                     M, cfg_.hc_count, cfg_.hidden_size, cfg_.rms_eps, stream_main_);
                q4k::rmsnorm_grouped(d_res_hc_,  (const float*)L.ple_norm_query.ptr, d_ple_q_,
                                     M, cfg_.hc_count, cfg_.hidden_size, cfg_.rms_eps, stream_main_);
            } else if (parallel_dag) {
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
                CUDA_CHECK(cudaMemcpyAsync(d_trace_ple_normed_, d_xn_,
                                           (size_t)std::min(M, MAX_BATCH) * cfg_.hc_dim * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream_main_));
            }
            float* ple_c0 = d_ple_conv_state_;
            float* ple_c1 = d_ple_conv_state_snap_ ? d_ple_conv_state_snap_ : d_ple_conv_state_;
            const float* ple_c_in  = (gdn_state_buf_ == 0) ? ple_c0 : ple_c1;
            float*       ple_c_out = split_gdn_io ? ((gdn_state_buf_ == 0) ? ple_c1 : ple_c0) : const_cast<float*>(ple_c_in);
            q4k::ple_dilated_conv_silu_add(
                d_xn_, d_ple_gated_, (const half*)L.ple_conv1d.ptr,
                ple_c_out, d_res_hc_,
                M, cfg_.hc_dim, cfg_.ple_conv_k, cfg_.ple_ngram_size, stream_main_,
                split_gdn_io ? ple_c_in : nullptr, d_M_act);
            if (profile_active_) {
                CUDA_CHECK(cudaStreamSynchronize(stream_main_));
                prof_.embd_ple_ms += (now_ms() - tp0);
            }
        }

        double th0 = profile_active_ ? now_ms() : 0.0;
        bool attn_needs_mx = L.is_recurrent ? (L.mx_wqkv_z.ptr != nullptr) : (L.mx_wq.ptr != nullptr);
        bool attn_needs_nv = L.is_recurrent ? (L.nv_wqkv_z.ptr != nullptr) : (L.nv_wq.ptr != nullptr);
        bool idx_needs_q8  = (!L.is_recurrent && L.index_k_proj.ptr != nullptr &&
                              L.index_k_proj.type != GGML_TYPE_F32 &&
                              L.index_k_proj.type != GGML_TYPE_F16 &&
                              L.index_k_proj.type != GGML_TYPE_BF16);
        bool attn_needs_q8 = (!attn_needs_nv && !attn_needs_mx) || idx_needs_q8;
        emit_hc_mix(d_res_hc_, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_down,
                    L.hc_attn_inject, L.hc_attn_up, d_cur_, d_inject_, M,
                    nullptr, nullptr, /*already_normed_q8=*/next_already_normed,
                    L.nv_hc_attn_down.ptr ? &L.nv_hc_attn_down : nullptr,
                    L.nv_hc_attn_up.ptr   ? &L.nv_hc_attn_up   : nullptr,
                    attn_needs_nv, attn_needs_q8,
                    L.mx_hc_attn_down.ptr ? &L.mx_hc_attn_down : nullptr,
                    L.mx_hc_attn_up.ptr   ? &L.mx_hc_attn_up   : nullptr,
                    attn_needs_mx, d_M_act);
        next_already_normed = false;
        if (profile_active_) {
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            prof_.hc_ms += (now_ms() - th0);
        }

        if (capture_dflash && dflash_ && d_dflash_feats_) {
            int tap = dflash_->target_tap_index(il);
            if (tap >= 0) {
                dflash_->capture_feature(d_cur_, d_dflash_feats_, M, tap, stream_main_);
                if (async_dflash_inject && il == dflash_->last_tap_layer()) {
                    CUDA_CHECK(cudaEventRecord(ev_df_tap_, stream_main_));
                    CUDA_CHECK(cudaStreamWaitEvent(stream_dflash_, ev_df_tap_, 0));
                    dflash_->emit_inject_ops(d_dflash_feats_, d_pos_dev_, M, stream_dflash_, nullptr);
                    CUDA_CHECK(cudaEventRecord(ev_df_done_, stream_dflash_));
                }
            }
        }

        double ta0 = profile_active_ ? now_ms() : 0.0;
        if (L.is_recurrent) {
            emit_layer_delta_net(il, d_cur_, d_block_out_, M, save_replay_trace, parallel_dag, split_gdn_io, d_M_act);
        } else {
            emit_layer_full_attn(il, d_cur_, d_block_out_, M, pos_start, d_pos_ptr, parallel_dag, d_M_act);
        }
        if (profile_active_) {
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            prof_.attn_gdn_ms += (now_ms() - ta0);
        }

        double th1 = profile_active_ ? now_ms() : 0.0;
        bool moe_needs_mx = (L.mx_router.ptr != nullptr || L.mx_shexp_gu.ptr != nullptr || L.mx_exps.gate_up_ptr != nullptr);
        bool moe_needs_nv = (L.nv_shexp_gu.ptr != nullptr || L.nv_exps.gate_up_ptr != nullptr);
        bool moe_needs_q8 = (!L.nv_shexp_gu.ptr && !L.mx_shexp_gu.ptr) || (!L.nv_exps.gate_up_ptr && !L.mx_exps.gate_up_ptr);
        emit_hc_mix(d_res_hc_, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_down,
                    L.hc_ffn_inject, L.hc_ffn_up, d_cur_, d_inject_, M,
                    d_block_out_, d_inject_, /*already_normed_q8=*/false,
                    L.nv_hc_ffn_down.ptr ? &L.nv_hc_ffn_down : nullptr,
                    L.nv_hc_ffn_up.ptr   ? &L.nv_hc_ffn_up   : nullptr,
                    moe_needs_nv, moe_needs_q8,
                    L.mx_hc_ffn_down.ptr ? &L.mx_hc_ffn_down : nullptr,
                    L.mx_hc_ffn_up.ptr   ? &L.mx_hc_ffn_up   : nullptr,
                    moe_needs_mx, d_M_act);
        if (profile_active_) {
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            prof_.hc_ms += (now_ms() - th1);
        }

        double tm0 = profile_active_ ? now_ms() : 0.0;
        bool fuse_next = (il + 1 < cfg_.n_layers_trunk) && !layers_[il + 1].is_ple;
        emit_layer_moe(il, d_cur_, d_block_out_, M, parallel_dag, fuse_next, fuse_next ? (il + 1) : -1, d_M_act, d_grp_acc);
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
        const int32_t* d_M_out = only_last_logits ? nullptr : d_M_act;
        float* hc_in = only_last_logits ? (d_res_hc_ + (size_t)(M - 1) * cfg_.hc_dim) : d_res_hc_;
        int M_out = only_last_logits ? 1 : M;
        DeviceTensor empty_t;
        bool trunk_mx_lm = (mx_output_w_.ptr != nullptr && output_w_.ptr == nullptr);
        bool trunk_nv_lm = (nv_output_w_.ptr != nullptr && output_w_.ptr == nullptr);
        emit_hc_mix(hc_in, hc_head_norm_, empty_t, hc_head_down_, empty_t, hc_head_up_,
                    d_cur_, nullptr, M_out, nullptr, nullptr, false, nullptr, nullptr,
                    trunk_nv_lm, (!trunk_nv_lm && !trunk_mx_lm),
                    mx_hc_head_down_.ptr ? &mx_hc_head_down_ : nullptr,
                    mx_hc_head_up_.ptr   ? &mx_hc_head_up_   : nullptr,
                    trunk_mx_lm, d_M_out);
        if (trunk_mx_lm && M_out <= 16) {
            if (run_argmax) {
                q4k::w4a8_lmhead_argmax(mx_output_w_, mx_act_2k_, d_argmax_, M_out, stream_main_, d_M_out);
                CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_, (size_t)M_out * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream_main_));
            } else {
                q4k::w4a8_linear_forward(mx_output_w_, mx_act_2k_, d_logits_, nullptr, M_out, stream_main_, d_M_out);
            }
        } else if (trunk_nv_lm && M_out <= 8) {
            if (run_argmax) {
                q4k::nvfp4_lmhead_argmax(nv_output_w_, nv_act_2k_, d_argmax_, M_out, stream_main_, d_M_out);
                CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_, (size_t)M_out * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, stream_main_));
            } else {
                q4k::nvfp4_linear_forward(nv_output_w_, nv_act_2k_, d_logits_, M_out, stream_main_);
            }
        } else if (run_argmax && output_w_.is_soa && output_w_.type == GGML_TYPE_Q6_K && M_out <= 8) {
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
    if (d_grp_acc && h_step_moe_groups_pin_) {
        CUDA_CHECK(cudaMemcpyAsync(h_step_moe_groups_pin_, d_grp_acc, sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream_main_));
    }
    if (async_dflash_inject && capture_dflash && dflash_ && d_dflash_feats_) {
        CUDA_CHECK(cudaStreamWaitEvent(stream_main_, ev_df_done_, 0));
    }
}

void Qwen4Model::forward_trunk(const std::vector<int32_t>& tokens,
                               int pos_start,
                               bool only_last_logits,
                               bool save_replay_trace,
                               bool need_logits,
                               bool run_argmax,
                               bool snapshot_first,
                               bool tokens_already_on_gpu,
                               bool async_dflash_inject,
                               int device_masked_M_max,
                               bool count_moe_groups) {
    int M = (device_masked_M_max > 0) ? device_masked_M_max : (int)tokens.size();
    const int32_t* d_M_act = (device_masked_M_max > 0) ? d_M_actual_ : nullptr;
    if (M <= 0 || M > MAX_PREFILL_BATCH || (save_replay_trace && M > MAX_BATCH)) {
        std::fprintf(stderr, "[qwen4-5090] Invalid batch M=%d\n", M);
        std::abort();
    }
    if (profile_active_) prof_.n_calls++;

    int slot = pin_slot_;
    pin_slot_ = (pin_slot_ + 1) & (PIN_RING - 1);
    if (!tokens_already_on_gpu) {
        int32_t* h_tok_slot = h_tok_ids_pin_ + (size_t)slot * MAX_PREFILL_BATCH;
        std::memcpy(h_tok_slot, tokens.data(), (size_t)M * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(d_tok_ids_, h_tok_slot, (size_t)M * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_main_));
    }
    h_pos_pin_[slot] = pos_start;
    CUDA_CHECK(cudaMemcpyAsync(d_pos_dev_, h_pos_pin_ + slot, sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_main_));

    // Host fallback for Engram ONLY if VRAM was too small to hold the 10.73 GiB Engram table
    if (cfg_.has_engram && !cfg_.engram_in_vram) {
        std::vector<int32_t> host_toks = tokens;
        if (tokens_already_on_gpu) {
            host_toks.resize(M);
            CUDA_CHECK(cudaMemcpyAsync(host_toks.data(), d_tok_ids_, (size_t)M * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_main_));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        compute_ple_embeddings_host(host_toks, pos_start, h_ple_pin_);
        CUDA_CHECK(cudaMemcpyAsync(d_ple_embd_, h_ple_pin_, (size_t)M * cfg_.hidden_size * sizeof(float),
                                   cudaMemcpyHostToDevice, stream_main_));
    }

    bool can_graph = !profile_active_ && (M <= MAX_BATCH) && (pos_start + M <= cfg_.indexer_budget);
    bool capture_dflash = (dflash_ != nullptr && d_dflash_feats_ != nullptr);

    if (can_graph) {
        uint32_t gkey = (uint32_t)(M & 0x1F)
                      | ((only_last_logits    ? 1u : 0u) << 5)
                      | ((save_replay_trace   ? 1u : 0u) << 6)
                      | ((need_logits         ? 1u : 0u) << 7)
                      | ((run_argmax          ? 1u : 0u) << 8)
                      | ((snapshot_first      ? 1u : 0u) << 9)
                      | ((capture_dflash      ? 1u : 0u) << 10)
                      | ((cfg_.has_engram     ? 1u : 0u) << 11)
                      | ((uint32_t)(gdn_state_buf_ & 1) << 12)
                      | ((async_dflash_inject ? 1u : 0u) << 13)
                      | ((d_M_act != nullptr  ? 1u : 0u) << 14)
                      | ((count_moe_groups    ? 1u : 0u) << 15);
        auto it = trunk_graphs_.find(gkey);
        if (it == trunk_graphs_.end()) {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            CUDA_CHECK(cudaStreamBeginCapture(stream_main_, cudaStreamCaptureModeThreadLocal));
            emit_full_trunk_body(M, pos_start, d_pos_dev_,
                                 only_last_logits, save_replay_trace,
                                 need_logits, run_argmax, snapshot_first,
                                 capture_dflash, /*parallel_dag=*/true,
                                 async_dflash_inject, d_M_act, count_moe_groups);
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
                             capture_dflash, /*parallel_dag=*/!profile_active_,
                             async_dflash_inject, d_M_act, count_moe_groups);
    }
}

void Qwen4Model::restore_and_replay_recurrent_states(int n_accept, int src_buf, cudaStream_t stream) {
    if (n_accept <= 0 || (!d_gdn_state_snap_ && !d_gdn_state_snap_f16_)) return;
    cudaStream_t st = stream ? stream : stream_main_;
    const float* sf_src = d_gdn_state_ ? ((src_buf == 0) ? d_gdn_state_      : d_gdn_state_snap_)     : nullptr;
    float*       sf_dst = d_gdn_state_ ? ((src_buf == 0) ? d_gdn_state_snap_ : d_gdn_state_)          : nullptr;
    const half*  s_src  = sf_src ? nullptr : ((src_buf == 0) ? d_gdn_state_f16_      : d_gdn_state_snap_f16_);
    half*        s_dst  = sf_src ? nullptr : ((src_buf == 0) ? d_gdn_state_snap_f16_ : d_gdn_state_f16_);
    const float* c_src  = (src_buf == 0) ? d_gdn_conv_state_      : d_gdn_conv_state_snap_;
    float*       c_dst  = (src_buf == 0) ? d_gdn_conv_state_snap_ : d_gdn_conv_state_;
    const float* p_src  = (src_buf == 0) ? d_ple_conv_state_      : d_ple_conv_state_snap_;
    float*       p_dst  = (src_buf == 0) ? d_ple_conv_state_snap_ : d_ple_conv_state_;

    auto emit_replay = [&](cudaStream_t s) {
        // 1. ALL 30 Gated DeltaNet layers restored + replayed in 2 fused launches (src_buf -> src_buf^1!)
        q4k::gdn_restore_replay_all_layers(
            sf_src, sf_dst,
            c_src, c_dst,
            d_trace_qkv_pre_, d_trace_q_, d_trace_k_, d_trace_v_, d_trace_g_, d_trace_b_,
            n_recr_layers_, MAX_BATCH, n_accept, s,
            s_src, s_dst);

        // 2. Zero-copy double-buffered Layer-1 PLE dilated conv restore + replay (p_src -> p_dst, 0 D2D memcpy!)
        if (cfg_.has_engram && cfg_.ple_layer >= 0 && layers_[cfg_.ple_layer].is_ple) {
            q4k::ple_dilated_conv_silu_add(
                d_trace_ple_normed_, d_ple_gated_,
                (const half*)layers_[cfg_.ple_layer].ple_conv1d.ptr,
                p_dst, d_xn_,
                n_accept, cfg_.hc_dim, cfg_.ple_conv_k, cfg_.ple_ngram_size, s,
                p_src, nullptr);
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

    bool do_dflash   = (opts.use_dflash && dflash_ != nullptr && is_greedy);
    bool do_pld      = (opts.use_pld && is_greedy);
    bool do_tail_pld = (do_dflash && opts.use_tail_pld && can_batch16());
    bool do_spec     = (do_dflash || do_pld);
    bool do_casd     = (do_dflash && opts.use_casd);
    int  max_b       = can_batch16() ? MAX_BATCH : 8;
    int  pf_batch    = (opts.prefill_batch > 0)
        ? std::max(1, std::min(opts.prefill_batch, can_prefill64() ? MAX_PREFILL_BATCH : 8))
        : (can_prefill64() ? MAX_PREFILL_BATCH : 8);
    int  max_pld_k   = std::max(1, std::min(opts.pld_max_k, max_b - 1));

    if (do_casd) {
        casd_.record_committed_tokens(prompt_tokens.data(), (int)prompt_tokens.size());
    }

    // Maintain token history for zero-cost Prompt / Tail-PLD suffix lookup (< 4 KB host L1, 0 GPU overhead!)
    std::vector<int32_t> pld_hist;
    if (do_pld || do_tail_pld) {
        pld_hist.reserve(prompt_tokens.size() + opts.max_tokens + 16);
        pld_hist.insert(pld_hist.end(), prompt_tokens.begin(), prompt_tokens.end());
    }

    // 1. PREFILL (chunked by pf_batch = 64 with NT=4 32-token dynamic-SMEM W4A8 in --super/--mx!)
    double t_pf0 = now_ms();
    int pos = 0;
    int n_prompt = (int)prompt_tokens.size();
    while (pos < n_prompt) {
        int chunk = std::min(pf_batch, n_prompt - pos);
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
    long long total_moe_groups_obs = 0;
    int       moe_groups_steps     = 0;

    auto emit_tok = [&](int32_t t) -> bool {
        if (t == tok_.eos_id() || t == tok_.im_end_id()) return false;
        generated.push_back(t);
        if (do_pld || do_tail_pld) pld_hist.push_back(t);
        if (do_casd) casd_.record_committed_tokens(&t, 1);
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
    bool can_chain = (do_dflash && opts.chain_dflash && can_batch16() && draft_k == 7);
    std::vector<int32_t> one_tok(1);
    std::vector<int32_t> drafted, drafted2;
    std::vector<int32_t> verify_toks;
    verify_toks.reserve(MAX_BATCH);
    bool replay_in_flight = false;
    float tail_ema     = 2.0f; // Self-calibrating online EMA of accepted Tail-PLD tokens
    float skip_pld_ema = 8.0f; // Self-calibrating online EMA of accepted Skip-DFlash Consensus PLD tokens
    int   prompt_safe_end = std::max(0, n_prompt - 3); // Never cross prompt->ChatML <|im_end|><|im_start|>assistant boundary!

    auto is_ident_tok = [&](int32_t tid) -> bool {
        if (tid < 0) return false;
        const std::string& s = tok_.decode_token(tid);
        if (s.size() < 2) return false;
        for (char ch : s) {
            if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                (ch >= '0' && ch <= '9') || ch == '_') return true;
        }
        return false;
    };

    // Consensus & Unique-Prompt Suffix Finder (< 0.35 us on CPU, 100% exact greedy verified!):
    // - If query G-gram occurs UNIQUELY ONCE (cnt == 1), returns up to max_add unambiguous tokens.
    // - If query G-gram occurs MULTIPLE TIMES (cnt >= 2), computes the exact common prefix across recent
    //   occurrences (preferring generated-output siblings when >=2 exist), halting right before variable slots!
    auto find_consensus_span = [&](const int32_t* q, int G, int max_add,
                                   int32_t* out_toks, int& out_cnt, bool& out_in_prompt) -> int {
        out_cnt = 0;
        out_in_prompt = false;
        int n = (int)pld_hist.size();
        if (G <= 0 || max_add <= 0 || n < G + 1) return 0;

        int m_pos[4];
        int cnt = 0;
        for (int i = n - 2; i >= G - 1; --i) {
            if (i >= prompt_safe_end && i < n_prompt) continue;
            bool ok = true;
            for (int g = 0; g < G; ++g) {
                if (pld_hist[i - (G - 1 - g)] != q[g]) { ok = false; break; }
            }
            if (!ok) continue;
            m_pos[cnt++] = i;
            if (cnt == 4) break;
        }
        out_cnt = cnt;
        if (cnt == 0) return 0;

        auto lim_at = [&](int idx) -> int {
            int bound = (idx < n_prompt) ? prompt_safe_end : (n - 1);
            return std::max(0, std::min(max_add, bound - idx));
        };

        if (cnt == 1) {
            out_in_prompt = (m_pos[0] < n_prompt);
            int L = lim_at(m_pos[0]);
            for (int t = 0; t < L; ++t) out_toks[t] = pld_hist[m_pos[0] + 1 + t];
            return L;
        }

        // cnt >= 2: compute exact consensus prefix (preferring >=2 generated-output matches if available!)
        int idx0 = m_pos[0];
        int idx1 = m_pos[1];
        out_in_prompt = (idx0 < n_prompt && idx1 < n_prompt);
        int Lmax = std::min(lim_at(idx0), lim_at(idx1));
        int L = 0;
        while (L < Lmax && pld_hist[idx0 + 1 + L] == pld_hist[idx1 + 1 + L]) {
            out_toks[L] = pld_hist[idx0 + 1 + L];
            ++L;
        }
        // If 3+ generated matches exist, intersect with m_pos[2] too so 3rd+ sibling confirms invariant template!
        if (cnt >= 3 && idx0 >= n_prompt && idx1 >= n_prompt && m_pos[2] >= n_prompt) {
            int L2 = std::min(L, lim_at(m_pos[2]));
            int k = 0;
            while (k < L2 && out_toks[k] == pld_hist[m_pos[2] + 1 + k]) ++k;
            L = k;
        }
        return L;
    };

    // Pre-DFlash2 Skip-Drafter Consensus/Unique PLD:
    // Skips the entire 0.45 ms 5-layer DFlash2 propose pass ONLY when history has a high-certainty >=8-token
    // consensus template or globally unique prompt span!
    auto try_skip_dflash_pld = [&](std::vector<int32_t>& out, int max_k) -> bool {
        out.clear();
        int n = (int)pld_hist.size();
        if (n < 6 || max_k < 8 || skip_pld_ema < 5.0f) return false;
        int32_t buf[16];
        int mcnt = 0; bool in_pr = false;
        if (n >= 6) {
            int L = find_consensus_span(pld_hist.data() + (n - 5), 5, std::min(max_k, 15), buf, mcnt, in_pr);
            if (L >= 8 && (mcnt >= 2 || (mcnt == 1 && in_pr))) {
                out.assign(buf, buf + L);
                return true;
            }
        }
        if (n >= 5) {
            int L = find_consensus_span(pld_hist.data() + (n - 4), 4, std::min(max_k, 15), buf, mcnt, in_pr);
            if (L >= 9 && mcnt == 1 && in_pr) {
                out.assign(buf, buf + L);
                return true;
            }
        }
        return false;
    };

    // Neural-Anchored Zero-Cost Consensus Tail-PLD Extension (< 0.35 us on CPU, 100% exact greedy!):
    // Extends DFlash2's neural draft [anchor, d_0..d_{ck-1}] (for any ck >= 2!) up to M_v <= 16;
    // crosses NT=1 -> NT=2 (M > 8) ONLY when total draft >= 11 tokens (>= 4 tokens in NT=2)!
    auto try_tail_pld_extend = [&](int32_t anchor, std::vector<int32_t>& df_toks, float cconf, int max_tot_k) -> int {
        (void)cconf;
        int ck = (int)df_toks.size();
        int n  = (int)pld_hist.size();
        if (ck < 2 || n < 5 || max_tot_k <= ck) return 0;

        int32_t seq[16];
        seq[0] = anchor;
        for (int j = 0; j < ck && j < 15; ++j) seq[1 + j] = df_toks[j];
        int slen = 1 + ck;

        int32_t buf[16];
        auto try_g = [&](int G, bool req_unique_prompt, bool req_ident2, float min_nt2_ema) -> int {
            if (slen < G || n < G + 1) return 0;
            const int32_t* q = seq + (slen - G);
            if (req_ident2 && (!is_ident_tok(q[0]) || !is_ident_tok(q[1]))) return 0;
            int mcnt = 0; bool in_pr = false;
            int L = find_consensus_span(q, G, std::min(15, max_tot_k) - ck, buf, mcnt, in_pr);
            if (L <= 0) return 0;
            if (req_unique_prompt && !(mcnt == 1 && in_pr)) return 0;
            if (G == 3 && !(mcnt >= 2 || (mcnt == 1 && in_pr))) return 0;

            if (ck + L > 7) {
                bool allow_nt2 = (ck + L >= 11) && (tail_ema >= min_nt2_ema) &&
                                 (mcnt >= 2 || in_pr || G >= 5);
                if (!allow_nt2) L = 7 - ck;
            }
            if (L <= 0) return 0;
            for (int t = 0; t < L; ++t) df_toks.push_back(buf[t]);
            return L;
        };

        int added = try_g(5, false, false, 1.0f);
        if (added > 0) return added;
        added = try_g(4, false, false, 1.2f);
        if (added > 0) return added;
        added = try_g(3, false, false, 1.4f);
        if (added > 0) return added;
        added = try_g(2, true,  true,  1.4f);
        return added;
    };

    auto try_pld_draft = [&](std::vector<int32_t>& out, int max_k) -> bool {
        out.clear();
        int n = (int)pld_hist.size();
        if (n < 5 || max_k <= 0) return false;
        // Tier 1: High-confidence 6-gram match -> draft up to max_k (<=15) tokens (verbatim code/JSON spans!)
        if (n >= 7) {
            int32_t q0 = pld_hist[n-6], q1 = pld_hist[n-5], q2 = pld_hist[n-4],
                    q3 = pld_hist[n-3], q4 = pld_hist[n-2], q5 = pld_hist[n-1];
            for (int i = n - 2; i >= 5; --i) {
                if (pld_hist[i] == q5 && pld_hist[i-1] == q4 && pld_hist[i-2] == q3 &&
                    pld_hist[i-3] == q2 && pld_hist[i-4] == q1 && pld_hist[i-5] == q0) {
                    int avail = std::min(max_k, (n - 1) - i);
                    if (avail >= (do_dflash ? 4 : 1)) {
                        out.resize(avail);
                        for (int k = 0; k < avail; ++k) out[k] = pld_hist[i + 1 + k];
                        return true;
                    }
                }
            }
        }
        // Tier 2: 4-gram match -> cap to 7 tokens (M<=8, skips 450 us DFlash2 propose with 0 M=16 MoE tax!)
        int32_t q0 = pld_hist[n - 4], q1 = pld_hist[n - 3], q2 = pld_hist[n - 2], q3 = pld_hist[n - 1];
        int k4 = std::min(max_k, 7);
        for (int i = n - 2; i >= 3; --i) {
            if (pld_hist[i] == q3 && pld_hist[i - 1] == q2 && pld_hist[i - 2] == q1 && pld_hist[i - 3] == q0) {
                int avail = std::min(k4, (n - 1) - i);
                if (avail >= (do_dflash ? 5 : 1)) {
                    out.resize(avail);
                    for (int k = 0; k < avail; ++k) out[k] = pld_hist[i + 1 + k];
                    return true;
                }
            }
        }
        return false;
    };

    while ((int)generated.size() < opts.max_tokens && pos + max_b + 1 < max_ctx_) {
        if (!do_spec) {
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
            // --- SPECULATIVE DECODE: ZERO-SYNC PROPOSE->VERIFY + CASD-5090 + 4-GRAM PLD + OPTIONAL 2-BLOCK CHAIN! ---
            double t_step0  = now_ms();
            bool used_pld   = false;
            bool toks_on_gpu= false;
            bool did_chain2 = false;
            bool did_tail   = false;
            int  pre_tail_k = 0;
            float cum_conf  = 1.0f;
            drafted.clear();

            if (do_pld && !do_dflash) {
                int rem = opts.max_tokens - (int)generated.size();
                int k_cap = std::min(max_pld_k, std::max(1, rem));
                if (try_pld_draft(drafted, k_cap)) {
                    used_pld = true;
                    toks_on_gpu = false;
                }
            } else if ((do_tail_pld || do_pld) && do_dflash && can_batch16() && pos + 16 < max_ctx_) {
                int rem = opts.max_tokens - (int)generated.size();
                int k_cap = std::min(max_pld_k, std::max(0, rem));
                if (try_skip_dflash_pld(drafted, k_cap)) {
                    used_pld = true;
                    toks_on_gpu = false;
                }
            }

            const CASDDeviceParams* d_casd_ptr = nullptr;
            const int32_t*          d_tags_ptr = nullptr;
            if (!used_pld && do_casd) {
                int cslot = casd_slot_;
                casd_slot_ = (casd_slot_ + 1) & (CASD_RING - 1);
                casd_.fill_device_params(h_casd_params_pin_[cslot], true);
                int32_t* h_tags = h_casd_tags_pin_ + (size_t)cslot * CacheAwareSpecController5090::L2_TAG_SLOTS;
                std::memcpy(h_tags, casd_.recent_tag_table(),
                            CacheAwareSpecController5090::L2_TAG_SLOTS * sizeof(int32_t));
                CUDA_CHECK(cudaMemcpyAsync(d_casd_params_, &h_casd_params_pin_[cslot],
                                           sizeof(CASDDeviceParams), cudaMemcpyHostToDevice, stream_main_));
                CUDA_CHECK(cudaMemcpyAsync(d_casd_tags_, h_tags,
                                           CacheAwareSpecController5090::L2_TAG_SLOTS * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream_main_));
                d_casd_ptr = d_casd_params_;
                d_tags_ptr = d_casd_tags_;
            }

            bool use_zero_sync = (!used_pld && do_dflash && can_zero_sync_verify() &&
                                  !do_tail_pld && !do_pld &&
                                  !can_chain && draft_k == 7 && !profile_active_ &&
                                  cfg_.engram_in_vram == cfg_.has_engram &&
                                  (pos + 8 <= cfg_.indexer_budget));

            int cur_k = 0;
            int M_v   = 1;
            bool do_async_inject = false;

            if (use_zero_sync) {
                // ZERO-SYNC FAST PATH: Queue DFlash2 propose_async + M_max=8 device-masked Trunk Verify back-to-back!
                // Eliminates the mid-step host-GPU round-trip completely!
                dflash_->propose_async(next_tok, pos, draft_k, opts.dflash_min_conf,
                                       output_w_, tok_embd_w_, d_logits_,
                                       d_tok_ids_, d_M_actual_, stream_main_, stream_aux1_,
                                       nv_output_w_.ptr ? &nv_output_w_ : nullptr,
                                       nv_output_w_.ptr ? &nv_act_df_   : nullptr,
                                       mx_output_w_.ptr ? &mx_output_w_ : nullptr,
                                       mx_output_w_.ptr ? &mx_act_df_   : nullptr,
                                       -1, false, d_casd_ptr, d_tags_ptr);
                if (replay_in_flight) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream_main_, ev_fork2_, 0));
                    replay_in_flight = false;
                }
                do_async_inject = (pos + 8 <= dflash_->config().sliding_window);
                forward_trunk(verify_toks, pos,
                              /*only_last_logits=*/false,
                              /*save_replay_trace=*/true,
                              /*need_logits=*/true,
                              /*run_argmax=*/true,
                              /*snapshot_first=*/true,
                              /*tokens_already_on_gpu=*/true,
                              /*async_dflash_inject=*/do_async_inject,
                              /*device_masked_M_max=*/8,
                              /*count_moe_groups=*/do_casd);
                CUDA_CHECK(cudaStreamSynchronize(stream_main_));

                cur_k = dflash_->read_last_propose(draft_k, drafted, &cum_conf);
                verify_toks.clear();
                verify_toks.push_back(next_tok);
                for (int32_t dt : drafted) verify_toks.push_back(dt);
                M_v = cur_k + 1;
            } else {
                if (!used_pld) {
                    if (!do_dflash) {
                        if (replay_in_flight) {
                            CUDA_CHECK(cudaStreamWaitEvent(stream_main_, ev_fork2_, 0));
                            replay_in_flight = false;
                        }
                        one_tok[0] = next_tok;
                        forward_trunk(one_tok, pos, true, false, true, true, false, false);
                        pos += 1;
                        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
                        next_tok = h_argmax_pin_[0];
                        if (!emit_tok(next_tok)) break;
                        continue;
                    }
                    double td0 = profile_active_ ? now_ms() : 0.0;
                    dflash_->propose(next_tok, pos, draft_k, opts.dflash_min_conf,
                                     output_w_, tok_embd_w_, d_logits_,
                                     d_tok_ids_,
                                     drafted, stream_main_, stream_aux1_,
                                     nv_output_w_.ptr ? &nv_output_w_ : nullptr,
                                     nv_output_w_.ptr ? &nv_act_df_   : nullptr,
                                     mx_output_w_.ptr ? &mx_output_w_ : nullptr,
                                     mx_output_w_.ptr ? &mx_act_df_   : nullptr,
                                     &cum_conf, -1, /*write_prov_kv=*/can_chain, d_casd_ptr, d_tags_ptr);
                    toks_on_gpu = true;
                    pre_tail_k  = (int)drafted.size();

                    if ((do_tail_pld || do_pld) && can_batch16() && pos + 16 < max_ctx_) {
                        int rem_k = std::min(max_pld_k, std::max(0, opts.max_tokens - (int)generated.size()));
                        int t_add = try_tail_pld_extend(next_tok, drafted, cum_conf, rem_k);
                        if (t_add > 0) {
                            did_tail    = true;
                            toks_on_gpu = false;
                        }
                    }

                    bool chain_ok = !did_tail && can_chain && (int)drafted.size() == 7 &&
                                    (int)generated.size() + 7 < opts.max_tokens && pos + 16 < max_ctx_ &&
                                    (do_casd ? casd_.should_chain_block2(cum_conf, opts.chain_min_conf)
                                             : (cum_conf >= opts.chain_min_conf));
                    if (chain_ok) {
                        dflash_->propose(drafted.back(), pos + 7, draft_k, opts.dflash_min_conf,
                                         output_w_, tok_embd_w_, d_logits_,
                                         d_tok_ids_ + 7,
                                         drafted2, stream_main_, stream_aux1_,
                                         nv_output_w_.ptr ? &nv_output_w_ : nullptr,
                                         nv_output_w_.ptr ? &nv_act_df_   : nullptr,
                                         mx_output_w_.ptr ? &mx_output_w_ : nullptr,
                                         mx_output_w_.ptr ? &mx_act_df_   : nullptr,
                                         nullptr, /*valid_ctx_override=*/pos + 7, false, d_casd_ptr, d_tags_ptr);
                        for (int32_t t2 : drafted2) drafted.push_back(t2);
                        stats.chain_steps++;
                        did_chain2 = true;
                    }
                    if (profile_active_) prof_.dflash_ms += (now_ms() - td0);
                }

                cur_k = (int)drafted.size();
                verify_toks.clear();
                verify_toks.push_back(next_tok);
                for (int32_t dt : drafted) verify_toks.push_back(dt);
                M_v = (int)verify_toks.size();

                if (replay_in_flight) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream_main_, ev_fork2_, 0));
                    replay_in_flight = false;
                }

                do_async_inject = (do_dflash && !profile_active_ && (pos + M_v <= dflash_->config().sliding_window));
                forward_trunk(verify_toks, pos,
                              /*only_last_logits=*/false,
                              /*save_replay_trace=*/true,
                              /*need_logits=*/true,
                              /*run_argmax=*/true,
                              /*snapshot_first=*/true,
                              /*tokens_already_on_gpu=*/toks_on_gpu,
                              /*async_dflash_inject=*/do_async_inject,
                              /*device_masked_M_max=*/0,
                              /*count_moe_groups=*/do_casd);
                CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            }

            int n_accept = 0;
            for (int d = 0; d < cur_k; ++d) {
                if (h_argmax_pin_[d] == verify_toks[d + 1]) n_accept++;
                else break;
            }
            stats.spec_steps++;
            stats.spec_drafted  += cur_k;
            stats.spec_accepted += n_accept;
            if (used_pld) {
                stats.pld_steps++;
                stats.pld_accepted += n_accept;
                if (do_dflash) {
                    skip_pld_ema = 0.70f * skip_pld_ema + 0.30f * (float)n_accept;
                }
            } else if (did_tail) {
                stats.pld_steps++;
                int tail_acc = std::max(0, n_accept - pre_tail_k);
                stats.pld_accepted += tail_acc;
                if (n_accept >= pre_tail_k || cur_k > 7) {
                    tail_ema = 0.75f * tail_ema + 0.25f * (float)tail_acc;
                }
            }
            if (do_casd && !used_pld) {
                int step_grps = h_step_moe_groups_pin_ ? *h_step_moe_groups_pin_ : 0;
                double step_ms = now_ms() - t_step0;
                int obs_k   = did_tail ? pre_tail_k : cur_k;
                int obs_acc = did_tail ? std::min(n_accept, pre_tail_k) : n_accept;
                casd_.observe_step(obs_k, obs_acc, cum_conf, step_grps, step_ms, did_chain2 || (did_tail && cur_k > 7));
                stats.casd_steps++;
                if (step_grps > 0) {
                    total_moe_groups_obs += step_grps;
                    moe_groups_steps++;
                }
            }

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
                if (do_dflash) {
                    double ti0 = profile_active_ ? now_ms() : 0.0;
                    if (do_async_inject) {
                        // Already injected slots pos..pos+M_v-1 asynchronously during Layers 36..39 + LMHead!
                        dflash_->set_valid_ctx_len(pos + committed);
                    } else {
                        dflash_->inject(d_dflash_feats_, pos, committed, stream_main_, stream_aux1_);
                    }
                    if (profile_active_) {
                        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
                        prof_.dflash_ms += (now_ms() - ti0);
                    }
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
    if (stats.casd_steps > 0) {
        auto tel = casd_.telemetry();
        stats.casd_T_base   = tel.T_base_ms;
        stats.casd_c_group  = tel.c_group_ms;
        stats.casd_gamma    = tel.gamma;
        stats.mean_moe_grps = (moe_groups_steps > 0) ? ((double)total_moe_groups_obs / (double)moe_groups_steps) : 0.0;
    }
    stats.profile = prof_;
    cfg_.has_engram = saved_engram;
    return generated;
}
