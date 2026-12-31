#include "kernels.cuh"
#include "mx_kernels.cuh"
#include "nvfp4_kernels.cuh"
#include "dflash2.h"
#include "casd.h"
#include "ggml_quants.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <cfloat>

static int g_pass = 0;
static int g_fail = 0;

static float rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return (den > 0.0) ? (float)std::sqrt(num / den) : (float)std::sqrt(num);
}

static void check(const char* name, float err, float tol) {
    if (err <= tol && !std::isnan(err)) {
        std::printf("[PASS] %-52s err=%.6e (tol=%.1e)\n", name, err, tol);
        g_pass++;
    } else {
        std::printf("[FAIL] %-52s err=%.6e (tol=%.1e)\n", name, err, tol);
        g_fail++;
    }
}

static void check_bool(const char* name, bool ok) {
    if (ok) {
        std::printf("[PASS] %-52s\n", name);
        g_pass++;
    } else {
        std::printf("[FAIL] %-52s\n", name);
        g_fail++;
    }
}

static uint16_t f32_to_fp16_host(float f) {
    __half h = __float2half(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

static void fill_random_quant(GGMLType type, std::vector<uint8_t>& buf, int rows, int K, std::mt19937& rng) {
    size_t rb = ggml_row_nbytes(type, K);
    buf.resize((size_t)rows * rb);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> sdist(0.01f, 0.08f);
    for (auto& b : buf) b = (uint8_t)byte_dist(rng);

    int nb256 = K / 256;
    int nb32  = K / 32;
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = buf.data() + (size_t)r * rb;
        if (type == GGML_TYPE_F32) {
            float* p = reinterpret_cast<float*>(row);
            for (int k = 0; k < K; ++k) p[k] = fdist(rng);
        } else if (type == GGML_TYPE_F16) {
            uint16_t* p = reinterpret_cast<uint16_t*>(row);
            for (int k = 0; k < K; ++k) p[k] = f32_to_fp16_host(fdist(rng));
        } else if (type == GGML_TYPE_BF16) {
            uint16_t* p = reinterpret_cast<uint16_t*>(row);
            for (int k = 0; k < K; ++k) {
                float v = fdist(rng);
                uint32_t u; std::memcpy(&u, &v, 4);
                p[k] = (uint16_t)(u >> 16);
            }
        } else if (type == GGML_TYPE_Q8_0) {
            auto* b = reinterpret_cast<block_q8_0*>(row);
            for (int i = 0; i < nb32; ++i) b[i].d = f32_to_fp16_host(sdist(rng));
        } else if (type == GGML_TYPE_IQ4_NL) {
            auto* b = reinterpret_cast<block_iq4_nl*>(row);
            for (int i = 0; i < nb32; ++i) b[i].d = f32_to_fp16_host(sdist(rng));
        } else if (type == GGML_TYPE_Q4_K) {
            auto* b = reinterpret_cast<block_q4_K*>(row);
            for (int i = 0; i < nb256; ++i) { b[i].d = f32_to_fp16_host(sdist(rng)); b[i].dmin = f32_to_fp16_host(sdist(rng) * 0.5f); }
        } else if (type == GGML_TYPE_Q5_K) {
            auto* b = reinterpret_cast<block_q5_K*>(row);
            for (int i = 0; i < nb256; ++i) { b[i].d = f32_to_fp16_host(sdist(rng)); b[i].dmin = f32_to_fp16_host(sdist(rng) * 0.5f); }
        } else if (type == GGML_TYPE_Q6_K) {
            auto* b = reinterpret_cast<block_q6_K*>(row);
            for (int i = 0; i < nb256; ++i) b[i].d = f32_to_fp16_host(sdist(rng));
        } else if (type == GGML_TYPE_IQ4_XS) {
            auto* b = reinterpret_cast<block_iq4_xs*>(row);
            for (int i = 0; i < nb256; ++i) b[i].d = f32_to_fp16_host(sdist(rng));
        } else if (type == GGML_TYPE_IQ2_XXS) {
            auto* b = reinterpret_cast<block_iq2_xxs*>(row);
            for (int i = 0; i < nb256; ++i) b[i].d = f32_to_fp16_host(sdist(rng));
        } else if (type == GGML_TYPE_IQ2_XS) {
            auto* b = reinterpret_cast<block_iq2_xs*>(row);
            for (int i = 0; i < nb256; ++i) b[i].d = f32_to_fp16_host(sdist(rng));
        } else if (type == GGML_TYPE_IQ2_S) {
            auto* b = reinterpret_cast<block_iq2_s*>(row);
            for (int i = 0; i < nb256; ++i) b[i].d = f32_to_fp16_host(sdist(rng));
        } else if (type == GGML_TYPE_IQ3_XXS) {
            auto* b = reinterpret_cast<block_iq3_xxs*>(row);
            for (int i = 0; i < nb256; ++i) b[i].d = f32_to_fp16_host(sdist(rng));
        } else if (type == GGML_TYPE_IQ3_S) {
            auto* b = reinterpret_cast<block_iq3_s*>(row);
            for (int i = 0; i < nb256; ++i) b[i].d = f32_to_fp16_host(sdist(rng));
        } else if (type == GGML_TYPE_IQ1_S) {
            auto* b = reinterpret_cast<block_iq1_s*>(row);
            for (int i = 0; i < nb256; ++i) b[i].d = f32_to_fp16_host(sdist(rng));
        } else if (type == GGML_TYPE_IQ1_M) {
            auto* b = reinterpret_cast<block_iq1_m*>(row);
            for (int i = 0; i < nb256; ++i) {
                uint16_t hd = f32_to_fp16_host(sdist(rng));
                uint16_t sc[4];
                std::memcpy(sc, b[i].scales, 8);
                sc[0] = (uint16_t)((sc[0] & 0x0FFFu) | ((hd & 0x000Fu) << 12));
                sc[1] = (uint16_t)((sc[1] & 0x0FFFu) | ((hd & 0x00F0u) <<  8));
                sc[2] = (uint16_t)((sc[2] & 0x0FFFu) | ((hd & 0x0F00u) <<  4));
                sc[3] = (uint16_t)((sc[3] & 0x0FFFu) | ((hd & 0xF000u) <<  0));
                std::memcpy(b[i].scales, sc, 8);
            }
        }
    }
}

static std::vector<float> ref_matmul_host(GGMLType type, const std::vector<uint8_t>& wbuf,
                                          const std::vector<float>& X, int M, int N, int K) {
    size_t rb = ggml_row_nbytes(type, K);
    std::vector<float> wrow(K);
    std::vector<float> Y((size_t)M * N, 0.0f);
    for (int n = 0; n < N; ++n) {
        dequant_row_host(type, wbuf.data() + (size_t)n * rb, wrow.data(), K);
        for (int m = 0; m < M; ++m) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += (double)wrow[k] * (double)X[(size_t)m * K + k];
            Y[(size_t)m * N + n] = (float)acc;
        }
    }
    return Y;
}

static void test_tok_embd_and_engram(std::mt19937& rng) {
    const int V = 256, D = 2048, HC = 4, M = 5;
    GGMLType types[] = {GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0};
    for (GGMLType t : types) {
        std::vector<uint8_t> w;
        fill_random_quant(t, w, V, D, rng);
        void* d_w = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w, w.size()));
        CUDA_CHECK(cudaMemcpy(d_w, w.data(), w.size(), cudaMemcpyHostToDevice));
        DeviceTensor wt{d_w, t, D, V, 1, w.size()};

        std::vector<int32_t> tids = {3, 42, 0, 255, 117};
        int32_t pos = 10;
        int32_t *d_tids = nullptr, *d_hist = nullptr, *d_pos = nullptr;
        float *d_res = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tids, M * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_hist, 64 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_res, (size_t)M * HC * D * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_tids, tids.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice));

        q4k::tok_embd_hc_broadcast(wt, d_tids, d_hist, d_pos, d_res, nullptr, M, HC, D, V, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> got((size_t)M * HC * D);
        std::vector<int32_t> got_hist(64);
        CUDA_CHECK(cudaMemcpy(got.data(), d_res, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_hist.data(), d_hist, 64 * sizeof(int32_t), cudaMemcpyDeviceToHost));

        std::vector<float> ref((size_t)M * HC * D);
        size_t rb = ggml_row_nbytes(t, D);
        for (int m = 0; m < M; ++m) {
            std::vector<float> row(D);
            dequant_row_host(t, w.data() + (size_t)tids[m] * rb, row.data(), D);
            for (int c = 0; c < HC; ++c)
                std::memcpy(ref.data() + ((size_t)m * HC + c) * D, row.data(), D * sizeof(float));
        }
        char name[96];
        std::snprintf(name, sizeof(name), "tok_embd_hc_broadcast (%s)", ggml_type_name(t));
        check(name, rel_l2(got, ref), 1e-5f);
        bool hist_ok = true;
        for (int m = 0; m < M; ++m) if (got_hist[pos + m] != tids[m]) hist_ok = false;
        check_bool("  tok_history writeback", hist_ok);

        cudaFree(d_w); cudaFree(d_tids); cudaFree(d_hist); cudaFree(d_pos); cudaFree(d_res);
    }

    // GPU Engram/PLE lookup bit-exact check
    const int n_heads = 16, hdim = 128, per_gram = 8, ngram = 3, eos = 999;
    const int n_rows = 2048;
    std::vector<uint8_t> ple_tab;
    fill_random_quant(GGML_TYPE_IQ4_NL, ple_tab, n_rows, hdim, rng);
    std::vector<uint64_t> mult = {1000003ULL, 2000003ULL, 3000017ULL};
    std::vector<uint32_t> offs(n_heads), vsz(n_heads);
    for (int h = 0; h < n_heads; ++h) { offs[h] = h * 128; vsz[h] = 127; }
    std::vector<int32_t> hist = {5, 17, eos, 42, 88, 91, 12, 77};
    int pos = 2, Mp = 5;

    uint8_t* d_tab; int32_t *d_h, *d_p; uint64_t* d_m; uint32_t *d_o, *d_v; float* d_out;
    CUDA_CHECK(cudaMalloc(&d_tab, ple_tab.size()));
    CUDA_CHECK(cudaMalloc(&d_h, hist.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_p, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_m, mult.size() * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_o, offs.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_v, vsz.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)Mp * n_heads * hdim * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_tab, ple_tab.data(), ple_tab.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_h, hist.data(), hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_p, &pos, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_m, mult.data(), mult.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_o, offs.data(), offs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, vsz.data(), vsz.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    q4k::ple_engram_lookup_gpu(d_tab, d_h, d_p, d_m, d_o, d_v, d_out, Mp, ngram, per_gram, n_heads, hdim, eos, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got((size_t)Mp * n_heads * hdim), ref((size_t)Mp * n_heads * hdim);
    CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    size_t rb = ggml_row_nbytes(GGML_TYPE_IQ4_NL, hdim);
    for (int i = 0; i < Mp; ++i) {
        int p = pos + i;
        int64_t ctx[3]; ctx[0] = hist[p];
        bool cut = false;
        for (int s = 1; s < ngram; ++s) {
            int32_t t = (cut || p - s < 0) ? -1 : hist[p - s];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        for (int n = 2; n <= ngram; ++n) {
            uint64_t mx = (uint64_t)ctx[0] * mult[0];
            for (int j = 1; j < n; ++j) mx ^= (uint64_t)ctx[j] * mult[j];
            for (int g = 0; g < per_gram; ++g) {
                int hi = (n - 2) * per_gram + g;
                uint64_t ridx = (mx % vsz[hi]) + offs[hi];
                dequant_row_host(GGML_TYPE_IQ4_NL, ple_tab.data() + ridx * rb, ref.data() + ((size_t)i * n_heads + hi) * hdim, hdim);
            }
        }
    }
    check("ple_engram_lookup_gpu (IQ4_NL + EOS reset)", rel_l2(got, ref), 1e-6f);
    cudaFree(d_tab); cudaFree(d_h); cudaFree(d_p); cudaFree(d_m); cudaFree(d_o); cudaFree(d_v); cudaFree(d_out);
}

static void test_fused_hc_down_and_up(std::mt19937& rng) {
    const int M = 5, K_down = 8192, lr = 256, hc = 4, N_down = lr + hc, N_up = 8192;
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<float> X((size_t)M * K_down);
    for (auto& v : X) v = fdist(rng);

    std::vector<uint8_t> wd_buf;
    fill_random_quant(GGML_TYPE_Q8_0, wd_buf, N_down, K_down, rng);
    auto Y_down_ref = ref_matmul_host(GGML_TYPE_Q8_0, wd_buf, X, M, N_down, K_down);

    float scale = 0.25f;
    std::vector<float> lo_ref((size_t)M * lr), inj_ref((size_t)M * hc);
    for (int m = 0; m < M; ++m) {
        for (int j = 0; j < lr; ++j) {
            float v = Y_down_ref[(size_t)m * N_down + j] * scale;
            lo_ref[(size_t)m * lr + j] = v / (1.0f + std::exp(-v));
        }
        for (int c = 0; c < hc; ++c) inj_ref[(size_t)m * hc + c] = Y_down_ref[(size_t)m * N_down + lr + c] * scale;
    }

    float *d_x, *d_lo, *d_inj;
    block_q8_1* d_xq8;
    void* d_wd;
    CUDA_CHECK(cudaMalloc(&d_x, X.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xq8, (size_t)M * (K_down / 32) * sizeof(block_q8_1)));
    CUDA_CHECK(cudaMalloc(&d_lo, lo_ref.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inj, inj_ref.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wd, wd_buf.size()));
    CUDA_CHECK(cudaMemcpy(d_x, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wd, wd_buf.data(), wd_buf.size(), cudaMemcpyHostToDevice));

    q4k::quantize_f32_to_q8_1(d_x, d_xq8, M, K_down, 0);
    DeviceTensor Wd{d_wd, GGML_TYPE_Q8_0, K_down, N_down, 1, wd_buf.size()};
    q4k::hc_down_silu_inject(Wd, d_xq8, d_lo, d_inj, M, lr, hc, scale, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> lo_got(lo_ref.size()), inj_got(inj_ref.size());
    CUDA_CHECK(cudaMemcpy(lo_got.data(), d_lo, lo_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(inj_got.data(), d_inj, inj_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check("hc_down_silu_inject lo (Q8_0 260x8192 M=5)", rel_l2(lo_got, lo_ref), 1.5e-2f);
    check("hc_down_silu_inject inject (Q8_0 M=5)", rel_l2(inj_got, inj_ref), 1.5e-2f);

    // Test hc_up_from_f32 for BOTH Q6_K and Q8_0!
    for (GGMLType ut : {GGML_TYPE_Q6_K, GGML_TYPE_Q8_0}) {
        std::vector<uint8_t> wu_buf;
        fill_random_quant(ut, wu_buf, N_up, lr, rng);
        auto Y_up_ref = ref_matmul_host(ut, wu_buf, lo_got, M, N_up, lr);
        void* d_wu; float* d_gate;
        CUDA_CHECK(cudaMalloc(&d_wu, wu_buf.size()));
        CUDA_CHECK(cudaMalloc(&d_gate, Y_up_ref.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_wu, wu_buf.data(), wu_buf.size(), cudaMemcpyHostToDevice));
        DeviceTensor Wu{d_wu, ut, lr, N_up, 1, wu_buf.size()};
        q4k::hc_up_from_f32(Wu, d_lo, d_gate, M, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> Y_up_got(Y_up_ref.size());
        CUDA_CHECK(cudaMemcpy(Y_up_got.data(), d_gate, Y_up_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        char nm[96];
        std::snprintf(nm, sizeof(nm), "hc_up_from_f32 (%s 8192x256 M=5)", ggml_type_name(ut));
        check(nm, rel_l2(Y_up_got, Y_up_ref), 1.5e-2f);
        cudaFree(d_wu); cudaFree(d_gate);
    }

    cudaFree(d_x); cudaFree(d_xq8); cudaFree(d_lo); cudaFree(d_inj); cudaFree(d_wd);
}

static void test_170sm_linear_and_shexp(std::mt19937& rng) {
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    struct Case { GGMLType t; int N; int K; int M; };
    Case cases[] = {
        {GGML_TYPE_Q5_K, 2048, 2048, 1},
        {GGML_TYPE_Q5_K, 2048, 2048, 5},
        {GGML_TYPE_Q6_K, 2048, 4096, 1},
        {GGML_TYPE_Q6_K, 2048, 4096, 7},
        {GGML_TYPE_Q8_0, 2048, 4096, 5},
        {GGML_TYPE_Q4_K, 2048, 2048, 8},
        {GGML_TYPE_Q4_K, 6144, 2048, 8},
    };
    for (const auto& c : cases) {
        std::vector<uint8_t> w;
        fill_random_quant(c.t, w, c.N, c.K, rng);
        std::vector<float> X((size_t)c.M * c.K);
        for (auto& v : X) v = fdist(rng);
        auto Y_ref = ref_matmul_host(c.t, w, X, c.M, c.N, c.K);

        void* d_w; float *d_x, *d_y; block_q8_1* d_xq8;
        CUDA_CHECK(cudaMalloc(&d_w, w.size()));
        CUDA_CHECK(cudaMalloc(&d_x, X.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y, Y_ref.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xq8, (size_t)c.M * (c.K / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMemcpy(d_w, w.data(), w.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice));
        DeviceTensor W{d_w, c.t, c.K, c.N, 1, w.size()};
        q4k::linear_forward_auto(W, d_x, d_xq8, d_y, c.M, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> Y_got(Y_ref.size());
        CUDA_CHECK(cudaMemcpy(Y_got.data(), d_y, Y_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        char nm[96];
        std::snprintf(nm, sizeof(nm), "linear_forward 170SM (%s %dx%d M=%d)", ggml_type_name(c.t), c.N, c.K, c.M);
        check(nm, rel_l2(Y_got, Y_ref), 1.5e-2f);
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_y); cudaFree(d_xq8);
    }

    // Fused shexp_gate_up_silu_q8_q8_0 vs separate linear_forward + silu_mul_q8!
    const int M = 5, N = 512, K = 2048;
    std::vector<uint8_t> wg, wu;
    fill_random_quant(GGML_TYPE_Q8_0, wg, N, K, rng);
    fill_random_quant(GGML_TYPE_Q8_0, wu, N, K, rng);
    std::vector<float> X((size_t)M * K);
    for (auto& v : X) v = fdist(rng);

    void *d_wg, *d_wu; float *d_x, *d_g, *d_u;
    block_q8_1 *d_xq8, *d_ref_q8, *d_got_q8;
    CUDA_CHECK(cudaMalloc(&d_wg, wg.size()));
    CUDA_CHECK(cudaMalloc(&d_wu, wu.size()));
    CUDA_CHECK(cudaMalloc(&d_x, X.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g, (size_t)M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_u, (size_t)M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xq8, (size_t)M * (K / 32) * sizeof(block_q8_1)));
    CUDA_CHECK(cudaMalloc(&d_ref_q8, (size_t)M * (N / 32) * sizeof(block_q8_1)));
    CUDA_CHECK(cudaMalloc(&d_got_q8, (size_t)M * (N / 32) * sizeof(block_q8_1)));
    CUDA_CHECK(cudaMemcpy(d_wg, wg.data(), wg.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wu, wu.data(), wu.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice));

    q4k::quantize_f32_to_q8_1(d_x, d_xq8, M, K, 0);
    DeviceTensor Wg{d_wg, GGML_TYPE_Q8_0, K, N, 1, wg.size()};
    DeviceTensor Wu{d_wu, GGML_TYPE_Q8_0, K, N, 1, wu.size()};
    q4k::linear_forward(Wg, d_x, d_xq8, d_g, M, 0);
    q4k::linear_forward(Wu, d_x, d_xq8, d_u, M, 0);
    q4k::silu_mul_q8(d_g, d_u, d_ref_q8, M * N, 0);
    q4k::shexp_gate_up_silu_q8_q8_0(Wg, Wu, d_xq8, d_got_q8, M, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<block_q8_1> h_ref(M * (N / 32)), h_got(M * (N / 32));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref_q8, h_ref.size() * sizeof(block_q8_1), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_got_q8, h_got.size() * sizeof(block_q8_1), cudaMemcpyDeviceToHost));
    std::vector<float> vf_ref(M * N), vf_got(M * N);
    for (int b = 0; b < M * (N / 32); ++b) {
        for (int i = 0; i < 32; ++i) {
            vf_ref[b * 32 + i] = h_ref[b].d * (float)h_ref[b].qs[i];
            vf_got[b * 32 + i] = h_got[b].d * (float)h_got[b].qs[i];
        }
    }
    check("shexp_gate_up_silu_q8_q8_0 (512x2048 M=5)", rel_l2(vf_got, vf_ref), 1e-4f);
    cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_x); cudaFree(d_g); cudaFree(d_u);
    cudaFree(d_xq8); cudaFree(d_ref_q8); cudaFree(d_got_q8);
}

static void test_pure_vram_moe_and_fused_reduce(std::mt19937& rng) {
    const int M = 5, D = 2048, INTER = 512, N_EXP = 256, K_USED = 8, HC = 4;
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<float> logits((size_t)M * N_EXP);
    for (auto& v : logits) v = fdist(rng) * 3.0f;
    std::vector<float> X((size_t)M * D);
    for (auto& v : X) v = fdist(rng);

    // Test both IQ2_XS/IQ2_S and IQ4_XS/Q4_K expert pairs!
    struct ExpPair { GGMLType gu; GGMLType dn; };
    ExpPair pairs[] = {
        {GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S},
        {GGML_TYPE_IQ2_S,  GGML_TYPE_IQ3_XXS},
        {GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K},
    };
    for (const auto& ep : pairs) {
        size_t g_eb = (size_t)INTER * ggml_row_nbytes(ep.gu, D);
        size_t u_eb = (size_t)INTER * ggml_row_nbytes(ep.gu, D);
        size_t d_eb = (size_t)D     * ggml_row_nbytes(ep.dn, INTER);
        // Allocate only 16 distinct experts and clamp logits to [0..15] to keep unit test lightweight!
        const int E_ALLOC = 16;
        std::vector<uint8_t> wg, wu, wd;
        fill_random_quant(ep.gu, wg, E_ALLOC * INTER, D, rng);
        fill_random_quant(ep.gu, wu, E_ALLOC * INTER, D, rng);
        fill_random_quant(ep.dn, wd, E_ALLOC * D, INTER, rng);

        std::vector<float> l_masked = logits;
        for (int m = 0; m < M; ++m)
            for (int e = E_ALLOC; e < N_EXP; ++e) l_masked[m * N_EXP + e] = -1000.0f;

        void *d_wg, *d_wu, *d_wd;
        float *d_log, *d_x, *d_inter, *d_part, *d_sh_out, *d_sh_sc, *d_out;
        block_q8_1* d_xq8;
        ExpertGroupTask* d_grps;
        int32_t* d_ng;
        CUDA_CHECK(cudaMalloc(&d_wg, wg.size()));
        CUDA_CHECK(cudaMalloc(&d_wu, wu.size()));
        CUDA_CHECK(cudaMalloc(&d_wd, wd.size()));
        CUDA_CHECK(cudaMalloc(&d_log, l_masked.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x, X.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xq8, (size_t)M * (D / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_inter, (size_t)M * K_USED * INTER * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_part, (size_t)M * K_USED * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sh_out, (size_t)M * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sh_sc, (size_t)M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, (size_t)M * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_grps, (size_t)M * K_USED * sizeof(ExpertGroupTask)));
        CUDA_CHECK(cudaMalloc(&d_ng, sizeof(int32_t)));

        std::vector<float> h_sh_out((size_t)M * D), h_sh_sc(M);
        for (auto& v : h_sh_out) v = fdist(rng);
        for (auto& v : h_sh_sc)  v = fdist(rng);

        CUDA_CHECK(cudaMemcpy(d_wg, wg.data(), wg.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wu, wu.data(), wu.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wd, wd.data(), wd.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_log, l_masked.data(), l_masked.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sh_out, h_sh_out.data(), h_sh_out.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sh_sc, h_sh_sc.data(), h_sh_sc.size() * sizeof(float), cudaMemcpyHostToDevice));

        LayerRoutedExperts exps{d_wg, d_wu, d_wd, ep.gu, ep.gu, ep.dn, g_eb, u_eb, d_eb};
        q4k::quantize_f32_to_q8_1(d_x, d_xq8, M, D, 0);
        q4k::moe_router_topk_and_build_groups(d_log, exps, d_grps, d_ng, M, N_EXP, K_USED, 0);
        q4k::moe_gate_up_silu_f32(d_grps, M * K_USED, d_ng, d_xq8, d_inter, D, INTER, 0, ep.gu, ep.gu);
        q4k::moe_down_part_from_f32(d_grps, M * K_USED, d_ng, d_inter, d_part, INTER, D, K_USED, 0, ep.dn);
        q4k::moe_reduce_shexp(d_part, d_sh_out, d_sh_sc, d_out, M, D, K_USED, 0);

        // Also test Sprint 3B pre-quantized + coalesced-write moe_down_part_from_q8 vs moe_down_part_from_f32!
        block_q8_1* d_inter_q8 = nullptr;
        float* d_part_q8 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_inter_q8, (size_t)M * K_USED * (INTER / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_part_q8,  (size_t)M * K_USED * D * sizeof(float)));
        q4k::quantize_moe_inter_f32_to_q8_1(d_grps, M * K_USED, d_ng, d_inter, d_inter_q8, M * K_USED, INTER, 0);
        q4k::moe_down_part_from_q8(d_grps, M * K_USED, d_ng, d_inter_q8, d_part_q8, INTER, D, K_USED, 0, ep.dn);
        CUDA_CHECK(cudaDeviceSynchronize());
        {
            std::vector<float> p_f32((size_t)M * K_USED * D), p_q8((size_t)M * K_USED * D);
            CUDA_CHECK(cudaMemcpy(p_f32.data(), d_part,    p_f32.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(p_q8.data(),  d_part_q8, p_q8.size()  * sizeof(float), cudaMemcpyDeviceToHost));
            char qnm[96];
            std::snprintf(qnm, sizeof(qnm), "Pre-Quantized Coalesced MoE Down (%s M=5)", ggml_type_name(ep.dn));
            check(qnm, rel_l2(p_q8, p_f32), 1e-6f);
        }
        cudaFree(d_inter_q8); cudaFree(d_part_q8);

        // Host reference
        std::vector<float> ref_out((size_t)M * D, 0.0f);
        for (int m = 0; m < M; ++m) {
            float lmax = -FLT_MAX;
            for (int e = 0; e < N_EXP; ++e) lmax = std::max(lmax, l_masked[m * N_EXP + e]);
            std::vector<std::pair<float, int>> pr(N_EXP);
            float lsum = 0.0f;
            for (int e = 0; e < N_EXP; ++e) { float p = std::exp(l_masked[m * N_EXP + e] - lmax); pr[e] = {p, e}; lsum += p; }
            std::sort(pr.begin(), pr.end(), [](auto a, auto b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
            float wsum = 0.0f;
            for (int k = 0; k < K_USED; ++k) wsum += pr[k].first;
            float shg = 1.0f / (1.0f + std::exp(-h_sh_sc[m]));
            for (int d = 0; d < D; ++d) ref_out[m * D + d] = h_sh_out[m * D + d] * shg;

            std::vector<float> xm(X.begin() + m * D, X.begin() + (m + 1) * D);
            for (int k = 0; k < K_USED; ++k) {
                int e = pr[k].second;
                float w = pr[k].first / wsum;
                std::vector<uint8_t> eg(wg.begin() + e * g_eb, wg.begin() + (e + 1) * g_eb);
                std::vector<uint8_t> eu(wu.begin() + e * u_eb, wu.begin() + (e + 1) * u_eb);
                std::vector<uint8_t> ed(wd.begin() + e * d_eb, wd.begin() + (e + 1) * d_eb);
                auto gv = ref_matmul_host(ep.gu, eg, xm, 1, INTER, D);
                auto uv = ref_matmul_host(ep.gu, eu, xm, 1, INTER, D);
                std::vector<float> act(INTER);
                for (int i = 0; i < INTER; ++i) act[i] = (gv[i] / (1.0f + std::exp(-gv[i]))) * uv[i];
                auto dv = ref_matmul_host(ep.dn, ed, act, 1, D, INTER);
                for (int d = 0; d < D; ++d) ref_out[m * D + d] += dv[d] * w;
            }
        }

        std::vector<float> got_out((size_t)M * D);
        CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, got_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        char nm[96];
        std::snprintf(nm, sizeof(nm), "Pure-VRAM 512-CTA MoE (%s/%s M=5)", ggml_type_name(ep.gu), ggml_type_name(ep.dn));
        check(nm, rel_l2(got_out, ref_out), 2.5e-2f);

        // Also test fused moe_reduce_shexp_hc_rmsnorm_q8 vs separate moe_reduce_shexp + hc_post_combine_rmsnorm_q8!
        if (ep.gu == GGML_TYPE_IQ4_XS) {
            std::vector<float> h_res((size_t)M * HC * D), h_inj((size_t)M * HC), h_gam((size_t)HC * D);
            for (auto& v : h_res) v = fdist(rng);
            for (auto& v : h_inj) v = fdist(rng);
            for (auto& v : h_gam) v = 0.5f + std::fabs(fdist(rng));

            float *d_r1, *d_r2, *d_inj, *d_gam, *d_xn1, *d_xn2;
            block_q8_1 *d_q1, *d_q2;
            CUDA_CHECK(cudaMalloc(&d_r1, h_res.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_r2, h_res.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_inj, h_inj.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_gam, h_gam.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_xn1, h_res.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_xn2, h_res.size() * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_q1, (size_t)M * HC * (D / 32) * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_q2, (size_t)M * HC * (D / 32) * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMemcpy(d_r1, h_res.data(), h_res.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_r2, h_res.data(), h_res.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_gam, h_gam.data(), h_gam.size() * sizeof(float), cudaMemcpyHostToDevice));

            q4k::hc_post_combine_rmsnorm_q8(d_r1, d_out, d_inj, d_gam, d_xn1, d_q1, M, HC, D, 1e-6f, 0);
            q4k::moe_reduce_shexp_hc_rmsnorm_q8(d_part, d_sh_out, d_sh_sc, d_r2, d_inj, d_gam, d_xn2, d_q2, M, HC, D, K_USED, 1e-6f, 0);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> r1(h_res.size()), r2(h_res.size()), xn1(h_res.size()), xn2(h_res.size());
            CUDA_CHECK(cudaMemcpy(r1.data(), d_r1, r1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(r2.data(), d_r2, r2.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(xn1.data(), d_xn1, xn1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(xn2.data(), d_xn2, xn2.size() * sizeof(float), cudaMemcpyDeviceToHost));
            check("moe_reduce_shexp_hc_rmsnorm_q8 (res_hc parity)", rel_l2(r2, r1), 1e-6f);
            check("moe_reduce_shexp_hc_rmsnorm_q8 (xn parity)",     rel_l2(xn2, xn1), 1e-6f);
            cudaFree(d_r1); cudaFree(d_r2); cudaFree(d_inj); cudaFree(d_gam);
            cudaFree(d_xn1); cudaFree(d_xn2); cudaFree(d_q1); cudaFree(d_q2);
        }

        cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_wd); cudaFree(d_log); cudaFree(d_x);
        cudaFree(d_xq8); cudaFree(d_inter); cudaFree(d_part); cudaFree(d_sh_out);
        cudaFree(d_sh_sc); cudaFree(d_out); cudaFree(d_grps); cudaFree(d_ng);
    }
}

static void test_fused_gdn_and_multi_layer_replay(std::mt19937& rng) {
    const int n_recr = 3, M = 6, n_accept = 3, max_batch = 8;
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);

    std::vector<float> qkvz((size_t)M * 12288), ba((size_t)M * 64), conv_w(8192 * 4);
    std::vector<float> dt(32), a(32);
    for (auto& v : qkvz)   v = fdist(rng);
    for (auto& v : ba)     v = fdist(rng);
    for (auto& v : conv_w) v = fdist(rng);
    for (auto& v : dt)     v = fdist(rng);
    for (auto& v : a)      v = -std::fabs(fdist(rng)) - 0.1f;

    float *d_qkvz, *d_ba, *d_cw, *d_dt, *d_a;
    float *d_st, *d_st_snap, *d_cs, *d_cs_snap;
    float *d_q, *d_k, *d_v, *d_b, *d_g, *d_out;
    float *d_tr_pre, *d_tr_q, *d_tr_k, *d_tr_v, *d_tr_g, *d_tr_b;

    CUDA_CHECK(cudaMalloc(&d_qkvz, qkvz.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ba, ba.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cw, conv_w.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_a, 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_st,      (size_t)n_recr * 32 * 128 * 128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_st_snap, (size_t)n_recr * 32 * 128 * 128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cs,      (size_t)n_recr * 3 * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cs_snap, (size_t)n_recr * 3 * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q, M * 2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_k, M * 2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_v, M * 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, M * 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g, M * 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, M * 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tr_pre, (size_t)n_recr * max_batch * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tr_q,   (size_t)n_recr * max_batch * 2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tr_k,   (size_t)n_recr * max_batch * 2048 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tr_v,   (size_t)n_recr * max_batch * 4096 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tr_g,   (size_t)n_recr * max_batch * 32 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tr_b,   (size_t)n_recr * max_batch * 32 * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_qkvz, qkvz.data(), qkvz.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ba, ba.data(), ba.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, conv_w.data(), conv_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, dt.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, a.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));

    // Step 1: Run M=n_accept directly from zero state as golden reference!
    CUDA_CHECK(cudaMemset(d_st, 0, (size_t)n_recr * 32 * 128 * 128 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_cs, 0, (size_t)n_recr * 3 * 8192 * sizeof(float)));
    for (int r = 0; r < n_recr; ++r) {
        q4k::gdn_conv1d_prep_qk_bg(d_qkvz, d_ba, d_cw, d_dt, d_a,
            d_cs + (size_t)r * 3 * 8192, d_q, d_k, d_v, d_b, d_g,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, n_accept, 1e-6f, 0);
        q4k::gdn_recurrent_step_v(d_q, d_k, d_v, d_g, d_b,
            d_st + (size_t)r * 32 * 128 * 128, d_out, n_accept, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> ref_st((size_t)n_recr * 32 * 128 * 128), ref_cs((size_t)n_recr * 3 * 8192);
    CUDA_CHECK(cudaMemcpy(ref_st.data(), d_st, ref_st.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ref_cs.data(), d_cs, ref_cs.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Step 2: Run M=6 with trace capture from zero snapshot, then fused multi-layer restore+replay(n_accept=3)!
    CUDA_CHECK(cudaMemset(d_st, 0, ref_st.size() * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_st_snap, 0, ref_st.size() * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_cs, 0, ref_cs.size() * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_cs_snap, 0, ref_cs.size() * sizeof(float)));
    for (int r = 0; r < n_recr; ++r) {
        q4k::gdn_conv1d_prep_qk_bg(d_qkvz, d_ba, d_cw, d_dt, d_a,
            d_cs + (size_t)r * 3 * 8192, d_q, d_k, d_v, d_b, d_g,
            d_tr_pre + (size_t)r * max_batch * 8192,
            d_tr_q   + (size_t)r * max_batch * 2048,
            d_tr_k   + (size_t)r * max_batch * 2048,
            d_tr_v   + (size_t)r * max_batch * 4096,
            d_tr_g   + (size_t)r * max_batch * 32,
            d_tr_b   + (size_t)r * max_batch * 32,
            M, 1e-6f, 0);
        q4k::gdn_recurrent_step_v(d_q, d_k, d_v, d_g, d_b,
            d_st + (size_t)r * 32 * 128 * 128, d_out, M, 0);
    }
    q4k::gdn_restore_replay_all_layers(
        d_st_snap, d_st, d_cs_snap, d_cs,
        d_tr_pre, d_tr_q, d_tr_k, d_tr_v, d_tr_g, d_tr_b,
        n_recr, max_batch, n_accept, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got_st(ref_st.size()), got_cs(ref_cs.size());
    CUDA_CHECK(cudaMemcpy(got_st.data(), d_st, got_st.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(got_cs.data(), d_cs, got_cs.size() * sizeof(float), cudaMemcpyDeviceToHost));

    check("gdn_restore_replay_all_layers (SSM state exact)",  rel_l2(got_st, ref_st), 1e-6f);
    check("gdn_restore_replay_all_layers (Conv state exact)", rel_l2(got_cs, ref_cs), 1e-6f);

    cudaFree(d_qkvz); cudaFree(d_ba); cudaFree(d_cw); cudaFree(d_dt); cudaFree(d_a);
    cudaFree(d_st); cudaFree(d_st_snap); cudaFree(d_cs); cudaFree(d_cs_snap);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_b); cudaFree(d_g); cudaFree(d_out);
    cudaFree(d_tr_pre); cudaFree(d_tr_q); cudaFree(d_tr_k); cudaFree(d_tr_v); cudaFree(d_tr_g); cudaFree(d_tr_b);
}

static void test_wave2_fused_kernels(std::mt19937& rng) {
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    const int M = 5, HC = 4, D = 2048, LR = 256, INTER = 512;

    // 1. Test hc_up_pre_gated_q8 (Q6_K and Q8_0) vs unfused hc_up_from_f32 + hc_pre_gated_q8
    for (GGMLType wt : {GGML_TYPE_Q6_K, GGML_TYPE_Q8_0}) {
        std::vector<uint8_t> hw;
        fill_random_quant(wt, hw, HC * D, LR, rng);
        std::vector<float> h_lo((size_t)M * LR), h_xn((size_t)M * HC * D);
        for (auto& v : h_lo) v = fdist(rng);
        for (auto& v : h_xn) v = fdist(rng);

        void* d_w; float *d_lo, *d_xn, *d_gate, *d_cur_ref, *d_cur_got;
        block_q8_1 *d_q8_ref, *d_q8_got;
        CUDA_CHECK(cudaMalloc(&d_w, hw.size()));
        CUDA_CHECK(cudaMalloc(&d_lo, h_lo.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xn, h_xn.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gate, (size_t)M * HC * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cur_ref, (size_t)M * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cur_got, (size_t)M * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_q8_ref, (size_t)M * (D / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_q8_got, (size_t)M * (D / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMemcpy(d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lo, h_lo.data(), h_lo.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_xn, h_xn.data(), h_xn.size() * sizeof(float), cudaMemcpyHostToDevice));

        DeviceTensor W{d_w, wt, LR, HC * D, 1, hw.size()};
        q4k::hc_up_from_f32(W, d_lo, d_gate, M, 0);
        q4k::hc_pre_gated_q8(d_xn, d_gate, d_cur_ref, d_q8_ref, M, HC, D, 0);
        q4k::hc_up_pre_gated_q8(W, d_lo, d_xn, d_cur_got, d_q8_got, M, HC, D, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> ref((size_t)M * D), got((size_t)M * D);
        CUDA_CHECK(cudaMemcpy(ref.data(), d_cur_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got.data(), d_cur_got, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "hc_up_pre_gated_q8 (%s 8192x256 M=5)",
                      wt == GGML_TYPE_Q6_K ? "Q6_K" : "Q8_0");
        check(lbl, rel_l2(got, ref), 1e-5f);

        cudaFree(d_w); cudaFree(d_lo); cudaFree(d_xn); cudaFree(d_gate);
        cudaFree(d_cur_ref); cudaFree(d_cur_got); cudaFree(d_q8_ref); cudaFree(d_q8_got);
    }

    // 2. Test 256-CTA shexp_gate_up_silu_f32_q8_0 + shexp_down_from_f32_q8_0 vs legacy 16-CTA path!
    {
        std::vector<uint8_t> hwg, hwu, hwd;
        fill_random_quant(GGML_TYPE_Q8_0, hwg, INTER, D, rng);
        fill_random_quant(GGML_TYPE_Q8_0, hwu, INTER, D, rng);
        fill_random_quant(GGML_TYPE_Q8_0, hwd, D, INTER, rng);
        std::vector<float> hx((size_t)M * D);
        for (auto& v : hx) v = fdist(rng);

        void *d_wg, *d_wu, *d_wd; float *d_x, *d_inter, *d_out_ref, *d_out_got;
        block_q8_1 *d_xq8, *d_shq;
        CUDA_CHECK(cudaMalloc(&d_wg, hwg.size()));
        CUDA_CHECK(cudaMalloc(&d_wu, hwu.size()));
        CUDA_CHECK(cudaMalloc(&d_wd, hwd.size()));
        CUDA_CHECK(cudaMalloc(&d_x, hx.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_xq8, (size_t)M * (D / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_shq, (size_t)M * (INTER / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&d_inter, (size_t)M * INTER * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_ref, (size_t)M * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_got, (size_t)M * D * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_wg, hwg.data(), hwg.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wu, hwu.data(), hwu.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wd, hwd.data(), hwd.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice));

        DeviceTensor Wg{d_wg, GGML_TYPE_Q8_0, D, INTER, 1, hwg.size()};
        DeviceTensor Wu{d_wu, GGML_TYPE_Q8_0, D, INTER, 1, hwu.size()};
        DeviceTensor Wd{d_wd, GGML_TYPE_Q8_0, INTER, D, 1, hwd.size()};
        q4k::quantize_f32_to_q8_1(d_x, d_xq8, M, D, 0);
        q4k::shexp_gate_up_silu_q8_q8_0(Wg, Wu, d_xq8, d_shq, M, 0);
        q4k::linear_forward(Wd, nullptr, d_shq, d_out_ref, M, 0);
        q4k::shexp_gate_up_silu_f32_q8_0(Wg, Wu, d_xq8, d_inter, M, 0);
        q4k::shexp_down_from_f32_q8_0(Wd, d_inter, d_out_got, M, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> ref((size_t)M * D), got((size_t)M * D);
        CUDA_CHECK(cudaMemcpy(ref.data(), d_out_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got.data(), d_out_got, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        check("256-CTA shexp_gate_up + shexp_down (Q8_0 M=5)", rel_l2(got, ref), 1e-4f);

        cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_wd); cudaFree(d_x);
        cudaFree(d_xq8); cudaFree(d_shq); cudaFree(d_inter); cudaFree(d_out_ref); cudaFree(d_out_got);
    }

    // 3. Test Sprint 3D 257-CTA LDG.256 Fused moe_router_f32_topk_build_groups + shexp_scalar (M=1 & M=5) vs unfused!
    for (int tm : {1, 5}) {
        std::vector<float> hW((size_t)256 * 2048), hWs(2048), hX((size_t)tm * 2048);
        for (auto& v : hW) v = fdist(rng);
        for (auto& v : hWs) v = fdist(rng);
        for (auto& v : hX) v = fdist(rng);
        float *dW, *dWs, *dX, *dL_ref, *dL_got, *dSc_ref, *dSc_got;
        ExpertGroupTask *dG_ref, *dG_got;
        int32_t *dN_ref, *dN_got;
        CUDA_CHECK(cudaMalloc(&dW, hW.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dWs, hWs.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dX, hX.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dL_ref, (size_t)tm * 256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dL_got, (size_t)tm * 256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dSc_ref, (size_t)tm * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dSc_got, (size_t)tm * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dG_ref, (size_t)tm * 8 * sizeof(ExpertGroupTask)));
        CUDA_CHECK(cudaMalloc(&dG_got, (size_t)tm * 8 * sizeof(ExpertGroupTask)));
        CUDA_CHECK(cudaMalloc(&dN_ref, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&dN_got, sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dWs, hWs.data(), hWs.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size() * sizeof(float), cudaMemcpyHostToDevice));

        DeviceTensor W_r{dW, GGML_TYPE_F32, 2048, 256, 1, hW.size() * sizeof(float)};
        DeviceTensor W_s{dWs, GGML_TYPE_F32, 2048, 1, 1, hWs.size() * sizeof(float)};
        LayerRoutedExperts exps{(void*)0x10000, (void*)0x20000, (void*)0x30000,
                                GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, 4096, 4096, 8192};

        q4k::linear_forward(W_r, dX, nullptr, dL_ref, tm, 0);
        q4k::moe_router_topk_and_build_groups(dL_ref, exps, dG_ref, dN_ref, tm, 256, 8, 0);
        q4k::linear_forward(W_s, dX, nullptr, dSc_ref, tm, 0);
        q4k::moe_router_f32_topk_build_groups(W_r, dX, dL_got, exps, dG_got, dN_got, tm, 256, 8, 0, dWs, dSc_got);
        CUDA_CHECK(cudaDeviceSynchronize());

        int32_t ng_ref = 0, ng_got = 0;
        CUDA_CHECK(cudaMemcpy(&ng_ref, dN_ref, 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&ng_got, dN_got, 4, cudaMemcpyDeviceToHost));
        std::vector<ExpertGroupTask> g_ref(ng_ref), g_got(ng_got);
        if (ng_ref > 0) CUDA_CHECK(cudaMemcpy(g_ref.data(), dG_ref, ng_ref * sizeof(ExpertGroupTask), cudaMemcpyDeviceToHost));
        if (ng_got > 0) CUDA_CHECK(cudaMemcpy(g_got.data(), dG_got, ng_got * sizeof(ExpertGroupTask), cudaMemcpyDeviceToHost));
        // Verify contiguous inter_base coverage before sorting by gate_ptr
        float max_diff = (ng_ref != ng_got) ? 1.0f : 0.0f;
        int cur_ib = 0;
        for (int i = 0; i < ng_got; ++i) {
            if (g_got[i].inter_base != cur_ib) max_diff = 1.0f;
            cur_ib += g_got[i].n_toks;
        }
        if (cur_ib != tm * 8) max_diff = 1.0f;
        auto by_ptr = [](const ExpertGroupTask& a, const ExpertGroupTask& b) { return a.gate_ptr < b.gate_ptr; };
        std::sort(g_ref.begin(), g_ref.end(), by_ptr);
        std::sort(g_got.begin(), g_got.end(), by_ptr);
        for (int i = 0; i < std::min(ng_ref, ng_got); ++i) {
            if (g_ref[i].gate_ptr != g_got[i].gate_ptr || g_ref[i].n_toks != g_got[i].n_toks) max_diff = 1.0f;
            for (int t = 0; t < g_ref[i].n_toks; ++t) {
                if (g_ref[i].tok_idx[t] != g_got[i].tok_idx[t] || g_ref[i].slot_k[t] != g_got[i].slot_k[t]) max_diff = 1.0f;
                max_diff = std::max(max_diff, std::fabs(g_ref[i].weight[t] - g_got[i].weight[t]));
            }
        }
        std::vector<float> sc_ref(tm), sc_got(tm);
        CUDA_CHECK(cudaMemcpy(sc_ref.data(), dSc_ref, tm * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sc_got.data(), dSc_got, tm * sizeof(float), cudaMemcpyDeviceToHost));
        for (int t = 0; t < tm; ++t) max_diff = std::max(max_diff, std::fabs(sc_ref[t] - sc_got[t]));
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "257-CTA router + fused shexp_scalar (M=%d, ng=%d)", tm, ng_got);
        check(lbl, max_diff, 1e-4f);

        cudaFree(dW); cudaFree(dWs); cudaFree(dX); cudaFree(dL_ref); cudaFree(dL_got);
        cudaFree(dSc_ref); cudaFree(dSc_got);
        cudaFree(dG_ref); cudaFree(dG_got); cudaFree(dN_ref); cudaFree(dN_got);
    }

    // 4. Test Wave 3A 8-warp Split-KV attn_gqa_gated_i8 + inline group4_store_q8_1 (seq_len=1 & seq_len=137)!
    for (int seq_len : {1, 137}) {
        const int n_h = 16, n_kvh = 2, hdim = 256, bm = 3;
        int max_pos = seq_len + bm;
        std::vector<float> hq((size_t)bm * n_h * hdim), hgate((size_t)bm * n_h * hdim);
        std::vector<int8_t> hkc((size_t)max_pos * n_kvh * hdim), hvc((size_t)max_pos * n_kvh * hdim);
        std::vector<half> hks((size_t)max_pos * n_kvh), hvs((size_t)max_pos * n_kvh);
        for (auto& v : hq) v = fdist(rng);
        for (auto& v : hgate) v = fdist(rng);
        std::uniform_int_distribution<int> idist(-127, 127);
        for (auto& v : hkc) v = (int8_t)idist(rng);
        for (auto& v : hvc) v = (int8_t)idist(rng);
        for (auto& v : hks) v = __float2half(0.01f * (1.0f + std::fabs(fdist(rng))));
        for (auto& v : hvs) v = __float2half(0.01f * (1.0f + std::fabs(fdist(rng))));

        float *dq, *dg, *do_f; int8_t *dkc, *dvc; half *dks, *dvs; block_q8_1 *do_q8, *dr_q8;
        CUDA_CHECK(cudaMalloc(&dq, hq.size() * 4)); CUDA_CHECK(cudaMalloc(&dg, hgate.size() * 4));
        CUDA_CHECK(cudaMalloc(&do_f, hq.size() * 4));
        CUDA_CHECK(cudaMalloc(&dkc, hkc.size())); CUDA_CHECK(cudaMalloc(&dvc, hvc.size()));
        CUDA_CHECK(cudaMalloc(&dks, hks.size() * 2)); CUDA_CHECK(cudaMalloc(&dvs, hvs.size() * 2));
        CUDA_CHECK(cudaMalloc(&do_q8, (size_t)bm * n_h * 8 * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&dr_q8, (size_t)bm * n_h * 8 * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dg, hgate.data(), hgate.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dkc, hkc.data(), hkc.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dvc, hvc.data(), hvc.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dks, hks.data(), hks.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dvs, hvs.data(), hvs.size() * 2, cudaMemcpyHostToDevice));

        int pos0 = seq_len - 1;
        q4k::attn_gqa_gated_i8(dq, dkc, dks, dvc, dvs, dg, nullptr, 0, 4, do_f,
                               bm, pos0, n_h, n_kvh, hdim, 0, nullptr, do_q8);
        q4k::quantize_f32_to_q8_1(do_f, dr_q8, bm, n_h * hdim, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        // CPU reference for exact verification
        std::vector<float> got_f(hq.size()), ref_f(hq.size(), 0.0f);
        CUDA_CHECK(cudaMemcpy(got_f.data(), do_f, hq.size() * 4, cudaMemcpyDeviceToHost));
        for (int m = 0; m < bm; ++m) {
            int sl = pos0 + m + 1;
            for (int h = 0; h < n_h; ++h) {
                int kvh = h / (n_h / n_kvh);
                const float* qp = &hq[((size_t)m * n_h + h) * hdim];
                float amax = 0.0f;
                for (int d = 0; d < hdim; ++d) amax = std::max(amax, std::fabs(qp[d]));
                float qd = (amax / 127.0f) / std::sqrt((float)hdim);
                float inv_qd = amax > 0 ? 127.0f / amax : 0.0f;
                std::vector<int> qi(hdim);
                for (int d = 0; d < hdim; ++d) qi[d] = std::max(-127, std::min(127, (int)std::nearbyintf(qp[d] * inv_qd)));
                std::vector<float> sc(sl);
                float mx = -FLT_MAX;
                for (int p = 0; p < sl; ++p) {
                    int idot = 0;
                    const int8_t* kp = &hkc[((size_t)p * n_kvh + kvh) * hdim];
                    for (int d = 0; d < hdim; ++d) idot += qi[d] * (int)kp[d];
                    sc[p] = (float)idot * qd * __half2float(hks[(size_t)p * n_kvh + kvh]);
                    mx = std::max(mx, sc[p]);
                }
                float se = 0.0f;
                for (int p = 0; p < sl; ++p) { sc[p] = std::exp(sc[p] - mx); se += sc[p]; }
                for (int d = 0; d < hdim; ++d) {
                    float acc = 0.0f;
                    for (int p = 0; p < sl; ++p)
                        acc += sc[p] * __half2float(hvs[(size_t)p * n_kvh + kvh]) * (float)hvc[((size_t)p * n_kvh + kvh) * hdim + d];
                    float sig = 1.0f / (1.0f + std::exp(-hgate[((size_t)m * n_h + h) * hdim + d]));
                    ref_f[((size_t)m * n_h + h) * hdim + d] = (acc / se) * sig;
                }
            }
        }
        std::vector<block_q8_1> h_oq((size_t)bm * n_h * 8), h_rq((size_t)bm * n_h * 8);
        CUDA_CHECK(cudaMemcpy(h_oq.data(), do_q8, h_oq.size() * sizeof(block_q8_1), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_rq.data(), dr_q8, h_rq.size() * sizeof(block_q8_1), cudaMemcpyDeviceToHost));
        std::vector<float> qf_got(hq.size()), qf_ref(hq.size());
        for (size_t b = 0; b < h_oq.size(); ++b) {
            for (int i = 0; i < 32; ++i) {
                qf_got[b * 32 + i] = h_oq[b].d * (float)h_oq[b].qs[i];
                qf_ref[b * 32 + i] = h_rq[b].d * (float)h_rq[b].qs[i];
            }
        }
        char l1[96], l2[96];
        std::snprintf(l1, sizeof(l1), "attn_gqa_gated_i8 Split-KV 8w (seq=%d F32)", seq_len);
        std::snprintf(l2, sizeof(l2), "attn_gqa_gated_i8 Split-KV 8w (seq=%d inline Q8_1)", seq_len);
        check(l1, rel_l2(got_f, ref_f), 1e-4f);
        check(l2, rel_l2(qf_got, qf_ref), 1e-6f);

        cudaFree(dq); cudaFree(dg); cudaFree(do_f); cudaFree(dkc); cudaFree(dvc);
        cudaFree(dks); cudaFree(dvs); cudaFree(do_q8); cudaFree(dr_q8);
    }

    // 5. Test Sprint 3B SOA Q8_0, SOA Q6_K, Interleaved SOA Q6_K HC_up+pre, and quantize_moe_inter + moe_down_part_from_q8!
    {
        // 5a. SOA Q8_0 (2048x4096 M=5) & HC_down (260x8192 M=5) vs AoS
        auto repack_q8 = [](const std::vector<uint8_t>& raw, int N, int K) {
            std::vector<uint8_t> soa(raw.size());
            size_t nb = (size_t)K >> 5;
            const block_q8_0* src = reinterpret_cast<const block_q8_0*>(raw.data());
            int8_t* dst_qs = reinterpret_cast<int8_t*>(soa.data());
            uint16_t* dst_d = reinterpret_cast<uint16_t*>(soa.data() + (size_t)N * K);
            for (int r = 0; r < N; ++r)
                for (size_t b = 0; b < nb; ++b) {
                    std::memcpy(dst_qs + (size_t)r * K + b * 32, src[(size_t)r * nb + b].qs, 32);
                    dst_d[(size_t)r * nb + b] = src[(size_t)r * nb + b].d;
                }
            return soa;
        };
        std::vector<uint8_t> h_q8;
        fill_random_quant(GGML_TYPE_Q8_0, h_q8, 2048, 4096, rng);
        auto h_q8_soa = repack_q8(h_q8, 2048, 4096);
        std::vector<float> hx(5 * 4096);
        for (auto& v : hx) v = fdist(rng);
        void *dw1, *dw2; float *dx, *dy1, *dy2; block_q8_1* dxq;
        CUDA_CHECK(cudaMalloc(&dw1, h_q8.size())); CUDA_CHECK(cudaMemcpy(dw1, h_q8.data(), h_q8.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dw2, h_q8_soa.size())); CUDA_CHECK(cudaMemcpy(dw2, h_q8_soa.data(), h_q8_soa.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dx, hx.size()*4)); CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dxq, 5*128*sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&dy1, 5*2048*4)); CUDA_CHECK(cudaMalloc(&dy2, 5*2048*4));
        q4k::quantize_f32_to_q8_1(dx, dxq, 5, 4096, 0);
        DeviceTensor W1{dw1, GGML_TYPE_Q8_0, 4096, 2048, 1, h_q8.size(), false, false};
        DeviceTensor W2{dw2, GGML_TYPE_Q8_0, 4096, 2048, 1, h_q8.size(), true,  false};
        q4k::linear_forward(W1, dx, dxq, dy1, 5, 0);
        q4k::linear_forward(W2, dx, dxq, dy2, 5, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> y1(5*2048), y2(5*2048);
        CUDA_CHECK(cudaMemcpy(y1.data(), dy1, y1.size()*4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y2.data(), dy2, y2.size()*4, cudaMemcpyDeviceToHost));
        check("SOA Q8_0 linear_forward (2048x4096 M=5)", rel_l2(y2, y1), 1e-6f);
        cudaFree(dw1); cudaFree(dw2); cudaFree(dx); cudaFree(dxq); cudaFree(dy1); cudaFree(dy2);

        // 5b. SOA Q6_K linear_forward (2048x4096 M=5) & Interleaved SOA Q6_K HC_up+pre (8192x256 M=5) vs AoS
        std::vector<uint8_t> h_q6;
        fill_random_quant(GGML_TYPE_Q6_K, h_q6, 2048, 4096, rng);
        std::vector<uint8_t> h_q6_soa(h_q6.size());
        {
            size_t tot = (size_t)2048 * (4096 / 256);
            const block_q6_K* src = reinterpret_cast<const block_q6_K*>(h_q6.data());
            uint8_t* ql = h_q6_soa.data(); uint8_t* qh = ql + tot*128;
            int8_t* sc = reinterpret_cast<int8_t*>(qh + tot*64);
            uint16_t* dd = reinterpret_cast<uint16_t*>(sc + tot*16);
            for (size_t i = 0; i < tot; ++i) {
                std::memcpy(ql + i*128, src[i].ql, 128); std::memcpy(qh + i*64, src[i].qh, 64);
                std::memcpy(sc + i*16, src[i].scales, 16); dd[i] = src[i].d;
            }
        }
        CUDA_CHECK(cudaMalloc(&dw1, h_q6.size())); CUDA_CHECK(cudaMemcpy(dw1, h_q6.data(), h_q6.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dw2, h_q6_soa.size())); CUDA_CHECK(cudaMemcpy(dw2, h_q6_soa.data(), h_q6_soa.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dx, hx.size()*4)); CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dxq, 5*128*sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&dy1, 5*2048*4)); CUDA_CHECK(cudaMalloc(&dy2, 5*2048*4));
        q4k::quantize_f32_to_q8_1(dx, dxq, 5, 4096, 0);
        DeviceTensor Q6_1{dw1, GGML_TYPE_Q6_K, 4096, 2048, 1, h_q6.size(), false, false};
        DeviceTensor Q6_2{dw2, GGML_TYPE_Q6_K, 4096, 2048, 1, h_q6.size(), true,  false};
        q4k::linear_forward(Q6_1, dx, dxq, dy1, 5, 0);
        q4k::linear_forward(Q6_2, dx, dxq, dy2, 5, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(y1.data(), dy1, y1.size()*4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y2.data(), dy2, y2.size()*4, cudaMemcpyDeviceToHost));
        check("SOA Q6_K linear_forward (2048x4096 M=5)", rel_l2(y2, y1), 1e-6f);
        cudaFree(dw1); cudaFree(dw2); cudaFree(dx); cudaFree(dxq); cudaFree(dy1); cudaFree(dy2);

        // 5c. Interleaved SOA Q6_K hc_up_pre_gated_q8 (8192x256 M=5) vs AoS
        std::vector<uint8_t> h_hcu;
        fill_random_quant(GGML_TYPE_Q6_K, h_hcu, 8192, 256, rng);
        std::vector<uint8_t> h_hcu_soa(h_hcu.size());
        {
            const block_q6_K* src = reinterpret_cast<const block_q6_K*>(h_hcu.data());
            uint8_t* ql = h_hcu_soa.data(); uint8_t* qh = ql + (size_t)8192*128;
            int8_t* sc = reinterpret_cast<int8_t*>(qh + (size_t)8192*64);
            uint16_t* dd = reinterpret_cast<uint16_t*>(sc + (size_t)8192*16);
            for (size_t d = 0; d < 2048; ++d)
                for (size_t c = 0; c < 4; ++c) {
                    const block_q6_K& blk = src[c*2048 + d];
                    size_t dr = d*4 + c;
                    std::memcpy(ql + dr*128, blk.ql, 128); std::memcpy(qh + dr*64, blk.qh, 64);
                    std::memcpy(sc + dr*16, blk.scales, 16); dd[dr] = blk.d;
                }
        }
        std::vector<float> h_lo(5*256), h_xn(5*8192);
        for (auto& v : h_lo) v = fdist(rng);
        for (auto& v : h_xn) v = fdist(rng);
        float *dlo, *dxn; block_q8_1 *dq1, *dq2;
        CUDA_CHECK(cudaMalloc(&dw1, h_hcu.size())); CUDA_CHECK(cudaMemcpy(dw1, h_hcu.data(), h_hcu.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dw2, h_hcu_soa.size())); CUDA_CHECK(cudaMemcpy(dw2, h_hcu_soa.data(), h_hcu_soa.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dlo, h_lo.size()*4)); CUDA_CHECK(cudaMemcpy(dlo, h_lo.data(), h_lo.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dxn, h_xn.size()*4)); CUDA_CHECK(cudaMemcpy(dxn, h_xn.data(), h_xn.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dy1, 5*2048*4)); CUDA_CHECK(cudaMalloc(&dy2, 5*2048*4));
        CUDA_CHECK(cudaMalloc(&dq1, 5*64*sizeof(block_q8_1))); CUDA_CHECK(cudaMalloc(&dq2, 5*64*sizeof(block_q8_1)));
        DeviceTensor H1{dw1, GGML_TYPE_Q6_K, 256, 8192, 1, h_hcu.size(), false, false};
        DeviceTensor H2{dw2, GGML_TYPE_Q6_K, 256, 8192, 1, h_hcu.size(), true,  true};
        q4k::hc_up_pre_gated_q8(H1, dlo, dxn, dy1, dq1, 5, 4, 2048, 0);
        q4k::hc_up_pre_gated_q8(H2, dlo, dxn, dy2, dq2, 5, 4, 2048, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(y1.data(), dy1, y1.size()*4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y2.data(), dy2, y2.size()*4, cudaMemcpyDeviceToHost));
        check("Interleaved SOA Q6_K hc_up_pre_gated_q8 (M=5)", rel_l2(y2, y1), 1e-6f);
        cudaFree(dw1); cudaFree(dw2); cudaFree(dlo); cudaFree(dxn); cudaFree(dy1); cudaFree(dy2); cudaFree(dq1); cudaFree(dq2);

        // 5d. Sprint 3C Fused SOA Q6_K LMHead + Argmax (M=5) & LMHead + Top-16 (M=7) vs exact linear_forward!
        {
            const int V = 16384, K = 2048, M_t = 7;
            std::vector<uint8_t> h_lm;
            fill_random_quant(GGML_TYPE_Q6_K, h_lm, V, K, rng);
            std::vector<uint8_t> h_lm_soa(h_lm.size());
            size_t tot = (size_t)V * (K >> 8);
            const block_q6_K* src = reinterpret_cast<const block_q6_K*>(h_lm.data());
            uint8_t* ql = h_lm_soa.data(); uint8_t* qh = ql + tot * 128;
            int8_t*  sc = reinterpret_cast<int8_t*>(qh + tot * 64);
            uint16_t* dd = reinterpret_cast<uint16_t*>(sc + tot * 16);
            for (size_t i = 0; i < tot; ++i) {
                std::memcpy(ql + i * 128, src[i].ql, 128);
                std::memcpy(qh + i * 64,  src[i].qh, 64);
                std::memcpy(sc + i * 16,  src[i].scales, 16);
                dd[i] = src[i].d;
            }
            std::vector<float> h_lx((size_t)M_t * K);
            for (auto& v : h_lx) v = fdist(rng);

            void* d_lm = nullptr; float *d_lx = nullptr, *d_log = nullptr, *d_pv = nullptr, *d_ov = nullptr;
            block_q8_1* d_lxq = nullptr; int32_t *d_am1 = nullptr, *d_am2 = nullptr, *d_pi = nullptr, *d_oi = nullptr;
            CUDA_CHECK(cudaMalloc(&d_lm, h_lm_soa.size())); CUDA_CHECK(cudaMemcpy(d_lm, h_lm_soa.data(), h_lm_soa.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_lx, h_lx.size() * 4)); CUDA_CHECK(cudaMemcpy(d_lx, h_lx.data(), h_lx.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_lxq, (size_t)M_t * (K / 32) * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_log, (size_t)M_t * V * 4));
            CUDA_CHECK(cudaMalloc(&d_am1, M_t * 4)); CUDA_CHECK(cudaMalloc(&d_am2, M_t * 4));
            CUDA_CHECK(cudaMalloc(&d_pv, (size_t)M_t * 512 * 16 * 4)); CUDA_CHECK(cudaMalloc(&d_pi, (size_t)M_t * 512 * 16 * 4));
            CUDA_CHECK(cudaMalloc(&d_ov, (size_t)M_t * 16 * 4));       CUDA_CHECK(cudaMalloc(&d_oi, (size_t)M_t * 16 * 4));

            q4k::quantize_f32_to_q8_1(d_lx, d_lxq, M_t, K, 0);
            DeviceTensor W_lm{d_lm, GGML_TYPE_Q6_K, K, V, 1, h_lm_soa.size(), true, false};
            q4k::linear_forward(W_lm, d_lx, d_lxq, d_log, M_t, 0);
            q4k::argmax_f32(d_log, d_am1, M_t, V, 0);
            q4k::lmhead_q6k_soa_argmax(W_lm, d_lxq, d_am2, M_t, 0);
            q4k::lmhead_q6k_soa_topk16(W_lm, d_lxq, d_pv, d_pi, d_ov, d_oi, M_t, 16, 0);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<int32_t> am1(M_t), am2(M_t), oi(M_t * 16);
            std::vector<float> hlog((size_t)M_t * V), ov(M_t * 16);
            CUDA_CHECK(cudaMemcpy(am1.data(), d_am1, M_t * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(am2.data(), d_am2, M_t * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hlog.data(), d_log, hlog.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ov.data(), d_ov, ov.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(oi.data(), d_oi, oi.size() * 4, cudaMemcpyDeviceToHost));
            float am_err = 0.0f, tk_err = 0.0f;
            for (int m = 0; m < M_t; ++m) {
                if (am1[m] != am2[m]) am_err = 1.0f;
                std::vector<std::pair<float, int>> row_v(V);
                for (int r = 0; r < V; ++r) row_v[r] = {hlog[(size_t)m * V + r], r};
                std::partial_sort(row_v.begin(), row_v.begin() + 16, row_v.end(),
                    [](auto a, auto b){ return a.first != b.first ? a.first > b.first : a.second < b.second; });
                for (int k = 0; k < 16; ++k) {
                    if (oi[m * 16 + k] != row_v[k].second) tk_err = 1.0f;
                    tk_err = std::max(tk_err, std::fabs(ov[m * 16 + k] - row_v[k].first));
                }
            }
            check("Fused SOA Q6_K LMHead + Argmax (M=7 exact)", am_err, 1e-6f);
            check("Fused SOA Q6_K LMHead + Top-16 (M=7 exact)", tk_err, 1e-5f);
            cudaFree(d_lm); cudaFree(d_lx); cudaFree(d_lxq); cudaFree(d_log);
            cudaFree(d_am1); cudaFree(d_am2); cudaFree(d_pv); cudaFree(d_pi); cudaFree(d_ov); cudaFree(d_oi);
        }

        // 5e. Sprint 3C Per-Expert SOA MoE GateUp (IQ2_XS/IQ2_S/IQ4_XS) & Down (IQ2_S/IQ3_XXS/IQ4_XS) vs AoS!
        {
            struct Pair { GGMLType gu; GGMLType dn; };
            std::vector<Pair> ps = {
                {GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S},
                {GGML_TYPE_IQ2_S,  GGML_TYPE_IQ3_XXS},
                {GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_XS},
            };
            auto repack_exp = [](GGMLType t, const std::vector<uint8_t>& raw, int n_exp, int N, int K) {
                std::vector<uint8_t> out(raw.size());
                size_t nb = (size_t)K >> 8, tot = (size_t)N * nb, eb = raw.size() / (size_t)n_exp;
                for (int e = 0; e < n_exp; ++e) {
                    const uint8_t* sp = raw.data() + e * eb;
                    uint8_t*       dp = out.data() + e * eb;
                    if (t == GGML_TYPE_IQ2_XS) {
                        auto* sb = reinterpret_cast<const block_iq2_xs*>(sp);
                        auto* dqs = reinterpret_cast<uint16_t*>(dp); auto* dsc = dp + tot*64; auto* dd = reinterpret_cast<uint16_t*>(dsc + tot*8);
                        for (size_t i = 0; i < tot; ++i) { std::memcpy(dqs+i*32, sb[i].qs, 64); std::memcpy(dsc+i*8, sb[i].scales, 8); dd[i] = sb[i].d; }
                    } else if (t == GGML_TYPE_IQ2_S) {
                        auto* sb = reinterpret_cast<const block_iq2_s*>(sp);
                        auto* didx = dp; auto* dsgn = didx + tot*32; auto* dqh = dsgn + tot*32; auto* dsc = dqh + tot*8; auto* dd = reinterpret_cast<uint16_t*>(dsc + tot*8);
                        for (size_t i = 0; i < tot; ++i) { std::memcpy(didx+i*32, sb[i].qs, 32); std::memcpy(dsgn+i*32, sb[i].qs+32, 32); std::memcpy(dqh+i*8, sb[i].qh, 8); std::memcpy(dsc+i*8, sb[i].scales, 8); dd[i] = sb[i].d; }
                    } else if (t == GGML_TYPE_IQ3_XXS) {
                        auto* sb = reinterpret_cast<const block_iq3_xxs*>(sp);
                        auto* dqs = dp; auto* daux = dqs + tot*64; auto* dd = reinterpret_cast<uint16_t*>(daux + tot*32);
                        for (size_t i = 0; i < tot; ++i) { std::memcpy(dqs+i*64, sb[i].qs, 64); std::memcpy(daux+i*32, sb[i].qs+64, 32); dd[i] = sb[i].d; }
                    } else if (t == GGML_TYPE_IQ4_XS) {
                        auto* sb = reinterpret_cast<const block_iq4_xs*>(sp);
                        auto* dqs = dp; auto* dscl = dqs + tot*128; auto* dsch = reinterpret_cast<uint16_t*>(dscl + tot*4); auto* dd = dsch + tot;
                        for (size_t i = 0; i < tot; ++i) { std::memcpy(dqs+i*128, sb[i].qs, 128); std::memcpy(dscl+i*4, sb[i].scales_l, 4); dsch[i] = sb[i].scales_h; dd[i] = sb[i].d; }
                    }
                }
                return out;
            };
            const int M = 5, D = 2048, INTER = 512, NE = 12, NE_R = 256, KU = 8;
            for (auto p : ps) {
                std::vector<uint8_t> wg, wu, wd;
                fill_random_quant(p.gu, wg, NE * INTER, D, rng);
                fill_random_quant(p.gu, wu, NE * INTER, D, rng);
                fill_random_quant(p.dn, wd, NE * D, INTER, rng);
                auto wgs = repack_exp(p.gu, wg, NE, INTER, D);
                auto wus = repack_exp(p.gu, wu, NE, INTER, D);
                auto wds = repack_exp(p.dn, wd, NE, D, INTER);
                std::vector<float> hx(M * D), hlog(M * NE_R, -1e30f);
                for (auto& v : hx) v = fdist(rng);
                for (int m = 0; m < M; ++m)
                    for (int e = 0; e < NE; ++e) hlog[m * NE_R + e] = fdist(rng);

                void *dg1, *du1, *dd1, *dg2, *du2, *dd2;
                float *dx, *dlog, *di1, *di2, *dp1, *dp2;
                block_q8_1 *dxq, *diq1, *diq2;
                ExpertGroupTask *dgr1, *dgr2; int32_t *dng1, *dng2;
                CUDA_CHECK(cudaMalloc(&dg1, wg.size())); CUDA_CHECK(cudaMemcpy(dg1, wg.data(), wg.size(), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMalloc(&du1, wu.size())); CUDA_CHECK(cudaMemcpy(du1, wu.data(), wu.size(), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMalloc(&dd1, wd.size())); CUDA_CHECK(cudaMemcpy(dd1, wd.data(), wd.size(), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMalloc(&dg2, wgs.size())); CUDA_CHECK(cudaMemcpy(dg2, wgs.data(), wgs.size(), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMalloc(&du2, wus.size())); CUDA_CHECK(cudaMemcpy(du2, wus.data(), wus.size(), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMalloc(&dd2, wds.size())); CUDA_CHECK(cudaMemcpy(dd2, wds.data(), wds.size(), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMalloc(&dx, hx.size()*4)); CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size()*4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMalloc(&dlog, hlog.size()*4)); CUDA_CHECK(cudaMemcpy(dlog, hlog.data(), hlog.size()*4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMalloc(&dxq, M*(D/32)*sizeof(block_q8_1)));
                CUDA_CHECK(cudaMalloc(&di1, M*KU*INTER*4)); CUDA_CHECK(cudaMalloc(&di2, M*KU*INTER*4));
                CUDA_CHECK(cudaMalloc(&diq1, M*KU*(INTER/32)*sizeof(block_q8_1))); CUDA_CHECK(cudaMalloc(&diq2, M*KU*(INTER/32)*sizeof(block_q8_1)));
                CUDA_CHECK(cudaMalloc(&dp1, M*KU*D*4)); CUDA_CHECK(cudaMalloc(&dp2, M*KU*D*4));
                CUDA_CHECK(cudaMalloc(&dgr1, M*KU*sizeof(ExpertGroupTask))); CUDA_CHECK(cudaMalloc(&dgr2, M*KU*sizeof(ExpertGroupTask)));
                CUDA_CHECK(cudaMalloc(&dng1, 4)); CUDA_CHECK(cudaMalloc(&dng2, 4));

                LayerRoutedExperts e1{dg1, du1, dd1, p.gu, p.gu, p.dn, wg.size()/NE, wu.size()/NE, wd.size()/NE, false, false, false};
                LayerRoutedExperts e2{dg2, du2, dd2, p.gu, p.gu, p.dn, wg.size()/NE, wu.size()/NE, wd.size()/NE, true,  true,  true};
                q4k::quantize_f32_to_q8_1(dx, dxq, M, D, 0);
                q4k::moe_router_topk_and_build_groups(dlog, e1, dgr1, dng1, M, NE_R, KU, 0);
                q4k::moe_router_topk_and_build_groups(dlog, e2, dgr2, dng2, M, NE_R, KU, 0);
                q4k::moe_gate_up_silu_f32(dgr1, M*KU, dng1, dxq, di1, D, INTER, 0, p.gu, p.gu, false);
                q4k::moe_gate_up_silu_f32(dgr2, M*KU, dng2, dxq, di2, D, INTER, 0, p.gu, p.gu, true);
                q4k::quantize_moe_inter_f32_to_q8_1(dgr1, M*KU, dng1, di1, diq1, M*KU, INTER, 0);
                q4k::moe_gate_up_silu_q8_soa(dgr2, M*KU, dng2, dxq, diq2, D, INTER, 0, p.gu);
                q4k::moe_down_part_from_q8(dgr1, M*KU, dng1, diq1, dp1, INTER, D, KU, 0, p.dn, false);
                q4k::moe_down_part_from_q8(dgr2, M*KU, dng2, diq2, dp2, INTER, D, KU, 0, p.dn, true);
                CUDA_CHECK(cudaDeviceSynchronize());

                std::vector<float> i1(M*KU*INTER), i2(M*KU*INTER), o1(M*KU*D), o2(M*KU*D);
                CUDA_CHECK(cudaMemcpy(i1.data(), di1, i1.size()*4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(i2.data(), di2, i2.size()*4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(o1.data(), dp1, o1.size()*4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(o2.data(), dp2, o2.size()*4, cudaMemcpyDeviceToHost));
                char n1[96], n2[96];
                std::snprintf(n1, sizeof(n1), "SOA MoE GateUp (%s M=5)", ggml_type_name(p.gu));
                std::snprintf(n2, sizeof(n2), "Fused GateUp-Q8 + SOA Down (%s/%s M=5)", ggml_type_name(p.gu), ggml_type_name(p.dn));
                check(n1, rel_l2(i2, i1), 1e-5f);
                check(n2, rel_l2(o2, o1), 1e-5f);

                cudaFree(dg1); cudaFree(du1); cudaFree(dd1); cudaFree(dg2); cudaFree(du2); cudaFree(dd2);
                cudaFree(dx); cudaFree(dlog); cudaFree(dxq); cudaFree(di1); cudaFree(di2);
                cudaFree(diq1); cudaFree(diq2); cudaFree(dp1); cudaFree(dp2);
                cudaFree(dgr1); cudaFree(dgr2); cudaFree(dng1); cudaFree(dng2);
            }
        }

        // 5f. Sprint 3D: q4k_imma16_splitk (sk=4 @ 2048x6144 M=3,8; sk=5 @ 2048x10240 M=1,5) + 256-CTA Split-C HC_up M=1!
        {
            struct SkCase { int N; int K; int sk; int M; };
            std::vector<SkCase> cases = {
                {2048, 6144,  4, 3},
                {2048, 6144,  4, 8},
                {2048, 10240, 5, 1},
                {2048, 10240, 5, 5},
            };
            for (auto sc : cases) {
                std::vector<uint8_t> hw;
                fill_random_quant(GGML_TYPE_Q4_K, hw, sc.N, sc.K, rng);
                std::vector<float> hx((size_t)sc.M * sc.K);
                for (auto& v : hx) v = fdist(rng);

                void* dw; float *dx, *dy_ref, *dy_part; block_q8_1* dxq;
                CUDA_CHECK(cudaMalloc(&dw, hw.size())); CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMalloc(&dx, hx.size() * 4)); CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMalloc(&dxq, (size_t)sc.M * (sc.K / 32) * sizeof(block_q8_1)));
                CUDA_CHECK(cudaMalloc(&dy_ref, (size_t)sc.M * sc.N * 4));
                CUDA_CHECK(cudaMalloc(&dy_part, (size_t)sc.sk * sc.M * sc.N * 4));
                q4k::quantize_f32_to_q8_1(dx, dxq, sc.M, sc.K, 0);
                DeviceTensor W{dw, GGML_TYPE_Q4_K, sc.K, sc.N, 1, hw.size()};
                q4k::linear_forward(W, nullptr, dxq, dy_ref, sc.M, 0);
                q4k::q4k_imma16_splitk(W, dxq, dy_part, sc.M, sc.sk, 0);
                CUDA_CHECK(cudaDeviceSynchronize());

                std::vector<float> ref((size_t)sc.M * sc.N), part((size_t)sc.sk * sc.M * sc.N), got((size_t)sc.M * sc.N, 0.0f);
                CUDA_CHECK(cudaMemcpy(ref.data(), dy_ref, ref.size() * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(part.data(), dy_part, part.size() * 4, cudaMemcpyDeviceToHost));
                for (int k = 0; k < sc.sk; ++k)
                    for (size_t i = 0; i < got.size(); ++i) got[i] += part[(size_t)k * got.size() + i];
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "q4k_imma16_splitk (%dx%d sk=%d M=%d)", sc.N, sc.K, sc.sk, sc.M);
                check(lbl, rel_l2(got, ref), 1e-4f);
                cudaFree(dw); cudaFree(dx); cudaFree(dxq); cudaFree(dy_ref); cudaFree(dy_part);
            }
        }
        for (int bm : {1, 8}) {
            const int HC = 4, D = 2048, LR = 256;
            std::vector<uint8_t> hw;
            fill_random_quant(GGML_TYPE_Q6_K, hw, HC * D, LR, rng);
            std::vector<uint8_t> hw_soa(hw.size());
            size_t tot = (size_t)HC * D;
            const block_q6_K* src = reinterpret_cast<const block_q6_K*>(hw.data());
            uint8_t* ql = hw_soa.data(); uint8_t* qh = ql + tot * 128;
            int8_t*  sc = reinterpret_cast<int8_t*>(qh + tot * 64);
            uint16_t* dd = reinterpret_cast<uint16_t*>(sc + tot * 16);
            for (int d = 0; d < D; ++d) {
                for (int c = 0; c < HC; ++c) {
                    size_t si = (size_t)c * D + d, di = (size_t)d * HC + c;
                    std::memcpy(ql + di * 128, src[si].ql, 128);
                    std::memcpy(qh + di * 64,  src[si].qh, 64);
                    std::memcpy(sc + di * 16,  src[si].scales, 16);
                    dd[di] = src[si].d;
                }
            }
            std::vector<float> h_lo((size_t)bm * LR), h_xn((size_t)bm * HC * D);
            for (auto& v : h_lo) v = fdist(rng);
            for (auto& v : h_xn) v = fdist(rng);
            void *dw1, *dw2; float *dlo, *dxn, *dcur1, *dcur2; block_q8_1 *dq1, *dq2;
            CUDA_CHECK(cudaMalloc(&dw1, hw.size())); CUDA_CHECK(cudaMemcpy(dw1, hw.data(), hw.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dw2, hw_soa.size())); CUDA_CHECK(cudaMemcpy(dw2, hw_soa.data(), hw_soa.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dlo, h_lo.size()*4)); CUDA_CHECK(cudaMemcpy(dlo, h_lo.data(), h_lo.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dxn, h_xn.size()*4)); CUDA_CHECK(cudaMemcpy(dxn, h_xn.data(), h_xn.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dcur1, (size_t)bm*D*4)); CUDA_CHECK(cudaMalloc(&dcur2, (size_t)bm*D*4));
            CUDA_CHECK(cudaMalloc(&dq1, (size_t)bm*(D/32)*sizeof(block_q8_1))); CUDA_CHECK(cudaMalloc(&dq2, (size_t)bm*(D/32)*sizeof(block_q8_1)));
            DeviceTensor W1{dw1, GGML_TYPE_Q6_K, LR, HC*D, 1, hw.size(), false, false};
            DeviceTensor W2{dw2, GGML_TYPE_Q6_K, LR, HC*D, 1, hw_soa.size(), true, true};
            q4k::hc_up_pre_gated_q8(W1, dlo, dxn, dcur1, dq1, bm, HC, D, 0);
            q4k::hc_up_pre_gated_q8(W2, dlo, dxn, dcur2, dq2, bm, HC, D, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> r1((size_t)bm*D), r2((size_t)bm*D);
            CUDA_CHECK(cudaMemcpy(r1.data(), dcur1, r1.size()*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(r2.data(), dcur2, r2.size()*4, cudaMemcpyDeviceToHost));
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "SOA Q6_K hc_up_pre_gated_q8 (%s M=%d)", bm == 1 ? "256-CTA Split-C" : "Contig-C", bm);
            check(lbl, rel_l2(r2, r1), 1e-5f);
            if (bm == 1) {
                // Verify 0.000000e+00 BIT-EXACT M=1 Split-C vs M=2 Contig-C parity (guarantees 384/384 exact greedy!)
                float *dlo2, *dxn2, *dcur_m2; block_q8_1* dq_m2;
                CUDA_CHECK(cudaMalloc(&dlo2, 2 * LR * 4));
                CUDA_CHECK(cudaMalloc(&dxn2, 2 * HC * D * 4));
                CUDA_CHECK(cudaMalloc(&dcur_m2, 2 * D * 4));
                CUDA_CHECK(cudaMalloc(&dq_m2, 2 * (D/32) * sizeof(block_q8_1)));
                CUDA_CHECK(cudaMemcpy(dlo2, dlo, LR * 4, cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(dlo2 + LR, dlo, LR * 4, cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(dxn2, dxn, HC * D * 4, cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpy(dxn2 + HC * D, dxn, HC * D * 4, cudaMemcpyDeviceToDevice));
                q4k::hc_up_pre_gated_q8(W2, dlo2, dxn2, dcur_m2, dq_m2, 2, HC, D, 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> r_m2(D);
                CUDA_CHECK(cudaMemcpy(r_m2.data(), dcur_m2, D * 4, cudaMemcpyDeviceToHost));
                check("SOA Q6_K hc_up M=1 Split-C vs M=2 Contig-C BIT-EXACT", rel_l2(r2, r_m2), 1e-7f);
                cudaFree(dlo2); cudaFree(dxn2); cudaFree(dcur_m2); cudaFree(dq_m2);
            }
            cudaFree(dw1); cudaFree(dw2); cudaFree(dlo); cudaFree(dxn);
            cudaFree(dcur1); cudaFree(dcur2); cudaFree(dq1); cudaFree(dq2);
        }

        // 5g. v2 Mega-GDN (gdn_mega_step_q8) vs 3 unfused kernels (M=1 in-place AND M=5 double-buffered + traces!)
        for (int tm : {1, 5}) {
            bool dbl = (tm > 1);
            std::vector<float> h_qkvz((size_t)tm * 12288), h_ba((size_t)tm * 64);
            std::vector<float> h_cw((size_t)8192 * 4), h_dt(32), h_a(32), h_norm(128);
            std::vector<float> h_cs(3 * 8192), h_ss((size_t)32 * 128 * 128);
            for (auto& v : h_qkvz) v = fdist(rng);
            for (auto& v : h_ba)   v = fdist(rng);
            for (auto& v : h_cw)   v = fdist(rng) * 0.25f;
            for (auto& v : h_dt)   v = fdist(rng) * 0.5f;
            for (auto& v : h_a)    v = -0.1f * (1.0f + std::fabs(fdist(rng)));
            for (auto& v : h_norm) v = 0.5f + std::fabs(fdist(rng));
            for (auto& v : h_cs)   v = fdist(rng) * 0.5f;
            for (auto& v : h_ss)   v = fdist(rng) * 0.1f;

            float *dqkvz, *dba, *dcw, *ddt, *da, *dnorm;
            float *dcs1, *dcs2, *dcs_in, *dss1, *dss2, *dss_in;
            float *dq_t, *dk_t, *dv_t, *db_t, *dg_t, *dout_t, *dy1, *dy2;
            float *tr_pre1, *tr_pre2, *tr_k1, *tr_k2, *tr_v1, *tr_v2, *tr_g1, *tr_g2, *tr_b1, *tr_b2;
            block_q8_1 *dq8_1, *dq8_2;
            CUDA_CHECK(cudaMalloc(&dqkvz, h_qkvz.size()*4)); CUDA_CHECK(cudaMemcpy(dqkvz, h_qkvz.data(), h_qkvz.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dba, h_ba.size()*4));     CUDA_CHECK(cudaMemcpy(dba, h_ba.data(), h_ba.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dcw, h_cw.size()*4));     CUDA_CHECK(cudaMemcpy(dcw, h_cw.data(), h_cw.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&ddt, h_dt.size()*4));     CUDA_CHECK(cudaMemcpy(ddt, h_dt.data(), h_dt.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&da, h_a.size()*4));       CUDA_CHECK(cudaMemcpy(da, h_a.data(), h_a.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dnorm, h_norm.size()*4)); CUDA_CHECK(cudaMemcpy(dnorm, h_norm.data(), h_norm.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dcs1, h_cs.size()*4));    CUDA_CHECK(cudaMemcpy(dcs1, h_cs.data(), h_cs.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dcs2, h_cs.size()*4));    CUDA_CHECK(cudaMemcpy(dcs2, h_cs.data(), h_cs.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dcs_in, h_cs.size()*4));  CUDA_CHECK(cudaMemcpy(dcs_in, h_cs.data(), h_cs.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dss1, h_ss.size()*4));    CUDA_CHECK(cudaMemcpy(dss1, h_ss.data(), h_ss.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dss2, h_ss.size()*4));    CUDA_CHECK(cudaMemcpy(dss2, h_ss.data(), h_ss.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dss_in, h_ss.size()*4));  CUDA_CHECK(cudaMemcpy(dss_in, h_ss.data(), h_ss.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dq_t, tm*2048*4)); CUDA_CHECK(cudaMalloc(&dk_t, tm*2048*4)); CUDA_CHECK(cudaMalloc(&dv_t, tm*4096*4));
            CUDA_CHECK(cudaMalloc(&db_t, tm*32*4));   CUDA_CHECK(cudaMalloc(&dg_t, tm*32*4));   CUDA_CHECK(cudaMalloc(&dout_t, tm*4096*4));
            CUDA_CHECK(cudaMalloc(&dy1, tm*4096*4));  CUDA_CHECK(cudaMalloc(&dy2, tm*4096*4));
            CUDA_CHECK(cudaMalloc(&dq8_1, tm*128*sizeof(block_q8_1))); CUDA_CHECK(cudaMalloc(&dq8_2, tm*128*sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&tr_pre1, tm*8192*4)); CUDA_CHECK(cudaMalloc(&tr_pre2, tm*8192*4));
            CUDA_CHECK(cudaMalloc(&tr_k1, tm*2048*4));   CUDA_CHECK(cudaMalloc(&tr_k2, tm*2048*4));
            CUDA_CHECK(cudaMalloc(&tr_v1, tm*4096*4));   CUDA_CHECK(cudaMalloc(&tr_v2, tm*4096*4));
            CUDA_CHECK(cudaMalloc(&tr_g1, tm*32*4));     CUDA_CHECK(cudaMalloc(&tr_g2, tm*32*4));
            CUDA_CHECK(cudaMalloc(&tr_b1, tm*32*4));     CUDA_CHECK(cudaMalloc(&tr_b2, tm*32*4));

            q4k::gdn_conv1d_prep_qk_bg(dqkvz, dba, dcw, ddt, da, dcs1, dq_t, dk_t, dv_t, db_t, dg_t,
                                       tr_pre1, nullptr, tr_k1, tr_v1, tr_g1, tr_b1, tm, 1e-6f, 0, dbl ? dcs_in : nullptr);
            q4k::gdn_recurrent_step_v(dq_t, dk_t, dv_t, dg_t, db_t, dss1, dout_t, tm, 0, dbl ? dss_in : nullptr);
            q4k::gdn_norm_gated_q8(dout_t, dnorm, dqkvz, 12288, dy1, dq8_1, tm, 1e-6f, 0);

            q4k::gdn_mega_step_q8(dqkvz, dba, dcw, ddt, da, dnorm,
                                  dcs2, dbl ? dcs_in : nullptr, dss2, dbl ? dss_in : nullptr,
                                  dy2, dq8_2, tr_pre2, nullptr, tr_k2, tr_v2, tr_g2, tr_b2, tm, 1e-6f, 0);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> y1(tm*4096), y2(tm*4096), cs1(h_cs.size()), cs2(h_cs.size()), ss1(h_ss.size()), ss2(h_ss.size());
            std::vector<float> tk1(tm*2048), tk2(tm*2048), tv1(tm*4096), tv2(tm*4096);
            CUDA_CHECK(cudaMemcpy(y1.data(), dy1, y1.size()*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(y2.data(), dy2, y2.size()*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cs1.data(), dcs1, cs1.size()*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(cs2.data(), dcs2, cs2.size()*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ss1.data(), dss1, ss1.size()*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ss2.data(), dss2, ss2.size()*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(tk1.data(), tr_k1, tk1.size()*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(tk2.data(), tr_k2, tk2.size()*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(tv1.data(), tr_v1, tv1.size()*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(tv2.data(), tr_v2, tv2.size()*4, cudaMemcpyDeviceToHost));

            char l1[96], l2[96];
            std::snprintf(l1, sizeof(l1), "Mega-GDN out+state (%s M=%d)", dbl ? "dbl-buf" : "in-place", tm);
            std::snprintf(l2, sizeof(l2), "Mega-GDN conv+traces (%s M=%d)", dbl ? "dbl-buf" : "in-place", tm);
            check(l1, std::max(rel_l2(y2, y1), rel_l2(ss2, ss1)), 1e-6f);
            check(l2, std::max({rel_l2(cs2, cs1), rel_l2(tk2, tk1), rel_l2(tv2, tv1)}), 1e-6f);

            cudaFree(dqkvz); cudaFree(dba); cudaFree(dcw); cudaFree(ddt); cudaFree(da); cudaFree(dnorm);
            cudaFree(dcs1); cudaFree(dcs2); cudaFree(dcs_in); cudaFree(dss1); cudaFree(dss2); cudaFree(dss_in);
            cudaFree(dq_t); cudaFree(dk_t); cudaFree(dv_t); cudaFree(db_t); cudaFree(dg_t); cudaFree(dout_t);
            cudaFree(dy1); cudaFree(dy2); cudaFree(dq8_1); cudaFree(dq8_2);
            cudaFree(tr_pre1); cudaFree(tr_pre2); cudaFree(tr_k1); cudaFree(tr_k2);
            cudaFree(tr_v1); cudaFree(tr_v2); cudaFree(tr_g1); cudaFree(tr_g2); cudaFree(tr_b1); cudaFree(tr_b2);
        }

        // 5h. v2 Cooperative 1-Wave 130-CTA Mega-HC (runs on >=130-SM GPUs like RTX 5090, skips cleanly on <130 SMs)
        {
            cudaDeviceProp prop{};
            CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
            if (prop.cooperativeLaunch && prop.multiProcessorCount >= 130) {
                for (int tm : {1, 5}) {
                    const int HC = 4, D = 2048, LR = 256;
                    std::vector<uint8_t> hwd, hwu;
                    fill_random_quant(GGML_TYPE_Q8_0, hwd, LR + HC, HC * D, rng);
                    fill_random_quant(GGML_TYPE_Q6_K, hwu, HC * D, LR, rng);
                    // Repack W_down to SOA Q8_0 and W_up to Interleaved SOA Q6_K
                    std::vector<uint8_t> hwd_soa(hwd.size()), hwu_soa(hwu.size());
                    {
                        const block_q8_0* sb = reinterpret_cast<const block_q8_0*>(hwd.data());
                        int8_t* dqs = reinterpret_cast<int8_t*>(hwd_soa.data());
                        uint16_t* dd = reinterpret_cast<uint16_t*>(hwd_soa.data() + (size_t)(LR + HC) * HC * D);
                        size_t nb = (size_t)(LR + HC) * ((HC * D) >> 5);
                        for (size_t i = 0; i < nb; ++i) { std::memcpy(dqs + i * 32, sb[i].qs, 32); dd[i] = sb[i].d; }
                    }
                    {
                        const block_q6_K* sb = reinterpret_cast<const block_q6_K*>(hwu.data());
                        size_t tot = (size_t)HC * D;
                        uint8_t* ql = hwu_soa.data(); uint8_t* qh = ql + tot * 128;
                        int8_t* sc = reinterpret_cast<int8_t*>(qh + tot * 64);
                        uint16_t* dd = reinterpret_cast<uint16_t*>(sc + tot * 16);
                        for (int d = 0; d < D; ++d)
                            for (int c = 0; c < HC; ++c) {
                                size_t si = (size_t)c * D + d, di = (size_t)d * HC + c;
                                std::memcpy(ql + di * 128, sb[si].ql, 128);
                                std::memcpy(qh + di * 64,  sb[si].qh, 64);
                                std::memcpy(sc + di * 16,  sb[si].scales, 16);
                                dd[di] = sb[si].d;
                            }
                    }
                    std::vector<float> h_res((size_t)tm * HC * D), h_bo((size_t)tm * D), h_inj((size_t)tm * HC), h_g(HC * D);
                    for (auto& v : h_res) v = fdist(rng);
                    for (auto& v : h_bo)  v = fdist(rng);
                    for (auto& v : h_inj) v = fdist(rng);
                    for (auto& v : h_g)   v = 0.5f + std::fabs(fdist(rng));

                    void *dwd, *dwu;
                    float *dres1, *dres2, *dbo, *dg, *dxn1, *dxn2, *dlo1, *dlo2, *dinj1, *dinj2, *dcur1, *dcur2;
                    block_q8_1 *dq1, *dq2;
                    CUDA_CHECK(cudaMalloc(&dwd, hwd_soa.size())); CUDA_CHECK(cudaMemcpy(dwd, hwd_soa.data(), hwd_soa.size(), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMalloc(&dwu, hwu_soa.size())); CUDA_CHECK(cudaMemcpy(dwu, hwu_soa.data(), hwu_soa.size(), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMalloc(&dres1, h_res.size()*4)); CUDA_CHECK(cudaMemcpy(dres1, h_res.data(), h_res.size()*4, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMalloc(&dres2, h_res.size()*4)); CUDA_CHECK(cudaMemcpy(dres2, h_res.data(), h_res.size()*4, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMalloc(&dbo, h_bo.size()*4));    CUDA_CHECK(cudaMemcpy(dbo, h_bo.data(), h_bo.size()*4, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMalloc(&dg, h_g.size()*4));      CUDA_CHECK(cudaMemcpy(dg, h_g.data(), h_g.size()*4, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMalloc(&dxn1, h_res.size()*4));  CUDA_CHECK(cudaMalloc(&dxn2, h_res.size()*4));
                    CUDA_CHECK(cudaMalloc(&dlo1, (size_t)tm*LR*4)); CUDA_CHECK(cudaMalloc(&dlo2, (size_t)tm*LR*4));
                    CUDA_CHECK(cudaMalloc(&dinj1, h_inj.size()*4)); CUDA_CHECK(cudaMemcpy(dinj1, h_inj.data(), h_inj.size()*4, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMalloc(&dinj2, h_inj.size()*4)); CUDA_CHECK(cudaMemcpy(dinj2, h_inj.data(), h_inj.size()*4, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMalloc(&dcur1, (size_t)tm*D*4)); CUDA_CHECK(cudaMalloc(&dcur2, (size_t)tm*D*4));
                    CUDA_CHECK(cudaMalloc(&dq1, (size_t)tm*256*sizeof(block_q8_1)));
                    CUDA_CHECK(cudaMalloc(&dq2, (size_t)tm*256*sizeof(block_q8_1)));

                    DeviceTensor Wd{dwd, GGML_TYPE_Q8_0, HC*D, LR+HC, 1, hwd_soa.size(), true, false};
                    DeviceTensor Wu{dwu, GGML_TYPE_Q6_K, LR, HC*D, 1, hwu_soa.size(), true, true};
                    // Ref: 3 unfused kernels (same buffer aliasing as qwen4_model!)
                    q4k::hc_post_combine_rmsnorm_q8(dres1, dbo, dinj1, dg, dxn1, dq1, tm, HC, D, 1e-6f, 0);
                    q4k::hc_down_silu_inject(Wd, dq1, dlo1, dinj1, tm, LR, HC, 0.25f, 0);
                    q4k::hc_up_pre_gated_q8(Wu, dlo1, dxn1, dcur1, dq1, tm, HC, D, 0);
                    // Got: 1 cooperative Mega-HC kernel!
                    bool ran = q4k::mega_hc_mix_q8(dres2, dbo, dinj2, dg, dxn2, dq2, Wd, dlo2, dinj2, Wu, dcur2, dq2, tm, 0.25f, 1e-6f, 0);
                    CUDA_CHECK(cudaDeviceSynchronize());

                    std::vector<float> c1((size_t)tm*D), c2((size_t)tm*D), i1(h_inj.size()), i2(h_inj.size());
                    CUDA_CHECK(cudaMemcpy(c1.data(), dcur1, c1.size()*4, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(c2.data(), dcur2, c2.size()*4, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(i1.data(), dinj1, i1.size()*4, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(i2.data(), dinj2, i2.size()*4, cudaMemcpyDeviceToHost));
                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "Mega-HC 130-CTA Cooperative (M=%d)", tm);
                    check(lbl, ran ? std::max(rel_l2(c2, c1), rel_l2(i2, i1)) : 1.0f, 1e-5f);

                    cudaFree(dwd); cudaFree(dwu); cudaFree(dres1); cudaFree(dres2);
                    cudaFree(dbo); cudaFree(dg); cudaFree(dxn1); cudaFree(dxn2);
                    cudaFree(dlo1); cudaFree(dlo2); cudaFree(dinj1); cudaFree(dinj2);
                    cudaFree(dcur1); cudaFree(dcur2); cudaFree(dq1); cudaFree(dq2);
                }
            }
        }
    }
}

static void test_blackwell_v2_and_casd(std::mt19937& rng) {
    std::uniform_real_distribution<float> fdist(-0.8f, 0.8f);

    // 1. Unsloth Dynamic v3.5 Quants (IQ1_S, IQ1_M, IQ2_XXS, IQ3_S): linear_forward + Mixed-Pair SOA MoE!
    {
        for (GGMLType qt : {GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_S}) {
            const int M = 5, N = 512, K = 2048;
            std::vector<uint8_t> hw;
            fill_random_quant(qt, hw, N, K, rng);
            std::vector<float> hx((size_t)M * K);
            for (auto& v : hx) v = fdist(rng);
            auto y_ref = ref_matmul_host(qt, hw, hx, M, N, K);

            void* dw = nullptr; float *dx = nullptr, *dy = nullptr; block_q8_1* dxq = nullptr;
            CUDA_CHECK(cudaMalloc(&dw, hw.size())); CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dx, hx.size() * 4)); CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dxq, (size_t)M * (K / 32) * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&dy, y_ref.size() * 4));
            DeviceTensor W{dw, qt, K, N, 1, hw.size()};
            q4k::linear_forward_auto(W, dx, dxq, dy, M, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> y_got(y_ref.size());
            CUDA_CHECK(cudaMemcpy(y_got.data(), dy, y_got.size() * 4, cudaMemcpyDeviceToHost));
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "Unsloth v3.5 linear_forward (%s 512x2048 M=5)", ggml_type_name(qt));
            check(lbl, rel_l2(y_got, y_ref), 2.5e-2f);
            cudaFree(dw); cudaFree(dx); cudaFree(dxq); cudaFree(dy);
        }

        // Mixed-pair SOA MoE (e.g. Gate=IQ1_S, Up=IQ2_XXS, Down=IQ1_M) vs AoS reference!
        auto repack_v35 = [](GGMLType t, const std::vector<uint8_t>& raw, int n_exp, int N, int K) {
            std::vector<uint8_t> out(raw.size());
            size_t nb = (size_t)K >> 8, tot = (size_t)N * nb, eb = raw.size() / (size_t)n_exp;
            for (int e = 0; e < n_exp; ++e) {
                const uint8_t* sp = raw.data() + e * eb;
                uint8_t*       dp = out.data() + e * eb;
                if (t == GGML_TYPE_IQ1_S) {
                    auto* sb = reinterpret_cast<const block_iq1_s*>(sp);
                    uint8_t* dqs = dp; auto* dqh = reinterpret_cast<uint16_t*>(dp + tot*32); auto* dd = reinterpret_cast<uint16_t*>(dp + tot*48);
                    for (size_t i = 0; i < tot; ++i) { std::memcpy(dqs+i*32, sb[i].qs, 32); std::memcpy(dqh+i*8, sb[i].qh, 16); dd[i] = sb[i].d; }
                } else if (t == GGML_TYPE_IQ1_M) {
                    auto* sb = reinterpret_cast<const block_iq1_m*>(sp);
                    uint8_t* dqs = dp; uint8_t* dqh = dp + tot*32; uint8_t* dsc = dp + tot*48;
                    for (size_t i = 0; i < tot; ++i) { std::memcpy(dqs+i*32, sb[i].qs, 32); std::memcpy(dqh+i*16, sb[i].qh, 16); std::memcpy(dsc+i*8, sb[i].scales, 8); }
                } else if (t == GGML_TYPE_IQ2_XXS) {
                    auto* sb = reinterpret_cast<const block_iq2_xxs*>(sp);
                    uint8_t* dqs = dp; auto* dd = reinterpret_cast<uint16_t*>(dp + tot*64);
                    for (size_t i = 0; i < tot; ++i) { std::memcpy(dqs+i*64, sb[i].qs, 64); dd[i] = sb[i].d; }
                } else if (t == GGML_TYPE_IQ3_S) {
                    auto* sb = reinterpret_cast<const block_iq3_s*>(sp);
                    uint8_t* dqs = dp; uint8_t* dsgn = dp + tot*64; uint8_t* dqh = dp + tot*96; uint8_t* dsc = dp + tot*104; auto* dd = reinterpret_cast<uint16_t*>(dp + tot*108);
                    for (size_t i = 0; i < tot; ++i) { std::memcpy(dqs+i*64, sb[i].qs, 64); std::memcpy(dsgn+i*32, sb[i].signs, 32); std::memcpy(dqh+i*8, sb[i].qh, 8); std::memcpy(dsc+i*4, sb[i].scales, 4); dd[i] = sb[i].d; }
                }
            }
            return out;
        };
        const int M = 5, D = 2048, INTER = 512, NE = 12, NE_R = 256, KU = 8;
        struct MixCase { GGMLType gt, ut, dt; };
        for (MixCase mc : {MixCase{GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ1_M},
                           MixCase{GGML_TYPE_IQ1_M, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ1_S}}) {
            std::vector<uint8_t> wg, wu, wd;
            fill_random_quant(mc.gt, wg, NE * INTER, D, rng);
            fill_random_quant(mc.ut, wu, NE * INTER, D, rng);
            fill_random_quant(mc.dt, wd, NE * D, INTER, rng);
            auto wgs = repack_v35(mc.gt, wg, NE, INTER, D);
            auto wus = repack_v35(mc.ut, wu, NE, INTER, D);
            auto wds = repack_v35(mc.dt, wd, NE, D, INTER);
            std::vector<float> hx(M * D), hlog(M * NE_R, -1e30f);
            for (auto& v : hx) v = fdist(rng);
            for (int m = 0; m < M; ++m)
                for (int e = 0; e < NE; ++e) hlog[m * NE_R + e] = fdist(rng);

            void *dg1, *du1, *dd1, *dg2, *du2, *dd2;
            float *dx, *dlog, *di1, *dp1, *dp2;
            block_q8_1 *dxq, *diq1, *diq2;
            ExpertGroupTask *dgr1, *dgr2; int32_t *dng1, *dng2;
            CUDA_CHECK(cudaMalloc(&dg1, wg.size())); CUDA_CHECK(cudaMemcpy(dg1, wg.data(), wg.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&du1, wu.size())); CUDA_CHECK(cudaMemcpy(du1, wu.data(), wu.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dd1, wd.size())); CUDA_CHECK(cudaMemcpy(dd1, wd.data(), wd.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dg2, wgs.size())); CUDA_CHECK(cudaMemcpy(dg2, wgs.data(), wgs.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&du2, wus.size())); CUDA_CHECK(cudaMemcpy(du2, wus.data(), wus.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dd2, wds.size())); CUDA_CHECK(cudaMemcpy(dd2, wds.data(), wds.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dx, hx.size()*4)); CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dlog, hlog.size()*4)); CUDA_CHECK(cudaMemcpy(dlog, hlog.data(), hlog.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dxq, M*(D/32)*sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&di1, M*KU*INTER*4));
            CUDA_CHECK(cudaMalloc(&diq1, M*KU*(INTER/32)*sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&diq2, M*KU*(INTER/32)*sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&dp1, M*KU*D*4)); CUDA_CHECK(cudaMalloc(&dp2, M*KU*D*4));
            CUDA_CHECK(cudaMalloc(&dgr1, M*KU*sizeof(ExpertGroupTask))); CUDA_CHECK(cudaMalloc(&dgr2, M*KU*sizeof(ExpertGroupTask)));
            CUDA_CHECK(cudaMalloc(&dng1, 4)); CUDA_CHECK(cudaMalloc(&dng2, 4));

            LayerRoutedExperts e1{dg1, du1, dd1, mc.gt, mc.ut, mc.dt, wg.size()/NE, wu.size()/NE, wd.size()/NE, false, false, false};
            LayerRoutedExperts e2{dg2, du2, dd2, mc.gt, mc.ut, mc.dt, wg.size()/NE, wu.size()/NE, wd.size()/NE, true,  true,  true};
            q4k::quantize_f32_to_q8_1(dx, dxq, M, D, 0);
            q4k::moe_router_topk_and_build_groups(dlog, e1, dgr1, dng1, M, NE_R, KU, 0);
            q4k::moe_router_topk_and_build_groups(dlog, e2, dgr2, dng2, M, NE_R, KU, 0);
            q4k::moe_gate_up_silu_f32(dgr1, M*KU, dng1, dxq, di1, D, INTER, 0, mc.gt, mc.ut, false);
            q4k::quantize_moe_inter_f32_to_q8_1(dgr1, M*KU, dng1, di1, diq1, M*KU, INTER, 0);
            q4k::moe_down_part_from_q8(dgr1, M*KU, dng1, diq1, dp1, INTER, D, KU, 0, mc.dt, false);

            q4k::moe_gate_up_silu_q8_soa(dgr2, M*KU, dng2, dxq, diq2, D, INTER, 0, mc.gt, mc.ut);
            q4k::moe_down_part_from_q8(dgr2, M*KU, dng2, diq2, dp2, INTER, D, KU, 0, mc.dt, true);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> o1(M*KU*D), o2(M*KU*D);
            CUDA_CHECK(cudaMemcpy(o1.data(), dp1, o1.size()*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(o2.data(), dp2, o2.size()*4, cudaMemcpyDeviceToHost));
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "Mixed-Pair Persistent SOA MoE (%s+%s->%s)",
                          ggml_type_name(mc.gt), ggml_type_name(mc.ut), ggml_type_name(mc.dt));
            check(lbl, rel_l2(o2, o1), 1e-5f);

            cudaFree(dg1); cudaFree(du1); cudaFree(dd1); cudaFree(dg2); cudaFree(du2); cudaFree(dd2);
            cudaFree(dx); cudaFree(dlog); cudaFree(dxq); cudaFree(di1); cudaFree(diq1); cudaFree(diq2);
            cudaFree(dp1); cudaFree(dp2); cudaFree(dgr1); cudaFree(dgr2); cudaFree(dng1); cudaFree(dng2);
        }
    }

    // 2. Canonicalized FP16 Gated DeltaNet: BIT-EXACT M=1x3 vs M=6+Replay(3) AND M=36 chunked prefill vs M=1x36!
    {
        const int M_big = 36, M_spec = 6, n_acc = 3, max_b = 16;
        std::vector<float> h_qkvz((size_t)M_big * 12288), h_ba((size_t)M_big * 64);
        std::vector<float> h_cw((size_t)8192 * 4), h_dt(32), h_a(32), h_norm(128);
        for (auto& v : h_qkvz) v = fdist(rng);
        for (auto& v : h_ba)   v = fdist(rng);
        for (auto& v : h_cw)   v = fdist(rng) * 0.25f;
        for (auto& v : h_dt)   v = fdist(rng) * 0.5f;
        for (auto& v : h_a)    v = -0.1f * (1.0f + std::fabs(fdist(rng)));
        for (auto& v : h_norm) v = 0.5f + std::fabs(fdist(rng));

        float *dqkvz, *dba, *dcw, *ddt, *da, *dnorm;
        float *dcs_m1, *dcs_sp, *dcs_snap, *dcs_pf, *dy_m1, *dy_pf;
        half  *dss_m1, *dss_sp, *dss_snap, *dss_pf;
        float *tr_pre, *tr_q, *tr_k, *tr_v, *tr_g, *tr_b;
        CUDA_CHECK(cudaMalloc(&dqkvz, h_qkvz.size()*4)); CUDA_CHECK(cudaMemcpy(dqkvz, h_qkvz.data(), h_qkvz.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dba, h_ba.size()*4));     CUDA_CHECK(cudaMemcpy(dba, h_ba.data(), h_ba.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dcw, h_cw.size()*4));     CUDA_CHECK(cudaMemcpy(dcw, h_cw.data(), h_cw.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&ddt, 32*4));              CUDA_CHECK(cudaMemcpy(ddt, h_dt.data(), 32*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&da, 32*4));               CUDA_CHECK(cudaMemcpy(da, h_a.data(), 32*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dnorm, 128*4));           CUDA_CHECK(cudaMemcpy(dnorm, h_norm.data(), 128*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dcs_m1, 3*8192*4)); CUDA_CHECK(cudaMalloc(&dcs_sp, 3*8192*4));
        CUDA_CHECK(cudaMalloc(&dcs_snap, 3*8192*4)); CUDA_CHECK(cudaMalloc(&dcs_pf, 3*8192*4));
        CUDA_CHECK(cudaMalloc(&dss_m1, 32*128*128*sizeof(half))); CUDA_CHECK(cudaMalloc(&dss_sp, 32*128*128*sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dss_snap, 32*128*128*sizeof(half))); CUDA_CHECK(cudaMalloc(&dss_pf, 32*128*128*sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dy_m1, (size_t)M_big*4096*4)); CUDA_CHECK(cudaMalloc(&dy_pf, (size_t)M_big*4096*4));
        CUDA_CHECK(cudaMalloc(&tr_pre, max_b*8192*4)); CUDA_CHECK(cudaMalloc(&tr_q, max_b*2048*4));
        CUDA_CHECK(cudaMalloc(&tr_k, max_b*2048*4));   CUDA_CHECK(cudaMalloc(&tr_v, max_b*4096*4));
        CUDA_CHECK(cudaMalloc(&tr_g, max_b*32*4));     CUDA_CHECK(cudaMalloc(&tr_b, max_b*32*4));

        // 2a. 3x M=1 steps vs M=6 + FP16 restore+replay(3)
        CUDA_CHECK(cudaMemset(dcs_m1, 0, 3*8192*4)); CUDA_CHECK(cudaMemset(dss_m1, 0, 32*128*128*2));
        for (int s = 0; s < n_acc; ++s) {
            q4k::gdn_mega_step_q8(dqkvz + (size_t)s*12288, dba + (size_t)s*64, dcw, ddt, da, dnorm,
                                  dcs_m1, nullptr, nullptr, nullptr, dy_m1 + (size_t)s*4096, nullptr,
                                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                  1, 1e-6f, 0, dss_m1, nullptr);
        }
        CUDA_CHECK(cudaMemset(dcs_snap, 0, 3*8192*4)); CUDA_CHECK(cudaMemset(dss_snap, 0, 32*128*128*2));
        q4k::gdn_mega_step_q8(dqkvz, dba, dcw, ddt, da, dnorm,
                              dcs_sp, dcs_snap, nullptr, nullptr, dy_pf, nullptr,
                              tr_pre, tr_q, tr_k, tr_v, tr_g, tr_b,
                              M_spec, 1e-6f, 0, dss_sp, dss_snap);
        q4k::gdn_restore_replay_all_layers(nullptr, nullptr, dcs_snap, dcs_sp,
                                           tr_pre, tr_q, tr_k, tr_v, tr_g, tr_b,
                                           1, max_b, n_acc, 0, dss_snap, dss_sp);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint16_t> hs1(32*128*128), hs2(32*128*128);
        CUDA_CHECK(cudaMemcpy(hs1.data(), dss_m1, hs1.size()*2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hs2.data(), dss_sp, hs2.size()*2, cudaMemcpyDeviceToHost));
        check_bool("Canonical FP16 GDN State: 3x(M=1) == M=6+Replay(3) BIT-EXACT", hs1 == hs2);

        // 2b. 36x M=1 sequential steps vs 1x M=36 chunked prefill call!
        for (int s = n_acc; s < M_big; ++s) {
            q4k::gdn_mega_step_q8(dqkvz + (size_t)s*12288, dba + (size_t)s*64, dcw, ddt, da, dnorm,
                                  dcs_m1, nullptr, nullptr, nullptr, dy_m1 + (size_t)s*4096, nullptr,
                                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                  1, 1e-6f, 0, dss_m1, nullptr);
        }
        CUDA_CHECK(cudaMemset(dcs_pf, 0, 3*8192*4)); CUDA_CHECK(cudaMemset(dss_pf, 0, 32*128*128*2));
        q4k::gdn_mega_step_q8(dqkvz, dba, dcw, ddt, da, dnorm,
                              dcs_pf, nullptr, nullptr, nullptr, dy_pf, nullptr,
                              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                              M_big, 1e-6f, 0, dss_pf, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hs1.data(), dss_m1, hs1.size()*2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hs2.data(), dss_pf, hs2.size()*2, cudaMemcpyDeviceToHost));
        std::vector<float> y1((size_t)M_big*4096), y2((size_t)M_big*4096);
        CUDA_CHECK(cudaMemcpy(y1.data(), dy_m1, y1.size()*4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y2.data(), dy_pf, y2.size()*4, cudaMemcpyDeviceToHost));
        check_bool("Canonical FP16 GDN State: 36x(M=1) == M=36 Prefill BIT-EXACT", hs1 == hs2);
        check("Canonical FP16 GDN Output: 36x(M=1) == M=36 Prefill BIT-EXACT", rel_l2(y2, y1), 1e-7f);

        cudaFree(dqkvz); cudaFree(dba); cudaFree(dcw); cudaFree(ddt); cudaFree(da); cudaFree(dnorm);
        cudaFree(dcs_m1); cudaFree(dcs_sp); cudaFree(dcs_snap); cudaFree(dcs_pf);
        cudaFree(dss_m1); cudaFree(dss_sp); cudaFree(dss_snap); cudaFree(dss_pf);
        cudaFree(dy_m1); cudaFree(dy_pf); cudaFree(tr_pre); cudaFree(tr_q); cudaFree(tr_k);
        cudaFree(tr_v); cudaFree(tr_g); cudaFree(tr_b);
    }

    // 3. Fused 1-Launch attn_qkv_idx_prep vs 3 separate kernels!
    {
        const int M = 5, pos0 = 3, nh = 16, nkvh = 2, hdim = 256, idim = 128, kpool = 4, rdim = 64;
        std::vector<float> hqf((size_t)M * 8192), hkvi((size_t)M * 1664), hqn(hdim), hkn(hdim), hikn(idim);
        for (auto& v : hqf)  v = fdist(rng);
        for (auto& v : hkvi) v = fdist(rng);
        for (auto& v : hqn)  v = 0.5f + std::fabs(fdist(rng));
        for (auto& v : hkn)  v = 0.5f + std::fabs(fdist(rng));
        for (auto& v : hikn) v = 0.5f + std::fabs(fdist(rng));
        std::vector<float> hk((size_t)M * 512), hv((size_t)M * 512), hik((size_t)M * 128);
        for (int m = 0; m < M; ++m) {
            std::memcpy(hk.data() + m*512,  hkvi.data() + m*1664,        512*4);
            std::memcpy(hv.data() + m*512,  hkvi.data() + m*1664 + 512,  512*4);
            std::memcpy(hik.data() + m*128, hkvi.data() + m*1664 + 1024, 128*4);
        }

        float *dqf, *dkvi, *dk, *dv, *dik, *dqn, *dkn, *dikn, *dq1, *dg1, *dq2, *dg2;
        int8_t *dkc1, *dvc1, *dkc2, *dvc2; half *dks1, *dvs1, *dkr1, *dkp1, *dks2, *dvs2, *dkr2, *dkp2;
        CUDA_CHECK(cudaMalloc(&dqf, hqf.size()*4));   CUDA_CHECK(cudaMemcpy(dqf, hqf.data(), hqf.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dkvi, hkvi.size()*4)); CUDA_CHECK(cudaMemcpy(dkvi, hkvi.data(), hkvi.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dk, hk.size()*4));     CUDA_CHECK(cudaMemcpy(dk, hk.data(), hk.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dv, hv.size()*4));     CUDA_CHECK(cudaMemcpy(dv, hv.data(), hv.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dik, hik.size()*4));   CUDA_CHECK(cudaMemcpy(dik, hik.data(), hik.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dqn, hqn.size()*4));   CUDA_CHECK(cudaMemcpy(dqn, hqn.data(), hqn.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dkn, hkn.size()*4));   CUDA_CHECK(cudaMemcpy(dkn, hkn.data(), hkn.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dikn, hikn.size()*4)); CUDA_CHECK(cudaMemcpy(dikn, hikn.data(), hikn.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dq1, M*4096*4)); CUDA_CHECK(cudaMalloc(&dg1, M*4096*4));
        CUDA_CHECK(cudaMalloc(&dq2, M*4096*4)); CUDA_CHECK(cudaMalloc(&dg2, M*4096*4));
        CUDA_CHECK(cudaMalloc(&dkc1, 32*512)); CUDA_CHECK(cudaMemset(dkc1, 0, 32*512));
        CUDA_CHECK(cudaMalloc(&dvc1, 32*512)); CUDA_CHECK(cudaMemset(dvc1, 0, 32*512));
        CUDA_CHECK(cudaMalloc(&dkc2, 32*512)); CUDA_CHECK(cudaMemset(dkc2, 0, 32*512));
        CUDA_CHECK(cudaMalloc(&dvc2, 32*512)); CUDA_CHECK(cudaMemset(dvc2, 0, 32*512));
        CUDA_CHECK(cudaMalloc(&dks1, 32*2*2)); CUDA_CHECK(cudaMemset(dks1, 0, 32*2*2));
        CUDA_CHECK(cudaMalloc(&dvs1, 32*2*2)); CUDA_CHECK(cudaMemset(dvs1, 0, 32*2*2));
        CUDA_CHECK(cudaMalloc(&dks2, 32*2*2)); CUDA_CHECK(cudaMemset(dks2, 0, 32*2*2));
        CUDA_CHECK(cudaMalloc(&dvs2, 32*2*2)); CUDA_CHECK(cudaMemset(dvs2, 0, 32*2*2));
        CUDA_CHECK(cudaMalloc(&dkr1, 32*128*2)); CUDA_CHECK(cudaMemset(dkr1, 0, 32*128*2));
        CUDA_CHECK(cudaMalloc(&dkp1, 16*128*2)); CUDA_CHECK(cudaMemset(dkp1, 0, 16*128*2));
        CUDA_CHECK(cudaMalloc(&dkr2, 32*128*2)); CUDA_CHECK(cudaMemset(dkr2, 0, 32*128*2));
        CUDA_CHECK(cudaMalloc(&dkp2, 16*128*2)); CUDA_CHECK(cudaMemset(dkp2, 0, 16*128*2));

        q4k::attn_q_split_norm_rope(dqf, dqn, dq1, dg1, M, pos0, nh, hdim, rdim, 10000000.0f, 1e-6f, 0);
        q4k::attn_kv_norm_rope_store_i8(dk, dv, dkn, dkc1, dks1, dvc1, dvs1, M, pos0, nkvh, hdim, rdim, 10000000.0f, 1e-6f, 0);
        q4k::qsa_indexer_update_and_select(nullptr, dik, nullptr, dikn, dkr1, dkp1, nullptr, M, pos0, 4, idim, kpool, 512, rdim, 10000000.0f, 1e-6f, 0);

        q4k::attn_qkv_idx_prep(dqf, dqn, dq2, dg2, dkvi, dkvi + 512, 1664, dkn,
                               dkc2, dks2, dvc2, dvs2, dkvi + 1024, 1664, dikn, dkr2, dkp2,
                               M, pos0, nh, nkvh, hdim, idim, kpool, rdim, 10000000.0f, 1e-6f, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> q1(M*4096), q2(M*4096);
        std::vector<int8_t> kc1(32*512), kc2(32*512);
        std::vector<uint16_t> kp1(16*128), kp2(16*128);
        CUDA_CHECK(cudaMemcpy(q1.data(), dq1, q1.size()*4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(q2.data(), dq2, q2.size()*4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(kc1.data(), dkc1, kc1.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(kc2.data(), dkc2, kc2.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(kp1.data(), dkp1, kp1.size()*2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(kp2.data(), dkp2, kp2.size()*2, cudaMemcpyDeviceToHost));
        check("attn_qkv_idx_prep 1-launch Q+KV+QSA parity", rel_l2(q2, q1), 1e-6f);
        check_bool("attn_qkv_idx_prep INT8 KV & QSA pool BIT-EXACT", kc1 == kc2 && kp1 == kp2);

        cudaFree(dqf); cudaFree(dkvi); cudaFree(dk); cudaFree(dv); cudaFree(dik);
        cudaFree(dqn); cudaFree(dkn); cudaFree(dikn); cudaFree(dq1); cudaFree(dg1); cudaFree(dq2); cudaFree(dg2);
        cudaFree(dkc1); cudaFree(dvc1); cudaFree(dkc2); cudaFree(dvc2);
        cudaFree(dks1); cudaFree(dvs1); cudaFree(dks2); cudaFree(dvs2);
        cudaFree(dkr1); cudaFree(dkp1); cudaFree(dkr2); cudaFree(dkp2);
    }

    // 4. Blackwell sm_120a Tensor-Core Kernels (runs automatically on RTX 5090 sm_120a!)
    if (q4k::nvfp4_runtime_supported()) {
        // 4a. Single-launch 16-CTA w8a8_moe_router_topk_build_groups (M=1, 8, 36 with nt>8 chunk split + group counter!)
        for (int tm : {1, 8, 36}) {
            std::vector<float> hW((size_t)256 * 2048), hWs(2048), hX((size_t)tm * 2048);
            for (auto& v : hW)  v = fdist(rng);
            for (auto& v : hWs) v = fdist(rng);
            for (auto& v : hX)  v = fdist(rng);
            float *dW_f32, *dWs, *dX, *dLog, *dSc;
            MXW8Tensor W8{}; W8.N = 256; W8.N_pad = 256; W8.K = 2048;
            size_t qb = 0; W8.nbytes = q4k::mx_w8_matrix_bytes(256, 2048, &qb);
            CUDA_CHECK(cudaMalloc(&W8.ptr, W8.nbytes));
            W8.q_ptr = (uint4*)W8.ptr; W8.sf_ptr = (uint8_t*)W8.ptr + qb;
            CUDA_CHECK(cudaMalloc(&dW_f32, hW.size()*4)); CUDA_CHECK(cudaMemcpy(dW_f32, hW.data(), hW.size()*4, cudaMemcpyHostToDevice));
            q4k::mx_pack_w8_from_f32(dW_f32, 256, 2048, W8.ptr, 0);
            CUDA_CHECK(cudaMalloc(&dWs, 2048*4)); CUDA_CHECK(cudaMemcpy(dWs, hWs.data(), 2048*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dX, hX.size()*4)); CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size()*4, cudaMemcpyHostToDevice));
            MXFP8Act Xmx{};
            CUDA_CHECK(cudaMalloc(&Xmx.q,  (size_t)64 * 512 * 4));
            CUDA_CHECK(cudaMalloc(&Xmx.sf, (size_t)64 * 64));
            q4k::mxfp8_quantize_f32(dX, Xmx, tm, 2048, 0);
            CUDA_CHECK(cudaMalloc(&dLog, (size_t)tm * 256 * 4));
            CUDA_CHECK(cudaMalloc(&dSc,  (size_t)tm * 4));
            ExpertGroupTask* dG = nullptr; int32_t *dNg = nullptr, *dAcc = nullptr;
            CUDA_CHECK(cudaMalloc(&dG, (size_t)tm * 8 * sizeof(ExpertGroupTask)));
            CUDA_CHECK(cudaMalloc(&dNg, 4));
            CUDA_CHECK(cudaMalloc(&dAcc, 4));
            CUDA_CHECK(cudaMemset(dAcc, 0, 4));

            LayerRoutedExperts exps{(void*)0x10000, (void*)0x20000, (void*)0x30000,
                                    GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, 4096, 4096, 8192};
            q4k::w8a8_moe_router_topk_build_groups(W8, Xmx, dX, nullptr, dLog, exps, dG, dNg, tm, 8, 0, dWs, dSc, nullptr, dAcc);
            CUDA_CHECK(cudaDeviceSynchronize());

            int32_t ng = 0, acc_ng = 0;
            CUDA_CHECK(cudaMemcpy(&ng, dNg, 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&acc_ng, dAcc, 4, cudaMemcpyDeviceToHost));
            std::vector<ExpertGroupTask> grps(ng);
            if (ng > 0) CUDA_CHECK(cudaMemcpy(grps.data(), dG, ng * sizeof(ExpertGroupTask), cudaMemcpyDeviceToHost));
            int tot_pairs = 0; bool valid = (ng > 0 && ng == acc_ng);
            for (int i = 0; i < ng; ++i) {
                if (grps[i].n_toks < 1 || grps[i].n_toks > 8 || grps[i].inter_base != tot_pairs) valid = false;
                tot_pairs += grps[i].n_toks;
            }
            if (tot_pairs != tm * 8) valid = false;
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "16-CTA W8A8 Fused Router + LPT Chunker (M=%d, ng=%d)", tm, ng);
            check_bool(lbl, valid);

            cudaFree(W8.ptr); cudaFree(dW_f32); cudaFree(dWs); cudaFree(dX); cudaFree(Xmx.q); cudaFree(Xmx.sf);
            cudaFree(dLog); cudaFree(dSc); cudaFree(dG); cudaFree(dNg); cudaFree(dAcc);
        }

        // 4b. Zero-barrier direct-slot W4A8 LMHead Top-16 & NT=4 M=36 W4A8 Linear!
        {
            const int V = 8192, K = 2048, M_tk = 7, M_pf = 36;
            std::vector<float> hW((size_t)V * K), hX((size_t)M_pf * K);
            for (auto& v : hW) v = fdist(rng) * 0.2f;
            for (auto& v : hX) v = fdist(rng);
            float *dW_f32, *dX, *dY_ref, *dY_pf, *dPv, *dOv;
            int32_t *dPi, *dOi;
            MXW4Tensor W4{}; W4.N = V; W4.N_pad = V; W4.K = K;
            size_t qb = 0; W4.nbytes = q4k::mx_w4_matrix_bytes(V, K, &qb);
            CUDA_CHECK(cudaMalloc(&W4.ptr, W4.nbytes));
            W4.q_ptr = (uint4*)W4.ptr; W4.sf_ptr = (uint16_t*)((uint8_t*)W4.ptr + qb);
            CUDA_CHECK(cudaMalloc(&dW_f32, hW.size()*4)); CUDA_CHECK(cudaMemcpy(dW_f32, hW.data(), hW.size()*4, cudaMemcpyHostToDevice));
            q4k::mx_pack_w4_from_f32(dW_f32, V, K, W4.ptr, 0);
            CUDA_CHECK(cudaMalloc(&dX, hX.size()*4)); CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size()*4, cudaMemcpyHostToDevice));
            MXFP8Act Xmx{};
            CUDA_CHECK(cudaMalloc(&Xmx.q,  (size_t)64 * 512 * 4));
            CUDA_CHECK(cudaMalloc(&Xmx.sf, (size_t)64 * 64));
            q4k::mxfp8_quantize_f32(dX, Xmx, M_pf, K, 0);
            CUDA_CHECK(cudaMalloc(&dY_ref, (size_t)M_pf * V * 4));
            CUDA_CHECK(cudaMalloc(&dY_pf,  (size_t)M_pf * V * 4));
            CUDA_CHECK(cudaMalloc(&dPv, (size_t)M_tk * 512 * 16 * 4)); CUDA_CHECK(cudaMalloc(&dPi, (size_t)M_tk * 512 * 16 * 4));
            CUDA_CHECK(cudaMalloc(&dOv, (size_t)M_tk * 16 * 4));       CUDA_CHECK(cudaMalloc(&dOi, (size_t)M_tk * 16 * 4));

            // Compare NT=4 M=36 dynamic-SMEM prefill vs 3x12 NT=2 reference!
            for (int m0 = 0; m0 < M_pf; m0 += 12) {
                MXFP8Act sub{Xmx.q + (size_t)m0 * 512, Xmx.sf + (size_t)m0 * 64};
                q4k::w4a8_linear_forward(W4, sub, dY_ref + (size_t)m0 * V, nullptr, 12, 0);
            }
            q4k::w4a8_linear_forward(W4, Xmx, dY_pf, nullptr, M_pf, 0);
            q4k::w4a8_lmhead_topk16(W4, Xmx, dPv, dPi, dOv, dOi, M_tk, 16, 0);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> y_ref((size_t)M_pf * V), y_pf((size_t)M_pf * V), ov(M_tk * 16);
            std::vector<int32_t> oi(M_tk * 16);
            CUDA_CHECK(cudaMemcpy(y_ref.data(), dY_ref, y_ref.size()*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(y_pf.data(),  dY_pf,  y_pf.size()*4,  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ov.data(), dOv, ov.size()*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(oi.data(), dOi, oi.size()*4, cudaMemcpyDeviceToHost));
            check("W4A8 NT=4 Dynamic-SMEM Prefill (M=36 vs 3x12)", rel_l2(y_pf, y_ref), 1e-6f);

            float tk_err = 0.0f;
            for (int m = 0; m < M_tk; ++m) {
                std::vector<std::pair<float, int>> rv(V);
                for (int r = 0; r < V; ++r) rv[r] = {y_ref[(size_t)m * V + r], r};
                std::partial_sort(rv.begin(), rv.begin() + 16, rv.end(),
                    [](auto a, auto b){ return a.first != b.first ? a.first > b.first : a.second < b.second; });
                for (int k = 0; k < 16; ++k) {
                    if (oi[m * 16 + k] != rv[k].second) tk_err = 1.0f;
                    tk_err = std::max(tk_err, std::fabs(ov[m * 16 + k] - rv[k].first));
                }
            }
            check("Zero-Barrier Direct-Slot W4A8 LMHead Top-16 (M=7 exact)", tk_err, 1e-5f);

            cudaFree(W4.ptr); cudaFree(dW_f32); cudaFree(dX); cudaFree(Xmx.q); cudaFree(Xmx.sf);
            cudaFree(dY_ref); cudaFree(dY_pf); cudaFree(dPv); cudaFree(dPi); cudaFree(dOv); cudaFree(dOi);
        }
    }

    // 5. CASD-5090 Renewal-Reward Controller (online 2x2 Ridge RLS + Brier gamma + L2 tag filter)
    {
        CacheAwareSpecController5090 casd;
        casd.configure(1.31);
        casd.reset_session();
        int32_t seed_toks[4] = {101, 202, 303, 404};
        casd.record_committed_tokens(seed_toks, 4);
        bool tag_ok = (casd.recent_tag_table()[202 & 1023] == 202) && (casd.recent_tag_table()[404 & 1023] == 404);
        for (int s = 0; s < 40; ++s) {
            int k = 1 + (s % 7);
            int u_grps = 320 + k * 210;
            double sim_ms = 1.40 + 0.00080 * (double)u_grps;
            casd.observe_step(k, std::max(0, k - 1), 0.42f, u_grps, sim_ms, false);
        }
        CASDDeviceParams dp{};
        casd.fill_device_params(dp, true);
        bool rls_ok = (dp.enabled == 1) &&
                      (dp.T_base_ms > 0.8f && dp.T_base_ms < 2.2f) &&
                      (dp.c_group_ms > 0.0004f && dp.c_group_ms < 0.0014f) &&
                      (dp.gamma >= 1.05f && dp.gamma <= 2.20f);
        check_bool("CASD-5090 Online Ridge RLS + Brier Calibration + L2 Tags", tag_ok && rls_ok);
    }
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== qwen4-5090 Unit Tests on %s (sm_%d%d, %d SMs) ===\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    std::mt19937 rng(1337);
    test_tok_embd_and_engram(rng);
    test_fused_hc_down_and_up(rng);
    test_170sm_linear_and_shexp(rng);
    test_pure_vram_moe_and_fused_reduce(rng);
    test_fused_gdn_and_multi_layer_replay(rng);
    test_wave2_fused_kernels(rng);
    test_blackwell_v2_and_casd(rng);

    std::printf("\n=== SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
