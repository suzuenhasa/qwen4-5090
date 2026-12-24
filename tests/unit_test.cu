#include "kernels.cuh"
#include "dflash2.h"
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
        CUDA_CHECK(cudaDeviceSynchronize());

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

    std::printf("\n=== SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
