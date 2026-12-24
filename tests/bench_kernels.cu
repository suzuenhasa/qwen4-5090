#include "kernels.cuh"
#include "ggml_quants.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <functional>

static float time_us(int iters, std::function<void()> fn) {
    for (int i = 0; i < 15; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, 0));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(e1, 0));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    return (ms * 1000.0f) / (float)iters;
}

template <typename T>
static T* dalloc(size_t n, int fill = 0) {
    T* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    CUDA_CHECK(cudaMemset(p, fill, n * sizeof(T)));
    return p;
}

static void bench_all_for_M(int M, int n_unique_exps) {
    std::printf("\n==================== FULL-STEP KERNEL BUDGET (M=%d, unique_exps=%d) ====================\n", M, n_unique_exps);

    // Scratch buffers
    float* d_res_hc   = dalloc<float>(M * 8192);
    float* d_xn       = dalloc<float>(M * 8192);
    float* d_gate_hc  = dalloc<float>(M * 8192);
    float* d_lo       = dalloc<float>(M * 256);
    float* d_inject   = dalloc<float>(M * 4);
    float* d_cur      = dalloc<float>(M * 2048);
    float* d_out      = dalloc<float>(M * 4096);
    float* d_qkvz     = dalloc<float>(M * 12288);
    float* d_ba       = dalloc<float>(M * 64);
    float* d_norm_w   = dalloc<float>(8192);
    float* d_conv_w   = dalloc<float>(8192 * 4);
    float* d_conv_st  = dalloc<float>(3 * 8192);
    float* d_ssm_st   = dalloc<float>(32 * 128 * 128);
    float* d_q        = dalloc<float>(M * 2048);
    float* d_k        = dalloc<float>(M * 2048);
    float* d_v        = dalloc<float>(M * 4096);
    float* d_g        = dalloc<float>(M * 32);
    float* d_b        = dalloc<float>(M * 32);
    float* d_dt       = dalloc<float>(32);
    float* d_a        = dalloc<float>(32);
    float* d_router_l = dalloc<float>(M * 256);
    float* d_moe_int  = dalloc<float>(M * 8 * 512);
    float* d_moe_part = dalloc<float>(M * 8 * 2048);
    float* d_sh_out   = dalloc<float>(M * 2048);
    float* d_sh_sc    = dalloc<float>(M);
    block_q8_1* d_xq8 = dalloc<block_q8_1>(M * 256);
    block_q8_1* d_shq = dalloc<block_q8_1>(M * 16);

    auto make_w = [](GGMLType t, int N, int K) {
        size_t nb = (size_t)N * ggml_row_nbytes(t, K);
        uint8_t* p = dalloc<uint8_t>(nb, 0x22);
        return DeviceTensor{p, t, K, N, 1, nb};
    };

    // HC weights
    DeviceTensor w_hcd = make_w(GGML_TYPE_Q8_0, 260, 8192);
    DeviceTensor w_hcu = make_w(GGML_TYPE_Q6_K, 8192, 256);
    // DeltaNet weights
    DeviceTensor w_qkvz = make_w(GGML_TYPE_Q5_K, 12288, 2048);
    DeviceTensor w_ba   = make_w(GGML_TYPE_Q8_0, 64, 2048);
    DeviceTensor w_ssmo6= make_w(GGML_TYPE_Q6_K, 2048, 4096);
    DeviceTensor w_ssmo8= make_w(GGML_TYPE_Q8_0, 2048, 4096);
    // QSA weights
    DeviceTensor w_wq6  = make_w(GGML_TYPE_Q6_K, 8192, 2048);
    DeviceTensor w_wq8  = make_w(GGML_TYPE_Q8_0, 8192, 2048);
    // Router + Shexp weights
    DeviceTensor w_rtr  = make_w(GGML_TYPE_F32,  256, 2048);
    DeviceTensor w_shg  = make_w(GGML_TYPE_Q8_0, 512, 2048);
    DeviceTensor w_shu  = make_w(GGML_TYPE_Q8_0, 512, 2048);
    DeviceTensor w_shd  = make_w(GGML_TYPE_Q8_0, 2048, 512);
    DeviceTensor w_shsc = make_w(GGML_TYPE_F32,  1, 2048);
    // LMHead
    DeviceTensor w_lm   = make_w(GGML_TYPE_Q6_K, 248320, 2048);
    float* d_logits     = dalloc<float>(M * 248320);
    int32_t* d_argmax   = dalloc<int32_t>(M);

    // Routed MoE pool (64 experts for benchmark)
    auto bench_moe = [&](const char* lbl, GGMLType gt, GGMLType dt) {
        int n_exp = 64;
        size_t g_eb = (size_t)512  * ggml_row_nbytes(gt, 2048);
        size_t d_eb = (size_t)2048 * ggml_row_nbytes(dt, 512);
        uint8_t* pg = dalloc<uint8_t>(n_exp * g_eb, 0x33);
        uint8_t* pu = dalloc<uint8_t>(n_exp * g_eb, 0x33);
        uint8_t* pd = dalloc<uint8_t>(n_exp * d_eb, 0x33);

        std::vector<ExpertGroupTask> h_grp(M * 8);
        int max_g = M * 8;
        int cur = 0;
        for (int g = 0; g < n_unique_exps; ++g) {
            ExpertGroupTask t{};
            t.gate_ptr = pg + (size_t)(g % n_exp) * g_eb;
            t.up_ptr   = pu + (size_t)(g % n_exp) * g_eb;
            t.down_ptr = pd + (size_t)(g % n_exp) * d_eb;
            t.gate_type = gt; t.up_type = gt; t.down_type = dt;
            int nt = (g < (M * 8 - n_unique_exps)) ? 2 : 1;
            t.n_toks = nt;
            t.inter_base = cur;
            for (int i = 0; i < nt; ++i) { t.tok_idx[i] = i % M; t.slot_k[i] = (uint8_t)((g + i) % 8); t.weight[i] = 0.125f; }
            cur += nt;
            h_grp[g] = t;
        }
        ExpertGroupTask* d_grp = dalloc<ExpertGroupTask>(max_g);
        int32_t* d_ng = dalloc<int32_t>(1);
        CUDA_CHECK(cudaMemcpy(d_grp, h_grp.data(), max_g * sizeof(ExpertGroupTask), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ng, &n_unique_exps, sizeof(int32_t), cudaMemcpyHostToDevice));

        float us_gu = time_us(200, [&]() {
            q4k::moe_gate_up_silu_f32(d_grp, max_g, d_ng, d_xq8, d_moe_int, 2048, 512, 0, gt, gt);
        });
        float us_dn = time_us(200, [&]() {
            q4k::moe_down_part_from_f32(d_grp, max_g, d_ng, d_moe_int, d_moe_part, 512, 2048, 8, 0, dt);
        });
        double bytes_gu = (double)n_unique_exps * 2.0 * g_eb;
        double bytes_dn = (double)n_unique_exps * d_eb;
        std::printf("  [MoE %-14s] GateUp: %6.2f us (%6.1f GB/s) | Down: %6.2f us (%6.1f GB/s) | x40 = %.3f ms\n",
                    lbl, us_gu, (bytes_gu/1e9)/(us_gu/1e6), us_dn, (bytes_dn/1e9)/(us_dn/1e6), 40.0*(us_gu+us_dn)/1000.0);
        cudaFree(pg); cudaFree(pu); cudaFree(pd); cudaFree(d_grp); cudaFree(d_ng);
    };

    float u_hc_norm = time_us(200, [&]() { q4k::hc_post_combine_rmsnorm_q8(d_res_hc, d_out, d_inject, d_norm_w, d_xn, d_xq8, M, 4, 2048, 1e-6f, 0); });
    float u_hc_down = time_us(200, [&]() { q4k::hc_down_silu_inject(w_hcd, d_xq8, d_lo, d_inject, M, 256, 4, 0.25f, 0); });
    float u_hc_up   = time_us(200, [&]() { q4k::hc_up_from_f32(w_hcu, d_lo, d_gate_hc, M, 0); });
    float u_hc_pre  = time_us(200, [&]() { q4k::hc_pre_gated_q8(d_xn, d_gate_hc, d_cur, d_xq8, M, 4, 2048, 0); });
    float u_hc_uppr = time_us(200, [&]() { q4k::hc_up_pre_gated_q8(w_hcu, d_lo, d_xn, d_cur, d_xq8, M, 4, 2048, 0); });
    std::printf("  [HC x80] norm1024=%.2f down=%.2f up+pre=%.2f(fused=%.2f) us | 40*n+80*(d+fused) = %.3f ms\n",
                u_hc_norm, u_hc_down, u_hc_up + u_hc_pre, u_hc_uppr,
                (40.0*u_hc_norm + 80.0*(u_hc_down + u_hc_uppr))/1000.0);

    float u_qkvz    = time_us(200, [&]() { q4k::linear_forward(w_qkvz, d_cur, d_xq8, d_qkvz, M, 0); });
    float u_ba      = time_us(200, [&]() { q4k::linear_forward(w_ba, d_cur, d_xq8, d_ba, M, 0); });
    float u_conv    = time_us(200, [&]() { q4k::gdn_conv1d_prep_qk_bg(d_qkvz, d_ba, d_conv_w, d_dt, d_a, d_conv_st, d_q, d_k, d_v, d_b, d_g, nullptr,nullptr,nullptr,nullptr,nullptr,nullptr, M, 1e-6f, 0); });
    float u_recr    = time_us(200, [&]() { q4k::gdn_recurrent_step_v(d_q, d_k, d_v, d_g, d_b, d_ssm_st, d_out, M, 0); });
    float u_gnorm   = time_us(200, [&]() { q4k::gdn_norm_gated_q8(d_out, d_norm_w, d_qkvz, 12288, nullptr, d_xq8, M, 1e-6f, 0); });
    float u_ssmo6   = time_us(200, [&]() { q4k::linear_forward(w_ssmo6, nullptr, d_xq8, d_cur, M, 0); });
    float u_ssmo8   = time_us(200, [&]() { q4k::linear_forward(w_ssmo8, nullptr, d_xq8, d_cur, M, 0); });
    std::printf("  [GDN x30] qkvz=%.2f (ba=%.2f) conv=%.2f recr=%.2f gnorm=%.2f ssmo6=%.2f(q8=%.2f) us | x30 = %.3f ms (Q8=%.3f)\n",
                u_qkvz, u_ba, u_conv, u_recr, u_gnorm, u_ssmo6, u_ssmo8,
                30.0*(u_qkvz+u_conv+u_recr+u_gnorm+u_ssmo6)/1000.0,
                30.0*(u_qkvz+u_conv+u_recr+u_gnorm+u_ssmo8)/1000.0);

    float u_wq6     = time_us(200, [&]() { q4k::linear_forward(w_wq6, d_cur, d_xq8, d_gate_hc, M, 0); });
    float u_wq8     = time_us(200, [&]() { q4k::linear_forward(w_wq8, d_cur, d_xq8, d_gate_hc, M, 0); });
    std::printf("  [QSA x10] wq6=%.2f (q8=%.2f) wo6=%.2f (q8=%.2f) us\n", u_wq6, u_wq8, u_ssmo6, u_ssmo8);

    float u_rtr     = time_us(200, [&]() { q4k::linear_forward(w_rtr, d_cur, nullptr, d_router_l, M, 0); });
    float u_shgu    = time_us(200, [&]() { q4k::shexp_gate_up_silu_f32_q8_0(w_shg, w_shu, d_xq8, d_moe_int, M, 0); });
    float u_shd     = time_us(200, [&]() { q4k::shexp_down_from_f32_q8_0(w_shd, d_moe_int, d_sh_out, M, 0); });
    float u_shsc    = time_us(200, [&]() { q4k::linear_forward(w_shsc, d_cur, nullptr, d_sh_sc, M, 0); });
    float u_red     = time_us(200, [&]() { q4k::moe_reduce_shexp_hc_rmsnorm_q8(d_moe_part, d_sh_out, d_sh_sc, d_res_hc, d_inject, d_norm_w, d_xn, d_xq8, M, 4, 2048, 8, 1e-6f, 0); });
    std::printf("  [Router+Shexp+Red x40] rtr=%.2f sh256_gu=%.2f sh256_d=%.2f sh_sc=%.2f red1024=%.2f us | rtr+red x40=%.3f ms | sh x40=%.3f ms\n",
                u_rtr, u_shgu, u_shd, u_shsc, u_red, 40.0*(u_rtr+u_red)/1000.0, 40.0*(u_shgu+u_shd)/1000.0);

    auto& kt = q4k::kernel_tuning();
    kt.use_iq_ldg_grid = true;  kt.use_moe_down_64row = true;
    bench_moe("IQ2XS LDG+64r", GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S);
    bench_moe("IQ2S  LDG+64r", GGML_TYPE_IQ2_S,  GGML_TYPE_IQ3_XXS);
    bench_moe("IQ4XS LDG+64r", GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_K);
    kt.use_iq_ldg_grid = false; kt.use_moe_down_64row = true;
    bench_moe("IQ2XS SME+64r", GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S);
    kt.use_iq_ldg_grid = true;  kt.use_moe_down_64row = false;
    bench_moe("IQ2XS LDG+32r", GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S);
    kt.use_iq_ldg_grid = true;  kt.use_moe_down_64row = true;

    float u_lm      = time_us(100, [&]() { q4k::linear_forward(w_lm, d_cur, d_xq8, d_logits, M, 0); });
    float u_am      = time_us(200, [&]() { q4k::argmax_f32(d_logits, d_argmax, M, 248320, 0); });
    std::printf("  [LMHead x1] lm=%.2f us | argmax=%.2f us\n", u_lm, u_am);

    // Cleanup
    cudaFree(d_res_hc); cudaFree(d_xn); cudaFree(d_gate_hc); cudaFree(d_lo); cudaFree(d_inject);
    cudaFree(d_cur); cudaFree(d_out); cudaFree(d_qkvz); cudaFree(d_ba); cudaFree(d_norm_w);
    cudaFree(d_conv_w); cudaFree(d_conv_st); cudaFree(d_ssm_st); cudaFree(d_q); cudaFree(d_k);
    cudaFree(d_v); cudaFree(d_g); cudaFree(d_b); cudaFree(d_dt); cudaFree(d_a);
    cudaFree(d_router_l); cudaFree(d_moe_int); cudaFree(d_moe_part); cudaFree(d_sh_out); cudaFree(d_sh_sc);
    cudaFree(d_xq8); cudaFree(d_shq); cudaFree(d_logits); cudaFree(d_argmax);
    cudaFree(w_hcd.ptr); cudaFree(w_hcu.ptr); cudaFree(w_qkvz.ptr); cudaFree(w_ba.ptr);
    cudaFree(w_ssmo6.ptr); cudaFree(w_ssmo8.ptr); cudaFree(w_wq6.ptr); cudaFree(w_wq8.ptr);
    cudaFree(w_rtr.ptr); cudaFree(w_shg.ptr); cudaFree(w_shu.ptr); cudaFree(w_shd.ptr); cudaFree(w_shsc.ptr);
    cudaFree(w_lm.ptr);
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== qwen4-5090 Full-Step Kernel Budget on %s (sm_%d%d, %d SMs) ===\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    bench_all_for_M(1, 8);
    bench_all_for_M(5, 32);
    bench_all_for_M(8, 48);
    return 0;
}
