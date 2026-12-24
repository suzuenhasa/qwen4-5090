#include "kernels.cuh"
#include "ggml_quants.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <functional>

static float time_us(int iters, std::function<void()> fn) {
    for (int i = 0; i < 10; ++i) fn();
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

static void bench_linear(const char* label, GGMLType t, int N, int K, int M) {
    size_t wbytes = (size_t)N * ggml_row_nbytes(t, K);
    void* d_w; float *d_x, *d_y; block_q8_1* d_xq8;
    CUDA_CHECK(cudaMalloc(&d_w, wbytes));
    CUDA_CHECK(cudaMemset(d_w, 0x33, wbytes));
    CUDA_CHECK(cudaMalloc(&d_x, (size_t)M * K * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_x, 0, (size_t)M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, (size_t)M * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xq8, (size_t)M * (K / 32) * sizeof(block_q8_1)));
    CUDA_CHECK(cudaMemset(d_xq8, 0, (size_t)M * (K / 32) * sizeof(block_q8_1)));
    DeviceTensor W{d_w, t, K, N, 1, wbytes};

    float us = time_us(200, [&]() { q4k::linear_forward(W, d_x, d_xq8, d_y, M, 0); });
    double gbps = ((double)wbytes / 1e9) / (us / 1e6);
    std::printf("  %-44s M=%d | %7.2f us | %7.1f GB/s (%.2f MB)\n",
                label, M, us, gbps, wbytes / 1e6);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y); cudaFree(d_xq8);
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== qwen4-5090 Kernel Microbench on %s (sm_%d%d, %d SMs) ===\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    for (int M : {1, 5, 7}) {
        std::printf("\n--- Batch M = %d ---\n", M);
        q4k::kernel_tuning().use_q5k_coop4 = true;
        bench_linear("Q5_K wqkv_z 12288x2048 [coop4 1536 CTA]", GGML_TYPE_Q5_K, 12288, 2048, M);
        q4k::kernel_tuning().use_q5k_coop4 = false;
        bench_linear("Q5_K wqkv_z 12288x2048 [IMMA   192 CTA]", GGML_TYPE_Q5_K, 12288, 2048, M);
        q4k::kernel_tuning().use_q5k_coop4 = true;

        q4k::kernel_tuning().use_q8_4row_medn = true;
        bench_linear("Q6_K ssm_out 2048x4096 [4-row  512 CTA]", GGML_TYPE_Q6_K, 2048, 4096, M);
        bench_linear("Q8_0 ssm_out 2048x4096 [4-row  512 CTA]", GGML_TYPE_Q8_0, 2048, 4096, M);
        q4k::kernel_tuning().use_q8_4row_medn = false;
        bench_linear("Q6_K ssm_out 2048x4096 [8-row  256 CTA]", GGML_TYPE_Q6_K, 2048, 4096, M);
        bench_linear("Q8_0 ssm_out 2048x4096 [8-row  256 CTA]", GGML_TYPE_Q8_0, 2048, 4096, M);
        q4k::kernel_tuning().use_q8_4row_medn = true;

        q4k::kernel_tuning().use_q4k_coop4_small = true;
        bench_linear("Q4_K df_wq   2048x2048 [4-row  512 CTA]", GGML_TYPE_Q4_K, 2048, 2048, M);
        bench_linear("Q4_K df_gate 6144x2048 [8-row  768 CTA]", GGML_TYPE_Q4_K, 6144, 2048, M);
        q4k::kernel_tuning().use_q4k_coop4_small = false;
        bench_linear("Q4_K df_wq   2048x2048 [IMMA    32 CTA]", GGML_TYPE_Q4_K, 2048, 2048, M);
        bench_linear("Q4_K df_gate 6144x2048 [IMMA    96 CTA]", GGML_TYPE_Q4_K, 6144, 2048, M);
        q4k::kernel_tuning().use_q4k_coop4_small = true;

        q4k::kernel_tuning().use_lmhead_imma = true;
        bench_linear("Q6_K LMHead 248320x2048 [IMMA 7760 CTA]", GGML_TYPE_Q6_K, 248320, 2048, M);
        q4k::kernel_tuning().use_lmhead_imma = false;
        bench_linear("Q6_K LMHead 248320x2048 [coop4 31k CTA]", GGML_TYPE_Q6_K, 248320, 2048, M);
        q4k::kernel_tuning().use_lmhead_imma = true;

        bench_linear("F32  router   256x2048 [SplitK 256 CTA]", GGML_TYPE_F32, 256, 2048, M);
    }

    // Benchmark fused HC down + HC up (81x/step!)
    {
        std::printf("\n--- Fused HC & MoE (M=1 & M=5) ---\n");
        for (int M : {1, 5}) {
            size_t wd_b = 260 * ggml_row_nbytes(GGML_TYPE_Q8_0, 8192);
            size_t wu_b = 8192 * ggml_row_nbytes(GGML_TYPE_Q6_K, 256);
            void *d_wd, *d_wu; block_q8_1* d_xq8; float *d_lo, *d_inj, *d_g;
            CUDA_CHECK(cudaMalloc(&d_wd, wd_b)); CUDA_CHECK(cudaMemset(d_wd, 0x22, wd_b));
            CUDA_CHECK(cudaMalloc(&d_wu, wu_b)); CUDA_CHECK(cudaMemset(d_wu, 0x22, wu_b));
            CUDA_CHECK(cudaMalloc(&d_xq8, M * 256 * sizeof(block_q8_1))); CUDA_CHECK(cudaMemset(d_xq8, 0, M * 256 * sizeof(block_q8_1)));
            CUDA_CHECK(cudaMalloc(&d_lo, M * 256 * sizeof(float))); CUDA_CHECK(cudaMemset(d_lo, 0, M * 256 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_inj, M * 4 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_g, M * 8192 * sizeof(float)));
            DeviceTensor Wd{d_wd, GGML_TYPE_Q8_0, 8192, 260, 1, wd_b};
            DeviceTensor Wu{d_wu, GGML_TYPE_Q6_K, 256, 8192, 1, wu_b};
            float us_d = time_us(200, [&]() { q4k::hc_down_silu_inject(Wd, d_xq8, d_lo, d_inj, M, 256, 4, 0.25f, 0); });
            float us_u = time_us(200, [&]() { q4k::hc_up_from_f32(Wu, d_lo, d_g, M, 0); });
            std::printf("  hc_down_silu_inject (260x8192 Q8_0)          M=%d | %7.2f us | %7.1f GB/s\n", M, us_d, (wd_b/1e9)/(us_d/1e6));
            std::printf("  hc_up_from_f32      (8192x256 Q6_K 512 CTA)  M=%d | %7.2f us | %7.1f GB/s\n", M, us_u, (wu_b/1e9)/(us_u/1e6));
            cudaFree(d_wd); cudaFree(d_wu); cudaFree(d_xq8); cudaFree(d_lo); cudaFree(d_inj); cudaFree(d_g);
        }
    }
    return 0;
}
