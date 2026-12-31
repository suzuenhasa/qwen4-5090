#include "nvfp4_kernels.cuh"
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>

static int g_pass = 0, g_fail = 0;

static float rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return (float)std::sqrt(num / std::max(den, 1e-24));
}

static void check(const char* name, float err, float tol) {
    bool ok = std::isfinite(err) && err <= tol;
    std::printf("[%s] %-54s err=%.6e (tol=%.1e)\n", ok ? "PASS" : "FAIL", name, err, tol);
    if (ok) ++g_pass; else ++g_fail;
}

static NVFP4Act alloc_act(int K) {
    NVFP4Act a{};
    CUDA_CHECK(cudaMalloc(&a.q,  8 * (K / 8)  * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&a.sf, 8 * (K / 64) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&a.s,  8 * sizeof(float)));
    return a;
}
static void free_act(NVFP4Act& a) { cudaFree(a.q); cudaFree(a.sf); cudaFree(a.s); }

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Blackwell NVFP4 Kernel Unit Tests on %s (sm_%d%d, supported=%d) ===\n",
                prop.name, prop.major, prop.minor, (int)q4k::nvfp4_runtime_supported());
    if (!q4k::nvfp4_runtime_supported()) {
        std::printf("Skipping NVFP4 tests on non-sm_120a GPU.\n");
        return 0;
    }

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 1. General NVFP4 linear_forward (2048x2048, M=1 & M=5) + M=1 vs M=5 bit-exact!
    {
        const int N = 2048, K = 2048, M = 5;
        std::vector<float> hW((size_t)N * K), hX((size_t)M * K);
        for (auto& v : hW) v = nd(rng);
        for (auto& v : hX) v = nd(rng);
        std::vector<float> ref((size_t)M * N, 0.0f);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += (double)hW[(size_t)n * K + k] * hX[(size_t)m * K + k];
                ref[(size_t)m * N + n] = (float)s;
            }
        float *dWf, *dXf, *dY, *dY1;
        CUDA_CHECK(cudaMalloc(&dWf, hW.size()*4)); CUDA_CHECK(cudaMemcpy(dWf, hW.data(), hW.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dXf, hX.size()*4)); CUDA_CHECK(cudaMemcpy(dXf, hX.data(), hX.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dY, (size_t)M * N * 4));
        CUDA_CHECK(cudaMalloc(&dY1, (size_t)N * 4));
        NVFP4Tensor W{}; W.N = N; W.N_pad = N; W.K = K;
        size_t qb = 0; W.nbytes = q4k::nvfp4_matrix_bytes(N, K, &qb);
        CUDA_CHECK(cudaMalloc(&W.ptr, W.nbytes));
        W.q_ptr = (uint4*)W.ptr; W.sf_ptr = (uint32_t*)((uint8_t*)W.ptr + qb);
        W.global_scale = q4k::nvfp4_pack_from_f32(dWf, N, K, W.ptr, nullptr, 0);
        NVFP4Act X = alloc_act(K);
        q4k::nvfp4_quantize_f32(dXf, X, M, K, 0);
        q4k::nvfp4_linear_forward(W, X, dY, M, 0);
        q4k::nvfp4_quantize_f32(dXf, X, 1, K, 0);
        q4k::nvfp4_linear_forward(W, X, dY1, 1, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got((size_t)M * N), got1(N);
        CUDA_CHECK(cudaMemcpy(got.data(), dY, got.size()*4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got1.data(), dY1, got1.size()*4, cudaMemcpyDeviceToHost));
        std::vector<float> got_m0(got.begin(), got.begin() + N);
        check("NVFP4 linear_forward (2048x2048 M=5 vs FP32)", rel_l2(got, ref), 0.15f);
        check("NVFP4 linear_forward M=1 vs M=5 BIT-EXACT", rel_l2(got1, got_m0), 1e-7f);
        cudaFree(dWf); cudaFree(dXf); cudaFree(dY); cudaFree(dY1); cudaFree(W.ptr); free_act(X);
    }

    // 2. NVFP4 HC Down (260x8192 Split-K=16) + HC Up Pre-Gated (8192x256 interleaved)
    {
        const int M = 5, D = 2048, HC = 4, LR = 256;
        std::vector<float> hWd((size_t)(LR + HC) * (HC * D)), hWu((size_t)HC * D * LR);
        std::vector<float> hXn((size_t)M * HC * D);
        for (auto& v : hWd) v = nd(rng) * 0.25f;
        for (auto& v : hWu) v = nd(rng) * 0.25f;
        for (auto& v : hXn) v = nd(rng);

        // FP32 reference
        std::vector<float> ref_lo((size_t)M * LR), ref_inj((size_t)M * HC), ref_cur((size_t)M * D, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int r = 0; r < LR + HC; ++r) {
                double s = 0.0;
                for (int k = 0; k < HC * D; ++k) s += (double)hWd[(size_t)r * (HC * D) + k] * hXn[(size_t)m * HC * D + k];
                float v = (float)s * 0.25f;
                if (r < LR) ref_lo[(size_t)m * LR + r] = v / (1.0f + std::exp(-v));
                else        ref_inj[(size_t)m * HC + (r - LR)] = v;
            }
            for (int d = 0; d < D; ++d) {
                double sum = 0.0;
                for (int c = 0; c < HC; ++c) {
                    double g = 0.0;
                    for (int k = 0; k < LR; ++k) g += (double)hWu[((size_t)c * D + d) * LR + k] * ref_lo[(size_t)m * LR + k];
                    double sig = 1.0 / (1.0 + std::exp(-g));
                    sum += (double)hXn[((size_t)m * HC + c) * D + d] * sig;
                }
                ref_cur[(size_t)m * D + d] = (float)(sum * 0.25);
            }
        }

        float *dWd, *dWu, *dXn, *dPart, *dLo, *dInj, *dCur, *dCur1, *dLo1, *dInj1;
        CUDA_CHECK(cudaMalloc(&dWd, hWd.size()*4)); CUDA_CHECK(cudaMemcpy(dWd, hWd.data(), hWd.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dWu, hWu.size()*4)); CUDA_CHECK(cudaMemcpy(dWu, hWu.data(), hWu.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dXn, hXn.size()*4)); CUDA_CHECK(cudaMemcpy(dXn, hXn.data(), hXn.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dPart, 16 * 8 * 272 * 4));
        CUDA_CHECK(cudaMalloc(&dLo,  (size_t)M * LR * 4)); CUDA_CHECK(cudaMalloc(&dLo1,  LR * 4));
        CUDA_CHECK(cudaMalloc(&dInj, (size_t)M * HC * 4)); CUDA_CHECK(cudaMalloc(&dInj1, HC * 4));
        CUDA_CHECK(cudaMalloc(&dCur, (size_t)M * D  * 4)); CUDA_CHECK(cudaMalloc(&dCur1, D  * 4));

        NVFP4Tensor Wd{}, Wu{};
        Wd.N = LR + HC; Wd.N_pad = 272; Wd.K = HC * D;
        size_t qbd = 0; Wd.nbytes = q4k::nvfp4_matrix_bytes(Wd.N, Wd.K, &qbd);
        CUDA_CHECK(cudaMalloc(&Wd.ptr, Wd.nbytes));
        Wd.q_ptr = (uint4*)Wd.ptr; Wd.sf_ptr = (uint32_t*)((uint8_t*)Wd.ptr + qbd);
        Wd.global_scale = q4k::nvfp4_pack_from_f32(dWd, Wd.N, Wd.K, Wd.ptr, nullptr, 0);

        Wu.N = HC * D; Wu.N_pad = HC * D; Wu.K = LR;
        size_t qbu = 0; Wu.nbytes = q4k::nvfp4_matrix_bytes(Wu.N, Wu.K, &qbu);
        CUDA_CHECK(cudaMalloc(&Wu.ptr, Wu.nbytes));
        Wu.q_ptr = (uint4*)Wu.ptr; Wu.sf_ptr = (uint32_t*)((uint8_t*)Wu.ptr + qbu);
        Wu.global_scale = q4k::nvfp4_pack_hc_up_interleaved(dWu, D, LR, Wu.ptr, 0);

        NVFP4Act X8k = alloc_act(HC * D), CurA = alloc_act(D);
        q4k::nvfp4_quantize_f32(dXn, X8k, M, HC * D, 0);
        q4k::nvfp4_hc_down_silu_inject(Wd, X8k, dPart, dLo, dInj, M, 0.25f, 0);
        q4k::nvfp4_hc_up_pre_gated(Wu, dLo, dXn, dCur, &CurA, nullptr, M, 0);

        q4k::nvfp4_quantize_f32(dXn, X8k, 1, HC * D, 0);
        q4k::nvfp4_hc_down_silu_inject(Wd, X8k, dPart, dLo1, dInj1, 1, 0.25f, 0);
        q4k::nvfp4_hc_up_pre_gated(Wu, dLo1, dXn, dCur1, &CurA, nullptr, 1, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> gLo(ref_lo.size()), gInj(ref_inj.size()), gCur(ref_cur.size()), gCur1(D);
        CUDA_CHECK(cudaMemcpy(gLo.data(), dLo, gLo.size()*4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gInj.data(), dInj, gInj.size()*4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gCur.data(), dCur, gCur.size()*4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gCur1.data(), dCur1, gCur1.size()*4, cudaMemcpyDeviceToHost));
        std::vector<float> gCur_m0(gCur.begin(), gCur.begin() + D);
        check("NVFP4 HC Down lo (260x8192 Split-K=16 vs FP32)", rel_l2(gLo, ref_lo), 0.16f);
        check("NVFP4 HC Down inject (260x8192 vs FP32)", rel_l2(gInj, ref_inj), 0.20f);
        check("NVFP4 HC Up Pre-Gated (8192x256 vs FP32)", rel_l2(gCur, ref_cur), 0.12f);
        check("NVFP4 HC Down+Up M=1 vs M=5 BIT-EXACT", rel_l2(gCur1, gCur_m0), 1e-7f);

        cudaFree(dWd); cudaFree(dWu); cudaFree(dXn); cudaFree(dPart);
        cudaFree(dLo); cudaFree(dInj); cudaFree(dCur); cudaFree(dLo1); cudaFree(dInj1); cudaFree(dCur1);
        cudaFree(Wd.ptr); cudaFree(Wu.ptr); free_act(X8k); free_act(CurA);
    }

    // 3. NVFP4 MoE Gate+Up+SiLU+Quant + MoE Down + FP16 Router (M=5, 16 experts!)
    {
        const int M = 5, D = 2048, INTER = 512, NE = 16, K_TOP = 8;
        std::vector<float> hX((size_t)M * D), hWr((size_t)256 * D, 0.0f);
        for (auto& v : hX) v = nd(rng);
        for (int m = 0; m < M; ++m) hX[(size_t)m * D + 0] = 20.0f;
        for (int e = 0; e < NE; ++e)
            for (int k = 0; k < D; ++k) hWr[(size_t)e * D + k] = nd(rng) * 0.1f;
        for (int e = NE; e < 256; ++e) hWr[(size_t)e * D + 0] = -100.0f;

        std::vector<std::vector<float>> hWg(NE), hWu(NE), hWd(NE);
        for (int e = 0; e < NE; ++e) {
            hWg[e].resize((size_t)INTER * D); hWu[e].resize((size_t)INTER * D); hWd[e].resize((size_t)D * INTER);
            for (auto& v : hWg[e]) v = nd(rng) * 0.25f;
            for (auto& v : hWu[e]) v = nd(rng) * 0.25f;
            for (auto& v : hWd[e]) v = nd(rng) * 0.25f;
        }

        // Pack all NE experts into LayerNVFP4Experts
        LayerNVFP4Experts nv{};
        nv.gate_up_stride = q4k::nvfp4_matrix_bytes(2 * INTER, D, &nv.gate_up_q_bytes);
        nv.down_stride    = q4k::nvfp4_matrix_bytes(D, INTER, &nv.down_q_bytes);
        CUDA_CHECK(cudaMalloc(&nv.gate_up_ptr, (size_t)NE * nv.gate_up_stride));
        CUDA_CHECK(cudaMalloc(&nv.down_ptr,    (size_t)NE * nv.down_stride));
        CUDA_CHECK(cudaMalloc(&nv.d_gate_up_scale, NE * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&nv.d_down_scale,    NE * sizeof(float)));
        float *dTmpG, *dTmpU, *dTmpD;
        CUDA_CHECK(cudaMalloc(&dTmpG, (size_t)INTER * D * 4));
        CUDA_CHECK(cudaMalloc(&dTmpU, (size_t)INTER * D * 4));
        CUDA_CHECK(cudaMalloc(&dTmpD, (size_t)D * INTER * 4));
        for (int e = 0; e < NE; ++e) {
            CUDA_CHECK(cudaMemcpy(dTmpG, hWg[e].data(), hWg[e].size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dTmpU, hWu[e].data(), hWu[e].size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dTmpD, hWd[e].data(), hWd[e].size()*4, cudaMemcpyHostToDevice));
            q4k::nvfp4_pack_gate_up_paired(dTmpG, dTmpU, INTER, D,
                (uint8_t*)nv.gate_up_ptr + (size_t)e * nv.gate_up_stride, nv.d_gate_up_scale + e, 0);
            q4k::nvfp4_pack_from_f32(dTmpD, D, INTER,
                (uint8_t*)nv.down_ptr + (size_t)e * nv.down_stride, nv.d_down_scale + e, 0);
        }
        nv.enabled = true;

        // FP16 Router
        float *dWr32, *dX, *dLog, *dPart; half *dWr16;
        ExpertGroupTask* dGrps; int32_t* dNg;
        CUDA_CHECK(cudaMalloc(&dWr32, hWr.size()*4)); CUDA_CHECK(cudaMemcpy(dWr32, hWr.data(), hWr.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dWr16, hWr.size()*2));
        q4k::f32_to_f16_matrix(dWr32, dWr16, (int64_t)hWr.size(), 0);
        CUDA_CHECK(cudaMalloc(&dX, hX.size()*4)); CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dLog, M * 256 * 4));
        CUDA_CHECK(cudaMalloc(&dGrps, M * K_TOP * sizeof(ExpertGroupTask)));
        CUDA_CHECK(cudaMalloc(&dNg, 4));
        CUDA_CHECK(cudaMalloc(&dPart, M * K_TOP * D * 4));

        LayerRoutedExperts dummy_exps{};
        q4k::moe_router_f16_topk_build_groups(dWr16, dX, dLog, dummy_exps, dGrps, dNg, M, K_TOP, 0);

        NVFP4Act X = alloc_act(D);
        NVFP4MoEInter inter{};
        CUDA_CHECK(cudaMalloc(&inter.q,  M * K_TOP * 64 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&inter.sf, M * K_TOP * 8  * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&inter.s,  M * K_TOP * sizeof(float)));
        q4k::nvfp4_quantize_f32(dX, X, M, D, 0);
        q4k::nvfp4_moe_gate_up_silu_quant(dGrps, M * K_TOP, dNg, nv, X, inter, 0);
        q4k::nvfp4_moe_down_part(dGrps, M * K_TOP, dNg, nv, inter, dPart, K_TOP, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        int32_t ng = 0; CUDA_CHECK(cudaMemcpy(&ng, dNg, 4, cudaMemcpyDeviceToHost));
        std::vector<ExpertGroupTask> hGrps(ng);
        CUDA_CHECK(cudaMemcpy(hGrps.data(), dGrps, ng * sizeof(ExpertGroupTask), cudaMemcpyDeviceToHost));
        std::vector<float> gotPart(M * K_TOP * D), refPart(M * K_TOP * D, 0.0f);
        CUDA_CHECK(cudaMemcpy(gotPart.data(), dPart, gotPart.size()*4, cudaMemcpyDeviceToHost));

        // FP32 oracle for exact routed groups!
        for (int gi = 0; gi < ng; ++gi) {
            int e = hGrps[gi].exp_id;
            for (int ti = 0; ti < hGrps[gi].n_toks; ++ti) {
                int m = hGrps[gi].tok_idx[ti];
                int sk = hGrps[gi].slot_k[ti];
                float wt = hGrps[gi].weight[ti];
                std::vector<float> hi(INTER);
                for (int r = 0; r < INTER; ++r) {
                    double g = 0, u = 0;
                    for (int k = 0; k < D; ++k) {
                        g += (double)hWg[e][(size_t)r * D + k] * hX[(size_t)m * D + k];
                        u += (double)hWu[e][(size_t)r * D + k] * hX[(size_t)m * D + k];
                    }
                    hi[r] = (float)((g / (1.0 + std::exp(-g))) * u);
                }
                for (int r = 0; r < D; ++r) {
                    double s = 0;
                    for (int k = 0; k < INTER; ++k) s += (double)hWd[e][(size_t)r * INTER + k] * hi[k];
                    refPart[((size_t)m * K_TOP + sk) * D + r] = (float)(s * wt);
                }
            }
        }
        check("NVFP4 MoE GateUp+SiLU+Quant + Down + FP16 Router", rel_l2(gotPart, refPart), 0.25f);

        cudaFree(nv.gate_up_ptr); cudaFree(nv.down_ptr); cudaFree(nv.d_gate_up_scale); cudaFree(nv.d_down_scale);
        cudaFree(dTmpG); cudaFree(dTmpU); cudaFree(dTmpD);
        cudaFree(dWr32); cudaFree(dWr16); cudaFree(dX); cudaFree(dLog); cudaFree(dGrps); cudaFree(dNg); cudaFree(dPart);
        free_act(X); cudaFree(inter.q); cudaFree(inter.sf);
    }

    // 4. NVFP4 LMHead + Argmax & LMHead + Top-16 (N=16384, K=2048, M=7 exact vs dense NVFP4 linear!)
    {
        const int N = 16384, K = 2048, M = 7;
        std::vector<float> hW((size_t)N * K), hX((size_t)M * K);
        for (auto& v : hW) v = nd(rng) * 0.25f;
        for (auto& v : hX) v = nd(rng);
        float *dWf, *dXf, *dLog, *dPv, *dOv; int32_t *dAm, *dPi, *dOi;
        CUDA_CHECK(cudaMalloc(&dWf, hW.size()*4)); CUDA_CHECK(cudaMemcpy(dWf, hW.data(), hW.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dXf, hX.size()*4)); CUDA_CHECK(cudaMemcpy(dXf, hX.data(), hX.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dLog, (size_t)M * N * 4));
        CUDA_CHECK(cudaMalloc(&dAm, M * 4));
        CUDA_CHECK(cudaMalloc(&dPv, M * 510 * 16 * 4)); CUDA_CHECK(cudaMalloc(&dPi, M * 510 * 16 * 4));
        CUDA_CHECK(cudaMalloc(&dOv, M * 16 * 4));       CUDA_CHECK(cudaMalloc(&dOi, M * 16 * 4));

        NVFP4Tensor W{}; W.N = N; W.N_pad = N; W.K = K;
        size_t qb = 0; W.nbytes = q4k::nvfp4_matrix_bytes(N, K, &qb);
        CUDA_CHECK(cudaMalloc(&W.ptr, W.nbytes));
        W.q_ptr = (uint4*)W.ptr; W.sf_ptr = (uint32_t*)((uint8_t*)W.ptr + qb);
        W.global_scale = q4k::nvfp4_pack_from_f32(dWf, N, K, W.ptr, nullptr, 0);

        NVFP4Act X = alloc_act(K);
        q4k::nvfp4_quantize_f32(dXf, X, M, K, 0);
        q4k::nvfp4_linear_forward(W, X, dLog, M, 0);
        q4k::nvfp4_lmhead_argmax(W, X, dAm, M, 0);
        q4k::nvfp4_lmhead_topk16(W, X, dPv, dPi, dOv, dOi, M, 16, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> hLog((size_t)M * N), hOv(M * 16);
        std::vector<int32_t> hAm(M), hOi(M * 16);
        CUDA_CHECK(cudaMemcpy(hLog.data(), dLog, hLog.size()*4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hAm.data(), dAm, M*4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hOv.data(), dOv, hOv.size()*4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hOi.data(), dOi, hOi.size()*4, cudaMemcpyDeviceToHost));

        float am_err = 0.0f, tk_err = 0.0f;
        for (int m = 0; m < M; ++m) {
            std::vector<std::pair<float, int32_t>> row(N);
            for (int n = 0; n < N; ++n) row[n] = {hLog[(size_t)m * N + n], n};
            std::partial_sort(row.begin(), row.begin() + 16, row.end(),
                [](auto a, auto b){ return a.first != b.first ? a.first > b.first : a.second < b.second; });
            if (hAm[m] != row[0].second) am_err = 1.0f;
            for (int k = 0; k < 16; ++k) {
                if (hOi[m * 16 + k] != row[k].second) tk_err = 1.0f;
                tk_err = std::max(tk_err, std::fabs(hOv[m * 16 + k] - row[k].first));
            }
        }
        check("NVFP4 Fused LMHead + Argmax (M=7 EXACT)", am_err, 1e-6f);
        check("NVFP4 Fused LMHead + Top-16 (M=7 EXACT)", tk_err, 1e-6f);
        cudaFree(dWf); cudaFree(dXf); cudaFree(dLog); cudaFree(dAm);
        cudaFree(dPv); cudaFree(dPi); cudaFree(dOv); cudaFree(dOi); cudaFree(W.ptr); free_act(X);
    }

    // 5. Native 2-Bit Pre-Swizzled Blackwell Tensor-Core NV2 MoE (0.94 MiB/exp, M=5 vs FP32 & M=1 vs M=5 BIT-EXACT!)
    {
        const int M = 5, D = 2048, INTER = 512, NE = 12, K_TOP = 8;
        std::vector<float> hX((size_t)M * D), hWr((size_t)256 * D, 0.0f);
        for (auto& v : hX) v = nd(rng);
        for (int m = 0; m < M; ++m) hX[(size_t)m * D + 0] = 15.0f;
        for (int e = 0; e < NE; ++e)
            for (int k = 0; k < D; ++k) hWr[(size_t)e * D + k] = nd(rng) * 0.1f;
        for (int e = NE; e < 256; ++e) hWr[(size_t)e * D + 0] = -100.0f;

        std::vector<std::vector<float>> hWg(NE), hWu(NE), hWd(NE);
        for (int e = 0; e < NE; ++e) {
            hWg[e].resize((size_t)INTER * D); hWu[e].resize((size_t)INTER * D); hWd[e].resize((size_t)D * INTER);
            for (auto& v : hWg[e]) v = nd(rng) * 0.25f;
            for (auto& v : hWu[e]) v = nd(rng) * 0.25f;
            for (auto& v : hWd[e]) v = nd(rng) * 0.25f;
        }

        LayerNVFP4Experts nv2{};
        nv2.is_nv2         = true;
        nv2.gate_up_stride = q4k::nv2_matrix_bytes(2 * INTER, D, &nv2.gate_up_q_bytes);
        nv2.down_stride    = q4k::nv2_matrix_bytes(D, INTER, &nv2.down_q_bytes);
        CUDA_CHECK(cudaMalloc(&nv2.gate_up_ptr, (size_t)NE * nv2.gate_up_stride));
        CUDA_CHECK(cudaMalloc(&nv2.down_ptr,    (size_t)NE * nv2.down_stride));
        CUDA_CHECK(cudaMalloc(&nv2.d_gate_up_scale, NE * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&nv2.d_down_scale,    NE * sizeof(float)));
        float *dTmpG, *dTmpU, *dTmpD;
        CUDA_CHECK(cudaMalloc(&dTmpG, (size_t)INTER * D * 4));
        CUDA_CHECK(cudaMalloc(&dTmpU, (size_t)INTER * D * 4));
        CUDA_CHECK(cudaMalloc(&dTmpD, (size_t)D * INTER * 4));
        for (int e = 0; e < NE; ++e) {
            CUDA_CHECK(cudaMemcpy(dTmpG, hWg[e].data(), hWg[e].size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dTmpU, hWu[e].data(), hWu[e].size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dTmpD, hWd[e].data(), hWd[e].size()*4, cudaMemcpyHostToDevice));
            q4k::nv2_pack_gate_up_paired(dTmpG, dTmpU, INTER, D,
                (uint8_t*)nv2.gate_up_ptr + (size_t)e * nv2.gate_up_stride, nv2.d_gate_up_scale + e, 0);
            q4k::nv2_pack_from_f32(dTmpD, D, INTER,
                (uint8_t*)nv2.down_ptr + (size_t)e * nv2.down_stride, nv2.d_down_scale + e, 0);
        }
        nv2.enabled = true;

        float *dWr32, *dX, *dLog, *dPart, *dPart1; half *dWr16;
        ExpertGroupTask *dGrps, *dGrps1; int32_t *dNg, *dNg1;
        CUDA_CHECK(cudaMalloc(&dWr32, hWr.size()*4)); CUDA_CHECK(cudaMemcpy(dWr32, hWr.data(), hWr.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dWr16, hWr.size()*2));
        q4k::f32_to_f16_matrix(dWr32, dWr16, (int64_t)hWr.size(), 0);
        CUDA_CHECK(cudaMalloc(&dX, hX.size()*4)); CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dLog, M * 256 * 4));
        CUDA_CHECK(cudaMalloc(&dGrps,  M * K_TOP * sizeof(ExpertGroupTask)));
        CUDA_CHECK(cudaMalloc(&dGrps1, K_TOP * sizeof(ExpertGroupTask)));
        CUDA_CHECK(cudaMalloc(&dNg, 4)); CUDA_CHECK(cudaMalloc(&dNg1, 4));
        CUDA_CHECK(cudaMalloc(&dPart,  M * K_TOP * D * 4));
        CUDA_CHECK(cudaMalloc(&dPart1, K_TOP * D * 4));

        LayerRoutedExperts dummy{};
        q4k::moe_router_f16_topk_build_groups(dWr16, dX, dLog, dummy, dGrps, dNg, M, K_TOP, 0);
        NVFP4Act X = alloc_act(D);
        NVFP4MoEInter inter{};
        CUDA_CHECK(cudaMalloc(&inter.q,  M * K_TOP * 64 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&inter.sf, M * K_TOP * 8  * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&inter.s,  M * K_TOP * sizeof(float)));
        q4k::nvfp4_quantize_f32(dX, X, M, D, 0);
        q4k::nvfp4_moe_gate_up_silu_quant(dGrps, M * K_TOP, dNg, nv2, X, inter, 0);
        q4k::nvfp4_moe_down_part(dGrps, M * K_TOP, dNg, nv2, inter, dPart, K_TOP, 0);

        q4k::moe_router_f16_topk_build_groups(dWr16, dX, dLog, dummy, dGrps1, dNg1, 1, K_TOP, 0);
        q4k::nvfp4_quantize_f32(dX, X, 1, D, 0);
        q4k::nvfp4_moe_gate_up_silu_quant(dGrps1, K_TOP, dNg1, nv2, X, inter, 0);
        q4k::nvfp4_moe_down_part(dGrps1, K_TOP, dNg1, nv2, inter, dPart1, K_TOP, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        int32_t ng = 0; CUDA_CHECK(cudaMemcpy(&ng, dNg, 4, cudaMemcpyDeviceToHost));
        std::vector<ExpertGroupTask> hGrps(ng);
        CUDA_CHECK(cudaMemcpy(hGrps.data(), dGrps, ng * sizeof(ExpertGroupTask), cudaMemcpyDeviceToHost));
        std::vector<float> gotPart(M * K_TOP * D), gotPart1(K_TOP * D), refPart(M * K_TOP * D, 0.0f);
        CUDA_CHECK(cudaMemcpy(gotPart.data(),  dPart,  gotPart.size()*4,  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gotPart1.data(), dPart1, gotPart1.size()*4, cudaMemcpyDeviceToHost));

        for (int gi = 0; gi < ng; ++gi) {
            int e = hGrps[gi].exp_id;
            for (int ti = 0; ti < hGrps[gi].n_toks; ++ti) {
                int m = hGrps[gi].tok_idx[ti], sk = hGrps[gi].slot_k[ti];
                float wt = hGrps[gi].weight[ti];
                std::vector<float> hi(INTER);
                for (int r = 0; r < INTER; ++r) {
                    double g = 0, u = 0;
                    for (int k = 0; k < D; ++k) {
                        g += (double)hWg[e][(size_t)r * D + k] * hX[(size_t)m * D + k];
                        u += (double)hWu[e][(size_t)r * D + k] * hX[(size_t)m * D + k];
                    }
                    hi[r] = (float)((g / (1.0 + std::exp(-g))) * u);
                }
                for (int r = 0; r < D; ++r) {
                    double s = 0;
                    for (int k = 0; k < INTER; ++k) s += (double)hWd[e][(size_t)r * INTER + k] * hi[k];
                    refPart[((size_t)m * K_TOP + sk) * D + r] = (float)(s * wt);
                }
            }
        }
        std::vector<float> got_m0(gotPart.begin(), gotPart.begin() + K_TOP * D);
        check("NV2 2-Bit TensorCore MoE (0.94 MiB/exp vs FP32)", rel_l2(gotPart, refPart), 0.56f);
        check("NV2 2-Bit TensorCore MoE M=1 vs M=5 BIT-EXACT", rel_l2(gotPart1, got_m0), 1e-7f);

        // Also test 3-Bit Odd-e2m1 NV3 TensorCore MoE (+-{0.5,1.5,3,6}, 1.31 MiB/exp vs FP32 & M=1 vs M=5 BIT-EXACT!)
        LayerNVFP4Experts nv3{};
        nv3.is_nv3         = true;
        nv3.gate_up_stride = q4k::nv3_matrix_bytes(2 * INTER, D, &nv3.gate_up_q_bytes);
        nv3.down_stride    = q4k::nv3_matrix_bytes(D, INTER, &nv3.down_q_bytes);
        CUDA_CHECK(cudaMalloc(&nv3.gate_up_ptr, (size_t)NE * nv3.gate_up_stride));
        CUDA_CHECK(cudaMalloc(&nv3.down_ptr,    (size_t)NE * nv3.down_stride));
        CUDA_CHECK(cudaMalloc(&nv3.d_gate_up_scale, NE * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&nv3.d_down_scale,    NE * sizeof(float)));
        for (int e = 0; e < NE; ++e) {
            CUDA_CHECK(cudaMemcpy(dTmpG, hWg[e].data(), hWg[e].size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dTmpU, hWu[e].data(), hWu[e].size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dTmpD, hWd[e].data(), hWd[e].size()*4, cudaMemcpyHostToDevice));
            q4k::nv3_pack_gate_up_paired(dTmpG, dTmpU, INTER, D,
                (uint8_t*)nv3.gate_up_ptr + (size_t)e * nv3.gate_up_stride, nv3.d_gate_up_scale + e, 0);
            q4k::nv3_pack_from_f32(dTmpD, D, INTER,
                (uint8_t*)nv3.down_ptr + (size_t)e * nv3.down_stride, nv3.d_down_scale + e, 0);
        }
        nv3.enabled = true;

        q4k::nvfp4_quantize_f32(dX, X, M, D, 0);
        q4k::nvfp4_moe_gate_up_silu_quant(dGrps, M * K_TOP, dNg, nv3, X, inter, 0);
        q4k::nvfp4_moe_down_part(dGrps, M * K_TOP, dNg, nv3, inter, dPart, K_TOP, 0);

        q4k::nvfp4_quantize_f32(dX, X, 1, D, 0);
        q4k::nvfp4_moe_gate_up_silu_quant(dGrps1, K_TOP, dNg1, nv3, X, inter, 0);
        q4k::nvfp4_moe_down_part(dGrps1, K_TOP, dNg1, nv3, inter, dPart1, K_TOP, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(gotPart.data(),  dPart,  gotPart.size()*4,  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gotPart1.data(), dPart1, gotPart1.size()*4, cudaMemcpyDeviceToHost));
        std::vector<float> got3_m0(gotPart.begin(), gotPart.begin() + K_TOP * D);
        check("NV3 3-Bit Odd-e2m1 TensorCore MoE (1.31 MiB/exp)", rel_l2(gotPart, refPart), 0.36f);
        check("NV3 3-Bit TensorCore MoE M=1 vs M=5 BIT-EXACT", rel_l2(gotPart1, got3_m0), 1e-7f);

        cudaFree(nv3.gate_up_ptr); cudaFree(nv3.down_ptr); cudaFree(nv3.d_gate_up_scale); cudaFree(nv3.d_down_scale);

        cudaFree(nv2.gate_up_ptr); cudaFree(nv2.down_ptr); cudaFree(nv2.d_gate_up_scale); cudaFree(nv2.d_down_scale);
        cudaFree(dTmpG); cudaFree(dTmpU); cudaFree(dTmpD);
        cudaFree(dWr32); cudaFree(dWr16); cudaFree(dX); cudaFree(dLog);
        cudaFree(dGrps); cudaFree(dGrps1); cudaFree(dNg); cudaFree(dNg1); cudaFree(dPart); cudaFree(dPart1);
        free_act(X); cudaFree(inter.q); cudaFree(inter.sf); cudaFree(inter.s);
    }

    std::printf("\n=== NVFP4 SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
