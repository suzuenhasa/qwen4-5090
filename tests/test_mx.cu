#include "mx_kernels.cuh"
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
        num += d * d; den += (double)b[i] * (double)b[i];
    }
    return (float)std::sqrt(num / std::max(den, 1e-24));
}

static void check(const char* name, float err, float tol) {
    bool ok = std::isfinite(err) && err <= tol;
    std::printf("[%s] %-54s err=%.6e (tol=%.1e)\n", ok ? "PASS" : "FAIL", name, err, tol);
    if (ok) ++g_pass; else ++g_fail;
}

static MXFP8Act alloc_mx(int K) {
    MXFP8Act a{};
    CUDA_CHECK(cudaMalloc(&a.q,  16 * (K / 4)  * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&a.sf, 16 * (K / 32) * sizeof(uint8_t)));
    return a;
}
static void free_mx(MXFP8Act& a) { cudaFree(a.q); cudaFree(a.sf); }

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Blackwell sm_120a MX W4A8/W8A8 Unit Tests on %s ===\n", prop.name);
    if (!q4k::nvfp4_runtime_supported()) return 0;

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 1. W4A8 Linear (2048x4096 Split-K=4 M=5) + M=1 vs M=5 bit-exact!
    {
        const int N = 2048, K = 4096, M = 5;
        std::vector<float> hW((size_t)N * K), hX((size_t)M * K);
        for (auto& v : hW) v = nd(rng);
        for (auto& v : hX) v = nd(rng);
        std::vector<float> ref((size_t)M * N, 0.0f);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double s = 0;
                for (int k = 0; k < K; ++k) s += (double)hW[(size_t)n * K + k] * hX[(size_t)m * K + k];
                ref[(size_t)m * N + n] = (float)s;
            }
        float *dWf, *dXf, *dSk, *dY, *dY1;
        CUDA_CHECK(cudaMalloc(&dWf, hW.size()*4)); CUDA_CHECK(cudaMemcpy(dWf, hW.data(), hW.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dXf, hX.size()*4)); CUDA_CHECK(cudaMemcpy(dXf, hX.data(), hX.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dSk, 4 * 8 * 2048 * 4));
        CUDA_CHECK(cudaMalloc(&dY, M * N * 4)); CUDA_CHECK(cudaMalloc(&dY1, N * 4));

        MXW4Tensor W{}; W.N = N; W.N_pad = N; W.K = K;
        size_t qb = 0; W.nbytes = q4k::mx_w4_matrix_bytes(N, K, &qb);
        CUDA_CHECK(cudaMalloc(&W.ptr, W.nbytes));
        W.q_ptr = (uint4*)W.ptr; W.sf_ptr = (uint16_t*)((uint8_t*)W.ptr + qb);
        q4k::mx_pack_w4_from_f32(dWf, N, K, W.ptr, 0);

        MXFP8Act X = alloc_mx(K);
        q4k::mxfp8_quantize_f32(dXf, X, M, K, 0);
        q4k::w4a8_linear_forward(W, X, dY, dSk, M, 0);
        q4k::mxfp8_quantize_f32(dXf, X, 1, K, 0);
        q4k::w4a8_linear_forward(W, X, dY1, dSk, 1, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> got(M * N), got1(N);
        CUDA_CHECK(cudaMemcpy(got.data(), dY, got.size()*4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got1.data(), dY1, got1.size()*4, cudaMemcpyDeviceToHost));
        std::vector<float> gm0(got.begin(), got.begin() + N);
        check("W4A8 Linear Split-K=4 (2048x4096 M=5 vs FP32)", rel_l2(got, ref), 0.14f);
        check("W4A8 Linear Split-K=4 M=1 vs M=5 BIT-EXACT", rel_l2(got1, gm0), 1e-7f);
        cudaFree(dWf); cudaFree(dXf); cudaFree(dSk); cudaFree(dY); cudaFree(dY1); cudaFree(W.ptr); free_mx(X);
    }

    // 2. W8A8 HC Down (260x8192) + W8A8 HC Up (8192x256) + Fused RMSNorm->MXFP8!
    {
        const int M = 5, D = 2048, HC = 4, LR = 256;
        std::vector<float> hWd((size_t)(LR + HC) * HC * D), hWu((size_t)HC * D * LR);
        std::vector<float> hRes((size_t)M * HC * D), hBo((size_t)M * D), hInj((size_t)M * HC), hG(HC * D);
        for (auto& v : hWd)  v = nd(rng) * 0.25f;
        for (auto& v : hWu)  v = nd(rng) * 0.25f;
        for (auto& v : hRes) v = nd(rng);
        for (auto& v : hBo)  v = nd(rng);
        for (auto& v : hInj) v = nd(rng);
        for (auto& v : hG)   v = 0.5f + std::fabs(nd(rng));

        // FP32 ref
        std::vector<float> ref_xn((size_t)M * HC * D), ref_lo((size_t)M * LR), ref_inj((size_t)M * HC), ref_cur((size_t)M * D);
        for (int m = 0; m < M; ++m) {
            for (int c = 0; c < HC; ++c) {
                float w = 2.0f / (1.0f + std::exp(-hInj[m * HC + c]));
                double s2 = 0;
                std::vector<float> tmp(D);
                for (int d = 0; d < D; ++d) {
                    tmp[d] = hRes[((size_t)m * HC + c) * D + d] + hBo[(size_t)m * D + d] * w;
                    s2 += (double)tmp[d] * tmp[d];
                }
                float inv = 1.0f / std::sqrt((float)(s2 / D) + 1e-6f);
                for (int d = 0; d < D; ++d) ref_xn[((size_t)m * HC + c) * D + d] = tmp[d] * inv * hG[c * D + d];
            }
            for (int r = 0; r < LR + HC; ++r) {
                double s = 0;
                for (int k = 0; k < HC * D; ++k) s += (double)hWd[(size_t)r * HC * D + k] * ref_xn[(size_t)m * HC * D + k];
                float v = (float)s * 0.25f;
                if (r < LR) ref_lo[(size_t)m * LR + r] = v / (1.0f + std::exp(-v));
                else        ref_inj[m * HC + (r - LR)] = v;
            }
            for (int d = 0; d < D; ++d) {
                double sum = 0;
                for (int c = 0; c < HC; ++c) {
                    double g = 0;
                    for (int k = 0; k < LR; ++k) g += (double)hWu[((size_t)c * D + d) * LR + k] * ref_lo[(size_t)m * LR + k];
                    sum += (double)ref_xn[((size_t)m * HC + c) * D + d] / (1.0 + std::exp(-g));
                }
                ref_cur[(size_t)m * D + d] = (float)(sum * 0.25);
            }
        }

        float *dWd, *dWu, *dRes, *dRes1, *dBo, *dInj, *dInj1, *dG, *dXn, *dPart, *dLo, *dCur, *dCur1;
        CUDA_CHECK(cudaMalloc(&dWd, hWd.size()*4)); CUDA_CHECK(cudaMemcpy(dWd, hWd.data(), hWd.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dWu, hWu.size()*4)); CUDA_CHECK(cudaMemcpy(dWu, hWu.data(), hWu.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dRes, hRes.size()*4)); CUDA_CHECK(cudaMemcpy(dRes, hRes.data(), hRes.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dRes1, hRes.size()*4)); CUDA_CHECK(cudaMemcpy(dRes1, hRes.data(), hRes.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dBo, hBo.size()*4)); CUDA_CHECK(cudaMemcpy(dBo, hBo.data(), hBo.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dInj, hInj.size()*4)); CUDA_CHECK(cudaMemcpy(dInj, hInj.data(), hInj.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dInj1, hInj.size()*4)); CUDA_CHECK(cudaMemcpy(dInj1, hInj.data(), hInj.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dG, hG.size()*4)); CUDA_CHECK(cudaMemcpy(dG, hG.data(), hG.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dXn, hRes.size()*4));
        CUDA_CHECK(cudaMalloc(&dPart, 16 * 8 * 272 * 4));
        CUDA_CHECK(cudaMalloc(&dLo, M * LR * 4));
        CUDA_CHECK(cudaMalloc(&dCur, M * D * 4)); CUDA_CHECK(cudaMalloc(&dCur1, D * 4));

        MXW8Tensor Wd{}, Wu{};
        Wd.N = LR + HC; Wd.N_pad = 272; Wd.K = HC * D;
        size_t qbd = 0; Wd.nbytes = q4k::mx_w8_matrix_bytes(Wd.N, Wd.K, &qbd);
        CUDA_CHECK(cudaMalloc(&Wd.ptr, Wd.nbytes));
        Wd.q_ptr = (uint4*)Wd.ptr; Wd.sf_ptr = (uint8_t*)Wd.ptr + qbd;
        q4k::mx_pack_w8_from_f32(dWd, Wd.N, Wd.K, Wd.ptr, 0);

        Wu.N = HC * D; Wu.N_pad = HC * D; Wu.K = LR;
        size_t qbu = 0; Wu.nbytes = q4k::mx_w8_matrix_bytes(Wu.N, Wu.K, &qbu);
        CUDA_CHECK(cudaMalloc(&Wu.ptr, Wu.nbytes));
        Wu.q_ptr = (uint4*)Wu.ptr; Wu.sf_ptr = (uint8_t*)Wu.ptr + qbu;
        q4k::mx_pack_w8_hc_up_interleaved(dWu, D, LR, Wu.ptr, 0);

        MXFP8Act X8k = alloc_mx(HC * D), Cur2k = alloc_mx(D);
        q4k::hc_post_combine_rmsnorm_mxfp8(dRes, dBo, dInj, dG, dXn, X8k, nullptr, M, HC, D, 1e-6f, 0);
        q4k::w8a8_hc_down_silu_inject(Wd, X8k, dPart, dLo, dInj, M, 0.25f, 0);
        q4k::w8a8_hc_up_pre_gated(Wu, dLo, dXn, dCur, &Cur2k, nullptr, M, 0);

        q4k::hc_post_combine_rmsnorm_mxfp8(dRes1, dBo, dInj1, dG, dXn, X8k, nullptr, 1, HC, D, 1e-6f, 0);
        q4k::w8a8_hc_down_silu_inject(Wd, X8k, dPart, dLo, dInj1, 1, 0.25f, 0);
        q4k::w8a8_hc_up_pre_gated(Wu, dLo, dXn, dCur1, &Cur2k, nullptr, 1, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> gCur(M * D), gCur1(D), gInj(M * HC);
        CUDA_CHECK(cudaMemcpy(gCur.data(), dCur, gCur.size()*4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gCur1.data(), dCur1, gCur1.size()*4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gInj.data(), dInj, gInj.size()*4, cudaMemcpyDeviceToHost));
        std::vector<float> gm0(gCur.begin(), gCur.begin() + D);
        check("W8A8 HC Down+Up (3.3% FP8 vs FP32)", rel_l2(gCur, ref_cur), 0.04f);
        check("W8A8 HC Down inject (3.3% FP8 vs FP32)", rel_l2(gInj, ref_inj), 0.045f);
        check("W8A8 HC Down+Up M=1 vs M=5 BIT-EXACT", rel_l2(gCur1, gm0), 1e-7f);
        cudaFree(dWd); cudaFree(dWu); cudaFree(dRes); cudaFree(dRes1); cudaFree(dBo);
        cudaFree(dInj); cudaFree(dInj1); cudaFree(dG); cudaFree(dXn); cudaFree(dPart);
        cudaFree(dLo); cudaFree(dCur); cudaFree(dCur1); cudaFree(Wd.ptr); cudaFree(Wu.ptr);
        free_mx(X8k); free_mx(Cur2k);
    }

    // 3. W8A8 Router + W4A8 MoE GateUp+SiLU+MXFP8 + W4A8 MoE Down!
    {
        const int M = 5, D = 2048, INTER = 512, NE = 16, K_TOP = 8;
        std::vector<float> hX((size_t)M * D), hWr((size_t)256 * D, 0.0f);
        for (auto& v : hX) v = nd(rng);
        for (int m = 0; m < M; ++m) hX[(size_t)m * D + 0] = 20.0f;
        for (int e = 0; e < NE; ++e) for (int k = 0; k < D; ++k) hWr[(size_t)e * D + k] = nd(rng) * 0.1f;
        for (int e = NE; e < 256; ++e) hWr[(size_t)e * D + 0] = -100.0f;

        std::vector<std::vector<float>> hWg(NE), hWu(NE), hWd(NE);
        for (int e = 0; e < NE; ++e) {
            hWg[e].resize((size_t)INTER * D); hWu[e].resize((size_t)INTER * D); hWd[e].resize((size_t)D * INTER);
            for (auto& v : hWg[e]) v = nd(rng) * 0.25f;
            for (auto& v : hWu[e]) v = nd(rng) * 0.25f;
            for (auto& v : hWd[e]) v = nd(rng) * 0.25f;
        }
        LayerMXW4Experts mx{};
        mx.gate_up_stride = q4k::mx_w4_matrix_bytes(2 * INTER, D, &mx.gate_up_q_bytes);
        mx.down_stride    = q4k::mx_w4_matrix_bytes(D, INTER, &mx.down_q_bytes);
        CUDA_CHECK(cudaMalloc(&mx.gate_up_ptr, (size_t)NE * mx.gate_up_stride));
        CUDA_CHECK(cudaMalloc(&mx.down_ptr,    (size_t)NE * mx.down_stride));
        float *dG, *dU, *dD;
        CUDA_CHECK(cudaMalloc(&dG, (size_t)INTER * D * 4));
        CUDA_CHECK(cudaMalloc(&dU, (size_t)INTER * D * 4));
        CUDA_CHECK(cudaMalloc(&dD, (size_t)D * INTER * 4));
        for (int e = 0; e < NE; ++e) {
            CUDA_CHECK(cudaMemcpy(dG, hWg[e].data(), hWg[e].size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dU, hWu[e].data(), hWu[e].size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dD, hWd[e].data(), hWd[e].size()*4, cudaMemcpyHostToDevice));
            q4k::mx_pack_w4_gate_up_paired(dG, dU, INTER, D, (uint8_t*)mx.gate_up_ptr + (size_t)e * mx.gate_up_stride, 0);
            q4k::mx_pack_w4_from_f32(dD, D, INTER, (uint8_t*)mx.down_ptr + (size_t)e * mx.down_stride, 0);
        }
        float *dWr, *dX, *dRpart, *dLog, *dPart;
        CUDA_CHECK(cudaMalloc(&dWr, hWr.size()*4)); CUDA_CHECK(cudaMemcpy(dWr, hWr.data(), hWr.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dX, hX.size()*4));   CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dRpart, 8 * 8 * 256 * 4));
        CUDA_CHECK(cudaMalloc(&dLog, M * 256 * 4));
        CUDA_CHECK(cudaMalloc(&dPart, M * K_TOP * D * 4));

        MXW8Tensor Wr{}; Wr.N = 256; Wr.N_pad = 256; Wr.K = D;
        size_t qbr = 0; Wr.nbytes = q4k::mx_w8_matrix_bytes(256, D, &qbr);
        CUDA_CHECK(cudaMalloc(&Wr.ptr, Wr.nbytes));
        Wr.q_ptr = (uint4*)Wr.ptr; Wr.sf_ptr = (uint8_t*)Wr.ptr + qbr;
        q4k::mx_pack_w8_from_f32(dWr, 256, D, Wr.ptr, 0);

        MXFP8Act X = alloc_mx(D);
        MXFP8MoEInter inter{};
        CUDA_CHECK(cudaMalloc(&inter.q,  M * K_TOP * 128 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&inter.sf, M * K_TOP * 16  * sizeof(uint8_t)));
        ExpertGroupTask* dGrps; int32_t* dNg;
        CUDA_CHECK(cudaMalloc(&dGrps, M * K_TOP * sizeof(ExpertGroupTask)));
        CUDA_CHECK(cudaMalloc(&dNg, 4));

        LayerRoutedExperts dummy{};
        q4k::mxfp8_quantize_f32(dX, X, M, D, 0);
        q4k::w8a8_moe_router_topk_build_groups(Wr, X, dX, dRpart, dLog, dummy, dGrps, dNg, M, K_TOP, 0);
        q4k::w4a8_moe_gate_up_silu_quant(dGrps, M * K_TOP, dNg, mx, X, inter, 0);
        q4k::w4a8_moe_down_part(dGrps, M * K_TOP, dNg, mx, inter, dPart, K_TOP, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        int32_t ng = 0; CUDA_CHECK(cudaMemcpy(&ng, dNg, 4, cudaMemcpyDeviceToHost));
        std::vector<ExpertGroupTask> hGrps(ng);
        CUDA_CHECK(cudaMemcpy(hGrps.data(), dGrps, ng * sizeof(ExpertGroupTask), cudaMemcpyDeviceToHost));
        std::vector<float> gotPart(M * K_TOP * D), refPart(M * K_TOP * D, 0.0f);
        CUDA_CHECK(cudaMemcpy(gotPart.data(), dPart, gotPart.size()*4, cudaMemcpyDeviceToHost));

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
        check("W8A8 Router + W4A8 MoE GateUp + Down (vs FP32)", rel_l2(gotPart, refPart), 0.22f);
        cudaFree(mx.gate_up_ptr); cudaFree(mx.down_ptr); cudaFree(dG); cudaFree(dU); cudaFree(dD);
        cudaFree(dWr); cudaFree(dX); cudaFree(dRpart); cudaFree(dLog); cudaFree(dPart);
        cudaFree(Wr.ptr); free_mx(X); cudaFree(inter.q); cudaFree(inter.sf); cudaFree(dGrps); cudaFree(dNg);
    }

    // 4. W4A8 LMHead + Argmax & Top-16 (M=7 EXACT!)
    {
        const int N = 16384, K = 2048, M = 7;
        std::vector<float> hW((size_t)N * K), hX((size_t)M * K);
        for (auto& v : hW) v = nd(rng) * 0.25f;
        for (auto& v : hX) v = nd(rng);
        float *dWf, *dXf, *dLog, *dPv, *dOv; int32_t *dAm, *dPi, *dOi;
        CUDA_CHECK(cudaMalloc(&dWf, hW.size()*4)); CUDA_CHECK(cudaMemcpy(dWf, hW.data(), hW.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dXf, hX.size()*4)); CUDA_CHECK(cudaMemcpy(dXf, hX.data(), hX.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dLog, M * N * 4)); CUDA_CHECK(cudaMalloc(&dAm, M * 4));
        CUDA_CHECK(cudaMalloc(&dPv, M * 510 * 16 * 4)); CUDA_CHECK(cudaMalloc(&dPi, M * 510 * 16 * 4));
        CUDA_CHECK(cudaMalloc(&dOv, M * 16 * 4)); CUDA_CHECK(cudaMalloc(&dOi, M * 16 * 4));

        MXW4Tensor W{}; W.N = N; W.N_pad = N; W.K = K;
        size_t qb = 0; W.nbytes = q4k::mx_w4_matrix_bytes(N, K, &qb);
        CUDA_CHECK(cudaMalloc(&W.ptr, W.nbytes));
        W.q_ptr = (uint4*)W.ptr; W.sf_ptr = (uint16_t*)((uint8_t*)W.ptr + qb);
        q4k::mx_pack_w4_from_f32(dWf, N, K, W.ptr, 0);

        MXFP8Act X = alloc_mx(K);
        q4k::mxfp8_quantize_f32(dXf, X, M, K, 0);
        q4k::w4a8_linear_forward(W, X, dLog, nullptr, M, 0);
        q4k::w4a8_lmhead_argmax(W, X, dAm, M, 0);
        q4k::w4a8_lmhead_topk16(W, X, dPv, dPi, dOv, dOi, M, 16, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> hLog(M * N), hOv(M * 16);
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
        check("W4A8 Fused LMHead + Argmax (M=7 EXACT)", am_err, 1e-6f);
        check("W4A8 Fused LMHead + Top-16 (M=7 EXACT)", tk_err, 1e-6f);
        cudaFree(dWf); cudaFree(dXf); cudaFree(dLog); cudaFree(dAm);
        cudaFree(dPv); cudaFree(dPi); cudaFree(dOv); cudaFree(dOi); cudaFree(W.ptr); free_mx(X);
    }

    // 5. W4A8 Shexp GateUp+SiLU+MXFP8 + W4A8 Shexp Down (M=5 vs FP32 + M=1 bit-exact)
    {
        const int M = 5, D = 2048, INTER = 512;
        std::vector<float> hWg((size_t)INTER * D), hWu((size_t)INTER * D), hWd((size_t)D * INTER), hX((size_t)M * D);
        for (auto& v : hWg) v = nd(rng) * 0.25f;
        for (auto& v : hWu) v = nd(rng) * 0.25f;
        for (auto& v : hWd) v = nd(rng) * 0.25f;
        for (auto& v : hX)  v = nd(rng);
        std::vector<float> ref((size_t)M * D, 0.0f);
        for (int m = 0; m < M; ++m) {
            std::vector<float> hi(INTER);
            for (int r = 0; r < INTER; ++r) {
                double g = 0, u = 0;
                for (int k = 0; k < D; ++k) {
                    g += (double)hWg[(size_t)r * D + k] * hX[(size_t)m * D + k];
                    u += (double)hWu[(size_t)r * D + k] * hX[(size_t)m * D + k];
                }
                hi[r] = (float)((g / (1.0 + std::exp(-g))) * u);
            }
            for (int r = 0; r < D; ++r) {
                double s = 0;
                for (int k = 0; k < INTER; ++k) s += (double)hWd[(size_t)r * INTER + k] * hi[k];
                ref[(size_t)m * D + r] = (float)s;
            }
        }
        float *dG, *dU, *dD, *dX, *dY, *dY1;
        CUDA_CHECK(cudaMalloc(&dG, hWg.size()*4)); CUDA_CHECK(cudaMemcpy(dG, hWg.data(), hWg.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dU, hWu.size()*4)); CUDA_CHECK(cudaMemcpy(dU, hWu.data(), hWu.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dD, hWd.size()*4)); CUDA_CHECK(cudaMemcpy(dD, hWd.data(), hWd.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dX, hX.size()*4));  CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dY, M * D * 4));    CUDA_CHECK(cudaMalloc(&dY1, D * 4));

        MXW4Tensor Wgu{}, Wdn{};
        Wgu.N = 2 * INTER; Wgu.N_pad = 2 * INTER; Wgu.K = D;
        size_t qbgu = 0; Wgu.nbytes = q4k::mx_w4_matrix_bytes(Wgu.N, Wgu.K, &qbgu);
        CUDA_CHECK(cudaMalloc(&Wgu.ptr, Wgu.nbytes));
        Wgu.q_ptr = (uint4*)Wgu.ptr; Wgu.sf_ptr = (uint16_t*)((uint8_t*)Wgu.ptr + qbgu);
        q4k::mx_pack_w4_gate_up_paired(dG, dU, INTER, D, Wgu.ptr, 0);

        Wdn.N = D; Wdn.N_pad = D; Wdn.K = INTER;
        size_t qbdn = 0; Wdn.nbytes = q4k::mx_w4_matrix_bytes(Wdn.N, Wdn.K, &qbdn);
        CUDA_CHECK(cudaMalloc(&Wdn.ptr, Wdn.nbytes));
        Wdn.q_ptr = (uint4*)Wdn.ptr; Wdn.sf_ptr = (uint16_t*)((uint8_t*)Wdn.ptr + qbdn);
        q4k::mx_pack_w4_from_f32(dD, D, INTER, Wdn.ptr, 0);

        MXFP8Act X = alloc_mx(D), I = alloc_mx(INTER);
        q4k::mxfp8_quantize_f32(dX, X, M, D, 0);
        q4k::w4a8_shexp_gate_up_silu_quant(Wgu, X, I, M, 0);
        q4k::w4a8_linear_forward(Wdn, I, dY, nullptr, M, 0);

        q4k::mxfp8_quantize_f32(dX, X, 1, D, 0);
        q4k::w4a8_shexp_gate_up_silu_quant(Wgu, X, I, 1, 0);
        q4k::w4a8_linear_forward(Wdn, I, dY1, nullptr, 1, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> got(M * D), got1(D);
        CUDA_CHECK(cudaMemcpy(got.data(), dY, got.size()*4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got1.data(), dY1, got1.size()*4, cudaMemcpyDeviceToHost));
        std::vector<float> gm0(got.begin(), got.begin() + D);
        check("W4A8 Shexp GateUp+SiLU+Down (M=5 vs FP32)", rel_l2(got, ref), 0.22f);
        check("W4A8 Shexp M=1 vs M=5 BIT-EXACT", rel_l2(got1, gm0), 1e-7f);
        cudaFree(dG); cudaFree(dU); cudaFree(dD); cudaFree(dX); cudaFree(dY); cudaFree(dY1);
        cudaFree(Wgu.ptr); cudaFree(Wdn.ptr); free_mx(X); free_mx(I);
    }

    // 6. MAX_BATCH=16 (M=13 NT=2) BIT-EXACT vs M=1: W4A8 Linear SK=4, W8A8 Linear SK=8, W8A8 HC Down+Up+NVFP4,
    //    W8A8 Router (forced nt=13 >= 9 split into 8+5!) + NVFP4/W4A8 MoE, and W4A8 LMHead Argmax!
    {
        const int M = 13, D = 2048, K4 = 4096, HC = 4, LR = 256, INTER = 512, NE = 10, K_TOP = 8;

        // 6a. W4A8 Linear Split-K=4 (M=13 vs M=1)
        {
            std::vector<float> hW((size_t)D * K4), hX((size_t)M * K4);
            for (auto& v : hW) v = nd(rng);
            for (auto& v : hX) v = nd(rng);
            float *dWf, *dXf, *dSk, *dY, *dY1;
            CUDA_CHECK(cudaMalloc(&dWf, hW.size()*4)); CUDA_CHECK(cudaMemcpy(dWf, hW.data(), hW.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dXf, hX.size()*4)); CUDA_CHECK(cudaMemcpy(dXf, hX.data(), hX.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dSk, 4 * 16 * 2048 * 4));
            CUDA_CHECK(cudaMalloc(&dY, M * D * 4)); CUDA_CHECK(cudaMalloc(&dY1, D * 4));
            MXW4Tensor W{}; W.N = D; W.N_pad = D; W.K = K4;
            size_t qb = 0; W.nbytes = q4k::mx_w4_matrix_bytes(D, K4, &qb);
            CUDA_CHECK(cudaMalloc(&W.ptr, W.nbytes));
            W.q_ptr = (uint4*)W.ptr; W.sf_ptr = (uint16_t*)((uint8_t*)W.ptr + qb);
            q4k::mx_pack_w4_from_f32(dWf, D, K4, W.ptr, 0);
            MXFP8Act X = alloc_mx(K4);
            q4k::mxfp8_quantize_f32(dXf, X, M, K4, 0);
            q4k::w4a8_linear_forward(W, X, dY, dSk, M, 0);
            q4k::mxfp8_quantize_f32(dXf + (size_t)12 * K4, X, 1, K4, 0);
            q4k::w4a8_linear_forward(W, X, dY1, dSk, 1, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> gM(M * D), g1(D);
            CUDA_CHECK(cudaMemcpy(gM.data(), dY, gM.size()*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g1.data(), dY1, g1.size()*4, cudaMemcpyDeviceToHost));
            std::vector<float> g12(gM.begin() + 12 * D, gM.begin() + 13 * D);
            check("NT=2 W4A8 Linear Split-K=4 M=13[12] vs M=1 BIT-EXACT", rel_l2(g12, g1), 1e-7f);
            cudaFree(dWf); cudaFree(dXf); cudaFree(dSk); cudaFree(dY); cudaFree(dY1); cudaFree(W.ptr); free_mx(X);
        }

        // 6b. W8A8 Linear Split-K=8 (512x2048 M=13 vs M=1)
        {
            const int N8 = 512;
            std::vector<float> hW((size_t)N8 * D), hX((size_t)M * D);
            for (auto& v : hW) v = nd(rng);
            for (auto& v : hX) v = nd(rng);
            float *dWf, *dXf, *dSk, *dY, *dY1;
            CUDA_CHECK(cudaMalloc(&dWf, hW.size()*4)); CUDA_CHECK(cudaMemcpy(dWf, hW.data(), hW.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dXf, hX.size()*4)); CUDA_CHECK(cudaMemcpy(dXf, hX.data(), hX.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dSk, 8 * 16 * 512 * 4));
            CUDA_CHECK(cudaMalloc(&dY, M * N8 * 4)); CUDA_CHECK(cudaMalloc(&dY1, N8 * 4));
            MXW8Tensor W{}; W.N = N8; W.N_pad = N8; W.K = D;
            size_t qb = 0; W.nbytes = q4k::mx_w8_matrix_bytes(N8, D, &qb);
            CUDA_CHECK(cudaMalloc(&W.ptr, W.nbytes));
            W.q_ptr = (uint4*)W.ptr; W.sf_ptr = (uint8_t*)W.ptr + qb;
            q4k::mx_pack_w8_from_f32(dWf, N8, D, W.ptr, 0);
            MXFP8Act X = alloc_mx(D);
            q4k::mxfp8_quantize_f32(dXf, X, M, D, 0);
            q4k::w8a8_linear_forward(W, X, dY, dSk, M, 0);
            q4k::mxfp8_quantize_f32(dXf + (size_t)11 * D, X, 1, D, 0);
            q4k::w8a8_linear_forward(W, X, dY1, dSk, 1, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> gM(M * N8), g1(N8);
            CUDA_CHECK(cudaMemcpy(gM.data(), dY, gM.size()*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g1.data(), dY1, g1.size()*4, cudaMemcpyDeviceToHost));
            std::vector<float> g11(gM.begin() + 11 * N8, gM.begin() + 12 * N8);
            check("NT=2 W8A8 Linear Split-K=8 M=13[11] vs M=1 BIT-EXACT", rel_l2(g11, g1), 1e-7f);
            cudaFree(dWf); cudaFree(dXf); cudaFree(dSk); cudaFree(dY); cudaFree(dY1); cudaFree(W.ptr); free_mx(X);
        }

        // 6c. W8A8 HC Down+Up (M=13[10] vs M=1 BIT-EXACT) + W8A8 Router (forced nt=13 >= 9 split!) + W4A8 MoE!
        {
            std::vector<float> hWd((size_t)(LR + HC) * HC * D), hWu((size_t)HC * D * LR);
            std::vector<float> hRes((size_t)M * HC * D), hBo((size_t)M * D), hInj((size_t)M * HC), hG(HC * D);
            for (auto& v : hWd)  v = nd(rng) * 0.25f;
            for (auto& v : hWu)  v = nd(rng) * 0.25f;
            for (auto& v : hRes) v = nd(rng);
            for (auto& v : hBo)  v = nd(rng);
            for (auto& v : hInj) v = nd(rng);
            for (auto& v : hG)   v = 0.5f + std::fabs(nd(rng));

            float *dWd, *dWu, *dRes, *dRes1, *dBo, *dInj, *dInj1, *dG, *dXn, *dPart, *dLo, *dCur, *dCur1;
            CUDA_CHECK(cudaMalloc(&dWd, hWd.size()*4)); CUDA_CHECK(cudaMemcpy(dWd, hWd.data(), hWd.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dWu, hWu.size()*4)); CUDA_CHECK(cudaMemcpy(dWu, hWu.data(), hWu.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dRes, hRes.size()*4)); CUDA_CHECK(cudaMemcpy(dRes, hRes.data(), hRes.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dRes1, HC * D * 4)); CUDA_CHECK(cudaMemcpy(dRes1, hRes.data() + (size_t)10 * HC * D, HC * D * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dBo, hBo.size()*4)); CUDA_CHECK(cudaMemcpy(dBo, hBo.data(), hBo.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dInj, hInj.size()*4)); CUDA_CHECK(cudaMemcpy(dInj, hInj.data(), hInj.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dInj1, HC * 4)); CUDA_CHECK(cudaMemcpy(dInj1, hInj.data() + 10 * HC, HC * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dG, hG.size()*4)); CUDA_CHECK(cudaMemcpy(dG, hG.data(), hG.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dXn, hRes.size()*4));
            CUDA_CHECK(cudaMalloc(&dPart, 16 * 16 * 272 * 4));
            CUDA_CHECK(cudaMalloc(&dLo, M * LR * 4));
            CUDA_CHECK(cudaMalloc(&dCur, M * D * 4)); CUDA_CHECK(cudaMalloc(&dCur1, D * 4));

            MXW8Tensor Wd{}, Wu{};
            Wd.N = LR + HC; Wd.N_pad = 272; Wd.K = HC * D;
            size_t qbd = 0; Wd.nbytes = q4k::mx_w8_matrix_bytes(Wd.N, Wd.K, &qbd);
            CUDA_CHECK(cudaMalloc(&Wd.ptr, Wd.nbytes));
            Wd.q_ptr = (uint4*)Wd.ptr; Wd.sf_ptr = (uint8_t*)Wd.ptr + qbd;
            q4k::mx_pack_w8_from_f32(dWd, Wd.N, Wd.K, Wd.ptr, 0);
            Wu.N = HC * D; Wu.N_pad = HC * D; Wu.K = LR;
            size_t qbu = 0; Wu.nbytes = q4k::mx_w8_matrix_bytes(Wu.N, Wu.K, &qbu);
            CUDA_CHECK(cudaMalloc(&Wu.ptr, Wu.nbytes));
            Wu.q_ptr = (uint4*)Wu.ptr; Wu.sf_ptr = (uint8_t*)Wu.ptr + qbu;
            q4k::mx_pack_w8_hc_up_interleaved(dWu, D, LR, Wu.ptr, 0);

            MXFP8Act X8k = alloc_mx(HC * D), Cur2k = alloc_mx(D);
            NVFP4Act Nv2k{};
            CUDA_CHECK(cudaMalloc(&Nv2k.q,  16 * 256 * 4));
            CUDA_CHECK(cudaMalloc(&Nv2k.sf, 16 * 32  * 4));
            CUDA_CHECK(cudaMalloc(&Nv2k.s,  16 * 4));

            q4k::hc_post_combine_rmsnorm_mxfp8(dRes, dBo, dInj, dG, dXn, X8k, nullptr, M, HC, D, 1e-6f, 0);
            q4k::w8a8_hc_down_silu_inject(Wd, X8k, dPart, dLo, dInj, M, 0.25f, 0);
            q4k::w8a8_hc_up_pre_gated(Wu, dLo, dXn, dCur, &Cur2k, nullptr, M, 0, &Nv2k);

            q4k::hc_post_combine_rmsnorm_mxfp8(dRes1, dBo + (size_t)10 * D, dInj1, dG, dXn, X8k, nullptr, 1, HC, D, 1e-6f, 0);
            q4k::w8a8_hc_down_silu_inject(Wd, X8k, dPart, dLo, dInj1, 1, 0.25f, 0);
            q4k::w8a8_hc_up_pre_gated(Wu, dLo, dXn, dCur1, &Cur2k, nullptr, 1, 0, &Nv2k);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> gCur(M * D), gCur1(D);
            CUDA_CHECK(cudaMemcpy(gCur.data(), dCur, gCur.size()*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(gCur1.data(), dCur1, gCur1.size()*4, cudaMemcpyDeviceToHost));
            std::vector<float> g10(gCur.begin() + 10 * D, gCur.begin() + 11 * D);
            check("NT=2 W8A8 HC Down+Up+NVFP4 M=13[10] vs M=1 BIT-EXACT", rel_l2(g10, gCur1), 1e-7f);

            // Now test Router nt=13 >= 9 split + W4A8 MoE on M=13 tokens (NE=10 guarantees experts hit 9..13 tokens!)
            std::vector<float> hWr((size_t)256 * D, 0.0f);
            for (int m = 0; m < M; ++m) gCur[(size_t)m * D + 0] = 20.0f;
            for (int e = 0; e < NE; ++e) for (int k = 0; k < D; ++k) hWr[(size_t)e * D + k] = nd(rng) * 0.1f;
            for (int e = NE; e < 256; ++e) hWr[(size_t)e * D + 0] = -100.0f;
            CUDA_CHECK(cudaMemcpy(dCur, gCur.data(), gCur.size()*4, cudaMemcpyHostToDevice));
            float *dWr, *dRpart, *dLog, *dMoep;
            CUDA_CHECK(cudaMalloc(&dWr, hWr.size()*4)); CUDA_CHECK(cudaMemcpy(dWr, hWr.data(), hWr.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dRpart, 8 * 16 * 256 * 4));
            CUDA_CHECK(cudaMalloc(&dLog, M * 256 * 4));
            CUDA_CHECK(cudaMalloc(&dMoep, M * K_TOP * D * 4));
            MXW8Tensor Wr{}; Wr.N = 256; Wr.N_pad = 256; Wr.K = D;
            size_t qbr = 0; Wr.nbytes = q4k::mx_w8_matrix_bytes(256, D, &qbr);
            CUDA_CHECK(cudaMalloc(&Wr.ptr, Wr.nbytes));
            Wr.q_ptr = (uint4*)Wr.ptr; Wr.sf_ptr = (uint8_t*)Wr.ptr + qbr;
            q4k::mx_pack_w8_from_f32(dWr, 256, D, Wr.ptr, 0);

            LayerMXW4Experts mx{};
            mx.gate_up_stride = q4k::mx_w4_matrix_bytes(2 * INTER, D, &mx.gate_up_q_bytes);
            mx.down_stride    = q4k::mx_w4_matrix_bytes(D, INTER, &mx.down_q_bytes);
            CUDA_CHECK(cudaMalloc(&mx.gate_up_ptr, (size_t)NE * mx.gate_up_stride));
            CUDA_CHECK(cudaMalloc(&mx.down_ptr,    (size_t)NE * mx.down_stride));
            float *dGg, *dUu, *dDd;
            CUDA_CHECK(cudaMalloc(&dGg, (size_t)INTER * D * 4));
            CUDA_CHECK(cudaMalloc(&dUu, (size_t)INTER * D * 4));
            CUDA_CHECK(cudaMalloc(&dDd, (size_t)D * INTER * 4));
            std::vector<float> tmp1((size_t)INTER * D), tmp2((size_t)INTER * D), tmp3((size_t)D * INTER);
            for (int e = 0; e < NE; ++e) {
                for (auto& v : tmp1) v = nd(rng) * 0.25f;
                for (auto& v : tmp2) v = nd(rng) * 0.25f;
                for (auto& v : tmp3) v = nd(rng) * 0.25f;
                CUDA_CHECK(cudaMemcpy(dGg, tmp1.data(), tmp1.size()*4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dUu, tmp2.data(), tmp2.size()*4, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dDd, tmp3.data(), tmp3.size()*4, cudaMemcpyHostToDevice));
                q4k::mx_pack_w4_gate_up_paired(dGg, dUu, INTER, D, (uint8_t*)mx.gate_up_ptr + (size_t)e * mx.gate_up_stride, 0);
                q4k::mx_pack_w4_from_f32(dDd, D, INTER, (uint8_t*)mx.down_ptr + (size_t)e * mx.down_stride, 0);
            }
            MXFP8MoEInter inter{};
            CUDA_CHECK(cudaMalloc(&inter.q,  M * K_TOP * 128 * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&inter.sf, M * K_TOP * 16  * sizeof(uint8_t)));
            ExpertGroupTask* dGrps; int32_t* dNg;
            CUDA_CHECK(cudaMalloc(&dGrps, M * K_TOP * sizeof(ExpertGroupTask)));
            CUDA_CHECK(cudaMalloc(&dNg, 4));
            LayerRoutedExperts dummy{};

            q4k::mxfp8_quantize_f32(dCur, Cur2k, M, D, 0);
            q4k::w8a8_moe_router_topk_build_groups(Wr, Cur2k, dCur, dRpart, dLog, dummy, dGrps, dNg, M, K_TOP, 0);
            q4k::w4a8_moe_gate_up_silu_quant(dGrps, M * K_TOP, dNg, mx, Cur2k, inter, 0);
            q4k::w4a8_moe_down_part(dGrps, M * K_TOP, dNg, mx, inter, dMoep, K_TOP, 0);
            CUDA_CHECK(cudaDeviceSynchronize());

            int32_t ng = 0; CUDA_CHECK(cudaMemcpy(&ng, dNg, 4, cudaMemcpyDeviceToHost));
            std::vector<ExpertGroupTask> hGrps(ng);
            CUDA_CHECK(cudaMemcpy(hGrps.data(), dGrps, ng * sizeof(ExpertGroupTask), cudaMemcpyDeviceToHost));
            std::vector<float> got13(M * K_TOP * D);
            CUDA_CHECK(cudaMemcpy(got13.data(), dMoep, got13.size()*4, cudaMemcpyDeviceToHost));

            // Verify router split invariants + bit-exact vs M=1 for token 12!
            int tot_pairs = 0, max_nt = 0, split_found = 0;
            for (int gi = 0; gi < ng; ++gi) {
                tot_pairs += hGrps[gi].n_toks;
                max_nt = std::max(max_nt, hGrps[gi].n_toks);
                if (hGrps[gi].n_toks == 8) split_found++;
            }
            float inv_err = (tot_pairs == M * K_TOP && max_nt <= 8 && split_found > 0) ? 0.0f : 1.0f;
            check("NT=2 W8A8 Router M=13 nt>=9 split invariants", inv_err, 1e-6f);

            // Compare token 12 M=13 MoE output vs M=1 BIT-EXACT!
            q4k::mxfp8_quantize_f32(dCur + (size_t)12 * D, Cur2k, 1, D, 0);
            q4k::w8a8_moe_router_topk_build_groups(Wr, Cur2k, dCur + (size_t)12 * D, dRpart, dLog, dummy, dGrps, dNg, 1, K_TOP, 0);
            q4k::w4a8_moe_gate_up_silu_quant(dGrps, K_TOP, dNg, mx, Cur2k, inter, 0);
            q4k::w4a8_moe_down_part(dGrps, K_TOP, dNg, mx, inter, dMoep, K_TOP, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> got1(K_TOP * D);
            CUDA_CHECK(cudaMemcpy(got1.data(), dMoep, got1.size()*4, cudaMemcpyDeviceToHost));
            std::vector<float> t12(got13.begin() + 12 * K_TOP * D, got13.begin() + 13 * K_TOP * D);
            check("NT=2 W8A8 Router+W4A8 MoE M=13[12] vs M=1 BIT-EXACT", rel_l2(t12, got1), 1e-7f);

            // 6d. W4A8 LMHead Argmax M=13 EXACT!
            const int NV = 16384;
            std::vector<float> hWlm((size_t)NV * D);
            for (auto& v : hWlm) v = nd(rng) * 0.25f;
            float *dWlm, *dLogLm; int32_t *dAm;
            CUDA_CHECK(cudaMalloc(&dWlm, hWlm.size()*4)); CUDA_CHECK(cudaMemcpy(dWlm, hWlm.data(), hWlm.size()*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&dLogLm, M * NV * 4)); CUDA_CHECK(cudaMalloc(&dAm, M * 4));
            MXW4Tensor Wlm{}; Wlm.N = NV; Wlm.N_pad = NV; Wlm.K = D;
            size_t qbl = 0; Wlm.nbytes = q4k::mx_w4_matrix_bytes(NV, D, &qbl);
            CUDA_CHECK(cudaMalloc(&Wlm.ptr, Wlm.nbytes));
            Wlm.q_ptr = (uint4*)Wlm.ptr; Wlm.sf_ptr = (uint16_t*)((uint8_t*)Wlm.ptr + qbl);
            q4k::mx_pack_w4_from_f32(dWlm, NV, D, Wlm.ptr, 0);
            q4k::mxfp8_quantize_f32(dCur, Cur2k, M, D, 0);
            q4k::w4a8_linear_forward(Wlm, Cur2k, dLogLm, nullptr, M, 0);
            q4k::w4a8_lmhead_argmax(Wlm, Cur2k, dAm, M, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> hLogLm(M * NV); std::vector<int32_t> hAm(M);
            CUDA_CHECK(cudaMemcpy(hLogLm.data(), dLogLm, hLogLm.size()*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hAm.data(), dAm, M*4, cudaMemcpyDeviceToHost));
            float lm_err = 0.0f;
            for (int m = 0; m < M; ++m) {
                int best = 0; float bv = hLogLm[(size_t)m * NV];
                for (int n = 1; n < NV; ++n) if (hLogLm[(size_t)m * NV + n] > bv) { bv = hLogLm[(size_t)m * NV + n]; best = n; }
                if (hAm[m] != best) lm_err = 1.0f;
            }
            check("NT=2 W4A8 Fused LMHead + Argmax (M=13 EXACT)", lm_err, 1e-6f);

            cudaFree(dWlm); cudaFree(dLogLm); cudaFree(dAm); cudaFree(Wlm.ptr);
            cudaFree(mx.gate_up_ptr); cudaFree(mx.down_ptr); cudaFree(dGg); cudaFree(dUu); cudaFree(dDd);
            cudaFree(dWr); cudaFree(dRpart); cudaFree(dLog); cudaFree(dMoep); cudaFree(Wr.ptr);
            cudaFree(inter.q); cudaFree(inter.sf); cudaFree(dGrps); cudaFree(dNg);
            cudaFree(dWd); cudaFree(dWu); cudaFree(dRes); cudaFree(dRes1); cudaFree(dBo);
            cudaFree(dInj); cudaFree(dInj1); cudaFree(dG); cudaFree(dXn); cudaFree(dPart);
            cudaFree(dLo); cudaFree(dCur); cudaFree(dCur1); cudaFree(Wd.ptr); cudaFree(Wu.ptr);
            free_mx(X8k); free_mx(Cur2k); cudaFree(Nv2k.q); cudaFree(Nv2k.sf); cudaFree(Nv2k.s);
        }
    }

    // 7. W8A8 Linear (2560x2048 + d_M_actual), W8A8 GateUp+SiLU (6144x2048), and W8A8 Split-K=6 Down (2048x6144)
    {
        const int M = 7, D = 2048, NQKV = 2560, FF = 6144;
        std::vector<float> hWqkv((size_t)NQKV * D), hWg((size_t)FF * D), hWu((size_t)FF * D), hWd((size_t)D * FF), hX((size_t)M * D);
        for (auto& v : hWqkv) v = nd(rng) * 0.25f;
        for (auto& v : hWg)   v = nd(rng) * 0.25f;
        for (auto& v : hWu)   v = nd(rng) * 0.25f;
        for (auto& v : hWd)   v = nd(rng) * 0.25f;
        for (auto& v : hX)    v = nd(rng);

        std::vector<float> ref_qkv((size_t)4 * NQKV, 0.0f), ref_mlp((size_t)M * D, 0.0f);
        for (int m = 0; m < 4; ++m)
            for (int r = 0; r < NQKV; ++r) {
                double s = 0;
                for (int k = 0; k < D; ++k) s += (double)hWqkv[(size_t)r * D + k] * hX[(size_t)m * D + k];
                ref_qkv[(size_t)m * NQKV + r] = (float)s;
            }
        for (int m = 0; m < M; ++m) {
            std::vector<float> hi(FF);
            for (int r = 0; r < FF; ++r) {
                double g = 0, u = 0;
                for (int k = 0; k < D; ++k) {
                    g += (double)hWg[(size_t)r * D + k] * hX[(size_t)m * D + k];
                    u += (double)hWu[(size_t)r * D + k] * hX[(size_t)m * D + k];
                }
                hi[r] = (float)((g / (1.0 + std::exp(-g))) * u);
            }
            for (int r = 0; r < D; ++r) {
                double s = 0;
                for (int k = 0; k < FF; ++k) s += (double)hWd[(size_t)r * FF + k] * hi[k];
                ref_mlp[(size_t)m * D + r] = (float)s;
            }
        }

        float *dWqkv, *dWg, *dWu, *dWd, *dX, *dYqkv, *dYpart;
        int32_t* dMact;
        int32_t hMact = 4;
        CUDA_CHECK(cudaMalloc(&dWqkv, hWqkv.size()*4)); CUDA_CHECK(cudaMemcpy(dWqkv, hWqkv.data(), hWqkv.size()*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dWg,   hWg.size()*4));   CUDA_CHECK(cudaMemcpy(dWg,   hWg.data(),   hWg.size()*4,   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dWu,   hWu.size()*4));   CUDA_CHECK(cudaMemcpy(dWu,   hWu.data(),   hWu.size()*4,   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dWd,   hWd.size()*4));   CUDA_CHECK(cudaMemcpy(dWd,   hWd.data(),   hWd.size()*4,   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dX,    hX.size()*4));    CUDA_CHECK(cudaMemcpy(dX,    hX.data(),    hX.size()*4,    cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dYqkv, (size_t)M * NQKV * 4));
        CUDA_CHECK(cudaMalloc(&dYpart,(size_t)6 * M * D * 4));
        CUDA_CHECK(cudaMalloc(&dMact, sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpy(dMact, &hMact, sizeof(int32_t), cudaMemcpyHostToDevice));

        MXW8Tensor Wqkv{}, Wgu{}, Wdn{};
        size_t qb = 0;
        Wqkv.N = NQKV; Wqkv.N_pad = NQKV; Wqkv.K = D; Wqkv.nbytes = q4k::mx_w8_matrix_bytes(NQKV, D, &qb);
        CUDA_CHECK(cudaMalloc(&Wqkv.ptr, Wqkv.nbytes)); Wqkv.q_ptr = (uint4*)Wqkv.ptr; Wqkv.sf_ptr = (uint8_t*)Wqkv.ptr + qb;
        q4k::mx_pack_w8_from_f32(dWqkv, NQKV, D, Wqkv.ptr, 0);

        Wgu.N = 2 * FF; Wgu.N_pad = 2 * FF; Wgu.K = D; Wgu.nbytes = q4k::mx_w8_matrix_bytes(2 * FF, D, &qb);
        CUDA_CHECK(cudaMalloc(&Wgu.ptr, Wgu.nbytes)); Wgu.q_ptr = (uint4*)Wgu.ptr; Wgu.sf_ptr = (uint8_t*)Wgu.ptr + qb;
        q4k::mx_pack_w8_gate_up_paired(dWg, dWu, FF, D, Wgu.ptr, 0);

        Wdn.N = D; Wdn.N_pad = D; Wdn.K = FF; Wdn.nbytes = q4k::mx_w8_matrix_bytes(D, FF, &qb);
        CUDA_CHECK(cudaMalloc(&Wdn.ptr, Wdn.nbytes)); Wdn.q_ptr = (uint4*)Wdn.ptr; Wdn.sf_ptr = (uint8_t*)Wdn.ptr + qb;
        q4k::mx_pack_w8_from_f32(dWd, D, FF, Wdn.ptr, 0);

        MXFP8Act X = alloc_mx(D), I6k = alloc_mx(FF);
        q4k::mxfp8_quantize_f32(dX, X, M, D, 0);
        q4k::w8a8_linear_forward(Wqkv, X, dYqkv, nullptr, M, 0, dMact);
        q4k::w8a8_shexp_gate_up_silu_quant(Wgu, X, I6k, M, 0);
        q4k::w8a8_linear_6k_splitk6_part(Wdn, I6k, dYpart, M, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> got_qkv((size_t)4 * NQKV), got_part((size_t)6 * M * D), got_mlp((size_t)M * D, 0.0f);
        CUDA_CHECK(cudaMemcpy(got_qkv.data(),  dYqkv,  got_qkv.size()*4,  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_part.data(), dYpart, got_part.size()*4, cudaMemcpyDeviceToHost));
        for (int sk = 0; sk < 6; ++sk)
            for (int i = 0; i < M * D; ++i) got_mlp[i] += got_part[(size_t)sk * M * D + i];

        check("W8A8 Linear 2560x2048 d_M_actual=4 (vs FP32)", rel_l2(got_qkv, ref_qkv), 0.05f);
        check("W8A8 DFlash2 MLP 6144x2048+SplitK=6 (vs FP32)", rel_l2(got_mlp, ref_mlp), 0.08f);

        cudaFree(dWqkv); cudaFree(dWg); cudaFree(dWu); cudaFree(dWd); cudaFree(dX);
        cudaFree(dYqkv); cudaFree(dYpart); cudaFree(dMact);
        cudaFree(Wqkv.ptr); cudaFree(Wgu.ptr); cudaFree(Wdn.ptr);
        free_mx(X); free_mx(I6k);
    }

    std::printf("\n=== MX W4A8/W8A8 SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
