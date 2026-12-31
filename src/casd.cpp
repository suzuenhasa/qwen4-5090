#include "casd.h"
#include <algorithm>
#include <cmath>
#include <cstring>

void CacheAwareSpecController5090::configure(double exp_mb) {
    exp_mb = std::clamp(exp_mb, 0.40, 4.00);
    if (configured_ && std::fabs(exp_mb_ - exp_mb) < 1e-3) {
        return;
    }
    configured_ = true;
    exp_mb_     = exp_mb;

    // RTX 5090 physical prior (~1.65 TB/s effective GDDR7 bandwidth):
    //   - Flat dense trunk + LMHead + DFlash2 propose: ~1.55 - 1.75 ms
    //   - Marginal cold routed expert group: exp_mb / (1650 MB/ms) ~= 0.00060 * exp_mb ms
    theta0_[0] = 1.60;
    theta0_[1] = 0.00062 * exp_mb_;
    lambda0_[0] = 16.0;
    lambda0_[1] = 2.5e6;
    tile2_chain_ms_ = (float)(0.55 + 0.18 * exp_mb_);

    recent_tags_.fill(-1);
    init_rls_from_prior();
}

void CacheAwareSpecController5090::init_rls_from_prior() {
    std::memset(A_, 0, sizeof(A_));
    std::memset(b_, 0, sizeof(b_));
    for (int i = 0; i < 2; ++i) {
        theta_[i] = theta0_[i];
        A_[i][i]  = lambda0_[i];
        b_[i]     = lambda0_[i] * theta0_[i];
    }
}

void CacheAwareSpecController5090::reset_session() {
    const float init_d[8] = {1.00f, 0.72f, 0.63f, 0.57f, 0.53f, 0.50f, 0.47f, 0.45f};
    std::memcpy(ema_disc_, init_d, sizeof(ema_disc_));
    gamma_ = 1.28f;
    recent_tags_.fill(-1);
    reset_counters();
    if (configured_) init_rls_from_prior();
}

void CacheAwareSpecController5090::reset_counters() {
    n_steps_  = 0;
    sum_k_    = 0;
    n_chains_ = 0;
}

void CacheAwareSpecController5090::record_committed_tokens(const int32_t* toks, int n) {
    for (int i = 0; i < n; ++i) {
        int32_t t = toks[i];
        if (t >= 0) {
            recent_tags_[(uint32_t)t & (L2_TAG_SLOTS - 1)] = t;
        }
    }
}

void CacheAwareSpecController5090::fill_device_params(CASDDeviceParams& out, bool enable_casd) const {
    out.T_base_ms      = (float)theta_[0];
    out.c_group_ms     = (float)theta_[1];
    out.l2_hit_factor  = 0.32f;
    out.replay_pen_ms  = 0.04f; // Replay is overlapped on stream_aux2_ with next DFlash2 propose
    out.gamma          = gamma_;
    out.ema_raw_groups = (float)(N_LAYERS * TOP_K); // 320.0f
    out.enabled        = enable_casd ? 1 : 0;
    out.allow_k0       = 0; // Draft 1 already proposed; always verify at least 1 high-value draft
    for (int i = 0; i < 8; ++i) out.disc[i] = ema_disc_[i];
}

bool CacheAwareSpecController5090::should_chain_block2(float block1_cum_conf, float min_conf_floor) const {
    if (block1_cum_conf < min_conf_floor) return false;
    // Compare expected tok/ms of stopping at K=7 vs chaining Block 2 (~3.8 extra expected tokens
    // conditioned on Block 1 all-7 acceptance q7 = block1_cum_conf^gamma):
    double q7 = std::pow((double)std::clamp(block1_cum_conf, 1e-4f, 1.0f), (double)gamma_);
    double p_step = std::pow((double)std::clamp(block1_cum_conf, 1e-4f, 1.0f), 1.0 / 7.0);
    // Expected tokens in Block 1 (1 + 7 * avg_q1)
    double e1 = 1.0;
    double c = 1.0;
    double u1 = 320.0;
    for (int m = 1; m <= 7; ++m) {
        c *= p_step;
        e1 += std::pow(c, (double)gamma_);
        u1 += 320.0 * (double)ema_disc_[m];
    }
    double t1 = theta_[0] + theta_[1] * u1;

    // Expected additional tokens & MoE groups from Block 2 (positions 8..14):
    double e2_add = 0.0;
    double u2_add = 0.0;
    for (int m = 1; m <= 7; ++m) {
        c *= p_step;
        e2_add += std::pow(c, (double)gamma_);
        u2_add += 320.0 * 0.42;
    }
    double t2 = t1 + (double)tile2_chain_ms_ + theta_[1] * u2_add;
    (void)q7;
    return ((e1 + e2_add) / std::max(0.5, t2)) > (e1 / std::max(0.5, t1));
}

void CacheAwareSpecController5090::solve_2x2_clamped() {
    double det = A_[0][0] * A_[1][1] - A_[0][1] * A_[1][0];
    if (det <= 1e-9) return;
    double x0 = ( A_[1][1] * b_[0] - A_[0][1] * b_[1]) / det;
    double x1 = (-A_[1][0] * b_[0] + A_[0][0] * b_[1]) / det;
    theta_[0] = std::clamp(x0, 0.80, 5.50);
    theta_[1] = std::clamp(x1, 0.00018, 0.00400);
}

void CacheAwareSpecController5090::observe_step(int k_verified,
                                                int n_accept,
                                                float final_cum_conf,
                                                int total_moe_groups,
                                                double step_ms,
                                                bool chained_block2) {
    n_steps_++;
    sum_k_ += k_verified;
    if (chained_block2) n_chains_++;

    // 1. Update positional MoE deduplication discount from observed total_moe_groups
    if (k_verified >= 1 && k_verified <= 7 && total_moe_groups >= 320) {
        // total_moe_groups ~= 320 * (1 + sum_{m=1..k} disc[m])
        float obs_avg_disc = std::clamp(((float)total_moe_groups / 320.0f - 1.0f) / (float)k_verified, 0.20f, 0.95f);
        float pred_sum = 0.0f;
        for (int m = 1; m <= k_verified; ++m) pred_sum += ema_disc_[m];
        float pred_avg = pred_sum / (float)k_verified;
        if (pred_avg > 1e-3f) {
            float scale = std::clamp(obs_avg_disc / pred_avg, 0.85f, 1.15f);
            for (int m = 1; m <= k_verified; ++m) {
                ema_disc_[m] = std::clamp(0.95f * ema_disc_[m] + 0.05f * (ema_disc_[m] * scale), 0.20f, 0.95f);
            }
        }
    }

    // 2. Online Brier-score SGD for gamma on boundary cumulative confidence [0.12, 0.88]
    if (k_verified >= 1 && final_cum_conf >= 0.12f && final_cum_conf <= 0.88f) {
        double cc   = (double)final_cum_conf;
        double q    = std::pow(cc, (double)gamma_);
        double all_ok = (n_accept >= k_verified) ? 1.0 : 0.0;
        double grad = (q - all_ok) * q * std::log(cc);
        gamma_ = std::clamp(gamma_ - (float)(0.035 * grad), 1.05f, 2.20f);
    }

    // 3. Exponentially-weighted 2x2 Ridge RLS for [T_base_ms, c_group_ms]
    if (step_ms <= 0.4 || step_ms > 50.0 || total_moe_groups < 256) return;
    double y_adj = step_ms - (chained_block2 ? (double)tile2_chain_ms_ : 0.0);
    double x[2]  = {1.0, (double)total_moe_groups};
    double pred  = x[0] * theta_[0] + x[1] * theta_[1];
    if (y_adj > 3.0 * std::max(2.0, pred)) y_adj = 3.0 * std::max(2.0, pred);

    const double lam = 0.96;
    const double oml = 1.0 - lam;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) A_[i][j] = lam * A_[i][j] + x[i] * x[j];
        A_[i][i] += oml * lambda0_[i];
        b_[i] = lam * b_[i] + x[i] * y_adj + oml * lambda0_[i] * theta0_[i];
    }
    solve_2x2_clamped();
}
