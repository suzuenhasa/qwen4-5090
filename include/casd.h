#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

// GPU-resident 64-byte CASD parameter block consumed directly by dflash_selector_walk_kernel
// (zero mid-step host synchronization required!).
struct alignas(16) CASDDeviceParams {
    float   T_base_ms;      // Learned step intercept: T_propose + T_verify_dense (ms)
    float   c_group_ms;     // Learned GDDR7 marginal cost per active MoE expert group across 40 layers (ms)
    float   l2_hit_factor;  // Marginal MoE cost multiplier when candidate token is L2-warm (~0.30f)
    float   replay_pen_ms;  // Effective non-overlapped partial-rejection replay penalty (ms)
    float   gamma;          // Online Brier-calibrated confidence exponent: q_m = (cum_conf)^gamma
    float   ema_raw_groups; // Expected active MoE groups for 1 token across 40 layers (~320.0f)
    int32_t enabled;        // 1 = CASD Renewal-Reward horizon active on GPU; 0 = static min_conf
    int32_t allow_k0;       // 1 = permit k*=0 (M=1 verify) when even draft 1 lowers tok/ms
    float   disc[8];        // Positional MoE deduplication discount d(0..7)
};
static_assert(sizeof(CASDDeviceParams) == 64, "CASDDeviceParams must be 64 bytes");

// Pure-VRAM / L2-Cache & GDDR7 MoE-Fanout Cache-Aware Speculative Decoding Controller (CASD-5090)
//
// On a 32 GB RTX 5090, 100% of experts reside in GDDR7, while dense trunk + LMHead executes
// N=8 Tensor-Core tiles (flat cost across M=1..8). However, Routed MoE GDDR7 traffic scales
// ~6x from M=1 (320 expert groups = ~566 MB) to M=8 (~1,900 expert groups = ~3.4 GB), with
// recently-used tokens hitting the 96 MB L2 cache (~7 TB/s vs 1.6-1.8 TB/s GDDR7).
//
// By the Renewal-Reward Theorem, steady-state throughput E[committed] / E[step_ms] is maximized
// inside dflash_selector_walk_kernel on the GPU by continuing to draft position m iff:
//
//   q_m / dT_verify(m)  >=  E(m - 1) / T(m - 1),   where q_m = (prod_{i=1..m} p_i)^gamma
//
// Online 2x2 SPD Ridge RLS self-calibrates [T_base_ms, c_group_ms] from measured (step_ms, U_groups),
// and boundary-focused Brier-score SGD self-calibrates gamma in [1.05, 2.20] with zero manual tuning.
class CacheAwareSpecController5090 {
public:
    static constexpr int N_LAYERS        = 40;
    static constexpr int TOP_K           = 8;
    static constexpr int L2_TAG_SLOTS    = 1024; // 4 KB direct-mapped recent-token L2 tag table

    struct Telemetry {
        float T_base_ms  = 1.65f;
        float c_group_ms = 0.00095f;
        float gamma      = 1.28f;
        int   n_steps    = 0;
        int   sum_k      = 0;
        int   n_chains   = 0;
    };

    void configure(double exp_mb);
    void reset_session();
    void reset_counters();

    // Update recent-token 96 MB L2 residency tags with newly committed tokens.
    void record_committed_tokens(const int32_t* toks, int n);

    // Populate the 64-byte GPU parameter struct for the next step.
    void fill_device_params(CASDDeviceParams& out, bool enable_casd) const;

    const int32_t* recent_tag_table() const { return recent_tags_.data(); }

    // Decide whether launching a 2nd chained DFlash2 block (M = 9..15, NT=2 Tensor-Core tile)
    // increases expected steady-state tok/ms given Block 1's cumulative confidence.
    bool should_chain_block2(float block1_cum_conf, float min_conf_floor = 0.18f) const;

    // Self-calibrate Brier exponent gamma, positional deduplication discount, and 2x2 Ridge RLS
    // after each verified speculative step.
    void observe_step(int k_verified,
                      int n_accept,
                      float final_cum_conf,
                      int total_moe_groups,
                      double step_ms,
                      bool chained_block2 = false);

    Telemetry telemetry() const {
        Telemetry t;
        t.T_base_ms  = (float)theta_[0];
        t.c_group_ms = (float)theta_[1];
        t.gamma      = gamma_;
        t.n_steps    = n_steps_;
        t.sum_k      = sum_k_;
        t.n_chains   = n_chains_;
        return t;
    }

private:
    bool   configured_ = false;
    double exp_mb_     = 1.73; // MB per expert (Gate+Up+Down)

    // RLS state: step_ms - chain_adj ~= theta_[0] + theta_[1] * total_moe_groups
    double theta0_[2]  = {1.65, 0.00095};
    double theta_[2]   = {1.65, 0.00095};
    double lambda0_[2] = {16.0, 2.0e6};
    double A_[2][2]    = {};
    double b_[2]       = {};

    float  tile2_chain_ms_ = 0.85f; // Extra propose + NT=2 trunk cost for Block-2 chaining
    float  gamma_          = 1.28f;
    float  ema_disc_[8]    = {1.00f, 0.72f, 0.63f, 0.57f, 0.53f, 0.50f, 0.47f, 0.45f};

    std::array<int32_t, L2_TAG_SLOTS> recent_tags_{};

    int n_steps_  = 0;
    int sum_k_    = 0;
    int n_chains_ = 0;

    void init_rls_from_prior();
    void solve_2x2_clamped();
};
