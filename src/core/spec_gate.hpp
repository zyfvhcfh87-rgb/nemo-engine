// MTP draft gate of the adaptive speculative session (--spec auto), perf-verify-gate round.
//
// Pure scheduling state, no model access: AutoSession feeds it step outcomes (and, with live
// calibration, step wall times) and asks it whether to draft with MTP. It never touches
// logits or acceptance math: greedy output is identical to plain decode whatever it decides,
// and a sampled transcript changes only through which steps draft (every drafted step is
// exact speculative sampling).
//
// Gain: tokens emitted per MTP step / that step's cost in plain-step units. Its EMA (alpha
// kGainAlpha, prior kGainPrior at every (re-)probe) closes the gate below `close` after
// kMinObs observations; a closed gate re-probes after a cooldown (x2 after a repeated failure;
// backoff_max raises that cap: x2, x4, ... after consecutive failures). With the defaults (calibrate off, cost 1.58 / 2.1, close 0.88 / 0.97) the
// arithmetic is bitwise the pre-round AutoSession gate (model.hpp kMtpCost*, kMtpGain*).
//
// Live calibration (calibrate = true; default off): the static costs were measured on a quiet
// box at short context (REPORT-spec-chat.md); same-box live verify steps measured 1.6-2.1x a
// plain step and more under memory pressure / long context (REPORT-spec-polish.md). With
// calibration the gate keeps
//   plain_us   EMA of plain-step wall time (pure plain steps only; per-sample clamp to
//              [0.5, 2] x the EMA so a stall cannot drag the baseline),
//   ratio[d]   EMA of drafted-step wall time / plain_us for d = 1, 2 drafts, initialized to
//              cost_d1 / cost_d2, each sample clamped to [cost_min, min(cost_max, 2 x EMA)],
// and uses ratio[d] as the cost once plain_us has calib_min_plain samples. Depth 2 with fewer
// than calib_min_drafted samples uses max(ratio[2], ratio[1] * cost_d2 / cost_d1) (scaled
// from the d1 measurement: conservative). When MTP stays open the gate asks for one plain
// reference step every calib_plain_every steps (every calib_plain_every / 4 until the
// baseline exists) so plain_us tracks the growing context. Calibrated schedules depend on wall
// time, so a sampled transcript for a fixed seed may differ run to run (still an exact sample
// of the target); greedy stays bitwise plain.
#pragma once

#include <algorithm>
#include <cstdint>

namespace nemo {

struct SpecGateConfig {
    double cost_d1 = 1.58, cost_d2 = 2.1;   // MTP step cost, plain-step units (static, or calibration prior)
    double close = 0.88;                    // close the gate below this gain EMA (after kMinObs)
    double close_flat = 0.97;               // ... after a structurally flat (prose) prompt
    bool calibrate = false;                 // live cost calibration from step wall times
    double cost_min = 1.2, cost_max = 4.0;  // clamp of a calibrated cost
    double calib_alpha = 0.1;               // EMA weight of one timing sample
    int calib_min_plain = 3;                // plain samples before calibrated costs are used
    int calib_min_drafted = 4;              // depth-2 samples before its own ratio is trusted alone
    int calib_plain_every = 64;             // one plain reference step per this many steps (0 = never)
    // Cooldown multiplier cap after consecutive failed probes: the k-th consecutive failure waits
    // min(backoff_max, 2^k) cooldowns (2 = the pre-round x1 then x2 forever).
    int backoff_max = 2;

    bool valid() const {
        return cost_d1 > 0.0 && cost_d2 > 0.0 && close > 0.0 && close_flat > 0.0 && cost_min > 0.0 &&
               cost_max >= cost_min && calib_alpha > 0.0 && calib_alpha <= 1.0 && calib_min_plain >= 1 &&
               calib_min_drafted >= 0 && calib_plain_every >= 0 && backoff_max >= 1 && backoff_max <= 64;
    }
};

class MtpGate {
public:
    static constexpr double kGainAlpha = 0.15;   // EMA weight of the per-step gain
    static constexpr double kGainPrior = 1.15;   // gain EMA at a (re-)probe
    static constexpr double kAccPrior = 0.62;    // d1 acceptance EMA at a (re-)probe
    static constexpr int kMinObs = 4;

    MtpGate() = default;
    // enabled = the model has an MTP head (else the gate never opens).
    MtpGate(const SpecGateConfig& c, bool enabled, int cooldown_steps)
        : c_(c), enabled_(enabled), active_(enabled), cooldown_(std::max(1, cooldown_steps)), close_(c.close),
          ratio_{c.cost_d1, c.cost_d2} {}

    // Prompt analysis: a structurally flat prompt defers the first probe by one cooldown and
    // closes near break-even (close_flat).
    void set_flat_prompt() {
        if (!enabled_) return;
        active_ = false;
        cd_until_ = cooldown_;
        close_ = c_.close_flat;
        deferred_ = true;
    }
    // Start of step `step` (1-based, monotonic): re-probe when the cooldown has expired.
    // Returns true on a probe.
    bool begin_step(int step) {
        if (active_ || !enabled_ || step < cd_until_) return false;
        active_ = true;
        acc_ema_ = kAccPrior;
        gain_ema_ = kGainPrior;
        obs_ = 0;
        ++probes_;
        return true;
    }
    // Close for a cooldown (low-confidence probe skip, or the gain EMA fell under close).
    void disable(int step) {
        active_ = false;
        const int mult = std::min(c_.backoff_max, 1 << std::min(fail_streak_, 6));
        ++fail_streak_;
        cd_until_ = step + cooldown_ * mult;
        ++cooldowns_;
    }
    // Outcome of an MTP-drafted step (call after on_mtp_us for the same step, if calibrating).
    void update(int step, int n_drafted, int n_accepted, int n_tokens) {
        const double k = n_drafted ? (n_accepted > 0 ? 1.0 : 0.0) : 0.0;   // d1 accepted
        acc_ema_ = 0.65 * acc_ema_ + 0.35 * k;
        gain_ema_ = (1.0 - kGainAlpha) * gain_ema_ + kGainAlpha * double(n_tokens) / cost(n_drafted);
        ++obs_;
        if (obs_ >= kMinObs && gain_ema_ < close_) disable(step);
        else if (obs_ >= 16 && gain_ema_ >= 1.0) fail_streak_ = 0;
    }

    // ---- live calibration -----------------------------------------------------------------
    // Wall time of a pure plain step (no draft attempted) at step `step`.
    void on_plain_us(int step, double us) {
        last_plain_step_ = step;
        if (!c_.calibrate || !(us > 0.0)) return;
        if (plain_n_ == 0) {
            plain_us_ = us;
        } else {
            const double x = std::min(std::max(us, 0.5 * plain_us_), 2.0 * plain_us_);
            plain_us_ = (1.0 - c_.calib_alpha) * plain_us_ + c_.calib_alpha * x;
        }
        ++plain_n_;
    }
    // Wall time of an MTP-drafted step with n_drafted (1 or 2) drafts.
    void on_mtp_us(int n_drafted, double us) {
        if (!c_.calibrate || !(us > 0.0) || !baseline() || n_drafted < 1) return;
        const int d = n_drafted >= 2 ? 1 : 0;
        const double hi = std::max(c_.cost_min, std::min(c_.cost_max, 2.0 * ratio_[d]));
        const double x = std::min(std::max(us / plain_us_, c_.cost_min), hi);
        ratio_[d] = (1.0 - c_.calib_alpha) * ratio_[d] + c_.calib_alpha * x;
        ++drafted_n_[d];
    }
    // Should step `step` be a plain reference step instead of an MTP draft (calibration only)?
    bool want_plain_reference(int step) const {
        if (!c_.calibrate || c_.calib_plain_every <= 0 || !enabled_) return false;
        const int every = baseline() ? c_.calib_plain_every : std::max(1, c_.calib_plain_every / 4);
        return step - last_plain_step_ >= every;
    }
    // Step cost in plain-step units for n_drafted drafts (n_drafted >= 2: the depth-2 cost).
    double cost(int n_drafted) const {
        const bool d2 = n_drafted >= 2;
        if (!c_.calibrate || !baseline()) return d2 ? c_.cost_d2 : c_.cost_d1;
        double v = ratio_[d2 ? 1 : 0];
        if (d2 && drafted_n_[1] < uint64_t(c_.calib_min_drafted))
            v = std::max(v, ratio_[0] * (c_.cost_d2 / c_.cost_d1));
        return std::min(std::max(v, c_.cost_min), c_.cost_max);
    }

    bool active() const { return active_; }
    bool enabled() const { return enabled_; }
    bool deferred_start() const { return deferred_; }
    int obs() const { return obs_; }
    double acc_ema() const { return acc_ema_; }
    double gain_ema() const { return gain_ema_; }
    double close() const { return close_; }
    bool baseline() const { return plain_n_ >= uint64_t(c_.calib_min_plain); }
    double plain_us() const { return plain_us_; }
    uint64_t plain_samples() const { return plain_n_; }
    uint64_t drafted_samples(int depth) const { return drafted_n_[depth >= 2 ? 1 : 0]; }
    uint64_t probes() const { return probes_; }
    uint64_t cooldowns() const { return cooldowns_; }
    const SpecGateConfig& config() const { return c_; }

private:
    SpecGateConfig c_;
    bool enabled_ = false, active_ = false, deferred_ = false;
    int cooldown_ = 32, cd_until_ = 0, obs_ = 0, fail_streak_ = 0;
    double acc_ema_ = kAccPrior, gain_ema_ = kGainPrior, close_ = 0.88;
    uint64_t probes_ = 0, cooldowns_ = 0;
    // calibration
    double plain_us_ = 0.0;
    double ratio_[2] = {1.58, 2.1};
    uint64_t plain_n_ = 0, drafted_n_[2] = {0, 0};
    int last_plain_step_ = 0;
};

}  // namespace nemo
