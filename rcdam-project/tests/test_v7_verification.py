"""Verification tests for V7 engine, WindowConformal, and trajectory evaluator."""
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from rcdam.attenuation import generate_attenuation_db
from rcdam.config import preset_harsh
from rcdam.engine import EngineParams, _cp_lower_counts, cost_breakdown, decide, search
from rcdam.groundtruth import simulate_true_delivery
from rcdam.link import ModcodTable
from rcdam.optimizer import Action, FRAME_BITS, Message
from rcdam.trajectory_evaluator import p_deliver_profile_counts
from rcdam.variants import PolicyContext
from rcdam.window_conformal import WindowConformal

_SC = preset_harsh(duration_h=3.0)
_WC = None


def _wc() -> WindowConformal:
    global _WC
    if _WC is None:
        _WC = WindowConformal()
        for s in (201, 202, 203):
            sc = replace(_SC, seed=s, duration_h=4.0)
            _WC.fit_from_trace(generate_attenuation_db(sc), sc.dt_s, sc.feedback_delay_steps)
    return _WC


def _ctx(cur: float, eps: float = 0.01, size: float = 20e6, deadline: float = 2.0,
         slope: float = 0.0, prio: str = "normal") -> PolicyContext:
    msg = Message(size_bits=size, priority=prio, deadline_s=deadline, eps=eps, arrival_idx=1000)
    f = {"cur": np.array([cur]), "slope5": np.array([slope]), "slope30": np.array([0.0]), "max60": np.array([cur])}
    return PolicyContext(1000, 1000, cur, f, None, msg, _SC, ModcodTable(), None, None)


def test_trajectory_evaluator_matches_groundtruth_sustained_fade():
    """On a flat sustained fade, trajectory evaluator matches groundtruth simulator."""
    table = ModcodTable()
    sc = preset_harsh(duration_h=1.0)
    # Pick attenuation near waterfall of QPSK 3/4 (thr = 4.03 dB -> clear 18 - 4.03 = 13.97 dB)
    att_db = 14.3
    att = np.full(1000, att_db)
    msg = Message(size_bits=10e6, priority="normal", deadline_s=2.0, eps=0.01, arrival_idx=100)
    a = Action(modcod=6, power_db=0.0, parity_frac=0.15, defer_s=0.0, interleave_s=0.0, dup=1)

    n_mc = 1200
    k_eval, n_eval, _ = p_deliver_profile_counts(
        a, msg.size_bits, msg.deadline_s, table, sc.clear_sky_esn0_db,
        sc.symbol_rate_baud, sc.rtt_s, sc.one_way_delay_s,
        base_db=att_db, peak_db=att_db, burst_s=2.0, n_pos=4, n_mc=n_mc, seed=123,
    )
    p_eval = k_eval / n_eval

    ok_gt = 0
    for r in range(n_mc):
        res = simulate_true_delivery(a, 100, att, msg, table, sc, np.random.default_rng(10000 + r))
        ok_gt += int(res.delivered)
    p_gt = ok_gt / n_mc

    se = np.sqrt(max(p_eval * (1 - p_eval), 1e-4) / n_mc) + np.sqrt(max(p_gt * (1 - p_gt), 1e-4) / n_mc)
    assert abs(p_eval - p_gt) <= max(0.03, 3.5 * se), f"eval={p_eval:.4f} vs gt={p_gt:.4f}"


def test_trajectory_evaluator_conservative_on_delayed_fade_within_burst_s():
    """On a delayed fade of duration <= burst_s, worst-case trajectory bound is conservative."""
    table = ModcodTable()
    sc = preset_harsh(duration_h=1.0)
    base_db, peak_db, burst_s = 1.0, 14.4, 0.8
    att = np.full(1000, base_db)
    # Delayed fade starts at t0 + 0.6s for 0.8s
    t0 = 100
    fade_start = t0 + int(round(0.6 / sc.dt_s))
    fade_end = fade_start + int(round(burst_s / sc.dt_s))
    att[fade_start:fade_end] = peak_db

    msg = Message(size_bits=10e6, priority="normal", deadline_s=2.0, eps=0.01, arrival_idx=t0)
    a = Action(modcod=6, power_db=0.0, parity_frac=0.15, defer_s=0.0, interleave_s=1.2, dup=1)

    n_mc = 1000
    k_eval, n_eval, _ = p_deliver_profile_counts(
        a, msg.size_bits, msg.deadline_s, table, sc.clear_sky_esn0_db,
        sc.symbol_rate_baud, sc.rtt_s, sc.one_way_delay_s,
        base_db=base_db, peak_db=peak_db, burst_s=burst_s, n_pos=6, n_mc=n_mc, seed=456,
    )
    p_eval = k_eval / n_eval

    ok_gt = 0
    for r in range(n_mc):
        res = simulate_true_delivery(a, t0, att, msg, table, sc, np.random.default_rng(20000 + r))
        ok_gt += int(res.delivered)
    p_gt = ok_gt / n_mc

    assert p_eval <= p_gt + 0.04, f"Expected conservative eval={p_eval:.4f} <= gt={p_gt:.4f}"


def test_burst_duration_assumption_boundary():
    """Sustained fades longer than assumed burst_s exceed the finite-burst profile."""
    table = ModcodTable()
    sc = preset_harsh(duration_h=1.0)
    base_db, peak_db = 1.0, 20.0
    att = np.full(1000, peak_db)  # sustained full-window fade (2.0s)
    msg = Message(size_bits=10e6, priority="normal", deadline_s=2.0, eps=0.01, arrival_idx=100)
    a = Action(modcod=6, power_db=0.0, parity_frac=0.3, defer_s=0.0, interleave_s=1.5, dup=1)

    k_short, n_short, _ = p_deliver_profile_counts(
        a, msg.size_bits, msg.deadline_s, table, sc.clear_sky_esn0_db,
        sc.symbol_rate_baud, sc.rtt_s, sc.one_way_delay_s,
        base_db=base_db, peak_db=peak_db, burst_s=0.3, n_pos=4, n_mc=300, seed=7,
    )
    k_sustained, n_sustained, _ = p_deliver_profile_counts(
        a, msg.size_bits, msg.deadline_s, table, sc.clear_sky_esn0_db,
        sc.symbol_rate_baud, sc.rtt_s, sc.one_way_delay_s,
        base_db=base_db, peak_db=peak_db, burst_s=2.0, n_pos=4, n_mc=300, seed=7,
    )
    assert k_sustained / n_sustained == 0.0
    assert k_short / n_short > k_sustained / n_sustained


def test_window_conformal_strict_insufficient_samples_and_no_shorter_pooling():
    """WindowConformal returns +inf on insufficient samples, unsupported spans, and never pools shorter windows."""
    wc = WindowConformal(min_stratum=30)
    # Populate only short window bucket 0 (0.5s) with 5000 scores
    for _ in range(5000):
        wc.add(0.5, 1.5, span_s=0.5, offset_s=0.0, slope_db_per_s=0.0)

    # Short window (0.5s) works for alpha=0.05 (5000 >= 19)
    assert np.isfinite(wc.bound(0.5, 0.5, alpha=0.05))
    # Tiny alpha=1e-4 needs n >= 9999 -> must return +inf
    assert np.isinf(wc.bound(0.5, 0.5, alpha=1e-4))
    # Longer window (2.0s) must NOT pool from 0.5s bucket -> must return +inf
    assert np.isinf(wc.bound(0.5, 2.0, alpha=0.05))
    # Unsupported span > 16.0s -> must return +inf
    assert np.isinf(_wc().bound(0.5, 25.0, alpha=0.05))
    # Unknown slope (None) must pool across all trends rather than assuming flat trend_b=1
    wc_trend = WindowConformal(min_stratum=30)
    for _ in range(50):
        wc_trend.add(0.5, 1.0, span_s=2.0, offset_s=0.0, slope_db_per_s=0.0)   # flat: +0.5 dB
        wc_trend.add(0.5, 5.5, span_s=2.0, offset_s=0.0, slope_db_per_s=0.5)   # rising: +5.0 dB
    b_flat = wc_trend.bound(0.5, 2.0, alpha=0.05, slope_db_per_s=0.0)
    b_none = wc_trend.bound(0.5, 2.0, alpha=0.05, slope_db_per_s=None)
    assert b_none > b_flat + 3.0


def test_point_estimate_passes_but_confidence_bound_fails():
    """Engine must NOT accept a candidate when p_hat >= 1 - eps_d but CP lower bound < 1 - eps_d."""
    wc = WindowConformal(min_stratum=5)
    for _ in range(100):
        wc.add(1.0, 14.3, span_s=2.0, offset_s=0.0, slope_db_per_s=0.0)

    # Fix a single candidate where p_hat ~ 0.99 but CP lower bound at n=300 is < 0.995.
    sc = preset_harsh()
    table = ModcodTable()
    msg = Message(size_bits=10e6, priority="normal", deadline_s=2.0, eps=0.01, arrival_idx=100)
    f = {"cur": np.array([1.0]), "slope5": np.array([0.0]), "slope30": np.array([0.0]), "max60": np.array([1.0])}
    ctx = PolicyContext(100, 100, 1.0, f, None, msg, sc, table, None, None)

    p = EngineParams(
        burst_s=2.0, alpha_split=0.5, powers=(0.0,), parities=(0.0,),
        defers=(0.0,), interleaves=(0.0,), dups=(1,),
        n_confirm_min=300, n_confirm_max=300, exhaustive=True,
    )
    # Test across threshold attenuation where true p is slightly below 1.0
    # Even if p_hat == 1.0 at n=300, Bonferroni CP lower bound = 0.0125**(1/300) = 0.9855 < 0.995
    r = search(ctx, wc, 0.01, p)
    # Wait: at n=300, even k=300 gives p_lb_mc = 0.9855 < 0.995, so feasible MUST be False!
    assert r["feasible"] is False
    assert r["lb_meets_requirement"] is False


def test_critical_can_certify_with_bonferroni_and_distinct_priority_budgets():
    """Critical, normal, and best_effort use exact priority budgets and critical can certify."""
    wc = _wc()
    # At moderate attenuation where clear sky fails but power/parity rescues normal/best_effort,
    # critical (eps=0.001) requires larger n_mc and stricter protection than best_effort (eps=0.10).
    dec_c = decide(_ctx(5.5, eps=0.001, prio="critical"), wc)
    dec_n = decide(_ctx(5.5, eps=0.01, prio="normal"), wc)
    dec_b = decide(_ctx(5.5, eps=0.10, prio="best_effort"), wc)

    assert dec_c.decision_log["n_mc"] >= 8000
    assert dec_n.decision_log["n_mc"] < dec_c.decision_log["n_mc"]
    assert dec_c.decision_log["alpha_window"] == 0.0005
    assert dec_n.decision_log["alpha_window"] == 0.005
    assert dec_b.decision_log["alpha_window"] == 0.05
    # Verify exact integer MC count consistency
    for d in (dec_c, dec_n, dec_b):
        lg = d.decision_log
        if lg["n_mc"] > 0:
            assert abs(lg["predicted_p"] - lg["k_mc"] / lg["n_mc"]) < 1e-12


def test_duplication_affects_airtime_and_rescues_feasible_message():
    """dup=2 doubles airtime_ratio in cost_breakdown and is considered by search()."""
    sc = preset_harsh()
    table = ModcodTable()
    msg = Message(size_bits=5e6, priority="normal", deadline_s=2.0, eps=0.01, arrival_idx=100)
    a1 = Action(modcod=10, power_db=0.0, parity_frac=0.0, defer_s=0.0, interleave_s=0.0, dup=1)
    a2 = Action(modcod=10, power_db=0.0, parity_frac=0.0, defer_s=0.0, interleave_s=0.0, dup=2)
    p = EngineParams()
    c1 = cost_breakdown(a1, msg, sc, table, p)
    c2 = cost_breakdown(a2, msg, sc, table, p)
    assert abs(c2["airtime_ratio"] - 2.0 * c1["airtime_ratio"]) < 1e-9

    # Construct 1-round scenario (no time for ARQ round 2) where BLER=0.10 fails at dup=1,
    # while dup=2 lowers effective BLER to 0.01 and reaches >= 0.995.
    msg_dup = Message(size_bits=15 * FRAME_BITS, priority="normal", deadline_s=1.2, eps=0.01, arrival_idx=100)
    wc = WindowConformal(min_stratum=10)
    for _ in range(3000):
        wc.add(1.0, 20.65, span_s=2.0, offset_s=0.0, slope_db_per_s=0.0)
    ctx = PolicyContext(100, 100, 1.0, {"cur": np.array([1.0]), "slope5": np.array([0.0])}, None, msg_dup, sc, table, None, None)

    p_nodup = EngineParams(burst_s=1.2, powers=(0.0,), parities=(0.2,), defers=(0.0,), interleaves=(0.0,), dups=(1,))
    p_dup = EngineParams(burst_s=1.2, powers=(0.0,), parities=(0.2,), defers=(0.0,), interleaves=(0.0,), dups=(1, 2))
    r_nodup = search(ctx, wc, 0.01, p_nodup)
    r_dup = search(ctx, wc, 0.01, p_dup)
    assert r_nodup["feasible"] is False
    assert r_dup["feasible"] is True and r_dup["action"].dup == 2


def test_deferral_changes_prediction_window_and_r2_updates_log():
    """Deferral queries shifted window [t0+defer, t0+deadline-one_way] and R2 updates decision_log."""
    wc = WindowConformal(min_stratum=10)
    # At offset=0.0/0.5, severe attenuation jump (25 dB); at offset=1.0/1.5, attenuation recovered (5.5 dB)
    for _ in range(3000):
        wc.add(5.0, 25.0, span_s=2.0, offset_s=0.0, slope_db_per_s=-0.5)
        wc.add(5.0, 5.5, span_s=1.0, offset_s=1.0, slope_db_per_s=-0.5)
        wc.add(5.0, 25.0, span_s=2.0, offset_s=0.5, slope_db_per_s=-0.5)
        wc.add(5.0, 5.5, span_s=1.0, offset_s=1.5, slope_db_per_s=-0.5)

    # Bound at defer=0.0 vs defer=1.0 must differ dramatically
    b0 = wc.bound(5.0, 1.73, 0.005, offset_s=0.0, slope_db_per_s=-0.5)
    b1 = wc.bound(5.0, 0.73, 0.005, offset_s=1.0, slope_db_per_s=-0.5)
    assert b0 > 20.0 and b1 < 7.0

    # With burst_s=2.0, defer=0.0/0.5 cannot escape the 25 dB fade; R2 tries defer=1.0 and rescues it!
    dec = decide(_ctx(5.0, eps=0.01, size=5e6, deadline=2.0, slope=-0.5), wc,
                 params=EngineParams(burst_s=2.0, defers=(0.0, 0.5), interleaves=(0.0,)), rule="R2")
    assert dec.feasible is True and dec.reason == "ok_deferred"
    assert dec.action.defer_s == 1.0
    assert dec.decision_log["outcome"] == "deferred"
    assert dec.decision_log["meets_original_requirement"] is True
    assert abs(dec.decision_log["cost"] - dec.overhead) < 1e-9
    assert dec.decision_log["window_bound_db"] < 7.0


def test_infeasibility_classification_reaches_uncertainty_limited():
    """UNCERTAINTY_LIMITED is returned when median (alpha=0.5) is feasible but tail (alpha_w) is not."""
    wc = WindowConformal(min_stratum=10)
    # 90% of scores are +0.5 dB (median bound = 14.5 dB), 10% are +12 dB (tail bound = 26 dB)
    for i in range(2500):
        wmax = 26.0 if (i % 10 == 0) else 14.5
        wc.add(14.0, wmax, span_s=2.0, offset_s=0.0, slope_db_per_s=0.0)

    dec = decide(_ctx(14.0, eps=0.01, size=10e6, deadline=2.0), wc,
                 params=EngineParams(powers=(0.0,), parities=(0.3,), defers=(0.0,), interleaves=(0.0,), dups=(1,)),
                 rule="R1")
    assert dec.feasible is False
    assert dec.decision_log["infeasibility_class"] == "UNCERTAINTY_LIMITED"
    assert dec.decision_log["nominal_feasible"] is True


def test_infeasible_fallback_does_not_get_stuck_on_dup2():
    """When dup=2 forces a fragile high-rate MODCOD, R1 fallback must still consider dup=1 robust MODCOD."""
    wc = _wc()
    # At 12.5 dB, QPSK 3/4 (dup=1, thr=4.03) tolerates up to 15.97 dB (+2 dB boost),
    # whereas dup=2 forces 8PSK 5/6 (thr=9.35 -> max 10.65 dB) which completely fails.
    dec = decide(_ctx(12.5, eps=0.01, size=20e6, deadline=2.0, prio="normal"), wc, rule="R1")
    assert dec.feasible is False
    assert dec.action is not None
    assert dec.action.dup == 1
    assert dec.action.modcod <= 6  # QPSK 3/4 or lower
