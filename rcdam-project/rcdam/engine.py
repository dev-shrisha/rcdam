"""RC-DAM engine v7: window-conformal risk + trajectory evaluation + joint search.

    minimise   Cost(a) = airtime_ratio(a) + w_E * energy_extra(a) + w_D * prio_mult * defer/deadline
    subject to P(deliver by deadline | a) >= 1 - eps      (risk split: eps = alpha_w + eps_d)
               T_delivery <= D

Risk accounting (union bound):
    alpha_w = alpha_split * eps   -> conformal bound on the WINDOW-MAX attenuation (window starts
                                     after feedback delay + deferral, length = deadline-aware)
    eps_d   = (1-alpha_split)*eps -> miss budget of the action on the worst-case burst profile
All levers (MODCOD, power, parity, interleave, duplication, deferral) are searched JOINTLY; the
cost-ordered search returns the minimum-cost feasible combination in the grid after an independent
second confirmation pass with fresh Monte Carlo seeds and Bonferroni Clopper-Pearson bounds.
Reported per decision: predicted_p (MC point estimate), p_lb_mc (Bonferroni CP lower bound),
lower_bound (max(0, p_lb_mc - alpha_w)), plus infeasibility diagnosis and explicit rule outcome.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import hashlib
import itertools
import numpy as np
from scipy.stats import beta as _beta

from .optimizer import Action, Decision, FRAME_BITS
from .trajectory_evaluator import p_deliver_profile_counts
from .window_conformal import WindowConformal, OFFSETS_S
from .infeasibility import diagnose, action_to_dict


@dataclass
class EngineParams:
    burst_s: float = 1.0
    alpha_split: float = 0.5
    powers: Tuple[float, ...] = (0.0, 1.0, 2.0)
    parities: Tuple[float, ...] = (0.0, 0.05, 0.15, 0.3)
    defers: Tuple[float, ...] = (0.0, 0.5)               # must be a subset of OFFSETS_S
    interleaves: Tuple[float, ...] = (0.0, 1.0)
    dups: Tuple[int, ...] = (1, 2)
    w_energy: float = 0.25
    w_delay: float = 0.05
    prio_delay_mult: Dict[str, float] = field(default_factory=lambda: {
        "critical": 2.0, "normal": 1.0, "best_effort": 0.5})
    n_screen: int = 200
    n_confirm_min: int = 300
    n_confirm_max: int = 20000
    n_pos: int = 4
    relax_factor: float = 2.0
    max_eps_relaxed: float = 0.25
    hardware_power_cap_db: float = 6.0
    cp_conf: float = 0.95
    screen_conf: float = 0.9999
    exhaustive: bool = False                  # reference mode: skip pre-screen, evaluate all at n_conf
    classify_infeasible: bool = True          # separate uncertainty-limited from physically infeasible
    by_priority: Dict[str, Dict[str, float]] = field(default_factory=dict)   # per-class burst_s / alpha_split


def effective_params(p: EngineParams, priority: str) -> EngineParams:
    """Apply per-priority (LTT-certified) burst_s / alpha_split overrides, if configured."""
    from dataclasses import replace as _rep
    ov = p.by_priority.get(str(priority)) if p.by_priority else None
    if not ov:
        return p
    return _rep(p, burst_s=float(ov.get("burst_s", p.burst_s)), alpha_split=float(ov.get("alpha_split", p.alpha_split)))


def load_priority_params(path: str, base: Optional[EngineParams] = None) -> EngineParams:
    """Load outputs/v7_chosen_lambda.json (written by run_v7_full.py --stage sweep)."""
    import json
    from dataclasses import replace as _rep
    with open(path) as f:
        raw = json.load(f)
    return _rep(base or EngineParams(), by_priority={k: dict(burst_s=v["burst_s"], alpha_split=v["alpha_split"])
                                                    for k, v in raw.items()})


def cost_breakdown(a: Action, msg, sc, table, p: EngineParams) -> Dict[str, float]:
    K = int(np.ceil(msg.size_bits / FRAME_BITS))
    fs = FRAME_BITS / (sc.symbol_rate_baud * table.eff[a.modcod])
    frames = int(np.ceil(K * (1.0 + a.parity_frac))) * max(1, int(a.dup))
    ref = msg.size_bits / (sc.symbol_rate_baud * table.eff.max())
    airtime_ratio = frames * fs / ref
    energy_extra = (10 ** (a.power_db / 10.0) - 1.0) * airtime_ratio
    mult = p.prio_delay_mult.get(str(msg.priority), 1.0)
    delay_pen = mult * a.defer_s / max(msg.deadline_s, 1e-9)
    total = airtime_ratio + p.w_energy * energy_extra + p.w_delay * delay_pen
    return dict(airtime_ratio=airtime_ratio, energy_extra=energy_extra, delay_penalty=delay_pen, total=total)


def _cp_lower_counts(k: int, n: int, conf: float) -> float:
    """One-sided Clopper-Pearson lower confidence bound from exact integer counts."""
    if n <= 0 or k <= 0:
        return 0.0
    k = min(int(k), int(n))
    return float(_beta.ppf(1.0 - conf, k, n - k + 1))


def _cp_upper_counts(k: int, n: int, conf: float) -> float:
    """One-sided Clopper-Pearson upper confidence bound from exact integer counts."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    k = max(0, int(k))
    return float(_beta.ppf(conf, k + 1, n - k))


def _cp_lower(p_hat: float, n: int, conf: float) -> float:
    """Backward-compatible wrapper computing CP lower bound from probability estimate."""
    if n <= 0:
        return 0.0
    k = int(np.clip(round(p_hat * n), 0, n))
    return _cp_lower_counts(k, n, conf)


def _derive_seed(*parts: Any) -> int:
    material = "|".join(str(x) for x in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:4], "big")


def _eval_mc(a: Action, msg, sc, table, p: EngineParams, cur_att_db: float, pk: float,
             n_mc: int, seed: int) -> Tuple[int, int, int]:
    """Evaluate exact integer worst-case MC counts with deterministic clean/outage shortcuts."""
    K = int(np.ceil(msg.size_bits / FRAME_BITS))
    frames = int(np.ceil(K * (1.0 + a.parity_frac))) * max(1, int(a.dup))
    fs = FRAME_BITS / (sc.symbol_rate_baud * table.eff[a.modcod])
    span = max(frames * fs, float(a.interleave_s))
    if a.defer_s + span + sc.one_way_delay_s > msg.deadline_s:
        return 0, int(n_mc), 1

    p_clear = float(table.bler([a.modcod], [sc.clear_sky_esn0_db + a.power_db - cur_att_db], use_curves=True)[0])
    p_burst = float(table.bler([a.modcod], [sc.clear_sky_esn0_db + a.power_db - pk], use_curves=True)[0])
    if p_clear <= 1e-12 and p_burst <= 1e-12:
        return int(n_mc), int(n_mc), 1
    if p_clear > 0.99999 and p_burst > 0.99999:
        return 0, int(n_mc), 1

    return p_deliver_profile_counts(
        a, msg_bits=msg.size_bits, deadline_s=msg.deadline_s, table=table,
        clear_esn0_db=sc.clear_sky_esn0_db, symbol_rate=sc.symbol_rate_baud,
        rtt_s=sc.rtt_s, one_way_s=sc.one_way_delay_s,
        base_db=cur_att_db, peak_db=pk, burst_s=p.burst_s,
        n_pos=p.n_pos, n_mc=n_mc, seed=seed, burst_lo_s=a.defer_s,
    )


def search(ctx, wc: WindowConformal, eps: float, p: EngineParams,
           defers: Optional[Tuple[float, ...]] = None,
           alpha_w_override: Optional[float] = None,
           nominal_mode: bool = False) -> Dict[str, Any]:
    msg, sc, table = ctx.msg, ctx.sc, ctx.table
    slope = float(ctx.features["slope5"][0]) if ctx.features and "slope5" in ctx.features else None

    if nominal_mode:
        alpha_w_bound = 0.5 if alpha_w_override is None else float(alpha_w_override)
        alpha_w = 0.0
        eps_d = max(1e-9, float(eps))
    else:
        alpha_w = float(alpha_w_override) if alpha_w_override is not None else p.alpha_split * eps
        alpha_w_bound = alpha_w
        eps_d = max(1e-9, (1.0 - p.alpha_split) * eps) if alpha_w_override is None else max(1e-9, eps - alpha_w)

    adj_tail = (1.0 - p.cp_conf) / max(1, p.n_pos)
    n_req = int(np.ceil(np.log(adj_tail) / np.log1p(-eps_d))) if eps_d < 1.0 else p.n_confirm_min
    n_conf = int(np.clip(max(n_req, p.n_confirm_min), p.n_confirm_min, p.n_confirm_max))

    K = int(np.ceil(msg.size_bits / FRAME_BITS))
    defers = tuple(d for d in (defers if defers is not None else p.defers) if
                   (wc.supports_offsets or d == 0.0) and any(abs(d - o) < 1e-9 for o in OFFSETS_S))
    if not defers:
        defers = (0.0,)

    cands = []
    for m in range(len(table.eff)):
        fs = FRAME_BITS / (sc.symbol_rate_baud * table.eff[m])
        for pw, pr, df, il, dp in itertools.product(p.powers, p.parities, defers, p.interleaves, p.dups):
            frames = int(np.ceil(K * (1 + pr))) * dp
            if max(frames * fs, il) + df + sc.one_way_delay_s > msg.deadline_s:
                continue
            a = Action(m, pw, pr, df, interleave_s=il, dup=dp)
            cands.append((cost_breakdown(a, msg, sc, table, p)["total"], a))
    cands.sort(key=lambda x: x[0])

    peak_cache: Dict[float, float] = {}
    def peak_for(df: float) -> float:
        if df not in peak_cache:
            L = max(0.1, msg.deadline_s - sc.one_way_delay_s - df)
            peak_cache[df] = wc.bound(ctx.cur_att_db, L, alpha_w_bound, df, slope)
        return peak_cache[df]

    best = None            # (k_sel/n_sel, -cost, action, k_sel, n_sel, n_pos_eff, peak)
    n_eval = 0
    base_seed = (int(msg.arrival_idx) * 1315423911) % 2**31
    target_mc = 1.0 - eps_d

    for idx, (cost, a) in enumerate(cands):
        pk = peak_for(a.defer_s)
        if not np.isfinite(pk):
            continue

        n_eval += 1
        if not p.exhaustive:
            ks, ns, _ = _eval_mc(
                a, msg, sc, table, p, ctx.cur_att_db, pk,
                n_mc=p.n_screen, seed=_derive_seed(base_seed, "screen", idx),
            )
            if _cp_upper_counts(ks, ns, p.screen_conf) < target_mc:
                continue

        k_sel, n_sel, n_pos_sel = _eval_mc(
            a, msg, sc, table, p, ctx.cur_att_db, pk,
            n_mc=n_conf, seed=_derive_seed(base_seed, "select", idx),
        )
        p_sel = float(k_sel) / float(n_sel)
        if p_sel > 0.0 and (best is None or (p_sel, -cost) > (best[0], best[1])):
            best = (p_sel, -cost, a, k_sel, n_sel, n_pos_sel, pk)

        adj_conf_sel = 1.0 - (1.0 - p.cp_conf) / max(1, n_pos_sel)
        sel_lb = _cp_lower_counts(k_sel, n_sel, adj_conf_sel)
        if sel_lb < target_mc:
            continue

        # Independent second confirmation pass with fresh non-overlapping MC seed.
        n_eval += 1
        k_conf, n_conf_actual, n_pos_conf = _eval_mc(
            a, msg, sc, table, p, ctx.cur_att_db, pk,
            n_mc=n_conf, seed=_derive_seed(base_seed, "confirm", idx, a),
        )
        res = _pack(
            False, a, k_conf, n_conf_actual, n_pos_conf, pk,
            alpha_w, eps_d, eps, cost, len(cands), n_eval, p, msg, sc, table,
            nominal_mode=nominal_mode,
        )
        if res["lb_meets_requirement"]:
            res["feasible"] = True
            return res

    # Best-effort fallback: most robust MODCOD that fits per dup, with maximum resources.
    # If all candidates have p_hat == 0 under the tail peak_db, rank by delivery probability at
    # cur_att_db (then lowest MODCOD threshold, then lowest cost) so R1 sends a robust action
    # instead of tying on 0.0 and falling back to a fragile high-rate MODCOD.
    best_fb = None  # ((p_r, p_cur, -thr, -c_r), a_r, k_r, n_r, n_pos_r, pk_r, c_r)
    for dp in sorted(set(p.dups), reverse=True):
        fit = [m for m in range(len(table.eff))
               if K * dp * FRAME_BITS / (sc.symbol_rate_baud * table.eff[m]) + sc.one_way_delay_s <= msg.deadline_s]
        if not fit:
            continue
        m_r = min(fit, key=lambda m: table.thr[m])
        fs_r = FRAME_BITS / (sc.symbol_rate_baud * table.eff[m_r])
        pr_r = max([x for x in p.parities
                    if int(np.ceil(K * (1 + x))) * dp * fs_r + sc.one_way_delay_s <= msg.deadline_s],
                   default=0.0)
        il_r = max([x for x in p.interleaves
                    if max(int(np.ceil(K * (1 + pr_r))) * dp * fs_r, x) + sc.one_way_delay_s <= msg.deadline_s],
                   default=0.0)
        a_r = Action(m_r, max(p.powers), pr_r, 0.0, interleave_s=il_r, dup=dp)
        pk_r = peak_for(0.0)
        c_r = cost_breakdown(a_r, msg, sc, table, p)["total"]
        k_cur, n_cur, _ = _eval_mc(
            a_r, msg, sc, table, p, ctx.cur_att_db, ctx.cur_att_db,
            n_mc=min(200, n_conf), seed=_derive_seed(base_seed, "fallback_cur", dp),
        )
        p_cur = float(k_cur) / float(n_cur)
        if np.isfinite(pk_r):
            k_r, n_r, n_pos_r = _eval_mc(
                a_r, msg, sc, table, p, ctx.cur_att_db, pk_r,
                n_mc=n_conf, seed=_derive_seed(base_seed, "fallback", dp),
            )
            p_r = float(k_r) / float(n_r)
        else:
            k_r, n_r, n_pos_r = 0, n_conf, 1
            p_r = 0.0
        rank = (p_r, p_cur, -float(table.thr[m_r]), -c_r)
        if best_fb is None or rank > best_fb[0]:
            best_fb = (rank, a_r, k_r, n_r, n_pos_r, pk_r, c_r)

    if best_fb is not None:
        _, a_r, k_r, n_r, n_pos_r, pk_r, c_r = best_fb
        p_r = float(k_r) / float(n_r)
        if best is None or p_r > best[0]:
            best = (p_r, -c_r, a_r, k_r, n_r, n_pos_r, pk_r)

    if best is None:
        return dict(feasible=False, action=None, p_hat=0.0, k_mc=0, p_lb_mc=0.0, lower_bound=0.0,
                    n_mc=0, n_pos_eff=1, peak_db=peak_for(0.0), alpha_w=alpha_w, eps_d=eps_d, eps=eps,
                    cost=float("inf"), cost_breakdown=None, n_cand=len(cands), n_eval=n_eval,
                    lb_meets_requirement=False)

    _, negc, a, k_best, n_best, n_pos_best, pk = best
    return _pack(False, a, k_best, n_best, n_pos_best, pk, alpha_w, eps_d, eps, -negc,
                 len(cands), n_eval, p, msg, sc, table, nominal_mode=nominal_mode)


def _pack(feasible, a, k_mc: int, n_mc: int, n_pos_eff: int, peak: float,
          alpha_w: float, eps_d: float, eps: float, cost: float,
          n_cand: int, n_eval: int, p: EngineParams, msg, sc, table,
          nominal_mode: bool = False):
    adjusted_conf = 1.0 - (1.0 - p.cp_conf) / max(1, n_pos_eff)
    p_hat = (float(k_mc) / float(n_mc)) if n_mc > 0 else 0.0
    p_lb_mc = _cp_lower_counts(k_mc, n_mc, adjusted_conf)
    if not np.isfinite(peak):
        p_hat = 0.0
        p_lb_mc = 0.0
    lb = max(0.0, p_lb_mc - alpha_w)
    req_ok = bool(np.isfinite(peak) and (p_lb_mc >= 1.0 - eps if nominal_mode else lb >= 1.0 - eps))
    return dict(
        feasible=feasible, action=a, p_hat=p_hat, k_mc=int(k_mc), n_mc=int(n_mc),
        n_pos_eff=int(n_pos_eff), p_lb_mc=p_lb_mc, lower_bound=lb,
        peak_db=float(peak), alpha_w=alpha_w, eps_d=eps_d, eps=eps, cost=float(cost),
        cost_breakdown=cost_breakdown(a, msg, sc, table, p), n_cand=n_cand, n_eval=n_eval,
        lb_meets_requirement=req_ok,
    )


def decide(ctx, wc: WindowConformal, params: Optional[EngineParams] = None, rule: str = "R1",
           explain: bool = False) -> Decision:
    p = effective_params(params or EngineParams(), ctx.msg.priority)
    msg, sc, table = ctx.msg, ctx.sc, ctx.table
    r = search(ctx, wc, msg.eps, p)

    def _log_fields_from(res: Dict[str, Any]) -> Dict[str, Any]:
        return dict(
            alpha_window=res["alpha_w"],
            eps_delivery=res["eps_d"],
            window_bound_db=res["peak_db"],
            predicted_p=res["p_hat"],
            k_mc=res.get("k_mc"),
            n_mc=res.get("n_mc"),
            n_pos_eff=res.get("n_pos_eff"),
            p_lb_mc=res.get("p_lb_mc"),
            lower_bound=res["lower_bound"],
            cost=res["cost"],
            cost_breakdown=res.get("cost_breakdown"),
            n_candidates=res["n_cand"],
            n_evaluated=res["n_eval"],
            lb_meets_requirement=res.get("lb_meets_requirement"),
        )

    log: Dict[str, Any] = dict(
        engine="window_conformal_v7", rule=rule, eps=msg.eps,
        meets_original_requirement=r["feasible"], relaxed_eps=None,
        **_log_fields_from(r),
    )
    if r["feasible"]:
        log.update(outcome="sent_normal", action=action_to_dict(r["action"], table), infeasibility=None)
        return Decision(r["action"], True, r["alpha_w"], r["lower_bound"], r["cost"], "ok", log)

    best = dict(p_hat=r["p_hat"], lower_bound=r["lower_bound"], action=action_to_dict(r["action"], table))
    diag = diagnose(msg, sc, table, r["peak_db"], max(p.powers), msg.eps, r["eps_d"], best,
                    p.hardware_power_cap_db)
    log["infeasibility"] = diag
    if p.classify_infeasible:
        # UNCERTAINTY_LIMITED: feasible if the window maximum is the MEDIAN one (alpha=0.5), infeasible
        # only because the safety margin demanded by eps; PHYSICALLY_INFEASIBLE: infeasible even then.
        r_nom = search(ctx, wc, msg.eps, p, alpha_w_override=0.5, nominal_mode=True)
        cls = "UNCERTAINTY_LIMITED" if r_nom["feasible"] else "PHYSICALLY_INFEASIBLE"
        log.update(infeasibility_class=cls, nominal_feasible=bool(r_nom["feasible"]),
                   nominal_predicted_p=r_nom["p_hat"])
        diag["infeasibility_class"] = cls
    if explain:
        from .alternatives import best_alternatives
        log["alternatives"] = best_alternatives(ctx, wc, p)

    primary = diag["primary_reason"]
    if primary in ("DEADLINE_TOO_SHORT", "MESSAGE_TOO_LARGE"):
        reason = "deadline"
    elif primary == "INSUFFICIENT_CALIBRATION_DATA":
        reason = "no_calibration_data"
    else:
        reason = "capacity"

    def _flag(res, outcome):
        log.update(outcome=outcome, meets_original_requirement=False,
                   action=action_to_dict(res["action"], table), **_log_fields_from(res))
        return Decision(res["action"], False, res["alpha_w"], res["lower_bound"],
                        res["cost"] if np.isfinite(res["cost"]) else 999.0, reason, log)

    if rule == "R2":
        r2 = search(ctx, wc, msg.eps, p, defers=OFFSETS_S)
        if r2["feasible"]:
            log.update(outcome="deferred", meets_original_requirement=True,
                       action=action_to_dict(r2["action"], table), **_log_fields_from(r2))
            return Decision(r2["action"], True, r2["alpha_w"], r2["lower_bound"], r2["cost"], "ok_deferred", log)
        log["r2_note"] = "no deferral up to %.1f s satisfies the original requirement" % max(OFFSETS_S)
        return _flag(r, "sent_and_flagged")
    if rule == "R3":
        eps2 = max(msg.eps, min(p.relax_factor * msg.eps, p.max_eps_relaxed))
        if eps2 > msg.eps:
            r3 = search(ctx, wc, eps2, p)
            log.update(relaxed_eps=eps2, relaxed_feasible=bool(r3["feasible"]),
                       relaxed_predicted_p=r3["p_hat"], relaxed_lower_bound=r3["lower_bound"])
            if r3["feasible"]:
                log.update(outcome="sent_relaxed_original_NOT_met", meets_original_requirement=False,
                           action=action_to_dict(r3["action"], table),
                           warning="Requirement RELAXED from eps=%g to eps=%g; the original requirement is NOT satisfied."
                                   % (msg.eps, eps2),
                           **_log_fields_from(r3))
                return Decision(r3["action"], False, r3["alpha_w"], r3["lower_bound"], r3["cost"],
                                "relaxed_feasible", log)
        return _flag(r, "sent_and_flagged")
    if rule == "R4":
        log.update(outcome="rejected", meets_original_requirement=False, action=None, cost=0.0, cost_breakdown=None)
        return Decision(None, False, r["alpha_w"], r["lower_bound"], 0.0, "rejected", log)
    return _flag(r, "sent_and_flagged")


def policy_v7_engine(ctx, wc: WindowConformal, params: Optional[EngineParams] = None, rule: str = "R1") -> Decision:
    """Standard policy interface used by the benchmark harness (V7)."""
    return decide(ctx, wc, params, rule)
