"""Full benchmark: V0..V6 + V7 (window-conformal engine) + Oracle on IDENTICAL traces,
messages and ground-truth random streams. Reports success, deadline miss, overhead, energy,
four reliability quantities, false-feasible / false-infeasible and infeasibility accuracy.

  python scripts/run_full_comparison.py --seeds 20 --workers 4          # harsh channel
  python scripts/run_full_comparison.py --channel itu --hours 12 --min-att-db 1.0 --seeds 10

Per-seed results are cached (outputs/full_eval_<channel>_seed<N>.csv) so an interrupted run resumes.
Seeds: WC calibration 201+, test 301+ (disjoint from the repo's training/calibration seeds).
NOTE (channel=itu): V3-V6 use the repo's forecaster/calibration trained on the *events* channel;
retrain them on ITU traces for a like-for-like comparison. V7 re-calibrates automatically.
"""
import argparse, json, os, subprocess, sys, time
import multiprocessing as mp
from dataclasses import replace
from multiprocessing import Pool
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np, pandas as pd
from rcdam.config import preset_harsh, preset_base, preset_itu_site
from rcdam.link import ModcodTable
from rcdam.attenuation import generate_attenuation_db
from rcdam.calibration import load_calibration_json, fit_stratified_corrections, save_calibration_json
from rcdam.windows import build_windows
from rcdam.forecaster_baseline import EmpiricalQuantileForecaster
from rcdam.optimizer import Message
from rcdam.groundtruth import simulate_true_delivery
from rcdam.window_conformal import WindowConformal, span_bucket, LEN_UPPER_S
from rcdam.engine import EngineParams, policy_v7_engine
from rcdam.reliability import reliability_report, infeasibility_report, reliability_curve
from rcdam.stats_utils import mcnemar_exact, cluster_bootstrap_diff
from rcdam.variants import (PolicyContext, policy_v0_static, policy_v1_fixed_margin,
                            policy_v2_linear_predictive, policy_v3_quantile_no_conformal,
                            policy_v4_conformal_modcod, policy_v5_stage_a_levers,
                            policy_v6_full_rcdam, policy_oracle)

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "outputs"))
PRIOS = [("critical", 1e-3), ("normal", 1e-2), ("best_effort", 1e-1)]
A = None
_G = {}


def _init(args):
    global A
    A = args


def _scenario():
    kw = dict(duration_h=A.hours, msg_interval_s=A.interval)
    return {"harsh": preset_harsh, "base": preset_base, "itu": preset_itu_site}[A.channel](**kw)


def _wc(force: bool = False):
    path = os.path.join(OUT, f"window_conformal_{A.channel}.json")
    max_u = LEN_UPPER_S[-1]
    if os.path.exists(path) and not force:
        wc = WindowConformal.load(path)
        if wc.supports_offsets and wc._has_valid_span_calibration(max_u, span_bucket(max_u)):
            return wc
    wc = WindowConformal(); sc0 = _scenario()
    for s in range(201, 201 + A.wc_cal_seeds):
        sc = replace(sc0, seed=s, duration_h=max(A.hours, A.wc_cal_hours))
        wc.fit_from_trace(generate_attenuation_db(sc), sc.dt_s, sc.feedback_delay_steps)
    wc.save(path)
    return wc


def _legacy_cal_and_fc(force: bool = False):
    if A.cal_mode == "repo":
        cal_path = os.path.join(OUT, "calibration.json")
        fc_path = os.path.join(OUT, "forecaster_baseline.json")
        return load_calibration_json(cal_path)[1], EmpiricalQuantileForecaster.load(fc_path), cal_path, fc_path
    # Matched-channel calibration for V3-V6 on disjoint seeds (train=191..196, cal=201..206)
    cal_path = os.path.join(OUT, f"calibration_matched_{A.channel}.json")
    fc_path = os.path.join(OUT, f"forecaster_matched_{A.channel}.json")
    if os.path.exists(cal_path) and os.path.exists(fc_path) and not force:
        return load_calibration_json(cal_path)[1], EmpiricalQuantileForecaster.load(fc_path), cal_path, fc_path
    horizons = [10, 20, 30, 50, 100, 200, 300, 600]
    taus = (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999)
    sc0 = _scenario()
    train_seeds = list(range(191, 197))
    cal_seeds = list(range(201, 201 + A.wc_cal_seeds))
    tr_parts = [build_windows(generate_attenuation_db(replace(sc0, seed=s, duration_h=max(A.hours, 12.0))),
                              sc0.dt_s, horizons, stride_steps=150) for s in train_seeds]
    cal_parts = [build_windows(generate_attenuation_db(replace(sc0, seed=s, duration_h=max(A.hours, 12.0))),
                               sc0.dt_s, horizons, stride_steps=300) for s in cal_seeds]
    tr = {k: np.concatenate([d[k] for d in tr_parts]) for k in tr_parts[0]}
    cal_d = {k: np.concatenate([d[k] for d in cal_parts]) for k in cal_parts[0]}
    fc = EmpiricalQuantileForecaster(taus=taus).fit(tr["cur"], tr["Z"])
    corr_mat = {}
    for k, H in enumerate(horizons):
        corr_mat[H] = {}
        for tau in taus:
            q_cal = fc.predict(cal_d["cur"], k, tau)
            corr = fit_stratified_corrections(cal_d["cur"], cal_d["Z"][:, k], q_cal, tau, min_n=100)
            if not any(np.isinf(v) for v in corr.values()):
                corr_mat[H][tau] = corr
    save_calibration_json(cal_path, {"channel": A.channel, "train_seeds": train_seeds, "cal_seeds": cal_seeds}, corr_mat)
    fc.save(fc_path)
    return corr_mat, fc, cal_path, fc_path


def _globals(force_build: bool = False):
    if not _G:
        cal, fc, cal_path, fc_path = _legacy_cal_and_fc(force=force_build)
        _G.update(table=ModcodTable(), sc0=_scenario(), wc=_wc(force=force_build),
                  cal=cal, fc=fc, cal_path=cal_path, fc_path=fc_path,
                  params=EngineParams(burst_s=A.burst_s, alpha_split=A.alpha_split))
    return _G


def _run_seed(seed):
    tag = (f"{A.channel}_{A.cal_mode}_h{A.hours:g}_i{A.interval:g}_m{A.min_att_db:g}_n{A.n_rep}"
           f"_b{A.burst_s:g}_a{A.alpha_split:g}_r{A.rules.replace(',', '')}")
    path = os.path.join(OUT, f"full_eval_{tag}_seed{seed}.csv")      # cache key includes ALL settings
    if os.path.exists(path) and not A.force:
        return pd.read_csv(path).to_dict("records")
    g = _globals(); table, wc = g["table"], g["wc"]
    sc = replace(g["sc0"], seed=seed); rng = np.random.default_rng(seed)
    att = generate_attenuation_db(sc); dt = sc.dt_s; d = sc.feedback_delay_steps
    pols = [("V0_Static", policy_v0_static), ("V1_FixedMargin", policy_v1_fixed_margin),
            ("V2_Predictive", policy_v2_linear_predictive), ("V3_RawQuantile", policy_v3_quantile_no_conformal),
            ("V4_ConformalMODCOD", policy_v4_conformal_modcod), ("V5_JointNoRCDAM", policy_v5_stage_a_levers),
            ("V6_RCDAM_Legacy", policy_v6_full_rcdam),
            ("Oracle", policy_oracle)]
    for rule in A.rules.split(","):
        nm = "V7_RCDAM_WC" if rule == "R1" else f"V7_RCDAM_WC_{rule}"
        pols.append((nm, (lambda c, r=rule: policy_v7_engine(c, wc, g["params"], r))))
    rows, t, i = [], 60.0, 0
    while True:
        t += A.interval + rng.uniform(-2, 2)
        if t >= sc.duration_h * 3600 - 5 * sc.deadline_s:
            break
        idx = int(round(t / dt)); last = max(600, idx - d); cur = float(att[last])
        if cur < A.min_att_db:
            continue
        pn, eps = PRIOS[i % 3]
        msg = Message(size_bits=sc.msg_bits, priority=pn, deadline_s=sc.deadline_s, eps=eps, arrival_idx=idx)
        feats = {"cur": np.array([cur]), "slope5": np.array([(cur - att[max(0, last - 50)]) / 5.0]),
                 "slope30": np.array([(cur - att[max(0, last - 300)]) / 30.0]),
                 "max60": np.array([att[max(0, last - 600): last + 1].max()])}
        Hw = int(round((sc.deadline_s + sc.one_way_delay_s) / dt)) + 5
        ctx = PolicyContext(idx, last, cur, feats, att[idx: idx + Hw], msg, sc, table, g["fc"], g["cal"])
        ref = msg.size_bits / (sc.symbol_rate_baud * table.eff.max())
        orc = policy_oracle(ctx).feasible
        for name, pol in pols:
            dec = pol(ctx)
            outs = [simulate_true_delivery(dec.action, idx, att, msg, table, sc,
                                           np.random.default_rng(seed * 10000 + i + 7919 * r))
                    for r in range(A.n_rep)]
            res = outs[0]
            lg = dec.decision_log or {}
            pdl = float(lg.get("predicted_p", dec.p_lower_bound)) if np.isfinite(dec.p_lower_bound) else np.nan
            pw = dec.action.power_db if dec.action is not None else 0.0
            rows.append(dict(seed=seed, msg=i, variant=name, priority=pn, eps=eps,
                             delivered=bool(res.delivered), delivered_frac=float(np.mean([o.delivered for o in outs])),
                             flagged=not dec.feasible, overhead=res.overhead,
                             energy=res.airtime_s * 10 ** (pw / 10.0) / ref,
                             latency=res.latency_s, pred_p=pdl, pred_lb=float(dec.p_lower_bound),
                             oracle_feasible=bool(orc), att_cur=cur,
                             window_max=float(att[idx: idx + Hw].max()),
                             primary_reason=(lg.get("infeasibility") or {}).get("primary_reason", ""),
                             outcome=lg.get("outcome", "")))
        i += 1
    pd.DataFrame(rows).to_csv(path, index=False)
    return rows


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", choices=["harsh", "base", "itu"], default="harsh")
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--interval", type=float, default=60.0)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-rep", type=int, default=1, help="ground-truth repetitions per decision")
    ap.add_argument("--min-att-db", type=float, default=-1e9, help="only messages arriving during fades")
    ap.add_argument("--rules", default="R1", help="comma list of V7 infeasibility rules, e.g. R1,R2,R3,R4")
    ap.add_argument("--burst-s", type=float, default=1.0)
    ap.add_argument("--alpha-split", type=float, default=0.5)
    ap.add_argument("--wc-cal-seeds", type=int, default=6)
    ap.add_argument("--wc-cal-hours", type=float, default=4.0)
    ap.add_argument("--cal-mode", choices=["repo", "matched"], default="repo",
                    help="Calibration provenance for V3-V6: 'repo' (step2_scenario) or 'matched' (target channel)")
    ap.add_argument("--force", action="store_true")
    A = ap.parse_args()
    mp.set_start_method("spawn", force=True)
    g_info = _globals(force_build=A.force)                  # build/cache window-conformal scores once in parent
    seeds = list(range(301, 301 + A.seeds))
    with Pool(A.workers, initializer=_init, initargs=(A,)) as p:
        rows = [r for part in p.map(_run_seed, seeds) for r in part]
    df = pd.DataFrame(rows)
    tag = A.channel if A.cal_mode == "repo" else f"{A.channel}_matched"
    df.to_csv(os.path.join(OUT, f"full_eval_{tag}.csv"), index=False)

    summ = []
    for v, g in df.groupby("variant", sort=False):
        of = g[g.oracle_feasible]
        summ.append(dict(variant=v, n=len(g), delivery_success=g.delivered.mean(),
                         deadline_miss_rate=1 - g.delivered.mean(),
                         avoidable_miss_rate=(~of.delivered).mean(),
                         overhead_mean=g.overhead.mean(), energy_mean=g.energy.mean(),
                         overhead_feasible=of.overhead.mean(), energy_feasible=of.energy.mean(),
                         flagged_rate=g.flagged.mean()))
    s = pd.DataFrame(summ); s.to_csv(os.path.join(OUT, f"full_summary_{tag}.csv"), index=False)
    r = reliability_report(df); r.to_csv(os.path.join(OUT, f"full_reliability_{tag}.csv"), index=False)
    ir = infeasibility_report(df); ir.to_csv(os.path.join(OUT, f"full_infeasibility_{tag}.csv"), index=False)
    for v in df.variant.unique():
        if v.startswith("V7"):
            reliability_curve(df, v).to_csv(os.path.join(OUT, f"full_reliability_curve_{v}_{tag}.csv"), index=False)
    # paired tests on oracle-feasible messages: V7 vs every other policy
    st = []
    v7 = df[(df.variant == "V7_RCDAM_WC") & df.oracle_feasible].set_index(["seed", "msg"])
    for base in df.variant.unique():
        if base.startswith("V7") or base == "Oracle":
            continue
        b = df[(df.variant == base) & df.oracle_feasible].set_index(["seed", "msg"]).reindex(v7.index)
        x = int(((~v7.delivered) & b.delivered).sum()); y = int((v7.delivered & ~b.delivered).sum())
        clusters = v7.index.get_level_values(0).values
        od = cluster_bootstrap_diff(v7.overhead.values, b.overhead.values, clusters) if len(np.unique(clusters)) >= 2 else (float((v7.overhead - b.overhead).mean()), np.nan, np.nan)
        st.append(dict(baseline=base, v7_only_misses=x, baseline_only_misses=y,
                       mcnemar_p=mcnemar_exact(x, y), overhead_diff_v7_minus_base=str(od)))
    pd.DataFrame(st).to_csv(os.path.join(OUT, f"full_paired_tests_{tag}.csv"), index=False)
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        git_commit = "unknown"
    manifest = dict(
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        git_commit=git_commit,
        channel=A.channel,
        cal_mode=A.cal_mode,
        v3_v6_calibration_file=g_info["cal_path"],
        v3_v6_forecaster_file=g_info["fc_path"],
        v7_wc_file=os.path.join(OUT, f"window_conformal_{A.channel}.json"),
        n_seeds=A.seeds,
        seeds=seeds,
        hours_per_seed=A.hours,
        interval_s=A.interval,
        min_att_db=A.min_att_db,
        n_rep=A.n_rep,
        burst_s=A.burst_s,
        alpha_split=A.alpha_split,
        rules=A.rules,
        n_rows=len(df),
    )
    with open(os.path.join(OUT, f"full_manifest_{tag}.json"), "w") as mf:
        json.dump(manifest, mf, indent=2)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("\n== SUMMARY =="); print(s.round(4).to_string(index=False))
    print("\n== RELIABILITY (4 quantities + false-feasible) =="); print(r.round(4).to_string(index=False))
    print("\n== INFEASIBILITY DETECTION vs ORACLE =="); print(ir.round(4).to_string(index=False))
    print("\n== PAIRED TESTS (oracle-feasible msgs) =="); print(pd.DataFrame(st).to_string(index=False))


if __name__ == "__main__":
    main()
