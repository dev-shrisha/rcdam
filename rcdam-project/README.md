# RC-DAM: Risk-Calibrated, Deadline-Aware Mitigation for Satellite Links

**Risk-Calibrated, Deadline-Aware Mitigation (RC-DAM)** is a simulation-based research framework for deadline-constrained message transmission over a single GEO Ka-band satellite link subject to time-varying atmospheric attenuation and delayed channel feedback.

> **Research scope notice:** All results in this repository are produced by simulation (`events`, `gauss_markov`, and ITU-R P.618/P.1853-calibrated models). They have **not** been experimentally validated on a real operational satellite network.

---

## 1. Research Problem and Objective

Satellite links experience rain attenuation and fading while receiver feedback arrives one round-trip time (`rtt_s = 0.54 s`) late. Fixed or point-forecast transmission policies either waste capacity or violate delivery deadlines and reliability targets.

RC-DAM dynamically optimizes a six-lever transmission action $a = (\text{MODCOD}, \Delta P, \text{parity}, \text{interleave}, \text{dup}, \text{defer})$:

$$\min_{a} \ \text{Cost}(a) = \text{airtime\_ratio}(a) + w_E \cdot \text{energy\_extra}(a) + w_D \cdot m_p \cdot \frac{\text{defer}(a)}{D}$$

subject to:

$$P(\text{delivery by deadline } D \mid a) \ge 1 - \varepsilon, \qquad T_{\text{delivery}}(a) \le D.$$

Message priority targets:

| Priority | $\varepsilon$ | Required Reliability ($1 - \varepsilon$) |
|---|---:|---:|
| `critical` | $0.001$ | $99.9\%$ |
| `normal` | $0.01$ | $99.0\%$ |
| `best_effort` | $0.10$ | $90.0\%$ |

These are conditional reliability targets for messages declared **feasible**, never a guarantee that every offered message is deliverable.

---

## 2. Architecture and Methodology

1. **Channel information and forecasting** (`rcdam/attenuation.py`, `rcdam/itur.py`, `rcdam/forecaster_baseline.py`, `rcdam/forecaster_nn.py`):
   Uses feedback-delayed attenuation $A(t_0 - \text{RTT})$ and causal trend features (`slope5`, `slope30`, `max60`). Baseline empirical quantile and neural quantile forecasters are used by V3–V6 and kept distinct from V7's window-conformal mechanism.
2. **Window-maximum conformal calibration** (`rcdam/window_conformal.py`):
   Calibrates nonconformity scores $s = \max_{t \in [t_0+\text{offset},\, t_0+\text{offset}+L]} A(t) - A(t_0 - \text{RTT})$ stratified by `(fade_state, span_bucket, offset_bucket, trend_bucket)`. When trend (`slope`) is unknown (`None`), queries back off to the trend-pooled stratum rather than assuming a flat trend. Returns $+\infty$ if calibration samples are insufficient (`(n+1)(1-\alpha) > n` or `n < min_stratum`) or if the requested span exceeds calibrated window lengths, and never pools shorter-window scores into longer-window strata.
3. **Union-bound risk split** (`rcdam/engine.py`):
   Splits $\varepsilon = \alpha_w + \varepsilon_d$ with $\alpha_w = \alpha_{\text{split}}\,\varepsilon$ and $\varepsilon_d = (1 - \alpha_{\text{split}})\,\varepsilon$, keeping calibration uncertainty ($\alpha_w$) and conditional delivery uncertainty ($\varepsilon_d$) mathematically separate.
4. **Joint 6-lever optimization & two-stage Monte Carlo certification** (`rcdam/engine.py`, `rcdam/trajectory_evaluator.py`):
   Evaluates cost-ordered combinations of `(MODCOD, power_db, parity_frac, defer_s, interleave_s, dup)` against a worst-case burst profile (`peak_db` over `burst_s`, `base_db = cur_att_db` elsewhere) swept across burst positions inside the active transmission window.
   - Candidate screening uses an exact Clopper-Pearson upper bound (`screen_conf = 0.9999`) verified equivalent to `exhaustive=True` (`scripts/check_optimality.py`: 20/20 feasibility agreement, 0.0000 max cost gap).
   - Selection uses exact integer worst-case counts `(k_sel, n_sel)` and a Bonferroni-corrected Clopper-Pearson lower bound across active burst positions.
   - Final certification runs an **independent second confirmation pass** with fresh Monte Carlo seeds (`k_conf, n_conf`) so the same samples are never used for selection and certification.
5. **Infeasibility diagnosis & rules R1–R4** (`rcdam/infeasibility.py`, `rcdam/engine.py`, `rcdam/alternatives.py`):
   Classifies infeasible messages as `UNCERTAINTY_LIMITED` (feasible at median window bound $\alpha=0.5$) vs `PHYSICALLY_INFEASIBLE`, and executes:
   - **R1 (`sent_and_flagged`)**: Send best-effort robust fallback (`feasible=False`).
   - **R2 (`deferred` / fallback R1)**: Search larger deferrals in `OFFSETS_S` under original $\varepsilon$.
   - **R3 (`sent_relaxed_original_NOT_met` / fallback R1)**: Retry under relaxed $\varepsilon' = \min(\text{relax\_factor}\cdot\varepsilon, \text{max\_eps\_relaxed})$ while explicitly keeping `feasible=False` and `meets_original_requirement=False`.
   - **R4 (`rejected`)**: Do not transmit (`action=None`, `overhead=0.0`).

---

## 3. Algorithm Variants

| Variant | Implementation | Description |
|---|---|---|
| `V0_Static` | `rcdam/variants.py:policy_v0_static` | Static `QPSK 3/4` (`modcod=6`) + ARQ |
| `V1_FixedMargin` | `rcdam/variants.py:policy_v1_fixed_margin` | Delayed measurement minus fixed 3 dB margin + ARQ |
| `V2_Predictive` | `rcdam/variants.py:policy_v2_linear_predictive` | Linear slope extrapolation + 2 dB margin + ARQ |
| `V3_RawQuantile` | `rcdam/variants.py:policy_v3_quantile_no_conformal` | Empirical quantile forecaster, uncalibrated |
| `V4_ConformalMODCOD` | `rcdam/variants.py:policy_v4_conformal_modcod` | Stratified split-conformal MODCOD adaptation |
| `V5_JointNoRCDAM` | `rcdam/variants.py:policy_v5_stage_a_levers` | Joint optimizer, always claims `feasible=True` |
| `V6_RCDAM_Legacy` | `rcdam/variants.py:policy_v6_full_rcdam` | Legacy single-horizon optimizer + validated selection + R1 |
| `V7_RCDAM_WC` | `rcdam/engine.py:policy_v7_engine` | Canonical V7 window-conformal + trajectory-aware engine |
| `Oracle` | `rcdam/variants.py:policy_oracle` | Idealized zero-delay benchmark using realized future peak (non-deployable) |

---

## 4. Setup and Installation

Requires Python 3.10+. From `rcdam-project/`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Core dependencies (`requirements.txt`): `numpy`, `scipy`, `matplotlib`, `pandas`, `torch`, `fastapi`, `uvicorn`, `pydantic>=2`, `httpx`, `pytest`.

---

## 5. Reproducible Commands

Run all commands from `rcdam-project/`:

```powershell
# 1. Full test suite (unit, regression, API, ground-truth verification)
.\.venv\Scripts\python.exe -m pytest -q tests/
.\.venv\Scripts\python.exe tests/run_all_tests.py

# 2. V3-V6 calibration (step2_scenario: train seeds 1..10, cal seeds 11..18)
.\.venv\Scripts\python.exe scripts/calibrate.py

# 3. Primary 30-seed harsh comparison (repo V3-V6 calibration, V7 cal seeds 201..206, test seeds 301..330, 6h/seed)
.\.venv\Scripts\python.exe scripts/run_full_comparison.py --channel harsh --seeds 30 --hours 6.0 --interval 45.0 --workers 14 --cal-mode repo

# 4. Separate matched-channel calibration comparison for V3-V6 (20 seeds x 3h)
.\.venv\Scripts\python.exe scripts/run_full_comparison.py --channel harsh --seeds 20 --hours 3.0 --interval 60.0 --workers 14 --cal-mode matched

# 5. Canonical V7 window-coverage check & optimality check
.\.venv\Scripts\python.exe scripts/run_v7_full.py --stage coverage --test-seeds 20 --hours 3.0 --interval 60.0 --workers 14
.\.venv\Scripts\python.exe scripts/check_optimality.py --messages 20

# 6. Optional FastAPI server
.\.venv\Scripts\python.exe run_api.py
```

---

## 6. Reproduced Results Summary (`preset_harsh`, 30 seeds `301..330`, 6h/seed, 14,338 messages)

Source artifacts: `outputs/full_summary_harsh.csv`, `outputs/full_reliability_harsh.csv`, `outputs/full_infeasibility_harsh.csv`, `outputs/full_paired_tests_harsh.csv`, `outputs/full_manifest_harsh.json`.

- **Overall (`V7_RCDAM_WC` vs baselines):**
  - `delivery_success`: `0.9090` (vs `Oracle` `0.9060`, `V5`/`V6` `0.9059`, `V0` `0.8891`, `V2` `0.8870`, `V1` `0.8862`, `V4` `0.8733`, `V3` `0.8726`).
  - `avoidable_miss_rate`: `0.0003` (4/12,993 oracle-feasible messages) vs `0.0027` (`V5`/`V6`) and `0.0189`–`0.0371` (`V0`–`V4`).
  - `overhead_mean`: `1.4670` (`energy_mean = 1.8466`) vs `1.9336`–`2.9972` for `V0`–`V6`.
  - Paired McNemar tests on oracle-feasible messages: `V7` improves delivery over every baseline `V0`–`V6` ($p \le 9.31 \times 10^{-10}$).
- **Priority-specific reliability certification (95% one-sided Clopper-Pearson lower bound on claimed-feasible messages):**
  - `critical` ($\varepsilon=0.001$, target $\ge 0.999$): `4,050 / 4,793` claimed feasible, `0` false-feasible, empirical `1.0000`, `validated_lb = 0.99926 >= 0.999` (**supported**).
  - `normal` ($\varepsilon=0.01$, target $\ge 0.990$): `4,049 / 4,775` claimed feasible, `1` false-feasible, empirical `0.99975`, `validated_lb = 0.99883 >= 0.990` (**supported**).
  - `best_effort` ($\varepsilon=0.10$, target $\ge 0.900$): `4,046 / 4,770` claimed feasible, `3` false-feasible, empirical `0.99926`, `validated_lb = 0.99808 >= 0.900` (**supported**).
  - None of `V0`–`V5` meet any of the three targets (`validated_lb` $0.849$–$0.899$). `V6_RCDAM_Legacy` meets `best_effort` under `repo` calibration (`3,915/4,770`, `validated_lb = 0.9977`) and `normal` + `best_effort` under `matched` calibration (`outputs/full_reliability_harsh_matched.csv`), while remaining unable to certify `critical` due to insufficient calibration samples at $\tau = 0.999$.
- **Infeasibility detection vs Oracle (`V7_RCDAM_WC`):**
  - Recall `1.0000` (`1,345 / 1,345`), precision `0.6133`, false-infeasible rate `6.53%` (`848 / 12,993`), accuracy `0.9409`.

---

## 7. Known Limitations

1. **Simulation-only evidence:** Synthetic channels (`events`, `gauss_markov`, `itur`) are used throughout; no real-world satellite link validation has been performed.
2. **Finite-burst model assumption (`burst_s`):** `trajectory_evaluator.py` models a burst of length `burst_s = 1.0 s` inside the transmission window rather than arbitrary sustained fades above `base_db` for the entire window.
3. **Clustered-fade LTT sensitivity:** Running `scripts/run_v7_full.py --stage sweep` selects `(burst_s=0.5, alpha_split=0.7)` for `normal` under an i.i.d. binomial LTT test, which under-delivered (`2.02% > 1.0%`) on held-out clustered rain fades (`outputs/v7_test_summary.csv`). The canonical `EngineParams()` defaults (`burst_s=1.0, alpha_split=0.5`) should be used unless LTT is run at the event/cluster level.
4. **Window length support:** `WindowConformal` covers spans up to `16.0 s` by default and returns $+\infty$ beyond calibrated window lengths.
