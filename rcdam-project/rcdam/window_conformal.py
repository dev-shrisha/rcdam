"""Window-maximum conformal bound: delay-, span-, deferral- and trend-aware (v2).

A message occupies a transmission WINDOW, and a frame is lost when attenuation anywhere in the
window exceeds what its MODCOD tolerates. The guarantee that matters is therefore on the window
maximum, not on one single-horizon sample.

Nonconformity score   s = max_{t in [t0+offset, t0+offset+L]} A(t) - A_last_measured
  * A_last_measured is the FEEDBACK-DELAYED measurement (age = RTT), so feedback delay is part
    of every score.
  * offset = deferral time (0, 0.5, 1.0, 1.5 s): the window starts that much later.
  * L      = window length, calibrated at the UPPER edge of its length bucket (conservative).
Strata: (fade state) x (length bucket) x (deferral offset) x (fade trend: falling/flat/rising).
Bound : A_last + s_{(k)} where k = ceil((n+1)(1-alpha))  (split conformal; returns +inf if
        n < min_stratum, k > n, or requested span exceeds calibrated window lengths).
Back-off when a stratum has insufficient scores:
  drop trend -> pool longer-or-equal length buckets (b >= sb) only, never shorter windows.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import json
import numpy as np

STATE_EDGES = (1.0, 3.0, 8.0)                  # dB -> 4 fade states
LEN_EDGES_S = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)  # window-length buckets (upper edges; >16.0 -> bucket 6)
LEN_UPPER_S = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
OFFSETS_S = (0.0, 0.5, 1.0, 1.5)               # supported deferral offsets (s)
TREND_EDGES = (-0.02, 0.02)                    # dB/s: falling / flat / rising
SPAN_EDGES_S = LEN_EDGES_S                     # backward-compat alias

Key = Tuple[int, int, int, int]


def fade_state(att_db: float) -> int:
    return int(np.searchsorted(STATE_EDGES, att_db, side="right"))


def span_bucket(span_s: float) -> int:
    return int(np.searchsorted(LEN_EDGES_S, span_s, side="left"))


def offset_bucket(offset_s: float) -> int:
    return int(np.argmin([abs(offset_s - o) for o in OFFSETS_S]))


def trend_bucket(slope_db_per_s: Optional[float]) -> int:
    if slope_db_per_s is None:
        return 1
    return int(np.searchsorted(TREND_EDGES, slope_db_per_s, side="right"))


@dataclass
class WindowConformal:
    min_stratum: int = 30
    scores: Dict[Key, List[float]] = field(default_factory=dict)
    supports_offsets: bool = True
    max_span_by_bucket: Dict[int, float] = field(default_factory=dict)
    _cache: Dict = field(default_factory=dict, repr=False)

    # ---- calibration -------------------------------------------------------
    def add(self, last_meas_db: float, window_max_db: float, span_s: float,
            offset_s: float = 0.0, slope_db_per_s: Optional[float] = None) -> None:
        sb = span_bucket(span_s)
        key = (fade_state(last_meas_db), sb, offset_bucket(offset_s),
               trend_bucket(slope_db_per_s))
        self.scores.setdefault(key, []).append(float(window_max_db - last_meas_db))
        prev = self.max_span_by_bucket.get(sb, 0.0)
        if span_s > prev:
            self.max_span_by_bucket[sb] = float(span_s)
        self._cache.clear()

    def fit_from_trace(self, att: np.ndarray, dt_s: float, delay_steps: int,
                       start_offset_steps=None, span_s_grid=LEN_UPPER_S,
                       stride: int = 20, offsets_s=OFFSETS_S) -> None:
        """Harvest scores from a CALIBRATION trace (never from test traces)."""
        n = len(att)
        for span_s in span_s_grid:
            w = int(round(span_s / dt_s))
            for off in offsets_s:
                o = int(round(off / dt_s))
                for t in range(max(delay_steps, 600), n - w - o - 1, stride):
                    last = att[t - delay_steps]
                    slope = (last - att[max(0, t - delay_steps - 50)]) / 5.0
                    self.add(last, float(np.max(att[t + o: t + o + w])), span_s, off, slope)

    # ---- inference ---------------------------------------------------------
    def _pool(self, state, sb, ob, tb, level: int) -> List[float]:
        ck = (state, sb, ob, tb, level)
        if ck in self._cache:
            return self._cache[ck]
        out: List[float] = []
        for (s, b, o, t), v in self.scores.items():
            if s != state or o != ob:
                continue
            if level == 0 and (b == sb and t == tb):
                out += v
            elif level == 1 and b == sb:
                out += v
            elif level == 2 and b >= sb:
                # Never pool shorter-window scores (b < sb) into longer-window strata.
                out += v
        self._cache[ck] = out
        return out

    def _has_valid_span_calibration(self, span_s: float, sb: int) -> bool:
        """Return True only if calibration covers windows of length >= span_s."""
        if sb < len(LEN_UPPER_S):
            if any(b >= sb and len(v) > 0 for (_, b, _, _), v in self.scores.items()):
                # Within standard buckets 0..4, bucket b was calibrated at LEN_UPPER_S[b] >= span_s
                return True
            return False
        # Beyond LEN_UPPER_S[-1]: require explicit longer-window calibration covering span_s
        for b, max_cal_s in self.max_span_by_bucket.items():
            if b >= sb and max_cal_s + 1e-9 >= span_s:
                return True
        return False

    def quantile(self, state: int, bucket: int, alpha: float, offset_b: int = 0,
                 trend_b: Optional[int] = 1) -> float:
        if not np.isfinite(alpha) or alpha <= 0.0:
            return float("inf")
        if alpha >= 1.0:
            alpha = 1.0 - 1e-12
        s: List[float] = []
        valid = False
        # When trend is unknown (trend_b is None), start at level 1 (pool across all trends)
        # rather than assuming the flat-trend stratum.
        levels = (1, 2) if trend_b is None else (0, 1, 2)
        for lvl in levels:
            s = self._pool(state, bucket, offset_b, trend_b, lvl)
            n = len(s)
            if n >= self.min_stratum:
                k = int(np.ceil((n + 1) * (1.0 - alpha)))
                if 1 <= k <= n:
                    valid = True
                    break
        if not valid:
            return float("inf")
        n = len(s)
        k = int(np.ceil((n + 1) * (1.0 - alpha)))
        if k > n or k < 1:
            return float("inf")
        return float(np.sort(np.asarray(s, dtype=float))[k - 1])

    def bound(self, last_meas_db: float, span_s: float, alpha: float,
              offset_s: float = 0.0, slope_db_per_s: Optional[float] = None) -> float:
        ob = offset_bucket(offset_s) if self.supports_offsets else 0
        sb = span_bucket(span_s)
        if not self._has_valid_span_calibration(span_s, sb):
            return float("inf")
        tb = None if slope_db_per_s is None else trend_bucket(slope_db_per_s)
        q = self.quantile(fade_state(last_meas_db), sb, alpha, ob, tb)
        if not np.isfinite(q):
            return float("inf")
        return max(0.0, last_meas_db + q)

    # ---- persistence -------------------------------------------------------
    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({
                "format": 2,
                "max_span_by_bucket": {str(k): v for k, v in self.max_span_by_bucket.items()},
                "scores": {",".join(map(str, k)): v for k, v in self.scores.items()},
            }, f)

    @classmethod
    def load(cls, path: str) -> "WindowConformal":
        wc = cls()
        with open(path) as f:
            raw = json.load(f)
        if isinstance(raw, dict) and raw.get("format") == 2:
            for k, v in raw["scores"].items():
                key = tuple(int(x) for x in k.split(","))
                wc.scores[key] = v
            if "max_span_by_bucket" in raw:
                wc.max_span_by_bucket = {int(k): float(v) for k, v in raw["max_span_by_bucket"].items()}
            else:
                for (_, sb, _, _) in wc.scores:
                    if 0 <= sb < len(LEN_UPPER_S):
                        wc.max_span_by_bucket[sb] = LEN_UPPER_S[sb]
        else:                                              # legacy 2-tuple file (no offsets/trend)
            wc.supports_offsets = False
            for k, v in raw.items():
                a, b = k.split(",")
                sb = int(b)
                wc.scores[(int(a), sb, 0, 1)] = v
                if 0 <= sb < len(LEN_UPPER_S):
                    wc.max_span_by_bucket[sb] = LEN_UPPER_S[sb]
        return wc
