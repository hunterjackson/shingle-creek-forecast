"""Today's figure updated from the hours of the target day already observed (docs/project_review.md, idea 2).

The day-1 forecast is issued at ~13:30Z on t+1, when 8 hours (05Z..12Z = midnight..8 am EST) of the target day are
in; the job then reruns every 3 h. With n hours seen, the day-1 mean is estimated as

    (n * mean seen + (24 - n) * (latest + a_n * (implied - latest))) / 24

where implied = (24 * p50 - 8 * mean of 05..12Z) / 16 is the issued forecast's level for the hours it had not seen.
a_n and the band shrink factor (ratio of the 10-90 % residual spread to the frozen forecast's) are fitted at
training time on the forecast-mode out-of-fold day-1 forecasts. The issued band is scaled by the shrink factor,
so it stays rain-aware. Out of fold: -12 % at 2:30 pm EST, -42 % at 5:30 pm, -74 % at 8:30 pm
(experiments/improve/i2_report.txt). The logged (scored) forecast stays the issued one.

Days 2-7 (docs/day2_plan.md C): at a rerun whose latest complete hour is C (hours after 00Z of t+1), the issued
day-h forecast moves by b1 * f1 + b2 * f2, where
    f1 = (n1 * day-1 mean so far + (24 - n1) * latest) / 24 - issued day 1     (n1 = day-1 hours seen, at most 24)
    f2 = latest - issued path at that hour (straight line between the issued day-1 and day-2 values, which sit at
         the middle of their days)
b1, b2 and a band shrink factor per day h and C are fitted on the forecast-mode out-of-fold forecasts; where the
update does not beat the frozen forecast out of fold (leave one year out), they are 0 / 0 / 1 and nothing moves.
Given the issued band's offsets, the shrink is the smallest that keeps the band's coverage on the out-of-fold
updated errors (shrinking by the ratio of error spreads left days 2-3 at 75-77 %; these errors are heavy-tailed).
Days 2-6 only: day 7 gained 0-2 % and was once significantly worse (experiments/ideas/refresh_fc_B2_report.txt).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FIRST, ISSUE_HOURS = 5, 8  # target day starts 05Z (midnight EST); 8 hours are in at issue
NS = tuple(range(ISSUE_HOURS + 1, 24))
# latest complete hour C of the reruns after issue: 15 (16:30Z) .. 33 (10:30Z next day), with slack for late runs
CUTS_AHEAD = tuple(range(FIRST + ISSUE_HOURS, 36))
DAY1_MID = FIRST + 12  # the issued day-1 value sits at the middle of day 1 (17Z)
MIN_ROWS = 100
AHEAD_DAYS = (2, 3, 4, 5, 6)


def hours_wide(hourly: pd.Series, kmax: int) -> pd.DataFrame:
    """Columns k = 5..kmax: the hourly value labelled k hours after 00Z of t+1, rows labelled by issue day t."""
    s = hourly.dropna()
    s.index = s.index.tz_convert("UTC").tz_localize(None)
    s = s.resample("1h").mean()
    days = pd.date_range(s.index.min().normalize(), s.index.max().normalize(), name="date")
    return pd.DataFrame({k: pd.Series(s.reindex(days + pd.Timedelta(hours=k)).to_numpy(), index=days - pd.Timedelta(days=1))
                         for k in range(FIRST, kmax + 1)})


def hours_table(hourly: pd.Series) -> pd.DataFrame:
    """Columns k = 5..28: the target day's hours (see hours_wide)."""
    return hours_wide(hourly, FIRST + 23)


def _parts(seen: np.ndarray):
    seen = np.asarray(seen, float)
    vals = seen[~np.isnan(seen)]
    return len(seen), np.nanmean(seen[:ISSUE_HOURS]), vals.mean(), vals[-1]


def point(nc: dict, p50: float, seen) -> float:
    n, s8, sofar, last = _parts(seen)
    a = float(np.interp(n, nc["n"], nc["a"]))
    implied = (24 * p50 - ISSUE_HOURS * s8) / (24 - ISSUE_HOURS)
    return (n * sofar + (24 - n) * (last + a * (implied - last))) / 24


def apply(nc: dict, p10: float, p50: float, p90: float, seen) -> tuple[float, float, float] | None:
    """Updated (p10, p50, p90) for day 1 given the hourly values from 05Z on (NaN for gaps); None if nothing new."""
    if len(seen) <= ISSUE_HOURS:
        return None
    est = point(nc, p50, seen)
    k = float(np.interp(len(seen), nc["n"], nc["shrink"]))
    return est + k * (p10 - p50), est, est + k * (p90 - p50)


def fit(p50: pd.Series, hourly: pd.Series, stage: pd.Series, ns=NS) -> dict:
    """a_n and band shrink per hours-seen n, from frozen day-1 forecasts p50 (issue-day index) and the hourly record."""
    G = hours_table(hourly)
    y = stage.shift(-1)
    out = {"n": [], "a": [], "shrink": []}
    for n in ns:
        hrs = list(range(FIRST, FIRST + n))
        ix = p50.dropna().index.intersection(G.index)
        g = G.loc[ix, hrs]
        ok = y.reindex(ix).notna() & g.notna().sum(axis=1).ge(n - 2) & g.iloc[:, :ISSUE_HOURS].notna().any(axis=1)
        ix = ix[ok.to_numpy()]
        if len(ix) < 50:
            continue
        g, yy, p = G.loc[ix, hrs], y[ix], p50[ix]
        s8, sofar, last = g.iloc[:, :ISSUE_HOURS].mean(axis=1), g.mean(axis=1), g.ffill(axis=1).iloc[:, -1]
        x = (24 - n) * ((24 * p - ISSUE_HOURS * s8) / (24 - ISSUE_HOURS) - last)
        lhs = 24 * yy - n * sofar - (24 - n) * last
        a = float((x * lhs).sum() / (x ** 2).sum())
        r_new = yy - (n * sofar + (24 - n) * last + a * x) / 24
        r_old = yy - p
        spread = lambda r: float(r.quantile(0.9) - r.quantile(0.1))
        out["n"].append(n)
        out["a"].append(a)
        out["shrink"].append(min(1.0, spread(r_new) / spread(r_old)))
    return out


def seen_hours(hourly: pd.Series, issue_day: pd.Timestamp, now: pd.Timestamp, max_hours: int = 24) -> np.ndarray:
    """Hourly values from 05Z of issue_day+1 (the target day's start) for the hours complete at `now`, at most
    max_hours of them (24 = the target day only); NaN where missing."""
    s = hourly.copy()
    s.index = s.index.tz_convert("UTC").tz_localize(None)
    s = s.resample("1h").mean()
    start = pd.Timestamp(issue_day).normalize() + pd.Timedelta(days=1, hours=FIRST)
    now = pd.Timestamp(now).tz_convert("UTC").tz_localize(None)
    end = min(now.floor("1h") - pd.Timedelta(hours=1), start + pd.Timedelta(hours=max_hours - 1))
    if end < start:
        return np.array([])
    return s.reindex(pd.date_range(start, end, freq="1h")).to_numpy()


def _surprises(g: pd.DataFrame, p1: pd.Series, p2: pd.Series) -> tuple[pd.Series, pd.Series]:
    """f1, f2 (module docstring) for hours frame g (columns 5..C, rows issue days) and the issued day-1/2 values."""
    C = FIRST + g.shape[1] - 1
    d1 = g.iloc[:, :24]
    n1 = d1.shape[1]
    last = g.ffill(axis=1).iloc[:, -1]
    f1 = (n1 * d1.mean(axis=1) + (24 - n1) * last) / 24 - p1
    f2 = last - (p1 + (C + 0.5 - DAY1_MID) / 24 * (p2 - p1))
    return f1, f2


def _spread(r) -> float:
    r = np.asarray(r, float)
    return float(np.quantile(r, 0.9) - np.quantile(r, 0.1))


def _match_coverage(e: np.ndarray, r: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Smallest k in (0, 1] with errors r inside k * [lo, hi] at least as often as errors e inside [lo, hi]."""
    target = np.mean((e >= lo) & (e <= hi))
    for k in np.linspace(0.05, 1.0, 96):
        if np.mean((r >= k * lo) & (r <= k * hi)) >= target:
            return float(k)
    return 1.0


def _fit_one(X: np.ndarray, e: np.ndarray, years: np.ndarray, lo=None, hi=None) -> tuple[float, float, float]:
    """(b1, b2, shrink): least squares (no intercept), kept only if it beats the frozen forecast leaving one year out."""
    if len(e) < MIN_ROWS or len(set(years)) < 2:
        return 0.0, 0.0, 1.0
    fix = np.zeros(len(e))
    for y in set(years):
        te = years == y
        b, *_ = np.linalg.lstsq(X[~te], e[~te], rcond=None)
        fix[te] = X[te] @ b
    if np.abs(e - fix).mean() >= np.abs(e).mean():
        return 0.0, 0.0, 1.0
    b, *_ = np.linalg.lstsq(X, e, rcond=None)
    k = _match_coverage(e, e - fix, lo, hi) if lo is not None else min(1.0, _spread(e - fix) / _spread(e))
    return float(b[0]), float(b[1]), k


def fit_ahead(preds: pd.DataFrame, hourly: pd.Series, stage: pd.Series, hs=None, cuts=CUTS_AHEAD, offsets=None) -> dict:
    """{"cut": [C...], "h": {h: {"b1": [...], "b2": [...], "shrink": [...]}}} from frozen forecasts preds (columns
    h1..hK, issue-day index), the hourly record and the daily stage. offsets = (lo, hi): frames (columns h{h}) of
    the issued band's p10 - p50 and p90 - p50, for the coverage-keeping shrink."""
    hs = list(hs) if hs is not None else [h for h in AHEAD_DAYS if f"h{h}" in preds.columns]
    cuts = list(cuts)
    G = hours_wide(hourly, max(cuts))
    base = preds.dropna(subset=["h1", "h2"]).index.intersection(G.index)
    out = {"cut": cuts, "h": {h: {"b1": [], "b2": [], "shrink": []} for h in hs}}
    for C in cuts:
        g = G.loc[base, list(range(FIRST, C + 1))]
        n = g.shape[1]
        ok = g.notna().sum(axis=1).ge(n - 2) & g.iloc[:, -3:].notna().any(axis=1)
        ix = base[ok.to_numpy()]
        f1, f2 = _surprises(g.loc[ix], preds.loc[ix, "h1"], preds.loc[ix, "h2"])
        X = np.c_[f1.to_numpy(), f2.to_numpy()]
        for h in hs:
            e = (stage.shift(-h).reindex(ix) - preds.loc[ix, f"h{h}"]).to_numpy()
            m = np.isfinite(e) & np.isfinite(X).all(axis=1)
            lo = hi = None
            if offsets is not None:
                lo, hi = (o[f"h{h}"].reindex(ix).to_numpy() for o in offsets)
                m &= np.isfinite(lo) & np.isfinite(hi)
                lo, hi = lo[m], hi[m]
            b1, b2, k = _fit_one(X[m], e[m], ix[m].year.to_numpy(), lo, hi)
            out["h"][h]["b1"].append(b1)
            out["h"][h]["b2"].append(b2)
            out["h"][h]["shrink"].append(k)
    return out


def apply_ahead(na: dict, h: int, p10: float, p50: float, p90: float, p1: float, p2: float, seen) -> tuple[float, float, float] | None:
    """Updated (p10, p50, p90) for day h >= 2 from the hours seen since 05Z of t+1 and the issued day-1/2 values;
    None at the issue run, for a day without coefficients, or where the fit left the forecast alone."""
    seen = np.asarray(seen, float)
    if len(seen) <= ISSUE_HOURS or h not in na["h"] or np.isnan(seen).all():
        return None
    C = FIRST + len(seen) - 1
    co = na["h"][h]
    b1, b2, k = (float(np.interp(C, na["cut"], co[key])) for key in ("b1", "b2", "shrink"))
    if b1 == 0.0 and b2 == 0.0:
        return None
    f1, f2 = _surprises(pd.DataFrame([seen]), pd.Series([p1]), pd.Series([p2]))
    est = p50 + b1 * float(f1.iloc[0]) + b2 * float(f2.iloc[0])
    if not np.isfinite(est):
        return None
    return est + k * (p10 - p50), est, est + k * (p90 - p50)
