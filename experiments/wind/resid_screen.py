"""Would knowing the wind have reduced the model's out-of-fold errors?  (screen; data <= 2023, test period untouched)

Residual = observed - forecast for the saved out-of-fold forecasts:
  day 1          current day-1 model (MorningAnchor + rate of rise), experiments/improve/i4_day1.parquet, 2007-10+
  days 1,3,5,7   production blend before the anchor, experiments/model_test/oof/prod_s0.parquet, 1979-2023, observed rain
Wind terms (ERA5 hourly at the lake, stress proxy |U|u, |U|v on EST days): the target day, the issue day, and for
day 1 the hours before and after the 12Z issue reading. Target-day wind is the observed wind, i.e. a perfect wind
forecast: this is a ceiling. (The 2020-23 forecast-mode sample is too short to fit a correction on; not used.) A linear correction is fitted on the other 3-year blocks (separately for low flow,
Q < 200 cfs, and the rest) and applied to the held block.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model_test"))
import mt  # noqa: E402

D = mt.load()
STAGE, Q = D["stage"], pd.read_parquet("data/usgs_02264495.parquet")["discharge_cfs"]
w = pd.read_parquet(os.path.join(HERE, "cache", "wind_hourly.parquet"))
w["n"], w["e"] = w.speed * w.v, w.speed * w.u
est = w.copy()
est.index = est.index - pd.Timedelta(hours=5)
DAY = est[["n", "e"]].resample("1D").mean()
hr = est.index.hour  # EST hour; the issue reading is the 07:00 EST hour (12Z)
AM = est[(hr >= 4) & (hr <= 7)][["n", "e"]].resample("1D").mean()      # 4-8 am EST, around the issue reading
SOFAR = est[hr <= 7][["n", "e"]].resample("1D").mean()                  # midnight-8 am EST
REST = est[hr >= 8][["n", "e"]].resample("1D").mean()                   # 8 am-midnight EST
LOW = 52.48


def terms(ix: pd.DatetimeIndex, h: int, day1: bool) -> pd.DataFrame:
    tgt = ix + pd.Timedelta(days=h)
    X = pd.DataFrame(index=ix)
    for c in ("n", "e"):
        X[f"tgt_{c}"] = DAY[c].reindex(tgt).to_numpy()
        X[f"iss_{c}"] = DAY[c].reindex(ix).to_numpy()
        am = ix + pd.Timedelta(days=1)
        X[f"am_{c}"] = AM[c].reindex(am).to_numpy()
        if day1:
            X[f"rest_{c}"] = REST[c].reindex(am).to_numpy()
            X[f"sofar_{c}"] = SOFAR[c].reindex(am).to_numpy()
    return X.drop(columns=[c for c in X if day1 and c.startswith("tgt_")])


def boot(a: np.ndarray, b: np.ndarray, n=2000, block=120, seed=0):
    rng = np.random.default_rng(seed)
    m = len(a)
    bl = min(block, m)
    nb = int(np.ceil(m / bl))
    d = np.empty(n)
    for i in range(n):
        st = rng.integers(0, m - bl + 1, nb)
        ii = (st[:, None] + np.arange(bl)).ravel()[:m]
        d[i] = a[ii].mean() - b[ii].mean()
    return np.quantile(d, [0.05, 0.95])


def screen(pred: pd.Series, h: int, label: str, day1=False, known_only=False, block=3):
    y = STAGE.shift(-h).reindex(pred.index)
    r = (y - pred).dropna()
    X = terms(r.index, h, day1)
    if known_only:  # only wind already observed at issue (no forecast needed)
        X = X[[c for c in X if c.startswith(("iss_", "am_", "sofar_"))]]
    ok = X.notna().all(axis=1)
    r, X = r[ok], X[ok]
    lowflow = (Q.reindex(r.index) < 200).to_numpy()
    corr = pd.Series({c: np.corrcoef(X[c], r)[0, 1] for c in X}).round(3)
    corr_lf = pd.Series({c: np.corrcoef(X[c][lowflow], r[lowflow])[0, 1] for c in X}).round(3)
    fix = pd.Series(0.0, index=r.index)
    yrs = sorted(set(r.index.year))
    for i in range(0, len(yrs), block):
        held = r.index.year.isin(yrs[i:i + block])
        for reg in (lowflow, ~lowflow):
            tr, te = ~held & reg, held & reg
            if tr.sum() < 200 or te.sum() == 0:
                continue
            A = np.c_[np.ones(tr.sum()), X[tr].to_numpy()]
            b, *_ = np.linalg.lstsq(A, r[tr].to_numpy(), rcond=None)
            fix[te] = np.c_[np.ones(te.sum()), X[te].to_numpy()] @ b
    e0, e1 = r.abs().to_numpy(), (r - fix).abs().to_numpy()
    yv = y.reindex(r.index).to_numpy()
    moving = (STAGE.shift(-h).reindex(r.index) - STAGE.reindex(r.index)).abs().to_numpy() >= 0.10
    out = [f"{label}: n={len(r)}"]
    for name, m in [("all", np.ones(len(r), bool)), ("low flow Q<200", lowflow), ("low water", yv <= LOW), ("moving >=0.1 ft", moving), ("flood >=59", yv >= 59)]:
        if m.sum() < 10:
            continue
        lo, hi = boot(e1[m], e0[m]) if m.sum() > 200 else (np.nan, np.nan)
        out.append(f"   {name:16s} n={m.sum():5d}  MAE {e0[m].mean():.4f} -> {e1[m].mean():.4f}  ({100 * (e1[m].mean() / e0[m].mean() - 1):+.1f} %, CI {lo:+.4f}..{hi:+.4f})")
    e2 = np.where(lowflow, e1, e0)
    lo, hi = boot(e2, e0)
    out.append(f"   correction on low-flow days only: all-days MAE {e0.mean():.4f} -> {e2.mean():.4f}  ({100 * (e2.mean() / e0.mean() - 1):+.1f} %, CI {lo:+.4f}..{hi:+.4f})")
    print("\n".join(out))
    print("   r with residual, all days:  ", corr.to_dict())
    print("   r with residual, low flow:  ", corr_lf.to_dict())


d1 = pd.read_parquet(os.path.join(HERE, "..", "improve", "i4_day1.parquet"))["slopes"].loc["2007-10-01":]
print("=== day 1, current model (anchor + rate of rise), perfect wind for the rest of the day")
screen(d1, 1, "day 1", day1=True)
print("=== day 1, only wind already observed at issue")
screen(d1, 1, "day 1 (known wind only)", day1=True, known_only=True)
ab = pd.read_parquet(mt.SP + "oof/prod_s0.parquet")
P = mt.blend(ab)
for h in (3, 5, 7):
    print(f"=== day {h}, production OOF, observed rain 1979-2023, perfect wind")
    screen(P[f"h{h}"], h, f"day {h}")
    screen(P[f"h{h}"], h, f"day {h} (known wind only)", known_only=True)
