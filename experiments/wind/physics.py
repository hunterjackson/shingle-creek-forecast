"""Does wind tilt Lake Tohopekaliga enough to show at the Campbell gauge?  (screen, data <= 2023 only)

Daily wind stress proxy on the gauge's EST day: mean of |U|*u and |U|*v (wind blowing toward east / north), (m/s)^2.
Check 1: lake only. (west-shore gauge TOHOW - outlet gauge S61_H) against stress.
Check 2: (Campbell - S61_H) on low-flow days (Q < 200 cfs, backwater regime) against stress.
Both as day-to-day changes, so slow effects (vegetation, datum, flow) drop out. The fitted direction should be the
line between the two gauges if this is wind set-up. Theory for a 2 m deep lake: ~0.0044 ft per (m/s)^2 over 17 km.
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
w = pd.read_parquet(os.path.join(HERE, "cache", "wind_hourly.parquet"))
w["sx"], w["sy"] = w.speed * w.u, w.speed * w.v
w.index = w.index - pd.Timedelta(hours=5)  # EST
day = w[["sx", "sy", "speed"]].resample("1D").mean()

db = pd.read_parquet("data/dbhydro.parquet")
toho = db["68918"].fillna(db["WN255"])
west = db["LQ978"]
g = pd.read_parquet("data/usgs_02264495.parquet")
END = "2023-12-31"


def fit(y: pd.Series, label: str, mask=None):
    d = pd.concat([y.diff().rename("dy"), day.sx.diff().rename("dsx"), day.sy.diff().rename("dsy")], axis=1, sort=True).loc[:END].dropna()
    if mask is not None:
        d = d[mask.reindex(d.index).fillna(False) & mask.shift(1).reindex(d.index).fillna(False)]
    d = d[d.dy.abs() < 1.0]
    X = np.c_[d.dsx, d.dsy]
    b, *_ = np.linalg.lstsq(X, d.dy.to_numpy(), rcond=None)
    pred = X @ b
    r2 = 1 - ((d.dy - pred) ** 2).sum() / ((d.dy - d.dy.mean()) ** 2).sum()
    mag = float(np.hypot(*b))
    bearing = float(np.degrees(np.arctan2(b[0], b[1])) % 360)  # wind blowing TOWARD this bearing raises y
    # yearly stability
    yr = []
    for y_, dd in d.groupby(d.index.year // 5 * 5):
        bb, *_ = np.linalg.lstsq(np.c_[dd.dsx, dd.dsy], dd.dy.to_numpy(), rcond=None)
        yr.append((y_, len(dd), round(float(np.hypot(*bb)) * 1000, 2), round(float(np.degrees(np.arctan2(bb[0], bb[1])) % 360))))
    print(f"\n{label}: n={len(d)}  sd(dy)={d.dy.std():.3f} ft  R2={r2:.3f}  r={np.corrcoef(pred, d.dy)[0, 1]:.3f}")
    print(f"  response {mag * 1000:.2f} x 1e-3 ft per (m/s)^2, largest when wind blows toward {bearing:.0f} deg")
    print(f"  sd of wind-explained change {pred.std():.3f} ft; 95th pct |explained| {np.quantile(np.abs(pred), .95):.3f} ft")
    print("  5-year blocks (start, n, 1e-3 ft per (m/s)^2, bearing):", yr)
    return b


print("daily stress sd (m/s)^2:", day.loc[:END, ["sx", "sy"]].std().round(2).to_dict(), " mean speed", round(day.speed.mean(), 2))
b_lake = fit(west - toho, "TOHOW (west shore) minus S61_H (outlet), all days")
low = (g.discharge_cfs < 200)
b_ck = fit(g.stage_ft - toho, "Campbell minus S61_H, low-flow days (Q < 200 cfs)", low)
fit(g.stage_ft - toho, "Campbell minus S61_H, Q 200-400 cfs", (g.discharge_cfs >= 200) & (g.discharge_cfs < 400))
fit(g.stage_ft - toho, "Campbell minus S61_H, Q >= 400 cfs", g.discharge_cfs >= 400)
fit(g.stage_ft, "Campbell stage alone, low-flow days", low)
fit(toho, "S61_H alone, low-flow days", low)
fit(g.stage_ft - west, "Campbell minus TOHOW, low-flow days", low)
np.save(os.path.join(HERE, "cache", "axis_campbell.npy"), b_ck)
