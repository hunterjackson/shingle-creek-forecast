"""docs/day2_plan.md C: same-day updates of days 2-7 (shingle.nowcast.fit_ahead / apply_ahead), measured on top of
A + B in forecast mode (issued GEFS, 2020-10..2023). The coefficients are fitted leaving the held year out (as
train.train would, on the other years' out-of-fold forecasts) and applied to the held year at every rerun time.

Usage: refresh_fc.py B1|B2|none|prod   (which day 2/3 candidate from anchor_fc.py the forecasts start from; prod =
current production, after A and B failed the test-period check, experiments/ideas/day2_final_report.txt)

Gate, against the frozen (issued) forecast:
    1. day 2 at the 5:30 pm EST run (22:30Z, latest hour C = 21) >= 10 % better, 90 % interval excluding zero
    2. no day and run time significantly worse; flood days (>= 59 ft) not worse at days 2-3
    3. coverage of the updated range within 77-83 % at days 2-3
Bands: the leave-one-year-out binned conformal proxy of anchor_fc.py, shifted with the update and scaled by its
shrink factor. The shrink is fitted to keep those bands' coverage (nowcast._match_coverage), and days 2-6 only
(nowcast.AHEAD_DAYS), after the first run (spread-ratio shrink, days 2-7) failed gates 2 and 3; that report is kept
as refresh_fc_B2_spread_report.txt. Test period (2024+) not used.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model_test"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import fc  # noqa: E402
from shingle import fetch, nowcast  # noqa: E402
from shingle.evaluate import BinnedConformal  # noqa: E402

MT = os.path.join(HERE, "..", "model_test")
RUNS = {15: "11:30 am", 18: "2:30 pm", 21: "5:30 pm", 24: "8:30 pm", 27: "11:30 pm", 30: "2:30 am", 33: "5:30 am"}
W = {"B1": (1.0, 0.5), "B2": (0.5, 0.5), "none": (0.0, 0.0), "prod": (0.0, 0.0)}


def candidate(name: str) -> pd.DataFrame:
    """'prod' = current production (GR4J 466.2, no day 2-3 anchors); the others are on top of A (282.8)."""
    p = pd.read_parquet(os.path.join(MT, "fc_prod_v2_466.2.parquet" if name == "prod" else "fc_prod_v2_282.8.parquet"))
    a = pd.read_parquet(os.path.join(HERE, "anchor_fc.parquet")).reindex(p.index)
    w2, w3 = W[name]
    p["h2"] = (w2 * a["a2"] + (1 - w2) * p["h2"]).fillna(p["h2"])
    p["h3"] = (w3 * a["a3"] + (1 - w3) * p["h3"]).fillna(p["h3"])
    return p


def bands(p: pd.DataFrame, stage: pd.Series, hs) -> dict:
    """Leave-one-year-out binned conformal (lo, hi) offsets per day h, as Series on p.index."""
    y = fc.targets(p.index)
    out = {}
    for h in hs:
        r, s = y[f"h{h}"] - p[f"h{h}"], (p[f"h{h}"] - stage.reindex(p.index)).abs()
        lo, hi = pd.Series(np.nan, index=p.index), pd.Series(np.nan, index=p.index)
        for yr in fc.YEARS:
            te = (p.index.year == yr)
            ok = r.notna().to_numpy() & ~te
            b = BinnedConformal.fit(r[ok], s[ok], 5, 0.8)
            l, u = b.offsets(s[te])
            lo[te], hi[te] = l, u
        out[h] = (lo, hi)
    return out


def boot(a, b, n=2000, block=60, seed=0):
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


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "B1"
    fc.set_area(282.8)
    stage = fc.state()["data"]["stage"]
    hourly = fetch.load_history("data")["iv"]["gauge"]["stage_ft"]
    P = candidate(name)
    hs = nowcast.AHEAD_DAYS
    G = nowcast.hours_wide(hourly, max(RUNS)).reindex(P.index)
    B = bands(P, stage, hs)
    offsets = tuple(pd.DataFrame({f"h{h}": B[h][i] for h in hs}) for i in (0, 1))
    fits = {}
    for yr in fc.YEARS:
        tr = P.index[P.index.year != yr]
        fits[yr] = nowcast.fit_ahead(P.loc[tr], hourly, stage, hs=hs, offsets=offsets)
        print("fitted without", yr, flush=True)
    rows = []
    for C, clock in RUNS.items():
        g = G[list(range(nowcast.FIRST, C + 1))]
        usable = (g.isna().sum(axis=1) <= 2) & g.iloc[:, -3:].notna().any(axis=1)
        f1, f2 = nowcast._surprises(g, P["h1"], P["h2"])
        for h in hs:
            y = stage.shift(-h).reindex(P.index)
            upd, k = pd.Series(np.nan, index=P.index), pd.Series(np.nan, index=P.index)
            for yr, na in fits.items():
                te = P.index.year == yr
                co = na["h"][h]
                b1, b2, kk = (float(np.interp(C, na["cut"], co[key])) for key in ("b1", "b2", "shrink"))
                upd[te] = P.loc[te, f"h{h}"] + b1 * f1[te] + b2 * f2[te]
                k[te] = kk
            ok = usable & y.notna() & upd.notna() & P[f"h{h}"].notna()
            e0 = (P.loc[ok, f"h{h}"] - y[ok]).abs().to_numpy()
            e1 = (upd[ok] - y[ok]).abs().to_numpy()
            lo, hi = boot(e1, e0)
            yy = y[ok].to_numpy()
            fl = yy >= 59
            r = {"day": h, "EST": clock, "C": C, "n": int(ok.sum()), "frozen": e0.mean(), "updated": e1.mean(),
                 "%": 100 * (e1.mean() / e0.mean() - 1), "lo90": lo, "hi90": hi,
                 "flood %": 100 * (e1[fl].mean() / e0[fl].mean() - 1) if fl.any() else np.nan}
            if h in B:
                blo, bhi = B[h][0][ok], B[h][1][ok]
                res = (y[ok] - upd[ok]).to_numpy()
                inside = (res >= k[ok] * blo) & (res <= k[ok] * bhi)
                res0 = (y[ok] - P.loc[ok, f"h{h}"]).to_numpy()
                r["cov frozen"] = 100 * ((res0 >= blo) & (res0 <= bhi)).mean()
                r["cov upd"] = 100 * inside.mean()
                r["shrink"] = float(k[ok].mean())
            rows.append(r)
    out = pd.DataFrame(rows).sort_values(["day", "C"])
    text = f"forecasts: {'production' if name == 'prod' else 'A + ' + name}; coefficients fitted leaving the held year out\n" + out.round(4).to_string(index=False)
    open(os.path.join(HERE, f"refresh_fc_{name}_report.txt"), "w").write(text + "\n")
    print(text)
