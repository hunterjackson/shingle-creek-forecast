"""Screen: update days 2-7 during the day from the gauge readings that arrive after the 13:30Z issue.

Today only day 1 is updated (nowcast.py). T6 tested refreshing days 2-7 with new RAIN information (radar 12-18Z and
the 12Z GEFS run) and found nothing; the gauge itself was never used. Here, at a rerun whose latest complete hour is
C, the issued day-h forecast is moved by a linear function of two surprises:
    f1 = (n * mean seen + (24 - n) * latest) / 24 - p1        today's mean so far against the issued day-1 forecast
    f2 = latest - [p1 + (C + 0.5 - 17) / 24 * (p2 - p1)]      the level now against the issued path at that hour
Coefficients are fitted on the other years (no intercept). "next issue" is the same target day forecast by the next
morning's issue (one day less ahead), the most a same-day update could hope to reach.
Forecast mode (issued GEFS) 2020-10..2023, leave-one-year-out; day 1 = MorningAnchor (i1_fc), days 2-7 = fc_prod.
Long sample: perfect-rain OOF 2007-10..2023 (days 3, 5, 7; 3-year blocks).  Test period not used.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model_test"))
import mt  # noqa: E402
from shingle import fetch, nowcast  # noqa: E402

hist = fetch.load_history("data")
stage = hist["gauge"]["stage_ft"]
G = nowcast.hours_table(hist["iv"]["gauge"]["stage_ft"])
CUTS = {15: "11:30", 18: "14:30", 21: "17:30", 24: "20:30", 27: "23:30"}  # latest complete hour -> EST clock time of the run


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


def run(label, p1, P, hs, blk, step):
    """P: frame of issued forecasts 'h{h}' by issue day; step = horizon of the forecast used for the path slope."""
    print(f"\n=== {label}")
    rows = []
    for h in hs:
        y = stage.shift(-h)
        nxt = P[f"h{h - 1}"].shift(-1) if f"h{h - 1}" in P and h - 1 >= 2 else (p1.shift(-1) if h == 2 else None)
        for cut, clock in CUTS.items():
            hrs = list(range(5, cut + 1))
            n = len(hrs)
            ix = P.index.intersection(p1.dropna().index).intersection(G.index)
            g = G.loc[ix, hrs]
            last, sofar = g.ffill(axis=1).iloc[:, -1], g.mean(axis=1)
            f1 = (n * sofar + (24 - n) * last) / 24 - p1[ix]
            f2 = last - (p1[ix] + (cut + 0.5 - 17) / (24 * (step - 1)) * (P.loc[ix, f"h{step}"] - p1[ix]))
            e = y.reindex(ix) - P.loc[ix, f"h{h}"]
            ok = e.notna() & f1.notna() & f2.notna() & g.notna().sum(axis=1).ge(n - 2)
            if nxt is not None:
                ok &= nxt.reindex(ix).notna()
            ix = ix[ok.to_numpy()]
            e, X = e[ix], np.c_[f1[ix], f2[ix]]
            fix = np.zeros(len(ix))
            yrs = sorted(set(ix.year))
            bs = []
            for i in range(0, len(yrs), blk):
                te = ix.year.isin(yrs[i:i + blk])
                b, *_ = np.linalg.lstsq(X[~te], e[~te].to_numpy(), rcond=None)
                fix[te] = X[te] @ b
                bs.append(b)
            e0, e1 = e.abs().to_numpy(), (e - fix).abs().to_numpy()
            lo, hi = boot(e1, e0)
            mv = (y.reindex(ix) - stage.reindex(ix)).abs().to_numpy() >= 0.10 * h ** 0.5
            r = {"day": h, "EST": clock, "n": len(ix), "frozen": e0.mean(), "updated": e1.mean(), "%": 100 * (e1.mean() / e0.mean() - 1),
                 "lo90": lo, "hi90": hi, "moving %": 100 * (e1[mv].mean() / e0[mv].mean() - 1), "b1": np.mean(bs, axis=0)[0], "b2": np.mean(bs, axis=0)[1]}
            if nxt is not None:
                r["next issue"] = (y.reindex(ix) - nxt.reindex(ix)).abs().mean()
            rows.append(r)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


fc = pd.read_parquet(os.path.join(HERE, "..", "model_test", "fc_prod.parquet"))
p1 = pd.read_parquet(os.path.join(HERE, "..", "improve", "i1_fc.parquet"))["l1"]
run("forecast mode (issued GEFS) 2020-10..2023, leave-one-year-out", p1, fc, (2, 3, 4, 5, 7), 1, 2)
ab = mt.blend(pd.read_parquet(mt.SP + "oof/prod_s0.parquet"))
d1 = pd.read_parquet(os.path.join(HERE, "..", "improve", "i4_day1.parquet"))["slopes"].loc["2007-10-01":]
run("perfect-rain OOF 2007-10..2023, 3-year blocks", d1, ab.loc["2007-10-01":], (3, 5, 7), 3, 3)
