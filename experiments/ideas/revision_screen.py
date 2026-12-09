"""Do day-to-day forecast revisions over- or under-react?  (forecast mode 2020-10..2023, leave-one-year-out)

For a target day D, today's day-h forecast and yesterday's day-(h+1) forecast both aim at D. If the error of today's
forecast is predictable from the revision (today's minus yesterday's), mixing the two would be more accurate:
    b < 0  over-reaction (run-to-run rain noise): pull back toward yesterday's forecast
    b > 0  under-reaction: push further
Also: is today's error predictable from yesterday's day-1 miss, which is fully known at issue time?
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model_test"))
import mt  # noqa: E402

STAGE = mt.load()["stage"]
fc = pd.read_parquet(os.path.join(HERE, "..", "model_test", "fc_prod.parquet"))
fc["h1"] = pd.read_parquet(os.path.join(HERE, "..", "improve", "i1_fc.parquet"))["l1"]
e1_prev = (STAGE - fc["h1"].shift(1))  # yesterday's day-1 forecast was for issue day t itself: known at issue
rows = []
for h in range(1, 7):
    e = STAGE.shift(-h).reindex(fc.index) - fc[f"h{h}"]
    for name, x in (("revision", fc[f"h{h}"] - fc[f"h{h + 1}"].shift(1)), ("yesterday's day-1 miss", e1_prev.reindex(fc.index))):
        d = pd.DataFrame({"e": e, "x": x}).dropna()
        fix = pd.Series(0.0, index=d.index)
        bs = []
        for y in sorted(set(d.index.year)):
            te = d.index.year == y
            b = float((d.x[~te] * d.e[~te]).sum() / (d.x[~te] ** 2).sum())
            fix[te] = b * d.x[te]
            bs.append(b)
        e0, e1 = d.e.abs().to_numpy(), (d.e - fix).abs().to_numpy()
        rng = np.random.default_rng(0)
        m, bl = len(e0), 60
        nb = int(np.ceil(m / bl))
        dd = []
        for _ in range(2000):
            st = rng.integers(0, m - bl + 1, nb)
            ii = (st[:, None] + np.arange(bl)).ravel()[:m]
            dd.append(e1[ii].mean() - e0[ii].mean())
        rows.append({"day": h, "predictor": name, "n": m, "r": d.e.corr(d.x), "b": np.mean(bs), "MAE": e0.mean(), "corrected": e1.mean(),
                     "%": 100 * (e1.mean() / e0.mean() - 1), "lo90": np.quantile(dd, .05), "hi90": np.quantile(dd, .95)})
out = pd.DataFrame(rows).round(4).to_string(index=False)
open(os.path.join(HERE, "revision_screen_report.txt"), "w").write(out + "\n")
print(out)
