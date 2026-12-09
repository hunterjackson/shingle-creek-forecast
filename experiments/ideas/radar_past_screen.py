"""Screen: does radar's view of the rain that has already fallen explain forecast errors the model's rain input misses?

The models see past rain at ONE gridMET cell near the gauge plus a basin mean inside GR4J. The 2020-11 radar corrector
test (3.5 training years, before the morning anchor) found nothing; this is the residual screen that was never run on
radar. Candidates for issue day t (rain of the 24 h ending 12Z of t+1, i.e. the model's pr_past1):
    cell          gridMET at the model cell (what the model saw)
    basin         MRMS basin mean
    lower/mid/upper   MRMS basin thirds by latitude (lower = nearest the gauge)
    basin-cell    MRMS basin mean minus the gridMET cell
    upper-lower   where in the basin it fell
Residuals: forecast mode 2020-10..2023 (day 1 = MorningAnchor, days 2-4 = production). Wet days only (basin >= 5 mm).
Decisive check: linear correction from [basin-cell, upper-lower, basin], leave-one-year-out, applied on wet days.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from shapely.geometry import Point, shape

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model_test"))
import mt  # noqa: E402
from shingle import config  # noqa: E402

gj = json.load(open("data/basin.geojson"))
geom = shape(gj["features"][0]["geometry"] if "features" in gj else gj.get("geometry", gj))
R = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("data/mrms12/*.parquet"))]).sort_index()
R = R[~R.index.duplicated(keep="last")]
ll = np.array([[float(x) for x in c.split("_")] for c in R.columns])
inside = np.array([geom.contains(Point(lo, la)) for la, lo in ll])
lat = ll[:, 0]
q1, q2 = np.quantile(lat[inside], [1 / 3, 2 / 3])
basin = R.loc[:, inside].mean(axis=1)
lower, mid, upper = (R.loc[:, inside & m].mean(axis=1) for m in (lat < q1, (lat >= q1) & (lat < q2), lat >= q2))
gm = pd.read_parquet("data/gridmet_pr.parquet")[config.RAIN_CELL]
print(f"pixels in basin {inside.sum()} of {len(inside)}; thirds split at lat {q1:.3f}, {q2:.3f}; radar days {R.index.min().date()}..{R.index.max().date()}")
X = pd.DataFrame({"cell": gm, "basin": basin, "lower": lower, "mid": mid, "upper": upper}).dropna().loc[:"2023-12-31"]
X["basin-cell"] = X.basin - X.cell
X["upper-lower"] = X.upper - X.lower
print("corr(basin, cell) =", round(X.basin.corr(X.cell), 3), " mean basin/cell =", round(X.basin.mean() / X.cell.mean(), 3))

STAGE = mt.load()["stage"]
fc = pd.read_parquet(os.path.join(HERE, "..", "model_test", "fc_prod.parquet"))
fc["h1"] = pd.read_parquet(os.path.join(HERE, "..", "improve", "i1_fc.parquet"))["l1"]
rows = []
for h in (1, 2, 3, 4):
    r = (STAGE.shift(-h).reindex(fc.index) - fc[f"h{h}"]).dropna()
    ix = r.index.intersection(X.index)
    wet = X.basin.reindex(ix) >= 5
    ixw = ix[wet.to_numpy()]
    rw, Xw = r[ixw], X.loc[ixw]
    row = {"day": h, "n wet": len(ixw), "MAE all": r[ix].abs().mean(), "MAE wet": rw.abs().mean()}
    for c in ("cell", "basin", "basin-cell", "upper-lower", "lower", "upper"):
        row[f"r {c}"] = np.corrcoef(Xw[c], rw)[0, 1]
    A = Xw[["basin-cell", "upper-lower", "basin"]].to_numpy()
    fix = np.zeros(len(ixw))
    for y in sorted(set(ixw.year)):
        te = ixw.year == y
        b, *_ = np.linalg.lstsq(np.c_[np.ones((~te).sum()), A[~te]], rw[~te].to_numpy(), rcond=None)
        fix[te] = np.c_[np.ones(te.sum()), A[te]] @ b
    e0, e1 = rw.abs().to_numpy(), (rw - fix).abs().to_numpy()
    rng = np.random.default_rng(0)
    d = [e1[i].mean() - e0[i].mean() for i in (rng.integers(0, len(e0), len(e0)) for _ in range(2000))]
    row.update({"wet corrected": e1.mean(), "wet %": 100 * (e1.mean() / e0.mean() - 1), "lo90": np.quantile(d, .05), "hi90": np.quantile(d, .95)})
    rows.append(row)
out = pd.DataFrame(rows).round(3).T.to_string()
open(os.path.join(HERE, "radar_past_screen_report.txt"), "w").write(out + "\n")
print(out)
