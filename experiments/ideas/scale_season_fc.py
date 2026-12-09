"""Forecast-mode test of a season-dependent GEFS rain scale for the day 4-7 models (2020-10..2023-12, OOF by year).

Production: one observed/forecast ratio per lead (~1.45), fitted on all days. scale_season.py shows the ratio at leads
4-7 is 1.1-1.2 in the dry season and 1.8-1.9 in June-September, with the same ordering in each of the three years.
Candidate: two ratios per lead, June-September and October-May (by target date), fitted on the other years.
Days 1-3 are untouched (raw rain there, as in production). Same cached per-year models as fc_prod.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model_test"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import fc  # noqa: E402
from shingle import config, fcst, train  # noqa: E402

s = fc.state()
d = s["data"]
ms = fc.models()
ix = fc.fc_index()
HS = fc.HS
WET = [6, 7, 8, 9]
plain = fcst.build(s["raw"], s["src"], s["tgt"], s["drv"], d)
obs = d["pr"][config.RAIN_CELL]


def season_scale(train_ix):
    out = {}
    for k in range(1, 8):
        f = plain["pr"][(k, config.RAIN_CELL)].reindex(train_ix)
        o = obs.shift(-k).reindex(train_ix)
        ok = f.notna() & o.notna()
        wet = (train_ix + pd.Timedelta(days=k)).month.isin(WET)
        out[k] = (float(o[ok & wet].sum() / f[ok & wet].sum()), float(o[ok & ~wet].sum() / f[ok & ~wet].sum()))
    return out


def seasonal_raw(sc):
    r = s["raw"].copy()
    for k in range(1, 8):
        cols = [c for c in r.columns if c[0] == k]
        wet = (r.index + pd.Timedelta(days=k)).month.isin(WET)
        r.loc[wet, cols] = r.loc[wet, cols] * sc[k][0]
        r.loc[~wet, cols] = r.loc[~wet, cols] * sc[k][1]
    return r


flat = fc.scales()
parts_p, parts_c = [], []
for y in fc.YEARS:
    held = ix[ix.year == y]
    f_prod = fcst.build_mixed(s["raw"], s["src"], s["tgt"], s["drv"], d, flat[y], train.SCALED_FROM_H, HS)
    sc = season_scale(ix[ix.year != y])
    scaled = fcst.build(seasonal_raw(sc), s["src"], s["tgt"], s["drv"], d)
    f_cand = dict(plain, by_h={h: scaled for h in HS if h >= train.SCALED_FROM_H})
    parts_p.append(ms[y].point(dict(d, fcst=f_prod), held))
    parts_c.append(ms[y].point(dict(d, fcst=f_cand), held))
    print(y, "flat", {k: round(v, 2) for k, v in flat[y].items()}, "wet/dry", {k: (round(a, 2), round(b, 2)) for k, (a, b) in sc.items()}, flush=True)
P, C = pd.concat(parts_p).sort_index(), pd.concat(parts_c).sort_index()
C.to_parquet(os.path.join(HERE, "scale_season_fc.parquet"))
lines = ["all days:", fc.boot(C, P, hs=(4, 5, 6, 7)).round(4).to_string(), "", "flood days (obs >= 59, Ian):", fc.boot(C, P, subset="hi", hs=(4, 5, 6, 7)).round(4).to_string(),
         "", "low water:", fc.boot(C, P, subset="lo", hs=(4, 5, 6, 7)).round(4).to_string()]
y = fc.targets(P.index)
for name, months in (("June-September issue days", WET), ("October-May issue days", [m for m in range(1, 13) if m not in WET])):
    m = P.index.month.isin(months)
    lines += ["", name + ":", pd.DataFrame({h: {"n": int(m.sum()), "prod": (P[f"h{h}"] - y[f"h{h}"])[m].abs().mean(), "cand": (C[f"h{h}"] - y[f"h{h}"])[m].abs().mean()} for h in (4, 5, 6, 7)}).round(4).to_string()]
noian = (P.index < "2022-09-20") | (P.index > "2022-10-15")
lines += ["", "all days without Ian (2022-09-20..10-15):", pd.DataFrame({h: {"prod": (P[f"h{h}"] - y[f"h{h}"])[noian].abs().mean(), "cand": (C[f"h{h}"] - y[f"h{h}"])[noian].abs().mean()} for h in (4, 5, 6, 7)}).round(4).to_string()]
text = "\n".join(lines)
open(os.path.join(HERE, "scale_season_fc_report.txt"), "w").write(text + "\n")
print(text)
