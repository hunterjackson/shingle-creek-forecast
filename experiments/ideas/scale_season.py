"""Is the GEFS under-forecast of rain (the per-lead scale, ~1.4, applied for days 4-7) the same all year?

T4 (docs/divergence_test_plan.md) left open that the flat scale costs 25-50 % on low-water days at days 4-7.
Rain-only check, no stage data: observed / forecast rain at the model cell by lead and season, 2020-10..2023-12.
"""
import numpy as np
import pandas as pd

from shingle import config, fetch, grid
from shingle.sources import gefs
from shingle.sources.gridmet import cells_from_columns

hist = fetch.load_history("data")
raw = gefs.daily_leads(fetch.load_gefs("data")).loc["2020-10-01":"2023-12-31"]
src = cells_from_columns(raw.columns.get_level_values(1).unique())
tgt = hist["cells"].loc[[config.RAIN_CELL]]
w = grid.bilinear_weights(tgt, src)
obs = hist["pr"][config.RAIN_CELL]
stage = hist["gauge"]["stage_ft"]
SEASONS = {"dry Nov-Apr": [11, 12, 1, 2, 3, 4], "May": [5], "wet Jun-Sep": [6, 7, 8, 9], "Oct": [10]}
rows = []
for k in range(1, 8):
    fc = grid.apply_weights(raw[k], w)[config.RAIN_CELL]
    ob = obs.shift(-k).reindex(fc.index)
    ok = fc.notna() & ob.notna()
    fc, ob = fc[ok], ob[ok]
    r = {"lead": k, "all": ob.sum() / fc.sum()}
    for name, months in SEASONS.items():
        m = fc.index.month.isin(months)
        r[name] = ob[m].sum() / fc[m].sum()
    for y in (2021, 2022, 2023):
        for name in ("dry Nov-Apr", "wet Jun-Sep"):
            m = fc.index.month.isin(SEASONS[name]) & (fc.index.year == y)
            r[f"{name[:3]} {y}"] = ob[m].sum() / fc[m].sum()
    low = (stage.reindex(fc.index) <= 52.48).to_numpy()
    r["low water at issue"] = ob[low].sum() / fc[low].sum()
    r["n low"] = int(low.sum())
    # by forecast amount
    for a, b in [(0, 2), (2, 10), (10, 999)]:
        m = (fc >= a) & (fc < b)
        r[f"fc {a}-{b} mm"] = ob[m].sum() / fc[m].sum()
    rows.append(r)
out = pd.DataFrame(rows).set_index("lead").round(2).T.to_string()
open("experiments/ideas/scale_season_report.txt", "w").write(out + "\n")
print(out)
