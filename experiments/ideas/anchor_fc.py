"""docs/day2_plan.md B: anchored day 2 / day 3 in forecast mode (issued GEFS, 2020-10..2023, out-of-fold by year),
on top of A (GR4J on 282.8 km2). Candidates fixed in the plan before running:
    B1  day 2 = anchor alone,              day 3 = 0.5 anchor + 0.5 blend
    B2  day 2 = 0.5 anchor + 0.5 blend,    day 3 = 0.5 anchor + 0.5 blend
Gate, against production (current spec on GR4J 466.2 km2: model_test/fc_prod_v2_466.2.parquet) on the same days:
    1. day 2 MAE >= 5 % better, 90 % interval excluding zero
    2. day 3 not worse; flood days (>= 59 ft, Ian) and low water not worse at days 2-3
    3. range coverage at days 2-3 within 77-83 %
Coverage here is a proxy: leave-one-year-out binned conformal bands (|p50 - stage| bins, the BinnedConformal used
for day 1) on each candidate's forecast-mode residuals, the same for production. Production's days 2-3 bands are
learned-width + wet-day bands fitted in train.train; those are recalibrated on whatever the model returns.
Anchors use the day-1 anchor's inputs (spec stage features + morning readings + midnight-8 am mean + rates of rise).
Test period (2024+) not used.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model_test"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import fc  # noqa: E402
from shingle import fcst, spec, train  # noqa: E402
from shingle.evaluate import BinnedConformal  # noqa: E402
from shingle.models import anchor  # noqa: E402

fc.set_area(282.8)
S = fc.state()
D = S["data"]
MT = os.path.join(HERE, "..", "model_test")
FEATS = spec.feature_sets()["stage"] + spec.AM_STAGE + spec.DAY1_EXTRA
OUT = os.path.join(HERE, "anchor_fc.parquet")


def anchors_fc() -> pd.DataFrame:
    ix_all = fc.all_index()
    sc = fc.scales()
    idx = fc.fc_index()
    parts = []
    for y in fc.YEARS:
        held = idx[idx.year == y]
        start, end = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y}-12-31")
        near = ((ix_all < start) & (ix_all >= start - pd.Timedelta(days=7))) | ((ix_all > end) & (ix_all <= end + pd.Timedelta(days=7)))
        tr = ix_all[(ix_all.year != y) & ~near]
        f = fcst.build_mixed(S["raw"], S["src"], S["tgt"], S["drv"], D, sc[y], train.SCALED_FROM_H, fc.HS)
        dd = dict(D, fcst=f)
        out = pd.DataFrame(index=held)
        for h in (2, 3):
            m = anchor.MorningAnchor(FEATS, lgbm_params=spec.LGBM_PARAMS, h=h).fit(D, tr)
            out[f"a{h}"] = m.point(dd, held)[f"h{h}"]
            print(f"year {y} day {h}: n_train {m.n_train}", flush=True)
        parts.append(out)
    return pd.concat(parts).sort_index()


def coverage(p: pd.DataFrame, hs=(2, 3)) -> dict:
    y = fc.targets(p.index)
    st = D["stage"].reindex(p.index)
    out = {}
    for h in hs:
        r = y[f"h{h}"] - p[f"h{h}"]
        s = (p[f"h{h}"] - st).abs()
        inside = []
        for yr in fc.YEARS:
            te = p.index.year == yr
            ok = r.notna().to_numpy()
            b = BinnedConformal.fit(r[~te & ok], s[~te & ok], 5, 0.8)
            lo, hi = b.offsets(s[te & ok])
            rr = r[te & ok].to_numpy()
            inside.append((rr >= lo) & (rr <= hi))
        out[h] = 100 * np.concatenate(inside).mean()
    return out


if __name__ == "__main__":
    A = pd.read_parquet(OUT) if os.path.exists(OUT) else anchors_fc()
    A.to_parquet(OUT)
    P = pd.read_parquet(os.path.join(MT, "fc_prod_v2_466.2.parquet"))
    Aonly = pd.read_parquet(os.path.join(MT, "fc_prod_v2_282.8.parquet"))  # A: current spec on the 282.8 km2 GR4J
    ix = Aonly.index.intersection(P.index).intersection(A.index)
    P, Aonly, A = P.loc[ix], Aonly.loc[ix], A.loc[ix]
    print(f"days {len(ix)}; anchor missing (no morning reading): day 2 {int(A['a2'].isna().sum())}, day 3 {int(A['a3'].isna().sum())}")

    def cand(w2, w3):
        c = Aonly.copy()
        c["h2"] = (w2 * A["a2"] + (1 - w2) * Aonly["h2"]).fillna(Aonly["h2"])
        c["h3"] = (w3 * A["a3"] + (1 - w3) * Aonly["h3"]).fillna(Aonly["h3"])
        return c

    C = {"A only": Aonly, "B1 (A + anchor 1.0 / 0.5)": cand(1.0, 0.5), "B2 (A + anchor 0.5 / 0.5)": cand(0.5, 0.5)}
    lines = []
    hs = (2, 3)
    lines.append("A only, every day (282.8 vs 466.2 km2, current spec):\n" + fc.boot(Aonly, P).round(4).to_string())
    cov_p = coverage(P)
    lines.append(f"production coverage (proxy) days 2/3: {cov_p[2]:.1f} / {cov_p[3]:.1f} %")
    for name, c in C.items():
        cov = coverage(c)
        lines += ["", f"=== {name} vs production", f"coverage (proxy) days 2/3: {cov[2]:.1f} / {cov[3]:.1f} %",
                  "all days:", fc.boot(c, P, hs=hs).round(4).to_string(),
                  "flood days (>= 59 ft):", fc.boot(c, P, subset="hi", hs=hs).round(4).to_string(),
                  "low water:", fc.boot(c, P, subset="lo", hs=hs).round(4).to_string()]
    text = "\n".join(lines)
    open(os.path.join(HERE, "anchor_fc_report.txt"), "w").write(text + "\n")
    print(text)
