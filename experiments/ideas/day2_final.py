"""ONE-SHOT look at the test period (2024-01-01 .. last observed day - 7) for the single configuration frozen from
docs/day2_plan.md on 2020-23: A (GR4J 282.8 km2) + B (CHOICE below) + C (same-day updates of days 2-7).
Committed before it is run; run once.

Production: current spec on GR4J 466.2 km2. Both point models are fit on <= 2023-12-31 (7-day gap), GR4J calibrated
<= 2021 (harness convention), per-lead GEFS scale fitted on 2020-10..2023, GEFS raw h1-3 / scaled h4-7 (as
experiments/divergence/t2_final.py). C's coefficients are fitted on the candidate's 2020-10..2023 forecast-mode
out-of-fold forecasts (refresh_fc.candidate) with the coverage-keeping shrink on the proxy bands, days 2-6
(nowcast.AHEAD_DAYS), and applied at the 5:30 pm and 8:30 pm EST runs.
Coverage: binned conformal bands calibrated on each model's 2020-10..2023 forecast-mode OOF residuals (proxy, as
anchor_fc.py); C's updated band is shifted and scaled by its shrink factor.
Adopted if day 2 is better and no day or subset is clearly worse (90 % interval wholly above zero by > 2 %).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model_test"))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import fc  # noqa: E402
import refresh_fc  # noqa: E402
from shingle import config, fcst, fetch, nowcast, spec, train  # noqa: E402
from shingle.evaluate import BinnedConformal  # noqa: E402
from shingle.models import anchor  # noqa: E402

CHOICE = "B2"  # frozen: passed its gate, tie rule (experiments/ideas/anchor_fc_report.txt)
RUNS = {21: "5:30 pm", 24: "8:30 pm"}
MT = os.path.join(HERE, "..", "model_test")


def fit_and_predict(area: float, with_anchors: bool):
    fc.set_area(area)
    s = fc.state()
    d = s["data"]
    st = d["stage"]
    ix_all = st.dropna().index
    tr = ix_all[ix_all <= pd.Timestamp(config.VAL_END) - pd.Timedelta(days=7)]
    m = spec.build_model(fc.HS).fit(d, tr)
    plain = fcst.build(s["raw"], s["src"], s["tgt"], s["drv"], d)
    scale = fcst.fit_scale(plain["pr"], d["pr"], config.RAIN_CELL, fc.fc_index())
    dfc = dict(d, fcst=fcst.build_mixed(s["raw"], s["src"], s["tgt"], s["drv"], d, scale, train.SCALED_FROM_H, fc.HS))
    issued = s["raw"].dropna(how="all").index
    end = st.dropna().index.max() - pd.Timedelta(days=7)
    te = ix_all[(ix_all >= pd.Timestamp("2024-01-01")) & (ix_all <= end) & ix_all.isin(issued)]
    p = m.point(dfc, te)
    if with_anchors:
        feats = spec.feature_sets()["stage"] + spec.AM_STAGE + spec.DAY1_EXTRA
        w2, w3 = refresh_fc.W[CHOICE]
        for h, w in ((2, w2), (3, w3)):
            if w > 0:
                a = anchor.MorningAnchor(feats, lgbm_params=spec.LGBM_PARAMS, h=h).fit(d, tr).point(dfc, te)[f"h{h}"]
                p[f"h{h}"] = (w * a + (1 - w) * p[f"h{h}"]).fillna(p[f"h{h}"])
    return p, st


def band_offsets(cal: pd.DataFrame, test: pd.DataFrame, st: pd.Series, h: int):
    y = st.shift(-h)
    r = (y.reindex(cal.index) - cal[f"h{h}"])
    s = (cal[f"h{h}"] - st.reindex(cal.index)).abs()
    ok = r.notna()
    b = BinnedConformal.fit(r[ok], s[ok], 5, 0.8)
    lo, hi = b.offsets((test[f"h{h}"] - st.reindex(test.index)).abs())
    return pd.Series(lo, index=test.index), pd.Series(hi, index=test.index)


if __name__ == "__main__":
    assert CHOICE in refresh_fc.W, "freeze CHOICE before running"
    P, st = fit_and_predict(466.2, False)
    C, _ = fit_and_predict(282.8, True)
    ix = P.index.intersection(C.index)
    P, C = P.loc[ix], C.loc[ix]
    fc.set_area(282.8)
    hs = (1, 2, 3, 4, 5, 6, 7)
    lines = [f"test period {ix.min().date()} .. {ix.max().date()}, {len(ix)} issue days; candidate A + {CHOICE} (+ C below)", "",
             "issued forecast, all days:", fc.boot(C, P, hs=hs).round(4).to_string(),
             "flood days (>= 59 ft):", fc.boot(C, P, subset="hi", hs=hs).round(4).to_string(),
             "low water:", fc.boot(C, P, subset="lo", hs=hs).round(4).to_string(), ""]
    cal_p = pd.read_parquet(os.path.join(MT, "fc_prod_v2_466.2.parquet"))
    cal_c = refresh_fc.candidate(CHOICE)
    for h in (2, 3):
        y = st.shift(-h).reindex(ix)
        cov = {}
        for name, cal, test in (("production", cal_p, P), ("candidate", cal_c, C)):
            lo, hi = band_offsets(cal, test, st, h)
            r = y - test[f"h{h}"]
            ok = r.notna()
            cov[name] = 100 * ((r[ok] >= lo[ok]) & (r[ok] <= hi[ok])).mean()
        lines.append(f"coverage (proxy) day {h}: production {cov['production']:.1f} %, candidate {cov['candidate']:.1f} %")
    hourly = fetch.load_history("data")["iv"]["gauge"]["stage_ft"]
    B = refresh_fc.bands(cal_c, st, nowcast.AHEAD_DAYS)
    offs = tuple(pd.DataFrame({f"h{h}": B[h][i] for h in nowcast.AHEAD_DAYS}) for i in (0, 1))
    na = nowcast.fit_ahead(cal_c, hourly, st, hs=nowcast.AHEAD_DAYS, offsets=offs)
    G = nowcast.hours_wide(hourly, max(RUNS)).reindex(ix)
    rows = []
    for Cut, clock in RUNS.items():
        g = G[list(range(nowcast.FIRST, Cut + 1))]
        usable = (g.isna().sum(axis=1) <= 2) & g.iloc[:, -3:].notna().any(axis=1)
        f1, f2 = nowcast._surprises(g, C["h1"], C["h2"])
        for h in nowcast.AHEAD_DAYS:
            co = na["h"][h]
            b1, b2, k = (float(np.interp(Cut, na["cut"], co[key])) for key in ("b1", "b2", "shrink"))
            upd = C[f"h{h}"] + b1 * f1 + b2 * f2
            y = st.shift(-h).reindex(ix)
            ok = usable & y.notna() & upd.notna()
            e0, e1, ep = ((C.loc[ok, f"h{h}"] - y[ok]).abs(), (upd[ok] - y[ok]).abs(), (P.loc[ok, f"h{h}"] - y[ok]).abs())
            lo90, hi90 = refresh_fc.boot(e1.to_numpy(), e0.to_numpy())
            r = {"day": h, "EST": clock, "n": int(ok.sum()), "production": ep.mean(), "cand frozen": e0.mean(), "cand updated": e1.mean(),
                 "% vs frozen": 100 * (e1.mean() / e0.mean() - 1), "lo90": lo90, "hi90": hi90, "% vs production": 100 * (e1.mean() / ep.mean() - 1)}
            if h in (2, 3):
                lo, hi = band_offsets(cal_c, C, st, h)
                res = (y[ok] - upd[ok])
                r["cov upd"] = 100 * ((res >= k * lo[ok]) & (res <= k * hi[ok])).mean()
            rows.append(r)
    lines += ["", "C: same-day updates on the candidate (coefficients fitted on 2020-10..2023):", pd.DataFrame(rows).round(4).to_string(index=False)]
    text = "\n".join(lines)
    open(os.path.join(HERE, "day2_final_report.txt"), "w").write(text + "\n")
    print(text)
