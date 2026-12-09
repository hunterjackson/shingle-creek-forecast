"""Screen two things the day-1 work (experiments/improve/i1) found but that were never tried beyond day 1:

  A. Loss function. Every stage/flow/lake tree is fitted with squared error; the forecast is scored on absolute error.
     At day 1 the absolute-error (L1) tree was 9 % better than the squared-error one. Stage 1 of the model test plan
     searched tree settings but never the objective.
  B. Anchoring on the issue reading. Day 1 improved 42 % when the tree predicted (day mean - issue reading) and was
     trained only on days that have the reading (2007+). Days 2-3 still use the full-record stage model with the
     reading as an optional feature.

Out-of-fold, 3-year blocks, observed future rain, 1979-2023 (test period untouched). Days 2 and 3 here; A also at 5, 7.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model_test"))
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import mt  # noqa: E402
from shingle import features, fetch, nowcast, spec  # noqa: E402

mt.H = (2, 3, 5, 7)
H = mt.H
D = mt.load()
hist = fetch.load_history("data")
G = nowcast.hours_table(hist["iv"]["gauge"]["stage_ft"])
IX = D["stage"].index
AM = D["stage_am"]
SOFAR = G[list(range(5, 13))].mean(axis=1).reindex(IX)
STAGE = D["stage"]
LP = dict(spec.LGBM_PARAMS, random_state=0, n_jobs=1, verbose=-1)
FEATS = spec.feature_sets()["stage"] + spec.AM_STAGE


def anchored(k):
    import lightgbm as lgb

    _, tr, held = mt.folds(mt.index())[k]
    out = pd.DataFrame(index=held)
    for h in (2, 3):
        X = features.build(D, FEATS, horizon=h)
        X["sofar_d"] = SOFAR - AM
        dy = STAGE.shift(-h) - AM
        base = [c for c in X if c not in spec.AM_STAGE + ["sofar_d"]]
        ok = dy.loc[tr].notna() & X.loc[tr, base].notna().all(axis=1) & AM.loc[tr].notna() & SOFAR.loc[tr].notna()
        for obj in ("regression", "l1"):
            m = lgb.LGBMRegressor(**dict(LP, objective=obj)).fit(X.loc[tr][ok].to_numpy(), dy.loc[tr][ok].to_numpy())
            out[f"anc_{obj}_h{h}"] = AM.loc[held] + m.predict(X.loc[held].to_numpy())
    return out


def score(name, p, ref, ix, h):
    y = STAGE.shift(-h).reindex(ix)
    e, e0 = (p.reindex(ix) - y).abs(), (ref.reindex(ix) - y).abs()
    ok = e.notna() & e0.notna()
    e, e0, yy = e[ok].to_numpy(), e0[ok].to_numpy(), y[ok].to_numpy()
    rng = np.random.default_rng(0)
    m, bl = len(e), 120
    nb = int(np.ceil(m / bl))
    d = np.empty(2000)
    for i in range(2000):
        st = rng.integers(0, m - bl + 1, nb)
        ii = (st[:, None] + np.arange(bl)).ravel()[:m]
        d[i] = e[ii].mean() - e0[ii].mean()
    lo, hi = np.quantile(d, [0.05, 0.95])
    fl, lw = yy >= 59, yy <= mt.LOW
    return {"model": name, "day": h, "n": m, "prod": e0.mean(), "cand": e.mean(), "%": 100 * (e.mean() / e0.mean() - 1), "lo90": lo, "hi90": hi,
            "flood %": 100 * (e[fl].mean() / e0[fl].mean() - 1) if fl.sum() else np.nan, "n flood": int(fl.sum()),
            "low water %": 100 * (e[lw].mean() / e0[lw].mean() - 1) if lw.sum() else np.nan}


if __name__ == "__main__":
    prod = mt.oof("prod_h2357", {})
    l1 = mt.oof("l1_all_h2357", {"lgbm": {"objective": "l1"}})
    hub = mt.oof("huber_all_h2357", {"lgbm": {"objective": "huber", "alpha": 0.3}})
    apath = os.path.join(HERE, "anchored_h23.parquet")
    if os.path.exists(apath):
        A = pd.read_parquet(apath)
    else:
        n = len(mt.folds(mt.index()))
        with ProcessPoolExecutor(8, mp_context=mp.get_context("fork")) as ex:
            A = pd.concat(list(ex.map(anchored, range(n)))).sort_index()
        A.to_parquet(apath)
    pb = mt.blend(prod)
    rows = []
    allix = pb.index
    for h in H:
        rows.append(score("A  L1 everywhere (blend)", mt.blend(l1)[f"h{h}"], pb[f"h{h}"], allix, h))
        rows.append(score("A  L1 stage model + L2 rating model", 0.5 * l1[f"a_h{h}"] + 0.5 * prod[f"b_h{h}"], pb[f"h{h}"], allix, h))
        rows.append(score("A  L2 stage model + L1 rating model", 0.5 * prod[f"a_h{h}"] + 0.5 * l1[f"b_h{h}"], pb[f"h{h}"], allix, h))
        rows.append(score("A  Huber everywhere (blend)", mt.blend(hub)[f"h{h}"], pb[f"h{h}"], allix, h))
    am_ix = A.index[(A.index >= "2007-10-01") & AM.reindex(A.index).notna().to_numpy() & SOFAR.reindex(A.index).notna().to_numpy()]
    for h in (2, 3):
        for obj in ("regression", "l1"):
            a = A[f"anc_{obj}_h{h}"]
            rows.append(score(f"B  anchored tree ({obj}) alone", a, pb[f"h{h}"], am_ix, h))
            rows.append(score(f"B  0.5 anchored ({obj}) + 0.5 rating model", 0.5 * a + 0.5 * prod[f"b_h{h}"], pb[f"h{h}"], am_ix, h))
            rows.append(score(f"B  0.5 anchored ({obj}) + 0.5 production blend", 0.5 * a + 0.5 * pb[f"h{h}"], pb[f"h{h}"], am_ix, h))
        rows.append(score("B  (reference) L1 everywhere, same days", mt.blend(l1)[f"h{h}"], pb[f"h{h}"], am_ix, h))
    out = pd.DataFrame(rows).round(4).sort_values(["day", "model"]).to_string(index=False)
    open(os.path.join(HERE, "l1_anchor_screen_report.txt"), "w").write(out + "\n")
    print(out)
