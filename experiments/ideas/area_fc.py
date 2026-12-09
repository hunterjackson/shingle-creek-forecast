"""Forecast mode (issued GEFS, 2020-10..2023, OOF by year) with GR4J on the 282.8 km2 area vs production (466.2).
Mirrors experiments/model_test/fc.py; only the GR4J driver's area changes (recalibrated <= 2021)."""
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model_test"))
import multiprocessing as mp  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import pandas as pd  # noqa: E402

import fc  # noqa: E402
from shingle import config, gr4j_driver, spec  # noqa: E402

base = fc.state()
d0 = base["data"]
w = base["drv"].weights
drv = gr4j_driver.GR4JDriver(w, area_km2=282.8, maxiter=100)
ix_all = fc.all_index()
drv.fit(d0, ix_all[ix_all <= pd.Timestamp(config.TRAIN_END) - pd.Timedelta(days=7)])
print("GR4J 282.8:", drv.params, "NSE", round(drv.score, 3), "| production:", base["drv"].params, flush=True)
D = dict(d0, gr4j=drv.simulate(d0))
S = dict(base, data=D, drv=drv)
fc._S = S  # predict()/scales() use the patched state


def fit_year(y):
    start, end = pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y}-12-31")
    near = ((ix_all < start) & (ix_all >= start - pd.Timedelta(days=7))) | ((ix_all > end) & (ix_all <= end + pd.Timedelta(days=7)))
    return y, spec.build_model(fc.HS).fit(D, ix_all[(ix_all.year != y) & ~near])


if __name__ == "__main__":
    with ProcessPoolExecutor(4, mp_context=mp.get_context("fork")) as ex:
        ms = dict(ex.map(fit_year, fc.YEARS))
    C = fc.predict(S["raw"], fc.scales(), ms)
    P = pd.read_parquet(mt_path) if False else pd.read_parquet(os.path.join(HERE, "..", "model_test", "fc_prod.parquet"))
    C.to_parquet(os.path.join(HERE, "area_fc.parquet"))
    hs = (2, 3, 4, 5, 6, 7)  # day 1 in production is the MorningAnchor, which does not use GR4J
    text = "\n".join(["all days:", fc.boot(C, P, hs=hs).round(4).to_string(), "", "flood days (Ian):", fc.boot(C, P, subset="hi", hs=hs).round(4).to_string(),
                      "", "low water:", fc.boot(C, P, subset="lo", hs=hs).round(4).to_string()])
    open(os.path.join(HERE, "area_fc_report.txt"), "w").write(text + "\n")
    print(text)
