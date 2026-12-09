"""Does the drainage area GR4J uses matter?  USGS says 466.2 km2 (180 mi2); the NLDI/NHDPlus polygon is 282.8 km2.

The area converts observed flow (cfs) to runoff depth (mm/day) for calibration, and simulated depth back to cfs.
With 466.2 the depth is 1.65x smaller, so GR4J must lose water: x2 (exchange) sits at its -10 bound.
Variants calibrated <= 2021 exactly as sims.py (differential evolution, NSE), then run through the production OOF
harness (mt, 3-year blocks, observed rain, 1979-2023). Test period untouched.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "model_test"))
import multiprocessing as mp  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import differential_evolution  # noqa: E402

import mt  # noqa: E402
from shingle import gr4j_driver  # noqa: E402
from shingle.models import gr4j  # noqa: E402

d = mt.load()
w = d["_cells"]["basin_frac"][d["_cells"]["basin_frac"] > 0].to_dict()
P, E = gr4j_driver.GR4JDriver(w)._inputs(d)
ok = P.notna() & E.notna()
P, E = P[ok], E[ok]
cal = P.index <= "2021-12-31"
WU = 365
WIDE = [(1.0, 2500.0), (-40.0, 5.0), (5.0, 2000.0), (0.5, 10.0)]
VARIANTS = {"area466": (466.2, gr4j.BOUNDS), "area283": (282.8, gr4j.BOUNDS), "area283_wide": (282.8, WIDE), "area375": (375.0, gr4j.BOUNDS)}


def calib(name):
    area, bounds = VARIANTS[name]
    q = pd.Series(gr4j.cfs_to_mm_day(d["q"], area)).reindex(P.index).interpolate(limit_direction="both")
    Pc, Ec, Oc = P[cal].to_numpy(), E[cal].to_numpy(), q[cal].to_numpy()
    f = lambda x: -gr4j.nse(gr4j.run(Pc, Ec, gr4j.Params(*x))["q"][WU:], Oc[WU:])
    t = time.time()
    r = differential_evolution(f, bounds, seed=0, maxiter=150, tol=1e-7, polish=True)
    o = gr4j.run(P.to_numpy(), E.to_numpy(), gr4j.Params(*r.x))
    sim = pd.DataFrame({"q": gr4j.mm_day_to_cfs(o["q"], area), "s": o["s"], "r": o["r"]}, index=P.index).reindex(d["stage"].index)
    sim.to_parquet(mt.SIM_DIR + f"{name}.parquet")
    ix = d["stage"].index
    obs, s = d["q"].reindex(ix).to_numpy(), sim["q"].to_numpy()
    tr, val = (ix >= "1980-01-01") & (ix <= "2021-12-31"), (ix >= "2022-01-01") & (ix <= "2023-12-31")
    return name, {"area": area, "params": [round(float(v), 2) for v in r.x], "at_bound": [bool(np.isclose(v, b[0]) or np.isclose(v, b[1])) for v, b in zip(r.x, bounds)],
                  "nse_cal": round(gr4j.nse(s[tr], obs[tr]), 3), "nse_val": round(gr4j.nse(s[val], obs[val]), 3),
                  "lognse_val": round(gr4j.nse(np.log(s[val] + 1), np.log(obs[val] + 1)), 3), "secs": round(time.time() - t)}


if __name__ == "__main__":
    os.makedirs(mt.SIM_DIR, exist_ok=True)
    with ProcessPoolExecutor(len(VARIANTS), mp_context=mp.get_context("fork")) as ex:
        info = dict(ex.map(calib, list(VARIANTS)))
    for k, v in info.items():
        print(k, v, flush=True)
    lines = ["GR4J calibration (<= 2021):"] + [f"  {k}: {v}" for k, v in info.items()] + [""]
    prod = mt.blend(mt.oof("prod_s0", {}))
    for name in VARIANTS:
        p = mt.blend(mt.oof(f"sim_{name}", {"sim": name}))
        lines += [f"{name} vs production (cached GR4J, area 466.2), all days:", mt.boot_diff(p, prod).round(4).to_string(),
                  "  flood days:", mt.boot_diff(p, prod, subset="hi").round(4).to_string(),
                  "  low water:", mt.boot_diff(p, prod, subset="lo").round(4).to_string(), ""]
    text = "\n".join(lines)
    open(os.path.join(HERE, "area_screen_report.txt"), "w").write(text + "\n")
    print(text)
