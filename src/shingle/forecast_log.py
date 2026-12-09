"""Running log of issued forecasts (ours + NWM where available) and their verification.

NWPS only serves the NWM short-range (18 h) series for our reach (medium/long range
come back empty), so NWM is logged for h1 only, converted to stage with our rating.

The forecast job reruns every 3 h until the next issue day. The log keeps the first forecast logged for an issue
day (the one issued at ~13:30Z); later runs only fill values that were missing (an input absent at issue, or the
NWM value). Before 2026-11-26 every rerun overwrote the row (docs/project_review.md, items 2 and 3).

p50_eve: the forecast as shown after the evening update (the first run with >= EVE_HOURS hours of readings since
midnight EST of day 1, i.e. the 01:30Z run = 8:30 pm EST), logged once, so the same-day updates of days 2-7
(docs/day2_plan.md C) get a scored record of their own. Logs written before it have no such column.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

COLUMNS = ["issue_day", "h", "date", "p10", "p50", "p90", "nwm_p50", "p50_eve"]
EVE_HOURS = 20  # 05Z..00Z: readings through 8 pm EST


def _read(path) -> pd.DataFrame:
    return pd.read_csv(path).reindex(columns=COLUMNS)


def append(path, doc: dict, nwm_stage_h1: float | None = None) -> pd.DataFrame:
    path = Path(path)
    rows = []
    for h, r in enumerate(doc["forecast"], start=1):
        rows.append({"issue_day": doc["issue_day"], "h": h, "date": r["date"], "p10": r["p10"], "p50": r["p50"], "p90": r["p90"],
                     "nwm_p50": nwm_stage_h1 if h == 1 else None, "p50_eve": None})
    new = pd.DataFrame(rows, columns=COLUMNS)
    if path.exists():
        old = _read(path)
        same = old[old["issue_day"] == doc["issue_day"]].set_index("h")
        if len(same):
            new = new.set_index("h")
            keep = same.reindex(new.index)
            have = keep["p50"].notna()
            for c in ("date", "p10", "p50", "p90"):
                new[c] = new[c].astype(object).where(~have, keep[c])
            new["nwm_p50"] = keep["nwm_p50"].where(keep["nwm_p50"].notna(), new["nwm_p50"])
            new["p50_eve"] = keep["p50_eve"]
            new = new.reset_index()[COLUMNS]
        old = old[old["issue_day"] != doc["issue_day"]]
        new = pd.concat([old, new], ignore_index=True)
    new = new.sort_values(["issue_day", "h"]).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new


def record_evening(path, doc: dict) -> pd.DataFrame | None:
    """Log the forecast as now shown (after the same-day updates) as p50_eve for the issue day's rows, once the
    updates have seen EVE_HOURS hours; the first such run wins."""
    path = Path(path)
    hours = max((r.get("updated", {}).get("hours_seen", 0) for r in doc["forecast"]), default=0)
    if hours < EVE_HOURS or not path.exists():
        return None
    log = _read(path)
    for h, r in enumerate(doc["forecast"], start=1):
        m = (log["issue_day"] == doc["issue_day"]) & (log["h"] == h) & log["p50_eve"].isna()
        log.loc[m, "p50_eve"] = r.get("p50")
    log.to_csv(path, index=False)
    return log


def score(path, observed: pd.Series) -> pd.DataFrame:
    """Per-horizon MAE / bias / 80 % coverage of our forecasts and NWM (h1) against observed daily stage;
    eve_mae for the forecast after the evening update."""
    return score_frame(_read(path), observed)


def score_frame(log: pd.DataFrame, observed: pd.Series) -> pd.DataFrame:
    log = log.reindex(columns=COLUMNS).copy()
    log["date"] = pd.to_datetime(log["date"])
    log["obs"] = log["date"].map(observed)
    log = log.dropna(subset=["obs", "p50"])
    err = log["p50"] - log["obs"]
    nerr = log["nwm_p50"] - log["obs"]
    g = pd.DataFrame({"h": log["h"], "err": err, "abs": err.abs(), "nabs": nerr.abs(), "eabs": (log["p50_eve"] - log["obs"]).abs(),
                      "iabs": err.abs().where(log["p50_eve"].notna()),
                      "cov": ((log["obs"] >= log["p10"]) & (log["obs"] <= log["p90"])).astype(float)})
    out = g.groupby("h").agg(n=("err", "size"), mae=("abs", "mean"), bias=("err", "mean"), cov80=("cov", "mean"), nwm_mae=("nabs", "mean"), eve_mae=("eabs", "mean"),
                                    eve_n=("eabs", "count"), eve_issued_mae=("iabs", "mean"))
    return out
