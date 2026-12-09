"""Hourly 10 m wind over Lake Tohopekaliga from the Open-Meteo archive (ERA5), UTC, m/s.

One point at the lake centre: this is a screen for wind set-up of the lake (docs/shingle_findings.md, 2026-12-09),
so synoptic-scale wind is enough. Saved to cache/wind_hourly.parquet (u, v = wind blowing toward east / north).
"""
import os
import sys
import time

import httpx
import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "wind_hourly.parquet")
URL = "https://archive-api.open-meteo.com/v1/archive"
LAT, LON = 28.21, -81.39  # middle of the lake


def fetch(start: str, end: str) -> pd.DataFrame:
    p = {"latitude": LAT, "longitude": LON, "start_date": start, "end_date": end, "hourly": "wind_speed_10m,wind_direction_10m",
         "wind_speed_unit": "ms", "timezone": "UTC"}
    for attempt in range(5):
        r = httpx.get(URL, params=p, timeout=180)
        if r.status_code == 200:
            break
        time.sleep(10 * (attempt + 1))
    r.raise_for_status()
    h = r.json()["hourly"]
    spd = np.array([np.nan if v is None else v for v in h["wind_speed_10m"]], float)
    d = np.deg2rad(np.array([np.nan if v is None else v for v in h["wind_direction_10m"]], float))  # direction the wind comes FROM
    return pd.DataFrame({"speed": spd, "u": -spd * np.sin(d), "v": -spd * np.cos(d)}, index=pd.DatetimeIndex(pd.to_datetime(h["time"]), name="time"))


if __name__ == "__main__":
    y0, y1 = int(sys.argv[1]), int(sys.argv[2])
    parts = []
    for y in range(y0, y1 + 1, 5):
        parts.append(fetch(f"{y}-01-01", f"{min(y + 4, y1)}-12-31"))
        print(y, len(parts[-1]), flush=True)
        time.sleep(2)
    df = pd.concat(parts)
    df.to_parquet(OUT)
    print(df.shape, df.index.min(), df.index.max(), df.isna().sum().to_dict(), df.speed.describe().round(2).to_dict())
