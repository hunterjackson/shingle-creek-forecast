# Shingle Creek forecast — how to run

```sh
uv run shingle fetch            # update USGS daily, gridMET, DBHYDRO caches in data/
uv run shingle train            # fit models/shingle.pkl on everything up to 8 days ago (~3 min)
uv run shingle predict          # update live inputs, write out/shingle.json, append out/forecast_log.csv
uv run shingle score            # verify logged forecasts (ours vs NWM short-range h1) as observations arrive
uv run shingle update           # refresh all inputs without predicting
uv run shingle site             # write site/data/{forecast,observed,scorecard}.json for the static site
```

In production this all runs on GitHub Actions (see README): `forecast.yml` every 3 h, `train.yml` monthly.
Manual runs: `gh workflow run forecast.yml` / `gh workflow run train.yml`. To publish a locally trained model:
`gh release upload model models/shingle.pkl --clobber`.

Run `predict` once a day after ~13Z (08:00 EST / 09:00 EDT), when the 12Z gauge readings and the MRMS
24 h radar total ending 12Z are published. The forecast is for issue day t = yesterday, and covers t+1 to t+7.
Retrain occasionally (e.g. monthly) so the rating, GR4J and rain-scale corrections stay current.

One-off history pulls (resumable): `fetch.fetch_iv_history`, `fetch.fetch_gefs_history` (GEFSv12 2020-10+),
`fetch.fetch_mrms_history(hour=12)`; see docs/shingle_findings.md for what each source is used for.
These and every source client are async (httpx.AsyncClient on one asyncio event loop, no threads), so from a
script call them as `asyncio.run(fetch.fetch_gefs_history(data_dir))`. `update_inputs` runs all sources at
once and prints how long each took; failed requests are retried as described in `shingle/sources/http.py`.

The forecast job runs every 3 h but the sources are free public services, so `update_inputs` only asks for
what can have changed:

| source | between revision passes | revision pass (at most every 20 h, `REVISE_EVERY`) |
|---|---|---|
| USGS daily, gridMET, DBHYDRO | days after the last cached one; nothing once yesterday is cached | last 10 days again |
| USGS hourly | from the last cached hour | last 3 days again |
| MRMS | only days not cached or empty (files are final once published) | — |
| GEFS | only runs missing or without all 28 forecast hours | — |

When each cache last did its revision pass is kept in `data/<file>.parquet.meta.json` (saved with the rest of
`data/` by the Actions cache). Delete those files to force a revision pass on the next run.

## Live inputs
| input | source | lag handling |
|---|---|---|
| stage/flow daily means | USGS dv | computed from 15-min IV when dv isn't out yet |
| morning reading | USGS IV at 12Z on t+1 | missing → model's missing-value branch |
| Toho / S-61 / S-59 / E. Toho | SFWMD DBHYDRO | last value carried forward ≤3 days |
| past rain | gridMET (4 km) | days after gridMET's last day from MRMS 12Z QPE × radar_scale |
| PET | gridMET | day-of-year climatology for unpublished days |
| forecast rain | GEFSv12 ensemble mean, 00Z run of t+1 | raw for h1–3, per-lead bias-scaled for h4–7 |

## Output (`out/shingle.json`)
`current` (latest 15-min stage + flood category), `flood_stages` (59/60/61/62 ft), `forecast` (7 rows of
date, p10/p50/p90, category of p50 and p90, bias-scaled basin rain in mm), `model` (train_end, what was filled).

## Updates through the day

`pipeline.update_today` (every rerun after the 13:30Z issue) moves day 1 from the hours of the target day seen so far
(`nowcast.apply`) and, for artifacts trained since 2026-12-09, days 2–6 from the surprise against the issued day 1
and the issued path (`nowcast.apply_ahead`, coefficients in `art.meta["nowcast"]["ahead"]`). Any updated row carries
`updated = {hours_seen, issued_p50, through}` in `forecast.json`; `hours_seen` counts hours since midnight EST of
day 1 and runs past 24 after midnight. The forecast log keeps the issued values; `p50_eve` is filled once by the
first run with 20+ hours (01:30Z = 8:30 pm EST) and scored as `eve_mae` (with `eve_issued_mae` on the same days).

