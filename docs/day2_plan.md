# Plan: drainage area, anchored day 2, same-day updates for days 2–7

Written 2026-12-09. **Outcome (same day): built and tested; only C adopted.** A and B passed their 2020–23 gates
but failed the one test-period look (B's day-2 gain fell from 10 % to 1 %; A made low water worse at days 5–6); C
needed a coverage-keeping shrink and a day 2–6 limit, then held on the test period too. Details in
`shingle_findings.md` (2026-12-09, "day-2 plan built and tested"). Evidence for each item is in `shingle_findings.md` (2026-12-09) and
`experiments/ideas/`. Rules as before: failing test first, then code; decisions on out-of-fold 1979–2023 and
forecast-mode 2020-10..2023 only; the 2024+ period gets one look, for one frozen candidate, at the end.

## What changes

| # | Change | Affects | Evidence so far | Still to prove |
|---|---|---|---|---|
| A | GR4J uses 282.8 km² instead of 466.2 km² | Days 2–7 (GR4J inputs) | Exchange parameter comes off its limit; flow fit 2022–23 .45 → .68; forecast mode day 4 −3.1 %, day 5 −1.7 %, others within noise | Nothing; tested in both harnesses |
| B | Day 2 anchored on the morning reading; day 3 half-anchored | Days 2–3 as issued (the scored forecast) | Observed rain 2007–2023: day 2 −10 %, day 3 −5.6 %, floods and low water not worse | Forecast mode with issued rain; anchor weight at day 2 |
| C | Days 2–7 updated through the day from gauge readings | Days 2–7 as shown after the morning issue | Forecast mode: day 2 −18 % at 5:30 pm, −49 % at 11:30 pm; day 3 −7 % / −21 % | Re-measure on top of B; the range after an update; the hours after midnight |

Order: A, then B, then C. Each is fitted on the output of the one before (B's trees read GR4J; C's coefficients are
fitted on B's forecasts), so they are built and measured in that order and go live with **one retrain**.

## A. Drainage area

- `config.GR4J_AREA_KM2 = 282.8`, labelled in the code as an *effective* area chosen by fit (not the basin's surveyed
  size); `train.train` passes it to `GR4JDriver`. The driver's own default stays, so nothing else moves.
- The rain-weighting polygon does not change (same cells; gridMET cells are near-identical).
- Tests: `train.train` builds its driver with the configured area; an artifact saved with the old area still predicts
  (the area is stored on the pickled driver, so the released model is unaffected until the retrain).
- No separate gate: measured already (forecast mode within −3 %..+1 % at every day). It is a tuning choice, not a
  correction: the water balance favours 466 km² (29 % of rain leaves as flow vs 48 %). Decided 2026-12-09: use 282.8
  as an effective area. Reported again as part of the combined check below.

## B. Anchored day 2 and day 3

**Design**
- `MorningAnchor` takes a horizon `h` (now fixed at 1): target `stage(t+h) − issue reading`, features built for
  horizon `h`, absolute-error loss, trained on days with the morning reading (2007+). Same inputs as day 1
  (stage features, morning readings, midnight–8 am mean, rates of rise).
- `Blend` takes `anchors = {h: (model, weight)}` in place of `day1`: `weight × anchor + (1 − weight) × blend`. Day 1
  stays at weight 1. A day without a morning reading falls back to the plain blend, as now. Old pickles keep loading.
- The likely range needs no new code: it is calibrated on the out-of-fold forecasts of whatever `spec.build_model`
  returns.

**Test before building into production** (`experiments/ideas/anchor_fc.py`, forecast mode, issued GEFS, out-of-fold by year)

Two candidates, fixed now:

| | Day 2 | Day 3 |
|---|---|---|
| B1 | anchor alone | 0.5 anchor + 0.5 blend |
| B2 | 0.5 anchor + 0.5 blend | 0.5 anchor + 0.5 blend |

Gate, against production on the same days:
1. Day 2 MAE at least 5 % better, 90 % interval excluding zero.
2. Day 3 not worse; flood days (Ian) and low water not worse at days 2–3.
3. Range coverage at days 2–3 stays within 77–83 %.

If both pass, take the lower day-2 MAE; within 1 % of each other, take B2 (it keeps the rating model, which is the
part that can go above the flood levels in training). If neither passes, B is dropped and C is built on A alone.

## C. Same-day updates for days 2–7

**Design**
- `nowcast.fit_ahead(preds, hourly, stage)`: for each day ahead h = 2..7 and each rerun time, two coefficients on
  - today's mean so far minus the issued day-1 forecast, and
  - the latest reading minus the issued path at that hour (straight line between the issued daily values),
  plus a shrink factor for the range (spread of the updated error over the spread of the issued error, capped at 1).
  Fitted in `train.train` on the forecast-mode out-of-fold forecasts, next to the existing day-1 fit, and stored in
  `art.meta["nowcast"]["ahead"]`.
- Rerun times: 16:30Z through 10:30Z the next day. The screen stopped at 04:30Z; the two runs after midnight EST
  (07:30Z, 10:30Z) see the start of day 2 and are added, since day 2 is "today" for anyone looking then.
- `pipeline.update_today` applies it to days 2–7: move p10/p50/p90 by the same amount, scale the width by the shrink
  factor, and mark the row `updated` with the issued value, exactly as day 1 does. No coefficients (old artifact) or
  missing recent hours: no change.
- A run time where the update does not beat the frozen forecast in the fit (the 11:30 am run in the screen) gets
  zero coefficients, so the forecast is left alone until the update is worth something.
- The forecast log keeps the issued values. The site already prints "updated …, issued …" for any row that carries
  `updated`, in the table and the chart tooltip, so only the how-it-works text changes.

**Test** (`experiments/ideas/refresh_fc.py`: the screen rerun on top of A + B, all seven run times)

Gate, against the frozen forecast:
1. Day 2 at the 5:30 pm EST run at least 10 % better, interval excluding zero.
2. No day and run time significantly worse; Ian's flood days not worse at days 2–3.
3. Coverage of the updated range within 77–83 % at days 2–3.

**Scoring it going forward (one addition; drop it if not wanted).** The track record scores the morning issue, so C would
never show there. Add `p50_eve` to the forecast log, filled once by the 01:30Z run (8:30 pm EST), and a second
"after the evening update" column in the track-record table. This is the only untouched evidence C will ever get.

## Combined check and release

1. Forecast mode with A + B (+ C's update at 5:30 pm and 8:30 pm) against production: per-day MAE, flood days, low water,
   coverage. Recorded in `shingle_findings.md`.
2. One look at 2024-01 onward for that single configuration, script committed before it is run. Reported, and adopted
   if day 2 is better and no day or subset is clearly worse. (This period has been looked at before, so the live
   track record afterwards is the real judge.)
3. Push the code. It must run unchanged with the currently released model, because the forecast job fires every
   3 hours: every new piece falls back to today's behaviour when the artifact lacks it.
4. Run the train workflow by hand; check the next forecast run, the site table and the JSON.
5. Update how-it-works, `shingle_usage.md` (the `updated` field now appears on any day) and the findings log.

## What could go wrong

- **B in floods.** The anchored trees see 36 flood days (2007+) and cannot predict above what they were trained on;
  that is why day 3 is half-weight and why B2 is preferred on a tie.
- **C and the range.** Shifting the range is simple; whether it stays calibrated is not known until gate 3.
- **C on a rain bust.** If rain forecast for this afternoon has not fallen yet, the update pulls tomorrow down; if it
  then falls in the evening, the 8:30 pm run pulls it back up. The path moves more during the day than it does now.
- **A is a judgement about the basin.** 282.8 km² is the NHDPlus outline; USGS publishes 466.2. The choice rests on
  GR4J's fit, not on a survey of what drains to the gauge.

## Size

A: about an hour. B: half a day including the forecast-mode test. C: up to a day (fit, pipeline, after-midnight
runs, log column, site text). Retrain and checks: an hour.
