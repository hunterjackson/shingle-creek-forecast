# Shingle Creek forecast — data & modeling findings log

Running log of facts discovered while building the SHIF1 forecast. Newest at bottom.

## 2026-11-20 — data sources
- NWPS: SHIF1 has no NWS forecast (`fcst_not_current`). Flood stages 59/60/61/62 ft.
  Record crest 64.21 ft 2022-10-01 (Ian); 62.33 ft 2017-09 (Irma); 60.61 ft 2024-10 (Milton).
- Open-Meteo ERA5-Land archive returns **null precipitation** here → historical rain/ET from
  **gridMET** (4 km, 1979+). Reanalysis rain is far lower than gridMET in big events
  (Milton 10-09: ~70 mm reanalysis vs 150–290 mm gridMET) → forecast rain will need bias
  correction against gridMET climatology.
- NWM via NWPS: medium_range came back empty for our reach on 2026-11-20; short/long range ok.
- NWM v3 retrospective zarr: one reach 2015–2023 ≈ 700 MB of chunk reads.

## 2026-11-20 — first full fetch (1979-01-01 .. 2026-11-19)
- Campbell 02264495: discharge complete every day (USGS estimates gaps); **stage missing
  855 days** (worst 1987–1999). Stage mean 54.24, min 49.65, max 64.15 (daily mean).
- **Annual minimum stage ≈ 52.0 ft almost every year** (only 1979 50.2, 1987 50.6, 2004 49.6
  dip lower — likely Lake Toho drawdown years). Strong sign that the Toho level sets the
  low-water floor at Campbell via backwater → lake data is essential for low-water skill.
- Upstream 02263800 stage is on a local datum (3.6–11.4 ft); discharge mean 106 cfs vs 207 at
  Campbell.
- gridMET: 88 cells (11×8), no NaNs, basin-mean annual rain ~1350 mm (885–1844), ET0 ~1570 mm.
  31 cells touch the basin, 14 are >50 % inside.

## 2026-11-20 — first relevance analysis (gridMET, train ≤2015)
- Daily stage response: cross-correlation of every in-basin cell's rain with Δstage peaks at
  **lag 1 day** (r≈0.55) — at daily resolution the gauge responds within ~1 day.
- Greedy partial-corr selection (controls stage, dstage_1/3, log_q, log_q_up forced first):
  the first rain feature is always the cell just NE of the gauge (28.2750,-81.4333) —
  pr_past1 at h=1 (partial r .35), pr_next3/pr_next7 at h=3/7 (partial r .38/.41).
  After that, gains are tiny (partial r ≤ .16) and picks are scattered, often outside the basin.
- **gridMET is too spatially smooth for cell-level selection:** in-basin daily rain pairwise
  corr median 0.96 (min 0.86); still 0.96 at 10 km and 0.82 at 50 km separation; in-basin and
  out-of-basin cells score identically (mean Spearman 0.361 each); one redundancy cluster at
  r≥0.9, only 14 even at r≥0.99. Real Florida convective rain decorrelates over a few km, so
  this is a smoothing artifact of the product (daily timing from ~12 km NLDAS), not the climate.
- Implication: per-cell analysis needs radar-based rainfall (SFWMD NEXRAD ~2 km, or NOAA
  Stage IV 4 km 2002+ / MRMS 1 km). Decision pending with user.

## 2026-11-20 — stage–discharge relation at Campbell (2010+)
- Not single-valued below ~400 cfs: Q 50–100 cfs → stage 52.06–55.17 ft (IQR 53.1–54.5);
  Q 100–200 → 52.2–55.4. Tightens only above ~400 cfs (800–1600 cfs → 56.6–60.8).
  ⇒ stage is controlled by Lake Toho backwater at low/moderate flow. Rating must be
  stage = f(Q, lake). rating.py has FreeRating (h0 + a·Q^b) and BackwaterRating
  (lake + c·Q^d); fit on real data once DBHYDRO lake stage is available.

## 2026-11-20 — exploratory GR4J on real flows (basin-frac-weighted gridMET, exploratory only)
- Water balance: P 3.69, ET0 4.30, Q 1.09 mm/d (area 466.2 km²) → runoff ratio 0.29.
- Calibrated 1979–2015, validated 2016–2019 (flows, mm/d):
  | objective | x1 | x2 | x3 | x4 | train | val NSE | val KGE |
  |---|---|---|---|---|---|---|---|
  | nse | 14 | −10 (bound) | 658 | 3.3 | 0.64 | 0.79 | 0.87 |
  | nse_sqrt | 14 | −10 (bound) | 423 | 3.2 | 0.69 | 0.65 | 0.75 |
  | kge | 36 | −0.66 | 469 | 3.2 | 0.80 (KGE) | 0.61 | 0.67 |
- x1 collapses to ~14–36 mm and x2 hits its bound → GR4J structure is a poor fit for this
  urbanized (Orlando, fast runoff) + wetland/high-water-table basin. Usable as a backbone
  for the hybrid, but expect the ML corrector to do a lot of work. Lumped input here was a
  basin-frac-weighted mean — for the real model, GR4J's input should be built from the
  selected cells (decision pending, user objected to blind averaging).

## 2026-11-20 — DBHYDRO lakes + Campbell/Toho relation
- Fetched 8 named series 1979+ (kiss_stage only 2009+, s65_q 1996+). Toho stage 48.5–56.8,
  mean 53.7 ft NGVD29. Chunked requests needed (one big request → connection reset).
- **Below ~200 cfs Campbell stage ≈ Lake Toho stage**: median (Campbell − Toho) = −0.02..0.15 ft,
  corr 0.97–0.99 in every Q bin ≤ 200 cfs. Head rises with Q: median 0.6 ft @200–400 cfs,
  1.6 @400–800, 3.2 @800–1600, 5.7 ft >1600 cfs. ⇒ Campbell gauge datum is effectively
  NGVD29 and low water at Campbell *is* the (managed) Toho level.
- Ratings fit ≤2015, tested 2016–2026 (stage from observed Q + Toho):
  | rating | test MAE | RMSE | MAE ≥59 ft (n=32) | MAE low decile |
  |---|---|---|---|---|
  | free h0+aQ^b | 0.627 | 0.741 | 0.749 | – |
  | backwater toho+cQ^d | 0.263 | 0.434 | 1.512 | – |
  | **combined smooth-max** | **0.136** | **0.221** | **0.517** | **0.049** |
  Combined params c=3.04e-5 d=1.48 h0=47.68 a=0.421 b=0.457 k=1.02. Overpredicts the largest
  crests (Irma 61.85 → 63.1, Ian 63.82 → 65.4; Milton 60.56 → 60.57 exact) — floodplain
  flattening and/or estimated peak Q.
- **Modeling implication:** stage(t+h) = Rating(Q(t+h), Toho(t+h)). Forecast Q (rainfall-runoff:
  GR4J/ML) and Toho (managed lake: regulation schedule, S-61/S-59 flows, inflow) separately and
  combine through the rating → physically structured, extrapolates to floods via Q.

## 2026-11-20 — NWM v3 retrospective vs observed (reach 21476600)
- Pulled 1979-02-02..2023-01-30 daily (local-day mean, ≥24 h) in 41 s → data/nwm_retro.parquet.
- Flow skill vs USGS Campbell: NSE 0.29 / KGE 0.45 (1979–2015), 0.11 / 0.34 (2016–19),
  −0.25 / 0.23 (2020–23). **Bias +43…48 %**; corr 0.76–0.83. Peaks ~2× too high
  (2004 3310 vs 1980; 2017 5606 vs 2690; 2022 9819 vs 3750 cfs).
- NWM flow → stage through our CombinedRating with *observed* Toho, 2016–2023: MAE 0.62 ft,
  **MAE ≥59 ft 3.79 ft** (observed flow through same rating: 0.15 ft).
- ⇒ Raw NWM is a weak benchmark here; but its correlation makes a bias-corrected NWM flow a
  plausible candidate *feature*. (Exploratory GR4J w/ gridMET already reached val NSE 0.79.)

## 2026-11-20 — MRMS radar plan
- IEM archive mtarchive.geol.iastate.edu/YYYY/MM/DD/mrms/ncep/<product>/. Gauge-corrected
  daily products: GaugeCorr_QPE_24H (~2018-10 → 2020-10, 4.7 MB/file), MultiSensor_QPE_24H_Pass2
  (2020-10 → now, 3.1 MB). Before ~2018-10 only GaugeCorr_QPE_01H (0.8 MB × 24/day ≈ 24 GB
  for 2015–18) or RadarOnly_QPE_24H — skipped for now.
- Use the 24 h file stamped 05:00Z on D+1 = local-standard-time calendar day D (USGS dv uses
  LST). GRIB2 read via cfgrib + eccodes + eccodeslib (bundled binary).

## 2026-11-20 — first real model comparison (val 2016–2019; train ≤2015)
Setup: gridMET rain at the top cell 28.2750,-81.4333 (pr_past1/3/7/30, pr_nextH = *observed*
future rain, wb_past30/90); stage/lake/flow controls; leave-one-year-out cross-conformal bands.
Hybrid = RatingHybrid(flow DirectRegressor log_q, lake DirectRegressor toho) + residual carry.

| MAE ft | h1 | h3 | h7 | ≥59 h7 | low (≤52.41) h7 | cov80 h7 |
|---|---|---|---|---|---|---|
| persistence | .134 | .334 | .603 | 4.65 | .237 | .80 |
| ARX ridge | .105 | .273 | .477 | 3.88 | .292 | .80 |
| ARX lgbm | .088 | .219 | .336 | **2.10** | .191 | .78 |
| hybrid ridge | .105 | .247 | .401 | 4.19 | .185 | .79 |
| **hybrid lgbm** | **.088** | **.209** | **.326** | 2.87 | **.101** | .80 |

- Residual carry-forward fixed hybrid h1 (.171 → .088).
- Hybrid wins overall and halves low-water error; ARX-lgbm still better at flood level (few
  flood days in val — essentially Irma 2017; rating over-predicts the biggest crests).
- Caveat: future rain is *observed* (perfect forecast). Real skill at h≥3 will be lower;
  rain-realism test pending.

## 2026-11-20 — adding GR4J (lumped, basin_frac-weighted gridMET; calibrated ≤2015, train NSE .64)
| MAE ft (val 16–19) | h1 | h3 | h7 | ≥59 h7 | low h7 | Irma h3 peak err / timing |
|---|---|---|---|---|---|---|
| ARX lgbm | .088 | .219 | .336 | 2.10 | .191 | −0.73 / +2 d |
| ARX lgbm + gr4j feats | .086 | .190 | .284 | 1.80 | .172 | −0.92 / +2 d |
| hybrid lgbm | .088 | .209 | .326 | 2.87 | .101 | −0.71 / +2 d |
| **hybrid lgbm + gr4j feats** | .085 | .180 | **.258** | **1.03** | .108 | −0.49 / +3 d |
| **hybrid lgbm, gr4j offset** | **.084** | **.174** | .263 | 1.55 | .109 | +0.98 / −1 d |
| hybrid ridge, gr4j offset | .099 | .200 | .282 | 3.16 | .106 | −0.50 / +1 d |
- GR4J states/flow cut flood error at h7 from 2.9 → 1.0 ft. Offset version extrapolates
  (overshoots Irma peak +1 ft, partly the rating's known crest over-prediction) and peaks a day
  EARLY → consistent with a gridMET day-labelling shift; check with MRMS LST days.
- Still with *perfect* future rain.

## 2026-11-20 — MRMS vs gridMET (first 794 days, 2018-07 .. 2020-08, basin mean)
- Totals: MRMS ~1406 mm/yr vs gridMET 1568 (in-basin cells >50 %).
- Day alignment: corr(MRMS[t], gridMET[t+k]) = .156/.391/**.851**/.159/.142 for k=−2..2.
  MRMS LST-day rain leaks into gridMET day t−1 (r .39 vs .16 the other way) → gridMET day ≈
  07–07 local, overnight rain labelled a day early. Explains the GR4J-offset model peaking
  ~1 day early.
- Stage response: corr(rain[t−lag], Δstage[t]) MRMS lag0 .28, **lag1 .60**, lag2 .10 → real ~1-day
  response (not just a labelling artifact).
- **MRMS has real spatial structure:** in-basin pixel pairwise daily corr median .66 (min .38) vs
  gridMET .96 → per-cell relevance analysis is meaningful with radar.

## 2026-11-20 — archived rain forecasts by lead time
- Open-Meteo Previous Runs API (precipitation_previous_dayN) has lead-dependent forecasts only
  from ~2024 (best_match; gfs/ecmwf/nbm/icon also null for 2022–2023). Historical Forecast API
  is stitched short-lead only.
- Milton window 2024-10-05..09 at 28.3,-81.45: lead1 141 mm, lead3 111, lead5 47, lead7 24
  (MRMS basin mean on 10-09 alone ≈140 mm) → skill collapses beyond ~3 days.
- Plan: (1) score finalists with real lead-k forecasts 2024-01→now (test period, incl. Milton);
  (2) fit a lead-dependent forecast-error model from 2024+ and use it to degrade observed rain
  in earlier periods (and possibly in training, so models learn appropriate trust in rain).

## 2026-11-20 — bracketing the GR4J hybrid: perfect vs NO future rain (val 2016–19)
| | MAE h1/h3/h7 | ≥59 ft h1/h3/h7 | low h7 | POD≥59 h7 |
|---|---|---|---|---|
| persistence | .134/.334/.603 | .78/2.37/4.65 | .237 | .42 |
| GR4J hybrid, perfect rain | .085/.180/.258 | .51/1.18/1.03 | .108 | .50 |
| GR4J hybrid, NO future rain | .086/.242/.478 | .50/1.75/4.23 | .174 | .08 |
- The impressive 3–7 day numbers come almost entirely from perfect future rain. With no rain
  knowledge, 7-day flood error (4.2 ft) ≈ persistence; the 7-day forecasts for Irma stay flat at
  ~54.6 ft. Real skill will sit between the brackets → must measure with 2024+ archived forecasts.
- Robust regardless of rain: 1-day forecasts, low water (h7 .17 vs .24), the recession after a peak.
- Irma rise, perfect rain: 7-day-ahead forecast for 09-11 = 60.5 (obs 60.96); 3-day-ahead for 09-13
  dips to 58.1 (obs 62.28) — rise timing still imperfect even with perfect rain.
- **Uncertainty bands are broken in floods:** constant conformal offsets give ±0.1–0.3 ft during
  Irma while actual errors were 1–5 ft (calm days dominate calibration). Need state-dependent
  intervals (condition on flow regime / predicted change / forecast-rain spread) before any
  dashboard use.

## 2026-11-20 — MRMS download complete
- 3065 days 2018-06-30 .. 2026-11-19, 1320 px (44×30 @0.01°), **0 missing days**, 29 min, ~10 GB
  transferred → 91 MB of monthly parquet.
- Basin-mean annual totals 1190–1618 mm (2018 partial). Ian: 09-28 137 mm (87–195 px range),
  09-29 113 mm (37–184); Milton 10-09 140 mm (42–242).
- Split problem: radar starts mid-2018, so under the current split (val 2016–19, test 2020+) only
  ~1.5 radar years are available for selection/training. Split decision pending with user.

## 2026-11-20 — radar (MRMS, 2 km blocks) relevance analysis, train 2018-07..2021-12
- 330 blocks (2 km), 92 touch basin, 65 >50 % inside. In-basin daily corr median .75 (min .51).
  Redundancy clusters (3-day sums, in-basin): 8 @ r≥.9, 2 @ r≥.8, 1 @ r≥.7.
- Greedy partial-corr, target Δlog Q (controls forced; cum R² after controls ≈ .11–.16):
  - h1: pr_past1 @ 28.33,−81.47 (in basin, 7 km) partial r **.61** → cum R² .46
  - h3: pr_next3 @ 28.33,−81.49 (94 % in, 8 km) r **.61** → .44
  - h7: pr_next7 @ 28.41,−81.43 (in basin, 16 km upstream) r **.73** → .61
  - nearer cells for short horizons, further-upstream cell for 7-day: physically sensible.
- Stage target gives the same pattern, weaker (rain partial r .43–.50; stage confounded by Toho).
- Univariate: best cells are in-basin 2–7 km from gauge (Spearman .51 for next-3-day vs Δlog Q);
  in-basin mean .457 vs outside .434 (neighbours still correlated).
- Peak cross-corr lag = 1 day for every cell (basin ~35 km long; daily resolution can't resolve
  travel-time differences).
- After the first 1–2 rain picks, greedy selections scatter (outside cells, sign flips) →
  overfitting with ~1200 rows × ~3000 candidates. Need stability selection.

## 2026-11-20 — radar stability selection (40 block-bootstraps, 120-day blocks, target Δlog Q)
- Per 2 km cell, nothing is stable (only h1 pr_past1 @28.33,−81.47 at 58 %); neighbouring cells
  split the picks (h3: two adjacent cells 42.5 % each).
- **Pooled by redundancy region (r≥0.85 on 3-day sums → 18 regions) it is stable & physical:**
  | region | centre / in-basin / km to gauge | stable picks (pooled freq) |
  |---|---|---|
  | R12 | 28.367,−81.446 / 69 % / 12 km | pr_past1 h1 1.00; pr_next3 h3 .95; pr_past1 h3 .72; pr_next7 h7 1.00 |
  | R13 | 28.272,−81.428 / 22 % / 5 km | pr_next1 h1 .90 |
  | R18 | 28.468,−81.387 / 41 % / 23 km | pr_past3 h3 .85; pr_past1 h7 .62 |
  | R17 | 28.442,−81.471 / 88 % / 20 km | pr_past30 h3 .45, h7 .38 |
  | R3/R11 | west, outside basin | wb_past30/90 .25–.53 (suspect) |
  Lower basin → immediate; mid-basin → days 1–7; upper basin → lagged 1–3 days; upper-basin
  30-day wetness → antecedent control. Clusters at r≥0.9 (38) tell the same story.
- Design: regional (cluster-mean) radar features, keep (kind, region) with pooled freq ≥ 0.5.
  Radar only spans 2018-07+, so use it in a residual corrector on top of the long-record
  (gridMET) hybrid rather than as the sole input.

## 2026-11-20 — validation on NEW split (train ≤2021, val 2022–23 incl. Ian), GR4J recalibrated ≤2021 (NSE .66)
Radar regions persisted to data/radar_regions.json (18 regions, r≥.85, train-only; ids match the
stability analysis: R12 28.367,−81.446; R13 28.272,−81.428; R18 28.468,−81.387).
Reports: out/model_comparison_val_{perfect,nofuture}.md.

| MAE ft | h1/h3/h7 perfect rain | ≥59 h7 | low h7 | h1/h3/h7 NO future rain | ≥59 h7 | low h7 |
|---|---|---|---|---|---|---|
| persistence | .127/.326/.584 | 4.88 | .198 | same | 4.88 | .198 |
| ARX lgbm + gr4j | **.075**/.168/**.243** | 1.52 | .121 | **.074**/.241/.455 | **3.65** | .296 |
| **hybrid + gr4j** | .080/.175/.254 | **1.19** | .093 | .080/**.237**/**.440** | 4.07 | **.183** |
| hybrid gr4j-offset | .080/**.166**/.265 | 2.24 | **.089** | – | – | – |
| hybrid + gr4j + radar corr. | .082/.172/.260 | 1.27 | .160 | .081/.246/.472 | 3.93 | .295 |

Ian (crest 64.15 ft daily mean, 2022-10-01; above training max):
- perfect rain: hybrid+gr4j peak err h1 +0.21, h3 −0.43 (3 d late), **h7 +0.54 (1 d early)**;
  ARX h7 −2.33 (7 d late = no warning); **gr4j-offset overshoots +2.3/+4.0/+5.1 ft** → unconstrained
  physical extrapolation is dangerous; offset variant ruled out.
- no future rain: hybrid h1 −0.25, h3 −1.30, h7 −3.07; no week-ahead warning without rain forecasts.
- **Radar corrector adds no skill** (and hurts low water .093→.160) in either bracket. Relevance analysis
  found real regional signal, but on top of GR4J + basin-scale gridMET at daily resolution it doesn't
  transfer with 3.5 training years. Also: live future rain comes from ~10–25 km NWP grids, which can't
  resolve 2 km regions anyway. Radar's practical role: **near-real-time recent observed rain** (gridMET
  lags 1–2 days) for the live pipeline.
- Coverage in val 0.71–0.80 (only 2 val years → leave-one-year-out calibrates on 1 year; noisy).

## 2026-11-21 — lightweight data screening (screen.py) + issue-time gauge readings
Method: correlate candidates (level, 1/7-day change, 30/365-day anomaly) with *out-of-fold* residuals
of hybrid+gr4j (1979–2023, blocked 3-yr folds; OOF MAE perfect rain .070/.155/.237, no future rain
.073/.200/.375), moving-block bootstrap CI. Only candidates that explain residuals get wired in.
- **Ruled out** (operating, long record; |r| ≤ 0.11 at all horizons): USGS surficial wells (Lake Oliver,
  Palm Lake Dr, Lake Sawyer, Sea World Dr, Disney tree farm, Orlo Vista), Big Sand/Butler/Conway lakes,
  Lake Kissimmee, S-65, Okeechobee, Toho west, NWM retro flow.
- Discontinued but informative (r ≈ 0.2, unusable live): Shingle Ck at Oak Ridge Rd 02263692 + rain gauge
  (2006–10), Lake Adair wells (1984–88). Hint: better in-basin observed rain still has value.
- **USGS instantaneous values (2007+): next-morning (12Z) reading − day-t mean** → r .69/.36/.17 with
  h1/h3/h7 residuals. Implemented (fetch_iv_history, dataset.issue_reading, *_am_d features).
- First val test (train ≤2021, 2007+ rows when using am features; perfect rain):
  hybrid MAE h1 .080 → **.051** (+am), h3 .175 → .165, h7 ≈ same; low-water h3 .054 → .042.
  ARX +am: Ian peak error h1 +0.09, **h3 +0.07** (was −0.81); but hybrid +am **overshoots Ian at h3
  (+3.6 ft)** → am features in the log-Q model extrapolate badly in the record flood; needs a fix
  (e.g. carry the morning rating residual instead of feeding am deltas to the flow model, or blend
  ARX+am for h1–h3 with hybrid for h4–7).

## 2026-11-21 — floodplain rating + per-horizon morning features + blend (val 2022–23)
Rating (train ≤2021): plain CombinedRating over-predicts the highest flows (Ian from *observed* Q:
65.08/65.56/64.80 vs obs 63.82/64.15/63.86) and its lake branch (d≈1.53) explodes above the record
(6000 cfs → 71.6 ft). Floodplain break + bounds (d ≤ 1.2, g ≥ 0.3): Ian 63.94/64.15/63.76, 6k/9k cfs →
65.6/66.9 ft, train MAE .129 → .131. NB: hybrid's earlier Ian h7 "+0.54" was partly cancellation
(rating +1.4 ft high at crest, flow forecast low).
Morning features: only for h ≤ 3 and trained on the full record (LightGBM `allow_missing`, NaN before
2007) — training on 2007+ only made no-rain h7 worse.

| MAE (h1/h3/h7) | perfect rain | ≥59 h7 | low h7 | NO future rain | ≥59 h7 | low h7 | Ian h1/h3/h7 (perfect) |
|---|---|---|---|---|---|---|---|
| persistence | .127/.326/.584 | 4.88 | .198 | same | 4.88 | .198 | – |
| hyb fp (floodplain rating) | .081/.177/.260 | 1.33 | **.091** | .081/.239/.443 | 4.14 | **.179** | +.21/−.41/+.78 |
| hyb2 = hyb fp + am (h≤3) | .052/.158/.260 | 1.33 | **.091** | .052/.227/.443 | 4.14 | **.179** | +.04/+.83/+.78 |
| arx2 = arx lgbm + am (h≤3) | **.040**/.149/.243 | 1.52 | .121 | **.040**/.232/.455 | 3.65 | .296 | .00/−.13/−2.33 |
| **blend .5 arx2/hyb2** | **.040/.146/.228** | **0.87** | .104 | .041/**.224/.432** | 3.62 | .233 | −.15/+.35/−.78 |
- Morning reading halves h1 error in both brackets; blend is best overall and for floods; hybrid alone
  remains best for low water at h7. Next: weights chosen out-of-sample (not on val), real forecast rain.

## 2026-11-21 — real rain forecasts (GEFSv12 ensemble mean, AWS archive 2020-10+)
- Source: s3://noaa-gefs-pds GEFSv12 geavg/gespr 0.5°, APCP 6 h buckets fetched by byte range (~88 KB
  each, ~2.5 MB/run). Issue convention: 00Z run of day t+1 serves issue day t (forecast ~12Z); lead k =
  gridMET day t+k. Bilinear to gridMET cells; GR4J restarted from its day-t state with forecast areal rain.
- Skill at the model cell vs gridMET (2020-10..2022-10): corr lead1 .89, lead3 .59, lead5 .45, lead7 .29;
  3-day totals .83, 7-day .75. GEFS mean under-forecasts amounts (2.5 vs 3.9 mm/d, ratio ~0.64).
  GR4J forecast dH vs perfect-rain dH: corr .996/.92/.69 (h1/h3/h7).
- **Honest val 2022–23 (models fit ≤2021 on observed rain, predicted with issued GEFS forecasts; bands
  calibrated on forecast-mode residuals):**

| MAE h1/h3/h7 | raw GEFS | ≥59 h7 | low h7 | GEFS × per-lead scale | ≥59 h7 | low h7 |
|---|---|---|---|---|---|---|
| persistence | .127/.326/.584 | 4.88 | .198 | same | 4.88 | .198 |
| hyb2 | .052/.186/.398 | 2.66 | **.112** | .053/.186/.363 | 2.21 | .170 |
| arx2 | **.039/.168**/.370 | 2.54 | .130 | .041/.175/.343 | 2.11 | .188 |
| blend arx2/hyb2 | .040/.170/.368 | 2.24 | .119 | .041/.174/**.338** | **1.73** | .176 |
| (perfect rain blend) | .040/.146/.228 | 0.87 | .104 | | | |
| (no-rain blend) | .041/.224/.432 | 3.62 | .233 | | | |
  Ian with scaled GEFS: hyb fp h7 −0.17 ft (3 d late), blend −1.31; POD≥59 h7 .79 (blend), FAR 0.
- Ruled out quickly: (a) blending forecast-driven with no-rain model (oracle weight on forecast model
  0.9–1.0 → models do not over-trust forecasts); (b) quantile mapping GEFS→gridMET (h7 .392, low .218:
  inflates mid-lead forecasts); (c) ECMWF IFS HRES open data (2023+, 73-day sample: lead1–3 corr
  .49/.42/.43 vs GEFS .58/.61/.50; 3-day totals .51 vs .65; average of both ≈ GEFS) — and ECMWF ENS has
  no ensemble-mean tp (51 members × 0.8 MB per step → too heavy).
- Remaining h7 gap (.34–.37 vs .23 perfect) is forecast information loss, not model misuse.

## 2026-11-21 — packaged pipeline check + uncertainty bands (val 2022–23)
- train.train(train_end 2021-12-31, GEFS-era OOF bands) + train.backtest reproduce the scratch numbers:
  MAE with issued GEFS h1..h7 = .039/.109/.166/.230/.263/.300/.339 (perfect rain .039/.100/.144/.193/.211/.220/.223).
- 80 % bands: overall coverage .72–.80, but flood-day (≥59 ft, n=14, ≈Ian) coverage only .43–.71.
  Calibration window (2020-10..2021-12, 450 days) contains no flood.
- Tried (val): band scale + GEFS spread (additive / multiplicative / spread-only) and a wet-scenario p90
  (point forecast with mean+1σ rain): none clearly better on floods (±1 day of 14); wet p90 lifts overall
  coverage at h5–7 to .82–.85 at +0.3–0.9 ft width. Kept the simple |p50−stage|-binned bands. The final
  model's calibration window (2020-10..2023-12) includes Ian.

## 2026-11-21 — FINAL TEST (one shot): 2024-01-01 .. 2026-11-12, 1047 issue days, Milton included
Config frozen before running: spec.build_model (0.5 ARX + 0.5 RatingHybrid, deep LightGBM, floodplain rating,
morning features h≤3), GEFS raw h1–3 / per-lead-scaled h4–7, |p50−stage|-binned bands calibrated OOF by year on
forecast-mode predictions 2020-10..2023-12. Trained on ≤2023-12-31 (GR4J recalibrated ≤2023). Past rain = gridMET
archive (live runs fill the last 1–2 days with MRMS; checked separately). Script: scratchpad/final_test.py.

| MAE ft | h1 | h2 | h3 | h4 | h5 | h6 | h7 |
|---|---|---|---|---|---|---|---|
| persistence | .105 | .189 | .260 | .326 | .385 | .437 | .483 |
| model, no future rain | .036 | .114 | .180 | .248 | .301 | .346 | .388 |
| **model + issued GEFS** | **.034** | **.095** | **.141** | **.222** | **.257** | **.290** | **.320** |
| model + perfect rain (bound) | .033 | .081 | .113 | .142 | .157 | .167 | .174 |
| ≥59 ft (n=6, Milton) GEFS | .11 | .49 | .62 | 1.66 | 1.55 | 1.33 | .94 |
| ≥59 ft persistence | .67 | 1.55 | 2.39 | 3.01 | 3.54 | 4.20 | 4.67 |
| low water (≤52.49) GEFS | .021 | .045 | .064 | .089 | .104 | .118 | .137 |
| low water persistence | .034 | .060 | .078 | .094 | .111 | .130 | .146 |
| POD/FAR ≥59, GEFS | 1/0 | 1/0 | .83/0 | .50/.40 | .50/.25 | .67/0 | .67/0 |
| 80 % band coverage, GEFS | .79 | .79 | .80 | .78 | .79 | .77 | .76 |
| … on flood days (n=6) | .50 | .33 | .50 | .17 | .17 | .33 | .33 |
- vs persistence: −68 % (h1), −46 % (h3), −34 % (h7). Real-forecast skill sits ~45 % of the way from the
  no-rain to the perfect-rain bound at h7.
- Milton (crest 60.56 ft daily mean 2024-10-13): peak error h1 −0.16 (on time), h3 −0.15 (1 d early),
  h4–h7 **over** by +0.9…+1.6 ft (GEFS had big Milton totals; ×1.35–1.45 scale amplified them); perfect
  rain −0.2…−0.7. Flood-day band coverage is poor (6 days) → bands under-represent storm-forecast risk.
- Low water: clearly better than persistence at h1–h3; only marginally at h5–h7 (.104–.137 vs .111–.146).

## 2026-11-21 — live rain path check (MRMS 24 h QPE ending 12Z, mapped to gridMET cells)
- MRMS12 cell means vs gridMET at the model cell (2020-10..2025-02): daily corr .91 (vs .20 for a 1-day shift
  → same 12Z–12Z day), bias scale gridMET/MRMS = 1.013.
- Final-test artifact, 2024-01..2025-02 (417 days), ALL past rain from scaled MRMS instead of gridMET (worst case;
  live runs only fill the last 1–2 days): MAE h1/h3/h7 .033/.123/.301 vs gridMET .033/.126/.303 → no degradation.

## 2026-11-22 — production artifact + first live forecast
- `shingle train` (train_end 2026-11-13): 16 622 training days, bands calibrated OOF on 2 227 GEFS-era forecast days
  (2020-10..2026-11, includes Ian and Milton), GR4J x1 16.2 / x2 −10 / x3 872 / x4 3.32, GEFS scale 1.37–1.43,
  radar scale 0.99. ~3 min.
- `shingle predict` at 2026-11-22 01Z (issue day 11-20; all inputs live-updated in ~2 min): stage rising after
  17+25 mm on 11-17/18 (56.22 ft at 00Z); forecast p50 56.05 → peak 56.24 (11-23) → 55.75 (11-27), all normal
  category; NWM short-range h1 → 55.57 ft logged alongside. Partial IV mean for 11-21 already 56.09 → our h1
  likely ~0.05–0.07 ft low (steady rise under-forecast; S-61 releases ramping 0.8→2.2 kcfs).

## 2026-11-22 — downstream operations + evaporation screen (production model OOF residuals)
OOF residuals of `spec.build_model` (perfect future rain, morning readings), 1979–2023, 3-yr blocks:
MAE h1/h3/h7 .054/.143/.234. Candidates (level, 1/3/7-day change, 30/365-day anomaly) plus *perfect
knowledge of the future* as ceilings; all days and low-flow days (Q < 200 cfs, Toho backwater regime).
| candidate | r with residual (h1/h3/h7, all days) |
|---|---|
| future S-61 release change (perfect) | .01/.01/.00 — knowing releases ahead adds nothing |
| future ET0 anomaly, basin gridMET (perfect) | −.01/−.04/−.06 — forecast ET not worth adding |
| past ET0 anomaly 7/30 d, S-61/S-59 changes, Toho net gauged inflow, E. Toho | all ≤ .07 |
| future Toho change (perfect) | .17/.27/.31 (low flow .08/.26/.32) |
- ⇒ The only downstream information that would help is *where Toho is going*, and no current series
  predicts that beyond what the lake model already uses (Toho, schedule deviation, S-61, S-59, rain).
  Ruled out: S-61 operations, evaporation (past anomaly or forecast). Lake Cypress/Hatchineha (S-61
  tailwater) skipped — tied to Lake Kissimmee, already ruled out.

## 2026-11-22 — head-to-head vs operational NWM forecasts (test period 2024-01..2026-11)
- Source: Google Cloud public archive `national-water-model/nwm.YYYYMMDD/medium_range_mem1/` (operational
  v3.0/v3.1 output, 2018+). Each channel_rt file stores streamflow as ONE gzip chunk over 2.78 M reaches
  (~2 MB) + feature_id chunk (~0.6 MB), so one reach costs ~2.7 MB/file via HTTP range reads (h5py+fsspec;
  h5py's global lock serialises threads → use processes: 3 262 files in 142 s).
- Run used: 06Z run of t+1 (available ~11Z, before our ~13Z issue → generous to NWM); LST day t+k = mean of
  f(5+24(k−1)) and f(17+24(k−1)). Flow → stage with our floodplain rating (final-test artifact, ≤2023) using
  *observed* Toho on the target day (generous; Toho at issue time is slightly worse).
- Sample: every 5th issue day 2024-01-01..2026-11-11 + daily 2024-09-28..10-25 (Milton) = 233 issue days.
| MAE ft | h1 | h2 | h3 | h4 | h5 | h6 | h7 |
|---|---|---|---|---|---|---|---|
| ours (issued GEFS) | **.038** | **.102** | **.134** | **.262** | **.286** | **.329** | **.358** |
| NWM medium-range mem1 | .506 | .841 | .806 | .780 | .762 | .787 | .817 |
| persistence | .157 | .265 | .353 | .441 | .507 | .584 | .653 |
| ours better on % of days | 97 | 92 | 85 | 82 | 79 | 76 | 76 |
- NWM flow biased **+25 % (h1) … +57 % (h2)**, stage bias +0.27…+0.64 ft (ours ≤ ±0.07). NWM loses to
  persistence at every horizon. Flood days (n=6, Milton) MAE h1/h3/h7: ours .11/.62/.94, NWM 1.65/1.59/2.37;
  NWM better only at h4–5 (1.17/1.23 vs ours 1.66/1.55 — our known GEFS-scaled Milton over-forecast).
- Milton crest 10-13 (60.56): NWM h1 for 10-11 forecast 63.94 (3 473 cfs vs obs 1 390), ours 59.25 (obs 59.02);
  NWM recession far too fast (h1 on 10-18: 56.81 vs obs 58.25; ours 58.13).
- Note this sample over-weights Milton (persistence .157/.353/.653 here vs .105/.260/.483 on all test days).

## 2026-11-22 — operational NWM forecast as an input? (val 2022–23 only; test not used)
- Archived medium-range mem1 (06Z of t+1) for every 3rd val day + Ian daily (262 issue days, 3.6 k files, 152 s).
  Candidates vs residuals of the packaged val artifact (train ≤2021, issued GEFS): NWM log-flow, NWM change
  vs today's observed flow, NWM's own trajectory, NWM-stage minus ours.
- Pearson r .25–.34 at h3–h7 (block-bootstrap CI > 0 at h4–7; Spearman .1–.3), h1–h2 driven by Ian (CI spans 0).
- Decisive check — Huber correction of our residual from the NWM terms, quarterly blocked CV inside val:
  MAE change h1..h7 mostly **worse** (+0.3…+13 %), best case −3…−4 % at h5/h7 with one term, not consistent
  ex-Ian. ⇒ correlation is event-driven and not exploitable. Plus costs: archive only 2018+ (≈60–110 GB to
  build training history; feature index changes per NWM version), extra live dependency. **Not adopted.**
  Likely source of the weak signal is NWM's GFS rain, i.e. information about forecast rain, not hydrology.

## 2026-11-23 — model test plan, stages 0–1 (docs/model_test_plan.md; harness in experiments/model_test/)
Out-of-fold 1979–2023, 3-year blocks, 7-day gap, observed future rain, morning readings, GR4J calibrated ≤2021.
Test period not touched. Each run ~80 s on 8 cores (folds in parallel).

**Stage 0 (noise floor).** Production reproduces the documented OOF reference (.054/.143/.234 at h1/h3/h7).
Seed-to-seed sd of MAE: overall 0.1–0.3 %, flood days 1.1–1.8 %, low water 0.5–0.9 %.

**Stage 1 (% change in MAE vs production; * / ! = paired 120-day block bootstrap 90 % CI excludes 0, better / worse).**
| candidate | all h1/h3/h5/h7 | flood days ≥59 h1/h3/h5/h7 | low water h1/h3/h5/h7 |
|---|---|---|---|
| A seed bag (mean of 5 seeds) | −0.9*/−0.5*/−0.8*/−0.5* | −2.9*/−1.9*/−0.7*/+0.7! | −1.3*/−1.8*/−1.2/−0.9 |
| A blend weight per day (nested; stage model .7/.5/.45/.4) | −1.3*/+0.1/0/0 | −3.3*/+0.6!/+0.2!/+0.2! | +1.3!/−0.1/−0.3/−0.6* |
| A CatBoost (defaults, depth 6) | +1.5/−0.5/−2.6*/−2.9* | −2.0*/+2.9!/+4.9!/+7.1! | −0.9/−1.3/−4.9*/−7.1* |
| A LightGBM random search, best of 10 (rs5: 15 leaves) | −0.3/−0.2/−1.6*/−2.2* | −3.3*/+1.3!/+5.3!/−0.5* | −3.9*/+0.5/−4.8*/−6.2* |
| B linear-leaf trees (stage model) | −1.0*/−0.3/−0.3/−0.3 | −3.4*/−4.9*/0/−1.2* | +0.4/+0.4/+2.6!/+0.1 |
| B monotone in forecast rain / GR4J change | +0.5!/+0.5/+0.6!/+0.3 | +0.9!/+1.6!/−1.4*/−3.1* | +0.2/+2.5/+4.6!/−0.5 |
| B ridge base + LightGBM residual | +2.5!/+0.7!/−0.8/−0.7 | +8.1!/+1.3!/−2.1*/−4.7* | +2.7!/+4.0!/+0.2/−1.4 |
| C1 GR6J (NSE) | +0.2/+0.6/−0.2/−0.1 | +4.0!/+2.1!/+4.3!/+3.8! | +0.7/+4.0!/+1.1/+0.8 |
| C1 GR6J (NSE on √Q) | 0/−0.2/−1.1*/−0.4 | −1.5*/+0.2!/−2.7*/+3.1! | −1.1*/+0.9/+0.5/+0.2 |
| C1 GR4J, x2 bound widened to −40 | 0/−0.3/−1.2*/−1.1* | +1.0!/+1.7!/+0.5!/+3.2! | −2.3*/+1.1/−1.0/−1.6 |
| C1 GR4J (NSE on √Q / on log Q) | ≤ ±0.5 / up to +1.4 | mixed / +11…+15 % worse at h5–7 | ≤ ±3 |
| F lake model ridge / ridge+LightGBM avg | +0.7…+1.7! / ≤ +0.3 | ≤ +0.5 | +2.8…+4.8! / +0.8…+1.8! |
| (stage model alone / rating hybrid alone) | +1.5…+5.8! / +3.0…+12.1! | | |
Crest error over the 15 (h3) / 14 (h7) scoreable floods (mean |err|): production .64 / 1.04; linear-leaf .64 / 1.01, ridge-residual .65 / 1.01,
monotone .64 / 1.02, seed bag .66 / 1.08 — no candidate changes crests beyond ±0.05 ft on average.

Simulators (calibrated ≤2021; flow NSE cal / val 2022–23): GR4J .66/.45; GR4J wide x2 .68/.54 (x1 → 1 mm, x2 −28);
GR6J .67/.46; GR6J √Q .63/−.13. A better-fitting simulator did not translate into better stage forecasts.

**Candidate E (likely range), on production OOF forecasts:** quantile LightGBM + conformal correction (CQR) keeps overall
coverage .79–.80, raises flood-day coverage .57/.44/.40/.37 → .66/.45/.52/.49 (h1/h3/h5/h7) and cuts pinball loss 11–16 %
(13–21 % on flood days), but calm-day width grows +14/+30/+40/+51 % — fails the ≤ 20 % limit at h3–h7. A learned-scale
binned variant drops overall coverage to .76–.77 (below the 77 % floor).

**Verdict.** Against the pre-registered stage-1 rule (beat production by > 2× seed noise on the target metric, no other
metric worse by > noise) only the seed bag passes, at −0.5…−0.9 % — far below the adoption threshold (≥ 5 % at days 4–7
or ≥ 15 % on flood days). Gates not met: C1 did not improve → C2 (LSTM simulator) and D (end-to-end LSTM) not run.
Stages 2–4 skipped since no survivor can reach the adoption threshold; the test period stays unused.
**LightGBM confirmed against A–F.** The 0.5/0.5 blend is also confirmed: either member alone is 2–12 % worse.
Consistent trade-off worth knowing: smoother learners (CatBoost depth 6, LightGBM with 15–31 leaves) are 2–7 % better on
everyday and low-water days at h5–h7 but 3–8 % worse on flood days; the production settings (63 leaves) favour floods.

## 2026-11-23 — follow-ups: tuned likely range (E2) and GEFS individual members
Scripts: experiments/model_test/{bands2,fc,fc_bands,fc_final_bands,fetch_members,fc_members}.py; reports alongside.

**Likely range.** Stage-1 E2 calibrated its bins on rows where the learned |residual| scale was in-sample (coverage .76).
Cross-fitting the scale model fixes coverage; calm days were then over-covered (.82–.85, +25–33 % width), so calm days
(|p50−stage| < .05) keep |p50−stage| bins calibrated on calm days only and other days use tail-edge bins on the learned
scale (**E2_calmprod**; scale model = LightGBM l1 on 1979–2019 perfect-rain OOF residuals).

| h1/h3/h5/h7 | coverage | flood-day coverage | calm width | pinball |
|---|---|---|---|---|
| 1979–2023 OOF, observed rain (n flood ≈ 100) prod → E2 | .80 → .80 | .57/.44/.40/.37 → .66/.74/.63/.54 | −2…−5 % | −11…−14 % |
| 2020-10..2023 forecast mode (Ian, 14 d) | .78/.77/.79/.76 → .78/.77/.78/.76 | .43/.43/.64/.57 → .21/.71/.71/.64 | −6…+6 % | −7…−13 % |
| **one-shot test 2024-01..2026-11** (Milton, 6 d) | .80/.82/.78/.76 → .80/.81/.80/.81 | 4/4/1/2 → 2/5/1/5 of 6 | −1…+6 % | −7…−14 % |
Better at days 3–7 everywhere (proper score, flood coverage, h7 calibration). Day-1 flood coverage worse on both Ian and
Milton (flood pinball still better: misses are near misses). Candidate for adoption at h ≥ 2; not yet in production.

**GEFS individual members** (gep01–10, 00Z, 2020-10..2023-12, 1185 issue days; 2.5 MB cropped). Same OOF-by-year
models and scales as production. % MAE vs production (GEFS 31-member mean file):
| | all h4/h7 | flood ≥59 h3/h7 | low water h3/h7 |
|---|---|---|---|
| mean of 10 members as rain (control) | +2.8!/+4.8! | −2.1*/−2.4* | +0.4/+6.5! |
| mean of per-member predictions | +4.8!/+6.5! | +12.6!/+11.2! | +14.9!/+39.5! |
| median of per-member predictions | +1.5/+2.8 | +7.4!/+17.2! | −2.1*/−1.2 |
| GR4J flow averaged over members (Jensen) | +1.6/+3.1 | −4.1*/−9.8* | +13.3!/+28.1! |
| bands binned on member-prediction spread | pinball −1…−11 % | flood coverage .43/.43/.64/.57 → .14/.21/.50/.36 | |
Nothing beats the ensemble-mean file; the smoother (more members) the rain input, the better — models trained on
observed rain + per-lead scale already use the mean well, and member noise only hurts. GR4J member-averaging helps
Ian's flood days but costs low water 13–28 %. **Ruled out; members 11–30 not fetched.** Ian crests unchanged (±0.05 ft)
except per-member mean, which lowers h6–7 crests by 0.6–1.4 ft (worse).

## 2026-12-09 — screens of ideas not tried before (`experiments/ideas/`, `experiments/wind/`)
Checked against this log, the three test plans and the project review first; none of these had been run. All on
data ≤ 2023 (out-of-fold, or forecast-mode OOF 2020-10..2023); the test period was not used. **Nothing in production
changed.** Each script writes a `*_report.txt` next to it.

**1. Update days 2–7 during the day from the gauge (`refresh_screen.py`) — clear gain, not built.**
Only day 1 is updated today (`nowcast.py`). T6 tried refreshing days 2–7 with new *rain* information and found
nothing; the gauge readings that arrive after issue were never used. A two-coefficient linear update (today's mean so
far against the issued day-1 forecast; the level now against the issued path), fitted leave-one-year-out, forecast mode:

| MAE change vs the frozen 13:30Z forecast | 11:30 am | 2:30 pm | 5:30 pm | 8:30 pm | 11:30 pm EST |
|---|---|---|---|---|---|
| day 2 (0.099 ft frozen; next morning's issue 0.019) | +1 % | −7 % | −18 % | −31 % | −49 % |
| day 3 (0.155) | +1 % | −4 % | −7 % | −13 % | −21 % |
| day 4 (0.213) | −1 % | −5 % | −6 % | −9 % | −12 % |
| day 5 (0.252) | −2 % | −5 % | −5 % | −6 % | −8 % |
| day 7 (0.328) | −2 % | −3 % | −2 % | −3 % | −3 % |

90 % CIs exclude 0 from 2:30 pm on at every horizon. Same picture on the long sample (perfect-rain OOF 2007-10..2023):
day 3 −4 / −7 / −11 / −16 %, day 5 −3…−4.5 %, day 7 −1.5…−2 %. A linear rule is the floor; a model re-issued at each run
would do better. The scored (logged) forecast would stay the 13:30Z issue, as for day 1.

**2. Anchor day 2 (and half of day 3) on the issue reading (`l1_anchor_screen.py`) — clear gain, not built.**
The day-1 fix (tree on target − issue reading, trained on 2007+ days only, absolute-error loss) was never tried beyond
day 1; the review only tried the three-number linear correction there. Perfect-rain OOF, 5,783 days 2007-10..2023:

| vs production blend | day 2 all | flood (36 d) | low water | day 3 all | flood | low water |
|---|---|---|---|---|---|---|
| anchored tree (L1) alone | **−10.4 %** (CI −0.013..−0.007 ft) | −21 % | −16 % | −3.3 % | +11 % | −7 % |
| 0.5 anchored (L1) + 0.5 production blend | −10.0 % | −13 % | −13 % | **−5.6 %** (CI −0.010..−0.006) | +1 % | −10 % |
| anchored tree with squared error, alone | −1.7 % (n.s.) | −32 % | +7 % | +3.2 % | −19 % | +18 % |

As at day 1, the absolute-error loss is what makes it work on ordinary days. Still needs the forecast-mode check
(issued GEFS) before building; rain matters little at day 2 (.095 issued vs .081 perfect on test).

**3. Absolute-error (L1) loss for the existing trees (`l1_anchor_screen.py`) — small, with the known flood trade-off.**
Stage 1 of the model test plan searched tree settings but never the objective. OOF 1979–2023, vs production:
L1 everywhere −2.4 / −1.8 / −2.8 / −2.6 % at days 2 / 3 / 5 / 7 (all CIs exclude 0), low water −7…−12 %, **flood days
+6…+9 % worse**. L1 for the stage model only: −2.4 / −1.7 / −2.2 / −2.5 %, low water −5…−8 %, floods +1…+5 % worse.
Huber sits between. Below the plan's 5 % bar and worse on floods: not adopted.

**4. Wind tilting Lake Toho (`experiments/wind/`) — real physics, small forecast value.**
ERA5 hourly 10 m wind at the lake (Open-Meteo archive), stress proxy |U|·u, |U|·v on EST days.
- West-shore gauge TOHOW minus the outlet gauge S61_H, day-to-day change: wind explains **79 %** of the variance
  (r .89), 0.0070 ft per (m/s)², largest when the wind blows toward 346° (along the lake, outlet → north-west);
  the same coefficient and bearing in every 5-year block since 2000. Theory for a 2 m deep, 17 km lake: ~0.0044.
- The model's lake input (S61_H) on low-flow days: wind explains 35 % of its day-to-day change (sd 0.027 ft, 95th
  percentile 0.057 ft). Campbell itself at low flow: only 3 % (0.0020 ft per (m/s)², sd 0.016 ft); the two ends move
  in opposite directions. Campbell tracks TOHOW more closely than S61_H (sd of day-to-day difference 0.053 vs 0.074 ft).
- Forecast value, linear correction with a **perfect** wind forecast, applied on low-flow days (Q < 200 cfs): day 1
  (current anchored model) 0.0199 → 0.0190 ft, **−4.9 %** (−11 % on low-flow days); days 3 / 5 / 7 −2.0 / −1.1 / −0.8 %.
  With only the wind already observed at issue: −1.1 % at day 1, < 1 % later. A ceiling of ~0.001 ft at day 1 does not
  justify a new live input now. Noted for later: day 1 is otherwise at the gauge's 0.01 ft resolution.

**5. Radar's view of rain already fallen (`radar_past_screen.py`) — nothing robust (third negative for radar).**
MRMS basin mean and basin thirds vs the gridMET model cell, on days with ≥ 5 mm in the 24 h before issue (214 days,
forecast mode). Correlations with day-2..4 residuals look large (.24–.44) but are Ian: without it, |r| ≤ .12 for the
amounts and +.11 / +.16 / +.25 for (basin − cell) at days 2 / 3 / 4; a leave-one-year-out correction makes MAE 3–13 %
worse. Side fact: forecasts after a wet day average 0.08–0.14 ft too low at days 2–4 (mean; the median is ~0 at day 2).

**6. Season-dependent GEFS rain scale (`scale_season.py`, `scale_season_fc.py`) — rejected.**
The observed/forecast ratio at leads 4–7 is 1.0–1.3 in October–May and 1.6–2.1 in June–September (leave-one-year-out
fits), the same ordering in each of 2021–23. Two ratios per lead instead of one, forecast mode: days 4–7 +0.4 / −0.5 / −1.1 / −3.4 % (no CI
excludes 0), low water **+5…+16 % worse**, Ian's flood days 0…−11 %. Does not fix the low-water cost noted in T4.

**7. Forecast revisions and yesterday's miss (`revision_screen.py`) — nothing to exploit.**
The error of today's day-h forecast is not predictable from its revision against yesterday's day-(h+1) forecast
(corrected MAE within ±0.7 %), nor from yesterday's day-1 miss (+0.1…+2.7 % worse). So averaging consecutive issues
or carrying the last error forward would not help.

**Drainage area (`area_screen.py`, `area_fc.py`).** The basin polygon from NLDI (NHDPlus) covers 282.8 km²; GR4J uses the
USGS drainage area, 466.2 km² (180 mi²), to convert flow to runoff depth. (The first version of this entry said "no
effect" from the polygon's role in rain weighting alone; the area's role in GR4J was missed.) Recalibrated ≤ 2021:

| GR4J area | x1 / x2 / x3 / x4 | flow NSE cal / val 2022–23 |
|---|---|---|
| 466.2 km² (production) | 14.7 / **−10.0 (at bound)** / 674 / 3.29 | .663 / .448 |
| 375 km² | 18.1 / 0.0 / 656 / 3.31 | .679 / .583 |
| 282.8 km² | 12.9 / +4.2 / 557 / 3.28 | .681 / **.678** |

With the USGS area GR4J has to discard water (x2 pinned at −10); with the polygon's area it needs none and its
validation fit improves a lot. **The stage forecast hardly moves**, because the trees on top already correct GR4J's
bias (as in C1: a better simulator does not give a better forecast):
- OOF 1979–2023, observed rain, days 1 / 3 / 5 / 7: +0.2 / −0.4 / −1.0 / −0.7 % (days 5, 7 CIs exclude 0); floods
  +1.8 / −0.2 / −3.7 / +0.6 %; low water up to −3.8 % at day 7.
- Forecast mode 2020-10..2023, days 2–7: −0.5 / +0.7 / **−3.1** / −1.7 / −0.4 / +0.8 % (only days 4–5 significant);
  Ian mixed (−11 % at day 4, +7 % at day 5); low water −13 % at day 5. Day 1 (MorningAnchor) does not use GR4J.
Which area is physically right is open: the USGS figure may include non-contributing land (closed depressions,
storm-sewer areas draining elsewhere). The fit says the effective contributing area is near 283 km². Not adopted: below
the 5 % bar; a candidate for a correctness fix at a retrain, since it costs one constant.

**Untested, listed for later.** The ECMWF *ensemble* was never screened (only the single high-resolution run, 73 days).
The TIGGE archive holds ECMWF, NCEP and other centres' ensembles since 2006, free after registration, with server-side
cropping and a 48-hour delay, so a long backtest is possible. It can only help days 3–7.

## 2026-12-09 — day-2 plan built and tested: drainage area (A), anchored days 2–3 (B), same-day updates (C)

Plan: `docs/day2_plan.md`. Scripts and reports in `experiments/ideas/` (`anchor_fc`, `refresh_fc`, `day2_final`).
Forecast-mode harness rebuilt first (`experiments/model_test/fc.py`, v2 caches): the old `fc_data.pkl` predated the
midnight–8 am mean and hourly rate-of-rise inputs, so `fc_prod.parquet` was not current production (and a first
anchor run trained on 0 rows). Current production in forecast mode 2020-10..2023: days 1–7 0.019 / 0.098 / 0.152 /
0.204 / 0.245 / 0.281 / 0.320 ft.

**Validation (forecast mode 2020-10..2023, out of fold by year), against current production:**
- A, GR4J on 282.8 km²: days 1–7 −0.2 / −1.7 / +0.3 / −1.6 / −1.7 / +0.2 / +0.4 % (days 4–5 significant).
- B on top of A. B1 (day 2 anchor alone, day 3 half): day 2 −11.2 %, day 3 −4.0 %. B2 (both half): day 2 −10.4 %,
  day 3 −4.0 %. Flood days (14, Ian) day 2 −30 / −26 %; low water −4 / −5 %; coverage proxy 78–79 %. Both passed;
  day-2 MAE within 1 %, so the plan's rule took B2.
- C on top of A + B2, first version (shrink = ratio of error spreads, days 2–7): day 2 −11.6 % at 5:30 pm, but day 7
  at 11:30 pm +1.1 % (significant) and updated coverage 75–77 % at days 2–3 → failed. A 2 % minimum-gain rule and a
  5–95 % spread ratio did not fix it. Adopted fix: the shrink is the smallest that keeps the issued band's coverage on
  out-of-fold updated errors (the errors are heavy-tailed), and days 2–6 only. Rerun: day 2 −0.5 / −4.5 / −11.6 /
  −24.2 / −43.6 / −60.5 / −66.5 % at 11:30 am … 5:30 am EST; nothing significantly worse; coverage 77.8–80.7 %.
  (This fix was chosen after seeing the 2020–23 result.)

**Test period, one look (`day2_final.py`, committed before it ran), 2024-01-01..2026-11-26, 1,061 issue days,
models fit ≤ 2023:** A + B2 vs production, days 1–7 +0.1 / **−1.1** / +0.8 / −2.2 / −0.2 / +0.7 / −0.1 % (only day 4
significant). B's day-2 gain did not carry over. Milton's 6 flood days: day 2 +18 %, day 3 +8 %. Low water day 5
**+4.8 %** (CI 0.0004…0.0132 ft) and day 6 +1.6 %, both significant; days 4–7 differ only by A. C on that candidate:
day 2 **−9.2 %** at 5:30 pm and **−23 %** at 8:30 pm against its own issued forecast (CIs exclude 0), day 3 −2.1 /
−6.4 %, days 4–6 −0.1…−2.6 %; updated coverage 78–79 %.

**Decision.** The combined configuration fails the adoption rule (low water clearly worse at day 5; flood days 2–3
worse). **A and B are not adopted** (code kept: `config.GR4J_AREA_KM2` back at 466.2, `spec.ANCHOR_WEIGHTS = {1: 1.0}`).
**C is adopted on its own**, on the production forecast: it is the only part that held on the test period. Checked on
current production first (`refresh_fc.py prod`, 2020–23, no further test look): day 2 −5.2 / −17.1 / −29.9 / −48.1 /
−63.1 / −67.8 % at 2:30 pm … 5:30 am EST; day 3 −3.3 … −28.3 %; days 4–6 −2 … −15 % at the evening runs; nothing
significantly worse; flood days better. Day 2 coverage 78–79 %. Day 3 stays at 76–77 %, but the issued day-3 band
already covers 76.4 % on this proxy, and the update keeps that. Lesson: the 2020–23 gain of the day-2 anchor (B)
shrank from 10 % to 1 % on new years. One validation window, however carefully used, can mislead; the test look was
worth having.
