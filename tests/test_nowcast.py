import numpy as np
import pandas as pd
import pytest

from shingle import nowcast


def hourly_world(n_days=900, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2020-01-01", periods=n_days * 24, freq="1h", tz="UTC")
    s = pd.Series(55 + np.cumsum(rng.normal(0, 0.01, len(t))), index=t)
    est_day = (t - pd.Timedelta(hours=5)).tz_localize(None).normalize()
    daily = s.groupby(est_day).mean()
    daily.index.name = "date"
    return s, daily


def test_hours_table_labels_target_day_hours_by_issue_day():
    s, _ = hourly_world(5)
    G = nowcast.hours_table(s)

    assert G.loc["2020-01-01", 5] == s[pd.Timestamp("2020-01-02 05:00", tz="UTC")]
    assert G.loc["2020-01-01", 28] == s[pd.Timestamp("2020-01-03 04:00", tz="UTC")]


def test_fitted_nowcast_beats_the_frozen_forecast_and_shrinks_the_band_later_in_the_day():
    s, daily = hourly_world()
    idx = daily.index[:-2]
    y = daily.shift(-1).loc[idx]
    rng = np.random.default_rng(1)
    p50 = y + rng.normal(0, 0.05, len(idx))  # a frozen forecast with error

    nc = nowcast.fit(p50, s, daily)
    G = nowcast.hours_table(s).reindex(idx)
    err = {}
    for n in (11, 17, 23):
        est = pd.Series([nowcast.point(nc, p50[d], G.loc[d, list(range(5, 5 + n))].to_numpy()) for d in idx], index=idx)
        err[n] = (est - y).abs().mean()
    assert err[23] < err[17] < err[11] < (p50 - y).abs().mean()
    assert nc["shrink"][nc["n"].index(23)] < nc["shrink"][nc["n"].index(11)] <= 1.0


def test_apply_updates_day_one_and_keeps_band_around_the_new_value():
    nc = {"n": [9, 23], "a": [1.0, 0.0], "shrink": [1.0, 0.1]}
    seen = np.full(23, 56.0)

    p10, p50, p90 = nowcast.apply(nc, 55.0, 57.0, 59.0, seen)

    assert p50 == pytest.approx(56.0)
    assert (p10, p90) == (pytest.approx(56.0 - 0.2), pytest.approx(56.0 + 0.2))
    assert nowcast.apply(nc, 55.0, 57.0, 59.0, seen[:8]) is None  # nothing new since issue


def test_seen_hours_takes_complete_hours_of_the_target_day():
    t = pd.date_range("2024-10-10 00:00", "2024-10-10 16:00", freq="1h", tz="UTC")
    s = pd.Series(np.arange(len(t), dtype=float), index=t)

    v = nowcast.seen_hours(s, pd.Timestamp("2024-10-09"), now=pd.Timestamp("2024-10-10 16:35", tz="UTC"))

    assert list(v) == [float(h) for h in range(5, 16)]  # 05Z..15Z; the 16Z hour is not complete


def ahead_world(seed=0):
    """Issued day-h forecasts = the 12Z reading (persistence) + noise; later readings reveal where the river went."""
    s, daily = hourly_world(seed=seed)
    idx = daily.index[:-8]
    G = nowcast.hours_table(s).reindex(idx)
    rng = np.random.default_rng(seed + 1)
    preds = pd.DataFrame({f"h{h}": G[12] + rng.normal(0, 0.03, len(idx)) for h in range(1, 8)}, index=idx)
    preds["h7"] = daily.shift(-7).reindex(idx)  # a perfect day-7 forecast: nothing for an update to add
    return s, daily, preds


def test_fit_ahead_moves_later_days_more_as_the_day_goes_on_and_leaves_perfect_ones_alone():
    s, daily, preds = ahead_world()
    na = nowcast.fit_ahead(preds, s, daily, hs=range(2, 8))
    G = nowcast.hours_wide(s, 33).reindex(preds.index)

    def mae(h, cut):
        est = [nowcast.apply_ahead(na, h, 0.0, preds.loc[d, f"h{h}"], 0.0, preds.loc[d, "h1"], preds.loc[d, "h2"],
                                   G.loc[d, list(range(5, cut + 1))].to_numpy()) for d in preds.index]
        p = pd.Series([e[1] if e else preds.loc[d, f"h{h}"] for e, d in zip(est, preds.index)], index=preds.index)
        return (p - daily.shift(-h).reindex(preds.index)).abs().mean()

    frozen = (preds["h2"] - daily.shift(-2).reindex(preds.index)).abs().mean()
    assert mae(2, 30) < mae(2, 24) < mae(2, 15) < frozen
    assert mae(3, 24) < (preds["h3"] - daily.shift(-3).reindex(preds.index)).abs().mean()
    i15, i30 = na["cut"].index(15), na["cut"].index(30)
    assert na["h"][2]["shrink"][i30] < na["h"][2]["shrink"][i15] <= 1.0
    assert all(b == 0.0 for b in na["h"][7]["b1"] + na["h"][7]["b2"]) and set(na["h"][7]["shrink"]) == {1.0}


def test_apply_ahead_shifts_by_the_surprises_and_scales_the_band():
    na = {"cut": [13, 33], "h": {2: {"b1": [0.0, 0.0], "b2": [1.0, 1.0], "shrink": [0.5, 0.5]},
                                 3: {"b1": [0.0, 0.0], "b2": [0.0, 0.0], "shrink": [1.0, 1.0]}}}
    seen = np.full(17, 56.0)  # 05Z..21Z, flat at 56.0; latest hour 21Z = 4.5 h past the middle of day 1
    p1, p2 = 55.0, 55.24  # issued path: 55.0 at mid day 1 rising 0.24 ft/day

    lo, mid, hi = nowcast.apply_ahead(na, 2, 54.0, 55.5, 57.0, p1, p2, seen)

    path = p1 + (21 + 0.5 - 17) / 24 * (p2 - p1)
    assert mid == pytest.approx(55.5 + 56.0 - path)
    assert (hi - lo) == pytest.approx(0.5 * 3.0)
    assert nowcast.apply_ahead(na, 3, 54.0, 55.5, 57.0, p1, p2, seen) is None  # zero coefficients: left alone
    assert nowcast.apply_ahead(na, 2, 54.0, 55.5, 57.0, p1, p2, seen[:8]) is None  # issue run


def test_seen_hours_runs_past_the_target_day_when_asked():
    t = pd.date_range("2024-10-10 00:00", "2024-10-11 12:00", freq="1h", tz="UTC")
    s = pd.Series(np.arange(len(t), dtype=float), index=t)
    now = pd.Timestamp("2024-10-11 10:35", tz="UTC")

    assert len(nowcast.seen_hours(s, pd.Timestamp("2024-10-09"), now)) == 24
    assert len(nowcast.seen_hours(s, pd.Timestamp("2024-10-09"), now, max_hours=40)) == 29  # 05Z on the 10th .. 09Z on the 11th


def test_shrink_keeps_the_band_coverage_when_band_offsets_are_given():
    s, daily, preds = ahead_world()
    idx = preds.index
    lo = pd.DataFrame({f"h{h}": -0.06 * h ** 0.5 for h in range(2, 8)}, index=idx)
    hi = -lo
    na = nowcast.fit_ahead(preds, s, daily, hs=(2, 3), offsets=(lo, hi))
    G = nowcast.hours_wide(s, 33).reindex(idx)

    for h in (2, 3):
        y = daily.shift(-h).reindex(idx)
        before = ((y - preds[f"h{h}"] >= lo[f"h{h}"]) & (y - preds[f"h{h}"] <= hi[f"h{h}"])).mean()
        out = [nowcast.apply_ahead(na, h, preds.loc[d, f"h{h}"] + lo.loc[d, f"h{h}"], preds.loc[d, f"h{h}"], preds.loc[d, f"h{h}"] + hi.loc[d, f"h{h}"],
                                   preds.loc[d, "h1"], preds.loc[d, "h2"], G.loc[d, list(range(5, 25))].to_numpy()) for d in idx]
        inside = np.mean([(y[d] >= o[0]) & (y[d] <= o[2]) for o, d in zip(out, idx) if o and not np.isnan(y[d])])
        assert abs(inside - before) < 0.03
        assert na["h"][h]["shrink"][na["cut"].index(24)] < 1.0


def test_days_updated_through_the_day_stop_at_day_six():
    assert nowcast.AHEAD_DAYS == (2, 3, 4, 5, 6)
