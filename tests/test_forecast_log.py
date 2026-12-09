import pandas as pd
import pytest

from shingle import forecast_log


def doc(issue, p50s):
    days = pd.date_range(pd.Timestamp(issue) + pd.Timedelta(days=1), periods=len(p50s))
    return {"issue_day": issue, "forecast": [{"date": d.strftime("%Y-%m-%d"), "p10": p - 0.5, "p50": p, "p90": p + 0.5} for d, p in zip(days, p50s)]}


def test_append_keeps_the_first_issued_forecast_of_an_issue_day(tmp_path):
    """Reruns of the same issue day (every 3 h until the next issue) must not rewrite the logged forecast."""
    path = tmp_path / "log.csv"

    forecast_log.append(path, doc("2024-10-09", [55.0, 56.0]), nwm_stage_h1=55.4)
    forecast_log.append(path, doc("2024-10-09", [55.1, 56.1]), nwm_stage_h1=55.5)  # rerun later that day
    forecast_log.append(path, doc("2024-10-09", [55.2, 56.2]), nwm_stage_h1=None)  # NWM series no longer has day 1
    forecast_log.append(path, doc("2024-10-10", [56.5, 57.0]), nwm_stage_h1=None)

    log = pd.read_csv(path)
    assert len(log) == 4
    assert log.loc[(log.issue_day == "2024-10-09") & (log.h == 1), "p50"].item() == 55.0
    assert log.loc[(log.issue_day == "2024-10-09") & (log.h == 2), "p50"].item() == 56.0
    assert log.loc[(log.issue_day == "2024-10-09") & (log.h == 1), "nwm_p50"].item() == 55.4
    assert pd.isna(log.loc[(log.issue_day == "2024-10-09") & (log.h == 2), "nwm_p50"].item())


def test_append_fills_values_the_first_run_could_not_produce(tmp_path):
    path = tmp_path / "log.csv"
    first = doc("2024-10-09", [55.0, 56.0])
    first["forecast"][1].update(p10=None, p50=None, p90=None)  # an input was missing for day 2

    forecast_log.append(path, first, nwm_stage_h1=None)
    forecast_log.append(path, doc("2024-10-09", [55.1, 56.1]), nwm_stage_h1=55.5)

    log = pd.read_csv(path).set_index("h")
    assert log.loc[1, "p50"] == 55.0 and log.loc[2, "p50"] == 56.1 and log.loc[2, "p90"] == 56.6
    assert log.loc[1, "nwm_p50"] == 55.5


def test_score_compares_model_and_nwm_with_observations(tmp_path):
    path = tmp_path / "log.csv"
    forecast_log.append(path, doc("2024-10-09", [55.0, 56.0]), nwm_stage_h1=54.0)
    forecast_log.append(path, doc("2024-10-10", [56.0, 58.0]), nwm_stage_h1=57.0)
    obs = pd.Series([55.5, 56.0, 57.0], index=pd.date_range("2024-10-10", periods=3))

    s = forecast_log.score(path, obs)

    assert s.loc[1, "n"] == 2
    assert s.loc[1, "mae"] == pytest.approx((0.5 + 0.0) / 2)
    assert s.loc[1, "nwm_mae"] == pytest.approx((1.5 + 1.0) / 2)
    assert s.loc[2, "mae"] == pytest.approx(0.5) and s.loc[2, "n"] == 2
    assert s.loc[1, "cov80"] == pytest.approx(1.0)
    obs2 = obs.iloc[:2]  # 2024-10-12 not observed yet -> only one h2 forecast verifiable
    assert forecast_log.score(path, obs2).loc[2, "n"] == 1


def test_evening_update_is_logged_once_and_scored_next_to_the_issued_forecast(tmp_path):
    path = tmp_path / "log.csv"
    issued = doc("2024-10-09", [55.0, 56.0])
    forecast_log.append(path, issued)

    afternoon = doc("2024-10-09", [55.3, 56.3])
    afternoon["forecast"][1]["updated"] = {"hours_seen": 14, "issued_p50": 56.0}
    forecast_log.record_evening(path, afternoon)  # before 8:30 pm EST: nothing logged
    evening = doc("2024-10-09", [55.4, 56.4])
    evening["forecast"][1]["updated"] = {"hours_seen": 20, "issued_p50": 56.0}
    forecast_log.record_evening(path, evening)
    later = doc("2024-10-09", [55.6, 56.6])
    later["forecast"][1]["updated"] = {"hours_seen": 26, "issued_p50": 56.0}
    forecast_log.record_evening(path, later)  # already logged: kept
    forecast_log.append(path, doc("2024-10-09", [55.1, 56.1]))  # a rerun's append keeps it too

    log = pd.read_csv(path).set_index("h")
    assert list(log["p50"]) == [55.0, 56.0] and list(log["p50_eve"]) == [55.4, 56.4]
    s = forecast_log.score(path, pd.Series([55.5, 56.5], index=pd.date_range("2024-10-10", periods=2)))
    assert s.loc[2, "mae"] == pytest.approx(0.5) and s.loc[2, "eve_mae"] == pytest.approx(0.1)
    assert s.loc[2, "eve_n"] == 1 and s.loc[2, "eve_issued_mae"] == pytest.approx(0.5)  # issued, same days


def test_logs_written_before_the_evening_column_still_score(tmp_path):
    path = tmp_path / "log.csv"
    pd.DataFrame([{"issue_day": "2024-10-09", "h": 1, "date": "2024-10-10", "p10": 54.5, "p50": 55.0, "p90": 55.5, "nwm_p50": None}]).to_csv(path, index=False)

    forecast_log.append(path, doc("2024-10-10", [56.0]))
    s = forecast_log.score(path, pd.Series([55.5, 56.0], index=pd.date_range("2024-10-10", periods=2)))

    assert s.loc[1, "n"] == 2 and pd.isna(s.loc[1, "eve_mae"])
