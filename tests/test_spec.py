from shingle import config, spec
from shingle.models import arx, blend, hybrid


def test_build_model_is_blend_of_arx_and_rating_hybrid():
    m = spec.build_model(horizons=(1, 4))

    assert isinstance(m, blend.Blend) and m.weights == {1: 0.5, 4: 0.5}
    assert isinstance(m.a, arx.ARX) and isinstance(m.b, hybrid.RatingHybrid)
    assert m.b.rating_opts == spec.RATING_OPTS


def test_morning_features_only_for_short_horizons_and_allowed_missing():
    m = spec.build_model(horizons=(1, 3, 4, 7))
    a, flow = m.a, m.b.flow

    assert "stage_am_d" in a.feature_names(1) and "stage_am_d" in a.feature_names(3)
    assert "stage_am_d" not in a.feature_names(4)
    assert "log_q_am_d" in flow.feature_names(3) and "log_q_am_d" not in flow.feature_names(7)
    assert {"stage_am_d", "log_q_am_d", "log_q_up_am_d"} <= a.reg.allow_missing
    assert a.reg.lgbm_params == spec.LGBM_PARAMS


def test_rain_features_use_configured_cell_and_nofut_strips_future():
    m = spec.build_model(horizons=(3,))
    assert f"pr_nextH__{config.RAIN_CELL}" in m.a.feature_names(3)
    assert "gr4j_dH" in m.b.flow.feature_names(3)

    n = spec.build_model(horizons=(3,), future_rain=False)
    names = n.a.feature_names(3) + n.b.flow.feature_names(3) + n.b.lake.feature_names(3)
    assert not any("next" in f for f in names) and "gr4j_dH" not in names


def test_day_one_is_anchored_on_the_morning_reading():
    from shingle.models import anchor

    m = spec.build_model(horizons=(1, 4))

    assert isinstance(m.day1, anchor.MorningAnchor)
    assert {"stage_am_d", "stage_sofar_d", f"pr_nextH__{config.RAIN_CELL}", "stage_slope6", "up_slope12"} <= set(m.day1.features)
    assert spec.build_model(horizons=(2, 4)).day1 is None
    assert not any("next" in f for f in spec.build_model(horizons=(1,), future_rain=False).day1.features)


def test_stage_model_gets_rate_of_rise_at_every_horizon_allowed_missing():
    m = spec.build_model(horizons=(2, 5, 7))

    for h in (2, 5, 7):
        assert set(spec.SLOPES) <= set(m.a.feature_names(h))
    assert set(spec.SLOPES) <= m.a.reg.allow_missing
    assert not set(spec.SLOPES) & set(m.b.flow.feature_names(2))  # flow model unchanged (worse floods/low water)


def test_anchor_weights_configure_which_days_are_anchored(monkeypatch):
    from shingle.models import anchor

    assert spec.ANCHOR_WEIGHTS == {1: 1.0}  # days 2-3 anchors failed the test-period check
    monkeypatch.setattr(spec, "ANCHOR_WEIGHTS", {1: 1.0, 2: 0.5, 3: 0.5})
    m = spec.build_model(horizons=(1, 2, 3, 4))

    assert set(m.anchors) == {1, 2, 3}
    assert m.anchors[1][1] == 1.0 and m.anchors[2][1] == 0.5 and m.anchors[3][1] == 0.5
    for h in (2, 3):
        a = m.anchors[h][0]
        assert isinstance(a, anchor.MorningAnchor) and a.h == h and a.features == m.day1.features
    assert set(spec.build_model(horizons=(2, 5)).anchors) == {2}
