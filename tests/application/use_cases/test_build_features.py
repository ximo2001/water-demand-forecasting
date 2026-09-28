import pandas as pd
import pytest

from water_prediction.application.use_cases.build_features import (
    build_features,
    feature_params_hash,
)


def test_feature_params_hash_is_deterministic_and_sensitive_to_each_argument():
    base = feature_params_hash("target", 24, [1, 2], [24], "DE")

    assert feature_params_hash("target", 24, [1, 2], [24], "DE") == base
    assert feature_params_hash("target", 24, [1, 3], [24], "DE") != base
    assert feature_params_hash("target", 72, [1, 2], [24], "DE") != base
    assert feature_params_hash("target", 24, [1, 2], [168], "DE") != base
    assert feature_params_hash("target", 24, [1, 2], [24], None) != base
    assert feature_params_hash("target", 24, [1, 2], [24], "DE", {"Temperature": [24]}) != base
    assert feature_params_hash("target", 24, [1, 2], [24], "DE", None, [1, 24]) != base


def test_build_features_creates_lags_rolling_calendar_and_shifted_target():
    index = pd.date_range("2021-01-04", periods=10, freq="h")  # 2021-01-04 is a Monday
    df = pd.DataFrame({"target": range(10), "exo": range(100, 110)}, index=index)

    X, y = build_features(df, target_col="target", horizon=2, lags=[1, 2], rolling_windows=[2])

    assert list(X.columns) == [
        "lag_1",
        "lag_2",
        "rolling_mean_2",
        "rolling_std_2",
        "rolling_min_2",
        "rolling_max_2",
        "diff_1",
        "hour",
        "dayofweek",
        "month",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "dayofweek_sin",
        "dayofweek_cos",
        "month_sin",
        "month_cos",
        "exo",
    ]
    # 2 rows lost to lag history, 2 rows lost to the horizon shift at the tail
    assert len(X) == 10 - 2 - 2
    first_row = X.iloc[0]
    assert first_row["lag_1"] == 1
    assert first_row["lag_2"] == 0
    assert first_row["rolling_mean_2"] == 0.5
    assert first_row["rolling_min_2"] == 0
    assert first_row["rolling_max_2"] == 1
    assert first_row["diff_1"] == 1
    assert first_row["hour"] == 2
    assert first_row["hour_sin"] == pytest.approx(0.5, abs=1e-9)
    assert first_row["hour_cos"] == pytest.approx(0.8660254, abs=1e-6)
    assert first_row["exo"] == 102
    assert y.iloc[0] == df["target"].iloc[4]
    assert not X.isna().any().any()
    assert not y.isna().any()


def test_build_features_with_no_lags_or_rolling_windows_only_uses_calendar_and_exogenous():
    index = pd.date_range("2021-06-05", periods=6, freq="h")  # Saturday
    df = pd.DataFrame({"target": range(6)}, index=index)

    X, y = build_features(df, target_col="target", horizon=1, lags=[], rolling_windows=[])

    assert "diff_1" in X.columns
    # diff_1 always needs 2 rows of history (regardless of `lags`), plus 1 for the horizon
    assert len(X) == len(df) - 2 - 1
    assert (X["is_weekend"] == 1).all()


def test_build_features_flags_german_public_holidays():
    index = pd.date_range("2020-12-29", periods=6, freq="D")  # includes 2021-01-01 (Neujahr)
    df = pd.DataFrame({"target": range(6)}, index=index)

    X, _ = build_features(
        df, target_col="target", horizon=1, lags=[], rolling_windows=[], holiday_country="DE"
    )

    is_holiday_by_date = dict(zip(X.index.date, X["is_holiday"], strict=True))
    assert is_holiday_by_date[pd.Timestamp("2021-01-01").date()] == 1
    assert is_holiday_by_date[pd.Timestamp("2020-12-31").date()] == 0
    assert is_holiday_by_date[pd.Timestamp("2021-01-02").date()] == 0


def test_build_features_diffs_supports_additional_periods():
    index = pd.date_range("2021-01-01", periods=30, freq="h")
    df = pd.DataFrame({"target": range(30)}, index=index)

    X, y = build_features(
        df, target_col="target", horizon=1, lags=[], rolling_windows=[], diffs=[1, 24]
    )

    assert "diff_1" in X.columns and "diff_24" in X.columns
    # diff_24 needs shift(25) valid (25 rows of history), plus 1 row lost to the horizon
    assert len(X) == 30 - 25 - 1
    # target is a simple ramp (range(30)), so both diffs are constant regardless of position
    assert (X["diff_1"] == 1).all()
    assert (X["diff_24"] == 24).all()


def test_build_features_exogenous_rolling_windows_are_not_shifted():
    index = pd.date_range("2021-01-01", periods=5, freq="h")
    df = pd.DataFrame(
        {"target": range(5), "Temperature": [10.0, 20.0, 30.0, 40.0, 50.0]}, index=index
    )

    X, _ = build_features(
        df,
        target_col="target",
        horizon=1,
        lags=[],
        rolling_windows=[],
        exogenous_rolling_windows={"Temperature": [2]},
    )

    assert "rolling_mean_Temperature_2" in X.columns
    # window ending at t is NOT shifted: Temperature at the origin itself is legitimately known
    row = X.loc[index[2]]
    assert row["rolling_mean_Temperature_2"] == 25.0
    assert row["rolling_min_Temperature_2"] == 20.0
    assert row["rolling_max_Temperature_2"] == 30.0


def test_build_features_is_non_working_day_combines_weekend_and_holiday():
    # 2021-01-01 (Fri) is a German holiday but a weekday; 2021-01-02 (Sat) is a weekend but not
    # a holiday; 2021-01-04 (Mon) is neither.
    index = pd.date_range("2020-12-28", periods=9, freq="D")
    df = pd.DataFrame({"target": range(9)}, index=index)

    X, _ = build_features(
        df, target_col="target", horizon=1, lags=[], rolling_windows=[], holiday_country="DE"
    )

    by_date = dict(zip(X.index.date, X.to_dict("records"), strict=True))
    assert by_date[pd.Timestamp("2021-01-01").date()]["is_non_working_day"] == 1
    assert by_date[pd.Timestamp("2021-01-02").date()]["is_non_working_day"] == 1
    assert by_date[pd.Timestamp("2021-01-04").date()]["is_non_working_day"] == 0


def test_build_features_holiday_distance_columns():
    index = pd.date_range("2020-12-28", periods=9, freq="D")
    df = pd.DataFrame({"target": range(9)}, index=index)

    X, _ = build_features(
        df, target_col="target", horizon=1, lags=[], rolling_windows=[], holiday_country="DE"
    )

    by_date = dict(zip(X.index.date, X.to_dict("records"), strict=True))
    dec30 = by_date[pd.Timestamp("2020-12-30").date()]
    jan1 = by_date[pd.Timestamp("2021-01-01").date()]

    assert dec30["days_to_next_holiday"] == 2  # -> 2021-01-01 (Neujahr)
    assert dec30["days_since_last_holiday"] == 4  # <- 2020-12-26 (Zweiter Weihnachtstag)
    assert jan1["days_to_next_holiday"] == 0
    assert jan1["days_since_last_holiday"] == 0


def test_build_features_caches_to_parquet_and_skips_recompute(tmp_path):
    index = pd.date_range("2021-01-04", periods=10, freq="h")
    df = pd.DataFrame({"target": range(10)}, index=index)
    cache_path = tmp_path / "features.parquet"

    X1, y1 = build_features(
        df, target_col="target", horizon=1, lags=[1], rolling_windows=[], cache_path=cache_path
    )
    written = list(tmp_path.glob("features_*.parquet"))
    assert len(written) == 1

    other_df = pd.DataFrame({"target": [1000] * 10}, index=index)
    X2, y2 = build_features(
        other_df,
        target_col="target",
        horizon=1,
        lags=[1],
        rolling_windows=[],
        cache_path=cache_path,
    )

    pd.testing.assert_frame_equal(X1, X2, check_freq=False)
    pd.testing.assert_series_equal(y1, y2, check_freq=False)


def test_build_features_cache_key_changes_with_parameters(tmp_path):
    """Regression test for a real bug: the cache used to be keyed only by `cache_path`, so
    calling `build_features` again with the same path but different `lags`/`horizon`/etc. would
    silently return the wrong (stale) cached table. Now different parameters must produce
    different cache files, never a stale hit."""
    index = pd.date_range("2021-01-04", periods=10, freq="h")
    df = pd.DataFrame({"target": range(10)}, index=index)
    cache_path = tmp_path / "features.parquet"

    X_lag1, _ = build_features(
        df, target_col="target", horizon=1, lags=[1], rolling_windows=[], cache_path=cache_path
    )
    X_lag2, _ = build_features(
        df, target_col="target", horizon=1, lags=[2], rolling_windows=[], cache_path=cache_path
    )

    assert "lag_1" in X_lag1.columns and "lag_2" not in X_lag1.columns
    assert "lag_2" in X_lag2.columns and "lag_1" not in X_lag2.columns
    assert len(list(tmp_path.glob("features_*.parquet"))) == 2
