import hashlib
from pathlib import Path

import holidays
import numpy as np
import pandas as pd


def feature_params_hash(
    target_col: str,
    horizon: int,
    lags: list[int],
    rolling_windows: list[int],
    holiday_country: str | None = None,
    exogenous_rolling_windows: dict[str, list[int]] | None = None,
    diffs: list[int] | None = None,
) -> str:
    """Short, stable hash of the parameters that determine a `build_features` output. Used both
    internally (see `build_features`'s `cache_path` handling) and externally by anything that
    needs to key off "this exact feature configuration" without duplicating the hashing logic —
    e.g. an Optuna `study_name`, so resuming a study can't silently mix trials computed on two
    different feature sets under one name.
    """
    exo_key = (
        tuple(sorted((col, tuple(windows)) for col, windows in exogenous_rolling_windows.items()))
        if exogenous_rolling_windows
        else None
    )
    cache_key = (
        target_col,
        horizon,
        tuple(lags),
        tuple(rolling_windows),
        holiday_country,
        exo_key,
        tuple(diffs) if diffs is not None else None,
    )
    return hashlib.sha1(repr(cache_key).encode()).hexdigest()[:10]


def build_features(
    df: pd.DataFrame,
    target_col: str,
    horizon: int,
    lags: list[int],
    rolling_windows: list[int],
    holiday_country: str | None = None,
    exogenous_rolling_windows: dict[str, list[int]] | None = None,
    diffs: list[int] | None = None,
    cache_path: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build a direct-strategy supervised table for forecasting `target_col` `horizon` steps
    ahead from an hourly-indexed DataFrame (as produced by `build_processed_dataset`).

    Every feature only uses information available *at* the forecast origin `t`: lags/rolling
    stats/differences of the target are shifted so they never look at `t` itself; calendar
    features (including sin/cos cyclical encodings) come from `t`'s own timestamp; rolling
    stats of exogenous columns (e.g. temperature) are taken as-of `t` with no shift, since a
    reading *at* the origin is legitimately known. The target is `target_col` shifted `horizon`
    steps into the future. Rows without enough lag history or without a future target to pair
    with are dropped.

    `lags`/`rolling_windows` are chosen to match what the water-demand forecasting literature
    reviewed for this TFM actually uses; `diffs` beyond 1 and the holiday-distance features
    don't have a direct precedent there — reasonable extensions, not literature-validated.
    There's deliberately no ~1-year lag for interannual seasonality: no reviewed article uses
    one, and it would cost ~19% of the available rows via `dropna`.

    `diffs` defaults to `[1]` if not given; each entry `d` adds a `diff_{d}` column equal to
    `target_col.shift(1) - target_col.shift(d + 1)` (e.g. `diff_24` compares the two most recent
    observations exactly a day apart). Each entry beyond the smallest costs that many extra rows
    of required history, same as a lag would.

    If `cache_path` is given, the table is cached to parquet under a filename that includes a
    hash of every parameter above (via `feature_params_hash`) — passing the same `cache_path`
    with different parameters therefore always recomputes rather than returning a stale table.
    """
    if cache_path is not None:
        params_hash = feature_params_hash(
            target_col,
            horizon,
            lags,
            rolling_windows,
            holiday_country,
            exogenous_rolling_windows,
            diffs,
        )
        cache_path = Path(cache_path)
        cache_path = cache_path.with_stem(f"{cache_path.stem}_{params_hash}")
        if cache_path.exists():
            cached = pd.read_parquet(cache_path)
            return cached.drop(columns=["target"]), cached["target"]

    features = pd.DataFrame(index=df.index)

    for lag in lags:
        features[f"lag_{lag}"] = df[target_col].shift(lag)
    for window in rolling_windows:
        shifted = df[target_col].shift(1)
        features[f"rolling_mean_{window}"] = shifted.rolling(window).mean()
        features[f"rolling_std_{window}"] = shifted.rolling(window).std()
        features[f"rolling_min_{window}"] = shifted.rolling(window).min()
        features[f"rolling_max_{window}"] = shifted.rolling(window).max()
    for d in diffs if diffs is not None else [1]:
        features[f"diff_{d}"] = df[target_col].shift(1) - df[target_col].shift(d + 1)

    if exogenous_rolling_windows:
        for col, windows in exogenous_rolling_windows.items():
            for window in windows:
                features[f"rolling_mean_{col}_{window}"] = df[col].rolling(window).mean()
                features[f"rolling_min_{col}_{window}"] = df[col].rolling(window).min()
                features[f"rolling_max_{col}_{window}"] = df[col].rolling(window).max()

    features["hour"] = df.index.hour
    features["dayofweek"] = df.index.dayofweek
    features["month"] = df.index.month
    features["is_weekend"] = (df.index.dayofweek >= 5).astype(int)
    features["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)
    features["dayofweek_sin"] = np.sin(2 * np.pi * df.index.dayofweek / 7)
    features["dayofweek_cos"] = np.cos(2 * np.pi * df.index.dayofweek / 7)
    features["month_sin"] = np.sin(2 * np.pi * df.index.month / 12)
    features["month_cos"] = np.cos(2 * np.pi * df.index.month / 12)

    if holiday_country is not None:
        years = range(df.index.year.min() - 1, df.index.year.max() + 3)
        country_holidays = holidays.country_holidays(holiday_country, years=years)
        is_holiday = pd.Series(
            [d.date() in country_holidays for d in df.index], index=df.index
        ).astype(int)
        features["is_holiday"] = is_holiday
        features["is_non_working_day"] = ((df.index.dayofweek >= 5) | (is_holiday == 1)).astype(int)

        holiday_ordinals = np.array(sorted(d.toordinal() for d in country_holidays))
        date_ordinals = np.array([d.toordinal() for d in df.index.date])
        idx = np.searchsorted(holiday_ordinals, date_ordinals, side="right")
        days_since_last = date_ordinals - holiday_ordinals[np.clip(idx - 1, 0, None)]
        days_to_next = holiday_ordinals[np.clip(idx, 0, len(holiday_ordinals) - 1)] - date_ordinals
        days_since_last[is_holiday.to_numpy() == 1] = 0
        days_to_next[is_holiday.to_numpy() == 1] = 0
        features["days_since_last_holiday"] = days_since_last
        features["days_to_next_holiday"] = days_to_next

    for col in df.columns:
        if col != target_col:
            features[col] = df[col]

    target = df[target_col].shift(-horizon).rename("target")

    combined = pd.concat([features, target], axis=1).dropna()
    X, y = combined.drop(columns=["target"]), combined["target"]

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(cache_path)

    return X, y
