"""
Feature engineering. The one rule that matters more than any other here
(PROJECT.md rule 7): features for the target at time t may only use
information available before t. Concretely, this project treats t-24h as the
forecast origin everywhere (the brief's "next 24 hours" horizon), so every
non-calendar feature is lagged by at least 24h - including temperature, which
it would be easy to (wrongly) take at time t itself, since we happen to have
the *observed* value for every historical t. Calendar features (hour,
weekday, month, holiday) are the one exception: they describe t itself but
are deterministic and known arbitrarily far in advance, so using them is not
a leak.

tests/test_features.py checks this rule by construction, not just by
inspection: it corrupts the data after a cutoff and asserts that features for
timestamps safely before the cutoff don't change.
"""

from __future__ import annotations

import holidays
import pandas as pd

FORECAST_HORIZON_HOURS = 24
LAG_WEEK_HOURS = 24 * 7
HOLIDAY_SUBDIVISION = "BY"  # Bavaria, per PROJECT.md section 3

HOUR_CATEGORIES = list(range(24))
WEEKDAY_CATEGORIES = list(range(7))
MONTH_CATEGORIES = list(range(1, 13))


def _is_holiday(local_index: pd.DatetimeIndex) -> pd.Series:
    years = range(local_index.year.min(), local_index.year.max() + 1)
    de_holidays = holidays.Germany(subdiv=HOLIDAY_SUBDIVISION, years=years)
    return pd.Series([d in de_holidays for d in local_index.date], index=local_index, dtype=int)


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """
    df must have a UTC DatetimeIndex and columns load_mw, temperature_c (the
    output of src.data.build_clean_dataset). Returns a frame with the target
    column 'y' plus raw (not yet one-hot-encoded) feature columns, with rows
    that don't have a full set of lags (the first week of the whole series)
    dropped.
    """
    local = df.index.tz_convert("Europe/Berlin")

    feat = pd.DataFrame(index=df.index)
    # Calendar features describe t itself - allowed, see module docstring.
    feat["hour"] = local.hour
    feat["weekday"] = local.day_of_week
    feat["month"] = local.month
    feat["is_holiday"] = _is_holiday(local)

    # Everything else is lagged by >= FORECAST_HORIZON_HOURS, so it reflects
    # only what would already be known at a forecast origin 24h before t.
    feat["lag_24h_load"] = df["load_mw"].shift(FORECAST_HORIZON_HOURS)
    feat["lag_168h_load"] = df["load_mw"].shift(LAG_WEEK_HOURS)
    feat["lag_24h_temp"] = df["temperature_c"].shift(FORECAST_HORIZON_HOURS)

    feat["y"] = df["load_mw"]
    return feat.dropna()


def encode_for_linear_model(feat: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode the categorical calendar features with a fixed set of
    categories (0-23 for hour, etc.), so train/val/test always produce the
    same columns even if a particular split happens not to contain every
    category. Returns X only (no 'y')."""
    hour = pd.Categorical(feat["hour"], categories=HOUR_CATEGORIES)
    weekday = pd.Categorical(feat["weekday"], categories=WEEKDAY_CATEGORIES)
    month = pd.Categorical(feat["month"], categories=MONTH_CATEGORIES)

    dummies = pd.concat(
        [
            pd.get_dummies(hour, prefix="hour"),
            pd.get_dummies(weekday, prefix="weekday"),
            pd.get_dummies(month, prefix="month"),
        ],
        axis=1,
    )
    dummies.index = feat.index

    numeric = feat[["is_holiday", "lag_24h_load", "lag_168h_load", "lag_24h_temp"]]
    return pd.concat([numeric, dummies], axis=1).astype(float)
