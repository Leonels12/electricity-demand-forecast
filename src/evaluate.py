"""Time-based splitting and error metrics.

Everything here assumes a DatetimeIndex sorted ascending and operates purely
on date boundaries - never on row counts or a random selection - so there is
no way to accidentally shuffle or leak rows across the train/val/test
boundary.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# The project's one official split, used by every model so results are
# comparable (PROJECT.md rule: "Same metric, same period for every model").
# Chosen so validation and test each cover exactly one full calendar year -
# every hour-of-day/weekday/holiday/season appears in both, not just a
# partial cycle - leaving ~9.9 years for training. See docs/decisions.md.
SPLIT_VAL_START = "2024-11-27"
SPLIT_TEST_START = "2025-11-27"


def default_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """train/val/test using the project's one official split boundaries."""
    return time_split(df, val_start=SPLIT_VAL_START, test_start=SPLIT_TEST_START)


def time_split(
    df: pd.DataFrame,
    val_start: str,
    test_start: str,
    test_end: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split a time-indexed DataFrame into consecutive, non-overlapping
    train / validation / test periods:

        train: [start, val_start)
        val:   [val_start, test_start)
        test:  [test_start, test_end]  (test_end defaults to the data's own end)

    Boundaries are plain date/time strings (e.g. "2024-12-01"), not row
    counts, so the split is always a calendar period and never a shuffle.
    """
    if not df.index.is_monotonic_increasing:
        raise ValueError("df must be sorted by time before splitting")

    val_start_ts = pd.Timestamp(val_start, tz=df.index.tz)
    test_start_ts = pd.Timestamp(test_start, tz=df.index.tz)
    if not (df.index.min() <= val_start_ts < test_start_ts <= df.index.max()):
        raise ValueError("split boundaries must satisfy start <= val_start < test_start <= end")

    train = df.loc[df.index < val_start_ts]
    val = df.loc[(df.index >= val_start_ts) & (df.index < test_start_ts)]
    if test_end is None:
        test = df.loc[df.index >= test_start_ts]
    else:
        test_end_ts = pd.Timestamp(test_end, tz=df.index.tz)
        test = df.loc[(df.index >= test_start_ts) & (df.index <= test_end_ts)]
    return train, val, test


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Only meaningful when y_true is never near zero - true for German
    national load (tens of thousands of MW), per PROJECT.md section 2."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)


def expanding_window_fold_boundaries(
    start: pd.Timestamp, end: pd.Timestamp, n_folds: int = 12
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Split [start, end] into n_folds consecutive, equal-length,
    non-overlapping chunks (by calendar time, not row count). Used to
    backtest with an expanding training window: fold k's "test" chunk is
    always evaluated using everything strictly before it as training data."""
    edges = pd.date_range(start, end, periods=n_folds + 1)
    return [(edges[i], edges[i + 1] - pd.Timedelta(hours=1)) for i in range(n_folds)]


def errors_by_group(y_true: pd.Series, y_pred: pd.Series, group: pd.Series) -> pd.DataFrame:
    """MAE/RMSE broken down by an arbitrary grouping key (hour of day,
    weekday/weekend, holiday, ...), for the error-analysis milestone."""
    err = pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "group": group})
    return err.groupby("group").apply(
        lambda d: pd.Series({"mae": mae(d["y_true"], d["y_pred"]), "rmse": rmse(d["y_true"], d["y_pred"]), "n": len(d)}),
        include_groups=False,
    )
