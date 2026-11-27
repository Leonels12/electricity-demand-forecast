import numpy as np
import pandas as pd
import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluate import mae, rmse, mape, time_split


def test_mae_known_value():
    y_true = np.array([10, 20, 30])
    y_pred = np.array([12, 18, 33])
    assert mae(y_true, y_pred) == pytest.approx((2 + 2 + 3) / 3)


def test_rmse_known_value():
    y_true = np.array([0, 0, 0])
    y_pred = np.array([3, 4, 0])
    # sqrt(mean([9, 16, 0])) = sqrt(25/3)
    assert rmse(y_true, y_pred) == pytest.approx(np.sqrt(25 / 3))


def test_rmse_at_least_mae():
    # RMSE >= MAE always holds (Jensen's inequality); a cheap sanity check
    # that would catch a swapped implementation.
    rng = np.random.default_rng(0)
    y_true = rng.normal(50000, 10000, size=1000)
    y_pred = y_true + rng.normal(0, 2000, size=1000)
    assert rmse(y_true, y_pred) >= mae(y_true, y_pred)


def test_mape_known_value():
    y_true = np.array([100, 200])
    y_pred = np.array([110, 180])
    assert mape(y_true, y_pred) == pytest.approx((10 / 100 + 20 / 200) / 2 * 100)


def _toy_df(n_days=10):
    index = pd.date_range("2024-01-01", periods=n_days * 24, freq="h", tz="UTC")
    return pd.DataFrame({"load_mw": np.arange(len(index))}, index=index)


def test_time_split_boundaries_are_consecutive_and_non_overlapping():
    df = _toy_df(n_days=10)
    train, val, test = time_split(df, val_start="2024-01-06", test_start="2024-01-09")

    assert len(train) + len(val) + len(test) == len(df)
    assert train.index.max() < val.index.min()
    assert val.index.max() < test.index.min()
    assert train.index.is_monotonic_increasing
    assert val.index.is_monotonic_increasing
    assert test.index.is_monotonic_increasing


def test_time_split_rejects_unsorted_input():
    df = _toy_df(n_days=3).iloc[::-1]  # reverse order, simulating a shuffle
    with pytest.raises(ValueError):
        time_split(df, val_start="2024-01-02", test_start="2024-01-03")


def test_time_split_rejects_bad_boundaries():
    df = _toy_df(n_days=10)
    with pytest.raises(ValueError):
        # test_start before val_start - an invalid, overlapping split.
        time_split(df, val_start="2024-01-09", test_start="2024-01-06")
