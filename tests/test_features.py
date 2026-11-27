"""
No-leakage test (PROJECT.md rule 7): corrupt the data after a cutoff and
check that features for timestamps safely before the cutoff are unaffected.
This checks the rule by construction rather than by reading the code -
it would fail just as well if someone later added a same-time-t feature
(e.g. temperature at t instead of t-24h) without reading this file.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features import FORECAST_HORIZON_HOURS, build_feature_frame


def _toy_df(n_days=60, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2023-01-01", periods=n_days * 24, freq="h", tz="UTC")
    load = 50000 + 10000 * np.sin(np.arange(len(index)) * 2 * np.pi / 24) + rng.normal(0, 100, len(index))
    temp = 10 + 5 * np.sin(np.arange(len(index)) * 2 * np.pi / (24 * 365)) + rng.normal(0, 1, len(index))
    return pd.DataFrame({"load_mw": load, "temperature_c": temp}, index=index)


def test_features_before_cutoff_are_unaffected_by_future_corruption():
    df = _toy_df()
    cutoff = df.index[len(df) // 2]

    feat_a = build_feature_frame(df)

    df_corrupted = df.copy()
    df_corrupted.loc[df_corrupted.index >= cutoff, ["load_mw", "temperature_c"]] *= 999
    feat_b = build_feature_frame(df_corrupted)

    # Compare feature columns only, not 'y': y(cutoff) is the corrupted
    # actual value by construction (that's the point of the corruption), so
    # it's expected - and fine - for it to differ. The features (which must
    # only look at t-24h or earlier) are what this test actually checks.
    safe_zone = feat_a.index[feat_a.index <= cutoff]
    feature_cols = [c for c in feat_a.columns if c != "y"]
    assert len(safe_zone) > 0
    pd.testing.assert_frame_equal(feat_a.loc[safe_zone, feature_cols], feat_b.loc[safe_zone, feature_cols])


def test_lag_features_use_the_horizon_not_same_timestamp():
    df = _toy_df()
    feat = build_feature_frame(df)
    # The lag-24h load feature at time t must equal the raw load at t-24h,
    # not at t itself (which would be the leak this test exists to catch).
    for t in feat.index[::97]:  # sample, not every row, to keep this fast
        expected = df.loc[t - pd.Timedelta(hours=FORECAST_HORIZON_HOURS), "load_mw"]
        assert feat.loc[t, "lag_24h_load"] == expected
