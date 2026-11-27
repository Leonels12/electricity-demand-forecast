"""Baselines and models. Baselines first (PROJECT.md rule 7): if a later
model can't clearly beat these, that's a result to report honestly, not a
reason to hide the baseline."""

from __future__ import annotations

import lightgbm as lgb
import pandas as pd
from sklearn.linear_model import LinearRegression

CATEGORICAL_FEATURES = ["hour", "weekday", "month", "is_holiday"]


def naive_same_hour_yesterday(load: pd.Series) -> pd.Series:
    """Predict load at time t as the actual load at t - 24h. Needs no
    fitting - it only ever looks 24h into its own past, which is always
    available by the time t is reached, at any forecast horizon up to 24h."""
    return load.shift(24)


def naive_same_hour_last_week(load: pd.Series) -> pd.Series:
    """Predict load at time t as the actual load at t - 168h (7 days)."""
    return load.shift(24 * 7)


class SeasonalAverageBaseline:
    """Predict load at time t as the historical average load for the same
    (local hour-of-day, local weekday) combination, estimated on training
    data only. Unlike the two naive baselines above, this has a fitted
    parameter (the per-(hour, weekday) means), so fit/predict are separate
    to keep training data and prediction data clearly apart.
    """

    def __init__(self):
        self.group_means_: pd.Series | None = None
        self.global_mean_: float | None = None

    @staticmethod
    def _group_keys(index: pd.DatetimeIndex) -> pd.DataFrame:
        local = index.tz_convert("Europe/Berlin")
        return pd.DataFrame({"hour": local.hour, "weekday": local.weekday}, index=index)

    def fit(self, train_load: pd.Series) -> "SeasonalAverageBaseline":
        keys = self._group_keys(train_load.index)
        self.global_mean_ = float(train_load.mean())
        self.group_means_ = train_load.groupby([keys["hour"], keys["weekday"]]).mean()
        return self

    def predict(self, index: pd.DatetimeIndex) -> pd.Series:
        if self.group_means_ is None:
            raise RuntimeError("call fit() before predict()")
        keys = self._group_keys(index)
        pred = pd.Series(
            list(zip(keys["hour"], keys["weekday"])), index=index
        ).map(self.group_means_)
        # A (hour, weekday) combination unseen in training (shouldn't happen
        # with a multi-year training set, but guarded anyway) falls back to
        # the overall training mean rather than silently producing NaN.
        return pred.fillna(self.global_mean_).astype(float)


class LinearModel:
    """A thin wrapper around sklearn's LinearRegression - plain least-squares
    on the one-hot-encoded calendar features plus the lag features from
    src.features. No regularisation, no scaling: kept deliberately simple
    per PROJECT.md section 8 ("prefer simple, readable code"); revisit only
    if coefficients turn out unstable."""

    def __init__(self):
        self.model = LinearRegression()

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LinearModel":
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(self.model.predict(X), index=X.index)


class GradientBoostingModel:
    """LightGBM over the raw (not one-hot-encoded) feature frame from
    src.features - trees split on raw values directly, and hour/weekday/
    month/is_holiday are declared as categorical so LightGBM treats them as
    unordered groups rather than an ordinal scale (hour 23 is not "more"
    than hour 0)."""

    def __init__(self, **lgb_params):
        params = dict(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=0, verbosity=-1)
        params.update(lgb_params)
        self.model = lgb.LGBMRegressor(**params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GradientBoostingModel":
        X = X.copy()
        for col in CATEGORICAL_FEATURES:
            if col in X.columns:
                X[col] = X[col].astype("category")
        self.model.fit(X, y, categorical_feature=[c for c in CATEGORICAL_FEATURES if c in X.columns])
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        X = X.copy()
        for col in CATEGORICAL_FEATURES:
            if col in X.columns:
                X[col] = X[col].astype("category")
        return pd.Series(self.model.predict(X), index=X.index)

    def feature_importances(self) -> pd.Series:
        return pd.Series(
            self.model.feature_importances_, index=self.model.feature_name_
        ).sort_values(ascending=False)
