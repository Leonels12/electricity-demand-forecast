"""Entry point. Run with `python src/run.py` (see README for the full
reproduce steps). Each milestone adds a step here; nothing is removed, so
this file is always the current state of the whole pipeline.
"""

from pathlib import Path

import pandas as pd

from src.evaluate import default_split, mae, mape, rmse
from src.features import build_feature_frame, encode_for_linear_model
from src.models import (
    GradientBoostingModel,
    LinearModel,
    SeasonalAverageBaseline,
    naive_same_hour_last_week,
    naive_same_hour_yesterday,
)

CLEAN_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "clean_hourly.csv"


def load_clean_data() -> pd.DataFrame:
    return pd.read_csv(CLEAN_DATA_PATH, parse_dates=["timestamp_utc"], index_col="timestamp_utc")


def evaluate_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fit and evaluate the three baselines on the VALIDATION period only.

    Per PROJECT.md rule 7, the test period is touched once at the end, after
    every model (baselines included) has been finalised - so this step never
    looks at test, even though the baselines have no hyperparameters to
    overfit. Keeping that rule absolute, rather than making a "baselines are
    safe" exception, keeps the final test-set comparison meaningful.
    """
    train, val, _test = default_split(df)

    predictions = {
        "same_hour_yesterday": naive_same_hour_yesterday(df["load_mw"]).loc[val.index],
        "same_hour_last_week": naive_same_hour_last_week(df["load_mw"]).loc[val.index],
        "seasonal_average": SeasonalAverageBaseline().fit(train["load_mw"]).predict(val.index),
    }

    y_true = val["load_mw"]
    rows = []
    for name, y_pred in predictions.items():
        rows.append(
            {
                "model": name,
                "mae": mae(y_true, y_pred),
                "rmse": rmse(y_true, y_pred),
                "mape_%": mape(y_true, y_pred),
            }
        )
    return pd.DataFrame(rows).set_index("model")


def evaluate_linear_model(df: pd.DataFrame) -> pd.DataFrame:
    """Fit the linear model on train features, evaluate on validation only
    (same rule as evaluate_baselines: test stays untouched until the end)."""
    feat = build_feature_frame(df)
    train_feat, val_feat, _test_feat = default_split(feat)

    X_train, y_train = encode_for_linear_model(train_feat), train_feat["y"]
    X_val, y_val = encode_for_linear_model(val_feat), val_feat["y"]

    model = LinearModel().fit(X_train, y_train)
    y_pred = model.predict(X_val)

    return pd.DataFrame(
        [{"model": "linear", "mae": mae(y_val, y_pred), "rmse": rmse(y_val, y_pred), "mape_%": mape(y_val, y_pred)}]
    ).set_index("model")


def evaluate_gbm(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Light hyperparameter search for LightGBM, selected on the VALIDATION
    set only (never test, same rule as every other model). A small, readable
    manual grid rather than an automated search tool, per PROJECT.md section
    8 ("prefer simple, readable code" / "do not add libraries ... I did not
    ask for" - no optuna/hyperopt etc. for a handful of candidates).

    Returns the metrics row for the best candidate and its feature
    importances (for a sanity check, milestone 5).
    """
    feat = build_feature_frame(df)
    train_feat, val_feat, _test_feat = default_split(feat)
    X_train, y_train = train_feat.drop(columns="y"), train_feat["y"]
    X_val, y_val = val_feat.drop(columns="y"), val_feat["y"]

    candidates = [
        dict(num_leaves=15, learning_rate=0.05, n_estimators=200),
        dict(num_leaves=31, learning_rate=0.05, n_estimators=200),
        dict(num_leaves=31, learning_rate=0.05, n_estimators=500),
        dict(num_leaves=63, learning_rate=0.03, n_estimators=500),
    ]

    best_mae, best_model, best_params = None, None, None
    for params in candidates:
        model = GradientBoostingModel(**params).fit(X_train, y_train)
        candidate_mae = mae(y_val, model.predict(X_val))
        if best_mae is None or candidate_mae < best_mae:
            best_mae, best_model, best_params = candidate_mae, model, params

    print(f"GBM: best params on validation = {best_params}")
    y_pred = best_model.predict(X_val)
    results = pd.DataFrame(
        [{"model": "gbm", "mae": mae(y_val, y_pred), "rmse": rmse(y_val, y_pred), "mape_%": mape(y_val, y_pred)}]
    ).set_index("model")
    return results, best_model.feature_importances()


def main():
    df = load_clean_data()
    print(f"Loaded {len(df)} rows: {df.index.min()} to {df.index.max()}")

    gbm_results, gbm_importances = evaluate_gbm(df)

    print("\n=== Validation period (2024-11-27 to 2025-11-26) ===")
    results = pd.concat([evaluate_baselines(df), evaluate_linear_model(df), gbm_results])
    print(results.round(1))

    print("\n=== GBM feature importances ===")
    print(gbm_importances)


if __name__ == "__main__":
    main()
