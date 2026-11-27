"""Entry point. Run with `python src/run.py` (see README for the full
reproduce steps). Each milestone adds a step here; nothing is removed, so
this file is always the current state of the whole pipeline.
"""

import time
from pathlib import Path

import pandas as pd

from src.evaluate import (
    SPLIT_TEST_START,
    SPLIT_VAL_START,
    default_split,
    expanding_window_fold_boundaries,
    mae,
    mape,
    rmse,
)
from src.features import build_feature_frame, encode_for_linear_model
from src.models import (
    GradientBoostingModel,
    LinearModel,
    SeasonalAverageBaseline,
    SmallNeuralModel,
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

    start = time.perf_counter()
    model = LinearModel().fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start
    y_pred = model.predict(X_val)

    return pd.DataFrame(
        [
            {
                "model": "linear",
                "mae": mae(y_val, y_pred),
                "rmse": rmse(y_val, y_pred),
                "mape_%": mape(y_val, y_pred),
                "fit_seconds": fit_seconds,
            }
        ]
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

    best_mae, best_model, best_params, best_fit_seconds = None, None, None, None
    for params in candidates:
        start = time.perf_counter()
        model = GradientBoostingModel(**params).fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        candidate_mae = mae(y_val, model.predict(X_val))
        if best_mae is None or candidate_mae < best_mae:
            best_mae, best_model, best_params, best_fit_seconds = candidate_mae, model, params, fit_seconds

    print(f"GBM: best params on validation = {best_params}")
    y_pred = best_model.predict(X_val)
    results = pd.DataFrame(
        [
            {
                "model": "gbm",
                "mae": mae(y_val, y_pred),
                "rmse": rmse(y_val, y_pred),
                "mape_%": mape(y_val, y_pred),
                "fit_seconds": best_fit_seconds,
            }
        ]
    ).set_index("model")
    return results, best_model.feature_importances()


def evaluate_neural_model(df: pd.DataFrame) -> pd.DataFrame:
    """Milestone 8 (optional): small MLP on the same encoded features as the
    linear model, evaluated the same way (train fit, validation metrics,
    test untouched). See docs/decisions.md for why MLPRegressor rather than
    a dedicated deep-learning framework."""
    feat = build_feature_frame(df)
    train_feat, val_feat, _test_feat = default_split(feat)
    X_train, y_train = encode_for_linear_model(train_feat), train_feat["y"]
    X_val, y_val = encode_for_linear_model(val_feat), val_feat["y"]

    start = time.perf_counter()
    model = SmallNeuralModel().fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start
    y_pred = model.predict(X_val)

    return pd.DataFrame(
        [
            {
                "model": "small_neural_net",
                "mae": mae(y_val, y_pred),
                "rmse": rmse(y_val, y_pred),
                "mape_%": mape(y_val, y_pred),
                "fit_seconds": fit_seconds,
            }
        ]
    ).set_index("model")


def backtest_expanding_window(df: pd.DataFrame, n_folds: int = 12) -> pd.DataFrame:
    """
    Milestone 6: replace the single train/val split with an expanding-window
    backtest - n_folds consecutive chunks of the validation period, each
    trained on everything strictly before it (so fold 2's training window
    includes fold 1's data, fold 3's includes folds 1+2, etc.) rather than
    one fixed train/val cut. Still never touches the test period.

    Hyperparameters are NOT re-tuned per fold (that stayed fixed from
    milestone 5's single validation split) - only the training window
    expands. Re-tuning per fold would multiply runtime for little benefit
    here and isn't what "tune lightly" was asking for.
    """
    feat = build_feature_frame(df)
    val_start = pd.Timestamp(SPLIT_VAL_START, tz="UTC")
    val_end = pd.Timestamp(SPLIT_TEST_START, tz="UTC") - pd.Timedelta(hours=1)
    folds = expanding_window_fold_boundaries(val_start, val_end, n_folds=n_folds)

    records = []
    for fold_start, fold_end in folds:
        train_feat = feat.loc[feat.index < fold_start]
        test_feat = feat.loc[(feat.index >= fold_start) & (feat.index <= fold_end)]
        if test_feat.empty:
            continue
        X_train, y_train = train_feat.drop(columns="y"), train_feat["y"]
        X_test, y_test = test_feat.drop(columns="y"), test_feat["y"]

        preds = {
            "same_hour_last_week": naive_same_hour_last_week(df["load_mw"]).loc[test_feat.index],
            "linear": LinearModel()
            .fit(encode_for_linear_model(train_feat), y_train)
            .predict(encode_for_linear_model(test_feat)),
            "gbm": GradientBoostingModel(num_leaves=63, learning_rate=0.03, n_estimators=500)
            .fit(X_train, y_train)
            .predict(X_test),
        }
        for model_name, y_pred in preds.items():
            records.append(
                {
                    "fold_start": fold_start.date(),
                    "model": model_name,
                    "mae": mae(y_test, y_pred),
                    "rmse": rmse(y_test, y_pred),
                }
            )
        print(f"  backtested fold starting {fold_start.date()}")

    return pd.DataFrame(records)


def main():
    df = load_clean_data()
    print(f"Loaded {len(df)} rows: {df.index.min()} to {df.index.max()}")

    gbm_results, gbm_importances = evaluate_gbm(df)
    neural_results = evaluate_neural_model(df)

    print("\n=== Validation period (2024-11-27 to 2025-11-26) ===")
    results = pd.concat([evaluate_baselines(df), evaluate_linear_model(df), gbm_results, neural_results])
    print(results.round(2))

    print("\n=== GBM feature importances ===")
    print(gbm_importances)

    print("\n=== Expanding-window backtest (12 folds across the validation year) ===")
    backtest_df = backtest_expanding_window(df)
    summary = backtest_df.groupby("model")[["mae", "rmse"]].agg(["mean", "std"])
    print(summary.round(1))


if __name__ == "__main__":
    main()
