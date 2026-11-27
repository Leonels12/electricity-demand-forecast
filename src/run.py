"""Entry point. Run with `python src/run.py` (see README for the full
reproduce steps). Each milestone adds a step here; nothing is removed, so
this file is always the current state of the whole pipeline.
"""

from pathlib import Path

import pandas as pd

from src.evaluate import default_split, mae, mape, rmse
from src.models import SeasonalAverageBaseline, naive_same_hour_last_week, naive_same_hour_yesterday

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


def main():
    df = load_clean_data()
    print(f"Loaded {len(df)} rows: {df.index.min()} to {df.index.max()}")

    print("\n=== Baselines, evaluated on validation period (2024-11-27 to 2025-11-26) ===")
    results = evaluate_baselines(df)
    print(results.round(1))


if __name__ == "__main__":
    main()
