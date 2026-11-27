# Results (running log)

All numbers below are on the **validation period** (2024-11-27 to 2025-11-26) unless
stated otherwise. The test period (2025-11-27 to 2026-11-26) is touched once, at the end,
per PROJECT.md rule 7 - this file will get a final test-set table once every model is
finalised, not before.

## Milestone 3: baselines

| model | MAE (MW) | RMSE (MW) | MAPE (%) |
|---|---|---|---|
| same_hour_yesterday | 3877.1 | 5770.6 | 7.4 |
| same_hour_last_week | 2649.0 | 4029.1 | 5.1 |
| seasonal_average | 5045.6 | 6148.8 | 10.0 |

**Reading this:** "same hour last week" clearly beats "same hour yesterday" (MAE 2649 vs
3877 MW) - expected, since it automatically matches weekday-to-weekday (e.g. predicts a
Monday from the previous Monday, not from Sunday), while "yesterday" mixes weekday and
weekend comparisons depending on which day of the week the forecast origin falls on. The
seasonal average (a fixed historical mean per hour-of-day/weekday, no information about the
specific day) is the weakest of the three, since it ignores trend, weather and any one-off
events entirely - it is included as the bar every other model (baselines included) has to
clear, per PROJECT.md section 2/6.

**Bar to beat going forward: MAE 2649 MW / RMSE 4029 MW / MAPE 5.1%** (same_hour_last_week,
the best baseline).

## Milestone 4: features + linear model

| model | MAE (MW) | RMSE (MW) | MAPE (%) |
|---|---|---|---|
| same_hour_yesterday | 3877.1 | 5770.6 | 7.4 |
| same_hour_last_week | 2649.0 | 4029.1 | 5.1 |
| seasonal_average | 5045.6 | 6148.8 | 10.0 |
| **linear** | **2035.5** | **2654.9** | **4.0** |

**Reading this:** the linear model (one-hot hour/weekday/month + is_holiday + lag-24h load +
lag-168h load + lag-24h temperature, plain least squares) clearly beats every baseline,
cutting MAE from 2649 to 2035.5 MW (-23%) and RMSE from 4029 to 2654.9 MW (-34%) relative to
the best baseline. The bigger RMSE improvement than MAE improvement suggests it's
particularly better at avoiding the baselines' largest errors (e.g. the "same hour
yesterday"/"last week" baselines have no way to react to an actual temperature swing or a
holiday that doesn't fall on the same weekday pattern as last week).

## Milestone 5: gradient boosting (LightGBM)

| model | MAE (MW) | RMSE (MW) | MAPE (%) |
|---|---|---|---|
| same_hour_yesterday | 3877.1 | 5770.6 | 7.4 |
| same_hour_last_week | 2649.0 | 4029.1 | 5.1 |
| seasonal_average | 5045.6 | 6148.8 | 10.0 |
| linear | 2035.5 | 2654.9 | 4.0 |
| **gbm** | **1376.2** | **1816.0** | **2.6** |

Best of 4 manually-tried hyperparameter combinations, selected on validation MAE:
`num_leaves=63, learning_rate=0.03, n_estimators=500` (full grid and selection code in
`src.run.evaluate_gbm`).

**Feature importances** (LightGBM split-count importance, higher = used in more tree splits):

| feature | importance |
|---|---|
| lag_24h_load | 7361 |
| lag_168h_load | 6393 |
| lag_24h_temp | 4817 |
| hour | 4047 |
| weekday | 3506 |
| month | 3365 |
| is_holiday | 1511 |

**Sanity check:** the two load lags dominate, which is expected - yesterday's and last
week's load at the same hour are the single most informative things we have. Temperature is
a close third, more important than the plain calendar features, which also makes sense
(temperature carries more fine-grained day-to-day signal than a coarse hour/weekday/month
bucket). `is_holiday` is least important, which is plausible too: holidays are a small
fraction of all days, so there are fewer opportunities for the model to split on it, even if
it matters a lot on the days it does apply to (checked properly in the error-analysis
milestone, not just from this count).

GBM cuts MAE from 2035.5 (linear) to 1376.2 MW (-32%), the biggest single improvement in the
project so far.
