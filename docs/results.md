# Results (running log)

All numbers below (milestones 3-8) are on the **validation period** (2024-11-27 to
2025-11-26). The final, one-time **test-set** table (2025-11-27 to 2026-11-26) is at the
bottom, under "Final test-set evaluation" - produced exactly once, following this project's
rule that the test set is touched only after every model and hyperparameter choice below is
already frozen.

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
clear.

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

## Milestone 6: expanding-window backtest

Single train/val split replaced with 12 consecutive ~30-day folds spanning the validation
year, each trained on an expanding window (everything strictly before the fold). Same
hyperparameters as milestone 5 throughout (not re-tuned per fold). `same_hour_yesterday` and
`seasonal_average` dropped from this table - already clearly worse on the single split, not
worth 12x the backtest runtime to confirm again.

| model | MAE mean | MAE std | RMSE mean | RMSE std |
|---|---|---|---|---|
| same_hour_last_week | 2647.4 | 945.0 | 3751.1 | 1532.8 |
| linear | 2032.0 | 383.5 | 2609.0 | 498.7 |
| **gbm** | **1373.2** | **254.1** | **1779.4** | **366.0** |

**Reading this:** the single-split numbers (milestone 3-5) turn out to be representative of
the mean - no model's single-split number was a lucky/unlucky fluke. The more interesting
finding is the **spread**: the baseline's error std (945 MW) is nearly 4x the GBM's (254 MW).
GBM isn't just more accurate on average, it is also far more *consistent* month to month,
while the naive baseline swings wildly depending on which part of the year it's evaluated
on (expected - it has no way to adapt to e.g. a holiday or a cold snap that doesn't line up
with "the same weekday last week"). This is exactly the kind of result single-split
evaluation can hide, which is exactly why this backtest exists.

## Milestone 8 (optional): small neural network

| model | MAE (MW) | RMSE (MW) | MAPE (%) | fit time (s) |
|---|---|---|---|---|
| linear | 2035.5 | 2654.9 | 4.0 | 0.13 |
| **gbm** | **1376.2** | **1816.0** | **2.6** | 1.45 |
| small_neural_net | 1541.6 | 2047.7 | 2.9 | 26.22 |

A small MLP (one hidden layer of 32 units, one of 16; scikit-learn's `MLPRegressor`; see
`docs/decisions.md` for why not a dedicated deep-learning framework) on the same features as
the linear model. It clearly beats the linear model (MAE 1541.6 vs 2035.5) but does **not**
beat GBM, while taking **~18x longer to train** (26.2s vs 1.45s) on identical data and
hardware. Honest conclusion for this project: gradient boosting is both more accurate and
far cheaper to train here - there is no training-cost vs. accuracy trade-off in the neural
net's favour to report, only a straightforward loss on both axes. Kept in the final
comparison anyway, exactly to be able to say this plainly rather than omit a model that
didn't win.

## Final test-set evaluation (touched once, 2025-11-27 to 2026-11-26)

Every model refit on train+validation combined (hyperparameters frozen from the milestones
above - nothing tuned against this table). Code: `src.run.final_test_evaluation`.

| model | MAE (MW) | RMSE (MW) | MAPE (%) |
|---|---|---|---|
| same_hour_yesterday | 3890.2 | 5710.7 | 7.39 |
| same_hour_last_week | 2837.6 | 4062.9 | 5.34 |
| seasonal_average | 5213.4 | 6304.8 | 9.95 |
| linear | 2081.3 | 2720.8 | 4.01 |
| small_neural_net | 1609.0 | 2094.7 | 3.04 |
| **gbm** | **1486.7** | **1937.6** | **2.80** |

**Headline result: GBM beats the best baseline (same_hour_last_week) by 47.6% on MAE
(1486.7 vs 2837.6 MW) on held-out test data it never influenced in any way** - not through
training, not through hyperparameter selection, not through feature or model choices (all of
which were decided on validation/backtest results only, milestones 3-8).

**The validation-period ranking holds up exactly on test** (gbm < small_neural_net < linear <
same_hour_last_week < same_hour_yesterday < seasonal_average, both periods), and every
model's test MAE is close to - mostly slightly worse than - its validation MAE (e.g. gbm:
1376.2 -> 1486.7, linear: 2035.5 -> 2081.3). A small, consistent gap like this is the
expected, healthy generalisation gap of a model that wasn't overfit to validation through
excessive re-tuning; a large or inconsistent gap would have been the bigger concern.
