# Forecasting German electricity demand: honest baselines vs. models

**Headline result:** a lightly-tuned LightGBM model predicting German national hourly
electricity load beats the best naive baseline ("same hour, last week") by **47.6% on MAE**
(1486.7 vs 2837.6 MW) on a full year of held-out test data it never influenced in any way -
not through training, feature choice, or hyperparameter selection, all of which were decided
on an earlier validation period only. A small neural network and a plain linear model both
also clearly beat every baseline, but neither beats gradient boosting; the neural net costs
~18x more to train for a worse result. Errors are not uniform: they are roughly 65% higher
at midday than overnight, and 20-25% higher on holidays and on temperature "cold snap" days,
all discussed in [Error analysis](#error-analysis) below.

## Problem and scope

**Problem:** forecast hourly German electricity demand (system load) 24 hours ahead,
compare simple baselines against real models with a proper time-based evaluation, and
explain where and why each model fails. The point is the evaluation and analysis, not
chasing the single best leaderboard score.

**In scope:** a single national series (hourly German load), a 24h-ahead horizon, calendar/
lag/temperature features, naive baselines through gradient boosting plus an optional small
neural net, and rolling-origin backtesting. **Out of scope for now:** regional forecasts,
probabilistic forecasts, price forecasting, and a live deployed service - noted as natural
follow-ups in [Limitations and next steps](#limitations-and-next-steps).

**Data sources** (full checks in [`docs/decisions.md`](docs/decisions.md)):

| source | what | range used | licence |
|---|---|---|---|
| [SMARD](https://www.smard.de) (Bundesnetzagentur) | hourly German total load | 2014-12-31 to 2026-11-26 | CC BY 4.0 |
| [DWD](https://opendata.dwd.de) station 01420 (Frankfurt/Main) | hourly temperature | same range | DWD open data |
| [`holidays`](https://pypi.org/project/holidays/) Python package | German/Bavarian public holidays | - | - |

Both data sources are free, need no account or API token, and are downloaded directly by
[`src/data.py`](src/data.py) (no manual download step). ENTSO-E was considered and rejected
for now - its data would need a multi-day-manual account approval for no real benefit here,
since SMARD's numbers are themselves sourced from ENTSO-E and verified by the
Bundesnetzagentur.

**Known data issues, found and handled** (details in `docs/decisions.md`):
- SMARD's raw download has null padding at both ends (before real coverage begins, and
  future hours not yet realized at download time) - trimmed, not imputed.
- DWD had two real multi-hour station outages inside the date range used (34h and 10h) -
  bridged with linear interpolation (reasonable for a smoothly-varying quantity over this
  short a gap; a known simplification, not a leakage issue, since the project uses the
  *observed* temperature throughout rather than a same-day forecast).
- The data is kept in UTC throughout, specifically to sidestep the daylight-saving
  ambiguity (one repeated local clock hour every October, one skipped every March) at the
  storage level; Berlin local time is only derived from it for calendar features.

## Method

- **Split:** one fixed, calendar-based split, used identically everywhere - train
  (2014-12-31 to 2024-11-26, ~9.9 years), validation (2024-11-27 to 2025-11-26, exactly 1
  year), test (2025-11-27 to 2026-11-26, exactly 1 year). Validation and test each cover a
  full year on purpose, so every season/weekday/holiday pattern appears in both. Never
  shuffled - `src/evaluate.py: time_split` refuses a non-chronological index.
- **Features** (`src/features.py`): calendar (hour, weekday, month, holiday - all
  deterministic, so usable even though they describe the target hour itself), plus load
  24h ago, load 168h (1 week) ago, and temperature 24h ago. **Every non-calendar feature is
  lagged by at least 24h on purpose** - using same-hour-t temperature would leak information
  not available at a forecast origin 24h before t. Checked by a dedicated test
  (`tests/test_features.py`) that corrupts future data and asserts past features don't
  change.
- **Models** (`src/models.py`): two naive baselines (same hour yesterday / last week, no
  fitting needed) and a seasonal-average baseline (historical mean per hour/weekday, fit on
  train only), a linear regression (one-hot calendar features), LightGBM (raw categorical
  features, lightly tuned via a small manual grid on validation), and an optional small MLP
  (scikit-learn, not a dedicated deep-learning framework - see `docs/decisions.md`).
- **Evaluation:** MAE, RMSE, MAPE throughout (MAPE is meaningful here since German national
  load is never near zero). A 12-fold expanding-window backtest across the validation year
  reports mean *and spread* of errors, not just one number. The test period is touched
  exactly once, at the very end, after every model/hyperparameter choice was already frozen.

## Results

Full validation-period tables and discussion for every milestone: [`docs/results.md`](docs/results.md).

**Final test-set evaluation** (2025-11-27 to 2026-11-26, touched once):

| model | MAE (MW) | RMSE (MW) | MAPE (%) |
|---|---|---|---|
| same_hour_yesterday | 3890.2 | 5710.7 | 7.39 |
| same_hour_last_week | 2837.6 | 4062.9 | 5.34 |
| seasonal_average | 5213.4 | 6304.8 | 9.95 |
| linear | 2081.3 | 2720.8 | 4.01 |
| small_neural_net | 1609.0 | 2094.7 | 3.04 |
| **gbm** | **1486.7** | **1937.6** | **2.80** |

The validation-period ranking holds up exactly on test, and every model's test error is
close to (mostly slightly worse than) its validation error - the healthy, expected
generalisation gap of a model that wasn't overfit to validation through excessive re-tuning.

**12-fold expanding-window backtest** (validation year, mean ± std across folds):

| model | MAE mean ± std | RMSE mean ± std |
|---|---|---|
| same_hour_last_week | 2647.4 ± 945.0 | 3751.1 ± 1532.8 |
| linear | 2032.0 ± 383.5 | 2609.0 ± 498.7 |
| gbm | 1373.2 ± 254.1 | 1779.4 ± 366.0 |

GBM isn't just more accurate on average - its error is also far more *consistent*
month-to-month (std ~4x smaller than the baseline's), which the single test-set table above
can't show by itself.

![Full load history](docs/figures/01_load_full_history.png)
![One week including a DST transition](docs/figures/02_load_one_week_dst.png)
![Load vs temperature](docs/figures/03_load_vs_temperature.png)

## Error analysis

Full write-up with hypotheses: [`docs/error_analysis.md`](docs/error_analysis.md). Summary
(GBM, validation period):

| failure type | MAE (MW) | vs. comparison | sample size |
|---|---|---|---|
| midday hours (13-15h) | ~1770 | vs ~1150 overnight | large |
| holiday | 1656 | vs 1433 weekday / 1206 weekend | small (~2.5% of days) |
| cold snap (coldest 5%) | 1673 | vs 1360 rest of year | moderate |
| DST transition day | 1731 | vs 1374 other days | very small (2 days) |
| bridge day | 1367 | vs 1434 normal weekday (no effect) | very small (4 days) |

The two best-supported findings: errors are highest at midday (more independent demand
swings than the quiet overnight hours, exact hypothesis in `docs/error_analysis.md`), and
holidays/cold-snaps are both ~20-25% worse than their comparison group - holidays because
they're a small, heterogeneous category the model sees little of; cold snaps because a 24h-
old temperature reading can lag a fast-moving cold front. DST and bridge-day effects are
real in this data but single-digit-sample observations, reported honestly rather than
over-interpreted.

![Error by hour of day](docs/figures/04_error_by_hour.png)
![Error by day type](docs/figures/05_error_by_daytype.png)
![Error on cold snaps](docs/figures/06_error_cold_snap.png)

## What did not work / didn't pan out

- **The optional neural network didn't beat gradient boosting.** It beat the linear model,
  but lost to GBM on both accuracy and training time (~18x slower to train for a worse
  result) - see `docs/decisions.md` decision 9. Included anyway, since the point of this
  project is reporting honestly, not hiding a model for not winning.
- **The bridge-day hypothesis didn't show the expected effect.** Days squeezed between a
  public holiday and a weekend (Brueckentage) were not harder to predict than an ordinary
  weekday - plausibly because the weekly lag feature already captures a lot of what makes
  such days different, but this is only a 4-day sample in the validation year, not a
  confirmed finding either way.
- **A naive first download attempt of the DWD weather data silently missed the most recent
  ~500 days** (a filename-pattern bug - DWD's "recent" files have no date range in their
  name, unlike the "historical" ones). Caught by cross-checking the downloaded date range
  against the live DWD listing before building on top of it, not by reading the code twice -
  worth remembering that output needs to be checked against its source, not just skimmed.

## Limitations and next steps

- **Temperature is a single Frankfurt station, not a national average**, and is used lagged
  by 24h (an *observed*, not forecast, value) - a real-time system would only have a weather
  forecast for the target hour, not yesterday's true reading. Both are explicit
  simplifications, not leakage (see `docs/decisions.md`, decisions 1 and 3).
- **National-scale only** - no regional breakdown, scoped out from the start (see "Problem
  and scope" above).
- **No solar/renewable generation feature**, despite it very plausibly explaining some of
  the midday error spike found in the error analysis - a natural next feature to add.
- **DST and bridge-day findings rest on single-digit samples** - worth re-checking once more
  years of test-period data exist, not something to act on now.
- **Probabilistic forecasts, a live dashboard, and a second country/region** are natural
  stretch goals not attempted here, since the core evaluation took priority.

## How to reproduce

```bash
python -m venv .venv && source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
python -m src.run   # first run: downloads + cleans data too; later runs just re-read it
```

Three commands end to end, by design. Tests: `pytest tests/`.

## A note on how AI was used

I used an AI coding assistant throughout this project - for the data pipeline, the models,
the tests, and a first draft of this write-up - working step by step from my own project
goals and reviewing the output as it went. The reasoning behind each design decision (data
source choice, how data-quality issues were handled, where the train/val/test boundaries
fall, what counts as a feature vs. a leak, hyperparameter choices, how to read each result)
is logged in [`docs/decisions.md`](docs/decisions.md) as it was made, so it can be checked
and explained rather than taken on faith.
