# Decisions log

Every decision that affects results or reproducibility goes here, in the order it was made.

## 1. Data sources (2026-11-27)

Checked before building anything: for each candidate source, is it downloadable without
paid access, what's the licence, what time range/resolution does it cover, and how clean is
it (gaps, missing values)?

### Load (target variable)

**Chosen: SMARD (Bundesnetzagentur)** — https://www.smard.de

- Downloadable without any account or token. The public site itself has no documented
  formal API, but its internal JSON endpoints (used to draw the website's own charts) are
  well documented by the community project https://github.com/bundesAPI/smard-api and
  require no authentication.
- Endpoint pattern: `https://www.smard.de/app/chart_data/{filter}/{region}/{filter}_{region}_{resolution}_{timestamp}.json`.
  Filter `410` = "Stromverbrauch: Gesamt (Netzlast)" (total grid load), region `DE` = Germany,
  resolution `hour`.
- Licence: CC BY 4.0. Free for commercial and non-commercial use; must attribute
  "Bundesnetzagentur | SMARD.de".
- Time range: hourly load data available from **2014-12-29** to the present (confirmed via
  the endpoint's own index: `index_hour.json` for filter 410 / region DE lists weekly index
  points from 1419807600000 to the current period). Exact gaps/duplicates are checked in the
  data-check step (milestone 1), not assumed here.

**Considered and rejected for now: ENTSO-E Transparency Platform**

- Also free, but requires registering an account, then emailing
  transparency@entsoe.eu and waiting an estimated ~3 business days for the request to be
  approved before a token can be generated. SMARD's load numbers are themselves sourced
  from ENTSO-E and verified by the Bundesnetzagentur, cover exactly the scope we need
  (Germany, hourly, total load), and need zero waiting time. Using ENTSO-E on top would add
  an external pan-European alternative with no clear benefit for a single-country project, at
  the cost of a multi-day delay. Revisit only if SMARD's data turns out to have unexplained
  problems.

### Weather (temperature feature)

**Chosen: DWD (Deutscher Wetterdienst) open data** — https://opendata.dwd.de

- Free, no account or token needed. Hourly station air-temperature series published as
  zipped CSVs, split into `historical/` (quality-checked, frozen) and `recent/` (last ~500
  days, updated regularly).
- Many stations have 50+ years of continuous hourly records.
- Licence: standard DWD open-data terms (https://www.dwd.de/copyright) — free to use.
- Because the project uses a single national load series (not regional), temperature is
  represented by **one station as a national proxy**, not a population-weighted average
  across all of Germany. This is a simplification: a single station's temperature correlates
  with national demand but will miss regional cold snaps / heat waves elsewhere. Flagged
  here as a known limitation.
- **Station chosen: 01420, Frankfurt/Main (Hessen)**, 50.0259 N / 8.5213 E, continuous
  record from 1981-01-01 to the present ("recent" file updated through 2026-11-26 at the
  time of checking), status "active". Picked for its long, continuous, still-updating record
  and because Frankfurt is roughly central in Germany, not for any more rigorous reason —
  a population-weighted multi-station average would be more accurate but is out of scope
  given temperature is a secondary feature here, not the target.

### Public holidays

**Chosen: the `holidays` Python package** (https://pypi.org/project/holidays/), using
`holidays.Germany(subdiv="BY")` for Bavaria-specific holidays, used as the reference regional
calendar. No licence or access issue — it's a plain pip install.

## 2. Milestone 1 findings: data check (2026-11-27)

Ran `notebooks/01_data_check.py` against the raw downloads. Plots in `docs/figures/`.

**SMARD load** (104,496 hourly rows, 2014-12-28 23:00 to 2026-11-29 22:00 UTC):
- UTC grid is perfectly regular: 0 missing hours, 0 duplicate timestamps. Working in UTC
  avoids the daylight-saving ambiguity entirely at the storage level.
- 133 null values, all at the two ends, not scattered gaps: a handful at the very start
  (before SMARD's real coverage begins) and ~125 at the very end, because SMARD serves data
  in fixed weekly chunks and the last chunk includes hours that are simply in the future
  relative to when the data was downloaded (last real value: 2026-11-27 09:00 UTC, i.e.
  10:00 Berlin time - a small, expected publication lag behind "now").
  **Decision: trim leading/trailing nulls in the cleaning step (milestone 2); do not treat
  them as gaps to impute.**
- No negative values.
- A coarse outlier rule (>5x local rolling MAD) flags 258 of 104,496 points. Not acted on
  here - some of these are likely real (public holidays, the 2026-03-29 DST transition
  itself), not errors. Revisited properly in milestone 2.
- Converting to Europe/Berlin local time, the local wall-clock hour repeats once a year on
  the fall-back transition (12 repeats found, one per year 2015-2026, as expected) and is
  skipped once a year on the spring-forward transition. **Decision: keep UTC as the only
  timestamp used for joins, splits and the hourly grid; derive Berlin wall-clock features
  (hour-of-day, weekday) from it only when building calendar features, and accept that the
  fall-back day has two rows both reporting local hour 02:00 and the spring-forward day has
  no row reporting local hour 02:00 - that reflects a real physical hour being doubled/missing,
  it is not a bug to paper over.** This is also exactly why the "never shuffle" rule matters
  along this axis too: UTC order is unambiguous, but naive dictionaries/joins keyed on local
  wall-clock time would silently merge the two fall-back hours.

**DWD temperature** (station 01420 Frankfurt/Main, 402,382 rows, 1981-01-01 to 2026-11-26 UTC):
- 1 missing hour in the UTC grid, 80 sentinel `-999` values (0.02%) to be treated as missing
  and filled in the cleaning step. Both negligible.
- Only the portion overlapping the load series (2014-12-29 onward) will actually be used.

**Cross-check:** a load-vs-temperature scatter (`03_load_vs_temperature.png`) shows the
expected U/V shape - higher load at both cold and hot temperatures, minimum demand around
15-20°C - which also confirms the two series are correctly time-aligned after merging (a
timestamp bug would most likely show up as a shapeless cloud instead).

## 3. Milestone 2: cleaning + split (2026-11-27)

**Cleaning** (`src/data.py: clean_load`, `clean_temperature`, `build_clean_dataset`):
- Load: trim the leading/trailing null padding found in milestone 1. The function raises
  instead of silently filling if any *interior* null ever appears, so a genuine future gap
  can't pass through unnoticed.
- Temperature: replace the `-999` sentinel with NaN, reindex to a complete hourly grid, then
  linearly interpolate gaps up to 48 hours. Rebuilding surfaced two station outages inside our
  date range not visible in the milestone-1 summary stats: **2025-05-04 00:00 to 2025-05-05
  09:00 (34h)** and **2025-11-20 20:00 to 2025-11-21 05:00 (10h)**. A 6-hour limit (the
  original milestone-1 choice) left both as NaN; raising it to 48h fills them via linear
  interpolation. **Known limitation, recorded here on purpose:** linear interpolation of
  *observed* temperature over up to 2 days is a reasonable approximation for a smoothly
  varying quantity, but a real-time forecasting system would only have had a temperature
  *forecast* for those hours, not the eventual true value - this project is evaluating
  temperature as a feature once observed, not reproducing what a live system could have
  known at the time. A further 10-hour gap at the very end (2026-11-27 00:00-09:00) is DWD's
  own recent-data publication lag, not a station fault - trimmed the same way the load series'
  trailing edge was trimmed.
- Result: `data/processed/clean_hourly.csv`, 104,353 rows, 2014-12-31 23:00 to 2026-11-26
  23:00 UTC, no remaining nulls in either column (the loader raises if that's ever untrue).

**Split** (`src/evaluate.py: time_split`, `default_split`):
- One official split used by every model from here on, chosen by calendar date, never by
  row count or shuffling:
  - train: 2014-12-31 to 2024-11-26 (86,833 hours, ~9.9 years)
  - validation: 2024-11-27 to 2025-11-26 (8,760 hours, exactly 1 year)
  - test: 2025-11-27 to 2026-11-26 (8,760 hours, exactly 1 year)
- Validation and test each cover exactly one full calendar year on purpose, so every
  hour-of-day, weekday/weekend and seasonal/holiday pattern appears in both - a 3- or 6-month
  slice could land entirely in winter or entirely in summer and give a misleadingly
  optimistic or pessimistic picture.
- `time_split` refuses a non-chronologically-sorted index and refuses boundaries that would
  make the three periods overlap, so the "never shuffle" rule is enforced in code, not just
  in a comment.

**Tests added** (`tests/test_evaluate.py`): MAE/RMSE/MAPE against hand-computed values, an
RMSE >= MAE sanity check, and split tests confirming the three periods are consecutive,
non-overlapping and internally sorted, plus that `time_split` rejects shuffled input and
rejects invalid (overlapping) boundaries.

## 4. Milestone 3: baselines (2026-11-27)

Implemented in `src/models.py`, evaluated in `src/run.py`. Three baselines, all evaluated
on the validation period only (test stays untouched until every model is final):
- `same_hour_yesterday`: `load.shift(24)` - no fitting needed.
- `same_hour_last_week`: `load.shift(24*7)` - no fitting needed.
- `SeasonalAverageBaseline`: mean load per (Berlin local hour-of-day, Berlin local weekday),
  fitted on the training period only, then looked up for each validation timestamp. This is
  the one baseline with a fitted parameter, so it has an explicit `fit`/`predict` split
  (fit sees only train, predict only ever reads from the fitted table) instead of a one-line
  shift, to keep train/val separation explicit in code rather than implicit in the formula.

Full numbers in `docs/results.md`. Summary: same_hour_last_week (MAE 2649 MW) clearly beats
same_hour_yesterday (MAE 3877 MW) and the seasonal average (MAE 5046 MW) - matches the
expectation that matching weekday-to-weekday matters more than matching yesterday's
absolute recency. **same_hour_last_week (MAE 2649 / RMSE 4029 / MAPE 5.1%) is the bar every
later model needs to clearly beat**.

## 5. Milestone 4: features + linear model (2026-11-27)

`src/features.py` builds the feature frame; `src/models.py` adds `LinearModel`
(sklearn's plain `LinearRegression`, no regularisation).

**The central design decision here, a deliberately strict reading of the no-leakage rule:**
every non-calendar feature is lagged by at least `FORECAST_HORIZON_HOURS = 24`, including
temperature. It would be easy (and wrong) to use the *observed* temperature at the target
hour t itself as a feature, since we have it for every historical row - but that is
information not available at a forecast origin 24h before t, i.e. exactly the kind of leak
this project's no-leakage rule exists to catch. So `lag_24h_temp` (temperature at t-24h) is
used instead of temperature at t. Calendar features (hour, weekday, month, holiday) are the
one deliberate exception: they describe t itself but are fully deterministic and known
arbitrarily far in advance, so using them is not a leak. Holiday flag uses
`holidays.Germany(subdiv="BY")` directly.

**No-leakage test** (`tests/test_features.py`): corrupts load/temperature from a cutoff
timestamp onward and asserts every *feature* (not the target itself, which trivially does
change at/after the cutoff by construction) for timestamps at or before the cutoff is
byte-for-byte identical whether or not the future was corrupted. This checks the rule
structurally rather than by re-reading the code, so it would also catch a future change
that accidentally reintroduces a same-time-t feature.

**One-hot encoding:** hour/weekday/month are one-hot encoded with a *fixed* category list
(0-23, 0-6, 1-12) rather than `pd.get_dummies` on whatever values happen to appear in a
given split, so train/val/test always produce the exact same columns in the exact same
order - required for a fitted linear model to apply consistently across splits.

Result (validation period): linear model MAE 2035.5 / RMSE 2654.9 / MAPE 4.0%, beating the
best baseline (same_hour_last_week, MAE 2649) by ~23% on MAE. Full table in `docs/results.md`.

## 6. Milestone 5: gradient boosting (2026-11-27)

`GradientBoostingModel` in `src/models.py` wraps `lightgbm.LGBMRegressor`, fed the raw
(not one-hot) feature frame from `src.features`, with `hour`/`weekday`/`month`/`is_holiday`
declared as pandas `category` dtype so LightGBM treats them as unordered groups (splits like
"is this one of {Sat, Sun}?" rather than assuming weekday 6 > weekday 0 means anything).

**Light tuning** (`src.run.evaluate_gbm`): 4 hand-picked `(num_leaves, learning_rate,
n_estimators)` combinations, each fit on train and scored on validation MAE; the best is
kept. A manual grid rather than an automated tuner (optuna etc.), to keep tuning light and
the code simple and readable, without pulling in a new tuning library for 4 candidates.
Selection happens entirely on validation - test is still untouched.

Result: MAE 1376.2 / RMSE 1816.0 / MAPE 2.6% - the best model so far by a wide margin
(-32% MAE vs. the linear model, -48% vs. the best baseline). Feature importances pass a
sanity check: the two load lags matter most, temperature is a clear third (ahead of the
plain calendar features), `is_holiday` is least important by split count alone, plausible
given how rare holidays are - revisited properly, by held-out holiday performance rather
than split count, in the error-analysis milestone. Full table in `docs/results.md`.

## 7. Milestone 6: expanding-window backtest (2026-11-27)

`src.evaluate.expanding_window_fold_boundaries` splits a date range into n equal-length,
non-overlapping chunks; `src.run.backtest_expanding_window` uses it to replace the single
validation split with 12 folds across the validation year, each trained on an **expanding**
window (fold k's training data = everything strictly before fold k, so fold 12's training
window is nearly the whole train+val history, fold 1's is just the original train set).
Hyperparameters are not re-tuned per fold - they stay fixed at milestone 5's choice, only the
training window grows. Re-tuning 12x for a "light tuning" step wasn't worth the runtime.
Still never touches the test period.

Result: confirms the single-split numbers were representative (means close to the
milestone 3-5 single-split values), but surfaces something the single split couldn't:
**spread**. same_hour_last_week's MAE std across folds (945 MW) is ~4x GBM's (254 MW) - GBM
is not only more accurate on average but far more consistent month-to-month, while the naive
baseline is highly sensitive to which part of the year it's asked to predict. Full numbers
in `docs/results.md`.

## 8. Milestone 7: error analysis (2026-11-27)

Full write-up in `docs/error_analysis.md` (plots in `docs/figures/04_error_by_hour.png`,
`05_error_by_daytype.png`, `06_error_cold_snap.png`). Headline findings on the GBM model,
validation period: error is ~65% higher at midday than overnight (large, well-supported
effect); holidays and cold snaps are both ~20-25% worse than their respective baselines
(moderate samples); DST transition days are ~26% worse but on only 2 calendar days in the
validation year, and bridge days show no effect at all (4 days) - both flagged explicitly as
small-sample observations rather than acted on.

## 9. Milestone 8 (optional): small neural network (2026-11-27)

`SmallNeuralModel` in `src/models.py`: scikit-learn's `MLPRegressor` (one hidden layer of 32
units, one of 16), inputs standardised first, on the same one-hot-encoded features as the
linear model. **Chose `MLPRegressor` over a dedicated deep-learning framework (PyTorch/
TensorFlow)** on purpose: scikit-learn is already a project dependency, adding a new heavy
dependency wasn't justified for this comparison, and a small MLP here is meant as a basic
point of comparison, not a state-of-the-art architecture search.

Honest comparison (validation period, fit time on identical hardware):

| model | MAE | RMSE | fit time |
|---|---|---|---|
| linear | 2035.5 | 2654.9 | 0.13s |
| gbm | 1376.2 | 1816.0 | 1.45s |
| small_neural_net | 1541.6 | 2047.7 | 26.22s |

The neural net beats the linear model but not GBM, and costs ~18x GBM's training time to get
there. No trade-off to report in its favour - gradient boosting wins on both accuracy and
cost for this dataset size/feature set. Reported anyway, in the interest of comparing
honestly (including training cost) rather than silently dropping a model for not winning.

## 10. Final test-set evaluation (2026-11-27)

The test period (2025-11-27 to 2026-11-26) touched exactly once, in
`src.run.final_test_evaluation`: every model's hyperparameters stayed frozen at whatever
milestones 3-8 chose on validation; each model was refit on train+validation combined (using
all available non-test history, standard once hyperparameters are frozen) and evaluated on
test a single time.

**Result: GBM, MAE 1486.7 / RMSE 1937.6 / MAPE 2.80%, beats the best baseline
(same_hour_last_week, MAE 2837.6) by 47.6%.** The full validation-period model ranking holds
up exactly on test, and every model's test error is close to (mostly slightly worse than)
its validation error - the expected, healthy generalisation gap, not a sign of having
overfit to validation through the earlier milestones' repeated comparisons. Full table in
`docs/results.md`.

### Libraries used (noted for the record, not an unplanned addition)

This project's scope calls for: pandas/numpy (data handling), requests (downloading),
matplotlib (plots), scikit-learn (linear model, also used later for a small MLP instead of
adding a deep-learning framework — see decision 9), LightGBM (gradient boosting), `holidays`,
pytest (tests). These were installed as part of milestone setup rather than questioned
individually, since they were part of the plan from the start.
