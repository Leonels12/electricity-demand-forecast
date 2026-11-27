Project: Forecasting German Electricity Demand (honest baselines vs. models)

Put this file in the project root. It is the brief for Claude Code and the base for the final README.

1. Goal in one paragraph

Forecast hourly electricity demand (system load) in Germany for the next 24 hours using public data. Compare simple baselines against classical ML and (optionally) a small neural model, evaluate them with a proper time-based split, and explain where and why each model fails. The point is the evaluation and analysis, not the highest score.

2. Success criteria (write the real numbers in once known)
A naive baseline and at least two real models, all evaluated on the same held-out future period.
Results reported as MAE and RMSE (and MAPE only if load is never near zero), overall and split by hour of day, weekday/weekend, and holidays.
A clear statement of whether the best model beats the baseline, by how much, and when it does not.
Reproducible: a fresh clone runs end to end with at most 3 commands.
I can explain every file and decision without notes (see section 8).
3. Data (verify before building anything)

Candidate sources, none confirmed yet:

SMARD (Bundesnetzagentur): published load and generation data.
ENTSO-E Transparency Platform: load and day-ahead forecasts (may need a free account/API token).
Weather: a public source for temperature (demand depends on it). Check licence and download method.
Public holidays: a Python holidays package or similar, for Bavaria/Germany.

Step 0 task: for each source, check (a) is it downloadable without paid access, (b) licence/terms, (c) time range and resolution, (d) gaps and missing values. Report back before any modelling. Pick one primary source and document the choice in docs/decisions.md.

4. Scope

In scope:

Single series: national hourly load, horizon 24 h ahead.
Features: calendar (hour, weekday, month, holiday), lagged load (same hour yesterday / last week), temperature.
Models: (1) naive baselines, (2) linear model, (3) gradient boosting (LightGBM or similar), (4) optional small neural network.
Evaluation: rolling-origin / expanding-window backtesting.

Out of scope (for now): regional forecasts, probabilistic forecasts, price forecasting, a live service. These are stretch goals, see section 9.

5. Planned structure
.
├── PROJECT.md          # this brief
├── NOTES.md            # my own notes: decisions, dead ends, results (written by me)
├── README.md           # final write-up
├── pyproject.toml      # or requirements.txt
├── data/               # raw/ and processed/ (raw is git-ignored if large)
├── notebooks/          # exploration only, no logic that the pipeline depends on
├── src/
│   ├── data.py         # download, load, clean
│   ├── features.py     # feature engineering (no future information!)
│   ├── models.py       # baselines and models
│   ├── evaluate.py     # splits, metrics, plots
│   └── run.py          # entry point
├── tests/              # at least: no-leakage test, metric test
└── docs/decisions.md   # why each choice was made
6. Milestones (one commit per step, explain before moving on)
Data check. Find and download data, plot it, list problems (gaps, outliers, daylight-saving hours, duplicates). Nothing modelled yet.
Cleaning + split. Clean the series. Define train / validation / test as consecutive time periods. Never shuffle.
Baselines. Implement "same hour yesterday", "same hour last week", and a seasonal average. Report their errors. These set the bar.
Features + linear model. Add calendar, lag and temperature features. Fit a linear model.
Gradient boosting. Tune lightly on validation data only. Report feature importances and check them for sanity.
Backtesting. Replace the single split with an expanding-window evaluation and report mean and spread of errors.
Error analysis. Where is the error large (holidays, cold snaps, bridge days, daylight-saving changes)? Show at least three plots and write down one hypothesis per failure type.
(Optional) neural model. Only if steps 1 to 7 are done. Compare honestly, including training cost.
Write-up. README with problem, data, method, results table, plots, limitations, what failed, and next steps.
7. Rules for avoiding wrong results
No leakage: features for time t may only use information available before t. Add a test that checks this.
Time-based splits only. Hyperparameters are tuned on validation data, and the test period is touched once at the end.
Baselines first. If a model does not clearly beat the baselines, say so in the README.
Same metric, same period for every model.
Seed and version everything that affects results.
8. Working agreement with Claude Code

I want to understand this project well enough to present it. So:

Work in small steps and wait for me to read the diff before the next step.
After each step, explain what was done and why in plain language, then ask me 2 to 3 questions to check I understood (for example: why this split, what would break if shuffled, why this feature).
Do not add libraries, models or features that I did not ask for. If you think one is needed, explain why first.
Prefer simple, readable code over clever code. Comment the non-obvious parts.
Record every important decision in docs/decisions.md.
Tell me when you are unsure or when data looks suspicious instead of guessing.
9. Stretch goals (only after the core is done)
Probabilistic forecast (prediction intervals) and check calibration.
A small deployed dashboard showing the latest forecast against actual load.
Repeat the analysis on a second country or region to test whether the conclusions generalize.
10. README outline (final deliverable)
One-paragraph summary with the headline result.
Problem and data (sources, licences, time range).
Method (features, models, evaluation setup).
Results table plus plots.
Error analysis: where and why models fail.
What did not work.
Limitations and next steps.
How to reproduce (commands).
A short, honest note on how AI tools were used and which parts I wrote or checked myself.
11. Definition of done
All milestones 1 to 7 and 9 complete.
Tests pass, and a fresh clone reproduces the results table.
I have answered the questions in my own words in NOTES.md and can present the project for 10 minutes without notes, including its weaknesses.
