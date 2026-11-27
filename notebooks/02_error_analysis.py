"""
Milestone 7: error analysis. Where does the best model (GBM) go wrong, and
why? Exploration only, same as 01_data_check.py - not imported by the
pipeline. Uses the validation period only (test is still untouched).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import holidays
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.evaluate import default_split
from src.features import HOLIDAY_SUBDIVISION, build_feature_frame
from src.models import GradientBoostingModel

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "data" / "processed" / "clean_hourly.csv", parse_dates=["timestamp_utc"], index_col="timestamp_utc")
feat = build_feature_frame(df)
train_feat, val_feat, _test_feat = default_split(feat)
X_train, y_train = train_feat.drop(columns="y"), train_feat["y"]
X_val, y_val = val_feat.drop(columns="y"), val_feat["y"]

# Same hyperparameters milestone 5 picked on validation - not re-tuned here.
model = GradientBoostingModel(num_leaves=63, learning_rate=0.03, n_estimators=500).fit(X_train, y_train)
y_pred = model.predict(X_val)

abs_err = (y_val - y_pred).abs()
local = val_feat.index.tz_convert("Europe/Berlin")

print(f"Overall validation MAE: {abs_err.mean():.1f} MW")

# ---------------------------------------------------------------------------
# 1. Error by hour of day
# ---------------------------------------------------------------------------
by_hour = abs_err.groupby(local.hour).mean()
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(by_hour.index, by_hour.values)
ax.set_xlabel("hour of day (Berlin local)")
ax.set_ylabel("MAE (MW)")
ax.set_title("GBM error by hour of day")
fig.tight_layout()
fig.savefig(FIG_DIR / "04_error_by_hour.png", dpi=120)
plt.close(fig)
print("\nError by hour of day:")
print(by_hour.round(0))

# ---------------------------------------------------------------------------
# 2. Error by weekday / weekend / holiday
# ---------------------------------------------------------------------------
is_weekend = local.day_of_week >= 5
is_holiday = val_feat["is_holiday"].astype(bool).to_numpy()
category = pd.Series(
    ["holiday" if h else ("weekend" if w else "weekday") for h, w in zip(is_holiday, is_weekend)],
    index=val_feat.index,
)
by_category = abs_err.groupby(category).mean()
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(by_category.index, by_category.values, color=["#d62728", "#1f77b4", "#2ca02c"])
ax.set_ylabel("MAE (MW)")
ax.set_title("GBM error: weekday vs weekend vs holiday")
fig.tight_layout()
fig.savefig(FIG_DIR / "05_error_by_daytype.png", dpi=120)
plt.close(fig)
print("\nError by day type:")
print(by_category.round(0))

# ---------------------------------------------------------------------------
# 3. Bridge days (Bruckentage): a working weekday squeezed between a public
#    holiday and a weekend.
# ---------------------------------------------------------------------------
de_holidays = holidays.Germany(subdiv=HOLIDAY_SUBDIVISION, years=range(2024, 2027))
dates = pd.Series(local.date, index=val_feat.index)


def is_bridge_day(d) -> bool:
    if d in de_holidays or d.weekday() >= 5:
        return False
    from datetime import timedelta

    if d.weekday() == 4 and (d - timedelta(days=1)) in de_holidays:  # Friday after a Thursday holiday
        return True
    if d.weekday() == 0 and (d + timedelta(days=1)) in de_holidays:  # Monday before a Tuesday holiday
        return True
    return False


bridge_mask = dates.apply(is_bridge_day)
n_bridge_days = dates[bridge_mask].nunique()
print(f"\nBridge days found in validation year: {n_bridge_days}")
if bridge_mask.any():
    bridge_mae = abs_err[bridge_mask.to_numpy()].mean()
    normal_weekday_mask = (~is_weekend) & (~is_holiday) & (~bridge_mask.to_numpy())
    normal_weekday_mae = abs_err[normal_weekday_mask].mean()
    print(f"  bridge-day MAE: {bridge_mae:.0f} MW vs normal-weekday MAE: {normal_weekday_mae:.0f} MW")

# ---------------------------------------------------------------------------
# 4. DST transition days
# ---------------------------------------------------------------------------
# Europe/Berlin DST changes: last Sunday of March (spring-forward) and
# last Sunday of October (fall-back). Flag calendar days, not hours, since
# the demand-pattern disruption (if any) plausibly spans the whole day.
dst_transition_dates = set()
for year in range(2024, 2027):
    march_sundays = pd.date_range(f"{year}-03-25", f"{year}-03-31", freq="D")
    october_sundays = pd.date_range(f"{year}-10-25", f"{year}-10-31", freq="D")
    dst_transition_dates.add([d for d in march_sundays if d.weekday() == 6][0].date())
    dst_transition_dates.add([d for d in october_sundays if d.weekday() == 6][0].date())

dst_mask = dates.isin(dst_transition_dates)
print(f"\nDST transition day(s) in validation year: {sorted(d for d in dst_transition_dates if d in set(dates))}")
if dst_mask.any():
    dst_mae = abs_err[dst_mask.to_numpy()].mean()
    other_mae = abs_err[~dst_mask.to_numpy()].mean()
    print(f"  DST-day MAE: {dst_mae:.0f} MW vs all-other-days MAE: {other_mae:.0f} MW")

# ---------------------------------------------------------------------------
# 5. Cold snaps: coldest 5% of hours by temperature (lag_24h_temp, the
#    feature the model actually sees) vs the rest.
# ---------------------------------------------------------------------------
temp = val_feat["lag_24h_temp"]
cold_threshold = temp.quantile(0.05)
cold_mask = temp <= cold_threshold
cold_mae = abs_err[cold_mask].mean()
normal_mae = abs_err[~cold_mask].mean()
print(f"\nCold snap threshold (5th pct of lag_24h_temp): {cold_threshold:.1f} C")
print(f"  cold-snap MAE: {cold_mae:.0f} MW vs rest MAE: {normal_mae:.0f} MW")

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(["cold snap (coldest 5%)", "rest of the year"], [cold_mae, normal_mae], color=["#1f77b4", "#7f7f7f"])
ax.set_ylabel("MAE (MW)")
ax.set_title("GBM error: cold snaps vs rest of the year")
fig.tight_layout()
fig.savefig(FIG_DIR / "06_error_cold_snap.png", dpi=120)
plt.close(fig)

print(f"\nPlots written to {FIG_DIR}")
