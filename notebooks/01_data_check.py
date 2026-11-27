"""
Milestone 1: data check. Load the raw SMARD/DWD files, look for gaps,
duplicates, outliers and daylight-saving issues, and produce plots. This is
exploration only - nothing here is imported by the pipeline (see PROJECT.md
section 5: "notebooks/ # exploration only, no logic that the pipeline depends
on"). Written as a plain script rather than a .ipynb so it's easy to diff and
re-run headlessly; the plots it writes to docs/figures/ are the artifact that
matters.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Load: SMARD
# ---------------------------------------------------------------------------
load = pd.read_csv(ROOT / "data" / "raw" / "smard_load_raw.csv")
load["ts_utc"] = pd.to_datetime(load["timestamp_utc_ms"], unit="ms", utc=True)
load = load.sort_values("ts_utc").reset_index(drop=True)

print("=== SMARD load ===")
print(f"rows: {len(load)}")
print(f"range (UTC): {load['ts_utc'].min()} to {load['ts_utc'].max()}")

# Gaps/duplicates on the UTC grid (UTC has no DST, so an hourly series should
# be a perfectly regular grid with no gaps and no duplicates regardless of
# daylight saving).
full_grid = pd.date_range(load["ts_utc"].min(), load["ts_utc"].max(), freq="h")
missing_hours = full_grid.difference(load["ts_utc"])
dup_hours = load["ts_utc"][load["ts_utc"].duplicated()]
print(f"missing hours in UTC grid: {len(missing_hours)}")
print(f"duplicate UTC timestamps: {len(dup_hours)}")

n_null = load["load_mw"].isna().sum()
print(f"null load values: {n_null} ({n_null / len(load):.3%})")
if n_null:
    null_ts = load.loc[load["load_mw"].isna(), "ts_utc"]
    print(f"  null range: {null_ts.min()} to {null_ts.max()}")

neg = (load["load_mw"] < 0).sum()
print(f"negative load values: {neg}")

# Simple outlier flag: more than 5x the median absolute deviation from a
# 24h-centered rolling median. Just for spotting obviously broken points here,
# not a cleaning rule yet (that happens in milestone 2).
roll_med = load["load_mw"].rolling(25, center=True, min_periods=5).median()
resid = (load["load_mw"] - roll_med).abs()
mad = resid.rolling(24 * 30, center=True, min_periods=24).median()
outlier_mask = resid > 5 * mad.clip(lower=1)
print(f"rough outlier flags (>5x local MAD): {outlier_mask.sum()}")

# DST check: convert to Europe/Berlin local time and look for the local hour
# that appears twice (fall back, late October) or not at all (spring forward,
# late March) each year.
load_local = load.copy()
load_local["ts_berlin"] = load_local["ts_utc"].dt.tz_convert("Europe/Berlin")
local_naive = load_local["ts_berlin"].dt.tz_localize(None)
dup_local = local_naive[local_naive.duplicated()]
print(f"local (Berlin) clock times that repeat (fall-back hours): {len(dup_local)}")
if len(dup_local):
    print(f"  years affected: {sorted(dup_local.dt.year.unique())}")

# ---------------------------------------------------------------------------
# Weather: DWD Frankfurt temperature
# ---------------------------------------------------------------------------
temp = pd.read_csv(ROOT / "data" / "raw" / "dwd_temperature_raw.csv")
temp["ts_utc"] = pd.to_datetime(temp["MESS_DATUM"].astype(str), format="%Y%m%d%H", utc=True)
# DWD hourly station files are documented in UTC already (no DST jumps in the
# MESS_DATUM grid), unlike SMARD's millisecond timestamps which we already
# treated as UTC above.
temp = temp.sort_values("ts_utc").reset_index(drop=True)

print("\n=== DWD temperature (station 01420, Frankfurt/Main) ===")
print(f"rows: {len(temp)}")
print(f"range (UTC): {temp['ts_utc'].min()} to {temp['ts_utc'].max()}")

temp_full_grid = pd.date_range(temp["ts_utc"].min(), temp["ts_utc"].max(), freq="h")
temp_missing = temp_full_grid.difference(temp["ts_utc"])
print(f"missing hours in UTC grid: {len(temp_missing)}")

n_sentinel = (temp["TT_TU"] == -999).sum()
print(f"sentinel missing values (-999): {n_sentinel} ({n_sentinel / len(temp):.3%})")

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(load["ts_utc"], load["load_mw"], linewidth=0.3)
ax.set_title("SMARD hourly German load, full history")
ax.set_ylabel("MW")
fig.tight_layout()
fig.savefig(FIG_DIR / "01_load_full_history.png", dpi=120)
plt.close(fig)

# Zoom on the week containing the 2026 spring-forward DST transition
# (last Sunday of March = 2026-03-29, clocks 02:00 -> 03:00 CET/CEST) to see
# the daily shape and the missing local hour.
week = load[(load["ts_utc"] >= "2026-03-23") & (load["ts_utc"] < "2026-03-30")]
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(week["ts_utc"], week["load_mw"])
ax.set_title("SMARD load, week of 2026-03-29 DST spring-forward (x-axis in UTC)")
ax.set_ylabel("MW")
fig.tight_layout()
fig.savefig(FIG_DIR / "02_load_one_week_dst.png", dpi=120)
plt.close(fig)

# Load vs temperature scatter as a sanity check of the relationship we're
# hoping to use as a feature later.
merged = pd.merge(load[["ts_utc", "load_mw"]], temp[["ts_utc", "TT_TU"]], on="ts_utc", how="inner")
merged = merged[merged["TT_TU"] != -999]
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(merged["TT_TU"], merged["load_mw"], s=1, alpha=0.1)
ax.set_xlabel("Frankfurt temperature (deg C)")
ax.set_ylabel("Load (MW)")
ax.set_title("Load vs. temperature (sanity check)")
fig.tight_layout()
fig.savefig(FIG_DIR / "03_load_vs_temperature.png", dpi=120)
plt.close(fig)

print(f"\nPlots written to {FIG_DIR}")
