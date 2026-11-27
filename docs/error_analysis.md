# Error analysis (milestone 7)

Model: GBM (the best model so far), evaluated on the validation period (2024-11-27 to
2025-11-26), overall MAE 1376.2 MW. Script: `notebooks/02_error_analysis.py`. Plots:
`docs/figures/04_error_by_hour.png`, `05_error_by_daytype.png`, `06_error_cold_snap.png`.

## 1. Error by hour of day

MAE ranges from ~1100 MW overnight (03:00-04:00) to ~1800 MW around midday (13:00-15:00) -
a ~65% difference between the best and worst hour.

**Hypothesis:** overnight demand is dominated by a small set of always-on loads (base
industrial load, heating/cooling in standby, street lighting) that barely vary day to day,
so even a simple lagged model nails it. Midday demand is the net result of many
partly-independent, harder-to-predict swings happening at once - commercial/industrial
activity ramping up, solar generation offsetting grid load by a varying amount depending on
cloud cover (which this project does not model at all - see README limitations) - so the
same lag-based features explain less of the variance.

## 2. Error by day type: weekday / weekend / holiday

| day type | MAE (MW) |
|---|---|
| holiday | 1656 |
| weekday | 1433 |
| weekend | 1206 |

Weekends have the *lowest* error, not the highest - counter to the naive guess that
"unusual" days are always harder. Holidays are clearly the hardest of the three.

**Hypothesis:** weekends are a large (~29% of all days), homogeneous, highly regular
category - the model has plenty of weekend examples to learn a stable pattern from, and one
Saturday looks much like the next. Holidays are a small (~2.5%), heterogeneous category -
Christmas Eve, Whit Monday and Ascension Day have very different demand profiles from each
other despite all being "holiday", so there's less consistent signal to learn from, and the
one calendar feature `is_holiday` can't distinguish between them.

## 3. Bridge days (Bruckentage)

4 bridge days found in the validation year; MAE 1367 MW vs. 1434 MW for other normal
weekdays - essentially the same, if anything slightly *better*.

**Hypothesis (not confirmed, and good to flag as such):** bridge days are often *expected*
by the `lag_24h_load`/`lag_168h_load` features indirectly - a bridge day this month was
also a bridge day last week in a different sense (it still falls on the same weekday as a
normal working day a week prior, which has its own regular pattern) and the most recent
same-weekday lag already captures some of its lower demand if it's a recurring yearly
pattern. With only 4 examples, this is a small-sample result; it would be worth re-checking
once the test year's bridge days are included at the final evaluation, not re-tuning
anything based on this observation now.

## 4. Daylight-saving transition days

2025-03-30 (spring-forward) and 2025-10-26 (fall-back): MAE 1731 MW vs. 1374 MW on all other
days - about +26% worse.

**Hypothesis:** the model has no explicit "is DST transition day" feature, so it has no way
to know these days have one fewer/one extra hour of data, or that people's routines shift by
an hour around the transition (later start on the spring-forward Sunday, as widely
observed). Only ~2 calendar days a year carry this label, so the model essentially always
mispredicts them the same (small, fixed) way the lag-based features would on an ordinary
day. **This is also only a 2-day sample** (one of each transition type in the validation
year) - a real finding, but not a strong statistical one on its own.

## 5. Cold snaps

Coldest 5% of hours by `lag_24h_temp` (<= -0.7°C): MAE 1673 MW vs. 1360 MW for the rest of
the year - about +23% worse.

**Hypothesis:** demand's response to cold is nonlinear and can change faster than a 24h-old
temperature reading captures - a sudden overnight cold snap can push heating demand up well
before the *lagged* temperature feature reflects how cold it has actually become "now".
This also connects to a limitation already noted in `docs/decisions.md` (decision 3):
the model only ever sees a single Frankfurt station's temperature, lagged by 24h, which is a
simplification on two different axes at once (one station as a national proxy, and
yesterday's reading instead of a same-day forecast) - exactly the axis this failure mode
would be expected to show up on.

## Summary

| failure type | MAE (MW) | vs. baseline comparison | n (approx.) |
|---|---|---|---|
| midday hours (13-15h) | ~1770 | vs ~1150 overnight | large (1/8 of all hours) |
| holiday | 1656 | vs 1433 weekday / 1206 weekend | small (~2.5% of days) |
| DST transition day | 1731 | vs 1374 other days | very small (2 days) |
| cold snap (coldest 5%) | 1673 | vs 1360 rest of year | moderate (5% of hours) |
| bridge day | 1367 | vs 1434 normal weekday (not worse) | very small (4 days) |

The two largest, best-supported effects are the hour-of-day pattern (large sample, clear
and consistent shape) and the holiday/cold-snap effects (~20-25% worse, moderate samples).
DST and bridge days are real but single-digit-sample observations - worth mentioning
honestly in the final README, not worth over-interpreting or acting on by adding new
features without checking them against the test year first.
