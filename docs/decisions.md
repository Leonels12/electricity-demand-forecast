# Decisions log

Every decision that affects results or reproducibility goes here, in the order it was made.

## 1. Data sources (2026-11-27)

Checked per PROJECT.md section 3, step 0.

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
`holidays.Germany(subdiv="BY")` for Bavaria-specific holidays (the brief's suggestion).
No licence or access issue — it's a plain pip install.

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
  it is not a bug to paper over.** This is also exactly why the brief's "never shuffle"
  rule matters along this axis too: UTC order is unambiguous, but naive dictionaries/joins
  keyed on local wall-clock time would silently merge the two fall-back hours.

**DWD temperature** (station 01420 Frankfurt/Main, 402,382 rows, 1981-01-01 to 2026-11-26 UTC):
- 1 missing hour in the UTC grid, 80 sentinel `-999` values (0.02%) to be treated as missing
  and filled in the cleaning step. Both negligible.
- Only the portion overlapping the load series (2014-12-29 onward) will actually be used.

**Cross-check:** a load-vs-temperature scatter (`03_load_vs_temperature.png`) shows the
expected U/V shape - higher load at both cold and hot temperatures, minimum demand around
15-20°C - which also confirms the two series are correctly time-aligned after merging (a
timestamp bug would most likely show up as a shapeless cloud instead).

### Libraries implied directly by the brief (not a new addition, noted for the record)

The brief itself names or clearly implies: pandas/numpy (data handling), requests
(downloading), matplotlib (plots), scikit-learn (linear model, also used later for a small
MLP instead of adding a deep-learning framework — see decision below), LightGBM (gradient
boosting, named explicitly), `holidays` (named explicitly), pytest (tests, implied by
"tests/" in the planned structure). These are being installed as part of milestone 1/4/5
setup rather than asked about individually, since the brief already specifies them.
