"""
Download and lightly load raw data. No cleaning or feature engineering here on
purpose (see features.py) - this file only gets data from its source onto disk,
as close to the original as possible, so the raw files can always be
regenerated and inspected independently of any later processing.
"""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def _session_with_retries() -> requests.Session:
    """A requests Session that retries transient network errors (SMARD's
    server occasionally resets the connection under many requests in a row)
    with exponential backoff, instead of letting one flaky request kill the
    whole download."""
    session = requests.Session()
    retry = Retry(
        total=5,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

SMARD_BASE = "https://www.smard.de/app/chart_data"
SMARD_FILTER_TOTAL_LOAD = "410"
SMARD_REGION_GERMANY = "DE"
SMARD_RESOLUTION = "hour"

DWD_HOURLY_TEMP_BASE = (
    "https://opendata.dwd.de/climate_environment/CDC/observations_germany/"
    "climate/hourly/air_temperature"
)


def download_smard_load(out_path: Path = RAW_DIR / "smard_load_raw.csv") -> pd.DataFrame:
    """
    Download all available hourly total-load ("Netzlast") values for Germany
    from SMARD. The SMARD website has no official API; this uses the same
    JSON endpoints the website itself calls to draw its charts (documented at
    https://github.com/bundesAPI/smard-api), which need no authentication.

    SMARD splits the series into many small JSON chunks. We first ask for the
    list of chunk timestamps ("index"), then download every chunk and
    concatenate them. Timestamps from SMARD are Unix milliseconds in UTC;
    kept as UTC here on purpose and converted to Europe/Berlin local time only
    later in the cleaning step, where daylight-saving transitions are handled
    explicitly instead of silently.
    """
    session = _session_with_retries()
    index_url = (
        f"{SMARD_BASE}/{SMARD_FILTER_TOTAL_LOAD}/{SMARD_REGION_GERMANY}/"
        f"index_{SMARD_RESOLUTION}.json"
    )
    index = session.get(index_url, timeout=30).json()
    chunk_timestamps = index["timestamps"]
    print(f"SMARD: {len(chunk_timestamps)} chunks to download")

    frames = []
    for i, ts in enumerate(chunk_timestamps):
        chunk_url = (
            f"{SMARD_BASE}/{SMARD_FILTER_TOTAL_LOAD}/{SMARD_REGION_GERMANY}/"
            f"{SMARD_FILTER_TOTAL_LOAD}_{SMARD_REGION_GERMANY}_{SMARD_RESOLUTION}_{ts}.json"
        )
        resp = session.get(chunk_url, timeout=30)
        resp.raise_for_status()
        series = resp.json()["series"]
        frames.append(pd.DataFrame(series, columns=["timestamp_utc_ms", "load_mw"]))
        if (i + 1) % 50 == 0 or i + 1 == len(chunk_timestamps):
            print(f"  downloaded {i + 1}/{len(chunk_timestamps)} chunks")
        time.sleep(0.1)  # be polite to a free public endpoint, no rate limit documented

    df = pd.concat(frames, ignore_index=True)
    # Chunks overlap at their edges; keep one copy of each timestamp.
    df = df.drop_duplicates(subset="timestamp_utc_ms").sort_values("timestamp_utc_ms")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"SMARD: saved {len(df)} rows to {out_path}")
    return df


def download_dwd_temperature(
    station_id: str,
    out_path: Path = RAW_DIR / "dwd_temperature_raw.csv",
) -> pd.DataFrame:
    """
    Download hourly 2m air temperature for one DWD station and combine the
    'historical' (quality-checked, frozen) and 'recent' (last ~500 days,
    updated regularly) parts into one raw file.

    station_id must be the 5-digit DWD station id as a string, e.g. "01420".
    """
    session = _session_with_retries()
    frames = []
    # Historical files are named stundenwerte_TU_<id>_<start>_<end>_hist.zip
    # (with a date range); recent files have no date range at all, just
    # stundenwerte_TU_<id>_akt.zip - hence the different regexes below.
    patterns = {
        "historical": rf'href="(stundenwerte_TU_{station_id}_\d+_\d+_hist\.zip)"',
        "recent": rf'href="(stundenwerte_TU_{station_id}_akt\.zip)"',
    }
    import re

    for period, pattern in patterns.items():
        listing_url = f"{DWD_HOURLY_TEMP_BASE}/{period}/"
        listing = session.get(listing_url, timeout=30).text
        matches = re.findall(pattern, listing)
        if not matches:
            print(f"DWD: no {period} file found for station {station_id}, skipping")
            continue
        filename = matches[0]
        zip_bytes = session.get(listing_url + filename, timeout=60).content
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            data_file = [n for n in zf.namelist() if n.startswith("produkt_tu_")][0]
            with zf.open(data_file) as f:
                # DWD CSVs are ';'-separated, values -999 mean missing.
                part = pd.read_csv(f, sep=";", skipinitialspace=True)
        frames.append(part)
        print(f"DWD: {period} part has {len(part)} rows")

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset="MESS_DATUM").sort_values("MESS_DATUM")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"DWD: saved {len(df)} rows to {out_path}")
    return df


PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


def clean_load(raw_path: Path = RAW_DIR / "smard_load_raw.csv") -> pd.Series:
    """
    Load -> trimmed, UTC-indexed Series of load_mw.

    Per the milestone 1 data check (docs/decisions.md): the raw file has a
    handful of null rows at the very start (before SMARD's real coverage
    begins) and a longer run of null rows at the very end (hours that are
    simply in the future relative to download time, an artefact of SMARD's
    fixed weekly chunks). Both ends are trimmed. Any null found *between* the
    first and last real values would be a genuine gap - none exist today, but
    we raise instead of silently dropping/filling one if it ever appears, so
    a future re-download with a real gap doesn't pass through unnoticed.
    """
    df = pd.read_csv(raw_path)
    ts = pd.to_datetime(df["timestamp_utc_ms"], unit="ms", utc=True)
    s = pd.Series(df["load_mw"].to_numpy(), index=ts, name="load_mw").sort_index()

    first_valid = s.first_valid_index()
    last_valid = s.last_valid_index()
    s = s.loc[first_valid:last_valid]

    remaining_nulls = s.isna().sum()
    if remaining_nulls:
        raise ValueError(
            f"{remaining_nulls} null load value(s) remain inside the trimmed range - "
            "this is a genuine interior gap, not the known leading/trailing padding. "
            "Decide how to handle it explicitly rather than let it pass silently."
        )
    return s


def clean_temperature(raw_path: Path = RAW_DIR / "dwd_temperature_raw.csv") -> pd.Series:
    """
    DWD temperature -> UTC-indexed Series of temperature_c, reindexed to a
    complete hourly grid and with small gaps (the -999 sentinel and the one
    missing hour found in milestone 1) linearly interpolated.

    Note (limitation, recorded in docs/decisions.md / README): interpolating
    actual observed temperature fills small historical gaps reasonably, but a
    real-time forecasting system would only have a temperature *forecast*
    available for future hours, not the true observed value used here. This
    project uses observed temperature throughout, which is a known
    simplification, not a leakage bug - we are not claiming to reproduce what
    a live system could have known, only evaluating how useful temperature is
    as a feature once observed.
    """
    df = pd.read_csv(raw_path)
    ts = pd.to_datetime(df["MESS_DATUM"].astype(str), format="%Y%m%d%H", utc=True)
    s = pd.Series(df["TT_TU"].to_numpy(), index=ts, name="temperature_c").sort_index()
    s = s.astype(float).replace(-999, float("nan"))

    full_grid = pd.date_range(s.index.min(), s.index.max(), freq="h")
    s = s.reindex(full_grid)
    # limit=48: covers the two known station outages inside our data range
    # (34h on 2025-05-04/05 and 10h on 2025-11-20/21 - see docs/decisions.md),
    # while still refusing to paper over a long real outage by leaving it NaN.
    s = s.interpolate(method="time", limit=48)
    return s


def build_clean_dataset(out_path: Path = PROCESSED_DIR / "clean_hourly.csv") -> pd.DataFrame:
    """Merge the cleaned load and temperature series onto the load's own
    hourly grid (load is the target series, so it defines the rows) and save
    the result. This is the one file every later step (features, models,
    evaluation) reads from, so cleaning only ever happens here, once."""
    load = clean_load()
    temperature = clean_temperature()
    df = pd.DataFrame({"load_mw": load}).join(temperature, how="left")

    # Trim any remaining edge where temperature is unavailable (e.g. DWD's
    # "recent" feed can lag slightly behind SMARD's own publication lag) so
    # every row in the saved file has both a load value and a temperature
    # value. This mirrors the leading/trailing trim already done for load.
    first = df["temperature_c"].first_valid_index()
    last = df["temperature_c"].last_valid_index()
    dropped = len(df) - len(df.loc[first:last])
    df = df.loc[first:last]
    remaining_gap = df["temperature_c"].isna().sum()
    if remaining_gap:
        raise ValueError(
            f"{remaining_gap} interior temperature gap(s) longer than the 48h interpolation "
            "limit remain - decide how to handle before proceeding."
        )
    if dropped:
        print(f"Note: trimmed {dropped} edge row(s) where temperature was unavailable.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index_label="timestamp_utc")
    print(f"Saved cleaned dataset: {len(df)} rows, {df.index.min()} to {df.index.max()} -> {out_path}")
    return df


if __name__ == "__main__":
    download_smard_load()
    # Station chosen and documented in docs/decisions.md.
    download_dwd_temperature(station_id="01420")
    build_clean_dataset()
