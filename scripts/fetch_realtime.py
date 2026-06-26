"""Fetch the current UK national carbon intensity and append to CSV.

Endpoint: GET /intensity
Output:   data/raw/realtime_carbon.csv (appended)

Usage:
    python scripts/fetch_realtime.py
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from scripts.carbon_api import CarbonAPIError, api_get, ensure_raw_dir, logger

OUTPUT_FILE = "realtime_carbon.csv"


def fetch_realtime() -> pd.DataFrame:
    payload = api_get("/intensity")
    records = []
    for item in payload.get("data", []):
        records.append(
            {
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "region": "UK-National",
                "from": item.get("from"),
                "to": item.get("to"),
                "forecast": item.get("intensity", {}).get("forecast"),
                "actual": item.get("intensity", {}).get("actual"),
                "index": item.get("intensity", {}).get("index"),
            }
        )
    return pd.DataFrame(records)


def append_csv(df: pd.DataFrame, path: Path) -> None:
    write_header = not path.exists()
    df.to_csv(path, mode="a", header=write_header, index=False)


def main() -> int:
    try:
        df = fetch_realtime()
    except CarbonAPIError as exc:
        logger.error("Realtime fetch failed: %s", exc)
        return 1

    if df.empty:
        logger.warning("API returned no records.")
        return 2

    out = ensure_raw_dir() / OUTPUT_FILE
    append_csv(df, out)
    logger.info("Wrote %d row(s) to %s", len(df), out)
    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
