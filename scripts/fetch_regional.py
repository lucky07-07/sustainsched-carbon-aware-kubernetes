"""Fetch regional UK carbon intensity (per DNO region).

Endpoint: GET /regional
Output:   data/raw/regional_carbon.csv (appended)

Usage:
    python scripts/fetch_regional.py
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from scripts.carbon_api import CarbonAPIError, api_get, ensure_raw_dir, logger

OUTPUT_FILE = "regional_carbon.csv"


def fetch_regional() -> pd.DataFrame:
    payload = api_get("/regional")
    rows = []
    fetched_at = datetime.now(timezone.utc).isoformat()
    for snapshot in payload.get("data", []):
        period_from = snapshot.get("from")
        period_to = snapshot.get("to")
        for region in snapshot.get("regions", []):
            intensity = region.get("intensity", {})
            rows.append(
                {
                    "fetched_at": fetched_at,
                    "from": period_from,
                    "to": period_to,
                    "region_id": region.get("regionid"),
                    "dnoregion": region.get("dnoregion"),
                    "shortname": region.get("shortname"),
                    "forecast": intensity.get("forecast"),
                    "index": intensity.get("index"),
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    try:
        df = fetch_regional()
    except CarbonAPIError as exc:
        logger.error("Regional fetch failed: %s", exc)
        return 1

    if df.empty:
        logger.warning("API returned no regional records.")
        return 2

    out = ensure_raw_dir() / OUTPUT_FILE
    write_header = not out.exists()
    df.to_csv(out, mode="a", header=write_header, index=False)
    logger.info("Wrote %d row(s) to %s", len(df), out)
    print(df.head(15).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
