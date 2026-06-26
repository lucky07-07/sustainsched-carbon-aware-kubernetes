"""Fetch historical UK carbon intensity for a date range.

Endpoint: GET /intensity/{from}/{to}     (max 14 days per call)
Output:   data/raw/historical_carbon.csv

Usage:
    python scripts/fetch_historical.py --start 2026-05-01 --end 2026-05-14
    python scripts/fetch_historical.py --days 7
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from scripts.carbon_api import CarbonAPIError, api_get, ensure_raw_dir, logger

OUTPUT_FILE = "historical_carbon.csv"
MAX_WINDOW_DAYS = 14  # API limit per request


def iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%MZ")


def date_chunks(start: datetime, end: datetime, days: int = MAX_WINDOW_DAYS):
    cursor = start
    delta = timedelta(days=days)
    while cursor < end:
        nxt = min(cursor + delta, end)
        yield cursor, nxt
        cursor = nxt


def fetch_window(start: datetime, end: datetime) -> list[dict]:
    payload = api_get(f"/intensity/{iso(start)}/{iso(end)}")
    rows = []
    for item in payload.get("data", []):
        rows.append(
            {
                "region": "UK-National",
                "from": item.get("from"),
                "to": item.get("to"),
                "forecast": item.get("intensity", {}).get("forecast"),
                "actual": item.get("intensity", {}).get("actual"),
                "index": item.get("intensity", {}).get("index"),
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fetch historical UK carbon intensity")
    p.add_argument("--start", help="ISO date YYYY-MM-DD (inclusive)")
    p.add_argument("--end", help="ISO date YYYY-MM-DD (exclusive)")
    p.add_argument("--days", type=int, default=7, help="Lookback window if --start/--end omitted")
    return p.parse_args()


def resolve_range(args: argparse.Namespace) -> tuple[datetime, datetime]:
    if args.start and args.end:
        start = datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc)
        end = datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc)
    else:
        end = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        start = end - timedelta(days=args.days)
    if start >= end:
        raise ValueError("start must be before end")
    return start, end


def main() -> int:
    args = parse_args()
    try:
        start, end = resolve_range(args)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2

    logger.info("Fetching historical carbon intensity from %s to %s", iso(start), iso(end))

    all_rows: list[dict] = []
    for chunk_start, chunk_end in date_chunks(start, end):
        try:
            all_rows.extend(fetch_window(chunk_start, chunk_end))
        except CarbonAPIError as exc:
            logger.error("Window %s..%s failed: %s", iso(chunk_start), iso(chunk_end), exc)
            return 1

    if not all_rows:
        logger.warning("No data returned for the requested range.")
        return 3

    df = pd.DataFrame(all_rows).drop_duplicates(subset=["from", "to"])
    out = ensure_raw_dir() / OUTPUT_FILE
    df.to_csv(out, index=False)
    logger.info("Wrote %d row(s) to %s", len(df), out)
    print(df.head().to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
