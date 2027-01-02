# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Explicit FMP Stable capture for filing-lag research. Replay reads local files only."""

from __future__ import annotations

import argparse
import re
import time
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from backtester.observations._capture import (
    Row,
    _caps,
    check_request,
    describe,
    fetch_json,
    resolve,
    save_snapshot,
    selected,
)
from backtester.observations._capture import (
    available_fields as available_fields,
)

PROVIDER = "FMP"
SOURCE = "FMP Stable | filing-lag sensitivity | current statement versions | price only"
_ENDPOINTS = {
    "income": "income-statement",
    "balance": "balance-sheet-statement",
    "cash": "cash-flow-statement",
}


def validate_fields(fields: Iterable[str] | None = None) -> tuple[str, ...]:
    """Return the raw inputs needed by the requested fields."""
    return resolve(PROVIDER, fields)


def describe_field(field: str) -> Row:
    return describe(PROVIDER, field)


def _mapping(fields: tuple[str, ...]) -> dict[str, dict[str, str]]:
    return {_ENDPOINTS[k]: v for k, v in selected(PROVIDER, fields).items()}


def _fetch(client: httpx.Client, endpoint: str, symbol: str, **params: Any) -> list[Row]:
    def get() -> tuple[int, httpx.Headers, bytes]:
        response = client.get(endpoint, params={"symbol": symbol, **params})
        return response.status_code, response.headers, response.content

    rows = fetch_json(PROVIDER, endpoint, get, time.sleep)
    if (
        not isinstance(rows, list)
        or not rows
        or any(not isinstance(row, dict) or row.get("symbol") != symbol for row in rows)
    ):
        raise ValueError(f"Expected nonempty {endpoint} rows for {symbol}")
    return rows


def _statements(
    client: httpx.Client,
    symbol: str,
    limit: int,
    inputs: tuple[str, ...] | None = None,
    *,
    start: date | None = None,
    end: date | None = None,
) -> list[Row]:
    reports: dict[date, Row] = {}
    seen: set[tuple[str, date]] = set()
    tables = _mapping(inputs or validate_fields())
    for endpoint, fields in tables.items():
        for row in _fetch(client, endpoint, symbol, period="quarter", limit=limit):
            day = date.fromisoformat(row["date"])
            if (end and day > end) or (start and day < start - timedelta(days=1100)):
                continue
            filed = date.fromisoformat(row["filingDate"])
            quarter = row["period"]
            if (endpoint, day) in seen:
                raise ValueError("Ambiguous FMP statement versions")
            seen.add((endpoint, day))
            if (
                row["reportedCurrency"] != "USD"
                or not re.fullmatch("Q[1-4]", quarter)
                or filed <= day
            ):
                raise ValueError(f"Require a USD fiscal quarter with a later filing for {symbol}")
            accepted = row.get("acceptedDate")
            if accepted:
                filed = max(filed, date.fromisoformat(accepted[:10]))
            # Use a full calendar-day delay. Never infer intraday availability from a date.
            observed = datetime.combine(filed + timedelta(days=2), datetime.min.time(), tzinfo=UTC)
            identity = {
                "symbol": symbol,
                "data_date": day.isoformat(),
                "fiscal_year": int(row["fiscalYear"]),
                "quarter": int(quarter[1]),
                "currency": "USD",
            }
            report = reports.setdefault(day, dict(identity))
            if any(report[k] != v for k, v in identity.items()):
                raise ValueError("Inconsistent FMP fiscal period")
            report["observed_at"] = max(report.get("observed_at", observed), observed)
            report[endpoint + "_filing"] = row["filingDate"]
            report[endpoint + "_accepted"] = accepted
            report.update({name: row.get(key) for key, name in fields.items()})
    if len(seen) != len(reports) * len(tables):
        raise ValueError(f"Unmatched statement dates for {symbol}")
    return list(reports.values())


def capture_fmp(
    output: Path,
    *,
    instruments: list[str],
    start: date,
    end: date,
    fields: Iterable[str] | None = None,
) -> None:
    """Save a new normalized snapshot. Never replace or merge an existing capture."""
    inputs = validate_fields(fields)
    key = check_request(output, instruments, start, end, "FMP_API_KEY")
    captured = datetime.now(UTC)
    statements: list[Row] = []
    prices: list[Row] = []
    caps: list[Row] = []
    with httpx.Client(
        base_url="https://financialmodelingprep.com/stable/",
        headers={"apikey": key},
        timeout=30,
        trust_env=False,
        follow_redirects=False,
    ) as client:
        for symbol in instruments:
            statements.extend(
                _statements(
                    client,
                    symbol,
                    max(12, 4 * (captured.year - start.year + 4)),
                    inputs,
                    start=start,
                    end=end,
                )
            )
            lower = start
            # Bound daily requests to one year. These Stable routes use dates, not page numbers.
            while lower <= end:
                upper = min(end, date(lower.year, 12, 31))
                window = {"from": lower.isoformat(), "to": upper.isoformat()}
                for endpoint, target in (
                    ("historical-price-eod/full", prices),
                    ("historical-market-capitalization", caps),
                ):
                    if target is caps and "market_cap" not in inputs:
                        continue
                    first = (
                        lower - timedelta(days=10) if target is caps and lower == start else lower
                    )
                    for row in _fetch(
                        client, endpoint, symbol, **{**window, "from": first.isoformat()}
                    ):
                        day = date.fromisoformat(row["date"])
                        if not first <= day <= upper:
                            raise ValueError(f"Unexpected date from {endpoint}")
                        data: Row = {"symbol": symbol, "date": day.isoformat()}
                        if target is prices:
                            data.update(
                                {
                                    field: row[field]
                                    for field in ("open", "high", "low", "close", "volume")
                                }
                            )
                            # Split-adjusted price return only. Keep all four prices on one basis.
                            data["adj_close"] = row["close"]
                        else:
                            data["value"] = row["marketCap"]
                        target.append(data)
                lower = upper + timedelta(days=1)
    if "market_cap" in inputs:
        caps = [
            record
            for symbol in instruments
            for record in _caps(
                symbol,
                [r for r in caps if r["symbol"] == symbol],
                [r for r in prices if r["symbol"] == symbol],
            )
        ]
    save_snapshot(
        output,
        instruments,
        start,
        end,
        SOURCE,
        prices,
        statements,
        caps,
        inputs,
        datetime.now(UTC).isoformat(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument(
        "--fields", type=lambda s: s.split(","), help="Comma-separated input fields or ratios"
    )
    parser.add_argument("instruments", nargs="+")
    capture_fmp(**vars(parser.parse_args()))
