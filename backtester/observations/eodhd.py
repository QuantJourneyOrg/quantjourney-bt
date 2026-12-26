# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Explicit EODHD capture. Split-only OHLC and lagged weekly capitalization for US equities."""

from __future__ import annotations

import argparse
import time
import warnings
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from http.client import HTTPSConnection
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from backtester.observations._capture import (
    Row,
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

PROVIDER = "EODHD"
SOURCE = "EODHD | filing-lag sensitivity | current statement versions | price only"
_ENDPOINTS = {"income": "Income_Statement", "balance": "Balance_Sheet", "cash": "Cash_Flow"}


def validate_fields(fields: Iterable[str] | None = None) -> tuple[str, ...]:
    """Return the raw inputs needed by the requested fields."""
    return resolve(PROVIDER, fields)


def describe_field(field: str) -> Row:
    return describe(PROVIDER, field)


def _mapping(fields: tuple[str, ...]) -> dict[str, dict[str, str]]:
    return {_ENDPOINTS[k]: v for k, v in selected(PROVIDER, fields).items()}


def _fetch(key: str, endpoint: str, symbol: str, **params: str) -> Any:
    # The provider requires a query token. Avoid HTTP clients that log complete URLs.
    def get() -> tuple[int, dict[str, str], bytes]:
        client = HTTPSConnection("eodhd.com", timeout=30)
        client.set_debuglevel(0)
        try:
            query = urlencode({**params, "fmt": "json", "api_token": key})
            client.request("GET", f"/api/{endpoint}/{symbol}.US?{query}")
            result = client.getresponse()
            return (
                result.status,
                {"Retry-After": result.getheader("Retry-After") or ""},
                result.read(),
            )
        finally:
            client.close()

    return fetch_json(PROVIDER, endpoint, get, time.sleep)


def _statements(
    payload: Row, symbol: str, inputs: tuple[str, ...], start: date, end: date
) -> list[Row]:
    general = payload.get("General", {})
    if general.get("Code") != symbol or general.get("CurrencyCode") != "USD":
        raise ValueError(f"EODHD: expected USD company {symbol}")
    months = {
        name: index
        for index, name in enumerate(
            (
                "January February March April May June July August "
                "September October November December"
            ).split(),
            1,
        )
    }
    month = months.get(general.get("FiscalYearEnd"))
    if not month:
        raise ValueError(f"EODHD: unknown fiscal year end for {symbol}")
    mapping = _mapping(inputs)
    bundle = payload.get("Financials", {})
    tables = {k: bundle.get(k, {}).get("quarterly") for k in mapping}
    if not all(isinstance(v, dict) and v for v in tables.values()):
        raise ValueError(
            f"EODHD: missing quarterly statement for {symbol}. Check coverage and access."
        )
    reports = []
    for stamp in sorted(set().union(*tables.values())):
        day = date.fromisoformat(stamp)
        if day > end or day < start - timedelta(days=1100):
            continue
        if (month - day.month) % 3:
            raise ValueError(f"EODHD: inconsistent fiscal calendar for {symbol} {stamp}")
        report: Row = {
            "symbol": symbol,
            "data_date": stamp,
            "currency": "USD",
            "fiscal_year": day.year + int(day.month > month),
            "quarter": 4 - ((month - day.month) % 12) // 3,
        }
        filings = []
        for table, field_map in mapping.items():
            raw = tables[table].get(stamp)
            if (
                not isinstance(raw, dict)
                or not raw.get("filing_date")
                or date.fromisoformat(raw["filing_date"]) <= day
            ):
                warnings.warn(
                    f"EODHD: excluding {symbol} {stamp}, missing or invalid {table} filing",
                    stacklevel=2,
                )
                break
            if raw.get("date") != stamp or raw.get("currency_symbol") != "USD":
                raise ValueError(f"EODHD: mismatched date or currency for {symbol} {stamp}")
            filings.append(date.fromisoformat(raw["filing_date"]))
            report[table + "_filing"] = raw["filing_date"]
            report.update({name: raw.get(key) for key, name in field_map.items()})
        else:
            report["observed_at"] = (max(filings) + timedelta(days=2)).isoformat() + "T00:00:00Z"
            reports.append(report)
    return reports


def _prices(symbol: str, bars: list[Row], splits: list[Row], start: date, end: date) -> list[Row]:
    if not isinstance(bars, list) or not bars or not isinstance(splits, list):
        raise ValueError(f"EODHD: expected daily bars and a split event list for {symbol}")
    factors = {}
    for event in splits:
        stamp = event["date"]
        numerator, denominator = map(Decimal, event["split"].split("/"))
        if stamp in factors or numerator <= 0 or denominator <= 0:
            raise ValueError(f"EODHD: invalid split for {symbol}")
        factors[stamp] = numerator / denominator
    prices = []
    factor = Decimal(1)
    for bar in sorted(bars, key=lambda row: row["date"], reverse=True):
        stamp = bar["date"]
        if not start <= date.fromisoformat(stamp) <= end:
            raise ValueError(f"EODHD: price outside request for {symbol}")
        values = {k: Decimal(str(bar[k])) / factor for k in ("open", "high", "low", "close")}
        prices.append(
            dict(
                symbol=symbol, date=stamp, **values, adj_close=values["close"], volume=bar["volume"]
            )
        )
        if stamp in factors:
            factor *= factors.pop(stamp)
    if factors:
        raise ValueError(f"EODHD: split without a trading session for {symbol}")
    return prices


def _caps(symbol: str, weekly: Any, prices: list[Row]) -> list[Row]:
    if isinstance(weekly, dict):
        weekly = list(weekly.values())
    if not isinstance(weekly, list) or not weekly:
        raise ValueError(f"EODHD: no historical market cap for {symbol}. Check plan and coverage.")
    observations = {date.fromisoformat(r["date"]): r["value"] for r in weekly}
    if len(observations) != len(weekly):
        raise ValueError(f"EODHD: duplicate market cap observation for {symbol}")
    caps = []
    for bar in prices:
        day = date.fromisoformat(bar["date"])
        for lag in range(1, 11):
            stamp = day - timedelta(days=lag)
            if stamp in observations:
                value = observations[stamp]
                if value is not None and Decimal(str(value)) > 0:
                    caps.append(
                        dict(
                            symbol=symbol,
                            date=day.isoformat(),
                            market_cap=value,
                            observation_date=stamp.isoformat(),
                            age_days=lag,
                        )
                    )
                break
    return caps


def capture_eodhd(
    output: Path,
    *,
    instruments: list[str],
    start: date,
    end: date,
    fields: Iterable[str] | None = None,
) -> None:
    inputs = validate_fields(fields)
    if any(s.endswith(".US") for s in instruments):
        raise ValueError("Supply US symbols without the exchange suffix")
    key = check_request(output, instruments, start, end, "EOD_API_KEY")
    prices = []
    reports = []
    caps = []
    for symbol in instruments:
        payload = _fetch(key, "fundamentals", symbol)
        if not isinstance(payload, dict):
            raise ValueError(f"EODHD: invalid fundamentals for {symbol}")
        reports.extend(_statements(payload, symbol, inputs, start, end))
        dates = {"from": start.isoformat(), "to": end.isoformat()}
        daily = _prices(
            symbol,
            _fetch(key, "eod", symbol, period="d", **dates),
            _fetch(key, "splits", symbol, **dates),
            start,
            end,
        )
        prices.extend(daily)
        if "market_cap" in inputs:
            dates["from"] = (start - timedelta(days=10)).isoformat()
            caps.extend(_caps(symbol, _fetch(key, "historical-market-cap", symbol, **dates), daily))
    save_snapshot(
        output,
        instruments,
        start,
        end,
        SOURCE,
        prices,
        reports,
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
    capture_eodhd(**vars(parser.parse_args()))
