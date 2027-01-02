# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Shared statement field definitions, request validation and private snapshot writing."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Iterable, Mapping
from datetime import date, timedelta
from decimal import Decimal
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import httpx
import pandas as pd

from backtester.local_data import prepare_local_data
from backtester.observations.fundamentals import (
    DEFAULT_FIELDS,
    FLOW_FIELDS,
    RATIOS,
    FundamentalData,
)

# Normalized name -> statement family, FMP key, EODHD key.
FIELDS = {
    "revenue": ("income", "revenue", "totalRevenue"),
    "operating_income": ("income", "operatingIncome", "operatingIncome"),
    "net_income": ("income", "netIncome", "netIncome"),
    "gross_profit": ("income", "grossProfit", "grossProfit"),
    "cost_of_revenue": ("income", "costOfRevenue", "costOfRevenue"),
    "ebit": ("income", "ebit", "ebit"),
    "ebitda": ("income", "ebitda", "ebitda"),
    "research_and_development": ("income", "researchAndDevelopmentExpenses", "researchDevelopment"),
    "interest_expense": ("income", "interestExpense", "interestExpense"),
    "income_before_tax": ("income", "incomeBeforeTax", "incomeBeforeTax"),
    "income_tax_expense": ("income", "incomeTaxExpense", "incomeTaxExpense"),
    "total_assets": ("balance", "totalAssets", "totalAssets"),
    "total_debt": ("balance", "totalDebt", "shortLongTermDebtTotal"),
    "equity": ("balance", "totalStockholdersEquity", "totalStockholderEquity"),
    "current_assets": ("balance", "totalCurrentAssets", "totalCurrentAssets"),
    "current_liabilities": ("balance", "totalCurrentLiabilities", "totalCurrentLiabilities"),
    "inventory": ("balance", "inventory", "inventory"),
    "short_term_debt": ("balance", "shortTermDebt", "shortTermDebt"),
    "long_term_debt": ("balance", "longTermDebt", "longTermDebt"),
    "cash_and_equivalents": ("balance", "cashAndCashEquivalents", "cashAndEquivalents"),
    "operating_cash_flow": ("cash", "operatingCashFlow", "totalCashFromOperatingActivities"),
    "free_cash_flow": ("cash", "freeCashFlow", "freeCashFlow"),
    "capital_expenditure": ("cash", "capitalExpenditure", "capitalExpenditures"),
    "dividends_paid": ("cash", "netDividendsPaid", "dividendsPaid"),
}
Row = dict[str, Any]


def available_fields(category: str | None = None) -> tuple[str, ...]:
    """List raw quarterly fields, market capitalization and locally calculated ratios."""
    families = {name: spec[0] for name, spec in FIELDS.items()}
    families.update({k: "ratios" for k in RATIOS})
    families["market_cap"] = "market"
    if category is not None and category not in families.values():
        raise ValueError(
            f"Unknown category {category!r}. Choose from {sorted(set(families.values()))}"
        )
    return tuple(sorted(k for k, v in families.items() if not category or v == category))


def resolve(provider: str, fields: Iterable[str] | None) -> tuple[str, ...]:
    """Translate requested ratios into only the inputs needed for retrieval."""
    if isinstance(fields, str):
        raise ValueError("Supply field names as a sequence")
    wanted = tuple(fields) if fields is not None else (*DEFAULT_FIELDS, "market_cap")
    if not wanted:
        raise ValueError("Request at least one statement field")
    unsupported = set(wanted) - set(available_fields())
    if unsupported:
        raise ValueError(
            f"{provider} adapter does not map {sorted(unsupported)}. "
            f"Available fields: {', '.join(available_fields())}"
        )
    inputs = {name for field in wanted for name in RATIOS.get(field, (field,))}
    if inputs == {"market_cap"}:
        raise ValueError("Include at least one financial statement field")
    return tuple(sorted(inputs))


def describe(provider: str, field: str) -> Row:
    if field == "market_cap":
        return {
            "name": field,
            "category": "market",
            "source": provider,
            "frequency": "weekly" if provider == "EODHD" else "daily",
            "unit": "USD",
        }
    resolve(provider, [field])
    if field in RATIOS:
        return {"name": field, "category": "ratios", "source": "local", "requires": RATIOS[field]}
    family, fmp, eod = FIELDS[field]
    return {
        "name": field,
        "category": family,
        "source": provider,
        "key": fmp if provider == "FMP" else eod,
        "unit": "USD",
        "frequency": "quarterly flow" if field in FLOW_FIELDS else "period-end balance",
    }


def selected(provider: str, fields: Iterable[str]) -> dict[str, dict[str, str]]:
    tables: dict[str, dict[str, str]] = {}
    for name in fields:
        if name == "market_cap":
            continue
        category, fmp, eod = FIELDS[name]
        tables.setdefault(category, {})[fmp if provider == "FMP" else eod] = name
    return tables


def check_request(output: Path, instruments: list[str], start: date, end: date, env: str) -> str:
    if output.exists():
        raise FileExistsError("Choose a new directory or reuse the saved files offline")
    if (
        not instruments
        or len(set(instruments)) != len(instruments)
        or start > end
        or any(not re.fullmatch(r"[A-Z0-9][A-Z0-9.\-]{0,31}", s) for s in instruments)
    ):
        raise ValueError("Require unique symbols and an ordered date range")
    key = os.environ.get(env, "")
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise ValueError(f"Set {env} for explicit capture")
    return key


def fetch_json(
    provider: str,
    endpoint: str,
    get: Callable[[], tuple[int, Mapping[str, str], bytes]],
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """Never include request URLs, headers or response bodies in errors."""
    for attempt in range(4):
        try:
            status, headers, body = get()
        except (httpx.TransportError, OSError, HTTPException):
            if attempt == 3:
                raise RuntimeError(f"{provider} transport failed for {endpoint}") from None
            sleep(2**attempt)
            continue
        if status == 200:
            try:
                return json.loads(body, parse_float=Decimal)
            except ValueError:
                raise ValueError(f"Invalid {provider} JSON for {endpoint}") from None
        if status not in (429, 500, 502, 503, 504) or attempt == 3:
            hint = {
                401: " (check credentials)",
                403: " (check endpoint access)",
                429: " (rate limit)",
            }.get(status, "")
            raise RuntimeError(f"{provider} {endpoint} returned HTTP {status}{hint}")
        delay = headers.get("Retry-After")
        if delay and (not delay.isdecimal() or len(delay) > 3 or int(delay) > 120):
            raise RuntimeError(f"{provider} request deferred. Respect the provider retry interval.")
        sleep(max(2**attempt, int(delay or 0)))
    raise RuntimeError("Retries exhausted")


def _caps(symbol: str, weekly: list[Row], prices: list[Row]) -> list[Row]:
    """Use only the last positive observation strictly before the decision."""
    observations = {date.fromisoformat(r["date"]): r["value"] for r in weekly}
    if len(observations) != len(weekly):
        raise ValueError(f"Provider: duplicate market cap observation for {symbol}")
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


def save_snapshot(
    output: Path,
    instruments: list[str],
    start: date,
    end: date,
    source: str,
    prices: list[Row],
    statements: list[Row],
    caps: list[Row],
    fields: tuple[str, ...],
    captured: str,
) -> None:
    daily = pd.DataFrame(prices).sort_values(["date", "symbol"])
    # A later report cannot establish field coverage for this replay.
    financials = pd.DataFrame(
        [row for row in statements if str(row["observed_at"])[:10] < end.isoformat()]
    )
    if financials.empty or set(financials.symbol) != set(instruments):
        raise ValueError(f"{source}: incomplete statement universe")
    for field in fields:
        if field != "market_cap" and (field not in financials or financials[field].isna().all()):
            raise ValueError(
                f"{source}: no usable {field} in this response. Check plan and coverage."
            )
    financials["source"] = source
    financials["synthetic"] = False
    financials["ingested_at"] = captured
    prepare_local_data(daily, instruments=instruments, start=start.isoformat(), end=end.isoformat())
    files = {"prices": daily, "fundamentals": financials.sort_values(["symbol", "data_date"])}
    cap = None
    if "market_cap" in fields:
        if not caps:
            raise ValueError("No market capitalization coverage for the requested period")
        frame = pd.DataFrame(caps).sort_values(["date", "symbol"])
        cap = frame.pivot(index="date", columns="symbol", values="market_cap")
        if set(cap.columns) != set(instruments) or (cap <= 0).any().any():
            raise ValueError("Incomplete or invalid market capitalization coverage")
        if source.startswith("FMP") and (
            cap.isna().any().any() or set(cap.index) != set(daily.date)
        ):
            raise ValueError("Incomplete FMP market capitalization coverage")
        files["market_cap"] = frame
    FundamentalData.from_dataframe(financials, source=source, market_cap=cap)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir(mode=0o700)
        for name, frame in files.items():
            frame.to_csv(bundle / (name + ".csv"), index=False)
        if output.exists():
            raise FileExistsError(output)
        bundle.rename(output)
