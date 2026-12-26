# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Offline checks for selective capture. Neither workflow needs a network connection."""

from datetime import date

import pandas as pd
import pytest

from backtester.observations import eodhd, fmp
from strategies.fundamentals import read_archive


@pytest.mark.parametrize("provider", [fmp, eodhd])
def test_income_only_capture(provider, tmp_path, monkeypatch):
    folder = tmp_path / "capture"
    bars = [
        dict(symbol="AAPL", date=day, open=10, high=11, low=9, close=10, volume=20)
        for day in ["2024-01-02", "2024-01-03"]
    ]
    periods = ["2022-12-31", "2023-03-31", "2023-06-30", "2023-09-30"]

    def fetch(client, endpoint, symbol, **kwargs):
        assert symbol == "AAPL"
        if endpoint in {"historical-price-eod/full", "eod"}:
            return bars
        if endpoint == "splits":
            return []
        if endpoint == "fundamentals":
            statements = {
                day: dict(
                    date=day,
                    filing_date="2023-11-02",
                    currency_symbol="USD",
                    grossProfit=4,
                    totalRevenue=10,
                )
                for day in periods
            }
            return {
                "General": {"Code": "AAPL", "CurrencyCode": "USD", "FiscalYearEnd": "September"},
                "Financials": {"Income_Statement": {"quarterly": statements}},
            }
        assert endpoint == "income-statement"
        return [
            dict(
                symbol=symbol,
                date=day,
                reportedCurrency="USD",
                filingDate="2023-11-02",
                fiscalYear=2023,
                period=f"Q{q}",
                grossProfit=4,
                revenue=10,
            )
            for q, day in enumerate(periods, 1)
        ]

    monkeypatch.setattr(provider, "_fetch", fetch)
    monkeypatch.setenv("FMP_API_KEY", "fixture")
    monkeypatch.setenv("EOD_API_KEY", "fixture")
    capture = fmp.capture_fmp if provider is fmp else eodhd.capture_eodhd
    capture(
        folder,
        instruments=["AAPL"],
        start=date(2024, 1, 2),
        end=date(2024, 1, 3),
        fields=["gross_margin"],
    )
    assert not (folder / "market_cap.csv").exists()
    data = read_archive(folder / "fundamentals.csv")
    assert data.fields == {"gross_profit", "revenue"}
    panel = data.align(pd.to_datetime(["2024-01-02"], utc=True), ["AAPL"])
    assert panel["gross_margin"].iloc[0, 0] == 0.4
    assert all("fixture" not in p.read_text() for p in folder.iterdir())


def test_weekly_cap_lineage_on_replay(tmp_path):
    from pathlib import Path

    source = Path(__file__).parents[1] / "fixtures/observations/fundamentals.csv"
    file = tmp_path / "fundamentals.csv"
    frame = pd.read_csv(source, dtype=str)
    frame["source"] = "EODHD test fixture"
    frame.to_csv(file, index=False)
    cap = tmp_path / "market_cap.csv"

    def write(stamp, days):
        pd.DataFrame(
            [
                dict(
                    date="2024-06-28",
                    symbol="AAPL",
                    market_cap=10,
                    observation_date=stamp,
                    age_days=days,
                )
            ]
        ).to_csv(cap, index=False)

    write("2024-06-27", 1)
    first = read_archive(file)
    write("2024-06-26", 2)
    assert read_archive(file).digest != first.digest
    for stamp, days in [("2024-06-29", 1), ("2024-06-27", 2), ("2024-06-01", 27)]:
        write(stamp, days)
        with pytest.raises(ValueError, match="age_days"):
            read_archive(file)


def test_later_statement_cannot_break_an_earlier_capture(monkeypatch):
    def fetch(*args, **kwargs):
        return [
            dict(date="2026-03-31"),
            dict(
                date="2023-12-31",
                filingDate="2024-02-02",
                fiscalYear=2023,
                period="Q4",
                reportedCurrency="USD",
                revenue=10,
            ),
        ]

    monkeypatch.setattr(fmp, "_fetch", fetch)
    rows = fmp._statements(
        None, "AAPL", 8, ("revenue",), start=date(2024, 1, 1), end=date(2024, 12, 31)
    )
    assert len(rows) == 1 and rows[0]["revenue"] == 10
