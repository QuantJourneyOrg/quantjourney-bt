# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Provider field discovery, selective capture, split scaling and redaction."""

import json
from datetime import date
from decimal import Decimal

import pandas as pd
import pytest

from backtester.observations import eodhd, fmp
from backtester.observations.fundamentals import FundamentalData


@pytest.mark.parametrize("provider", [eodhd, fmp])
def test_field_dependencies(provider):
    assert set(provider.validate_fields(["gross_margin"])) == {"gross_profit", "revenue"}
    assert "market_cap" not in provider.validate_fields(["debt_to_assets"])
    assert "market_cap" in provider.validate_fields(["fcf_yield"])
    assert "net_income" in provider.available_fields("income")
    assert provider.describe_field("operating_margin")["source"] == "local"
    with pytest.raises(ValueError, match="adapter does not map"):
        provider.validate_fields(["unknown_input"])
    with pytest.raises(ValueError, match="Unknown category"):
        provider.available_fields("invalid")
    for field in provider.available_fields():
        assert provider.describe_field(field)["name"] == field


def test_partial_archive_and_ratios():
    rows = pd.DataFrame(
        [
            dict(
                symbol="AAPL",
                data_date=f"2023-{month}-28",
                observed_at=f"2023-{month}-29T18:00:00Z",
                fiscal_year=2023,
                quarter=q,
                currency="USD",
                gross_profit=q,
                revenue=10,
            )
            for q, month in enumerate(["03", "06", "09", "12"], 1)
        ]
    )
    data = FundamentalData.from_dataframe(rows, source="fixture", synthetic=True)
    data.require(("gross_margin",))
    with pytest.raises(ValueError, match="market_cap"):
        data.require(("fcf_yield",))
    with pytest.raises(ValueError, match="Unknown strategy"):
        data.require(("not_a_factor",))
    panel = data.align(pd.to_datetime(["2024-01-02"], utc=True), ["AAPL"])
    assert panel["gross_margin"].iloc[0, 0] == 0.25
    assert panel["gross_profit"].iloc[0, 0] == 4
    assert pd.isna(panel["debt_to_assets"].iloc[0, 0])


def test_lag_and_expiration():
    prices = [{"date": f"2025-01-{i:02}"} for i in [3, 4, 13, 14]]
    snapshots = eodhd._caps("AAPL", {"0": {"date": "2025-01-03", "value": 123}}, prices)
    assert [r["age_days"] for r in snapshots] == [1, 10]
    assert [r["market_cap"] for r in snapshots] == [123, 123]


def test_splits_use_raw_ohlc_and_preserve_adjusted_volume():
    bars = [
        dict(date=day, open=100, high=102, low=96, close=98, adjusted_close=7, volume=500)
        for day in ("2024-12-03", "2024-12-04")
    ]
    prices = eodhd._prices(
        "ANET", bars, [dict(date="2024-12-04", split="4/1")], date(2024, 12, 3), date(2024, 12, 4)
    )
    assert prices[0]["close"] == 98
    assert prices[1]["open"] == 25
    assert prices[1]["close"] == prices[1]["adj_close"] == Decimal("24.5")
    assert prices[1]["volume"] == 500
    with pytest.raises(ValueError, match="without a trading session"):
        eodhd._prices(
            "ANET",
            bars,
            [dict(date="2024-12-01", split="4/1")],
            date(2024, 12, 1),
            date(2024, 12, 4),
        )


def test_eodhd_retry_token_and_forbidden_body(monkeypatch, caplog):
    seen = []

    class Transport:
        def __init__(self, host, timeout):
            assert host == "eodhd.com"

        def set_debuglevel(self, level):
            assert level == 0

        def request(self, method, path):
            assert "api_token=private-fixture" in path
            seen.append(method)

        def getresponse(self):
            self.status = 429 if len(seen) == 1 else 403
            return self

        def getheader(self, key):
            return "1"

        def read(self):
            return json.dumps({"message": "private-fixture"}).encode()

        def close(self):
            pass

    monkeypatch.setattr(eodhd, "HTTPSConnection", Transport)
    monkeypatch.setattr(eodhd.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="403") as exc:
        eodhd._fetch("private-fixture", "fundamentals", "AAPL")
    assert len(seen) == 2 and "private-fixture" not in str(exc.value) + caplog.text


def test_eodhd_bad_filing_date():
    row = dict(date="2024-09-30", filing_date="2024-09-30", currency_symbol="USD", totalRevenue=3)
    raw = {
        "General": {"Code": "AAPL", "CurrencyCode": "USD", "FiscalYearEnd": "September"},
        "Financials": {"Income_Statement": {"quarterly": {"2024-09-30": row}}},
    }
    with pytest.warns(UserWarning, match="excluding AAPL"):
        assert not eodhd._statements(
            raw, "AAPL", ("revenue",), date(2024, 1, 1), date(2024, 12, 31)
        )
