# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Exercise capture and replay with a local HTTP transport. Never use a provider key."""

from datetime import date

import httpx
import pandas as pd
import pytest

from backtester.observations import fmp
from strategies.fundamentals import read_archive


@pytest.mark.parametrize("incomplete", [False, True])
def test_capture_and_offline_replay(incomplete, tmp_path, monkeypatch):
    client = httpx.Client
    waits = []
    requests = []

    def serve(request):
        assert request.headers["apikey"] == "fixture"
        assert "apikey" not in request.url.params
        route = request.url.path.removeprefix("/stable/")
        requests.append(route)
        if len(requests) == 1:
            return httpx.Response(429, headers={"Retry-After": "3"})
        statements = {
            "income-statement": dict(revenue=200, operatingIncome=25, netIncome=18),
            "balance-sheet-statement": dict(
                totalAssets=100, totalDebt=45, totalStockholdersEquity=50
            ),
            "cash-flow-statement": dict(operatingCashFlow=45, freeCashFlow=35),
        }
        if route in statements:
            assert request.url.params["period"] == "quarter"
            rows = []
            for q, day in enumerate(["2022-03-31", "2022-06-30", "2022-09-30", "2022-12-31"], 1):
                filed = (date.fromisoformat(day) + fmp.timedelta(days=30)).isoformat()
                row = dict(
                    symbol="AAPL",
                    date=day,
                    period=f"Q{q}",
                    fiscalYear="2022",
                    filingDate=filed,
                    reportedCurrency="USD",
                    acceptedDate=filed + " 18:07:12",
                )
                row.update(statements[route])
                rows.append(row)
            if incomplete and route == "cash-flow-statement":
                rows.pop()
            return httpx.Response(200, json=rows)
        assert route in ("historical-market-capitalization", "historical-price-eod/full")
        day = "2023-12-29" if request.url.params["from"].startswith("2023") else "2024-01-02"
        return httpx.Response(
            200,
            json=(
                [dict(symbol="AAPL", date="2023-12-28", marketCap=19999)]
                if day == "2023-12-29" and route == "historical-market-capitalization"
                else []
            )
            + [
                dict(
                    symbol="AAPL",
                    date=day,
                    open=100,
                    high=110,
                    low=90,
                    close=102,
                    volume=1000,
                    marketCap=20000,
                )
            ],
        )

    monkeypatch.setattr(
        fmp.httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(serve), **kw)
    )
    monkeypatch.setattr(fmp.time, "sleep", waits.append)
    monkeypatch.setenv("FMP_API_KEY", "fixture")
    out = tmp_path / "capture"
    args = dict(instruments=["AAPL"], start=date(2023, 12, 29), end=date(2024, 1, 2))
    if incomplete:
        with pytest.raises(ValueError, match="Unmatched"):
            fmp.capture_fmp(out, **args)
        assert not out.exists()
        return
    fmp.capture_fmp(out, **args)
    assert waits == [3]
    assert requests.count("historical-price-eod/full") == 2
    assert all("fixture" not in path.read_text() for path in out.iterdir())
    data = read_archive(out / "fundamentals.csv")
    times = pd.to_datetime(["2023-02-01", "2023-02-02"], utc=True)
    margin = data.align(times, ["AAPL"])["operating_margin"]
    assert pd.isna(margin.iloc[0, 0]) and margin.iloc[1, 0] == 0.125
    assert "filing-lag" in data.source
    prices = pd.read_csv(out / "prices.csv")
    assert prices.close.equals(prices.adj_close)
    caps = pd.read_csv(out / "market_cap.csv")
    assert (caps.observation_date < caps.date).all()
    assert caps.iloc[-1].observation_date == "2023-12-29"
