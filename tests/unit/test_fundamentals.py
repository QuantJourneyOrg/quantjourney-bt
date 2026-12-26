# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""An amendment is another observation. Only its receipt can change the known facts."""

from pathlib import Path

import pandas as pd
import pytest

from backtester.observations.fundamentals import FundamentalData

FILE = Path(__file__).parents[1] / "fixtures/observations/fundamentals.csv"


def quarters():
    return pd.read_csv(FILE).query("symbol=='AAPL'").head(8).copy()


def align(rows, *days, cap=None):
    data = FundamentalData.from_dataframe(rows, source="fixture", synthetic=True, market_cap=cap)
    return data.align(pd.to_datetime(list(days), utc=True), ["AAPL"])


def test_quarter_versions_and_filing_cutoff():
    rows = quarters()
    amendment = rows.iloc[[-2]].copy()
    amendment["observed_at"] = "2023-12-01T00:00:00Z"
    amendment["operating_income"] = 0
    inputs = pd.concat([rows, amendment], ignore_index=True)
    dates = ["2021-12-01", "2023-12-01", "2023-12-04", "2024-06-03"]
    panel = align(inputs, *dates)
    margin = panel["operating_margin"]["AAPL"]
    assert pd.isna(margin.iloc[0]) and pd.isna(margin.iloc[3])
    recent = rows.tail(4)
    assert margin.iloc[1] == pytest.approx(recent.operating_income.sum() / recent.revenue.sum())
    assert margin.iloc[2] == pytest.approx(
        (recent.operating_income.sum() - recent.operating_income.iloc[-2]) / recent.revenue.sum()
    )
    assert panel["data_date"]["AAPL"].iloc[2] == pd.Timestamp("2023-09-30", tz="UTC")
    assert panel["eligible"]["AAPL"].tolist() == [False, True, True, False]
    assert margin.iloc[1] == align(rows, *dates)["operating_margin"]["AAPL"].iloc[1]


def test_balances_growth_and_cap_timing():
    rows = quarters()
    caps = pd.DataFrame({"AAPL": [50000]}, index=["2023-12-01"])
    factors = align(rows, "2023-12-01", "2023-12-04", cap=caps)
    old, new = rows.head(4), rows.tail(4)
    avg = (old.total_assets.iloc[-1] + new.total_assets.iloc[-1]) / 2
    assert factors["cash_return_on_assets"].iloc[0, 0] == pytest.approx(
        new.operating_cash_flow.sum() / avg
    )
    assert factors["revenue_growth"].iloc[0, 0] == pytest.approx(
        new.revenue.sum() / old.revenue.sum() - 1
    )
    assert factors["fcf_yield"].iloc[0, 0] == pytest.approx(new.free_cash_flow.sum() / 50000)
    assert pd.isna(factors["fcf_yield"].iloc[1, 0])


def test_incomplete_flow_gap_and_missing_amendment():
    rows = quarters()
    assert align(rows.drop(index=5), "2023-12-01")["operating_margin"].isna().all().all()
    amended = rows.iloc[[-1]].copy()
    amended["observed_at"] = "2023-12-02T03:00:00Z"
    amended["operating_income"] = None
    margin = align(pd.concat([rows, amended]), "2023-12-01", "2023-12-04")["operating_margin"]
    assert margin.notna().AAPL.tolist() == [True, False]


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("observed_at", "2023-01-02"),
        ("currency", "EUR"),
        ("quarter", 5),
        ("net_income", "inf"),
        ("data_date", "2030-01-01"),
    ],
)
def test_bad_keys_and_amounts(field, bad):
    rows = quarters().astype(object)
    rows.loc[0, field] = bad
    with pytest.raises(ValueError):
        align(rows, "2023-11-30")


def test_duplicate_and_missing_symbols():
    rows = quarters()
    with pytest.raises(ValueError, match="Duplicate"):
        align(pd.concat([rows, rows]), "2024-01-01")
    data = FundamentalData.from_dataframe(rows, source="fixture", synthetic=True)
    with pytest.raises(ValueError, match="No observations"):
        data.align(pd.to_datetime(["2023-12-01"]), ["MSFT"])


def test_empty_sample():
    data = FundamentalData.empty_sample()
    panel = data.align(pd.to_datetime(["2024-01-01"], utc=True), ["AAPL"])
    assert not panel["eligible"].any().any()
    assert panel["operating_margin"].isna().all().all()


def test_reject_midnight_in_a_different_zone():
    data = FundamentalData.from_dataframe(quarters(), source="fixture", synthetic=True)
    with pytest.raises(ValueError, match="UTC midnight"):
        data.align(pd.date_range("2023-12-01", periods=2, tz="America/New_York"), ["AAPL"])
