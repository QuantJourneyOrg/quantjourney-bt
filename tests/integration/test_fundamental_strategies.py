# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Run the examples offline. Reconstruct the ledger independently from opening fills."""

import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest

from strategies.example_weights_42_cross_sectional_quality import Quality
from strategies.example_weights_43_value import Value
from strategies.example_weights_44_quality_value import QualityValue
from strategies.example_weights_45_fundamental_momentum import FundamentalMomentum
from strategies.example_weights_46_quality_price_momentum import QualityPriceMomentum
from strategies.example_weights_47_absolute_screen import AbsoluteScreen
from strategies.example_weights_48_fundamental_improvement import FundamentalImprovement
from strategies.example_weights_49_sequential_screen import SequentialScreen
from strategies.example_weights_50_trend_confirmation import TrendConfirmation
from strategies.fundamentals import run_study

ARCHIVE = Path(__file__).parents[1] / "fixtures/observations/fundamentals.csv"


def reconcile(model):
    closes = model.data.get_feature("close")
    opens = model.data.get_feature("open")
    ledger = model.portfolio_data
    cash = Decimal("100000")
    quantities = defaultdict(Decimal)
    fills = defaultdict(list)
    for fill in model.fill_engine.fill_history:
        fills[fill.timestamp].append(fill)
    assert fills
    orders = {o.order_id: o for o in model.fill_engine.order_history}
    first = model.selection.index[model.selection.any(axis=1)][0]
    assert min(fills) == closes.index[closes.index.get_loc(first) + 1]
    assert set(ledger.rebalance_decision_flags.iloc[1:].loc[lambda flag: flag].index).issubset(
        model.selection.index
    )
    for i, day in enumerate(closes.index):
        for fill in fills[day]:
            # Funding can delay submission until a sale fills. Every order fills on the next open.
            assert i > 0 and orders[fill.order_id].created_at == closes.index[i - 1]
            if closes.index[i - 1].quarter == day.quarter:
                decision = model.selection.index.asof(closes.index[i - 1])
                assert any(
                    o.created_at == decision and o.status.value == "rejected"
                    for o in orders.values()
                )
            side = 1 if fill.side.value == "buy" else -1
            quantity = Decimal(str(fill.quantity)) * side
            name = fill.instrument
            opening = Decimal(str(opens.loc[day, name]))
            paid = opening * (1 + side * Decimal("0.0005"))
            assert float(paid) == pytest.approx(fill.fill_price)
            commission = abs(quantity) * paid * Decimal("0.0001")
            assert float(commission) == pytest.approx(fill.commission)
            cash -= quantity * paid + commission
            quantities[name] += quantity
            assert quantities[name] >= 0
        assert cash >= 0
        value = sum(q * Decimal(str(closes.loc[day, s])) for s, q in quantities.items())
        assert ledger.cash.loc[day] == pytest.approx(float(cash), abs=1e-6)
        assert ledger.net_asset_value.loc[day] == pytest.approx(float(cash + value), abs=1e-6)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "study", [Quality, Value, QualityValue, FundamentalMomentum, QualityPriceMomentum]
)
async def test_quarterly_replay_and_cash(study, tmp_path, monkeypatch):
    monkeypatch.setenv("QJ_OUTPUT_DIR", str(tmp_path))
    for key in ["QJ_DATA_FILE", "QJ_DATA_CSV", "QJ_NO_REPORTS"]:
        monkeypatch.delenv(key, raising=False)
    strategy, benchmark = await run_study(study, archive=ARCHIVE)
    assert strategy.selection.sum(axis=1).max() == 3
    assert benchmark.selection.equals(strategy.scores.notna())
    if study is QualityPriceMomentum:
        assert not strategy.selection.iloc[0].any()
    assert (
        strategy.data.get_feature("fundamentals", level="operating_margin").shape
        == strategy.weights.shape
    )
    for model in (strategy, benchmark):
        reconcile(model)
        record = json.loads((tmp_path / model.strategy_name / "run_metadata.json").read_text())
        assert record["fundamentals"]["synthetic"]
        assert record["fundamentals"]["versions"]
        assert len(record["study"]["decisions"]) == len(strategy.selection)
    comparison = pd.read_csv(tmp_path / strategy.strategy_name / "comparison.csv")
    assert comparison.strategy.to_numpy() == pytest.approx(
        strategy.portfolio_data.net_asset_value.to_numpy()
    )
    assert comparison.eligible_equal_weight.to_numpy() == pytest.approx(
        benchmark.portfolio_data.net_asset_value.to_numpy()
    )


@pytest.mark.asyncio
async def test_future_versions_cannot_change_past_decisions(monkeypatch, tmp_path):
    monkeypatch.setenv("QJ_OUTPUT_DIR", str(tmp_path))
    original, _ = await run_study(Quality, archive=ARCHIVE)
    later = pd.read_csv(ARCHIVE)
    future = later.observed_at > "2025-01-01"
    later.loc[future, "operating_income"] *= 500
    later.loc[future, "total_debt"] = 0
    modified = tmp_path / "revised.csv"
    later.to_csv(modified, index=False)
    revised, _ = await run_study(Quality, archive=modified)
    for attribute in ("scores", "selection", "weights"):
        before = getattr(original, attribute)
        after = getattr(revised, attribute)
        pd.testing.assert_frame_equal(before.loc[:"2024"], after.loc[:"2024"])
    assert not original.scores.equals(revised.scores)


@pytest.mark.asyncio
async def test_local_report_matches_ledger(tmp_path, monkeypatch):
    from backtester.execution.commission import FixedBpsCommission
    from backtester.execution.slippage import FixedBpsSlippage
    from backtester.portfolio.rebalance import RebalancePolicy
    from strategies.fundamentals import read_archive

    monkeypatch.setenv("QJ_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("QJ_PLOT_DPI", "80")
    monkeypatch.delenv("QJ_SAMPLE_DATA", raising=False)
    monkeypatch.delenv("QJ_NO_REPORTS", raising=False)
    prices = []
    for i, day in enumerate(pd.bdate_range("2024-01-02", "2024-12-31")):
        for j, s in enumerate(Quality.symbols):
            opening = Decimal(80 + j) + Decimal(i % 17) / 10
            prices.append(
                dict(
                    symbol=s,
                    date=day,
                    open=opening,
                    close=opening + 1,
                    adj_close=opening + 1,
                    low=opening - 1,
                    high=opening + 2,
                    volume=100000,
                )
            )
    model = Quality(
        fundamental_data=read_archive(ARCHIVE),
        source="local",
        local_data=pd.DataFrame(prices),
        strategy_name="SYNTHETIC_Quality",
        instruments=Quality.symbols,
        backtest_period={"start": "2024-01-02", "end": "2024-12-31"},
        weight_execution="orders",
        fill_at="open",
        rebalance_policy=RebalancePolicy(frequency="BQS"),
        commission_scheme=FixedBpsCommission(bps=1),
        slippage_model=FixedBpsSlippage(bps=5),
        show_text_reports=False,
        save_text_reports=True,
        save_portfolio_plots=True,
    )
    await model.run_strategy()
    report = tmp_path / model.strategy_name
    assert "SYNTHETIC" in (report / "dashboard.html").read_text()
    curve = pd.read_csv(report / "equity_curve.csv")
    assert curve.net_asset_value.to_numpy() == pytest.approx(
        model.portfolio_data.net_asset_value.to_numpy()
    )


@pytest.mark.asyncio
async def test_membership_precedes_ranking_and_reference(tmp_path, monkeypatch):
    monkeypatch.setenv("QJ_OUTPUT_DIR", str(tmp_path))
    history = pd.DataFrame(
        {
            "asset_id": Quality.symbols,
            "effective_from": "2022-01-01",
            "effective_to": None,
            "knowledge_from": "2022-01-01T10:00:00Z",
            "knowledge_to": None,
        }
    )
    history.loc[history.asset_id == "AAPL", "knowledge_from"] = "2024-06-01T10:00:00Z"
    strategy, reference = await run_study(Quality, archive=ARCHIVE, membership=history)
    for model in (strategy, reference):
        assert pd.isna(model.scores.AAPL.iloc[0])
        assert pd.notna(model.scores.AAPL.iloc[1])
        assert not model.selection.AAPL.iloc[0]
        record = json.loads((tmp_path / model.strategy_name / "run_metadata.json").read_text())
        assert record["membership"]["intervals"] == len(history)
    assert reference.selection.AAPL.iloc[1]
    assert reference.selection.equals(strategy.scores.notna())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "study", [AbsoluteScreen, FundamentalImprovement, SequentialScreen, TrendConfirmation]
)
async def test_screen_selection_and_ledger(study, tmp_path, monkeypatch):
    monkeypatch.setenv("QJ_OUTPUT_DIR", str(tmp_path))
    for key in ["QJ_DATA_FILE", "QJ_DATA_CSV", "QJ_NO_REPORTS"]:
        monkeypatch.delenv(key, raising=False)
    history = None
    if study is SequentialScreen:
        history = pd.DataFrame(
            {
                "asset_id": study.symbols,
                "effective_from": "2022-01-01",
                "effective_to": None,
                "knowledge_from": "2022-01-01T10:00:00Z",
                "knowledge_to": None,
            }
        )
        history.loc[2:, "knowledge_from"] = "2024-04-01T10:00:00Z"
    strategy, benchmark = await run_study(study, archive=ARCHIVE, membership=history)
    days = strategy.selection.index
    p = strategy.fundamentals_at(days, decision_date=days[-1])
    valid = p["eligible"].copy()
    for field in study.required_fields:
        valid &= p[field].notna()
    if study is AbsoluteScreen:
        expected = (
            valid
            & (p["operating_margin"] > 0.15)
            & (p["debt_to_assets"] < 0.4)
            & (p["earnings_yield"] > 0.05)
        )
    elif study is FundamentalImprovement:
        expected = (
            valid
            & (p["revenue_growth"] > 0)
            & (p["margin_change"] > 0)
            & (p["earnings_growth"] > 0)
        )
    elif study is SequentialScreen:
        expected = valid & False
        for day in days:
            cheap = p["earnings_yield"].loc[day, valid.loc[day]].sort_index().nlargest(10)
            best = p["cash_return_on_assets"].loc[day, cheap.index].sort_index().nlargest(3)
            assert set(strategy.shortlist.columns[strategy.shortlist.loc[day]]) == set(cheap.index)
            expected.loc[day, best.index] = True
    else:
        prices = strategy.data.get_feature("adj_close")
        expected = valid & (p["operating_margin"] > 0.15) & (p["earnings_growth"] > 0)
        for day in days:
            window = prices.loc[:day].tail(200)
            valid.loc[day] &= window.count().eq(200)
            expected.loc[day] &= valid.loc[day] & window.iloc[-1].gt(window.mean())
        assert not expected.iloc[:3].any().any()
    pd.testing.assert_frame_equal(strategy.selection, expected)
    pd.testing.assert_frame_equal(benchmark.selection, valid)
    assert strategy.scores.notna().equals(valid)
    if study is SequentialScreen:
        assert expected.iloc[0].sum() == valid.iloc[0].sum() == 2
    for model, mask in ((strategy, expected), (benchmark, valid)):
        for day, flags in mask.iterrows():
            slots = 3 if study is SequentialScreen and model is strategy else max(1, flags.sum())
            actual = model.weights.loc[day, flags.index].to_numpy()
            assert actual == pytest.approx(flags.astype(float).to_numpy() / slots)
        if model.selection.any().any():
            reconcile(model)
        else:
            assert not model.fill_engine.fill_history
            assert model.portfolio_data.net_asset_value.eq(100000).all()
    meta = json.loads((tmp_path / strategy.strategy_name / "run_metadata.json").read_text())[
        "study"
    ]
    assert meta["score_method"] == study.score_method
    assert meta["tail"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "study", [AbsoluteScreen, FundamentalImprovement, SequentialScreen, TrendConfirmation]
)
async def test_screen_late_filings_do_not_change_earlier_selections(study, tmp_path, monkeypatch):
    monkeypatch.setenv("QJ_OUTPUT_DIR", str(tmp_path))
    for key in ["QJ_DATA_FILE", "QJ_DATA_CSV", "QJ_NO_REPORTS"]:
        monkeypatch.delenv(key, raising=False)
    before, _ = await run_study(study, archive=ARCHIVE)
    rows = pd.read_csv(ARCHIVE, dtype=str)
    future = rows.observed_at > "2025-01-01"
    rows.loc[future, ["operating_income", "net_income", "operating_cash_flow"]] = "-1"
    rows.to_csv(tmp_path / "revisions.csv", index=False)
    (tmp_path / "market_cap.csv").write_bytes(ARCHIVE.with_name("market_cap.csv").read_bytes())
    after, _ = await run_study(study, archive=tmp_path / "revisions.csv")
    assert not before.fundamentals_at(
        before.selection.index, decision_date=before.selection.index[-1]
    )["operating_margin"].equals(
        after.fundamentals_at(after.selection.index, decision_date=after.selection.index[-1])[
            "operating_margin"
        ]
    )
    for attr in ("scores", "selection", "weights"):
        pd.testing.assert_frame_equal(
            getattr(before, attr).loc[:"2024"], getattr(after, attr).loc[:"2024"]
        )
