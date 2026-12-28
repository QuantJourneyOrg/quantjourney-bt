# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Regression for QuantJourney 6ed9cad. Run from checkout with python -m pytest -q <file>.

Priority among simultaneous market orders must follow the current submission
sequence. A cancelled order from an earlier day cannot confer future priority.
"""

import pandas as pd
import pytest

from backtester.execution import ExecutionSimulator, FillEngine, Order, OrderSide
from backtester.execution.contract_spec import ContractSpec
from backtester.portfolio.accounting import PortfolioLedger
from backtester.risk import PreTradeRisk


def replay(sequence, prior):
    dates = pd.bdate_range("2025-01-02", periods=3)
    prices = pd.DataFrame({k: [1.0, 1.0, 1.5] for k in "AB"}, index=dates)
    ledger = PortfolioLedger(
        initial_cash=100.0, instruments=["A", "B"], contract_spec_resolver=ContractSpec.equity
    )
    engine = FillEngine(fill_at="open")
    sim = ExecutionSimulator(
        fill_engine=engine, ledger=ledger, pre_trade_risk=PreTradeRisk(max_margin_utilization=1.0)
    )

    def submit(date, *args):
        if date == dates[0] and prior:
            oid = engine.submit(Order(prior, OrderSide.BUY, 1.0))
            assert engine.cancel(oid)
        if date == dates[1]:
            assert not engine.pending_orders
            assert ledger.cash == pytest.approx(100.0)
            batch = sim.submit_batch([Order(k, OrderSide.BUY, 40.0) for k in sequence])
            assert len(batch.submitted_order_ids) == 2

    result = sim.run(
        close=prices, open_=prices, high=prices, low=prices, volume=prices * 10000, on_bar=submit
    )
    assert ledger.cash == pytest.approx(40.0)
    return result.positions.iloc[-1].to_dict()


@pytest.mark.parametrize("sequence", ["AB", "BA"])
@pytest.mark.parametrize("prior", [None, "A", "B"])
def test_cancelled_order_has_no_effect_on_later_priority(sequence, prior):
    assert replay(sequence, prior) == {sequence[0]: 40.0, sequence[1]: 0.0}


def test_interleaved_orders_keep_global_priority_and_share_volume():
    dates = pd.bdate_range("2025-01-02", periods=2)
    bars = pd.DataFrame(1.0, index=dates, columns=["B", "A"])
    engine = FillEngine(
        fill_at="open", max_volume_participation=0.5, expected_open_volume_fraction=1.0
    )
    ledger = PortfolioLedger(
        initial_cash=100.0, instruments=["A", "B"], contract_spec_resolver=ContractSpec.equity
    )
    sim = ExecutionSimulator(fill_engine=engine, ledger=ledger)

    def submit(date, *args):
        if date == dates[0]:
            for symbol in "ABA":
                engine.submit(Order(symbol, OrderSide.BUY, 40.0))

    result = sim.run(close=bars, open_=bars, high=bars, low=bars, volume=bars * 100, on_bar=submit)
    assert [(f.instrument, f.quantity) for f in engine.fill_history] == [
        ("A", 40),
        ("B", 40),
        ("A", 10),
    ]
    assert result.funding_profile["profile"] == "uncapped"


def test_direct_orders_report_uncapped_borrowing():
    dates = pd.bdate_range("2025-01-02", periods=2)
    prices = pd.DataFrame({"A": [1.0, 1.0]}, index=dates)
    ledger = PortfolioLedger(
        initial_cash=100.0, instruments=["A"], contract_spec_resolver=ContractSpec.equity
    )
    engine = FillEngine(fill_at="open")
    sim = ExecutionSimulator(fill_engine=engine, ledger=ledger)
    result = sim.run(
        close=prices,
        open_=prices,
        high=prices,
        low=prices,
        volume=prices * 10000,
        on_bar=lambda date, *_: (
            engine.submit(Order("A", OrderSide.BUY, 120.0)) if date == dates[0] else None
        ),
    )
    assert result.cash.iloc[-1] == pytest.approx(-20)
    assert result.funding_profile["max_margin_utilization"] is None
    assert result.funding_profile["financing_model"] == "none"
    assert PreTradeRisk(max_margin_utilization=1.0).funding_profile()["profile"] == "limited"


def test_weight_drift_is_not_trading():
    from types import SimpleNamespace

    from backtester.portfolio.portf_calc import PortfolioCalculations

    weights = pd.DataFrame([[0.5, 0.5], [0.6, 0.4]], index=pd.bdate_range("2025-01-02", periods=2))
    pc = PortfolioCalculations(
        SimpleNamespace(weights=weights, returns=pd.Series([0.0, 0.0], index=weights.index))
    )
    with pytest.warns(DeprecationWarning):
        assert pc.compute_turnover().iloc[-1] == pytest.approx(0.10)
    assert pc.compute_half_weight_change().iloc[-1] == pytest.approx(0.10)
    assert pc.compute_advanced_turnover(trades_df=pd.DataFrame())["total_turnover_ratio"] == 0


def test_overlaps_are_explicit_in_both_series():
    from backtester.walkforward.statistics.aggregation import aggregate_oos_returns

    a = pd.Series([0.1], index=pd.to_datetime(["2025-01-02"]))
    r, nav = aggregate_oos_returns([a, -a])
    assert r.iloc[0] == 0 and nav.iloc[0] == 1
    assert r.attrs["oos_aggregation"] == nav.attrs["oos_aggregation"] == "synthetic_overlap_mean"
    assert aggregate_oos_returns([a])[0].attrs["oos_aggregation"] == "concatenated_windows"


def test_annual_risk_free_rate_and_zero_override(monkeypatch):
    from backtester.portfolio.calc.risk import sharpe_ratio
    from backtester.portfolio.config import resolve_risk_free_rate
    from backtester.portfolio.crisis_analysis import _annualize_sharpe
    from backtester.walkforward.statistics.aggregation import compute_composite_metrics

    monkeypatch.setenv("QJ_RF_RATE_ANNUAL", "0.05")
    r = pd.Series([0.01, -0.02, 0.04, 0.01])
    for rate in [None, 0.0, 0.03]:
        expected = (r.mean() - (0.05 if rate is None else rate) / 252) / r.std() * 252**0.5
        assert _annualize_sharpe(r, rate) == pytest.approx(expected)
        assert compute_composite_metrics(r, rate)["sharpe"] == pytest.approx(expected)
        assert sharpe_ratio(r.to_frame(), risk_free_rate=rate).iloc[0] == pytest.approx(expected)
    assert resolve_risk_free_rate(None, 0.0) == 0.0
    with pytest.raises(ValueError):
        resolve_risk_free_rate(float("nan"))


def test_fill_callback_cannot_reuse_a_cancelled_slot():
    dates = pd.bdate_range("2025-01-02", periods=2)
    bars = pd.DataFrame(1.0, index=dates, columns=list("AB"))
    engine = FillEngine(fill_at="open")
    ledger = PortfolioLedger(
        initial_cash=100.0, instruments=["A", "B"], contract_spec_resolver=ContractSpec.equity
    )
    sim = ExecutionSimulator(fill_engine=engine, ledger=ledger)

    def submit(date, *args):
        if date == dates[0]:
            engine.submit(Order("A", OrderSide.BUY, 1.0))
            engine.submit(Order("B", OrderSide.BUY, 1.0, order_id="shared"))

    def replace_order(fill, amount):
        if fill.instrument == "A":
            assert engine.cancel("shared")
            engine.submit(Order("B", OrderSide.BUY, 2.0, order_id="shared"))

    result = sim.run(
        close=bars,
        open_=bars,
        high=bars,
        low=bars,
        volume=bars * 10000,
        on_bar=submit,
        on_fill=replace_order,
    )
    assert result.positions.iloc[-1].to_dict() == {"A": 1.0, "B": 0.0}
    assert [o.quantity for o in engine.pending_orders] == [2.0]
