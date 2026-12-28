# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Additional offline checks for QuantJourneyOrg/quantjourney-bt a52520f."""

import pandas as pd

from backtester.execution import ExecutionSimulator, FillEngine, Order, OrderSide
from backtester.execution.contract_spec import ContractSpec
from backtester.portfolio.accounting import PortfolioLedger, PortfolioSnapshot
from backtester.risk import PreTradeRisk


def opening_purchase(last_close, missing_open=True):
    dates = pd.bdate_range("2025-01-02", periods=3)
    close = pd.DataFrame({"A": [1.0, 1.0, last_close], "B": [1.0, 1.0, 1.0]}, index=dates)
    opening = close.copy()
    opening.iloc[-1, 0] = float("nan") if missing_open else 1.0
    ledger = PortfolioLedger(
        initial_cash=100.0, instruments=["A", "B"], contract_spec_resolver=ContractSpec.equity
    )
    sim = ExecutionSimulator(
        fill_engine=FillEngine(fill_at="open"),
        ledger=ledger,
        pre_trade_risk=PreTradeRisk(max_gross_leverage=0.8),
    )

    def submit(date, *args):
        if date == dates[0]:
            sim.submit_batch([Order("A", OrderSide.BUY, 50.0)])
        if date == dates[1]:
            sim.submit_batch([Order("B", OrderSide.BUY, 25.0)])

    result = sim.run(
        close=close,
        open_=opening,
        high=close * 0 + 2.0,
        low=close * 0 + 0.5,
        volume=close * 0 + 10000,
        on_bar=submit,
    )
    assert result.positions.iloc[-1]["A"] == 50.0
    return result.positions.iloc[-1]["B"]


def test_known_open_control():
    assert opening_purchase(0.5, False) == opening_purchase(2.0, False) == 25.0


def test_future_close_cannot_change_other_symbols_open_fill():
    assert opening_purchase(0.5) == opening_purchase(2.0)


def test_batch_reserves_pending_buys_even_without_sale_netting():
    snapshot = PortfolioSnapshot(
        cash=100.0,
        nav=100.0,
        positions={"A": 0.0, "B": 0.0},
        prices={"A": 1.0, "B": 1.0},
        margin_used=0.0,
        buying_power=100.0,
    )
    risk = PreTradeRisk(max_margin_utilization=1.0, reserve_pending_orders=True)
    pending = Order("A", OrderSide.BUY, 60.0)
    candidate = Order("B", OrderSide.BUY, 60.0)
    kwargs = dict(
        portfolio=snapshot, contract_spec_resolver=ContractSpec.equity, pending_orders=[pending]
    )
    assert pending.is_active
    assert not risk.evaluate(candidate, **kwargs).approved
    result = risk.evaluate_batch([candidate], allow_cross_instrument_netting=False, **kwargs)
    assert not result.decisions[0].approved


def test_opposing_pending_order_cannot_fund_same_symbol_purchase():
    snapshot = PortfolioSnapshot(
        cash=100.0,
        nav=100.0,
        positions={"A": 0.0},
        prices={"A": 1.0},
        margin_used=0.0,
        buying_power=100.0,
    )
    risk = PreTradeRisk(max_margin_utilization=1.0, reserve_pending_orders=True)
    decision = risk.evaluate(
        Order("A", OrderSide.BUY, 120.0),
        portfolio=snapshot,
        contract_spec_resolver=ContractSpec.equity,
        pending_orders=[Order("A", OrderSide.SELL, 60.0)],
    )
    assert not decision.approved


def test_intraday_touch_does_not_change_opening_allocation():
    from backtester.execution import OrderType

    for low_a in (0.5, 1.0):
        dates = pd.bdate_range("2025-01-02", periods=2)
        close = pd.DataFrame(1.0, index=dates, columns=["A", "B"])
        low = close.copy()
        low.iloc[-1, 0] = low_a
        ledger = PortfolioLedger(
            initial_cash=100.0, instruments=["A", "B"], contract_spec_resolver=ContractSpec.equity
        )
        sim = ExecutionSimulator(
            fill_engine=FillEngine(fill_at="open"),
            ledger=ledger,
            pre_trade_risk=PreTradeRisk(max_gross_leverage=1.0),
        )

        def submit(date, *args, sim=sim, dates=dates):
            if date == dates[0]:
                sim.fill_engine.submit(
                    Order("A", OrderSide.BUY, 80.0, order_type=OrderType.LIMIT, limit_price=0.75)
                )
                sim.fill_engine.submit(Order("B", OrderSide.BUY, 80.0))

        sim.run(close=close, open_=close, high=close, low=low, volume=close * 10000, on_bar=submit)
        assert [f.instrument for f in sim.fill_engine.fill_history] == ["B"]
