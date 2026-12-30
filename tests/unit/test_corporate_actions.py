# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

from decimal import Decimal as D

import pandas as pd
import pytest

from backtester.execution.contract_spec import get_contract_spec
from backtester.execution.fill_engine import FillEngine
from backtester.execution.order_types import Order, OrderSide
from backtester.execution.simulator import ExecutionSimulator
from backtester.portfolio.accounting.ledger import PortfolioLedger
from backtester.portfolio.corporate_actions import Action, EquityEvents

dates = pd.date_range("2020-01-02", periods=5, freq="B", tz="UTC")


def replay(events, orders, prices, terms=None):
    ledger = PortfolioLedger(
        initial_cash=100, instruments=["AAPL"], contract_spec_resolver=get_contract_spec
    )
    engine = FillEngine()
    sim = ExecutionSimulator(
        fill_engine=engine, ledger=ledger, equity_events=events, financing=terms
    )
    frame = pd.DataFrame({"AAPL": prices}, index=dates)

    def submit(day, *args):
        n = orders.get(dates.get_loc(day), 0)
        if n:
            engine.submit(
                Order(
                    instrument="AAPL",
                    quantity=abs(n),
                    side=OrderSide.BUY if n > 0 else OrderSide.SELL,
                )
            )

    result = sim.run(
        open_=frame, close=frame, high=frame, low=frame, volume=frame * 100, on_bar=submit
    )
    return sim, result


@pytest.mark.parametrize("qty", [2, -2])
def test_dividend_survives_exit(qty):
    event = Action("AAPL", dates[2], dates[1], "dividend", D("1"), dates[4])
    _, result = replay(EquityEvents("raw", (event,)), {0: qty, 1: -qty}, [10, 10, 9, 9, 9])
    assert result.receivables.tolist() == [0, 0, qty, qty, 0]
    assert result.cash.iloc[2] == 100 - qty
    assert result.nav.tolist() == [100] * 5


def test_split_cancel_then_delist():
    events = (
        Action("AAPL", dates[2], dates[1], "split", D(2)),
        Action("AAPL", dates[3], dates[2], "delist", D(4)),
    )
    _, r = replay(EquityEvents("raw", events), {0: 2, 1: 2, 3: 1}, [10, 10, 5, 4, 4])
    assert r.positions.AAPL.tolist() == [0, 2, 4, 0, 0]
    assert r.nav.tolist() == [100, 100, 100, 96, 96]


def test_membership():
    m = pd.DataFrame(
        [
            dict(
                asset_id="AAPL",
                effective_from=dates[0],
                knowledge_from=dates[2],
                effective_to=None,
                knowledge_to=None,
            )
        ]
    )
    _, r = replay(EquityEvents("raw", membership=m), {0: 2, 2: 2}, [10] * 5)
    assert r.positions.AAPL.tolist() == [0, 0, 0, 2, 2]


def test_late_event():
    with pytest.raises(ValueError, match="late"):
        replay(
            EquityEvents("raw", (Action("AAPL", dates[1], dates[1], "split", D(2)),)), {}, [10] * 5
        )


def test_reverse_split_volume_and_disable_on_reuse():
    event = Action("AAPL", dates[2], dates[1], "split", D("0.5"))
    sim, r = replay(EquityEvents("raw", (event,)), {0: 2}, [10, 10, 20, 20, 20])
    assert r.positions.AAPL.iloc[2] == 1
    assert list(sim.fill_engine._volume_history["AAPL"])[:2] == [500, 500]
    sim.equity_events = None
    frame = pd.DataFrame({"AAPL": [10] * 5}, index=dates)
    sim.run(
        open_=frame, close=frame, high=frame, low=frame, volume=frame, on_bar=lambda *args: None
    )
    assert sim.action_book is None


def test_split_during_forced_exit():
    from backtester.portfolio.financing import Financing

    event = Action("AAPL", dates[3], dates[2], "split", D(2))
    _, r = replay(
        EquityEvents("raw", (event,)), {0: 15}, [10, 10, 5, 3, 7], Financing(D(0), {}, D("0.4"))
    )
    assert r.positions.AAPL.tolist() == [0, 15, 15, 0, 0]
    assert r.cash.iloc[-1] == 40


def test_two_argument_split_cancels_strategy_orders():
    engine = FillEngine()
    engine.submit(Order(instrument="AAPL", side=OrderSide.BUY, quantity=1))
    assert engine.pending_orders
    engine.apply_split("AAPL", D(2))
    assert not engine.pending_orders
