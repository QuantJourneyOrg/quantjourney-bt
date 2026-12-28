# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

from backtester.execution import Order, OrderSide
from backtester.execution.contract_spec import ContractSpec
from backtester.portfolio.accounting import PortfolioSnapshot
from backtester.risk import PreTradeRisk


def test_missing_held_mark_cannot_authorize_unrelated_increase():
    snapshot = PortfolioSnapshot(
        cash=100.0,
        nav=100.0,
        positions={"A": 10.0, "B": 0.0},
        prices={"A": float("nan"), "B": 1.0},
        margin_used=0.0,
        buying_power=100.0,
    )
    risk = PreTradeRisk(max_margin_utilization=1.0, reserve_pending_orders=True)
    order = Order("B", OrderSide.BUY, 200.0)
    args = dict(portfolio=snapshot, contract_spec_resolver=ContractSpec.equity, pending_orders=[])
    single = risk.evaluate(order, **args)
    batch = risk.evaluate_batch([order], allow_cross_instrument_netting=False, **args)
    assert not single.approved and not batch.decisions[0].approved
