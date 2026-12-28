# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Offline regression proposals for QuantJourneyOrg/quantjourney-bt a52520f.
Run from the checkout with python -m pytest -q /path/to/test_qj_audit.py.
The permutation test proposes a deterministic allocation policy. The recovery
test uses net profit divided by peak-to-trough monetary drawdown.
"""

from types import SimpleNamespace

import pandas as pd
import pytest

from backtester.execution import ExecutionSimulator, FillEngine, Order, OrderSide
from backtester.execution.contract_spec import ContractSpec
from backtester.portfolio.accounting import PortfolioLedger
from backtester.portfolio.portf_calc import PortfolioCalculations
from backtester.risk import PreTradeRisk
from backtester.risk.position_limit import PositionLimitModel


def replay(symbols, orders):
    dates = pd.bdate_range("2025-01-02", periods=2)
    prices = pd.DataFrame({k: [1.0, 1.5] for k in symbols}, index=dates)
    ledger = PortfolioLedger(
        initial_cash=100.0, instruments=list(symbols), contract_spec_resolver=ContractSpec.equity
    )
    sim = ExecutionSimulator(
        fill_engine=FillEngine(fill_at="open"),
        ledger=ledger,
        pre_trade_risk=PreTradeRisk(max_margin_utilization=1.0),
    )

    def submit(date, *args):
        if date == dates[0]:
            result = sim.submit_batch([Order(k, OrderSide.BUY, q) for k, q in orders])
            assert len(result.submitted_order_ids) == len(orders)

    result = sim.run(
        close=prices, open_=prices, high=prices, low=prices, volume=prices * 10000, on_bar=submit
    )
    return ledger.cash, result.positions.iloc[-1].to_dict()


@pytest.mark.parametrize("sizes", [(80,), (40, 40)])
def test_gap_respects_funded_account(sizes):
    cash, positions = replay("A", [("A", q) for q in sizes])
    assert cash >= -1e-9, (cash, positions)


def test_same_order_priority_independent_of_data_columns():
    orders = [("A", 40), ("B", 40)]
    assert replay("AB", orders) == replay("BA", orders)


def test_sector_cap_survives_minimum_position():
    # A feasible allocation is A=10%, B=10%.
    w = pd.DataFrame([{"A": 0.25, "B": 0.05}])
    model = PositionLimitModel(min_weight=0.10, sector_limits={"S": 0.20})
    out = model.adjust(w, w * 0, metadata={"sectors": {"A": "S", "B": "S"}})
    assert out.iloc[0].abs().sum() <= 0.20 + 1e-9, out


def analytics():
    dates = pd.date_range("2020-01-01", periods=3, freq="365D")
    # Constant holdings. Asset values (50,50) -> (48,32) -> (72,48).
    w = pd.DataFrame({"A": [0.5, 0.6, 0.6], "B": [0.5, 0.4, 0.4]}, index=dates)
    returns = pd.Series([0.0, -0.2, 0.5], index=dates)
    return PortfolioCalculations(SimpleNamespace(weights=w, returns=returns))


def test_empty_execution_log_has_no_turnover():
    result = analytics().compute_advanced_turnover(trades_df=pd.DataFrame())
    assert result["total_turnover_ratio"] == pytest.approx(0.0)


def test_empty_execution_log_has_zero_notional():
    result = analytics().compute_advanced_turnover(trades_df=pd.DataFrame())
    assert result["total_traded_notional"] == pytest.approx(0.0)


def test_recovery_on_nav_100_80_120():
    assert analytics().compute_recovery_factor() == pytest.approx(20.0 / 20.0)


def test_fractional_expected_shortfall():
    import numpy as np

    from backtester.portfolio.calc.risk import historical_es

    returns = np.array([-0.5, -0.2, 0, 0, 0])
    assert historical_es(returns, 0.7) == pytest.approx(-0.4)
    assert historical_es(returns, 0.99) == pytest.approx(-0.5)
    assert np.isnan(historical_es(np.array([0, np.nan])))


def test_gap_funding_with_two_orders():
    from hypothesis import given, settings
    from hypothesis import strategies as st

    @settings(max_examples=20, deadline=None)
    @given(st.integers(1, 49), st.integers(1, 49))
    def check_gap(a, b):
        cash, positions = replay("AB", [("A", a), ("B", b)])
        assert cash >= -1e-9
        assert cash + sum(positions.values()) * 1.5 == pytest.approx(100)

    check_gap()
