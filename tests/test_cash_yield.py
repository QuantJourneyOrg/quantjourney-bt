# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Credit interest on settled equity cash at the same time in all execution modes."""

import asyncio

import numpy as np
import pandas as pd
import pytest

from backtester import Backtester
from backtester.portfolio.accounting.cash_yield import annual_cash_rate
from backtester.portfolio.rebalance import RebalanceEngine, RebalancePolicy


class CashStrategy(Backtester):
    def _compute_signals(self):
        return self.instruments_data.get_feature("close") * 0

    def _compute_weights(self):
        return self.signals

    def _compute_orders(self, date, bars, current_positions, nav):
        return []


@pytest.mark.parametrize(
    "mode,route", [("orders", "fast"), ("weights", "orders"), ("weights", "fast")]
)
def test_weekend_cash_accrual(mode, route, tmp_path):
    data = pd.DataFrame(
        dict(
            date=["2024-01-05", "2024-01-08", "2024-01-09"],
            symbol="AAPL",
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            adj_close=100.0,
            volume=10000,
        )
    )
    strategy = CashStrategy(
        source="local",
        local_data=data,
        instruments=["AAPL"],
        backtest_period={"start": "2024-01-05", "end": "2024-01-09"},
        initial_capital=100_000,
        cash_yield_annual=0.0365,
        execution_mode=mode,
        weight_execution=route,
        skip_analysis=True,
        show_text_reports=False,
        reports_directory=str(tmp_path),
    )
    asyncio.run(strategy.run_strategy())
    expected = [100_000, 100_030, 100_040.003]
    np.testing.assert_allclose(strategy.portfolio_data.net_asset_value, expected, rtol=1e-12)
    np.testing.assert_allclose(strategy.portfolio_data.cash, expected, rtol=1e-12)


def test_idle_cash_drift_preserves_quantity_and_zero_rate():
    dates = pd.bdate_range("2024-01-05", periods=3)
    weights = pd.DataFrame({"AAPL": [0.5] * 3}, index=dates)
    returns = weights * 0.0
    policy = RebalancePolicy(frequency="M")
    engine = RebalanceEngine(policy, cash_yield_annual=annual_cash_rate(0.0365))
    actual, _ = engine.run(weights, returns)
    np.testing.assert_allclose(actual.AAPL * engine.relative_nav, 0.5, rtol=1e-12)
    assert engine.relative_nav.iloc[-1] == pytest.approx((1 + 1.0003 * 1.0001) / 2)
    for weight, rate in [(1.0, 0.0365), (0.5, 0.0)]:
        engine = RebalanceEngine(policy, cash_yield_annual=annual_cash_rate(rate))
        engine.run(weights * (weight / 0.5), returns)
        np.testing.assert_allclose(engine.relative_nav, 1.0)


@pytest.mark.parametrize("rate", [0.0, 1e-9, 0.0365])
def test_halved_book_keeps_shares_during_cooldown(rate):
    dates = pd.bdate_range("2024-01-02", periods=7)
    weights = pd.DataFrame({"AAPL": [0.8] * 7}, index=dates)
    returns = pd.DataFrame({"AAPL": [0.0, -0.3, 0.0, 0.1, 0.05, 0.0, 0.0]}, index=dates)
    policy = RebalancePolicy(
        frequency="D",
        max_drawdown_trigger=-0.1,
        max_drawdown_action="halve",
        circuit_breaker_cooldown_days=3,
    )
    engine = RebalanceEngine(policy, cash_yield_annual=annual_cash_rate(rate))
    actual, flags = engine.run(weights, returns)
    prices = (1 + returns.AAPL).cumprod()
    shares = actual.AAPL * engine.relative_nav / prices
    assert engine.stats["circuit_breaker_count"] == 1
    assert actual.AAPL.iloc[2] == pytest.approx(0.4)
    assert flags.iloc[2:7].tolist() == [True, False, False, False, True]
    np.testing.assert_allclose(shares.iloc[2:6], shares.iloc[2], rtol=1e-12)

    cash = engine.relative_nav.iloc[2] * (1 - actual.AAPL.iloc[2])
    for i in range(3, 6):
        days = (dates[i] - dates[i - 1]).days
        cash *= 1 + rate * days / 365
        expected_nav = shares.iloc[2] * prices.iloc[i] + cash
        assert engine.relative_nav.iloc[i] == pytest.approx(expected_nav, rel=1e-12)
