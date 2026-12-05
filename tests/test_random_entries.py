# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from backtester.engines.random_entries import randomized_entry_benchmark


def test_replay_receives_only_eligible_entries_and_repeats():
    dates = pd.bdate_range("2020-01-02", periods=12)
    eligible = pd.DataFrame({"A": [False, True] * 6}, index=dates)

    def replay(mask):
        assert not (mask & ~eligible).any().any()
        weights = mask.shift(1, fill_value=False).astype(float)
        nav = (1 + 0.01 * weights.A).cumprod()
        return SimpleNamespace(
            portfolio_data=SimpleNamespace(net_asset_value=nav, exposure_weights=weights),
            initial_capital=1,
            execution_mode="weights",
            weight_execution="fast",
            _weight_cost_breakdown=SimpleNamespace(trade_values=weights.diff().abs().fillna(0)),
        )

    def run():
        return randomized_entry_benchmark(
            eligible, eligible, replay, draws=8, seed=12, probability=0.25
        )

    result = run()
    pd.testing.assert_frame_equal(result, run())
    assert result.observed.sum() == 1 and len(result) == 9
    assert result.attrs["upper_tail_rank"] == pytest.approx(1 / 9)
    assert np.isfinite(result.net_return).all()


def test_inverse_turnover_uses_executed_quantity_at_fill_price():
    from backtester.engines.random_entries import _measure

    dates = pd.bdate_range("2020-01-02", periods=2)
    portfolio = SimpleNamespace(
        net_asset_value=pd.Series(10.0, index=dates),
        exposure_weights=pd.DataFrame({"A": [0.0, 1.0]}, index=dates),
    )
    fill = SimpleNamespace(timestamp=dates[1], instrument="A", quantity=2.0, fill_price=100.0)
    strategy = SimpleNamespace(
        portfolio_data=portfolio,
        execution_mode="orders",
        initial_capital=10.0,
        fill_engine=SimpleNamespace(fill_history=[fill]),
        _trade_notional=lambda instrument, quantity, price: abs(quantity) / price,
    )
    assert _measure(strategy, dates)["turnover"] == pytest.approx(0.002)
