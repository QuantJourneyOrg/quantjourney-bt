# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

import numpy as np
import pandas as pd

from backtester.portfolio.calc.return_decomposition import decompose_equity_returns


def test_market_timing_beta_selection_sizing_cost_and_residual():
    days = pd.bdate_range("2020-01-02", periods=2)
    w = pd.DataFrame([[0.75, 0.25], [0.0, 0.0]], index=days, columns=["A", "B"])
    beta = w.copy()
    beta.iloc[0] = [2.0, 0.0]
    assets = w.copy()
    assets.iloc[0] = [0.06, -0.02]
    m = pd.Series([0.02, -0.1], index=days)
    cash = m * 0
    cost = pd.Series([0.001, 0.0], index=days)
    net = pd.Series([0.039, 0.0], index=days)
    result = decompose_equity_returns(w, assets, beta, m, cash, net, cost, reference_exposure=0.5)
    np.testing.assert_allclose(result.sum(axis=1), net)
    np.testing.assert_allclose(
        result.iloc[0], [0, 0.01, 0.01, 0, 0, 0.01, 0.01, -0.001, 0], atol=1e-14
    )
    assert result.timing.iloc[1] == 0.05


def test_fast_attribution_uses_adjusted_price_basis():
    from types import SimpleNamespace

    from backtester import Backtester

    days = pd.bdate_range("2020-01-02", periods=2)
    adjusted = pd.DataFrame({"A": [50.0, 50.0]}, index=days)
    raw = pd.DataFrame({"A": [100.0, 50.0]}, index=days)
    flat = pd.Series(0.0, index=days)
    weights = pd.DataFrame({"A": [0.0, 1.0]}, index=days)
    strategy = SimpleNamespace(
        execution_mode="weights",
        weight_execution="fast",
        initial_capital=100.0,
        _opening_equity_weights=lambda: weights,
        instruments_data=SimpleNamespace(get_feature={"adj_close": adjusted}.__getitem__),
        _instrument_price_frame=lambda *args, **kwargs: raw,
        _compute_accounting_returns=Backtester._compute_accounting_returns,
        exposure_adjusted_benchmark=lambda m: pd.DataFrame(
            {"market_return": m, "cash_return": flat}
        ),
        portfolio_data=SimpleNamespace(net_asset_value=flat + 100, total_transaction_costs=flat),
    )
    result = Backtester.alpha_decomposition(strategy, flat, weights, reference_exposure=1.0)
    np.testing.assert_allclose(result.residual, 0)
