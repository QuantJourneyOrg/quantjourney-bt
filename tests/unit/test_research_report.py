# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.
"""Research must use the completed account and preserve its records."""

import asyncio
import json

import numpy as np
import pandas as pd
import pytest

from backtester.portfolio.rebalance import RebalancePolicy
from backtester.research.report import _episodes
from strategies.example_weights_05_monthly_inverse_vol import MonthlyInverseVol


def account(scale=1, mode="fast"):
    dates = pd.bdate_range("2020-01-01", periods=300, tz="UTC")
    bars = []
    for i, symbol in enumerate(["SPY", "TLT", "GLD"]):
        x = np.arange(len(dates))
        price = scale * (100 + 0.02 * x + np.sin(x / (3 + i)))
        bars.append(
            pd.DataFrame(
                dict(
                    date=dates,
                    symbol=symbol,
                    open=price,
                    high=price + 1,
                    low=price - 1,
                    close=price,
                    adj_close=price,
                    volume=100000,
                )
            )
        )
    model = MonthlyInverseVol(
        strategy_name="W05",
        source="local",
        local_data=pd.concat(bars, ignore_index=True),
        instruments=["SPY", "TLT", "GLD"],
        initial_capital=100000,
        benchmark_symbol="SPY",
        benchmark_returns=pd.Series(price, index=dates).pct_change(fill_method=None),
        backtest_period={"start": "2020-01-01", "end": "2021-02-23"},
        skip_analysis=True,
        save_text_reports=False,
        save_portfolio_plots=False,
        show_text_reports=False,
        show_portfolio_plots=False,
        execution_mode="weights",
        weight_execution=mode,
        rebalance_policy=RebalancePolicy(frequency="BME"),
        indicators_config=[],
        max_position_size=1.0,
    )
    return asyncio.run(model.run_strategy())


def test_full_report_is_reproducible(tmp_path):
    result = account()
    before = result._nav().copy()
    config = dict(
        seed=7, permutations=10, holdout_start="2020-11-02", thresholds={"max_drawdown_floor": -1}
    )
    report = asyncio.run(result.research(config=config))
    report.export_json(tmp_path / "report.json")
    data = json.loads((tmp_path / "report.json").read_text())
    assert data["performance"]["observations"] == len(before.loc[:"2020-10-31"]) - 1
    reserved = asyncio.run(result.research(config=config)).data
    assert reserved == report.data
    assert data["holdout"]["independence"] == "Not verified"
    assert data["validation_checks"]["max_drawdown_floor"]["passed"]
    assert data["capacity"]["measured_trades"] > 0
    assert data["capacity"]["half_volume_peak"] == 2 * data["capacity"]["peak_participation"]
    assert len(data["execution_stress"]) == 6
    assert "next_open" in data["unavailable"]
    assert (
        data["permutation_tests"]
        == asyncio.run(result.research(config=config)).data["permutation_tests"]
    )
    revealed = result.reveal_holdout()
    assert (
        data["performance"]["observations"] + revealed.data["performance"]["observations"]
        == len(before) - 1
    )
    pd.testing.assert_series_equal(before, result._nav())


def test_rejects_mismatched_trials_and_stale_results():
    result = account()
    with pytest.raises(ValueError, match="trial"):
        asyncio.run(result.research(config={"variants": {"changed": account(2)}}))
    with pytest.raises(ValueError, match="next-open"):
        asyncio.run(result.research(config={"next_open": account(mode="orders")}))
    with pytest.raises(ValueError, match="profile"):
        asyncio.run(result.research(profile="other"))
    result._model.portfolio_data = None
    with pytest.raises(ValueError, match="earlier run"):
        asyncio.run(result.research())


def test_unrecovered_drawdown():
    nav = pd.Series([10, 8, 10, 7], index=pd.date_range("2020-01-01", periods=4))
    open_episode, recovered = _episodes(nav)
    assert open_episode["recovery"] is None
    assert recovered["recovery"] == str(nav.index[2])


def test_constant_return_has_no_sharpe():
    from backtester.research.report import _stats

    returns = pd.Series(0.01, index=pd.bdate_range("2020-01-01", periods=100))
    assert _stats(returns, 0)["sharpe"] is None
