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


def _holdout_bars():
    dates = pd.bdate_range("2023-01-03", periods=280, tz="UTC")
    frames = []
    for i, symbol in enumerate(["BRK.B", "XYZ"]):
        x = np.arange(len(dates))
        price = 100 + x * 0.02 + np.sin(x / (3 + i))
        frames.append(
            pd.DataFrame(
                dict(
                    date=dates,
                    symbol=symbol,
                    open=price,
                    close=price,
                    high=price + 1,
                    low=price - 1,
                    adj_close=price,
                    volume=100000,
                )
            )
        )
    prices = pd.concat(frames, ignore_index=True)
    return prices[prices.date < dates[140]].copy(), prices[prices.date >= dates[140]].copy()


def test_separate_holdout_uses_fresh_accounts_and_frozen_training():
    from backtester.research.report import run_holdout

    seen = []

    class Study(MonthlyInverseVol):
        def _compute_signals(self):
            seen.append(
                (self, self._local_data_input.date.min(), self._local_data_input.date.max())
            )
            return super()._compute_signals()

    train, test = _holdout_bars()

    def execute():
        return asyncio.run(
            run_holdout(
                Study,
                train,
                test,
                equity_symbols=["BRK.B", "XYZ"],
                execution_mode="weights",
                rebalance_policy=RebalancePolicy(frequency="BME"),
                strategy_parameters={"lookback": 63},
                indicators_config=[],
            )
        )

    first = execute()
    assert len(seen) == 2 and seen[0][0] is not seen[1][0]
    assert seen[0][2] == train.date.max() < seen[1][1] == test.date.min()
    assert first.data["performance"]["observations"] == 139
    assert "test" not in first.data["holdout"]
    revealed = first.reveal_holdout()
    assert revealed.data["performance"]["observations"] == 139
    assert revealed.data["metadata"]["start"] == str(test.date.min())
    assert (
        first.data["metadata"]["manifest"]["dataset_sha256"]
        != revealed.data["metadata"]["manifest"]["dataset_sha256"]
    )
    with pytest.raises(ValueError, match="single"):
        first.reveal_holdout()
    mask = test.date == test.date.max()
    test.loc[mask, ["open", "high", "low", "close", "adj_close"]] *= 1.2
    second = execute()
    assert first.data == second.data
    assert revealed.data["performance"] != second.reveal_holdout().data["performance"]
    changed = execute()
    changed.data["performance"]["observations"] = 0
    with pytest.raises(ValueError, match="changed"):
        changed.reveal_holdout()


def test_separate_holdout_rejects_overlap_disorder_and_external_history():
    from backtester.research.report import run_holdout

    train, test = _holdout_bars()
    for data in (train, test.iloc[::-1], pd.concat([test, test.iloc[[0]]])):
        with pytest.raises(ValueError, match="dates"):
            asyncio.run(run_holdout(MonthlyInverseVol, train, data))
    with pytest.raises(ValueError, match="benchmark_returns"):
        asyncio.run(
            run_holdout(
                MonthlyInverseVol,
                train,
                test,
                benchmark_returns=pd.Series([0.1], index=[test.date.max()]),
            )
        )


def test_separate_holdout_never_writes_to_ordinary_reports(tmp_path, monkeypatch):
    from backtester.research.report import run_holdout

    monkeypatch.setenv("QJ_OUTPUT_DIR", str(tmp_path))
    train, test = _holdout_bars()
    report = asyncio.run(
        run_holdout(MonthlyInverseVol, train, test, equity_symbols=["BRK.B", "XYZ"])
    )
    assert not list(tmp_path.iterdir())
    report.reveal_holdout()
    assert not list(tmp_path.iterdir())


def test_separate_holdout_rejects_strategy_overrides():
    from backtester.research.report import run_holdout

    class Override(MonthlyInverseVol):
        def __init__(self, **opts):
            opts["strategy_parameters"] = {"lookback": 20}
            super().__init__(**opts)

    train, test = _holdout_bars()
    with pytest.raises(ValueError, match="strategy_parameters"):
        asyncio.run(
            run_holdout(
                Override,
                train,
                test,
                equity_symbols=["BRK.B", "XYZ"],
                strategy_parameters={"lookback": 63},
            )
        )


def test_separate_holdout_rejects_an_effective_buffer_override():
    from backtester.research.report import run_holdout

    class Override(MonthlyInverseVol):
        def _compute_signals(self):
            self.portfolio_data.cash_buffer = 0.25
            return super()._compute_signals()

    train, test = _holdout_bars()
    with pytest.raises(ValueError, match="cash_buffer"):
        asyncio.run(
            run_holdout(Override, train, test, equity_symbols=["BRK.B", "XYZ"], cash_buffer=0.05)
        )


def test_separate_holdout_preserves_terminal_insolvency(monkeypatch):
    from backtester.research.report import RunResult, run_holdout

    train, test = _holdout_bars()
    original = RunResult.research

    async def research(account, *args, **kwargs):
        nav = account._nav().copy()
        if nav.index[0] == test.date.min():
            nav.iloc[-1] = 0
            return account._insolvency(nav)
        return await original(account, *args, **kwargs)

    monkeypatch.setattr(RunResult, "research", research)
    training = asyncio.run(
        run_holdout(MonthlyInverseVol, train, test, equity_symbols=["BRK.B", "XYZ"])
    )
    reserved = training.reveal_holdout().data
    assert reserved["performance"] is None
    assert reserved["diagnostics"]["liquidation"]["reason"] == "insolvency"
