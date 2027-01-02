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
            with pytest.raises(ValueError, match="Duplicate order_id"):
                engine.submit(Order("B", OrderSide.BUY, 2.0, order_id="shared"))
            engine.submit(Order("B", OrderSide.BUY, 2.0, order_id="replacement"))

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


@pytest.mark.parametrize("rate", [0.0, 0.02])
def test_constant_sharpe_is_undefined_but_zero_excess_is_valid(rate):
    import math

    from backtester.portfolio.calc.montecarlo import MonteCarloSimulation
    from backtester.portfolio.calc.risk import sharpe_ratio
    from backtester.portfolio.crisis_analysis import _annualize_sharpe
    from backtester.walkforward.statistics.aggregation import (
        bootstrap_sharpe_ci,
        compute_composite_metrics,
    )

    for constant in [0.0, 0.01]:
        r = pd.Series([constant] * 30)
        assert math.isnan(compute_composite_metrics(r, rate)["sharpe"])
        assert math.isnan(sharpe_ratio(r.to_frame(), risk_free_rate=rate).iloc[0])
        assert math.isnan(_annualize_sharpe(r, rate))
        assert bootstrap_sharpe_ci(r, risk_free_rate=rate) is None
        mc = MonteCarloSimulation(r, seed=7, n_sims=5, risk_free_rate=rate).run()
        assert math.isnan(mc.summary["median_sharpe"])
    assert math.isnan(compute_composite_metrics(pd.Series(dtype=float), rate)["sharpe"])
    r = pd.Series([0.02, -0.02, 0.01, -0.01])
    expected = -rate / 252 / r.std() * 252**0.5
    assert compute_composite_metrics(r, rate)["sharpe"] == pytest.approx(expected)
    assert sharpe_ratio(r.to_frame(), risk_free_rate=rate).iloc[0] == pytest.approx(expected)


def test_constant_bootstrap_samples_do_not_add_zero_scores(monkeypatch):
    import numpy as np

    from backtester.walkforward.statistics import aggregation

    r = pd.Series([0.0] * 19 + [0.03])
    paths = iter([np.zeros(20, dtype=int), np.arange(20), np.zeros(20, dtype=int)])
    monkeypatch.setattr(aggregation, "stationary_bootstrap_indices", lambda *args: next(paths))
    value = r.mean() / r.std() * 252**0.5
    result = aggregation.bootstrap_sharpe_ci(r, n_resamples=2, risk_free_rate=0.0)
    assert result == pytest.approx((value, value))
    assert aggregation.bootstrap_sharpe_ci(r, n_resamples=1, risk_free_rate=0.0) is None


def test_constant_test_window_keeps_account_dates(tmp_path):
    import json
    import math
    from types import SimpleNamespace

    from backtester.walkforward.config import WalkForwardConfig
    from backtester.walkforward.engine import WalkForwardEngine
    from backtester.walkforward.folds.base import Fold
    from backtester.walkforward.runner import FoldRunner

    dates = pd.bdate_range("2020-01-01", periods=9)
    nav = pd.Series([100, 103, 99, 102, 101, 101, 101, 101, 101], index=dates)
    fold = Fold(0, "rolling", dates[0], dates[4], dates[5], dates[8], dates[4], None, None)
    fr = FoldRunner(fold, SimpleNamespace(net_asset_value=nav), risk_free_rate=0.02).run()
    assert math.isnan(fr.oos_sharpe) and fr.fold_status == "ok"
    result = WalkForwardEngine(WalkForwardConfig(), risk_free_rate=0.02)._aggregate([fr])
    assert result.oos_returns.index.equals(dates[5:])
    assert math.isnan(result.oos_sharpe) and math.isnan(result.overfit_ratio)
    assert math.isnan(result.oos_cagr) and result.oos_nav.iloc[-1] == 1
    assert (1 + result.oos_returns).prod() - 1 == 0
    data = result.to_dict()
    assert data["oos_sharpe"] is None and data["folds"][0]["oos_sharpe"] is None
    json.dumps(data, allow_nan=False)
    from backtester.walkforward.persistence import save_checkpoint

    save_checkpoint(str(tmp_path), {0: fr})
    record = json.loads((tmp_path / "wf_checkpoint.json").read_text())["0"]
    assert record["oos_sharpe"] is None and math.isfinite(record["is_sharpe"])
    assert data["sharpe_decay"] is None
    assert "nan" not in result.summary().lower()


def test_constant_and_missing_returns_are_distinct():
    from types import SimpleNamespace

    from backtester.walkforward.folds.base import Fold
    from backtester.walkforward.runner import FoldRunner

    dates = pd.bdate_range("2020-01-01", periods=9)
    nav = pd.Series([100, 103, 99, 102, 101, 101, float("nan"), 101, 101], index=dates)
    fold = Fold(0, "rolling", dates[0], dates[4], dates[5], dates[8], dates[4], None, None)
    fr = FoldRunner(fold, SimpleNamespace(net_asset_value=nav), risk_free_rate=0.02).run()
    assert fr.fold_status == "failed"


def test_constant_grid_candidate_cannot_beat_negative_sharpe():
    import asyncio
    from types import SimpleNamespace

    from backtester.walkforward.optimization.grid import GridSearchOptimizer

    def factory(cash, **kwargs):
        path = [100, 100, 100, 100] if cash else [100, 99, 100, 98]
        nav = pd.Series(path, index=pd.bdate_range("2020-01-01", periods=4))
        return SimpleNamespace(
            portfolio_data=SimpleNamespace(net_asset_value=nav), run=lambda: None
        )

    opt = GridSearchOptimizer({"cash": [True, False]})
    res = asyncio.run(opt.optimize(factory, "2020-01-01", "2020-01-06", {}))
    assert res.best_params == {"cash": False} and res.best_objective < 0
    assert res.n_failed == 1 and res.n_completed == 1
    failed = opt.optimize_fn(lambda _: float("nan"))
    assert failed.all_trials_failed and failed.best_params == {}


def test_constant_optuna_candidate_has_no_winner():
    import asyncio
    import math
    from types import SimpleNamespace

    from backtester.walkforward.optimization.optuna_ import OptunaOptimizer

    nav = pd.Series([100] * 4, index=pd.bdate_range("2020-01-01", periods=4))
    opt = OptunaOptimizer(
        param_space={"x": {"type": "int", "low": 1, "high": 2}},
        sampler="random",
        n_trials=2,
        seed=3,
    )

    def factory(**kwargs):
        return SimpleNamespace(
            portfolio_data=SimpleNamespace(net_asset_value=nav), run=lambda: None
        )

    res = asyncio.run(opt.optimize(factory, "2020-01-01", "2020-01-06", {}))
    assert res.all_trials_failed and res.n_failed == 2 and res.best_params == {}
    assert math.isnan(res.best_objective)
    import json

    assert res.to_dict()["best_objective"] is None
    assert res.summary_dict()["overview"]["best_objective"] is None
    json.dumps(res.to_dict(), allow_nan=False)
    json.dumps(res.summary_dict(), allow_nan=False)
    assert "n/a" in res.summary().lower()


def test_constant_resampling_does_not_invent_test_statistics():
    import math

    import numpy as np

    from backtester.validation.mcpt import MCPTConfig, MCPTRunner
    from backtester.validation.multiple_testing import romano_wolf_stepdown
    from backtester.walkforward.statistics.overfit import aggregate_overfit_ratio, sharpe_decay

    sample = np.full(30, 0.01)
    runner = MCPTRunner(MCPTConfig(seed=5))
    assert math.isnan(runner._metric_from_returns(sample, 0.02 / 252))
    panel = pd.DataFrame({"cash": sample, "variable": np.linspace(-0.02, 0.03, 30)})
    table = romano_wolf_stepdown(panel, n_resamples=100, seed=7, risk_free_rate=0.02)
    assert math.isnan(table.loc["cash", "statistic"])
    assert math.isnan(table.loc["cash", "p_adjusted"])
    assert math.isfinite(table.loc["variable", "p_adjusted"])
    assert aggregate_overfit_ratio([4, 1, np.nan], [2, np.nan, 3]) == 2
    assert sharpe_decay([3, np.nan, 1]) == pytest.approx(-1)
