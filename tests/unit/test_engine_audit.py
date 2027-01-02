# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from backtester.execution.commission import CommissionConfig, FixedBpsCommission, TieredCommission
from backtester.metrics.formatters import format_metric, format_metric_value_with_color
from backtester.portfolio.book import StrategyBook
from backtester.portfolio.portf_calc import PortfolioCalculations
from backtester.portfolio.rebalance import RebalanceEngine
from backtester.research.validation import selection
from backtester.risk.inverse_vol import InverseVolModel
from backtester.risk.position_limit import PositionLimitModel
from backtester.risk.risk_parity import RiskParityModel
from backtester.risk.vol_target import VolTargetModel
from backtester.validation.multiple_testing import romano_wolf_stepdown
from backtester.walkforward.statistics.aggregation import stationary_bootstrap_indices


def test_frozen_cannot_concentrate():
    desired = np.full(10, 0.095)
    mask = np.arange(10) == 0
    got = RebalanceEngine._rebalance_with_frozen_unavailable(desired, np.zeros(10), mask)
    assert got[0] == pytest.approx(0.095)
    assert max(got) <= 0.1
    assert got.sum() == pytest.approx(0.095)
    held = np.zeros(10)
    held[1] = 0.13
    got = RebalanceEngine._rebalance_with_frozen_unavailable(desired, held, mask)
    assert got[1] == 0.13 and 0 <= got[0] <= 0.095


def test_frozen_short_cannot_flip():
    got = RebalanceEngine._rebalance_with_frozen_unavailable(
        np.array([0.4, -0.4]), np.zeros(2), np.array([True, False])
    )
    np.testing.assert_allclose(got, [0.4, 0.0])


def test_book_stale():
    dates = pd.bdate_range("2026-01-02", periods=3)
    sleeves = {
        "a": pd.Series([100.0, 50.0, 50.0], dates),
        "b": pd.Series([100.0, 50.0], dates[[0, 2]]),
    }
    book = StrategyBook(sleeves, {"a": 0.5, "b": 0.5}, initial_capital=100).run()
    assert book.nav.iloc[-1] == pytest.approx(50)
    assert book.sleeve_units.b.iloc[1] == pytest.approx(book.sleeve_units.b.iloc[0])


def test_returns_book_initial_return():
    dates = pd.bdate_range("2026-01-02", periods=2)
    result = StrategyBook(
        {"a": pd.Series([0.1, 0.0], dates)}, {"a": 1.0}, series_kind="returns", initial_capital=100
    ).run()
    assert result.nav.tolist() == pytest.approx([110.0, 110.0])
    assert result.returns.tolist() == pytest.approx([0.1, 0.0])


@pytest.mark.parametrize("weight", [-0.2, 1.1])
def test_book_allocations(weight):
    with pytest.raises(ValueError):
        StrategyBook(
            {"a": pd.Series([1.0, 1.0], pd.date_range("2026-01-02", periods=2))}, {"a": weight}
        ).run()


def test_current_erc_gross():
    dates = pd.bdate_range("2026-01-02", periods=9)
    returns = pd.DataFrame(np.random.default_rng(42).normal(size=(9, 2)), index=dates)
    weights = pd.DataFrame(0.5, index=dates, columns=returns.columns)
    weights.iloc[-2:] = [[0.1, 0.1], [1.0, 1.0]]
    result = RiskParityModel(lookback=5).adjust(weights, returns)
    np.testing.assert_allclose(result.abs().sum(axis=1), weights.abs().sum(axis=1))


def test_erc_fallback():
    dates = pd.bdate_range("2026-01-02", periods=9)
    returns = pd.DataFrame({"a": np.arange(9), "b": 0.0}, index=dates)
    weights = pd.DataFrame(0.5, index=dates, columns=returns.columns)
    meta = {}
    result = RiskParityModel(lookback=5).adjust(weights, returns, metadata=meta)
    assert meta["risk_parity_fallback"]
    np.testing.assert_allclose(result, weights)


def test_oversize_block():
    r = pd.DataFrame(np.random.default_rng(4).normal(size=(60, 5)))
    with pytest.raises(ValueError, match="block"):
        romano_wolf_stepdown(r, seed=13, n_resamples=500, expected_block=10**9)
    with pytest.raises(ValueError, match="block"):
        stationary_bootstrap_indices(60, np.random.default_rng(42), 60)
    with pytest.warns(UserWarning, match="block"):
        romano_wolf_stepdown(r, seed=13, n_resamples=100, expected_block=21)


def test_duplicate_return_paths(tmp_path):
    nav = pd.DataFrame(
        1 + np.random.default_rng(4).normal(scale=0.01, size=(161, 11)), columns=list("abcdefghijk")
    ).cumprod()
    single = selection(nav, "a", tmp_path, risk_free_rate=0.0)
    best = nav[single["winner"]]
    repeated = selection(
        nav.assign(**{f"copy{i}": best for i in range(90)}), "a", tmp_path, risk_free_rate=0.0
    )
    assert (single["pbo"], single["dsr"]) == (repeated["pbo"], repeated["dsr"])
    assert repeated["trials_raw"] == 101 and repeated["trials_distinct"] == 11


def test_commission_last_tier():
    assert TieredCommission([(300, 0.0035)]).compute(10, 1000, 10000) == pytest.approx(3.50)


def test_fixed_bps_default():
    assert CommissionConfig().build() == FixedBpsCommission()


@pytest.mark.parametrize(
    "raw,cap,expected", [([0.9, 0.09, 0.01], 0.4, [0.4, 0.4, 0.2]), ([0.8, -0.2], 0.5, [0.5, -0.2])]
)
def test_signed_limits(raw, cap, expected):
    meta = {}
    result = PositionLimitModel(max_weight=cap).adjust(
        pd.DataFrame([raw]), pd.DataFrame(), metadata=meta
    )
    np.testing.assert_allclose(result.iloc[0], expected)
    if raw[-1] < 0:
        assert meta["unrealized_long_exposure"] == pytest.approx(0.3)


@pytest.mark.parametrize("vol,gap", [(0.0099, False), (0.0101, False), (0.30, True)])
def test_volatility_scaling(vol, gap):
    dates = pd.bdate_range("2026-01-02", periods=64)
    r = pd.DataFrame({"a": np.arange(64, dtype=float)}, index=dates)
    if gap:
        r.iloc[6] = np.nan
    r = r / r.iloc[:-1].std() * vol / np.sqrt(252)
    meta = {}
    result = VolTargetModel(rebalance_freq="D").adjust(
        pd.DataFrame(1.0, index=dates, columns=["a"]), r, metadata=meta
    )
    assert result.iloc[-1, 0] == pytest.approx(min(2.0, 0.15 / vol))
    assert meta["vol_target_warmup"]


def test_sparse_inverse_vol():
    dates = pd.bdate_range("2026-01-02", periods=64)
    r = pd.DataFrame({"a": np.arange(64, dtype=float), "b": np.nan}, index=dates)
    r = r / r.iloc[:-1].std() * 0.20 / np.sqrt(252)
    r.iloc[-4:-1, 1] = [-1e-8, 0.0, 1e-8]
    meta = {}
    result = InverseVolModel().adjust(
        pd.DataFrame(0.5, index=dates, columns=r.columns), r, metadata=meta
    )
    assert result.iloc[-1, 1] == 0
    assert meta["inverse_vol_excluded"]


def _metrics(values, dates):
    returns = pd.Series(values, index=pd.to_datetime(dates))
    return PortfolioCalculations(
        SimpleNamespace(returns=returns, returns_for_metrics=returns.iloc[1:])
    )


def test_win_periods():
    assert (
        _metrics([0.0, 0.01], ["2026-01-01", "2026-01-02"]).compute_period_stats()["win_days"]
        == 100
    )
    assert (
        _metrics(
            [0.0, 0.1, -0.1], ["2026-01-01", "2026-01-02", "2026-03-01"]
        ).compute_period_stats()["win_month"]
        == 50
    )


def test_short_annualization():
    assert np.isnan(
        _metrics([0.05, 0.05], ["2026-01-01", "2026-01-02"]).compute_annualized_return()
    )


def test_flat_sortino():
    assert np.isnan(
        _metrics(
            [0.0] + [-0.001] * 21, pd.bdate_range("2026-01-02", periods=22)
        ).compute_sortino_ratio(0.0)
    )


def test_zero_missing_and_color():
    assert format_metric(0.0, "ratio") == "0.00"
    assert format_metric(np.nan, "ratio") == "n/a"
    for value in ("1.20%", "-3.20%"):
        assert value in str(format_metric_value_with_color(value))


def test_pandas_floor():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    for name in ("pyproject.toml", "requirements.txt"):
        assert "pandas>=2.2" in (root / name).read_text()


def test_book_opening_drift():
    from backtester.portfolio.rebalance import RebalancePolicy

    dates = pd.bdate_range("2026-01-02", periods=2)
    result = StrategyBook(
        {"a": pd.Series([0.1, 0.1], dates), "b": pd.Series([0.0, 0.0], dates)},
        {"a": 0.5, "b": 0.5},
        series_kind="returns",
        initial_capital=100,
        rebalance_policy=RebalancePolicy(frequency=None),
    ).run()
    assert result.nav.tolist() == pytest.approx([105.0, 110.5])
    assert result.sleeve_units.a.tolist() == pytest.approx([50.0, 50.0])


def test_book_keeps_stale_units_with_costs():
    from backtester.portfolio.weight_cost import FixedBpsWeightCostModel

    dates = pd.bdate_range("2026-01-02", periods=3)
    sleeves = {
        "a": pd.Series([100.0, 110.0, 110.0], dates),
        "b": pd.Series([100.0, 50.0], dates[[0, 2]]),
    }
    allocations = pd.DataFrame({"a": [0.5, 0.1, 0.1], "b": [0.5, 0.5, 0.5]}, index=dates)
    book = StrategyBook(
        sleeves,
        allocations,
        weight_cost_model=FixedBpsWeightCostModel(total_bps=100),
        initial_capital=100,
    ).run()
    assert book.cost_breakdown.trade_values.b.iloc[1] == 0
    assert book.sleeve_units.b.iloc[1] == pytest.approx(book.sleeve_units.b.iloc[0])


def test_research_annualization():
    from backtester.research.report import _stats

    r = pd.Series(0.05, index=pd.bdate_range("2026-01-02", periods=2))
    assert _stats(r, 0.0)["cagr"] is None


def test_benchmark_preceding_session_and_timezone():
    import asyncio

    from backtester.engines.benchmark import get_benchmark_returns

    class Client:
        async def get(self, route, params):
            self.params = params
            return [
                {"date": "2026-01-02", "adj_close": 100},
                {"date": "2026-01-05", "adj_close": 110},
            ]

    c = Client()
    index = pd.DatetimeIndex(["2026-01-05"])
    result = asyncio.run(get_benchmark_returns(index, "SPY", index[0], index[0], sdk_client=c))
    assert c.params == {"start": "2026-01-02", "end": "2026-01-06"}
    assert result.iloc[0] == pytest.approx(0.1)
    assert result.attrs["coverage_sessions"] == 1


def test_benchmark_label():
    from backtester.core import Backtester

    period = {"start": "2026-01-02", "end": "2026-01-06"}
    assert (
        Backtester(backtest_period=period, benchmark_symbol="SPY")._benchmark["name"]
        == "SPY (adj. close, total return)"
    )
    assert Backtester(backtest_period=period)._benchmark["name"] == "S&P 500 Index"


def test_crisis_coverage():
    from backtester.portfolio.crisis_analysis import CrisisPeriod, _analyze_period

    dates = pd.bdate_range("2026-01-05", periods=4)
    r = pd.Series([0.5, 0.1, 0.0, 0.1], index=dates)
    row = _analyze_period(CrisisPeriod("Shock", dates[0], dates[-1]), r, r.iloc[:3])
    assert row.strategy_return == pytest.approx(0.21)
    assert row.expected_sessions == row.coverage_sessions == 3
    assert row.benchmark_reason and row.benchmark_return is None


def test_capacity_multiplier():
    from backtester.execution.slippage import OrderSide
    from backtester.research.capacity import EquityFills, Impact

    dates = pd.bdate_range("2026-01-02", periods=24)
    bars = {
        "close": pd.DataFrame({"a": np.arange(24) + 100.0}, index=dates),
        "volume": pd.DataFrame({"a": 1000.0}, index=dates),
    }
    bar = SimpleNamespace(timestamp=dates[-1])
    base = Impact(bars, 2)
    stressed = Impact(bars, 2, multiplier=3)
    base.instrument = stressed.instrument = "a"
    assert stressed.compute(100, 50, OrderSide.BUY, bar) - 100 == pytest.approx(
        3 * (base.compute(100, 50, OrderSide.BUY, bar) - 100)
    )
    assert (
        EquityFills(slippage=base, max_volume_participation=0.1)._bar_fill_capacity("a", bar) == 100
    )


def test_rebalance_reports_frozen_breach_and_respects_budgets():
    from backtester.portfolio.rebalance import RebalancePolicy

    dates = pd.bdate_range("2026-01-02", periods=3)
    weights = pd.DataFrame([[0.10, 0.08], [0.10, 0.10], [0.10, 0.10]], index=dates)
    returns = pd.DataFrame([[0.0, 0.0], [np.nan, -0.5], [0.1, 0.0]], index=dates)
    engine = RebalanceEngine(
        RebalancePolicy(),
        max_position_size=0.10,
        max_gross_leverage=0.20,
        max_margin_utilization=0.18,
    )
    actual, _ = engine.run(weights, returns)
    assert actual.abs().sum(axis=1).max() <= 0.18 + 1e-12
    assert actual.iloc[1, 0] > 0.10
    assert engine.stats["target_limit_violation"] == 2
    assert engine.stats["actual_limit_violation"] == 1
    assert engine.stats["untradeable_limit_violation"] == 1


def test_first_close_cannot_earn_first_return():
    dates = pd.bdate_range("2026-01-02", periods=2)
    sleeves = {"a": pd.Series([0.10, 0.10], dates)}
    allocations = pd.DataFrame({"a": [1.0]}, index=dates[:1])

    def replay(weights):
        return StrategyBook(sleeves, weights, series_kind="returns", initial_capital=100).run()

    assert replay(allocations).nav.tolist() == pytest.approx([100.0, 110.0])
    allocations.loc[dates[0] - pd.Timedelta(days=1), "a"] = 0.5
    assert replay(allocations.sort_index()).nav.tolist() == pytest.approx([105.0, 115.5])


def test_local_intraday_benchmark_keeps_clock_time():
    from backtester.engines.benchmark import local_benchmark_returns

    times = pd.date_range("2026-01-02 09:30", periods=3, freq="15min", tz="America/New_York")
    frame = pd.DataFrame({("SPY", "adj_close"): [100.0, 101.0, 102.0]}, index=times)
    r = local_benchmark_returns(frame, times.tz_convert("UTC"), "SPY")
    assert r.index.equals(times.tz_convert("UTC"))
    assert r.iloc[1:].tolist() == pytest.approx([0.01, 102 / 101 - 1])
    assert r.attrs["coverage_sessions"] == 2


@pytest.mark.asyncio
async def test_daily_raw_benchmark_at_close():
    from backtester.engines.benchmark import get_benchmark_returns

    class Client:
        async def get(self, route, params):
            return [{"date": "2026-01-02", "close": 100.0}, {"date": "2026-01-05", "close": 105.0}]

    end = pd.DatetimeIndex(["2026-01-05 16:00"], tz="America/New_York")
    r = await get_benchmark_returns(end, "SPY", sdk_client=Client())
    assert r.iloc[0] == pytest.approx(0.05)
    assert r.attrs["benchmark_name"] == "SPY (raw close, price return)"
    bars = pd.date_range("2026-01-05 00:00", periods=2, freq="1h")
    assert (await get_benchmark_returns(bars, "SPY", sdk_client=Client())).isna().all()
