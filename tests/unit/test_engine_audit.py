# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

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


def test_local_benchmark_uses_declared_price_basis():
    from backtester.core import Backtester

    settings = dict(
        backtest_period={"start": "2026-01-02", "end": "2026-01-06"},
        local_data=pd.DataFrame(),
        benchmark_symbol="SPY",
        price_basis="split_adjusted",
    )
    assert Backtester(**settings)._benchmark["name"] == "SPY (split-adjusted close, price return)"
    assert Backtester(**settings, benchmark_name="Custom")._benchmark["name"] == "Custom"
    settings.update(price_basis="raw", execution_mode="orders")
    assert Backtester(**settings)._benchmark["name"] == "SPY (local adj_close)"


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


def _bar(day, opening=100.0, high=101.0, low=99.0, volume=100.0, close=100.0):
    from backtester.execution.order_types import BarData

    return BarData(
        pd.Timestamp("2026-01-05") + pd.Timedelta(days=day), opening, high, low, close, volume
    )


def _entry(engine, qty=100, **levels):
    from backtester.execution.order_types import BracketSpec, Order, OrderSide, OrderType

    engine.submit(Order("A", OrderSide.BUY, qty, OrderType.BRACKET, bracket=BracketSpec(**levels)))
    return engine.order_history


def test_partial_oco_keeps_stop():
    from backtester.execution import FillEngine, Order, OrderSide, OrderType

    engine = FillEngine(max_volume_participation=0.1)
    engine.process_bar("A", _bar(0))
    tp = Order("A", OrderSide.SELL, 100, OrderType.LIMIT, limit_price=110.0, oco_pair_id="pair")
    stop = Order("A", OrderSide.SELL, 100, OrderType.STOP, stop_price=90.0, oco_pair_id="pair")
    engine.submit(tp)
    engine.submit(stop)
    fills = engine.process_bar("A", _bar(1, high=112.0))
    assert fills[0].quantity == 10
    assert stop.is_active and stop.remaining_qty == 90
    engine.process_bar("A", _bar(2, opening=81.0, high=85.0, low=80.0, close=82.0))
    assert stop.filled_qty == 10 and tp.remaining_qty == 80


def test_open_entry_activates_intrabar_stop_first():
    from backtester.execution import FillEngine

    engine = FillEngine()
    entry, tp, stop = _entry(engine, take_profit_price=110.0, stop_loss_price=90.0)
    fills = engine.process_bar("A", _bar(0, high=113.0, low=82.0, close=82.0))
    assert [f.fill_price for f in fills] == [100.0, 90.0]
    assert not tp.is_active and stop.filled_qty == entry.filled_qty == 100


def test_close_entry_defers_and_gap_crosses_stop():
    from backtester.execution import FillEngine

    engine = FillEngine(fill_at="close")
    _entry(engine, take_profit_price=110.0, stop_loss_price=90.0)
    assert len(engine.process_bar("A", _bar(0, low=82.0))) == 1
    assert engine.process_bar("A", _bar(1, opening=82.0, low=80.0))[0].fill_price == 82.0


def test_bracket_avg_entry_and_partial_exit():
    from backtester.execution import FillEngine

    engine = FillEngine(max_volume_participation=0.5, volume_lookback=1)
    engine.process_bar("A", _bar(0, volume=100))
    entry, tp, stop = _entry(engine, take_profit_pct=0.10, stop_loss_pct=0.10)
    engine.process_bar("A", _bar(1, volume=20))
    assert entry.filled_qty == 50
    engine.process_bar("A", _bar(2, opening=112, low=111, high=113, volume=40))
    assert tp.filled_qty == 10 and entry.is_active
    assert stop.remaining_qty == 40
    engine.process_bar("A", _bar(3, opening=105, high=106, low=103))
    assert entry.filled_qty == 70
    assert tp.remaining_qty == stop.remaining_qty == 60
    assert tp.limit_price == pytest.approx(entry.avg_fill_price * 1.1)
    assert stop.stop_price == pytest.approx(entry.avg_fill_price * 0.9)


def test_partial_fill_counts_for_expiry():
    from backtester.execution import FillEngine, Order, OrderSide, OrderStatus

    engine = FillEngine(max_volume_participation=0.1)
    engine.process_bar("A", _bar(0))
    order = Order("A", OrderSide.BUY, 100, expires_after_bars=1)
    engine.submit(order)
    engine.process_bar("A", _bar(1))
    assert order.filled_qty == 10 and order.status == OrderStatus.EXPIRED


def test_gtc_retry():
    from backtester.execution import FillEngine, Order, OrderSide, OrderType

    engine = FillEngine(pre_fill_check=lambda *args: "margin")
    order = Order("A", OrderSide.BUY, 10, OrderType.LIMIT, limit_price=100.0)
    engine.submit(order)
    assert not engine.process_bar("A", _bar(0)) and order.is_active
    engine.pre_fill_check = None
    assert engine.process_bar("A", _bar(1))[0].quantity == 10


def test_automatic_pending_reserve():
    from backtester.risk.pre_trade import PreTradeRisk

    assert PreTradeRisk(max_margin_utilization=1.0).reserve_pending_orders


@pytest.mark.parametrize(
    "kind,kwargs",
    [
        ("LIMIT", {"limit_price": np.nan}),
        ("STOP", {"stop_price": -1.0}),
        ("STOP_TRAIL", {"trail_amount": -1}),
        ("STOP_TRAIL", {"trail_percent": np.inf}),
    ],
)
def test_bad_submit(kind, kwargs):
    from backtester.execution import FillEngine, Order, OrderSide, OrderType

    with pytest.raises(ValueError):
        FillEngine().submit(Order("A", OrderSide.BUY, 1, OrderType[kind], **kwargs))


def test_unique_order_ids():
    from backtester.execution import FillEngine, Order, OrderSide

    engine = FillEngine()
    engine.submit(Order("A", OrderSide.BUY, 1, order_id="one"))
    with pytest.raises(ValueError):
        engine.submit(Order("A", OrderSide.BUY, 1, order_id="one"))


def test_unknown_contract():
    from backtester.execution.contract_spec import get_contract_spec

    with pytest.raises(ValueError):
        get_contract_spec("unknown-performance-symbol")


@pytest.mark.parametrize("scheme", ["commission", "slippage", "tiered"])
def test_negative_fees(scheme):
    from backtester.execution.slippage import FixedBpsSlippage

    with pytest.raises(ValueError):
        {
            "commission": lambda: FixedBpsCommission(-1),
            "slippage": lambda: FixedBpsSlippage(-1),
            "tiered": lambda: TieredCommission([(100, -0.01)]),
        }[scheme]()


def test_impact_splitting_does_not_reduce_cost():
    from backtester.execution import FillEngine, Order, OrderSide
    from backtester.execution.slippage import MarketImpactSlippage

    def cost(sizes):
        engine = FillEngine(slippage=MarketImpactSlippage())
        for size in sizes:
            engine.submit(Order("A", OrderSide.BUY, size))
        return sum(f.slippage * f.quantity for f in engine.process_bar("A", _bar(0)))

    assert cost([20, 80]) == pytest.approx(cost([100]))


def _order_replay(order, terms=None):
    from backtester.execution import ContractSpec, FillEngine
    from backtester.execution.simulator import ExecutionSimulator
    from backtester.portfolio.accounting.ledger import PortfolioLedger

    dates = pd.bdate_range("2026-01-05", periods=5, tz="UTC")
    ledger = PortfolioLedger(
        initial_cash=100,
        instruments=["A"],
        contract_spec_resolver=lambda key: ContractSpec.equity(key, min_quantity=2),
    )
    engine = FillEngine()
    from backtester.portfolio.corporate_actions import EquityEvents

    sim = ExecutionSimulator(
        fill_engine=engine, ledger=ledger, financing=terms, equity_events=EquityEvents("raw")
    )
    frame = pd.DataFrame({"A": [10] * 5}, index=dates)
    opens = frame.copy()
    opens.iloc[2, 0] = 5

    def submit(day, *args):
        if day == dates[0]:
            engine.submit(order)

    sim.run(open_=opens, low=opens, high=frame, close=frame, volume=100 * frame, on_bar=submit)
    return sim


@pytest.mark.parametrize("sym,q,p", [("B", 2, 10), ("A", 1, 10), ("A", 2.5, 10), ("A", 2, 10.005)])
def test_enforce_contract_at_submit(sym, q, p):
    from backtester.execution import Order, OrderSide, OrderType

    with pytest.raises(ValueError):
        _order_replay(Order(sym, OrderSide.BUY, q, OrderType.LIMIT, limit_price=p))


def test_opening_maintenance_breach():
    from decimal import Decimal

    from backtester.execution import Order, OrderSide
    from backtester.portfolio.financing import Financing

    sim = _order_replay(Order("A", OrderSide.BUY, 15), Financing(Decimal(0), {}, Decimal("0.4")))
    assert sim.funding_book.halted
    assert len([o for o in sim.fill_engine.order_history if o.tag == "maintenance"]) == 1
    assert sim.ledger.positions["A"] == 0


def test_rejected_stop_reports_loss_of_protection():
    from backtester.execution import FillEngine, OrderSide

    engine = FillEngine(
        pre_fill_check=lambda order, *args: "restricted" if order.side == OrderSide.SELL else None
    )
    _, _, stop = _entry(engine, take_profit_price=110.0, stop_loss_price=90.0)
    engine.process_bar("A", _bar(0))
    engine.process_bar("A", _bar(1, low=82.0))
    assert "protection" in stop.rejection_reason and "restricted" in stop.rejection_reason


@pytest.mark.parametrize("kind", ["future", "missing", "duplicate", "unordered"])
def test_grid_rejects_bad_sessions(kind):
    import asyncio

    from backtester.walkforward.optimization.grid import GridSearchOptimizer

    dates = pd.bdate_range("2026-01-01", "2026-01-30")
    index = {
        "future": dates + pd.DateOffset(months=7),
        "missing": dates.delete(3),
        "duplicate": dates.insert(2, dates[2]),
        "unordered": dates[::-1],
    }[kind]
    nav = pd.Series(100 + np.arange(len(index)) ** 2, index=index)

    def factory(**kwargs):
        return SimpleNamespace(
            run=lambda: None, portfolio_data=SimpleNamespace(net_asset_value=nav)
        )

    with pytest.raises(ValueError):
        asyncio.run(
            GridSearchOptimizer._evaluate_backtest(factory, {}, "2026-01-01", "2026-01-30", {})
        )


def test_optuna_proposals_need_fresh_scores():
    from backtester.walkforward.optimization.optuna_ import OptunaOptimizer

    opt = OptunaOptimizer(
        {"p": ("int", 1, 2)}, n_trials=1, warm_start_trials=[dict(params={"p": 1}, value=1000000.0)]
    )
    result = opt.optimize_fn(lambda params: float(params["p"]))
    assert result.best_objective == 1.0 and len(result.trials) == 1
    assert result.trials[0].origin == "warm_start"


def test_reject_minimize_sharpe():
    from backtester.walkforward.optimization.optuna_ import OptunaOptimizer

    with pytest.raises(ValueError):
        OptunaOptimizer(direction="minimize", objective="sharpe")


def test_research_excludes_reserved_period():
    import asyncio

    from tests.unit.test_research_report import account

    result = account()
    cfg = {"holdout_start": "2020-11-02", "permutations": 10, "seed": 3}
    report = asyncio.run(result.research(config=cfg)).data
    nav = result._nav()
    assert report["performance"]["observations"] == len(nav.loc[:"2020-10-31"]) - 1
    assert "performance" not in report["holdout"]
    nav.iloc[-1] *= 1.5
    assert asyncio.run(result.research(config=cfg)).data == report
    assert report["capacity"]["uncovered_trades"] == 0 or not report["capacity"]["passed"]


def test_research_missing_benchmark_and_seed():
    import asyncio

    from tests.unit.test_research_report import account

    result = account()
    cfg = {
        "benchmark_returns": result._nav().pct_change().drop(result._nav().index[3]),
        "permutations": 10,
    }
    report = asyncio.run(result.research(config=cfg)).data
    assert "benchmark" in report["unavailable"]
    assert "random_assignment" not in report["alternative_portfolios"]
    with pytest.raises(ValueError):
        asyncio.run(result.research(config=dict(cfg, thresholds={"max_drawdown_floor": 0.5})))


def test_fold_requires_all_sessions():
    from backtester.walkforward.runner import FoldRunner

    dates = pd.bdate_range("2020-01-02", "2020-06-30")
    nav = pd.Series(100.0, index=dates)
    fold = SimpleNamespace(train_start=dates[0], oos_end=dates[-1])
    runner = FoldRunner(fold, SimpleNamespace(net_asset_value=nav))
    with pytest.raises(ValueError):
        runner._validate_fold_portfolio_bounds(SimpleNamespace(net_asset_value=nav.drop(dates[3])))


def test_decision_date_bounds():
    from backtester.observations import ObservationBacktester
    from backtester.observations.fundamentals import FundamentalBacktester

    times = pd.bdate_range("2026-01-05", periods=2, tz="UTC")
    for getter in (ObservationBacktester.observations_at, FundamentalBacktester.fundamentals_at):
        with pytest.raises(ValueError, match="decision"):
            getter(SimpleNamespace(), times, decision_date=times[0])


def test_quarterly_strategy_sees_only_completed_history():
    from backtester.research.validation import Quarterly

    dates = pd.bdate_range("2020-01-01", "2020-07-02", tz="UTC")
    prices = pd.DataFrame(
        dict.fromkeys(["open", "close", "low", "high", "adj_close", "volume"], 1.0), index=dates
    )
    prices["date"] = dates
    prices["symbol"] = "AAPL"
    observed = []

    def compute(view):
        history = view.universe.dates
        observed.append(history[-1])
        assert not hasattr(view._fundamental_data, "align")
        assert view.data.get_feature("close").index[-1] == history[-1]
        with pytest.raises(TypeError):
            view.data.get_feature("close", idx=dates)
        with pytest.raises(TypeError):
            view.fundamentals_at(dates[-1:], cut=dates[-1])
        with pytest.raises(ValueError, match="decision"):
            view.fundamentals_at(dates[-1:])
        with pytest.raises(ValueError, match="decision"):
            view.fundamentals_at(dates[-1:], decision_date=dates[-1])
        return pd.DataFrame(1.0, index=history, columns=["AAPL"])

    study = SimpleNamespace(
        slots=1,
        reserve=0.05,
        required_fields=(),
        symbols=["AAPL"],
        schedule="BQS",
        _compute_signals=compute,
        _compute_weights=lambda v: v.signals,
    )
    archive = SimpleNamespace(source="test", require=lambda fields: None, align=lambda *args: {})
    Quarterly(study, archive, prices).targets(dates, 1)
    assert observed == [dates[dates.month == i][-1] for i in [3, 6]]


def test_holdout_requires_a_fixed_report_and_one_reveal():
    import asyncio

    from tests.unit.test_research_report import account

    result = account()
    with pytest.raises(ValueError):
        result.reveal_holdout()
    cfg = {"holdout_start": "2020-11-02", "permutations": 10, "seed": 3}
    before = asyncio.run(result.research(config=cfg)).data
    reserved = result.reveal_holdout().data
    assert (
        reserved["performance"]["observations"] + before["performance"]["observations"]
        == len(result._nav()) - 1
    )
    with pytest.raises(ValueError):
        result.reveal_holdout()
    with pytest.raises(ValueError):
        asyncio.run(result.research(config=cfg))


def test_expected_max_cannot_be_negative():
    from backtester.walkforward.statistics.deflated_sharpe import _expected_max_sr, deflated_sharpe

    assert _expected_max_sr(1.0, 1.001) == 0
    with pytest.raises(ValueError):
        deflated_sharpe([0.1, 0.2], n_trials=1, n_obs=40)


def test_mcpt_null_and_common_calendar():
    from backtester.validation.mcpt import MCPTConfig, MCPTRunner

    runner = MCPTRunner(MCPTConfig(seed=5, n_permutations=10, store_null_paths=2))
    null = np.arange(10, dtype=float)
    null[0] = np.nan
    result = runner._finalize(0.5, null, periods_per_year=252, metric_is_per_period_sharpe=True)
    assert result.p_value is None and "unavailable" in result.summary()
    idx = pd.bdate_range("2020-01-01", periods=60)
    frame = pd.DataFrame(np.random.default_rng(42).normal(0, 0.01, (60, 2)), index=idx)
    frame.iloc[:3, 1] = np.nan
    result = runner.run(pd.DataFrame(0.5, index=idx, columns=frame.columns), frame)
    assert result.nav_index.equals(idx[3:])
    assert any("ragged" in warning for warning in result.warnings)


def test_cpcv_custom_calendar():
    from backtester.walkforward.folds.cpcv import CPCVFoldScheme

    frame = pd.DataFrame(
        np.random.default_rng(42).normal(0, 0.01, (180, 2)),
        index=pd.date_range("2020-01-01", periods=180),
    )
    scheme = CPCVFoldScheme()
    pd.testing.assert_frame_equal(
        scheme.select(frame, annual_rate=0.04, periods_per_year=365),
        scheme.select(frame, annual_rate=0.04 * 252 / 365),
    )
    with pytest.raises(ValueError):
        scheme.select(frame, annual_rate=0.04, periods_per_year=0)


def test_synthetic_folds_have_no_inference():
    from backtester.walkforward.config import WalkForwardConfig
    from backtester.walkforward.engine import WalkForwardEngine
    from backtester.walkforward.folds.base import Fold
    from backtester.walkforward.runner import FoldRunner

    dates = pd.bdate_range("2020-01-01", periods=100)
    nav = pd.Series(100 + np.sin(np.arange(100)), index=dates)
    nav.iloc[50:] -= 20
    fold = Fold(0, "rolling", dates[0], dates[49], dates[50], dates[-1], dates[49], None, None)
    runner = FoldRunner(fold, SimpleNamespace(net_asset_value=nav))
    fr = runner.run()
    result = WalkForwardEngine(WalkForwardConfig(), backtester_factory=lambda: None)._aggregate(
        [fr, fr]
    )
    assert result.oos_aggregation == "synthetic_overlap_mean"
    assert result.sharpe_ci_5pct is None and result.deflated_sharpe is None
    assert np.isnan(result.oos_sharpe)
    assert fr.oos_max_dd < -0.19
    assert runner._rank_stability_logit_from_scores([float("-inf"), 1.0, 2.0]) < 0
    with pytest.warns(DeprecationWarning):
        assert result.pbo is None


def test_tag_cannot_override_liquidation():
    from decimal import Decimal

    from backtester.execution import ContractSpec, FillEngine, Order, OrderSide
    from backtester.portfolio.financing import Financing, FundingBook

    engine = FillEngine()
    book = FundingBook(Financing(Decimal(0), {}, Decimal("0.4")))
    fake = Order("A", OrderSide.BUY, 1, tag="maintenance")
    engine.submit(fake)
    for day in (1, 2):
        book.close(
            day,
            Decimal(20),
            {"A": 75},
            SimpleNamespace(cash=-55.0, positions={"A": 15}, contract_spec=ContractSpec.equity),
            engine,
        )
    assert not fake.is_active and len(engine.order_history) == 2
    assert engine.pending_orders[0].side == OrderSide.SELL


def test_bracket_tick_check():
    from backtester.execution import Order, OrderSide, OrderType
    from backtester.execution.order_types import BracketSpec

    with pytest.raises(ValueError, match="tick"):
        _order_replay(
            Order(
                "A",
                OrderSide.BUY,
                2,
                OrderType.BRACKET,
                bracket=BracketSpec(take_profit_price=11.005, stop_loss_price=9.0),
            )
        )


def test_partial_quantity_step():
    from backtester.execution import ContractSpec, ExecutionSimulator, FillEngine, Order, OrderSide
    from backtester.portfolio.accounting import PortfolioLedger

    frame = pd.DataFrame({"A": [1.0] * 4}, index=pd.bdate_range("2020-01-03", periods=4))
    ledger = PortfolioLedger(
        initial_cash=100, instruments=["A"], contract_spec_resolver=ContractSpec.equity
    )
    engine = FillEngine(max_volume_participation=0.25, expected_open_volume_fraction=1.0)
    sim = ExecutionSimulator(fill_engine=engine, ledger=ledger)

    def submit(day, *args):
        if day == frame.index[0]:
            engine.submit(Order("A", OrderSide.BUY, 6))

    sim.run(open_=frame, low=frame, high=frame, close=frame, volume=10 * frame, on_bar=submit)
    assert [f.quantity for f in engine.fill_history] == [2.0, 2.0, 2.0]


def test_bar_permutations_use_common_sessions():
    from backtester.validation.mcpt import MCPTConfig, MCPTRunner

    dates = pd.bdate_range("2020-01-02", periods=50)
    prices = pd.DataFrame(np.random.default_rng(42).normal(100.0, 1.0, (50, 2)), index=dates)
    prices.iloc[:4, 1] = np.nan
    result = MCPTRunner(
        MCPTConfig(mode="bar_permutation", n_permutations=10, seed=5, store_null_paths=2)
    ).run_bars(prices, lambda p: pd.DataFrame(0.5, index=p.index, columns=p.columns))
    assert result.nav_index.equals(dates[5:])
    assert any("ragged" in warning for warning in result.warnings)


def test_local_trial_window_is_private():
    import asyncio

    from backtester.walkforward.optimization.grid import GridSearchOptimizer

    dates = pd.bdate_range("2026-01-01", "2026-02-02")
    prices = pd.DataFrame({"date": dates, "close": np.arange(len(dates)) + 1.0})
    seen = []

    def factory(**kwargs):
        seen.extend(kwargs["local_data"]["date"].tolist())
        nav = pd.Series(100 + np.arange(len(dates) - 1) ** 2, index=dates[:-1])
        return SimpleNamespace(
            run=lambda: None, portfolio_data=SimpleNamespace(net_asset_value=nav)
        )

    asyncio.run(
        GridSearchOptimizer._evaluate_backtest(
            factory, {}, "2026-01-01", "2026-01-30", {"local_data": prices}
        )
    )
    assert seen == list(dates[:-1])
    assert len(prices) == len(dates)


def test_invalid_holdout_cannot_change_training_report():
    import asyncio

    from tests.unit.test_research_report import account

    result = account()
    cfg = {"holdout_start": "2020-11-02", "permutations": 10, "seed": 3}
    report = asyncio.run(result.research(config=cfg)).data
    result._nav().iloc[-1] = np.nan
    assert asyncio.run(result.research(config=cfg)).data == report
    with pytest.raises(ValueError):
        result.reveal_holdout()


def test_same_day_actions_are_ordered():
    from decimal import Decimal as D

    from tests.unit.test_corporate_actions import Action, EquityEvents, dates, replay

    events = (
        Action("AAPL", dates[2], dates[1], "delist", D(4)),
        Action("AAPL", dates[2], dates[1], "dividend", D(1), dates[4]),
        Action("AAPL", dates[2], dates[1], "split", D(2)),
    )
    sim, r = replay(EquityEvents("raw", events), {0: 2}, [10, 10, 4, 4, 4])
    assert [row["kind"] for row in sim.action_book.history] == [
        "split",
        "dividend",
        "delist",
        "payment",
    ]
    assert r.receivables.tolist() == [0, 0, 4, 4, 0]
    assert r.nav.tolist() == [100] * 5
    with pytest.raises(ValueError, match="duplicate"):
        replay(EquityEvents("raw", events + events[-1:]), {0: 2}, [10] * 5)


def test_dividend_buying_power_is_separate_from_nav():
    from backtester.execution.contract_spec import get_contract_spec
    from backtester.execution.order_types import Order, OrderSide
    from backtester.portfolio.accounting.ledger import PortfolioLedger
    from backtester.risk.pre_trade import PreTradeRisk

    ledger = PortfolioLedger(
        initial_cash=100, instruments=["AAPL"], contract_spec_resolver=get_contract_spec
    )
    ledger.receivable = 10
    marks = {"AAPL": 1}
    nav, _ = ledger.mark_to_market(marks)
    snap = ledger.snapshot(prices=marks, nav=nav)
    assert snap.nav == nav == 110
    assert snap.buying_power == 100
    decision = PreTradeRisk(max_margin_utilization=1).evaluate(
        Order("AAPL", OrderSide.BUY, 101), portfolio=snap, contract_spec_resolver=get_contract_spec
    )
    assert not decision.approved
    assert decision.projected_buying_power == -1


@pytest.mark.parametrize("mode,route", [("orders", "fast"), ("weights", "orders")])
def test_launcher_equity_events(mode, route, tmp_path):
    import asyncio
    from decimal import Decimal as D

    from backtester import Backtester
    from backtester.execution.commission import ZeroCommission
    from backtester.portfolio.corporate_actions import Action, EquityEvents
    from backtester.portfolio.financing import Financing

    dates = pd.bdate_range("2026-01-05", periods=5, tz="UTC")
    bars = pd.DataFrame(
        dict(date=dates, symbol="AAPL", close=[10, 10, 9, 9, 9], adj_close=9, volume=10000)
    )
    for col in ["open", "high", "low"]:
        bars[col] = bars.close

    class Account(Backtester):
        def _compute_orders(self, date, bars, current_positions, nav):
            if date == dates[0]:
                self.order_market("AAPL", 2)

        def _compute_signals(self):
            return self.instruments_data.get_feature("close") * 0 + 0.2

        def _compute_weights(self):
            return self.signals

    action = Action("AAPL", dates[2], dates[1], "dividend", D(1), dates[4])
    terms = Financing(D("0.05"), {}, D("0.25"))
    model = Account(
        source="local",
        local_data=bars,
        instruments=["AAPL"],
        initial_capital=100,
        backtest_period={"start": "2026-01-05", "end": "2026-01-09"},
        reports_directory=str(tmp_path),
        equity_events=EquityEvents("raw", (action,)),
        financing=terms,
        price_basis="raw",
        cash_buffer=0,
        execution_mode=mode,
        weight_execution=route,
        fill_at="open",
        cost_profile="zero",
        commission_scheme=ZeroCommission(),
        skip_analysis=True,
        show_text_reports=False,
    )
    asyncio.run(model.run_strategy())
    data = model.portfolio_data
    assert data.cash_buffer == 0
    assert data.receivables.tolist() == [0, 0, 2, 2, 0]
    np.testing.assert_allclose(data.net_asset_value, [100] * 5)
    data.assert_accounting_identity()
    assert model.execution_simulator.funding_book.terms == terms
    meta = model._build_run_metadata()
    assert meta["price_basis"] == "raw"
    assert meta["financing_model"] == "ACT/365 debit"
    assert meta["funding_profile"]["corporate_actions"] == "explicit"
    settings = meta["manifest"]["configuration"]
    assert settings["funding_profile"] == meta["funding_profile"]
    assert meta["local_data"]["price_basis"] == "raw"


@pytest.mark.parametrize(
    "options", [dict(cash_buffer=-1), dict(cash_buffer=np.nan), dict(price_basis="unknown")]
)
def test_launcher_rejects_bad_inputs(options):
    from backtester import Backtester

    with pytest.raises(ValueError):
        Backtester(backtest_period={"start": "2026-01-05", "end": "2026-01-09"}, **options)


def test_canonical_indicator_follows_actual_price_column():
    import asyncio

    from backtester import Backtester
    from backtester.portfolio.instr_data import InstrumentData

    dates = pd.bdate_range("2026-01-05", periods=3, tz="UTC")
    prices = pd.DataFrame(
        {("AAPL", "close"): [10, 9, 10], ("AAPL", "adj_close"): [9, 9, 10]}, index=dates
    )
    data = SimpleNamespace(prices=prices, parameters=pd.DataFrame(index=dates))
    state = SimpleNamespace(
        instruments_data=data,
        ti=SimpleNamespace(SMA=lambda data, period: data.rolling(period).mean()),
        indicators_config=[dict(function="SMA", price_cols=["close"], params=dict(periods=[2]))],
    )
    asyncio.run(Backtester._compute_indicators(state))
    assert data.parameters[("AAPL", "SMA_2_adj_close")].iloc[1] == 9
    with pytest.warns(DeprecationWarning):
        assert InstrumentData.get_feature(data, "SMA_2_close").iloc[1, 0] == 9


def test_price_fallback_is_recorded():
    from backtester import Backtester
    from tests.test_weight_order_execution import _Data

    bt = Backtester(
        execution_mode="orders", backtest_period={"start": "2026-01-05", "end": "2026-01-09"}
    )
    bt.instruments_data = _Data({"adj_close": pd.DataFrame({"AAPL": [1.0]})})
    with pytest.warns(RuntimeWarning, match="adj_close"):
        bt._instrument_price_frame("close", fallback="adj_close")
    assert "adj_close" in str(bt._build_run_metadata()["risk_diagnostics"]["price_basis"])
    bt.price_basis = "raw"
    with pytest.raises(ValueError, match="raw"):
        bt._instrument_price_frame("close", fallback="adj_close")


def test_research_requires_same_price_basis():
    import asyncio

    from tests.unit.test_research_report import account

    first = account()
    other = account()
    other._model.price_basis = "split_adjusted"
    with pytest.raises(ValueError, match="basis"):
        asyncio.run(first.research(config={"variants": {"changed": other}}))
    meta = asyncio.run(first.research()).data["metadata"]
    assert meta["price_basis"] == "total_return"


def test_raw_orders_require_raw_prices():
    from backtester import Backtester
    from backtester.portfolio.corporate_actions import EquityEvents

    with pytest.raises(ValueError, match="raw"):
        Backtester(
            execution_mode="orders", price_basis="total_return", equity_events=EquityEvents("raw")
        )


@pytest.mark.parametrize(
    "mode,route", [("orders", "fast"), ("weights", "orders"), ("weights", "fast")]
)
@pytest.mark.parametrize("profile", ["zero", None])
def test_launcher_unified_costs(mode, route, profile):
    from backtester import Backtester

    bt = Backtester(
        execution_mode=mode,
        weight_execution=route,
        backtest_period={"start": "2026-01-05", "end": "2026-01-09"},
        **({"cost_profile": profile} if profile else {}),
    )
    bp = 0 if profile else 1
    if mode == "orders" or route == "orders":
        assert bt.fill_engine.commission.compute(100, 100, 10000) == bp
        assert bt.pre_trade_risk.max_margin_utilization == 1
        assert bt.pre_trade_risk.reserve_pending_orders
    else:
        assert bt.weight_cost_model.total_bps == bp
    meta = bt._build_run_metadata()
    assert meta["cost_profile"] == (profile or "fixed_bps")
    assert meta["cash_buffer"] == (None if mode == "orders" else 0.05)
    assert meta["gross_scaler"] == (None if mode == "orders" else 0.95)


def test_launcher_free_costs_require_explicit_setting():
    from backtester import Backtester
    from backtester.execution.commission import ZeroCommission
    from backtester.portfolio.weight_cost import FixedBpsWeightCostModel

    period = dict(start="2026-01-05", end="2026-01-09")
    with pytest.raises(ValueError, match="cost_profile"):
        Backtester(
            backtest_period=period, execution_mode="orders", commission_scheme=ZeroCommission()
        )
    with pytest.raises(ValueError, match="cost_profile"):
        Backtester(backtest_period=period, weight_cost_model=FixedBpsWeightCostModel(total_bps=0))
    with pytest.raises(ValueError, match="cost_profile"):
        Backtester(
            backtest_period=period,
            cost_profile="zero",
            weight_cost_model=FixedBpsWeightCostModel(total_bps=3),
        )


def test_launcher_default_margin():
    from backtester import Backtester
    from backtester.risk.pre_trade import PreTradeRisk

    risk = PreTradeRisk(max_gross_leverage=1.5)
    options = dict(
        execution_mode="orders",
        backtest_period={"start": "2026-01-05", "end": "2026-01-09"},
        pre_trade_risk=risk,
    )
    bt = Backtester(**options)
    assert bt.pre_trade_risk.max_margin_utilization == 1
    assert bt.pre_trade_risk.reserve_pending_orders
    assert risk.max_margin_utilization is None
    bt = Backtester(**options, allow_unlimited_margin=True)
    assert bt.pre_trade_risk.max_margin_utilization is None


@pytest.mark.parametrize("allocation", [-0.1, 1.1])
def test_fast_requires_leverage_opt_in(allocation, tmp_path):
    import asyncio

    from tests.test_cash_yield import CashStrategy

    class Levered(CashStrategy):
        def _compute_weights(self):
            return self.signals + allocation

    dates = pd.bdate_range("2026-01-05", periods=5, tz="UTC")
    bars = pd.DataFrame(
        dict(
            date=dates,
            symbol="AAPL",
            open=10,
            close=10,
            high=10,
            low=10,
            adj_close=10,
            volume=10000,
        )
    )
    options = dict(
        local_data=bars,
        instruments=["AAPL"],
        backtest_period=dict(start="2026-01-05", end="2026-01-09"),
        reports_directory=str(tmp_path),
        cash_buffer=0,
        skip_analysis=True,
        show_text_reports=False,
    )
    with pytest.raises(ValueError, match="allow_leverage"):
        asyncio.run(Levered(**options).run_strategy())
    bt = Levered(**options, allow_leverage=True)
    with pytest.warns(RuntimeWarning, match="financing"):
        asyncio.run(bt.run_strategy())
    assert bt._build_run_metadata()["risk_diagnostics"]["allow_leverage"]


def test_fast_raw_basis_cannot_ignore_actions():
    from backtester import Backtester

    with pytest.raises(ValueError, match="raw"):
        Backtester(backtest_period=dict(start="2026-01-05", end="2026-01-09"), price_basis="raw")


def test_fractional_split_liquidation_reports_residual():
    from decimal import Decimal as D

    from backtester.portfolio.financing import Financing
    from tests.unit.test_corporate_actions import Action, EquityEvents, dates, replay

    event = Action("AAPL", dates[2], dates[1], "split", D("0.5"))
    _, r = replay(
        EquityEvents("raw", (event,)), {0: 15}, [10, 10, 10, 10, 10], Financing(D(0), {}, D("0.4"))
    )
    assert r.positions.AAPL.iloc[-1] == 0.5
    assert D(r.funding_profile["unliquidated"]["AAPL"]) == D("0.5")
    assert r.nav.iloc[-1] == 25


def test_split_partial_maintenance_scales_only_pending_units():
    from decimal import Decimal as D

    from backtester.execution.fill_engine import FillEngine
    from backtester.execution.order_types import Order, OrderSide

    engine = FillEngine()
    order = Order("AAPL", OrderSide.SELL, 10, tag="maintenance")
    engine.submit(order)
    order.filled_qty = 4
    engine.apply_split("AAPL", D("2"), liquidating=True)
    assert order.remaining_qty == 12
    assert order.filled_qty == 4


@pytest.mark.parametrize("change", ["close", "cash_buffer", "events"])
def test_mismatched_execution_inputs(change):
    import asyncio

    from backtester.portfolio.corporate_actions import EquityEvents
    from tests.unit.test_research_report import account

    first = account()
    other = account(mode="orders")
    other._model.fill_engine.fill_at = "open"
    if change == "close":
        other._model.instruments_data.prices[("SPY", "close")] *= 2
    elif change == "cash_buffer":
        other._account.cash_buffer = 0.25
    else:
        other._model.equity_events = EquityEvents("raw")
    with pytest.raises(ValueError, match="next-open"):
        asyncio.run(first.research(config={"next_open": other, "permutations": 10}))


def test_futures_daily_margin_handles_add_and_reverse():
    from backtester.execution.contract_spec import ContractSpec
    from backtester.execution.order_types import Fill, OrderSide
    from backtester.portfolio.accounting.ledger import PortfolioLedger

    spec = ContractSpec.future("ES", multiplier=50, margin=15000)
    ledger = PortfolioLedger(
        initial_cash=100000, instruments=["ES"], contract_spec_resolver=lambda s: spec
    )
    dates = pd.bdate_range("2026-01-05", periods=3, tz="UTC")
    for date, quantity, fill_price, close in zip(
        dates, [1, 1, -3], [5000, 5004, 5005], [5002, 5003, 4999], strict=True
    ):
        ledger.apply_fill(
            Fill(
                order_id=str(date),
                instrument="ES",
                side=OrderSide.BUY if quantity > 0 else OrderSide.SELL,
                quantity=abs(quantity),
                fill_price=fill_price,
                timestamp=date,
                commission=1,
            )
        )
        if date == dates[0]:
            assert ledger.cash == 99999
        marks = {"ES": close}
        nav, values = ledger.mark_to_market(marks)
        assert ledger.mark_to_market(marks)[0] == nav
        ledger.record(date=date, nav=nav, position_values=values, prices=marks)
    result = ledger.result()
    assert result.cash.tolist() == [100099, 100098, 100597]
    assert result.nav.tolist() == result.cash.tolist()
    assert result.position_values.ES.tolist() == [0, 0, 0]
    assert result.margin_used.tolist() == [15000, 30000, 15000]
    assert result.exposure_values.ES.iloc[-1] == -4999 * 50


def test_futures_weight_margin_is_not_an_equity_purchase():
    from backtester.execution.contract_spec import ContractSpec
    from tests.test_weight_order_execution import _run

    dates = pd.bdate_range("2026-01-05", periods=4)
    bars = pd.DataFrame({"ES": [5000.0] * 4}, index=dates)
    account = _run(
        close=bars,
        weights=bars / 10000,
        initial_capital=1000000,
        contract_specs={"ES": ContractSpec.future("ES", multiplier=50, margin=15000)},
        cost_profile="zero",
    )
    assert account.portfolio_data.cash.iloc[-1] == 1000000
    assert account.portfolio_data.position_values.ES.iloc[-1] == 0
    assert account.portfolio_data.exposure_values.ES.iloc[-1] == 500000


def test_depleted_fast_account_stops_at_loss():
    from backtester.execution.contract_spec import get_contract_spec
    from backtester.portfolio.accounting.ledger import build_weight_ledger
    from backtester.portfolio.weight_cost import FixedBpsWeightCostModel

    dates = pd.bdate_range("2026-01-05", periods=4)
    closes = pd.DataFrame({"AAPL": [10, 10, 4, 50]}, index=dates)
    weights = pd.DataFrame({"AAPL": [0, 2, 2, 2]}, index=dates)
    result, costs, deltas = build_weight_ledger(
        actual_weights=weights,
        prices=closes,
        portfolio_returns=pd.Series([0, 0, -1.2, 23], index=dates),
        initial_capital=100,
        rebalance_flags=pd.Series(True, index=dates),
        cost_model=FixedBpsWeightCostModel(total_bps=0),
        contract_spec_resolver=get_contract_spec,
    )
    np.testing.assert_allclose(result.nav, [100, 100, -20])
    assert result.positions.AAPL.tolist() == [0, 20, 20]
    assert result.cash.iloc[-1] == pytest.approx(-100)
    assert costs.total_cost.index.equals(dates[:3])
    assert deltas.AAPL.tolist() == [0, 20, 0]


def test_depleted_orders_do_not_resume_after_recovery():
    from tests.unit.test_corporate_actions import EquityEvents, replay

    sim, result = replay(EquityEvents("raw"), {0: 20, 2: 2}, [10, 10, 4, 50, 50])
    assert result.nav.tolist() == [100, 100, -20]
    assert result.positions.AAPL.tolist() == [0, 20, 20]
    assert len(sim.fill_engine.order_history) == 1


@pytest.mark.parametrize("bad", [np.nan, float("inf"), -0.1, True])
def test_bad_stale_limit(bad):
    from backtester import Backtester

    with pytest.raises(ValueError, match="max_stale_exposure"):
        Backtester(max_stale_exposure=bad)


@pytest.mark.parametrize("sign", [1, -1])
def test_stale_mark_exposure_mixed_calendars(sign):
    from tests.test_weight_order_execution import _run

    dates = pd.bdate_range("2026-01-05", periods=5)
    close = pd.DataFrame(
        {
            "AAPL": [10, 10, np.nan, np.nan, 10],
            "MSFT": [10, 10, np.nan, 10, 10],
            "SPY": [10, 10, np.nan, 10, 10],
        },
        index=dates,
    )
    weights = pd.DataFrame(
        {"AAPL": [sign * 0.2] * 5, "MSFT": [0.3] * 5, "SPY": [0.0] * 5}, index=dates
    )
    cal = {"AAPL": dates, "MSFT": dates.delete(2), "SPY": dates}
    for limit, blocked in [(0, True), (0.2, False)]:
        bt = _run(
            close=close,
            weights=weights,
            initial_capital=100,
            expected_sessions=cal,
            max_stale_exposure=limit,
        )
        marks = bt.portfolio_data.stale_mark_exposure
        assert marks["blocked"] is blocked
        assert marks["peak"] == pytest.approx(0.2)
        assert [x["instrument"] for x in marks["marks"]] == ["AAPL", "MSFT", "AAPL"]
        assert [x["age"] for x in marks["marks"]] == [1, 1, 2]
        assert marks["marks"][1]["reason"] == "scheduled closure"
        assert marks["marks"][0]["date"] == dates[2].isoformat()
        assert bt._build_run_metadata()["max_stale_exposure"] == limit
        assert len(bt.portfolio_data.net_asset_value) == 5


def test_held_gap_unknown_calendar_and_delisting():
    from tests.unit.test_corporate_actions import Action, D, EquityEvents, dates, replay

    event = Action("AAPL", dates[3], dates[2], "delist", D(4))
    _, result = replay(EquityEvents("raw", (event,)), {0: 2}, [10, 10, np.nan, np.nan, np.nan])
    assert result.nav.tolist() == [100, 100, 100, 88, 88]
    marks = result.stale_mark_exposure
    assert marks["blocked"] and marks["status"] == "unknown"
    assert len(marks["marks"]) == 1 and marks["marks"][0]["age"] == 1
    assert marks["marks"][0]["exposure"] == 0.2


def test_missing_execution_price_separate_from_valuation():
    from tests.test_weight_order_execution import _run

    dates = pd.bdate_range("2026-01-05", periods=4)
    bars = pd.DataFrame({"AAPL": [10, np.nan, 10, 10]}, index=dates)
    model = _run(close=bars, weights=bars.fillna(10) / 50, initial_capital=100)
    assert not model.portfolio_data.stale_mark_exposure["blocked"]
    assert model.portfolio_data.stale_mark_exposure["marks"] == []
    assert model.portfolio_data.missing_execution_prices[0]["instrument"] == "AAPL"


def test_valuation_research_blocks_headline_only():
    import asyncio

    from tests.unit.test_research_report import account

    result = account()
    date = result._account.net_asset_value.index[-3]
    result._account.stale_mark_exposure = {
        "marks": [
            dict(
                date=date.isoformat(),
                instrument="GLD",
                age=1,
                reason="missing close",
                exposure=0.25,
            )
        ]
    }
    report = asyncio.run(result.research(config={"thresholds": {"sharpe": -100}})).data
    assert report["performance"] is None
    assert report["diagnostics"]["performance"]["sharpe"] is not None
    assert report["diagnostics"]["status"] == "unverified"
    assert report["validation_checks"]["sharpe"]["passed"] is None
    assert report["metadata"]["max_stale_exposure"] == 0
    assert report["stale_mark_exposure"]["peak"] == 0.25
    pre = asyncio.run(result.research(config={"holdout_start": str(date)})).data
    assert pre["performance"] is not None
    assert not pre["stale_mark_exposure"]["marks"]
    assert result.reveal_holdout().data["performance"] is None


def test_stale_ledger_total_and_insolvency():
    from backtester.portfolio.accounting.ledger import valuation_summary

    dates = pd.bdate_range("2026-01-05", periods=3)
    marks = [
        dict(instrument=s, reason="missing close", date=dates[0].isoformat(), exposure=w)
        for s, w in [("AAPL", 0.2), ("MSFT", 0.3)]
    ]
    check = valuation_summary(marks, 0.49, pd.Series([100, 100, 100], index=dates))
    assert check["blocked"] and check["peak"] == 0.5
    check = valuation_summary([], 0, pd.Series([100, 100, -5], index=dates))
    assert check["blocked"] and check["reason"] == "insolvency" and check["peak"] is None


def test_valuation_survives_slicing_and_replacements():
    from tests.unit.test_research_report import account

    book = account()._account
    nav = book.net_asset_value
    gap = nav.index[95]
    book.stale_mark_exposure = dict(
        blocked=True,
        max_stale_exposure=0.1,
        marks=[
            dict(
                date=gap.isoformat(), instrument="GLD", age=1, reason="missing close", exposure=0.25
            )
        ],
    )
    assert book.with_weights(book.weights).stale_mark_exposure["blocked"]
    assert book.with_positions(book.positions).stale_mark_exposure["blocked"]
    assert book.with_net_asset_value(nav).stale_mark_exposure["blocked"]
    assert book.slice_data(slice(nav.index[1], nav.index[150])).stale_mark_exposure["blocked"]
    assert not book.slice_data(slice(nav.index[1], nav.index[65])).stale_mark_exposure["blocked"]


def test_fast_calendar_cash_period_and_adjusted_units():
    from tests.unit.test_research_report import account

    bt = account()._model
    metadata = bt._build_run_metadata()
    exposed = bt.portfolio_data.positions.ne(0).any(axis=1)
    assert metadata["initial_cash_sessions"] == int(np.argmax(exposed))
    assert metadata["units"] == "adjusted"
    assert bt.portfolio_data.positions.attrs["units"] == "adjusted"
    assert metadata["initial_cash_sessions"] > 0


def test_valuation_rejects_incomplete_calendar_range():
    from tests.test_weight_order_execution import _run

    dates = pd.bdate_range("2026-01-05", periods=5)
    bars = pd.DataFrame({"AAPL": [10, 10, 10, np.nan, 10]}, index=dates)
    book = _run(
        close=bars, weights=bars.fillna(10) / 50, expected_sessions={"AAPL": dates[:3]}
    ).portfolio_data
    assert book.stale_mark_exposure["status"] == "unknown"
    assert book.stale_mark_exposure["blocked"]


def test_valuation_whole_session_absent():
    from tests.test_weight_order_execution import _run

    dates = pd.bdate_range("2026-01-05", periods=5)
    bars = pd.DataFrame({"AAPL": [10] * 4}, index=dates.delete(2))
    bt = _run(close=bars, weights=bars / 50, initial_capital=100, expected_sessions={"AAPL": dates})
    marks = bt.portfolio_data.stale_mark_exposure
    assert marks["blocked"] and marks["peak"] == pytest.approx(0.2)
    assert marks["marks"][0]["date"] == dates[2].isoformat()
    assert len(bt.portfolio_data.net_asset_value) == 4


def test_valuation_utc_and_console(capsys):
    import asyncio

    from tests.unit.test_research_report import account

    result = account()
    date = result._account.net_asset_value.index[-3].tz_localize(None)
    mark = dict(
        date=date.isoformat(), instrument="GLD", age=1, reason="missing close", exposure=0.25
    )
    result._account.stale_mark_exposure = dict(blocked=True, reason="missing close", marks=[mark])
    result._account.missing_execution_prices = (dict(date=date.isoformat(), instrument="SPY"),)
    report = asyncio.run(result.research()).data
    assert report["performance"] is None
    assert len(report["missing_execution_prices"]) == 1
    capsys.readouterr()
    result._model.print_summary()
    output = capsys.readouterr().out
    assert "unverified" in output.lower() and "Total Return" not in output


def test_valuation_blocks_fold_slice():
    from backtester.walkforward.runner import FoldRunner
    from tests.test_walkforward_statistics import _audit_fold

    dates = pd.bdate_range("2020-01-01", "2020-10-01")
    pdata = SimpleNamespace(
        net_asset_value=pd.Series(np.arange(len(dates)) + 100, index=dates),
        stale_mark_exposure=dict(blocked=True),
    )
    assert FoldRunner(_audit_fold(), pdata).run().fold_status == "failed"


@pytest.mark.parametrize("reserve", [False, True])
def test_insolvent_research_retains_loss(reserve):
    import asyncio

    from tests.unit.test_research_report import account

    result = account()
    nav = result._account.net_asset_value
    nav.iloc[-1] = -20
    if reserve:
        before = asyncio.run(result.research(config={"holdout_start": str(nav.index[-4])})).data
        assert before["performance"]
        report = result.reveal_holdout().data
    else:
        report = asyncio.run(result.research()).data
    assert report["performance"] is None
    assert report["diagnostics"]["liquidation"]["nav"] == -20
    assert report["stale_mark_exposure"]["status"] == "insolvent"


@pytest.mark.parametrize("route", ["fast", "orders"])
def test_missing_execution_price_blocks_target_only(route):
    from tests.test_weight_order_execution import _Data, _Portfolio, _run, _WeightsStrategy

    dates = pd.bdate_range("2026-01-05", periods=5)
    close = pd.DataFrame({"AAPL": [10, 10, np.nan, 10, 10]}, index=dates)
    w = pd.DataFrame({"AAPL": [0, 0, 0.3, 0.3, 0.3]}, index=dates)
    if route == "fast":
        w = w.shift(-1, fill_value=0.3)
        bt = _WeightsStrategy(
            api_key="test",
            instruments=["AAPL"],
            backtest_period=dict(start="2026-01-05", end="2026-01-09"),
        )
        bt.instruments_data = _Data(
            {"adj_close": close, ("strategies", "cloud_strategy", "weights"): w}
        )
        bt.portfolio_data = _Portfolio(cash_buffer=0)
        bt._compute_strategy_performance()
    else:
        bt = _run(close=close, weights=w)
    assert not bt.portfolio_data.stale_mark_exposure["marks"]
    gaps = bt.portfolio_data.missing_execution_prices
    assert len(gaps) == 1 and gaps[0]["instrument"] == "AAPL"
    assert pd.Timestamp(gaps[0]["date"]) == dates[2]


def test_audit_anchor_and_canonical_config(tmp_path):
    from backtester.research.audit import fingerprint, verify
    from backtester.research.experiments import record_experiment

    path = tmp_path / "experiments.jsonl"
    cfg = {"lookback": 42}
    head = record_experiment(
        path,
        run_id="audit",
        strategy="W05",
        family="weights",
        configuration=cfg,
        inputs={"prices": fingerprint(1)},
        source_sha256=fingerprint(2),
        outcome="rejected",
        artifacts={},
        trials={},
    )
    assert verify(path).status == "unanchored"
    rows = verify(path, checkpoint=head)
    assert rows.status == "anchored" and rows[0]["data"]["configuration"] == cfg


def test_manifest_reproduction_and_input_drift(monkeypatch):
    from backtester.research.audit import fingerprint
    from tests.unit.test_research_report import account

    monkeypatch.setenv("QJ_RF_RATE_ANNUAL", "0.017")
    a = account()
    b = account()
    m = a._model._build_run_metadata()["manifest"]
    assert m == b._model._build_run_metadata()["manifest"]
    pd.testing.assert_series_equal(a._account.net_asset_value, b._account.net_asset_value)
    assert (
        m["dataset_sha256"]
        != account(scale=2)._model._build_run_metadata()["manifest"]["dataset_sha256"]
    )
    assert len(m["source_sha256"]) == len(m["universe_sha256"]) == 64
    assert m["configuration_sha256"] == fingerprint(m["configuration"])
    cfg = m["configuration"]
    assert cfg["risk_free_rate_source"] == "env" and cfg["risk_free_rate"] == 0.017
    assert cfg["cash_buffer"] == 0.05 and cfg["max_stale_exposure"] == 0
    assert cfg["price_basis"] == "total_return"
    assert cfg["bps"] == 1 and cfg["weight_execution"] == "fast"
    assert "pandas" in m["dependencies"]


def test_sample_override_manifest(monkeypatch):
    import asyncio

    from backtester import Backtester

    monkeypatch.setenv("QJ_SAMPLE_DATA", "1")
    bt = Backtester(
        instruments=["AAPL"],
        source="yfinance",
        backtest_period=dict(start="2025-01-02", end="2025-06-02"),
    )
    asyncio.run(bt._fetch_market_data())
    assert bt._source == "sample"
    assert bt._build_run_metadata()["manifest"]["configuration"]["QJ_SAMPLE_DATA"]


def test_manifest_parameters_and_secrets():
    import asyncio
    import json

    from backtester import Backtester
    from backtester.research.audit import fingerprint

    opts = dict(
        source="sample",
        instruments=["AAPL"],
        backtest_period=dict(start="2025-01-02", end="2025-06-02"),
        strategy_parameters={"lookback": 50},
        risk_free_rate=0.0123,
        seed=7,
        max_stale_exposure=0.1,
    )
    model = Backtester(**opts)
    asyncio.run(model._fetch_market_data())
    asyncio.run(model._process_market_data())
    m = model._build_run_metadata()["manifest"]
    assert m["configuration"]["seed"] == 7
    assert m["configuration"]["max_stale_exposure"] == 0.1
    assert m["configuration"]["strategy_parameters"] == opts["strategy_parameters"]
    assert m["configuration"]["risk_free_rate_source"] == "parameter"
    before = m["dataset_sha256"]
    assert before and len(before) == 64
    assert "api_key" not in json.dumps(m)
    with pytest.raises(ValueError, match="credential"):
        Backtester(**{**opts, "strategy_parameters": {"nested": {"api_key": "not-a-key"}}})
    assert m["configuration_sha256"] == fingerprint(m["configuration"])


def test_local_universe_never_certifies_membership():
    from backtester.local_data import prepare_local_data

    dates = pd.bdate_range("2026-01-05", periods=3, tz="UTC")
    frame = pd.DataFrame(
        dict(
            date=dates, symbol="AAPL", open=10, close=10, high=10, low=10, adj_close=10, volume=100
        )
    )
    with pytest.warns(RuntimeWarning, match="membership"):
        panel = prepare_local_data(frame)
    assert not panel["parameters"]["AAPL", "eligibility"].any()
    assert panel["summary"]["membership"] == "unverified_fixed_universe"


def test_local_universe_cross_section_explicit():
    from backtester import Backtester

    options = dict(
        strategy_type="Cross-sectional", backtest_period=dict(start="2025-01-02", end="2025-06-02")
    )
    with pytest.raises(ValueError, match="membership"):
        Backtester(**options)
    model = Backtester(**options, membership="unverified_fixed_universe")
    assert model._build_run_metadata()["membership"] == "unverified_fixed_universe"


def test_dated_universe_and_terminal_proceeds(tmp_path):
    import asyncio
    from decimal import Decimal

    from backtester import Backtester
    from backtester.portfolio.corporate_actions import Action

    dates = pd.bdate_range("2026-01-05", periods=6, tz="UTC")

    def data(sym, t):
        return pd.DataFrame(
            dict(date=t, symbol=sym, open=10, close=10, high=10, low=10, adj_close=10, volume=10000)
        )

    bars = pd.concat([data("AAPL", dates[:4]), data("MSFT", dates[1:]), data("SPY", dates)])
    membership = pd.DataFrame(
        dict(
            asset_id=["AAPL", "MSFT", "SPY"],
            effective_from=[dates[0], dates[1], dates[0]],
            effective_to=[dates[4], None, None],
            knowledge_from=[dates[0] - pd.Timedelta(days=1)] * 3,
            knowledge_to=[None] * 3,
        )
    )

    class Portfolio(Backtester):
        def _compute_orders(self, date, bars, current_positions, nav):
            if date == dates[0]:
                self.order_market("AAPL", 2)

    model = Portfolio(
        membership=membership,
        terminal_proceeds=(Action("AAPL", dates[4], dates[3], "delist", Decimal("4")),),
        execution_mode="orders",
        price_basis="raw",
        cost_profile="zero",
        local_data=bars,
        instruments=["AAPL", "MSFT", "SPY"],
        initial_capital=100,
        skip_analysis=True,
        backtest_period=dict(start="2026-01-05", end="2026-01-12"),
        reports_directory=str(tmp_path),
    )
    result = asyncio.run(model.run_strategy())
    assert result._account.net_asset_value.tolist() == [100, 100, 100, 100, 88, 88]
    assert not result._account.stale_mark_exposure["blocked"]
    assert model.data.get_feature("eligibility").AAPL.tolist() == [
        True,
        True,
        True,
        True,
        False,
        False,
    ]
    assert not model.data.get_feature("eligibility").MSFT.iloc[0]
    assert model._build_run_metadata()["membership"] == "dated"
    assert asyncio.run(result.research()).data["metadata"]["membership"] == "dated"


def test_manifest_contract_inputs_and_risk_chain_evidence():
    import asyncio

    from backtester import Backtester
    from backtester.risk.base import RiskModelChain
    from backtester.risk.position_limit import PositionLimitModel

    bt = Backtester(
        source="sample",
        instruments=["AAPL"],
        backtest_period=dict(start="2025-01-02", end="2025-06-02"),
    )
    asyncio.run(bt._fetch_market_data())
    bt._risk_model = RiskModelChain([PositionLimitModel(max_weight=0.25)])
    first = bt._build_run_metadata()["manifest"]
    bt._api_response["instrument_specs"] = {"AAPL": {"quantity_step": "10"}}
    bt._risk_model = RiskModelChain([PositionLimitModel(max_weight=0.35)])
    second = bt._build_run_metadata()["manifest"]
    assert first["dataset_sha256"] != second["dataset_sha256"]
    assert first["configuration_sha256"] != second["configuration_sha256"]


def test_immutable_research_manifest():
    import asyncio

    from tests.unit.test_research_report import account

    result = account()
    original = result._model._build_run_metadata()["manifest"]
    result._model.seed = 101
    report = asyncio.run(result.research())
    assert report.data["metadata"]["manifest"] == original
    report.data["metadata"]["manifest"]["configuration"]["seed"] = 102
    assert asyncio.run(result.research()).data["metadata"]["manifest"] == original


def test_local_ragged_outside_selection_errors():
    from backtester.local_data import prepare_local_data

    dates = pd.bdate_range("2026-01-05", periods=3, tz="UTC")
    frame = pd.DataFrame(
        dict(
            date=dates,
            symbol=["AAPL", "AAPL", "MSFT"],
            open=10,
            close=10,
            high=10,
            low=10,
            adj_close=10,
            volume=100,
        )
    )
    members = pd.DataFrame(
        dict(
            asset_id=["AAPL", "MSFT"],
            effective_from=[dates[0], dates[2]],
            effective_to=[None, None],
            knowledge_from=[dates[0] - pd.Timedelta(days=1)] * 2,
            knowledge_to=[None, None],
        )
    )
    with pytest.raises(ValueError, match="MSFT"):
        prepare_local_data(frame, end="2026-01-06", membership=members)


def test_sample_override_clears_on_retry(monkeypatch):
    import asyncio

    from backtester import Backtester

    bt = Backtester(
        instruments=["AAPL"],
        source="yfinance",
        backtest_period=dict(start="2025-01-02", end="2025-06-02"),
    )
    monkeypatch.setenv("QJ_SAMPLE_DATA", "1")
    asyncio.run(bt._fetch_market_data())
    monkeypatch.delenv("QJ_SAMPLE_DATA")

    async def probe():
        raise RuntimeError("called gateway")

    monkeypatch.setattr(bt, "_get_sdk_client", probe)
    with pytest.raises(RuntimeError, match="called gateway"):
        asyncio.run(bt._fetch_market_data())
    assert bt._source == "yfinance" and not bt._sample_override
    assert not bt._api_response


def test_observation_manifest_inputs():
    from backtester import Backtester

    model = Backtester(
        instruments=["AAPL"],
        source="sample",
        backtest_period=dict(start="2025-01-02", end="2025-06-02"),
    )

    def digest(value, days):
        model._observation_data = SimpleNamespace(metadata={"sha256": value})
        model._max_data_age_days = days
        return model._build_run_metadata()["manifest"]["configuration_sha256"]

    assert len({digest("A", 5), digest("B", 5), digest("A", 6)}) == 3


def test_direct_journal_guard(tmp_path):
    from backtester.research.audit import append_record

    with pytest.raises(ValueError, match="credential"):
        append_record(tmp_path / "ledger.jsonl", "one", dict(configuration={"password": "fixture"}))
    assert not (tmp_path / "ledger.jsonl").exists()


def test_standalone_delisting_gap():
    from decimal import Decimal

    from backtester.local_data import prepare_local_data
    from backtester.portfolio.corporate_actions import Action

    dates = pd.bdate_range("2026-01-05", periods=3, tz="UTC")
    frame = pd.DataFrame(
        dict(
            date=[dates[0], *dates],
            symbol=["AAPL", "MSFT", "MSFT", "MSFT"],
            open=10,
            close=10,
            high=10,
            low=10,
            adj_close=10,
            volume=100,
        )
    )
    event = Action("AAPL", dates[1], dates[0], "delist", Decimal("5"))
    with pytest.warns(RuntimeWarning, match="membership"):
        panel = prepare_local_data(frame, price_basis="raw", terminal_proceeds=(event,))
    assert panel["prices"]["AAPL"]["close"].isna().sum() == 2
    with pytest.raises(ValueError, match="missing bars"):
        prepare_local_data(
            frame,
            price_basis="raw",
            terminal_proceeds=(Action("AAPL", dates[2], dates[0], "delist", Decimal("5")),),
        )


def _refit_case(tmp_path, switch=True, step=1):
    from backtester import Backtester
    from backtester.portfolio.rebalance import RebalancePolicy
    from backtester.walkforward.config import WalkForwardConfig
    from backtester.walkforward.engine import WalkForwardEngine

    dates = pd.bdate_range("2025-01-01", "2025-03-31", tz="UTC")
    prices = pd.concat(
        [
            pd.DataFrame(
                dict(
                    date=dates,
                    symbol=sym,
                    open=100.0,
                    high=100.0,
                    low=100.0,
                    close=100.0,
                    adj_close=100.0,
                    volume=100000,
                )
            )
            for sym in ["AAPL", "MSFT"]
        ]
    )

    class Fixed(Backtester):
        def _compute_signals(self):
            return self.instruments_data.get_feature("adj_close") * 0 + 1

        def _compute_weights(self):
            w = self.instruments_data.get_feature("adj_close") * 0
            w[self.chosen] = 0.5
            return w

    def factory(fold, train_start, oos_end, **kwargs):
        model = Fixed(
            source="local",
            local_data=prices,
            initial_capital=100000,
            instruments=["AAPL", "MSFT"],
            cash_buffer=0,
            backtest_period=dict(start=train_start, end=oos_end),
            rebalance_policy=RebalancePolicy(frequency="D"),
            execution_mode="weights",
            skip_analysis=True,
            save_text_reports=False,
            save_portfolio_plots=False,
            show_text_reports=False,
            show_portfolio_plots=False,
        )
        model._reports_directory = str(tmp_path)
        model.chosen = "MSFT" if switch and fold.fold_id else "AAPL"
        return model

    engine = WalkForwardEngine(
        WalkForwardConfig(
            train_months=1,
            test_months=1,
            step_months=step,
            min_train_months=1,
            purge_days=0,
            verbose=False,
        ),
        backtester_factory=factory,
    )
    return engine, SimpleNamespace(net_asset_value=pd.Series(100.0, index=dates))


def test_continuous_account_transition_and_exit(tmp_path):
    import asyncio

    engine, pdata = _refit_case(tmp_path)
    result = engine.run(pdata)
    assert all(f.fold_status == "ok" for f in result.folds), [
        f.sanity_warnings for f in result.folds
    ]
    assert result.n_folds == 2
    assert result.oos_aggregation == "continuous_account"
    assert result.continuous_account["costs"] == pytest.approx(20, abs=0.01)
    assert result.continuous_account["cash"] == pytest.approx(99980, abs=0.01)
    assert result.oos_nav.iloc[-1] == pytest.approx(0.9998, abs=1e-7)
    assert result.oos_returns.iloc[-1] < 0 and result.oos_returns.iloc[0] < 0
    assert result.oos_returns.loc["2025-03-03"] < 0
    assert np.isfinite(result.oos_sharpe)
    other, pdata = _refit_case(tmp_path, False)
    stable = asyncio.run(other.run_async(pdata))
    assert stable.to_dict()["continuous_account"]["costs"] == pytest.approx(10, abs=0.01)
    assert stable.oos_nav.iloc[-1] > result.oos_nav.iloc[-1]


def test_continuous_account_required_even_for_one_refit():
    from backtester.walkforward.config import WalkForwardConfig
    from backtester.walkforward.engine import WalkForwardEngine
    from backtester.walkforward.folds.base import Fold
    from backtester.walkforward.runner import FoldRunner

    dates = pd.bdate_range("2020-01-01", periods=100)
    nav = pd.Series(100 + np.sin(np.arange(100)), index=dates)
    fold = Fold(0, "rolling", dates[0], dates[49], dates[50], dates[-1], dates[49], None, None)
    fr = FoldRunner(fold, SimpleNamespace(net_asset_value=nav)).run()
    for factory in (None, lambda: None):
        result = WalkForwardEngine(WalkForwardConfig(), backtester_factory=factory)._aggregate([fr])
        assert np.isnan(result.oos_sharpe)
        assert result.sharpe_ci_5pct is None and result.deflated_sharpe is None
        assert result.continuous_account is None


@pytest.mark.parametrize(
    "kw",
    [
        {"max_drawdown_trigger": 0.1},
        {"max_drawdown_trigger": 0},
        {"max_drawdown_trigger": -1.1},
        {"drift_threshold": -0.1},
        {"tracking_error_threshold": np.nan},
        {"partial_rebalance": True},
        {"frequency": "bad"},
        {"frequency": "0D"},
        {"frequency": "-2D"},
        {"weekday": 7},
    ],
)
def test_policy_fails_at_construction(kw):
    from backtester.portfolio.rebalance import RebalancePolicy

    with pytest.raises(ValueError):
        RebalancePolicy(**kw)


@pytest.mark.parametrize("n", [0, -1, True, 0.5])
def test_step_months_fails(n):
    from backtester.walkforward.config import WalkForwardConfig

    with pytest.raises(ValueError, match="step_months"):
        WalkForwardConfig(step_months=n)


def test_capped_cartesian_grid(monkeypatch):
    from backtester.walkforward.optimization import grid

    model = grid.GridSearchOptimizer(
        {"a": list(range(25)), "b": list(range(10))}, max_combinations=10, seed=8
    )

    def unsafe(*args):
        raise AssertionError("built the discarded grid")

    monkeypatch.setattr(grid.itertools, "product", unsafe)
    import random

    assert model._build_combos()[1] == random.Random(8).sample(
        [(i, j) for i in range(25) for j in range(10)], 10
    )
    larger = grid.GridSearchOptimizer(
        {str(i): list(range(100)) for i in range(14)}, max_combinations=5, seed=8
    )
    assert len(set(larger._build_combos()[1])) == 5
    with pytest.raises(ValueError):
        grid.GridSearchOptimizer({"x": [1, 2]}, max_combinations=0)


def test_checkpoint_resume_validates_account_and_payload(tmp_path, monkeypatch):
    import json

    from backtester.walkforward.runner import FoldRunner

    engine, pdata = _refit_case(tmp_path)
    engine._checkpoint_dir = str(tmp_path)
    original = engine.run(pdata)

    def no_run(*args):
        raise AssertionError("completed folds must not run again")

    monkeypatch.setattr(FoldRunner, "run", no_run)
    restored = engine.run(pdata, resume=True)
    pd.testing.assert_series_equal(restored.oos_returns, original.oos_returns)
    assert restored.to_dict() == original.to_dict()
    changed = pdata.net_asset_value.copy()
    changed.iloc[15] += 1
    with pytest.raises(ValueError, match="checkpoint"):
        engine.run(SimpleNamespace(net_asset_value=changed), resume=True)
    file = tmp_path / "wf_checkpoint.json"
    payload = json.loads(file.read_text())
    payload["0"]["oos_sharpe"] = 2000.0
    file.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="checkpoint"):
        engine.run(pdata, resume=True)


def test_study_short_history():
    from backtester.research.validation import summary

    result = summary(
        pd.Series([100.0, 105.0, 110.25], index=pd.bdate_range("2025-01-02", periods=3)), [], 0
    )
    assert result["cagr"] is None
    assert "20" in result["reason"]


@settings(max_examples=35, deadline=None, derandomize=True)
@given(
    st.lists(
        st.tuples(st.integers(1, 5), st.integers(1, 50), st.booleans(), st.integers(-15, 15)),
        min_size=2,
        max_size=14,
    )
)
def test_invariant_account_and_turnover(trades):
    from decimal import Decimal

    from backtester.execution.contract_spec import ContractSpec
    from backtester.execution.order_types import Fill, OrderSide, OrderStatus
    from backtester.portfolio.accounting.ledger import PortfolioLedger
    from backtester.research.validation import summary

    book = PortfolioLedger(
        initial_cash=100000, instruments=["AAPL"], contract_spec_resolver=ContractSpec.equity
    )
    cash = Decimal("100000")
    units = Decimal(0)
    one_way = Decimal(0)
    fills = []
    dates = pd.bdate_range("2025-01-02", periods=len(trades) + 1, tz="UTC")
    nav = [100000.0]
    for i, (qty, price, buy, claim) in enumerate(trades):
        book.receivable = claim
        before = Decimal(str(book.mark_to_market({"AAPL": price})[0]))
        amount = Decimal(qty * price)
        signed = Decimal(qty if buy else -qty)
        for part in (1, 2):
            fill = Fill(
                str(i),
                "AAPL",
                OrderSide.BUY if buy else OrderSide.SELL,
                qty,
                price,
                commission=0.25,
                timestamp=dates[i + 1],
                order_status=OrderStatus.PARTIAL if part == 1 else OrderStatus.FILLED,
                remaining_qty=qty if part == 1 else 0,
                pre_trade_nav=before,
                traded_notional=amount,
            )
            fills.append(fill)
            recorded = book.apply_fill(fill)
            assert recorded.trade_notional == amount
            cash -= signed * price + Decimal("0.25")
            units += signed
            value, positions = book.mark_to_market({"AAPL": price})
            assert value == cash + units * price + claim
            assert positions["AAPL"] == units * price
            assert book.cash == cash
            one_way += amount / (2 * before)
            before = Decimal(str(value))
        nav.append(value)
    result = summary(pd.Series(nav, index=dates), fills, 0)
    assert result["turnover"] >= 0
    assert result["turnover"] == pytest.approx(float(one_way * 252 / len(dates)))


@settings(max_examples=60, derandomize=True)
@given(
    st.lists(
        st.tuples(st.integers(-100, 100), st.integers(-200, 200), st.booleans()),
        min_size=1,
        max_size=20,
    )
)
def test_invariant_frozen_cap(rows):
    targets, held, mask = zip(*rows, strict=True)
    desired = np.array(targets) / 1000
    current = np.array(held) / 1000
    available = np.array(mask)
    out = RebalanceEngine._rebalance_with_frozen_unavailable(desired, current, available)
    np.testing.assert_array_equal(out[~available], current[~available])
    assert (np.abs(out[available]) <= np.abs(desired[available]) + 1e-12).all()
    assert (out[available] * desired[available] >= 0).all()


@settings(max_examples=25, derandomize=True, deadline=None)
@given(st.integers(1, 10), st.integers(1, 150), st.integers(1, 150))
def test_invariant_book_stale(gaps, first, last):
    dates = pd.bdate_range("2025-01-02", periods=gaps + 2)
    a = pd.Series(np.linspace(100, first, len(dates)), index=dates)
    b = pd.Series([100.0, last], index=dates[[0, -1]])
    book = StrategyBook({"a": a, "b": b}, {"a": 0.5, "b": 0.5}, initial_capital=100).run()
    np.testing.assert_allclose(book.sleeve_units.b.iloc[:-1], 0.5, atol=1e-10)


@settings(max_examples=24, derandomize=True, deadline=None)
@given(st.lists(st.integers(0, 200), min_size=12, max_size=20))
def test_invariant_erc_gross(levels):
    dates = pd.bdate_range("2025-01-02", periods=len(levels))
    r = pd.DataFrame(np.random.default_rng(42).normal(size=(len(dates), 2)), index=dates)
    w = pd.DataFrame(np.asarray(levels)[:, None] * np.array([[0.004, 0.006]]), index=dates)
    adjusted = RiskParityModel(lookback=5).adjust(w, r)
    np.testing.assert_allclose(adjusted.abs().sum(axis=1), w.abs().sum(axis=1), atol=1e-12)


def test_continuous_account_quarterly_final_open(tmp_path):
    from decimal import Decimal

    from backtester.portfolio.rebalance import RebalancePolicy
    from backtester.research.validation import _continuous_quarterly

    dates = pd.to_datetime(
        ["2023-12-29", "2024-01-02", "2024-03-28", "2024-04-02", "2024-04-03"], utc=True
    )
    prices = pd.DataFrame(1.0, index=dates, columns=["A", "B"])
    bars = {k: prices.copy() for k in ("open", "close", "high", "low", "volume")}
    bars["close"].iloc[-1] = 0.5
    bars["low"].iloc[-1] = 0.5
    study = SimpleNamespace(
        bars=bars,
        policy=RebalancePolicy(frequency="BQS"),
        study=SimpleNamespace(
            initial_cash=Decimal(1000),
            schedule="BQS",
            fill_at_price="open",
            commission_bps=1,
            slippage_bps=0,
        ),
    )
    a = prices.copy() * 0
    a["A"] = 0.4
    b = prices.copy() * 0
    b["B"] = 0.4
    result = _continuous_quarterly(
        study, {"selected": [a.iloc[:3], b.iloc[2:]]}, dates[1:], tmp_path
    )["selected"]
    closed = result["continuous_account"]
    assert closed["fills"] == 4 and closed["rejected"] == 0
    assert 999.8 < float(closed["cash"]) < 999.9
    assert float(closed["costs"]) == pytest.approx(1000 - float(closed["cash"]))
    assert result["total"] < -0.15


@pytest.mark.asyncio
@pytest.mark.parametrize("cap", [None, 0.2])
async def test_continuous_account_monthly_final_close(tmp_path, cap):
    from backtester.execution.contract_spec import ContractSpec
    from backtester.portfolio.rebalance import RebalancePolicy
    from backtester.portfolio.weight_cost import FixedBpsWeightCostModel
    from backtester.research.validation import _continuous_monthly

    dates = pd.bdate_range("2023-12-29", "2024-02-06", tz="UTC")

    def factory(index, value):
        async def run():
            pass

        def feature(*args):
            return pd.DataFrame(
                1.0 if args[-1] == "adj_close" else 0.4, index=index, columns=["AAPL"]
            )

        return SimpleNamespace(
            run_strategy=run,
            instruments_data=SimpleNamespace(get_feature=feature),
            _cash_reserve=lambda d: pd.Series(0.0, index=d),
            strategy_name="A",
            _rebalance_limits=lambda prices: dict(max_position_size=cap),
            _rebalance_policy=RebalancePolicy(frequency="BME"),
            cash_yield_annual=0,
            _compute_accounting_returns=lambda p: p.pct_change(fill_method=None).fillna(0),
            initial_capital=1000,
            weight_cost_model=FixedBpsWeightCostModel(total_bps=1),
            _contract_spec=ContractSpec.equity,
            base_currency="USD",
        )

    schedule = [dict(year=2024, test_start="2024-01-01", sessions=len(dates) - 1, value=20)]
    spec = dict(base=20, warmup_sessions=1, parameter="lookback")
    result = (await _continuous_monthly(factory, dates, schedule, spec, tmp_path))["selected"]
    closed = result["continuous_account"]
    assert float(closed["costs"]) > float(result["costs"]) > 0
    assert float(closed["cash"]) + float(closed["costs"]) == pytest.approx(1000)
    assert float(closed["costs"]) == pytest.approx(0.08 if cap is None else 0.04, rel=1e-4)


_CHECKPOINT_FACTOR = 1


def _checkpoint_strategy():
    return _CHECKPOINT_FACTOR


def test_checkpoint_identity_tracks_globals_blotter_and_strategy(tmp_path, monkeypatch):
    from backtester.walkforward.persistence import _identity

    engine, account = _refit_case(tmp_path)
    engine._backtester_factory = _checkpoint_strategy
    first = _identity(engine, account)
    monkeypatch.setitem(globals(), "_CHECKPOINT_FACTOR", 2)
    second = _identity(engine, account)
    assert first != second
    trades = pd.DataFrame({"quantity": [11]})
    engine._blotter = SimpleNamespace(get_trades_dataframe=lambda: trades)
    third = _identity(engine, account)
    trades.iloc[0, 0] = 12
    assert third != _identity(engine, account)
    engine._base_config = {"custom": object()}
    with pytest.raises(ValueError, match="checkpoint"):
        _identity(engine, account)


@pytest.mark.asyncio
async def test_stale_study_excluded_before_ranking(tmp_path):
    from backtester.research.validation import weight_windows

    def factory(index, value):
        async def run():
            pass

        nav = pd.Series([100 + i % 7 for i in range(len(index))], index=index)
        return SimpleNamespace(
            run_strategy=run,
            portfolio_data=SimpleNamespace(
                net_asset_value=nav, stale_mark_exposure={"blocked": True}
            ),
        )

    with pytest.raises(ValueError, match="valuation"):
        await weight_windows(
            factory,
            pd.bdate_range("2023-01-02", "2024-12-31", tz="UTC"),
            dict(training_years=1, purge_sessions=5, base=1, values=[1, 2], warmup_sessions=21),
            tmp_path,
        )


def test_o17_buys_in_momentum_order():
    from strategies.example_orders_17_monthly_rotation_orders import MonthlyRotationOrders

    symbols = ["AAPL", "MSFT", "SPY"]
    ranked = list(reversed(list(set(symbols))))
    dates = pd.bdate_range("2025-01-02", periods=2)
    prices = pd.DataFrame([[100, 100, 100], [113, 108, 102]], index=dates, columns=ranked)
    orders = []
    model = SimpleNamespace(
        instruments=symbols,
        LOOKBACK=1,
        TOP_N=3,
        _last_month=None,
        fill_engine=SimpleNamespace(submit=orders.append),
        instruments_data=SimpleNamespace(get_feature=lambda key: prices),
    )
    MonthlyRotationOrders._compute_orders(
        model, dates[-1], {s: SimpleNamespace(close=100) for s in symbols}, {}, 100000
    )
    assert [o.instrument for o in orders] == ranked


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


def test_checkpoint_tracks_bound_factory_state(tmp_path):
    from backtester.walkforward.persistence import _identity

    class Factory:
        def __init__(self):
            self.factor = 3

        def create(self):
            return self.factor * _CHECKPOINT_FACTOR

    engine, account = _refit_case(tmp_path)
    owner = Factory()
    engine._backtester_factory = owner.create
    first = _identity(engine, account)
    owner.factor = 4
    assert first != _identity(engine, account)
    owner.factor = 3
    assert first == _identity(engine, account)
    owner.factor = object()
    with pytest.raises(ValueError, match="checkpoint"):
        _identity(engine, account)


@pytest.mark.parametrize("side, stop, limit", [(1, 105.45, 122.1), (-1, 116.55, 99.9)])
def test_percentage_exits_submit_on_tick(tmp_path, side, stop, limit):
    import asyncio

    from backtester import Backtester

    dates = pd.bdate_range("2026-01-05", periods=4, tz="UTC")
    bars = pd.DataFrame(
        dict(
            date=dates,
            symbol="AAPL",
            open=111,
            close=111,
            high=111,
            low=111,
            adj_close=111,
            volume=10000,
        )
    )

    class Portfolio(Backtester):
        def _compute_orders(self, date, bars, current_positions, nav):
            if date == dates[0]:
                self.order_market("AAPL", side)
            elif date == dates[1]:
                with pytest.raises(ValueError, match="tick"):
                    self.stop_loss("AAPL", stop_price=105.451)
                self.stop_loss("AAPL", stop_loss=0.05)
                self.take_profit("AAPL", take_profit=0.10)
                loss, gain = self.fill_engine.pending_orders
                self.submitted_prices = (loss.stop_price, gain.limit_price)

    model = Portfolio(
        execution_mode="orders",
        price_basis="raw",
        cost_profile="zero",
        local_data=bars,
        instruments=["AAPL"],
        initial_capital=1000,
        skip_analysis=True,
        backtest_period=dict(start="2026-01-05", end="2026-01-08"),
        reports_directory=str(tmp_path),
    )
    asyncio.run(model.run_strategy())
    assert model.submitted_prices == (stop, limit)


@pytest.mark.parametrize("failure", ["bracket", "short", "extra"])
def test_invalid_batch_leaves_no_pending_orders(failure):
    from backtester.execution import (
        ContractSpec,
        ExecutionSimulator,
        FillEngine,
        Order,
        OrderSide,
        OrderType,
    )
    from backtester.execution.order_types import BracketSpec
    from backtester.portfolio.accounting import PortfolioLedger

    engine = FillEngine()
    ledger = PortfolioLedger(
        initial_cash=1000, instruments=["A"], contract_spec_resolver=ContractSpec.equity
    )
    orders = [Order("A", OrderSide.BUY, 1), Order("A", OrderSide.BUY, 2)]
    if failure == "bracket":
        orders[1] = Order(
            "A", OrderSide.BUY, 2, OrderType.BRACKET, bracket=BracketSpec(stop_loss_price=5)
        )
    count = {"bracket": 2, "short": 1, "extra": 3}[failure]
    risk = SimpleNamespace(
        evaluate_batch=lambda *args, **kwargs: SimpleNamespace(
            decisions=[SimpleNamespace(approved=True)] * count
        )
    )
    sim = ExecutionSimulator(fill_engine=engine, ledger=ledger, pre_trade_risk=risk)
    with pytest.raises(ValueError):
        sim.submit_batch(orders)
    assert not engine.pending_orders
    assert not engine.order_history


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        ({}, "yellow"),
        ({"composite_sharpe": None}, "yellow"),
        ({"composite_sharpe": np.nan}, "yellow"),
        ({"composite_sharpe": np.inf}, "yellow"),
        ({"composite_sharpe": -np.inf}, "yellow"),
        ({"composite_sharpe": 0.0}, "red"),
        ({"composite_sharpe": -0.5}, "red"),
        ({"composite_sharpe": 0.5}, "green"),
        ({"composite_sharpe": True}, "yellow"),
        ({"composite_sharpe": "0.5"}, "yellow"),
        ({"composite_sharpe": np.nan, "oos_sharpe": 0.5}, "yellow"),
        ({"composite_sharpe": 0.0, "oos_sharpe": 0.5}, "red"),
    ],
)
def test_unavailable_sharpe_cannot_promote_a_fold(score, expected):
    from backtester.walkforward.statistics.interpretation import interpret_metrics

    fields = dict(overfit_ratio=1.0, sharpe_decay=0.0, efficiency=0.9, n_folds=8)
    contexts = [score]
    if set(score) == {"composite_sharpe"}:
        contexts.append({"oos_sharpe": score["composite_sharpe"]})
    for context in contexts:
        verdicts = interpret_metrics({**fields, **context})
        assert {v.name for v in verdicts} == {"overfit_ratio", "sharpe_decay", "efficiency"}
        assert all(v.signal == expected for v in verdicts)
        if expected == "yellow":
            assert all("unverified" in v.description for v in verdicts)


@pytest.mark.parametrize("mode,route", [("orders", "fast"), ("weights", "orders")])
@pytest.mark.parametrize("fee_model", ["zero", "fixed"])
@pytest.mark.parametrize("spread,profile", [(0, "zero"), (2, "fixed_bps")])
def test_order_cost_profile_includes_fixed_slippage(mode, route, fee_model, spread, profile):
    from backtester import Backtester
    from backtester.execution.commission import FixedBpsCommission, ZeroCommission
    from backtester.execution.slippage import FixedBpsSlippage, OrderSide

    settings = dict(
        execution_mode=mode,
        weight_execution=route,
        backtest_period={"start": "2026-01-05", "end": "2026-01-09"},
        commission_scheme=ZeroCommission() if fee_model == "zero" else FixedBpsCommission(bps=0),
        slippage_model=FixedBpsSlippage(bps=spread),
    )
    bt = Backtester(**settings, cost_profile=profile)
    assert bt.fill_engine.commission.compute(100, 100, 10000) == 0
    assert bt.fill_engine.slippage.compute(100, 1, OrderSide.BUY, None) == pytest.approx(
        100 + spread / 100
    )
    assert bt._build_run_metadata()["cost_profile"] == profile
    other = "fixed_bps" if profile == "zero" else "zero"
    with pytest.raises(ValueError, match="cost_profile"):
        Backtester(**settings, cost_profile=other)


def test_patch_inverse_vol_keeps_missing_budget_in_cash():
    dates = pd.bdate_range("2026-01-02", periods=64)
    r = pd.DataFrame({"A": np.arange(64) / 1000, "B": np.nan}, index=dates)
    w = pd.DataFrame({"A": -0.35, "B": 0.65}, index=dates)
    result = InverseVolModel().adjust(w, r)
    np.testing.assert_allclose(result.iloc[-1], [-0.35, 0])


def test_patch_final_caps_after_scaling_nested_chain():
    from backtester.risk import RiskModelChain

    dates = pd.bdate_range("2026-01-02", periods=65)
    w = pd.DataFrame({"A": 0.4, "B": -0.2, "C": 0.2}, index=dates)
    cap = PositionLimitModel(max_weight=0.45, max_total_leverage=1.0, sector_limits={"s": 0.65})
    meta = {"sectors": {"A": "s", "B": "s", "C": "t"}}
    chain = RiskModelChain([RiskModelChain([cap]), VolTargetModel()])
    row = chain.adjust(w, w * 0, metadata=meta).iloc[-1]
    assert row.abs().max() <= 0.45
    assert row.abs().sum() <= 1.0 + 1e-12
    assert abs(row.A) + abs(row.B) <= 0.65 + 1e-12
    assert row.B < 0 and row.C > 0


@pytest.mark.parametrize("gap", [False, True])
def test_patch_first_vol_estimate_uses_prior_complete_observations(gap):
    dates = pd.bdate_range("2026-02-02", periods=64)
    w = pd.DataFrame({"A": 1.0}, index=dates)
    r = pd.DataFrame({"A": np.tile([1, -1], 32) * 0.3 / np.sqrt(252)}, index=dates)
    if gap:
        r.iloc[0] = np.nan
    i = 20 + int(gap)
    r.iloc[i] = 10.0
    meta = {}
    out = VolTargetModel().adjust(w, r, metadata=meta)
    assert out.iloc[i - 1, 0] == 1
    assert out.iloc[i, 0] == pytest.approx(0.5 * np.sqrt(19 / 20))
    assert meta["vol_target_warmup"] == i


@pytest.mark.parametrize(
    "score,signal",
    [
        (None, "yellow"),
        (np.nan, "yellow"),
        (np.inf, "yellow"),
        (0, "red"),
        (-0.5, "red"),
        (0.5, "green"),
    ],
)
def test_patch_significance_requires_oos(score, signal):
    from backtester.walkforward.statistics.interpretation import interpret_metrics

    values = {"deflated_sharpe": 0.99, "breakeven_bps": 50}
    if score is not None:
        values["composite_sharpe"] = score
    assert [v.signal for v in interpret_metrics(values)] == [signal, signal]


def test_patch_direct_orders_disclose_unused_buffer():
    from backtester import Backtester

    with pytest.warns(UserWarning, match="cash_buffer"):
        model = Backtester(
            execution_mode="orders",
            cash_buffer=0.05,
            backtest_period={"start": "2026-01-05", "end": "2026-01-09"},
        )
    meta = model._build_run_metadata()
    assert meta["cash_buffer"] is None and meta["gross_scaler"] is None
    assert meta["schema_version"] == "0.23.1"


def test_patch_permutations_require_explicit_seed():
    import asyncio

    from tests.unit.test_research_report import account

    result = account()
    data = asyncio.run(result.research()).data
    assert "permutation_tests" not in data
    assert "seed" in data["unavailable"]["permutation_tests"]
    explicit = asyncio.run(result.research(config={"seed": 0, "permutations": 10})).data
    assert explicit["permutation_tests"]["seed"] == 0


def test_patch_unnamed_benchmark_does_not_claim_sp500():
    import inspect

    from backtester.portfolio.portfolio_plots import PortfolioPlots

    param = inspect.signature(PortfolioPlots.plot_cumulative_returns).parameters["benchmark_name"]
    assert param.default == "Benchmark"


@pytest.mark.parametrize("model", [InverseVolModel(), VolTargetModel()])
def test_patch_mismatched_dates_cannot_supply_future_returns(model):
    dates = pd.bdate_range("2026-01-02", periods=65)
    weights = pd.DataFrame({"A": 1.0}, index=dates)
    with pytest.raises(ValueError, match="align"):
        model.adjust(weights, weights.shift(1, freq="B"))


def test_patch_nested_limits_reach_rebalance():
    from backtester import Backtester
    from backtester.risk import RiskModelChain

    cap = PositionLimitModel(max_weight=0.25, max_total_leverage=0.8)
    model = SimpleNamespace(_risk_model=RiskModelChain([RiskModelChain([cap])]))
    result = Backtester._rebalance_limits(model, pd.DataFrame())
    assert result["max_position_size"] == 0.25
    assert result["max_gross_leverage"] == 0.8


def test_patch_launcher_does_not_count_an_opening_zero():
    from backtester import Backtester

    dates = pd.bdate_range("2026-01-02", periods=25)
    prices = pd.DataFrame({"A": np.arange(100, 125)}, index=dates)
    model = Backtester(
        risk_model=VolTargetModel(),
        instruments=["A"],
        backtest_period={"start": "2026-01-02", "end": "2026-02-05"},
    )
    model.instruments_data = SimpleNamespace(
        get_feature=lambda name, *args: prices if name == "adj_close" else prices * 0 + 0.5,
        strategies=pd.DataFrame(),
        add_strategy_data=lambda *args: None,
    )
    model.portfolio_data = SimpleNamespace(periods_per_year=252)
    model._apply_risk_model()
    assert model._risk_diagnostics["vol_target_warmup"] == 21


def test_decision_date_is_mandatory_even_for_a_single_row():
    from backtester.observations import ObservationBacktester
    from backtester.observations.fundamentals import FundamentalBacktester

    dates = pd.bdate_range("2026-01-05", periods=2, tz="UTC")
    for getter in (ObservationBacktester.observations_at, FundamentalBacktester.fundamentals_at):
        for index in (dates[:1], dates):
            with pytest.raises(ValueError, match="decision"):
                getter(SimpleNamespace(), index)
            with pytest.raises(ValueError, match="decision"):
                getter(SimpleNamespace(), index, decision_date=None)
        with pytest.raises(ValueError, match="decision"):
            getter(SimpleNamespace(), dates, decision_date=dates[-1] - pd.Timedelta(seconds=1))
    view = SimpleNamespace(_panel={"sales": pd.DataFrame({"A": [1, 2]}, index=dates)})
    panel = FundamentalBacktester.fundamentals_at(view, dates, decision_date=dates[-1])
    assert panel["sales"]["A"].tolist() == [1, 2]


def test_declared_equity_symbols_are_explicit_and_local_to_one_model():
    from backtester import Backtester
    from backtester.execution.contract_spec import ContractSpec, get_contract_spec

    args = dict(
        instruments=["BRK.B", "XYZ"], backtest_period={"start": "2026-01-05", "end": "2026-01-09"}
    )
    bt = Backtester(**args, equity_symbols=["brk.b", "XYZ"])
    for symbol in args["instruments"]:
        assert bt._contract_spec(symbol) == ContractSpec.equity(symbol)
        with pytest.raises(ValueError, match="Unknown contract"):
            get_contract_spec(symbol)
    with pytest.raises(ValueError, match="equity_symbols"):
        Backtester(
            **args,
            equity_symbols=["XYZ"],
            contract_specs={"XYZ": ContractSpec.equity("XYZ", tick_size=0.05)},
        )
    for invalid in (["XYZ", "xyz"], ["ABCD"], "XYZ", [""]):
        with pytest.raises(ValueError, match="equity_symbols"):
            Backtester(**args, equity_symbols=invalid)
    for symbol in ("ES", "BTC-USD", "EURUSD=X"):
        with pytest.raises(ValueError, match="equity_symbols"):
            Backtester(
                instruments=[symbol],
                equity_symbols=[symbol],
                backtest_period=args["backtest_period"],
            )


@pytest.mark.parametrize(
    "changes", [{}, {"asset_class": "future", "multiplier": 10}, {"tick_size": 0.5}]
)
def test_declared_equity_checks_provider_economic_terms(changes):
    import asyncio

    from backtester import Backtester

    model = Backtester(
        source="sample",
        instruments=["AAPL"],
        equity_symbols=["AAPL"],
        backtest_period={"start": "2025-01-02", "end": "2025-06-02"},
    )
    asyncio.run(model._fetch_market_data())
    model._api_response["instrument_specs"] = {
        "AAPL": {
            "asset_class": "equity",
            "exchange": "NASDAQ",
            "provider_symbol": "AAPL",
            **changes,
        }
    }
    if changes:
        with pytest.raises(ValueError, match="equity_symbols"):
            asyncio.run(model._process_market_data())
    else:
        asyncio.run(model._process_market_data())
        assert model._contract_spec("AAPL").exchange == "NASDAQ"
        assert model._build_run_metadata()["manifest"]["configuration"]["equity_symbols"] == [
            "AAPL"
        ]
