# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Block-bootstrap Monte Carlo simulation of one return series."""

import inspect

import numpy as np
import pandas as pd
import pytest

from backtester.portfolio.calc import montecarlo
from backtester.walkforward.statistics.aggregation import stationary_bootstrap_indices

MonteCarloSimulation = montecarlo.MonteCarloSimulation
STEP = 1e-5


@pytest.fixture
def mc_returns() -> pd.Series:
    rng = np.random.default_rng(42)
    n = 500
    dates = pd.bdate_range("2023-01-02", periods=n, freq="B")
    return pd.Series(rng.normal(0.0005, 0.015, n), index=dates, name="TEST")


def _coded(n: int) -> pd.Series:
    """Return i equals (i + 1) * STEP, so each simulated return names its source row."""
    values = (np.arange(n) + 1) * STEP
    return pd.Series(values, index=pd.bdate_range("2020-01-01", periods=n))


def _drawn(mc: MonteCarloSimulation) -> np.ndarray:
    """Source row of every simulated return, recovered from the NAV paths."""
    step_returns = mc.nav_paths[:, 1:] / mc.nav_paths[:, :-1] - 1
    return np.rint(step_returns / STEP).astype(int) - 1


# ── Seed contract ──────────────────────────────────────────────────────


def test_seed_is_required_and_keyword_only(mc_returns):
    parameter = inspect.signature(MonteCarloSimulation).parameters["seed"]
    assert parameter.default is inspect.Parameter.empty
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
    with pytest.raises(TypeError):
        MonteCarloSimulation(returns=mc_returns)  # type: ignore[call-arg]  # no seed on purpose


def test_same_seed_gives_the_same_paths_in_the_documented_draw_order():
    n, sims, block = 200, 5, 20
    first = MonteCarloSimulation(_coded(n), n_sims=sims, block_size=block, seed=11).run()
    second = MonteCarloSimulation(_coded(n), n_sims=sims, block_size=block, seed=11).run()
    assert np.array_equal(first.nav_paths, second.nav_paths)
    rng = np.random.default_rng(11)
    expected = np.vstack([stationary_bootstrap_indices(n, rng, block) for _ in range(sims)])
    assert np.array_equal(_drawn(first), expected)


# ── Stationary bootstrap draw ─────────────────────────────────────────


def test_blocks_wrap_around_the_end_of_the_sample():
    n = 200
    mc = MonteCarloSimulation(_coded(n), n_sims=500, block_size=20, seed=7).run()
    drawn = _drawn(mc)
    after_last = drawn[:, 1:][drawn[:, :-1] == n - 1]
    assert after_last.size > 10
    # A block continues with probability 1 - 1/20, and after the last row it continues at row 0.
    assert (after_last == 0).mean() > 0.8


def test_first_and_last_rows_are_drawn_as_often_as_the_middle_rows():
    n = 200
    mc = MonteCarloSimulation(_coded(n), n_sims=500, block_size=20, seed=8).run()
    counts = np.bincount(_drawn(mc).ravel(), minlength=n)
    middle = counts[1:-1].mean()
    assert 0.8 < counts[0] / middle < 1.2
    assert 0.8 < counts[-1] / middle < 1.2


def test_horizon_shorter_and_longer_than_the_sample():
    n, sims, block = 200, 3, 20
    short = MonteCarloSimulation(_coded(n), n_sims=sims, block_size=block, horizon=50, seed=5)
    rng = np.random.default_rng(5)
    expected = np.vstack([stationary_bootstrap_indices(n, rng, block)[:50] for _ in range(sims)])
    assert np.array_equal(_drawn(short.run()), expected)

    long = MonteCarloSimulation(_coded(n), n_sims=sims, block_size=block, horizon=450, seed=5)
    rng = np.random.default_rng(5)
    joined = [
        np.concatenate([stationary_bootstrap_indices(n, rng, block) for _ in range(3)])[:450]
        for _ in range(sims)
    ]
    assert long.run().nav_paths.shape == (sims, 451)
    assert np.array_equal(_drawn(long), np.vstack(joined))


def test_sample_shorter_than_the_block_is_refused():
    with pytest.raises(ValueError, match="block_size"):
        MonteCarloSimulation(_coded(10), block_size=21, seed=1).run()
    with pytest.raises(ValueError, match="block_size"):
        MonteCarloSimulation(pd.Series([np.nan, np.nan]), block_size=1, seed=1).run()


def test_missing_returns_are_dropped_before_resampling():
    returns = _coded(100)
    returns.iloc[[10, 50]] = np.nan
    mc = MonteCarloSimulation(returns, n_sims=20, block_size=5, seed=3).run()
    assert mc.summary["horizon"] == 98
    assert not np.isin(_drawn(mc), [10, 50]).any()


# ── No plotting in the package ────────────────────────────────────────


def test_no_plot_method_and_no_plotting_library():
    assert not hasattr(MonteCarloSimulation, "plot")
    source = inspect.getsource(montecarlo)
    assert "matplotlib" not in source
    assert "default_rng(0)" not in source


# ── Defaults, shapes and summary ──────────────────────────────────────


def test_default_params(mc_returns):
    mc = MonteCarloSimulation(returns=mc_returns, seed=1)
    assert mc.n_sims == 1000
    assert mc.block_size == 21
    assert mc.horizon is None
    assert mc.initial_nav == 1.0


def test_run_required_before_queries(mc_returns):
    mc = MonteCarloSimulation(returns=mc_returns, seed=1)
    with pytest.raises(RuntimeError, match="Call .run"):
        mc.bust_probability()
    with pytest.raises(RuntimeError, match="Call .run"):
        mc.goal_probability()
    with pytest.raises(RuntimeError, match="Call .run"):
        mc.var_at_horizon()


def test_nav_paths_shape(mc_returns):
    mc = MonteCarloSimulation(returns=mc_returns, n_sims=100, seed=1).run()
    # n_sims x (horizon + 1 for initial NAV)
    assert mc.nav_paths.shape == (100, len(mc_returns) + 1)
    assert mc.drawdown_paths.shape == mc.nav_paths.shape


def test_nav_starts_at_initial(mc_returns):
    mc = MonteCarloSimulation(returns=mc_returns, n_sims=50, initial_nav=100.0, seed=1).run()
    assert np.allclose(mc.nav_paths[:, 0], 100.0)


def test_drawdown_non_positive(mc_returns):
    mc = MonteCarloSimulation(returns=mc_returns, n_sims=50, seed=1).run()
    assert mc.drawdown_paths.max() <= 1e-14


def test_summary_keys(mc_returns):
    mc = MonteCarloSimulation(returns=mc_returns, n_sims=50, seed=1).run()
    required_keys = {
        "n_sims",
        "horizon",
        "block_size",
        "median_final_nav",
        "mean_final_nav",
        "nav_5pct",
        "nav_25pct",
        "nav_75pct",
        "nav_95pct",
        "median_total_return",
        "mean_total_return",
        "median_cagr",
        "cagr_5pct",
        "cagr_95pct",
        "median_sharpe",
        "sharpe_5pct",
        "sharpe_95pct",
        "median_max_dd",
        "dd_5pct",
        "dd_25pct",
        "dd_75pct",
        "dd_95pct",
        "worst_dd",
    }
    assert required_keys.issubset(mc.summary.keys())
    assert mc.summary["worst_dd"] <= mc.summary["dd_5pct"] <= mc.summary["dd_95pct"] <= 0


def test_reproducibility(mc_returns):
    mc1 = MonteCarloSimulation(returns=mc_returns, n_sims=50, seed=99).run()
    mc2 = MonteCarloSimulation(returns=mc_returns, n_sims=50, seed=99).run()
    assert np.array_equal(mc1.nav_paths, mc2.nav_paths)
    assert mc1.summary == mc2.summary


def test_different_seeds_differ(mc_returns):
    mc1 = MonteCarloSimulation(returns=mc_returns, n_sims=50, seed=1).run()
    mc2 = MonteCarloSimulation(returns=mc_returns, n_sims=50, seed=2).run()
    assert not np.allclose(mc1.nav_paths, mc2.nav_paths)


def test_block_size_1(mc_returns):
    """Block size 1 = i.i.d. bootstrap (no autocorrelation preservation)."""
    mc = MonteCarloSimulation(returns=mc_returns, n_sims=50, block_size=1, seed=1).run()
    assert mc.nav_paths.shape[0] == 50
    assert mc.summary["block_size"] == 1


def test_custom_horizon(mc_returns):
    mc = MonteCarloSimulation(returns=mc_returns, n_sims=50, horizon=100, seed=1).run()
    assert mc.nav_paths.shape[1] == 101  # 100 + 1 for initial
    assert mc.summary["horizon"] == 100


def test_chaining(mc_returns):
    mc = MonteCarloSimulation(returns=mc_returns, n_sims=10, seed=1).run()
    assert mc.nav_paths.shape[0] == 10  # run() returns self


# ── Probability queries ───────────────────────────────────────────────


def test_bust_probability_range(mc_returns):
    mc = MonteCarloSimulation(returns=mc_returns, n_sims=200, seed=1).run()
    prob = mc.bust_probability(threshold=-0.05)
    assert 0.0 <= prob <= 1.0


def test_zero_threshold_bust(mc_returns):
    """With threshold=0 (any drawdown counts), prob should be very high."""
    mc = MonteCarloSimulation(returns=mc_returns, n_sims=200, seed=1).run()
    prob = mc.bust_probability(threshold=0.0)
    assert prob > 0.9  # almost certain to have some drawdown


def test_goal_probability_range(mc_returns):
    mc = MonteCarloSimulation(returns=mc_returns, n_sims=200, seed=1).run()
    prob = mc.goal_probability(target=0.0)
    assert 0.0 <= prob <= 1.0


def test_easy_goal_high_prob(mc_returns):
    """Target of -100% should be achieved by almost all paths."""
    mc = MonteCarloSimulation(returns=mc_returns, n_sims=200, seed=1).run()
    prob = mc.goal_probability(target=-1.0)
    assert prob > 0.99


def test_var_at_horizon(mc_returns):
    mc = MonteCarloSimulation(returns=mc_returns, n_sims=200, seed=1).run()
    var95 = mc.var_at_horizon(confidence=0.95)
    var99 = mc.var_at_horizon(confidence=0.99)
    # 99% VaR should be more extreme (lower return)
    assert var99 <= var95
    final_return = mc.nav_paths[:, -1] - 1
    assert var95 == pytest.approx(float(np.percentile(final_return, 5)))


# ── Percentile paths ──────────────────────────────────────────────────


def test_percentile_path_shape(mc_returns):
    mc = MonteCarloSimulation(returns=mc_returns, n_sims=100, seed=1).run()
    p50 = mc.percentile_path(50)
    assert len(p50) == len(mc_returns) + 1


def test_monotone_percentiles(mc_returns):
    mc = MonteCarloSimulation(returns=mc_returns, n_sims=100, seed=1).run()
    p5 = mc.percentile_path(5)
    p50 = mc.percentile_path(50)
    p95 = mc.percentile_path(95)
    # At the end, percentile ordering should hold
    assert p5[-1] <= p50[-1] <= p95[-1]


@pytest.mark.parametrize("seed", [None, True, 2.0])
def test_run_rejects_a_seed_that_is_not_an_integer(mc_returns, seed):
    # None would let NumPy draw a seed from the operating system.
    with pytest.raises(TypeError, match="seed must be an integer"):
        MonteCarloSimulation(returns=mc_returns, n_sims=5, seed=seed).run()
    MonteCarloSimulation(returns=mc_returns, n_sims=5, seed=np.int64(7)).run()
