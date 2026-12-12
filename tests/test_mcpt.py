# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Monte Carlo permutation test: signal-timing, bar-permutation and training-process modes."""

import dataclasses
import inspect
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from backtester.validation import MCPTConfig, MCPTRunner, mcpt


def _dates(n: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2020-01-01", periods=n, tz="UTC")


def _iid_returns(n: int, cols: list[str], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0.0, 0.01, size=(n, len(cols))), index=_dates(n), columns=cols)


def _random_walk_prices(n: int, cols: list[str], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0003, 0.01, size=(n, len(cols)))
    return pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=_dates(n), columns=cols)


def _momentum_market(n: int, cols: list[str], seed: int) -> pd.DataFrame:
    """Prices with injected serial dependence that a trend follower can exploit."""
    rng = np.random.default_rng(seed)
    rets = np.empty((n, len(cols)))
    rets[0] = rng.normal(0.0, 0.01, len(cols))
    for i in range(1, n):
        rets[i] = 0.25 * rets[i - 1] + rng.normal(0.0, 0.01, len(cols))
    return pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=_dates(n), columns=cols)


def _trend_weights(prices: pd.DataFrame) -> pd.DataFrame:
    """Pure prices -> weights: long after an up day, matched to the injected AR(1)."""
    up = (prices.pct_change() > 0).astype(float)
    return (up / prices.shape[1]).fillna(0.0)


def _grid_search_best_sharpe(prices: pd.DataFrame) -> float:
    """Tiny research process: pick the best lookback by in-sample Sharpe."""
    best = -np.inf
    for lb in (5, 10, 20, 40):
        sma = prices.rolling(lb).mean()
        held = (sma > sma.shift(1)).astype(float).to_numpy()[:-1]
        strat = (held * prices.pct_change().shift(-1).to_numpy()[:-1]).mean(axis=1)
        strat = strat[np.isfinite(strat)]
        sd = strat.std(ddof=1)
        if sd > 0:
            best = max(best, float(strat.mean() / sd))
    return best


# Seed contract


def test_seed_is_required_and_keyword_only() -> None:
    seed = {f.name: f for f in dataclasses.fields(MCPTConfig)}["seed"]
    assert seed.default is dataclasses.MISSING
    assert seed.kw_only is True
    with pytest.raises(TypeError):
        MCPTConfig()  # type: ignore[call-arg]  # no seed on purpose
    with pytest.raises(TypeError):
        MCPTConfig(n_permutations=100)  # type: ignore[call-arg]  # no seed on purpose


def test_runner_requires_config() -> None:
    parameter = inspect.signature(MCPTRunner).parameters["config"]
    assert parameter.default is inspect.Parameter.empty
    with pytest.raises(TypeError):
        MCPTRunner()  # type: ignore[call-arg]  # no config on purpose


# Signal-timing mode


def test_flags_lookahead_strategy_as_significant() -> None:
    """Perfect foresight (weights = sign of the next return) must give p << 0.05."""
    rets = _iid_returns(750, ["A"], seed=1)
    w = (rets["A"].shift(-1) > 0).astype(float).to_frame("A").fillna(0.0)
    result = MCPTRunner(MCPTConfig(n_permutations=500, seed=9)).run(w, rets)
    assert result.p_value < 0.01
    assert "strong evidence" in result.verdict


def test_does_not_flag_information_free_strategy() -> None:
    rets = _iid_returns(750, ["A", "B"], seed=2)
    rng = np.random.default_rng(99)  # independent of the return stream
    w = pd.DataFrame(
        (rng.random((750, 2)) > 0.5).astype(float) * 0.5, index=rets.index, columns=rets.columns
    )
    result = MCPTRunner(MCPTConfig(n_permutations=500, seed=9)).run(w, rets)
    assert result.p_value > 0.05


def test_deterministic_under_seed() -> None:
    rets = _iid_returns(300, ["A"], seed=4)
    w = (rets["A"].rolling(5).mean() > 0).astype(float).to_frame("A")
    cfg = MCPTConfig(n_permutations=200, seed=77)
    r1 = MCPTRunner(cfg).run(w, rets)
    r2 = MCPTRunner(cfg).run(w, rets)
    assert r1.p_value == r2.p_value
    np.testing.assert_array_equal(r1.null_distribution, r2.null_distribution)
    assert r1.fingerprint == r2.fingerprint


def test_costs_lower_observed_metric() -> None:
    rets = _iid_returns(400, ["A"], seed=6)
    rng = np.random.default_rng(8)
    w = pd.DataFrame((rng.random((400, 1)) > 0.5).astype(float), index=rets.index, columns=["A"])
    gross = MCPTRunner(MCPTConfig(n_permutations=50, seed=1)).run(w, rets)
    net = MCPTRunner(MCPTConfig(n_permutations=50, seed=1, cost_bps=10.0)).run(w, rets)
    assert net.observed < gross.observed


def test_cost_aware_persistent_strategy_prefers_path_preserving_null() -> None:
    n = 200
    rets = pd.DataFrame(np.zeros((n, 1)), index=_dates(n), columns=["A"])
    weights = np.zeros((n, 1))
    weights[25:125] = 1.0
    w = pd.DataFrame(weights, index=rets.index, columns=rets.columns)

    def run(weight_null: str) -> mcpt.MCPTResult:
        config = MCPTConfig(
            n_permutations=30,
            metric="total_return",
            cost_bps=10.0,
            weight_null=weight_null,  # type: ignore[arg-type]  # both values are valid literals
            seed=3,
        )
        return MCPTRunner(config).run(w, rets)

    shifted, shuffled = run("circular_shift"), run("row_permutation")
    assert np.median(shuffled.null_distribution) < np.median(shifted.null_distribution)
    assert any("far more turnover" in warning for warning in shuffled.warnings)
    assert not shifted.warnings


def test_alternative_metrics_run() -> None:
    rets = _iid_returns(300, ["A"], seed=10)
    w = (rets["A"].shift(-1) > 0).astype(float).to_frame("A").fillna(0.0)
    for metric in ("total_return", "profit_factor"):
        config = MCPTConfig(n_permutations=100, seed=3, metric=metric)  # type: ignore[arg-type]  # str loop value
        result = MCPTRunner(config).run(w, rets)
        assert np.isfinite(result.p_value)
        assert result.p_value < 0.05  # foresight wins under any metric


def test_nan_returns_under_held_weight_are_dropped_not_zeroed() -> None:
    rets = _iid_returns(100, ["A"], seed=12)
    rets.iloc[50] = np.nan  # a date that cannot be valued
    w = pd.DataFrame(np.ones((100, 1)), index=rets.index, columns=["A"])
    result = MCPTRunner(MCPTConfig(n_permutations=20, seed=2)).run(w, rets)
    assert np.isfinite(result.observed)


def test_input_validation() -> None:
    rets = _iid_returns(50, ["A"], seed=13)
    w = pd.DataFrame(np.ones((50, 1)), index=rets.index, columns=["B"])  # wrong column
    with pytest.raises(ValueError, match="missing columns"):
        MCPTRunner(MCPTConfig(n_permutations=10, seed=1)).run(w, rets)

    with pytest.raises(ValueError, match="n_permutations"):
        MCPTConfig(n_permutations=0, seed=1)
    with pytest.raises(ValueError, match="mode"):
        MCPTConfig(mode="shuffle_everything", seed=1)  # type: ignore[arg-type]  # invalid on purpose
    with pytest.raises(ValueError, match="metric"):
        MCPTConfig(metric="calmar", seed=1)  # type: ignore[arg-type]  # invalid on purpose
    with pytest.raises(ValueError, match="weight_null"):
        MCPTConfig(weight_null="shuffle_everything", seed=1)  # type: ignore[arg-type]  # invalid on purpose
    # Entry point and config mode must agree.
    with pytest.raises(ValueError, match="signal_timing"):
        MCPTRunner(MCPTConfig(mode="bar_permutation", n_permutations=10, seed=1)).run(
            pd.DataFrame(np.ones((50, 1)), index=rets.index, columns=["A"]), rets
        )


def test_stores_display_nav_paths() -> None:
    rets = _iid_returns(200, ["A", "B"], seed=15)
    w = (rets.rolling(10).mean() > 0).astype(float) / 2
    result = MCPTRunner(MCPTConfig(n_permutations=30, seed=5, store_null_paths=10)).run(w, rets)
    assert result.null_nav_paths is not None and result.null_nav_paths.shape == (10, 200)
    assert result.observed_nav is not None and result.observed_nav.shape == (200,)
    assert result.nav_index is not None and result.nav_index.equals(w.index)
    assert np.isfinite(result.null_nav_paths).all()

    config = MCPTConfig(n_permutations=30, seed=5, store_null_paths=0)
    none_stored = MCPTRunner(config).run(w, rets)
    assert none_stored.null_nav_paths is None
    assert none_stored.observed_nav is None


def test_save_writes_only_json_and_csv(tmp_path) -> None:
    rets = _iid_returns(200, ["A"], seed=14)
    w = (rets["A"].rolling(10).mean() > 0).astype(float).to_frame("A")
    result = MCPTRunner(MCPTConfig(n_permutations=50, seed=5)).run(w, rets)

    written = result.save(tmp_path)
    assert set(written) == {"json", "csv"}
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "mcpt.json",
        "mcpt_null_distribution.csv",
    ]
    payload = json.loads((tmp_path / "mcpt.json").read_text())
    assert payload["p_value"] == pytest.approx(result.p_value)
    assert payload["config"]["seed"] == 5
    assert payload["fingerprint"] == result.fingerprint
    assert len(pd.read_csv(tmp_path / "mcpt_null_distribution.csv")) == 50


def test_module_has_no_pickle_or_plotting_code() -> None:
    source = inspect.getsource(mcpt)
    for token in ("import pickle", "matplotlib", "backtester.plots"):
        assert token not in source


def test_run_portfolio_uses_weights_prices_and_engine_returns() -> None:
    rets = _iid_returns(300, ["A", "B"], seed=16)
    prices = 100.0 * (1.0 + rets.fillna(0.0)).cumprod()
    weights = (rets.rolling(5).mean() > 0).astype(float) / 2
    nav_returns = pd.Series(
        np.random.default_rng(3).normal(0.0005, 0.01, 299), index=rets.index[1:]
    )
    instruments = SimpleNamespace(get_prices=lambda field: {"close": prices}[field])
    portfolio = SimpleNamespace(
        weights=weights,
        instruments=instruments,
        periods_per_year=252,
        returns_for_metrics=nav_returns,
    )
    config = MCPTConfig(n_permutations=40, seed=8)

    result = MCPTRunner(config).run_portfolio(portfolio)
    direct = MCPTRunner(config).run(weights, prices.pct_change())
    assert result.observed == pytest.approx(direct.observed)
    np.testing.assert_allclose(result.null_distribution, direct.null_distribution)
    expected = nav_returns.mean() / nav_returns.std(ddof=1)
    assert result.engine_nav_sharpe == pytest.approx(expected)

    with pytest.raises(ValueError, match="weight-mode backtest"):
        MCPTRunner(config).run_portfolio(SimpleNamespace(weights=None))


# Bar-permutation mode


def test_bars_detect_temporal_structure() -> None:
    prices = _momentum_market(600, ["A", "B"], seed=21)
    cfg = MCPTConfig(mode="bar_permutation", n_permutations=200, seed=7)
    result = MCPTRunner(cfg).run_bars(prices, _trend_weights)
    assert result.mode == "bar_permutation"
    assert result.p_value < 0.05


def test_bars_random_walk_is_not_significant() -> None:
    prices = _random_walk_prices(600, ["A", "B"], seed=22)
    cfg = MCPTConfig(mode="bar_permutation", n_permutations=200, seed=7)
    result = MCPTRunner(cfg).run_bars(prices, _trend_weights)
    assert result.p_value > 0.05


def test_bars_deterministic_and_store_paths() -> None:
    prices = _momentum_market(300, ["A"], seed=23)
    cfg = MCPTConfig(mode="bar_permutation", n_permutations=50, seed=3, store_null_paths=5)
    r1 = MCPTRunner(cfg).run_bars(prices, _trend_weights)
    r2 = MCPTRunner(cfg).run_bars(prices, _trend_weights)
    assert r1.p_value == r2.p_value
    np.testing.assert_array_equal(r1.null_distribution, r2.null_distribution)
    assert r1.null_nav_paths is not None and r1.null_nav_paths.shape == (5, 300)


def test_bars_reject_nan_weight_fn() -> None:
    prices = _random_walk_prices(100, ["A"], seed=24)
    cfg = MCPTConfig(mode="bar_permutation", n_permutations=10, seed=1)
    with pytest.raises(ValueError, match="non-finite"):
        MCPTRunner(cfg).run_bars(prices, lambda p: p.rolling(10).mean() / p)


# Training-process mode


def test_training_process_flags_structure_and_is_deterministic() -> None:
    momentum = _momentum_market(500, ["A", "B"], seed=31)
    cfg = MCPTConfig(mode="training_process", n_permutations=60, seed=11)
    result = MCPTRunner(cfg).run_training(momentum, _grid_search_best_sharpe)
    assert result.mode == "training_process"
    assert result.p_value < 0.05
    again = MCPTRunner(cfg).run_training(momentum, _grid_search_best_sharpe)
    assert again.p_value == result.p_value


def test_training_process_noise_search_is_not_significant() -> None:
    noise = _random_walk_prices(500, ["A", "B"], seed=32)
    cfg = MCPTConfig(mode="training_process", n_permutations=60, seed=11)
    result = MCPTRunner(cfg).run_training(noise, _grid_search_best_sharpe)
    assert result.p_value > 0.05


def test_bars_and_training_draw_the_same_markets_under_one_seed() -> None:
    prices = _momentum_market(300, ["A", "B"], seed=33)
    count, seed = 40, 12
    bars = MCPTRunner(MCPTConfig(mode="bar_permutation", n_permutations=count, seed=seed)).run_bars(
        prices, _trend_weights
    )

    def score(market: pd.DataFrame) -> float:
        # The runner's own scoring path: weights decided at t earn the return of t+1.
        target = _trend_weights(market).to_numpy()
        held = np.vstack([np.zeros(target.shape[1]), target[:-1]])
        daily = (held * market.pct_change().fillna(0.0).to_numpy()).sum(axis=1)
        return float(daily.mean() / daily.std(ddof=1))

    training = MCPTRunner(
        MCPTConfig(mode="training_process", n_permutations=count, seed=seed)
    ).run_training(prices, score)
    np.testing.assert_allclose(training.null_distribution, bars.null_distribution, rtol=1e-12)


@pytest.mark.parametrize("seed", [None, False, 3.0])
def test_config_rejects_a_seed_that_is_not_an_integer(seed: object) -> None:
    # None would let NumPy draw a seed from the operating system.
    with pytest.raises(TypeError, match="seed must be an integer"):
        MCPTConfig(seed=seed)  # type: ignore[arg-type]
    assert MCPTConfig(seed=np.int64(5)).seed == 5


def test_numpy_integer_settings_run_to_the_end() -> None:
    # The checks accept NumPy integers; the result's JSON fingerprint must accept them too.
    rets = _iid_returns(200, ["A"], seed=4)
    w = (rets["A"].rolling(5).mean() > 0).astype(float).to_frame("A")
    cfg = MCPTConfig(n_permutations=np.int64(50), store_null_paths=np.int64(5), seed=np.int64(77))
    assert type(cfg.seed) is int and type(cfg.n_permutations) is int
    result = MCPTRunner(cfg).run(w, rets)
    assert (
        result.fingerprint
        == MCPTRunner(MCPTConfig(n_permutations=50, store_null_paths=5, seed=77))
        .run(w, rets)
        .fingerprint
    )
