"""
OOS aggregation — concatenate per-fold OOS returns into a single equity curve
and compute composite metrics.

Copyright (c) 2026 QuantJourney.
Licensed under the Apache License 2.0.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from backtester.portfolio.config import resolve_risk_free_rate
from backtester.utils.logger import logger


def aggregate_oos_returns(
    fold_oos_returns: list[pd.Series],
) -> tuple[pd.Series, pd.Series]:
    """
    Concatenate per-fold OOS returns into a single time series.

    If OOS windows overlap (step < test), overlapping dates are averaged.

    Returns:
        (oos_returns, oos_nav) — daily returns and equity curve rebased to 1.0.
    """
    if not fold_oos_returns:
        empty = pd.Series(dtype=float)
        empty.attrs["oos_aggregation"] = "empty"
        return empty, empty

    combined = pd.concat(fold_oos_returns)

    # Handle overlapping dates by averaging
    overlap = combined.index.has_duplicates
    if overlap:
        logger.warning(
            "Overlapping OOS windows detected. The mean return on shared dates is synthetic. "
            "This series does not track a continuous account."
        )
        combined = combined.groupby(combined.index).mean()

    combined = combined.sort_index()
    nav = (1.0 + combined).cumprod()

    for item in (combined, nav):
        if "base" in fold_oos_returns[0].attrs:
            item.attrs["base"] = fold_oos_returns[0].attrs["base"]
    method = "synthetic_overlap_mean" if overlap else "concatenated_windows"
    combined.attrs["oos_aggregation"] = nav.attrs["oos_aggregation"] = method
    return combined, nav


def compute_composite_metrics(
    oos_returns: pd.Series,
    risk_free_rate: float | None = None,
    trading_days: int = 252,
) -> dict[str, float]:
    """
    Compute aggregate OOS metrics from concatenated returns.

    Returns dict with keys: sharpe, cagr, max_dd, volatility.
    """
    if oos_returns.empty:
        return {"sharpe": float("nan"), "cagr": 0.0, "max_dd": 0.0, "volatility": 0.0}

    base = oos_returns.attrs.get("base")
    years = 0.0
    if (
        isinstance(oos_returns.index, pd.DatetimeIndex)
        and base is not None
        and oos_returns.index.normalize().nunique() >= 20
    ):
        years = (oos_returns.index[-1] - base).total_seconds() / (365.25 * 86400)

    # Annualised return
    total_return = float(np.prod(1.0 + oos_returns.to_numpy(dtype=float))) - 1.0
    cagr = (
        float(np.expm1(np.log1p(total_return) / years))
        if years > 0 and total_return > -1
        else float("nan")
    )

    # Annualised volatility
    vol = oos_returns.std() * np.sqrt(trading_days)

    # Sharpe
    from backtester.portfolio.calc.risk import sample_sharpe

    sharpe = sample_sharpe(
        oos_returns.to_numpy(dtype=float),
        resolve_risk_free_rate(risk_free_rate) / trading_days,
        trading_days,
    )

    # Max drawdown
    nav = (1.0 + oos_returns).cumprod()
    running_max = nav.cummax().clip(lower=1.0)
    drawdown = (nav - running_max) / running_max
    max_dd = float(drawdown.min())

    return {
        "sharpe": float(sharpe),
        "cagr": float(cagr),
        "max_dd": max_dd,
        "volatility": float(vol),
    }


def stationary_bootstrap_indices(
    length: int, rng: np.random.Generator, mean_block: int
) -> np.ndarray:
    """One stationary-bootstrap path (Politis & Romano, 1994) of positions 0..length-1.

    Blocks start with probability 1 / mean_block, wrap around, and keep short-range
    autocorrelation. Draw order: restart flags, then anchors (callers that need the
    same numbers for the same seed rely on it).
    """
    if (
        isinstance(mean_block, bool)
        or not isinstance(mean_block, (int, np.integer))
        or not 1 <= mean_block < length
    ):
        raise ValueError("Expected integer block length in [1, sample length)")
    if mean_block > length / 3:
        import warnings

        warnings.warn("Bootstrap block exceeds a third of the sample", UserWarning, stacklevel=2)
    pos = np.arange(length)
    restarts = rng.random(length) < 1.0 / max(int(mean_block), 1)
    restarts[0] = True
    starts = rng.integers(0, length, size=length)
    # Index of the most recent block start for each position, then walk forward from
    # that block's random anchor (wrap-around).
    last_restart = np.maximum.accumulate(np.where(restarts, pos, -1))
    return (starts[last_restart] + (pos - last_restart)) % length


def bootstrap_sharpe_ci(
    returns: pd.Series,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    risk_free_rate: float | None = None,
    trading_days: int = 252,
) -> tuple[float, float] | None:
    """
    Stationary block bootstrap 5%/95% CI for the annualized Sharpe ratio.

    Politis & Romano (1994): resamples wrap-around blocks whose lengths
    are geometric with expected length ≈ √T, preserving short-range
    autocorrelation that an i.i.d. bootstrap would destroy.

    Deliberately self-contained (numpy only): the walkforward package
    syncs to the public repo and must NOT import
    ``backtester.portfolio.calc.montecarlo`` (private-only).

    Args:
        returns: daily return series (e.g. composite OOS returns).
        n_resamples: number of bootstrap resamples.
        seed: RNG seed — pass ``WalkForwardConfig.seed`` for reproducibility.
        risk_free_rate: annual risk-free rate.
        trading_days: annualization factor.

    Returns:
        (sharpe_5pct, sharpe_95pct), or None when the series is too short
        (< 20 observations) or no draw has a defined Sharpe. Omit constant draws.
    """
    r = returns.to_numpy(dtype=float)
    t = r.size
    if t < 20 or not np.isfinite(r).all() or np.ptp(r) == 0.0:
        return None

    rng = np.random.default_rng(seed)
    expected_block = max(1, int(round(math.sqrt(t))))
    rfr_daily = resolve_risk_free_rate(risk_free_rate) / trading_days
    from backtester.portfolio.calc.risk import sample_sharpe

    sharpes = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        sample = r[stationary_bootstrap_indices(t, rng, expected_block)]
        sharpes[i] = sample_sharpe(sample, rfr_daily, trading_days)
    valid = sharpes[np.isfinite(sharpes)]
    if not valid.size:
        return None
    lo, hi = np.percentile(valid, [5.0, 95.0])
    return float(lo), float(hi)


def paired_active_return_test(
    strategy: pd.Series,
    benchmark: pd.Series,
    *,
    seed: int,
    draws: int = 1999,
    confidence: float = 0.95,
    mean_block: int | None = None,
) -> dict[str, float | int]:
    """Two-sided centered stationary bootstrap for the daily arithmetic mean difference."""
    if draws < 2 or not 0 < confidence < 1:
        raise ValueError("require at least two draws and 0 < confidence < 1")
    for leg in (strategy, benchmark):
        index = leg.index
        if (
            not isinstance(index, pd.DatetimeIndex)
            or index.hasnans
            or not index.is_unique
            or not index.is_monotonic_increasing
            or not index.normalize().is_unique
        ):
            raise ValueError("supply one observation per ordered daily session")
    common = strategy.index.intersection(benchmark.index)
    if len(common) < 20:
        raise ValueError("at least 20 paired daily returns are required")
    for leg in (strategy, benchmark):
        if not leg.loc[common[0] : common[-1]].index.equals(common):
            raise ValueError("an internal session is missing from one return series")
    excess = (strategy.loc[common] - benchmark.loc[common]).to_numpy(dtype=float)
    if not np.isfinite(excess).all():
        raise ValueError("paired returns must be finite")
    n = len(excess)
    block = round(math.sqrt(n)) if mean_block is None else mean_block
    if not isinstance(block, int) or not 1 <= block < n:
        raise ValueError("mean_block must be an integer between 1 and sample length minus one")
    estimate = float(excess.mean())
    if np.ptp(excess) == 0 and estimate != 0:
        raise ValueError("constant nonzero differences have no estimable sampling variability")
    rng = np.random.default_rng(seed)
    deviations = np.empty(draws)
    centered = excess - estimate
    for i in range(draws):
        indices = stationary_bootstrap_indices(n, rng, block)
        deviations[i] = centered[indices].mean()
    tail = (1 - confidence) / 2
    low, high = np.quantile(deviations, [tail, 1 - tail])
    extremes = np.count_nonzero(np.abs(deviations) >= abs(estimate))
    return dict(
        mean_active_return=estimate,
        lower=float(estimate - high),
        upper=float(estimate - low),
        p_value=float((1 + extremes) / (1 + draws)),
        confidence=confidence,
        observations=n,
        dropped_strategy=len(strategy) - n,
        dropped_benchmark=len(benchmark) - n,
        mean_block=block,
        seed=seed,
        draws=draws,
    )
