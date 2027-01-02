# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""
Monte Carlo simulation: block-bootstrap ranges for one return series.

Resamples a strategy's period returns into many alternative paths and reports
percentile ranges for final NAV, total return, CAGR, Sharpe ratio and maximum
drawdown, plus the probability of a drawdown or return threshold.

The resampling is the stationary bootstrap (Politis & Romano, 1994): blocks of
consecutive returns with random lengths (mean ``block_size``) that wrap around
the end of the sample. Blocks keep the short-range dependence between nearby
periods; the wrap-around gives every observation the same chance to be drawn.

Usage::

    from backtester.portfolio.calc.montecarlo import MonteCarloSimulation

    mc = MonteCarloSimulation(returns, n_sims=1000, block_size=21, seed=2026).run()

    print(f"Median final NAV:  {mc.summary['median_final_nav']:.2f}")
    print(f"5th percentile DD: {mc.summary['dd_5pct']:.2%}")
    print(f"Bust prob (<-30%): {mc.bust_probability(threshold=-0.30):.1%}")
    print(f"Goal prob (>50%):  {mc.goal_probability(target=0.50):.1%}")
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backtester.portfolio.config import resolve_risk_free_rate
from backtester.walkforward.statistics.aggregation import stationary_bootstrap_indices


def _check_seed(seed: object) -> None:
    """Accept only an integer seed: ``None`` would draw one from the operating system."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer, got {seed!r}")


@dataclass
class MonteCarloSimulation:
    """
    Block-bootstrap Monte Carlo simulation on a return series.

    Parameters:
        returns:    pd.Series of period returns (daily, etc.)
        n_sims:     number of simulated paths (default 1000)
        block_size: expected block length of the stationary bootstrap
                    (preserves autocorrelation). Set to 1 for an i.i.d.
                    bootstrap. Default 21 (~1 month).
        horizon:    simulation horizon in periods. Default = len(returns).
        initial_nav: starting NAV (default 1.0)
        seed:       random seed, keyword-only and required: the library never
                    picks a seed for the caller.
    """

    returns: pd.Series
    n_sims: int = 1000
    block_size: int = 21
    horizon: int | None = None
    initial_nav: float = 1.0
    seed: int = field(kw_only=True)
    risk_free_rate: float | None = field(default=None, kw_only=True)

    # Results (populated after .run())
    nav_paths: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)
    drawdown_paths: np.ndarray = field(default_factory=lambda: np.array([]), repr=False)
    summary: dict[str, float] = field(default_factory=dict)

    def run(self) -> MonteCarloSimulation:
        """Run the simulation. Returns self for chaining."""
        _check_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        r = self.returns.dropna().to_numpy(dtype=float)
        n = len(r)
        T = self.horizon or n
        bs = self.block_size
        if n <= bs or bs < 1:
            raise ValueError(f"need at least block_size + 1 returns, got {n} for block_size={bs}")

        # Stationary bootstrap: one index path per simulation. A horizon longer
        # than the sample joins independent sample-length paths; each join starts
        # a new block.
        n_paths = int(np.ceil(T / n))
        sim_returns = np.empty((self.n_sims, T))
        for i in range(self.n_sims):
            idx = np.concatenate([stationary_bootstrap_indices(n, rng, bs) for _ in range(n_paths)])
            sim_returns[i] = r[idx[:T]]

        # NAV paths: cumulative product
        nav = self.initial_nav * np.cumprod(1 + sim_returns, axis=1)
        self.nav_paths = np.column_stack([np.full((self.n_sims, 1), self.initial_nav), nav])

        # Drawdown paths
        running_max = np.maximum.accumulate(self.nav_paths, axis=1)
        self.drawdown_paths = (self.nav_paths - running_max) / running_max

        # Summary statistics
        final_nav = self.nav_paths[:, -1]
        final_return = final_nav / self.initial_nav - 1
        max_dd = self.drawdown_paths.min(axis=1)

        days_per_year = 252
        years = T / days_per_year
        cagr = (final_nav / self.initial_nav) ** (1 / max(years, 1e-9)) - 1

        # Annualised Sharpe across paths
        ann_mean = sim_returns.mean(axis=1) * days_per_year - resolve_risk_free_rate(
            self.risk_free_rate
        )
        ann_std = sim_returns.std(axis=1, ddof=1 if T > 1 else 0) * np.sqrt(days_per_year)
        valid = (np.ptp(sim_returns, axis=1) > 0) & (ann_std > 0) & np.isfinite(ann_std)
        sharpe = ann_mean[valid] / ann_std[valid]
        # Keep every wealth path. Only the Sharpe distribution drops undefined scores.
        if not sharpe.size:
            sharpe = np.array([np.nan])

        self.summary = {
            "n_sims": self.n_sims,
            "horizon": T,
            "block_size": bs,
            # NAV
            "median_final_nav": float(np.median(final_nav)),
            "mean_final_nav": float(np.mean(final_nav)),
            "nav_5pct": float(np.percentile(final_nav, 5)),
            "nav_25pct": float(np.percentile(final_nav, 25)),
            "nav_75pct": float(np.percentile(final_nav, 75)),
            "nav_95pct": float(np.percentile(final_nav, 95)),
            # Returns
            "median_total_return": float(np.median(final_return)),
            "mean_total_return": float(np.mean(final_return)),
            # CAGR
            "median_cagr": float(np.median(cagr)),
            "cagr_5pct": float(np.percentile(cagr, 5)),
            "cagr_95pct": float(np.percentile(cagr, 95)),
            # Sharpe
            "median_sharpe": float(np.median(sharpe)),
            "sharpe_5pct": float(np.percentile(sharpe, 5)),
            "sharpe_95pct": float(np.percentile(sharpe, 95)),
            # Drawdown
            "median_max_dd": float(np.median(max_dd)),
            "dd_5pct": float(np.percentile(max_dd, 5)),
            "dd_25pct": float(np.percentile(max_dd, 25)),
            "dd_75pct": float(np.percentile(max_dd, 75)),
            "dd_95pct": float(np.percentile(max_dd, 95)),
            "worst_dd": float(np.min(max_dd)),
        }

        return self

    # ── Probability queries ────────────────────────────────────────────

    def bust_probability(self, threshold: float = -0.20) -> float:
        """Probability of drawdown exceeding threshold (e.g. -0.20 = -20%)."""
        if self.drawdown_paths.size == 0:
            raise RuntimeError("Call .run() first")
        return float((self.drawdown_paths.min(axis=1) <= threshold).mean())

    def goal_probability(self, target: float = 0.50) -> float:
        """Probability of total return exceeding target (e.g. 0.50 = +50%)."""
        if self.nav_paths.size == 0:
            raise RuntimeError("Call .run() first")
        final_return = self.nav_paths[:, -1] / self.initial_nav - 1
        return float((final_return >= target).mean())

    def var_at_horizon(self, confidence: float = 0.95) -> float:
        """Value-at-Risk of total return at simulation horizon."""
        if self.nav_paths.size == 0:
            raise RuntimeError("Call .run() first")
        final_return = self.nav_paths[:, -1] / self.initial_nav - 1
        return float(np.percentile(final_return, (1 - confidence) * 100))

    # ── Percentile paths ──────────────────────────────────────────────

    def percentile_path(self, pct: float) -> np.ndarray:
        """Return NAV path at given percentile (e.g. 5, 50, 95)."""
        return np.asarray(np.percentile(self.nav_paths, pct, axis=0), dtype=float)
