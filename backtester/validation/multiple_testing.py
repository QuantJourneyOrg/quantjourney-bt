# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""
Multiple-testing correction for strategy families — Romano–Wolf stepdown.

When a research program evaluates K candidate strategies (an Optuna
study, an alpha zoo, a parameter grid) and reports the winners, naive
per-strategy p-values overstate significance: with K = 100 true-zero
strategies, ~5 clear p < 0.05 by luck alone. The Romano–Wolf stepdown
(2005, 2016) controls the familywise error rate while remaining far
less conservative than Bonferroni, because it bootstraps the candidates
JOINTLY — correlated strategies (SMA 50/200 vs 60/190) are not punished
as if they were independent discoveries.

Method (basic, non-studentized variant):

1. Statistic θ̂ₖ per candidate (per-period Sharpe or mean return),
   H₀ₖ: θₖ ≤ 0.
2. Stationary block bootstrap (Politis & Romano 1994) with ONE shared
   index sequence per resample across all K columns — preserving both
   autocorrelation and the cross-candidate correlation structure.
3. Centered bootstrap statistics δᵦₖ = θ̂ᵦₖ − θ̂ₖ.
4. Stepdown from the best candidate: pₖ ranks θ̂ₖ against the
   MAX of δᵦ over the still-active set; each rejection shrinks the
   active set; adjusted p-values are forced monotone down the ranking.

Complements the Deflated Sharpe Ratio: DSR corrects the single reported
max for selection bias from N trial *scalars*; Romano–Wolf answers
"which of the K candidates are individually real?" from their return
*series*. Re-run the optimizer's top-K trials over one shared calendar
to build the input matrix.

Usage::

    from backtester.validation import romano_wolf_stepdown

    table = romano_wolf_stepdown(returns_matrix, seed=7)  # T×K DataFrame
    survivors = table[table.p_adjusted < 0.05]
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pandas as pd

from backtester.portfolio.config import resolve_risk_free_rate
from backtester.utils.logger import logger
from backtester.walkforward.statistics.aggregation import (
    stationary_bootstrap_indices as _stationary_bootstrap_indices,
)


def _check_seed(seed: object) -> None:
    """Accept only an integer seed: ``None`` would draw one from the operating system."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer, got {seed!r}")


def romano_wolf_stepdown(
    returns: pd.DataFrame,
    *,
    statistic: Literal["sharpe", "mean"] = "sharpe",
    n_resamples: int = 1000,
    seed: int,
    expected_block: int | None = None,
    risk_free_rate: float | None = None,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """
    Romano–Wolf stepdown adjusted p-values for a family of strategies.

    Args:
        returns: T×K frame of per-period returns, one column per
                 candidate strategy, shared calendar. Must be finite —
                 align/clean the family first; a NaN here would silently
                 shrink some candidates' samples and break exchangeability.
        statistic: "sharpe" (per-period, excess of risk_free_rate) or
                 "mean" (mean per-period return).
        n_resamples: bootstrap resamples B. p-value resolution ~1/B.
        seed: RNG seed threaded into all resamples. Required: the library
                 never picks a seed for the caller.
        expected_block: expected stationary-bootstrap block length;
                 default √T (preserves short-range autocorrelation).
        risk_free_rate: annualized, used by the "sharpe" statistic.
        periods_per_year: cadence — annualizes the reported Sharpe
                 column and de-annualizes ``risk_free_rate``.

    Returns:
        DataFrame indexed like ``returns.columns``, sorted best-first:

        - ``statistic`` — observed per-period statistic θ̂ₖ
        - ``statistic_annualized`` — √periods·θ̂ₖ (sharpe) or NaN
        - ``p_naive`` — single-test bootstrap p (what you would wrongly
          report testing this candidate alone)
        - ``p_adjusted`` — Romano–Wolf FWER-adjusted p
        - ``rank`` — stepdown order (1 = best observed statistic)

        Zero-variance candidates get NaN statistics and p = NaN (with a
        warning) — never a reassuring number.
    """
    _check_seed(seed)
    if statistic not in ("sharpe", "mean"):
        raise ValueError(f"statistic must be 'sharpe' or 'mean', got {statistic!r}")
    if expected_block is not None and expected_block < 1:
        raise ValueError("expected_block must be >= 1, or None for the default")
    if returns.shape[1] < 2:
        raise ValueError(
            "romano_wolf_stepdown needs >= 2 candidate columns; for a "
            "single strategy use a plain bootstrap or a permutation test"
        )
    X = returns.to_numpy(dtype=float)
    t, k = X.shape
    if t < 20:
        raise ValueError("need >= 20 return observations per candidate")
    if not np.isfinite(X).all():
        raise ValueError(
            "returns matrix must be fully finite — align the candidate "
            "family to a shared calendar before testing"
        )
    if n_resamples < 100:
        raise ValueError("n_resamples must be >= 100 for a usable p-value")

    rf_per_period = resolve_risk_free_rate(risk_free_rate) / float(periods_per_year)

    def _stat(sample: np.ndarray) -> np.ndarray:
        """Per-column statistic of a T×K sample."""
        if statistic == "mean":
            return np.asarray(sample.mean(axis=0), dtype=float)
        excess = sample - rf_per_period
        sd = excess.std(axis=0, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.asarray(excess.mean(axis=0) / sd, dtype=float)
        out[(sd == 0.0) | (np.ptp(sample, axis=0) == 0)] = np.nan
        return out

    observed = _stat(X)
    degenerate = ~np.isfinite(observed)
    if degenerate.any():
        bad = list(returns.columns[degenerate])
        logger.warning(
            f"[RomanoWolf] {len(bad)} zero-variance/degenerate candidates "
            f"excluded from the stepdown (p = NaN): {bad[:10]}"
        )

    # Joint bootstrap: ONE index sequence per resample for all K columns.
    block = expected_block or max(1, int(round(math.sqrt(t))))
    rng = np.random.default_rng(seed)
    centered = np.empty((n_resamples, k), dtype=float)
    for b in range(n_resamples):
        idx = _stationary_bootstrap_indices(t, rng, block)
        centered[b] = _stat(X[idx]) - observed

    # Naive (single-test) bootstrap p per candidate.
    with np.errstate(invalid="ignore"):
        exceed = centered >= observed[None, :]
    valid = np.isfinite(centered)
    counts = valid.sum(axis=0)
    p_naive = (1.0 + (exceed & valid).sum(axis=0, dtype=float)) / (counts + 1.0)
    p_naive[counts == 0] = np.nan
    p_naive[degenerate] = np.nan

    # Stepdown over the active (non-degenerate) set, best first.
    p_adjusted = np.full(k, np.nan)
    active = [i for i in np.argsort(-observed) if not degenerate[i]]
    remaining = list(active)
    prev = 0.0
    for i in active:
        # Each maximum needs the same joint draw for all remaining hypotheses.
        usable = valid[:, remaining].all(axis=1)
        if not usable.any():
            break
        max_null = centered[usable][:, remaining].max(axis=1)
        p_i = (1.0 + float((max_null >= observed[i]).sum())) / (len(max_null) + 1.0)
        prev = max(prev, p_i)  # enforce monotonicity down the ranking
        p_adjusted[i] = prev
        remaining.remove(i)

    ann = math.sqrt(periods_per_year)
    table = pd.DataFrame(
        {
            "statistic": observed,
            "statistic_annualized": observed * ann if statistic == "sharpe" else np.nan,
            "p_naive": p_naive,
            "p_adjusted": p_adjusted,
        },
        index=returns.columns,
    )
    table = table.sort_values("statistic", ascending=False)
    table["rank"] = range(1, k + 1)

    n_sig = int((table["p_adjusted"] < 0.05).sum())
    logger.info(
        f"[RomanoWolf] {k} candidates, {n_resamples} joint bootstrap "
        f"resamples (block ~{block}): {n_sig} survive FWER 5%"
    )
    return table
