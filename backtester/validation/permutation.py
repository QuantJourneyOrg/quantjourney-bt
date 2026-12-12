# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""
Permutation primitives for Monte Carlo Permutation Tests (MCPT).

Weight-path nulls preserve each row's cross-section but make different
claims about serial structure:

- ``circular_shift_weight_rows`` — roll the complete weight matrix by a
  non-zero offset. This preserves the cyclic sequence of positions,
  holding periods and transitions while breaking calendar alignment.

- ``block_permute_weight_rows`` — permute contiguous blocks of rows.
  Serial persistence is preserved within blocks; only block order and
  block boundaries change.

- ``permute_weight_rows`` — shuffle whole rows of a target-weights frame.
  This preserves the row distribution but destroys persistence, holding
  periods and turnover structure. It is an aggressive sensitivity null,
  not a pure timing test.

- ``permute_bars`` — jointly permute the log-return bars of a price
  frame and rebuild prices. Used by the *bar-permutation* MCPT: the
  permuted market has the same return distribution and the same
  cross-asset correlation, but no exploitable temporal structure.

Every function takes an explicit ``numpy.random.Generator``: the caller
supplies the seed, and this module never picks one.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pandas as pd

WeightNullMethod = Literal["circular_shift", "block_permutation", "row_permutation"]


def _finite_weight_values(weights: pd.DataFrame, *, caller: str) -> np.ndarray:
    values = weights.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{caller} requires a fully finite weights frame; found NaN/inf values")
    if len(weights) < 2:
        raise ValueError(f"{caller} requires at least 2 weight rows")
    return values


def circular_shift_weight_rows(
    weights: pd.DataFrame,
    *,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Roll the complete weight path by a random non-zero offset.

    The same shift is applied to every instrument. Calendar alignment is
    broken while the cyclic ordering of weight rows and transitions is
    retained. The linear backtest boundary still moves, so initial-entry
    turnover can differ; this is why the method preserves *nearly* all
    rather than literally all linear-path turnover.
    """
    values = _finite_weight_values(weights, caller="circular_shift_weight_rows")
    shift = int(rng.integers(1, len(weights)))
    shifted = np.roll(values, shift=shift, axis=0)
    return pd.DataFrame(shifted, index=weights.index, columns=weights.columns)


def block_permute_weight_rows(
    weights: pd.DataFrame,
    *,
    rng: np.random.Generator,
    block_size: int | None = None,
) -> pd.DataFrame:
    """Permute contiguous weight-row blocks while retaining within-block order.

    ``block_size=None`` chooses approximately sqrt(T), capped so that at
    least two blocks exist. An explicit block size must be in [1, T-1].
    """
    values = _finite_weight_values(weights, caller="block_permute_weight_rows")
    n_rows = len(weights)
    if block_size is None:
        block_size = max(1, min(n_rows // 2, int(round(math.sqrt(n_rows)))))
    if block_size < 1 or block_size >= n_rows:
        raise ValueError("block_size must be between 1 and len(weights) - 1")

    blocks = [
        np.arange(start, min(start + block_size, n_rows)) for start in range(0, n_rows, block_size)
    ]
    order = rng.permutation(len(blocks))
    indices = np.concatenate([blocks[int(i)] for i in order])
    return pd.DataFrame(values[indices], index=weights.index, columns=weights.columns)


def permute_weight_rows(
    weights: pd.DataFrame,
    *,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Return a copy of ``weights`` with whole rows shuffled to random dates.

    The index is unchanged and rows move as units, but their serial
    persistence, holding periods, turnover and regime association are
    destroyed. Use this as an aggressive sensitivity test. Prefer
    ``circular_shift_weight_rows`` or ``block_permute_weight_rows`` for
    persistent or cost-aware strategies.

    Args:
        weights: Target-weights frame (dates × instruments). Must be
                 entirely finite.
        rng: Seeded ``numpy.random.Generator``.

    Raises:
        ValueError: if ``weights`` contains non-finite values.
    """
    values = _finite_weight_values(weights, caller="permute_weight_rows")
    perm = rng.permutation(len(weights))
    return pd.DataFrame(values[perm], index=weights.index, columns=weights.columns)


def resample_weight_rows(
    weights: pd.DataFrame,
    *,
    method: WeightNullMethod,
    rng: np.random.Generator,
    block_size: int | None = None,
) -> pd.DataFrame:
    """Apply the requested weight-path null with a shared API."""
    if method == "circular_shift":
        return circular_shift_weight_rows(weights, rng=rng)
    if method == "block_permutation":
        return block_permute_weight_rows(weights, rng=rng, block_size=block_size)
    if method == "row_permutation":
        return permute_weight_rows(weights, rng=rng)
    raise ValueError("method must be 'circular_shift', 'block_permutation' or 'row_permutation'")


def permute_bars(
    prices: pd.DataFrame,
    *,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Jointly permute the log-return bars of a multi-asset price frame.

    Method (Masters-style multivariate bar permutation):

    1. Compute log returns per instrument.
    2. Shuffle return *rows* with ONE shared permutation across all
       columns — cross-asset correlation is preserved exactly (the
       correlation matrix is invariant under joint row permutation).
    3. Rebuild prices by compounding the permuted returns from each
       instrument's first observed price.

    The permuted frame starts and ends at the SAME prices as the
    original (the multiset of returns is unchanged), so total return is
    preserved while any temporal structure (trends, autocorrelation,
    regimes) is destroyed.

    NaN policy (no fabricated values):

    - Leading NaNs (instruments entering the sample late) are allowed;
      only rows where ALL instruments have finite returns take part in
      the shuffle, the ragged head stays in place.
    - Interior NaNs are rejected loudly — forward-fill the price frame
      first (e.g. ``InstrumentData.prepare_prices_for_valuation``)
      rather than letting this function invent bridge prices.

    Args:
        prices: Price frame (dates × instruments), strictly positive
                where observed.
        rng: Seeded ``numpy.random.Generator``.

    Raises:
        ValueError: on non-positive prices or interior NaN gaps.
    """
    values = prices.to_numpy(dtype=float)
    if np.any(values <= 0.0):
        raise ValueError("permute_bars requires strictly positive prices")

    finite = np.isfinite(values)
    for j, col in enumerate(prices.columns):
        col_finite = finite[:, j]
        if not col_finite.any():
            raise ValueError(f"permute_bars: column {col!r} has no finite prices")
        first = int(np.argmax(col_finite))
        if not col_finite[first:].all():
            raise ValueError(
                f"permute_bars: column {col!r} has interior NaN gaps; "
                "forward-fill prices before permuting"
            )

    log_prices = np.log(values)
    log_rets = np.diff(log_prices, axis=0)  # (T-1) × N

    # Shuffle only rows where every instrument has a finite return;
    # ragged-head rows keep their original position.
    shuffleable = np.isfinite(log_rets).all(axis=1)
    idx = np.flatnonzero(shuffleable)
    permuted_rets = log_rets.copy()
    permuted_rets[idx] = log_rets[idx[rng.permutation(len(idx))]]

    rebuilt = log_prices.copy()
    for j in range(values.shape[1]):
        first = int(np.argmax(finite[:, j]))
        # returns feeding row t are permuted_rets[t-1]
        rebuilt[first + 1 :, j] = log_prices[first, j] + np.cumsum(permuted_rets[first:, j])

    out = np.where(finite, np.exp(rebuilt), np.nan)
    return pd.DataFrame(out, index=prices.index, columns=prices.columns)
