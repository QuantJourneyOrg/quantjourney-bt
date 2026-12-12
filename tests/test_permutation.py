# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Permutation primitives behind the Monte Carlo permutation test."""

import numpy as np
import pandas as pd
import pytest

from backtester.validation import (
    block_permute_weight_rows,
    circular_shift_weight_rows,
    permute_bars,
    permute_weight_rows,
    resample_weight_rows,
)


def _dates(n: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2020-01-01", periods=n, tz="UTC")


def _random_walk_prices(n: int, cols: list[str], seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0003, 0.01, size=(n, len(cols)))
    prices = 100.0 * np.exp(np.cumsum(rets, axis=0))
    return pd.DataFrame(prices, index=_dates(n), columns=cols)


def test_permute_weight_rows_preserves_rows_and_index() -> None:
    rng = np.random.default_rng(7)
    w = pd.DataFrame(rng.random((100, 3)), index=_dates(100), columns=["A", "B", "C"])
    out = permute_weight_rows(w, rng=np.random.default_rng(1))

    assert out.index.equals(w.index)
    assert list(out.columns) == list(w.columns)
    # Whole rows moved as units: the multiset of rows is unchanged.
    assert {tuple(r) for r in w.to_numpy()} == {tuple(r) for r in out.to_numpy()}
    assert not np.array_equal(out.to_numpy(), w.to_numpy())


def test_permute_weight_rows_deterministic_under_seed() -> None:
    w = pd.DataFrame(np.random.default_rng(0).random((50, 2)), index=_dates(50), columns=["A", "B"])
    a = permute_weight_rows(w, rng=np.random.default_rng(42))
    b = permute_weight_rows(w, rng=np.random.default_rng(42))
    pd.testing.assert_frame_equal(a, b)


def test_permute_weight_rows_rejects_nan() -> None:
    w = pd.DataFrame(np.ones((10, 2)), index=_dates(10), columns=["A", "B"])
    w.iloc[3, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        permute_weight_rows(w, rng=np.random.default_rng(0))


def test_circular_shift_preserves_cyclic_transition_multiset() -> None:
    w = pd.DataFrame(
        np.arange(60, dtype=float).reshape(20, 3), index=_dates(20), columns=list("ABC")
    )
    out = circular_shift_weight_rows(w, rng=np.random.default_rng(4))

    def cyclic_transitions(frame: pd.DataFrame) -> list[tuple[float, ...]]:
        values = frame.to_numpy()
        return sorted(tuple(row) for row in values - np.roll(values, 1, axis=0))

    assert cyclic_transitions(out) == cyclic_transitions(w)
    assert not out.equals(w)


def test_block_permutation_preserves_within_block_order() -> None:
    w = pd.DataFrame(
        np.arange(100, dtype=float).reshape(50, 2), index=_dates(50), columns=["A", "B"]
    )
    out = block_permute_weight_rows(w, rng=np.random.default_rng(5), block_size=5)
    original_pairs = {(tuple(w.iloc[i]), tuple(w.iloc[i + 1])) for i in range(len(w) - 1)}
    retained = sum(
        (tuple(out.iloc[i]), tuple(out.iloc[i + 1])) in original_pairs for i in range(len(out) - 1)
    )
    assert retained >= 40  # ten blocks retain four internal links each


def test_block_permutation_rejects_bad_block_size() -> None:
    w = pd.DataFrame(np.ones((10, 1)), index=_dates(10), columns=["A"])
    with pytest.raises(ValueError, match="block_size"):
        block_permute_weight_rows(w, rng=np.random.default_rng(0), block_size=10)


def test_weight_path_nulls_are_deterministic_under_seed() -> None:
    w = pd.DataFrame(np.arange(80).reshape(40, 2), index=_dates(40), columns=["A", "B"])
    for fn in (circular_shift_weight_rows, block_permute_weight_rows):
        a = fn(w, rng=np.random.default_rng(17))
        b = fn(w, rng=np.random.default_rng(17))
        pd.testing.assert_frame_equal(a, b)


def test_resample_weight_rows_dispatches_and_rejects_unknown_method() -> None:
    w = pd.DataFrame(
        np.arange(40, dtype=float).reshape(20, 2), index=_dates(20), columns=["A", "B"]
    )
    shifted = resample_weight_rows(w, method="circular_shift", rng=np.random.default_rng(3))
    pd.testing.assert_frame_equal(
        shifted, circular_shift_weight_rows(w, rng=np.random.default_rng(3))
    )
    with pytest.raises(ValueError, match="method"):
        resample_weight_rows(w, method="shuffle_everything", rng=np.random.default_rng(3))  # type: ignore[arg-type]  # invalid on purpose


def test_permute_bars_preserves_endpoints_and_return_multiset() -> None:
    prices = _random_walk_prices(300, ["A", "B"])
    out = permute_bars(prices, rng=np.random.default_rng(11))

    np.testing.assert_allclose(out.iloc[0], prices.iloc[0], rtol=1e-10)
    np.testing.assert_allclose(out.iloc[-1], prices.iloc[-1], rtol=1e-9)
    orig_rets = np.sort(np.diff(np.log(prices.to_numpy()), axis=0), axis=0)
    perm_rets = np.sort(np.diff(np.log(out.to_numpy()), axis=0), axis=0)
    np.testing.assert_allclose(perm_rets, orig_rets, rtol=1e-9)


def test_permute_bars_preserves_cross_correlation() -> None:
    prices = _random_walk_prices(500, ["A", "B", "C"])
    out = permute_bars(prices, rng=np.random.default_rng(5))
    orig_corr = np.log(prices).diff().corr().to_numpy()
    perm_corr = np.log(out).diff().corr().to_numpy()
    # Joint row permutation leaves the correlation matrix identical.
    np.testing.assert_allclose(perm_corr, orig_corr, atol=1e-12)


def test_permute_bars_keeps_ragged_head_in_place() -> None:
    prices = _random_walk_prices(200, ["A", "B"])
    prices.iloc[:30, 1] = np.nan  # B enters the sample late
    out = permute_bars(prices, rng=np.random.default_rng(2))
    assert out.iloc[:30]["B"].isna().all()
    assert out["A"].notna().all()
    np.testing.assert_allclose(out.iloc[-1], prices.iloc[-1], rtol=1e-9)


def test_permute_bars_rejects_interior_nan_and_nonpositive() -> None:
    prices = _random_walk_prices(50, ["A"])
    gappy = prices.copy()
    gappy.iloc[20] = np.nan
    with pytest.raises(ValueError, match="interior NaN"):
        permute_bars(gappy, rng=np.random.default_rng(0))

    negative = prices.copy()
    negative.iloc[10] = -1.0
    with pytest.raises(ValueError, match="positive"):
        permute_bars(negative, rng=np.random.default_rng(0))
