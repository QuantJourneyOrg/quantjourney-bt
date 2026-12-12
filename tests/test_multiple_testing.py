# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Romano-Wolf stepdown for a family of strategy return series."""

import inspect

import numpy as np
import pandas as pd
import pytest

from backtester.validation import romano_wolf_stepdown


def _family(n: int, k: int, seed: int, real: tuple[int, ...] = ()) -> pd.DataFrame:
    """K noise strategies; columns listed in `real` get a true positive drift."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0, 0.01, size=(n, k))
    for j in real:
        base[:, j] += 0.0015
    index = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame(base, index=index, columns=[f"s{j}" for j in range(k)])


def test_seed_is_required() -> None:
    parameter = inspect.signature(romano_wolf_stepdown).parameters["seed"]
    assert parameter.default is inspect.Parameter.empty
    with pytest.raises(TypeError):
        romano_wolf_stepdown(_family(100, 3, seed=1))  # type: ignore[call-arg]  # no seed on purpose


def test_no_false_positives_on_pure_noise() -> None:
    table = romano_wolf_stepdown(_family(1000, 20, seed=41), n_resamples=400, seed=5)
    assert (table["p_adjusted"] >= 0.05).all()
    assert (table["p_naive"] <= table["p_adjusted"] + 1e-12).all()


def test_finds_real_strategy_among_noise() -> None:
    table = romano_wolf_stepdown(_family(1000, 20, seed=42, real=(3,)), n_resamples=400, seed=5)
    assert table.loc["s3", "p_adjusted"] < 0.05
    assert table.loc["s3", "rank"] == 1
    assert (table.drop(index="s3")["p_adjusted"] >= 0.05).all()


def test_monotone_and_deterministic() -> None:
    family = _family(600, 8, seed=43, real=(0, 1))
    first = romano_wolf_stepdown(family, n_resamples=300, seed=9)
    second = romano_wolf_stepdown(family, n_resamples=300, seed=9)
    pd.testing.assert_frame_equal(first, second)
    assert first.sort_values("rank")["p_adjusted"].is_monotonic_increasing


def test_identical_columns_get_identical_pvalues() -> None:
    family = _family(600, 4, seed=44, real=(0,))
    family["s0_clone"] = family["s0"]
    table = romano_wolf_stepdown(family, n_resamples=300, seed=9)
    assert table.loc["s0", "p_adjusted"] == pytest.approx(
        table.loc["s0_clone", "p_adjusted"], abs=1 / 300
    )


def test_zero_variance_candidate_gets_nan_not_a_p_value() -> None:
    family = _family(300, 3, seed=46)
    family["flat"] = 0.0
    table = romano_wolf_stepdown(family, n_resamples=200, seed=3)
    assert np.isnan(table.loc["flat", "p_adjusted"])
    assert np.isnan(table.loc["flat", "p_naive"])
    assert table.drop(index="flat")["p_adjusted"].notna().all()


def test_input_validation() -> None:
    family = _family(600, 4, seed=45)
    with pytest.raises(ValueError, match="candidate columns"):
        romano_wolf_stepdown(family[["s0"]], seed=1)
    gappy = family.copy()
    gappy.iloc[10, 2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        romano_wolf_stepdown(gappy, seed=1)
    with pytest.raises(ValueError, match="n_resamples"):
        romano_wolf_stepdown(family, n_resamples=50, seed=1)
    with pytest.raises(ValueError, match="20 return observations"):
        romano_wolf_stepdown(family.iloc[:10], seed=1)


@pytest.mark.parametrize("seed", [None, True, 1.5, "1"])
def test_seed_must_be_an_integer(seed: object) -> None:
    # None would let NumPy draw a seed from the operating system.
    with pytest.raises(TypeError, match="seed must be an integer"):
        romano_wolf_stepdown(_family(100, 3, seed=1), n_resamples=100, seed=seed)  # type: ignore[arg-type]
    romano_wolf_stepdown(_family(100, 3, seed=1), n_resamples=100, seed=np.int64(3))


def test_statistic_and_block_are_validated() -> None:
    family = _family(100, 3, seed=1)
    with pytest.raises(ValueError, match="statistic"):
        romano_wolf_stepdown(family, statistic="sharp", seed=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="expected_block"):
        romano_wolf_stepdown(family, expected_block=0, seed=1)
