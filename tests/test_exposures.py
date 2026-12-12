# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Exposure, turnover and participation analytics on hand-computed frames."""

import numpy as np
import pandas as pd
import pytest

from backtester.portfolio.calc.exposures import (
    compute_exposures,
    compute_short_long_exposure,
    compute_turnover,
    market_cap_participation,
    volume_participation,
)

IDX = pd.date_range("2024-01-01", periods=4)


def test_position_values_are_units_times_price() -> None:
    idx = IDX[:3]
    prices = pd.DataFrame({"A": [100.0, 110.0, 121.0]}, index=idx)
    units = pd.DataFrame({"A": [10.0, 10.0, 10.0]}, index=idx)

    values = compute_exposures(prices, units)

    assert values["A"].tolist() == pytest.approx([1_000.0, 1_100.0, 1_210.0])


def test_exposures_match_columns_by_label() -> None:
    prices = pd.DataFrame({"A": [10.0, 20.0], "B": [5.0, 4.0]}, index=IDX[:2])
    units = pd.DataFrame({"B": [3.0, -1.0]}, index=IDX[:2])  # no column A

    values = compute_exposures(prices, units)

    assert list(values.columns) == ["A", "B"]
    assert values["A"].isna().all()
    assert values["B"].tolist() == pytest.approx([15.0, -4.0])


def test_exposures_match_rows_by_position_not_by_date() -> None:
    prices = pd.DataFrame({"A": [10.0, 20.0]}, index=IDX[:2])
    units = pd.DataFrame({"A": [1.0, 2.0]}, index=IDX[2:])  # other dates, same length

    values = compute_exposures(prices, units)

    assert values.index.equals(prices.index)
    assert values["A"].tolist() == pytest.approx([10.0, 40.0])


def test_long_and_short_exposure_hand_computed() -> None:
    prices = pd.DataFrame({"A": [10.0, 20.0], "B": [50.0, 25.0]}, index=IDX[:2])
    units = pd.DataFrame({"A": [10.0, -5.0], "B": [-2.0, 8.0]}, index=IDX[:2])

    book = compute_short_long_exposure(prices, units)

    assert list(book.columns) == ["Long", "Short"]
    assert book["Long"].tolist() == pytest.approx([100.0, 200.0])
    assert book["Short"].tolist() == pytest.approx([-100.0, -100.0])  # signed


def test_turnover_with_prices_is_traded_value() -> None:
    units = pd.DataFrame({"A": [0.0, 10.0, 10.0, 4.0], "B": [5.0, 5.0, 0.0, 0.0]}, index=IDX)
    prices = pd.DataFrame({"A": [5.0, 6.0, 7.0, 8.0], "B": [2.0, 2.0, 3.0, 3.0]}, index=IDX)

    traded = compute_turnover(units, ["A", "B"], add_total=True, prices=prices)

    # |10 - 0| x 6 = 60; |4 - 10| x 8 = 48; |0 - 5| x 3 = 15. The first row has no change.
    assert np.isnan(traded["A"].iloc[0]) and np.isnan(traded["B"].iloc[0])
    assert traded["A"].iloc[1:].tolist() == pytest.approx([60.0, 0.0, 48.0])
    assert traded["B"].iloc[1:].tolist() == pytest.approx([0.0, 15.0, 0.0])
    assert traded["Total"].tolist() == pytest.approx([0.0, 60.0, 15.0, 48.0])


def test_turnover_with_prices_does_not_count_an_opening_position() -> None:
    units = pd.DataFrame({"A": [7.0, 7.0]}, index=IDX[:2])
    prices = pd.DataFrame({"A": [10.0, 10.0]}, index=IDX[:2])

    traded = compute_turnover(units, ["A"], add_total=True, prices=prices)

    assert np.isnan(traded["A"].iloc[0])
    assert traded["Total"].tolist() == pytest.approx([0.0, 0.0])


def test_turnover_forward_fills_missing_prices() -> None:
    units = pd.DataFrame({"A": [0.0, 10.0, 12.0]}, index=IDX[:3])
    prices = pd.DataFrame({"A": [5.0, 6.0, np.nan]}, index=IDX[:3])

    traded = compute_turnover(units, ["A"], prices=prices)

    assert traded["A"].iloc[2] == pytest.approx(2.0 * 6.0)


def test_turnover_without_prices_is_only_a_changed_flag() -> None:
    units = pd.DataFrame({"A": [0.0, 10.0, 10.0, 10.0 + 1e-12]}, index=IDX)

    flag = compute_turnover(units, ["A"])

    # The first row has no previous position and is flagged; size does not matter.
    assert flag["A"].tolist() == [1.0, 1.0, 0.0, 1.0]


def test_turnover_flag_marks_missing_units_as_changed() -> None:
    units = pd.DataFrame({"A": [5.0, 5.0, np.nan, 5.0]}, index=IDX)

    flag = compute_turnover(units, ["A"])

    assert flag["A"].tolist() == [1.0, 0.0, 1.0, 1.0]


def test_turnover_instruments_select_only_multiindex_columns() -> None:
    flat = pd.DataFrame({"A": [0.0, 1.0], "B": [0.0, 2.0]}, index=IDX[:2])
    assert list(compute_turnover(flat, ["A"]).columns) == ["A", "B"]

    columns = pd.MultiIndex.from_tuples([("A", "units"), ("B", "units")])
    nested = pd.DataFrame([[0.0, 0.0], [1.0, 2.0]], index=IDX[:2], columns=columns)
    assert list(compute_turnover(nested, ["A"]).columns) == [("A", "units")]


def test_market_cap_participation_scales_by_trade_value() -> None:
    units = pd.DataFrame({"A": [1_000.0, 1_000.0]}, index=IDX[:2])
    prices = pd.DataFrame({"A": [50.0, 50.0]}, index=IDX[:2])
    market_cap = pd.DataFrame({"A": [1e9, 0.0]}, index=IDX[:2])

    share = market_cap_participation(units, prices, market_cap, trade_value=1.0)
    default = market_cap_participation(units, prices, market_cap)

    assert share["A"].iloc[0] == pytest.approx(50_000.0 / 1e9)  # 0.005% of the company
    assert default["A"].iloc[0] == pytest.approx(5e-5 * 1e8)  # not a rate
    assert np.isnan(share["A"].iloc[1])  # zero market cap


def test_volume_participation_from_traded_units() -> None:
    idx = IDX[:3]
    units = pd.DataFrame({"A": [0.0, 10.0, 15.0]}, index=idx)
    volumes = pd.DataFrame({"A": [100.0, 100.0, 100.0]}, index=idx)
    traded = units.diff().abs().fillna(0.0)

    participation = volume_participation(traded, volumes)

    assert participation["A"].tolist() == pytest.approx([0.0, 0.10, 0.05])


def test_volume_participation_ignores_trade_value() -> None:
    traded = pd.DataFrame({"A": [10.0, 5.0]}, index=IDX[:2])
    volumes = pd.DataFrame({"A": [100.0, 200.0]}, index=IDX[:2])

    plain = volume_participation(traded, volumes)
    with_value = volume_participation(traded, volumes, trade_value=1e6)

    pd.testing.assert_frame_equal(plain, with_value)


def test_volume_participation_zero_or_bad_volume_gives_nan() -> None:
    traded = pd.DataFrame({"A": [0.0, 5.0, 5.0]}, index=IDX[:3])
    volumes = pd.DataFrame({"A": [0.0, "n/a", 50.0]}, index=IDX[:3])

    participation = volume_participation(traded, volumes)

    assert np.isnan(participation["A"].iloc[0])  # nothing traded, still NaN
    assert np.isnan(participation["A"].iloc[1])
    assert participation["A"].iloc[2] == pytest.approx(0.10)
