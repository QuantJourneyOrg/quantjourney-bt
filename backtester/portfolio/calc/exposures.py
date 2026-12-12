# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""
Exposure analytics: market value, long and short exposure, turnover, participation.

All functions take date x instrument frames and return frames. They do not
read the engine state, so you can use them on the positions of any run:

    from backtester.portfolio.calc.exposures import (
        compute_short_long_exposure,
        compute_turnover,
    )

    units = strategy.portfolio_data.positions
    close = strategy.instruments_data.get_feature("adj_close")
    book = compute_short_long_exposure(close, units)          # Long >= 0, Short <= 0
    traded = compute_turnover(units, list(units.columns), prices=close, add_total=True)

Read the notes on each function: ``compute_exposures`` aligns rows by
position, ``compute_turnover`` without prices returns a 0/1 flag, and the
participation helpers return scaled or unscaled ratios exactly as written.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_exposures(prices_adj_close: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    """Market value per instrument and date: units times price.

    Columns of ``units`` are matched to the price columns by label (a missing
    instrument gives NaN). Rows are matched by position, not by date: pass two
    frames with the same index in the same order. The result uses the price
    index and columns.
    """
    units_aligned = units.reindex(columns=prices_adj_close.columns)
    values = units_aligned.to_numpy() * prices_adj_close.to_numpy()
    return pd.DataFrame(values, index=prices_adj_close.index, columns=prices_adj_close.columns)


def compute_short_long_exposure(
    prices_adj_close: pd.DataFrame, units: pd.DataFrame
) -> pd.DataFrame:
    """Sum of long and of short market value per date.

    ``Long`` is the sum of units times price over positive positions (zero or
    more). ``Short`` is the same sum over negative positions, so it is zero or
    negative. Frames are aligned by label; cells present in only one input
    are skipped in the sums. A held position with a NaN price is skipped
    too, so the sums can understate the exposure without a warning.
    """
    long_exposure = (units.where(units > 0, 0.0)) * prices_adj_close
    short_exposure = (units.where(units < 0, 0.0)) * prices_adj_close
    return pd.DataFrame({"Long": long_exposure.sum(axis=1), "Short": short_exposure.sum(axis=1)})


def compute_turnover(
    units: pd.DataFrame,
    instruments: list[str],
    add_total: bool = False,
    prices: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute daily turnover per instrument.

    When *prices* is provided the result is the traded value per day,
    ``abs(delta_units) × price``: buys and sells both count, in the currency
    of the prices. Without prices the result is a 0/1 flag that says only
    whether the position changed on that row, not by how much.

    Details that matter when you read the result:

    - ``delta_units`` is the change from the previous row. The first row has
      no previous row: with prices it is NaN (an opening position is not
      counted), and without prices it is 1.0 for every column.
    - Without prices any nonzero change gives 1.0, also a change of 1e-12
      units, and so does a missing value.
    - Prices are forward-filled after they are aligned to the units. If the
      price index does not match the units index (for example time zones),
      every traded value is NaN and ``Total`` is 0.0.
    - ``instruments`` selects columns only when ``units`` has MultiIndex
      columns (first level). For flat columns it is ignored.
    - Non-numeric columns are dropped. ``add_total`` appends a ``Total``
      column, the row sum with NaN skipped.
    """
    if isinstance(units.columns, pd.MultiIndex):
        instrument_cols = [col for col in units.columns if col[0] in instruments]
        units = units[instrument_cols]
    numeric_units = units.select_dtypes(include=[float, int])
    position_changes = numeric_units.diff().abs()

    if prices is not None:
        # Dollar turnover: |delta_units| × price
        price_al = prices.reindex(columns=numeric_units.columns, index=numeric_units.index)
        turnover = position_changes * price_al.ffill()
    else:
        # Without prices: 1.0 where the units changed, else 0.0
        turnover = (position_changes != 0).astype(float)

    if add_total:
        turnover["Total"] = turnover.sum(axis=1)
    return turnover


def market_cap_participation(
    units: pd.DataFrame,
    prices: pd.DataFrame,
    market_cap: pd.DataFrame,
    *,
    trade_value: float = 100_000_000,
) -> pd.DataFrame:
    """``trade_value`` times position value divided by market capitalization.

    The result is ``trade_value * units * prices / market_cap``. With
    ``units * prices`` in currency and ``trade_value=1`` it is the fraction of
    the company that the position holds. With the default ``trade_value`` of
    100,000,000 it is that fraction times 1e8, not a rate. A market cap of
    zero gives NaN. ``market_cap`` is reindexed to the dates of
    ``units * prices`` without a forward fill: a missing date gives NaN.
    """
    exposure = units * prices
    market_cap_al = market_cap.reindex(exposure.index).replace(0.0, np.nan)
    return trade_value * exposure.divide(market_cap_al)


def volume_participation(
    traded_units: pd.DataFrame,
    volumes: pd.DataFrame,
    *,
    trade_value: float | None = None,
) -> pd.DataFrame:
    """Trade participation rate: traded shares/contracts divided by volume.

    ``traded_units`` must be in the same unit as ``volumes`` and should be
    absolute (a negative input gives a negative rate). Non-numeric values and
    zero volume give NaN, also when nothing traded. ``trade_value`` is
    accepted and ignored: it does not change the result.
    """
    to: pd.DataFrame = traded_units.apply(pd.to_numeric, errors="coerce")
    vol: pd.DataFrame = volumes.apply(pd.to_numeric, errors="coerce").replace(0.0, np.nan)
    return to / vol
