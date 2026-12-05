# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Interest on free cash in a fully funded equity portfolio."""

from decimal import Decimal

import numpy as np
import pandas as pd


def annual_cash_rate(value: float) -> Decimal:
    rate = Decimal(str(value))
    if not rate.is_finite() or rate < 0:
        raise ValueError("cash_yield_annual must be finite and non-negative")
    return rate


def cash_period_returns(index: pd.Index, rate: Decimal) -> pd.Series:
    """ACT/365 Fixed, simple interest over each interval between UTC session dates."""
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("cash yield requires a DatetimeIndex")
    dates = index
    if dates.tz is not None:
        dates = dates.tz_convert("UTC")
    days = dates.normalize().to_series().diff().dt.days
    if not dates.is_unique or dates.hasnans or (days.iloc[1:] <= 0).any():
        raise ValueError("cash yield requires ordered, distinct daily sessions")
    return pd.Series([float(rate * int(day) / 365) for day in days.fillna(0)], index=index)


def validate_cash_book(weights: pd.DataFrame) -> None:
    values = weights.to_numpy(dtype=float)
    if (
        not np.isfinite(values).all()
        or (values < -1e-12).any()
        or (values.sum(axis=1) > 1 + 1e-12).any()
    ):
        raise ValueError("cash yield requires fully funded long-only equity weights")
