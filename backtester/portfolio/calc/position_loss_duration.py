# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Duration below the remaining position's commission-adjusted entry basis."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date as Date
from datetime import datetime
from decimal import Decimal

import numpy as np
import pandas as pd

from backtester.execution.order_types import Fill, OrderSide

_COLUMNS = [
    "instrument",
    "direction",
    "entry",
    "exit",
    "open_at_end",
    "observed_sessions",
    "missing_sessions",
    "loss_sessions",
    "longest_loss_streak",
]


def position_loss_duration(
    fills: Sequence[Fill], closes: pd.DataFrame, units_per_contract: Mapping[str, float]
) -> pd.DataFrame:
    """Summarize flat-to-flat or sign-reversing episodes at the session close."""
    if (
        closes.empty
        or not isinstance(closes.index, pd.DatetimeIndex)
        or not closes.index.is_monotonic_increasing
        or not closes.index.normalize().is_unique
        or closes.index.hasnans
        or not closes.columns.is_unique
    ):
        raise ValueError("supply one ordered close per session and instrument")
    grouped: dict[str, dict[pd.Timestamp, list[Fill]]] = defaultdict(lambda: defaultdict(list))
    for fill in fills:
        if not isinstance(fill.timestamp, (datetime, Date, str, np.datetime64)):
            raise ValueError("fill requires a dated execution")
        date = pd.Timestamp(fill.timestamp)
        if date not in closes.index or fill.instrument not in closes:
            raise ValueError("fill outside the supplied close-price panel")
        grouped[fill.instrument][date].append(fill)
    episodes = []
    for instrument, daily in grouped.items():
        episodes.extend(
            _instrument_episodes(
                instrument, daily, closes[instrument], units_per_contract[instrument]
            )
        )
    return pd.DataFrame(episodes, columns=_COLUMNS)


def _instrument_episodes(
    instrument: str, daily: Mapping[pd.Timestamp, list[Fill]], marks: pd.Series, units: float
) -> list[list[object]]:
    episodes: list[list[object]] = []
    scale = Decimal(str(units))
    if not scale.is_finite() or scale <= 0:
        raise ValueError("units per contract must be positive")
    quantity = Decimal(0)
    basis = Decimal(0)
    start = None
    observed = missing = losses = streak = longest = 0

    def record(end: pd.Timestamp | None) -> None:
        episodes.append(
            [
                instrument,
                "long" if quantity > 0 else "short",
                start,
                end,
                end is None,
                observed,
                missing,
                losses,
                longest,
            ]
        )

    for date, close in zip(pd.DatetimeIndex(marks.index), marks.to_numpy(), strict=True):
        for fill in daily.get(date, []):
            size = Decimal(str(fill.quantity)) * scale
            price = Decimal(str(fill.fill_price))
            fee = Decimal(str(fill.commission))
            if not all(x.is_finite() for x in (size, price, fee)) or size <= 0 or price <= 0:
                raise ValueError("invalid executed quantity, fill price or commission")
            sign = 1 if fill.side == OrderSide.BUY else -1
            delta = sign * size
            after = quantity + delta
            if quantity and abs(after) <= Decimal("1e-12") * scale:
                after = Decimal(0)
            flipped = quantity * after < 0
            if quantity and (after == 0 or flipped):
                record(date)
            if after and (quantity == 0 or flipped):
                start = date
                observed = missing = losses = streak = longest = 0
                basis = price + sign * fee / size
            elif quantity * delta > 0:
                basis = (abs(quantity) * basis + size * price + sign * fee) / abs(after)
            quantity = after
        if quantity == 0:
            continue
        if pd.isna(close) or not np.isfinite(close) or close <= 0:
            missing += 1
            streak = 0
            continue
        observed += 1
        if quantity * (Decimal(str(close)) - basis) < 0:
            losses += 1
            streak += 1
            longest = max(longest, streak)
        else:
            streak = 0
    if quantity:
        record(None)
    return episodes
