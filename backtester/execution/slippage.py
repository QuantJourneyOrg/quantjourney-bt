"""
Slippage Models — pluggable fill-price adjustments.

All models implement the ``SlippageModel`` protocol:

    def compute(self, price: float, quantity: float, side: OrderSide,
                bar: BarData) -> float:
        '''Return the slipped fill price.'''

Available models:
    NoSlippage         — fill at theoretical price (default)
    FixedBpsSlippage   — constant basis-point spread
    VolatilitySlippage — spread proportional to bar range / close
    MarketImpactSlippage — Almgren-style sqrt(participation) model

Copyright (c) 2026 QuantJourney.
Licensed under the Apache License 2.0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from backtester.execution.order_types import BarData, OrderSide

# ── Protocol ───────────────────────────────────────────────────────────


@runtime_checkable
class SlippageModel(Protocol):
    """Protocol for slippage models."""

    def compute(
        self,
        price: float,
        quantity: float,
        side: OrderSide,
        bar: BarData,
    ) -> float:
        """Return adjusted fill price after slippage."""
        ...


# ── Implementations ───────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class NoSlippage:
    """No slippage — fill at theoretical price."""

    def compute(
        self,
        price: float,
        quantity: float,
        side: OrderSide,
        bar: BarData,
    ) -> float:
        return price


@dataclass(frozen=True, slots=True)
class FixedBpsSlippage:
    """
    Constant basis-point slippage.

    Args:
        bps: half-spread in basis points (e.g. 5.0 = 0.05% one-way).
             Buys pay price * (1 + bps/10_000), sells receive price * (1 - bps/10_000).
    """

    bps: float = 5.0

    def __post_init__(self) -> None:
        if any(not math.isfinite(x) or x < 0 for x in (self.bps,)):
            raise ValueError("Invalid FixedBpsSlippage parameter")

    def compute(
        self,
        price: float,
        quantity: float,
        side: OrderSide,
        bar: BarData,
    ) -> float:
        spread = abs(price) * self.bps / 10_000
        return price + spread if side == OrderSide.BUY else price - spread


@dataclass(frozen=True, slots=True)
class VolatilitySlippage:
    """
    Slippage proportional to an observable bar range.

    spread = price × vol_factor × (high - low) / close

    Useful for illiquid instruments where spread widens with volatility.
    ``FillEngine`` supplies the previous completed bar for opening fills and
    the current completed bar for closing fills, so this model does not read
    the future high, low or close of an opening-fill bar.
    """

    vol_factor: float = 0.1

    def __post_init__(self) -> None:
        if any(not math.isfinite(x) or x < 0 for x in (self.vol_factor,)):
            raise ValueError("Invalid VolatilitySlippage parameter")

    def compute(
        self,
        price: float,
        quantity: float,
        side: OrderSide,
        bar: BarData,
    ) -> float:
        if bar.close == 0:
            return price
        bar_range = abs(bar.high - bar.low) / abs(bar.close)
        spread = abs(price) * self.vol_factor * bar_range
        return price + spread if side == OrderSide.BUY else price - spread


@dataclass(frozen=True, slots=True)
class MarketImpactSlippage:
    """
    Almgren-style market impact: cost ∝ σ × √(Q / ADV).

    Args:
        sigma_daily: estimated daily volatility (e.g. 0.02 = 2%)
        adv:         average daily volume in shares
        eta:         temporary impact coefficient (default 0.1)

    Impact = price × eta × sigma × √(quantity / adv)
    """

    sigma_daily: float = 0.02
    adv: float = 1_000_000.0
    eta: float = 0.1

    def __post_init__(self) -> None:
        if any(
            not math.isfinite(x) or x < 0
            for x in (
                self.sigma_daily,
                self.adv,
                self.eta,
            )
        ):
            raise ValueError("Invalid MarketImpactSlippage parameter")
        if self.adv == 0:
            raise ValueError("ADV must be positive")

    def compute(
        self,
        price: float,
        quantity: float,
        side: OrderSide,
        bar: BarData,
    ) -> float:
        participation = abs(quantity) / max(self.adv, 1.0)
        impact = abs(price) * self.eta * self.sigma_daily * math.sqrt(participation)
        return price + impact if side == OrderSide.BUY else price - impact
