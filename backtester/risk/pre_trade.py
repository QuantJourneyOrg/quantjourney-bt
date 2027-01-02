"""Pre-trade order validation and portfolio-limit checks.

The default configuration is deliberately pass-through for backward
compatibility. Institutional limits become active only when explicitly
configured because leverage and margin rules depend on account and venue.

Copyright (c) 2026 QuantJourney.
Licensed under the Apache License 2.0.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from backtester.execution.contract_spec import AssetClass, ContractSpec
from backtester.execution.order_types import Order, OrderSide
from backtester.portfolio.accounting.ledger import PortfolioSnapshot

ContractSpecResolver = Callable[[str], ContractSpec]


@dataclass(frozen=True)
class PreTradeDecision:
    """Decision and projected portfolio state for one proposed order."""

    approved: bool
    reason: str | None
    projected_margin: float
    projected_buying_power: float
    projected_gross_leverage: float


@dataclass(frozen=True)
class PreTradeResult:
    """Batch pre-trade result preserving input order and audit reasons."""

    approved_orders: tuple[Order, ...]
    rejected_orders: tuple[Order, ...]
    decisions: tuple[PreTradeDecision, ...]


class PreTradeRisk:
    """Configurable checks applied immediately before order submission.

    Parameters are opt-in. With default values the class validates projections
    but does not impose a universal account leverage policy.
    """

    def __init__(
        self,
        *,
        max_margin_utilization: float | None = None,
        max_gross_leverage: float | None = None,
        allow_short: bool = True,
        reserve_pending_orders: bool | None = None,
        tolerance: float = 1e-9,
    ) -> None:
        for name, value in (
            ("max_margin_utilization", max_margin_utilization),
            ("max_gross_leverage", max_gross_leverage),
            ("tolerance", tolerance),
        ):
            if value is not None and (
                isinstance(value, bool) or not np.isfinite(value) or value < 0
            ):
                raise ValueError(f"{name} must be finite and non-negative")
        self.max_margin_utilization = max_margin_utilization
        self.max_gross_leverage = max_gross_leverage
        self.max_position_size: float | None = None
        self.allow_short = bool(allow_short)
        self._reserve_explicit = reserve_pending_orders is not None
        self.reserve_pending_orders = (
            max_margin_utilization is not None
            if reserve_pending_orders is None
            else bool(reserve_pending_orders)
        )
        self.tolerance = float(tolerance)

    def funding_profile(self) -> dict[str, object]:
        """Describe configured order controls without implying a cash-only account."""
        capped = self.max_margin_utilization is not None or self.max_gross_leverage is not None
        return {
            "profile": "limited" if capped else "uncapped",
            "max_margin_utilization": self.max_margin_utilization,
            "max_gross_leverage": self.max_gross_leverage,
            "max_position_size": self.max_position_size,
            "allow_short": self.allow_short,
            "reserve_pending_orders": self.reserve_pending_orders,
            "financing_model": "none",
            "borrow_model": "none",
        }

    @property
    def is_passthrough(self) -> bool:
        """Whether no portfolio limit can reject a finite order."""
        return (
            self.max_margin_utilization is None
            and self.max_gross_leverage is None
            and self.max_position_size is None
            and self.allow_short
        )

    def evaluate(
        self,
        order: Order,
        *,
        portfolio: PortfolioSnapshot,
        contract_spec_resolver: ContractSpecResolver,
        pending_orders: Sequence[Order] = (),
    ) -> PreTradeDecision:
        """Evaluate one order against projected positions and collateral."""
        quantity = float(order.remaining_qty)
        if not np.isfinite(quantity) or quantity <= 0.0:
            return self._reject("order quantity must be finite and positive")

        positions = {
            str(instrument): float(value) for instrument, value in portfolio.positions.items()
        }
        if not all(np.isfinite(v) for v in positions.values()):
            return self._reject("nonfinite position")
        held = positions.get(order.instrument, 0.0)
        delta = quantity if order.side == OrderSide.BUY else -quantity
        reducing = held * delta < 0 and quantity <= abs(held)
        if not reducing and (
            not np.isfinite(portfolio.nav) or portfolio.nav <= 0 or not np.isfinite(portfolio.cash)
        ):
            return self._reject("invalid portfolio equity or cash")
        self._apply_order_delta(positions, order)
        if self.reserve_pending_orders:
            # Unfilled sales never supply collateral. Exclusive legs reserve their worst exposure.
            groups: dict[tuple[str, str], list[Order]] = {}
            for pending in pending_orders:
                if not pending.is_active or pending.order_id == order.order_id:
                    continue
                if pending.oco_pair_id and pending.oco_pair_id == order.oco_pair_id:
                    continue
                groups.setdefault(
                    (pending.instrument, pending.oco_pair_id or pending.order_id), []
                ).append(pending)
            # Include the candidate even if no pending order ever executes.
            bounds: dict[str, tuple[float, float]] = {}
            for (symbol, _), legs in groups.items():
                current = positions.get(symbol, 0.0)
                lower, upper = bounds.get(symbol, (current, current))
                changes = [0.0]
                for leg in legs:
                    if not np.isfinite(leg.remaining_qty) or leg.remaining_qty <= 0:
                        return self._reject("invalid pending quantity")
                    changes.append(
                        leg.remaining_qty if leg.side == OrderSide.BUY else -leg.remaining_qty
                    )
                bounds[symbol] = lower + min(changes), upper + max(changes)
            for symbol, extremes in bounds.items():
                positions[symbol] = max(extremes, key=abs)
        if not self.allow_short and held + delta < -self.tolerance and not reducing:
            return self._reject(f"short positions are disabled for {order.instrument}")
        projected_quantity = positions.get(order.instrument, 0.0)
        if not self.allow_short and projected_quantity < -self.tolerance:
            return self._decision(
                approved=False,
                reason=f"short positions are disabled for {order.instrument}",
                positions=positions,
                portfolio=portfolio,
                contract_spec_resolver=contract_spec_resolver,
            )

        projected_margin, projected_gross = self._projected_requirements(
            positions,
            portfolio.prices,
            portfolio.nav,
            contract_spec_resolver,
        )
        collateral = portfolio.buying_power + portfolio.margin_used
        projected_buying_power = collateral - projected_margin

        # Risk-reducing orders remain executable even when the book is already
        # outside an opening limit. This is required for closes and deleveraging.
        risk_reducing = reducing
        if not reducing and not (np.isfinite(projected_margin) and np.isfinite(projected_gross)):
            return self._reject("invalid mark or collateral requirement")
        if not reducing and self.max_position_size is not None:
            mark = portfolio.prices.get(order.instrument)
            if (
                mark is None
                or contract_spec_resolver(order.instrument).notional(
                    projected_quantity, float(mark)
                )
                > portfolio.nav * self.max_position_size + self.tolerance
            ):
                return self._reject("projected exposure exceeds position limit")
        if not risk_reducing and self.max_margin_utilization is not None:
            allowed_margin = max(collateral, 0.0) * float(self.max_margin_utilization)
            if projected_margin > allowed_margin + self.tolerance:
                return PreTradeDecision(
                    approved=False,
                    reason=(
                        f"projected margin {projected_margin:.6g} exceeds "
                        f"limit {allowed_margin:.6g}"
                    ),
                    projected_margin=projected_margin,
                    projected_buying_power=projected_buying_power,
                    projected_gross_leverage=projected_gross,
                )

        if (
            not risk_reducing
            and self.max_gross_leverage is not None
            and projected_gross > float(self.max_gross_leverage) + self.tolerance
        ):
            return PreTradeDecision(
                approved=False,
                reason=(
                    f"projected gross leverage {projected_gross:.6g} exceeds "
                    f"limit {float(self.max_gross_leverage):.6g}"
                ),
                projected_margin=projected_margin,
                projected_buying_power=projected_buying_power,
                projected_gross_leverage=projected_gross,
            )

        return PreTradeDecision(
            approved=True,
            reason=None,
            projected_margin=projected_margin,
            projected_buying_power=projected_buying_power,
            projected_gross_leverage=projected_gross,
        )

    def evaluate_batch(
        self,
        orders: Iterable[Order],
        *,
        portfolio: PortfolioSnapshot,
        contract_spec_resolver: ContractSpecResolver,
        pending_orders: Sequence[Order] = (),
        allow_cross_instrument_netting: bool = True,
    ) -> PreTradeResult:
        """Evaluate a trade list using approved deltas.

        When ``allow_cross_instrument_netting`` is false, approved orders only
        affect later checks for the same instrument. A planned sale of one
        asset therefore cannot finance a purchase of another asset before the
        sale has actually filled. This is the conservative convention used by
        target-weight execution on bar data, where multi-leg atomicity cannot
        be guaranteed.
        """
        approved = []
        rejected = []
        decisions = []
        working_positions: dict[str, float] = {
            str(instrument): float(value) for instrument, value in portfolio.positions.items()
        }
        conservative_positions = dict(working_positions)

        for order in orders:
            snapshot_positions = dict(working_positions)
            if not allow_cross_instrument_netting:
                snapshot_positions = dict(conservative_positions)
                snapshot_positions[order.instrument] = working_positions.get(
                    order.instrument,
                    snapshot_positions.get(order.instrument, 0.0),
                )
            working_snapshot = PortfolioSnapshot(
                cash=portfolio.cash,
                nav=portfolio.nav,
                positions=snapshot_positions,
                prices=portfolio.prices,
                margin_used=portfolio.margin_used,
                buying_power=portfolio.buying_power,
            )
            decision = self.evaluate(
                order,
                portfolio=working_snapshot,
                contract_spec_resolver=contract_spec_resolver,
                pending_orders=pending_orders,
            )
            decisions.append(decision)
            if decision.approved:
                approved.append(order)
                self._apply_order_delta(working_positions, order)
                if not allow_cross_instrument_netting:
                    instrument = order.instrument
                    planned = working_positions.get(instrument, 0.0)
                    conservative = conservative_positions.get(instrument, 0.0)
                    if abs(planned) > abs(conservative) + self.tolerance:
                        conservative_positions[instrument] = planned
            else:
                rejected.append(order)

        return PreTradeResult(
            approved_orders=tuple(approved),
            rejected_orders=tuple(rejected),
            decisions=tuple(decisions),
        )

    @staticmethod
    def _apply_order_delta(positions: dict[str, float], order: Order) -> None:
        signed = (
            float(order.remaining_qty)
            if order.side == OrderSide.BUY
            else -float(order.remaining_qty)
        )
        positions[order.instrument] = positions.get(order.instrument, 0.0) + signed

    def _projected_requirements(
        self,
        positions: Mapping[str, float],
        prices: Mapping[str, float | None],
        nav: float,
        contract_spec_resolver: ContractSpecResolver,
    ) -> tuple[float, float]:
        margin = 0.0
        gross_notional = 0.0
        for instrument, quantity in positions.items():
            if quantity == 0:
                continue
            price = prices.get(instrument)
            if price is None or not np.isfinite(float(price)):
                # A position without a usable mark cannot safely increase.
                return float("inf"), float("inf")
            spec = contract_spec_resolver(instrument)
            numeric_price = float(price)
            if numeric_price <= 0.0 and not (
                spec.asset_class == AssetClass.FUTURE and not spec.inverse
            ):
                return float("inf"), float("inf")
            required = float(spec.margin_required(quantity, numeric_price))
            exposure = float(spec.notional(quantity, numeric_price))
            if (
                not np.isfinite(required)
                or required < 0
                or not np.isfinite(exposure)
                or exposure < 0
            ):
                return float("inf"), float("inf")
            margin += required
            gross_notional += exposure
        gross_leverage = (
            gross_notional / abs(float(nav))
            if abs(float(nav)) > self.tolerance
            else (0.0 if gross_notional <= self.tolerance else float("inf"))
        )
        return margin, gross_leverage

    def _decision(
        self,
        *,
        approved: bool,
        reason: str | None,
        positions: Mapping[str, float],
        portfolio: PortfolioSnapshot,
        contract_spec_resolver: ContractSpecResolver,
    ) -> PreTradeDecision:
        margin, gross = self._projected_requirements(
            positions,
            portfolio.prices,
            portfolio.nav,
            contract_spec_resolver,
        )
        return PreTradeDecision(
            approved=approved,
            reason=reason,
            projected_margin=margin,
            projected_buying_power=portfolio.buying_power + portfolio.margin_used - margin,
            projected_gross_leverage=gross,
        )

    @staticmethod
    def _reject(reason: str) -> PreTradeDecision:
        return PreTradeDecision(
            approved=False,
            reason=reason,
            projected_margin=float("nan"),
            projected_buying_power=float("nan"),
            projected_gross_leverage=float("nan"),
        )


__all__ = ["PreTradeDecision", "PreTradeResult", "PreTradeRisk"]
