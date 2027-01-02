# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.
"""Corporate actions for daily raw equity order simulations."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Literal

import pandas as pd

from backtester.research.cross_sectional import membership_mask


@dataclass(frozen=True)
class Action:
    symbol: str
    session: pd.Timestamp
    known_at: pd.Timestamp
    kind: Literal["split", "dividend", "delist"]
    value: Decimal
    pay_session: pd.Timestamp | None = None


@dataclass(frozen=True)
class EquityEvents:
    price_basis: Literal["raw"]
    actions: tuple[Action, ...] = ()
    membership: pd.DataFrame | None = None


def number(value: Any) -> Decimal:
    result = Decimal(str(value))
    if not result.is_finite():
        raise ValueError("Nonfinite accounting input")
    return result


class ActionBook:
    def __init__(self, config: EquityEvents, dates: pd.DatetimeIndex, ledger: Any):
        if config.price_basis != "raw":
            raise ValueError("Corporate actions require raw OHLC")
        if (
            dates.empty
            or not dates.is_unique
            or not dates.is_monotonic_increasing
            or str(dates.tz) != "UTC"
            or not dates.equals(dates.normalize())
            or dates.hasnans
        ):
            raise ValueError("Use increasing, unique UTC session dates")
        symbols = ledger.instruments
        for symbol in symbols:
            spec = ledger.contract_spec(symbol)
            if spec.asset_class.value != "equity" or spec.multiplier != 1 or spec.inverse:
                raise ValueError("Unit equity contracts only")
        self.allowed = (
            membership_mask(config.membership, dates, symbols)
            if config.membership is not None
            else None
        )
        self.events: dict[pd.Timestamp, list[Action]] = {}
        self.due: dict[pd.Timestamp, Decimal] = {}
        self.delisted: set[str] = set()
        self.blocked: set[str] = set()
        self.history: list[dict[str, Any]] = []
        seen = set()
        sequence = {"split": 0, "dividend": 1, "delist": 2}
        for event in sorted(config.actions, key=lambda e: (e.session, sequence.get(e.kind, 3))):
            day = event.session
            key = (day, event.symbol, event.kind)
            if (
                event.symbol not in symbols
                or day not in dates
                or str(day.tz) != "UTC"
                or event.known_at.tz is None
                or not event.known_at < day
                or key in seen
                or event.symbol in self.delisted
            ):
                raise ValueError("Unknown, late, duplicate or ambiguous corporate action")
            if (
                event.kind not in ("split", "dividend", "delist")
                or not isinstance(event.value, Decimal)
                or not event.value.is_finite()
                or event.value < 0
                or (event.kind != "delist" and not event.value)
            ):
                raise ValueError("Invalid corporate action value")
            if event.kind == "dividend":
                pay = event.pay_session
                if (
                    pay is None
                    or str(pay.tz) != "UTC"
                    or pay != pay.normalize()
                    or pay < day
                    or (pay <= dates[-1] and pay not in dates)
                ):
                    raise ValueError("Explicit dividend payment session required")
            elif event.pay_session is not None:
                raise ValueError("Only dividends have a payment session")
            if event.kind == "delist":
                self.delisted.add(event.symbol)
            self.events.setdefault(day, []).append(event)
            seen.add(key)
        self.delisted.clear()

    def before_open(
        self, day: pd.Timestamp, ledger: Any, engine: Any, *, liquidating: bool = False
    ) -> None:
        for event in self.events.get(day, []):
            symbol = event.symbol
            qty = number(ledger.positions[symbol])
            amount = event.value
            if event.kind == "dividend":
                pay = event.pay_session
                assert pay is not None
                self.due[pay] = self.due.get(pay, Decimal(0)) + qty * amount
            else:
                if event.kind == "split":
                    engine.apply_split(symbol, amount, liquidating=liquidating)
                    ledger.positions[symbol] = float(qty * amount)
                    for mapping in (ledger.average_entry_price, ledger.last_valid_price):
                        if mapping[symbol] is not None:
                            mapping[symbol] = float(number(mapping[symbol]) / amount)
                else:
                    engine.cancel_all(symbol)
                    ledger.cash = float(number(ledger.cash) + qty * amount)
                    ledger.positions[symbol] = 0.0
                    ledger.average_entry_price[symbol] = None
                    self.delisted.add(symbol)
            self.history.append(
                dict(session=day, symbol=symbol, kind=event.kind, value=amount, quantity=qty)
            )
        paid = self.due.pop(day, Decimal(0))
        ledger.cash = float(number(ledger.cash) + paid)
        ledger.receivable = float(sum(self.due.values(), Decimal(0)))
        self.blocked = self.delisted.copy()
        if self.allowed is not None:
            self.blocked.update(s for s in ledger.instruments if not self.allowed.at[day, s])
        if paid:
            self.history.append(dict(session=day, kind="payment", amount=paid))

    def restriction(self, symbol: str, before: Decimal, after: Decimal) -> str | None:
        if symbol in self.delisted:
            return "Delisted security"
        if symbol in self.blocked and (abs(after) > abs(before) or before * after < 0):
            return "Outside historical membership"
        return None
