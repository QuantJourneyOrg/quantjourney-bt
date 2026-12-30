# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Simple ACT/365 financing for daily equity accounts."""

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from backtester.execution.order_types import Order, OrderSide
from backtester.portfolio.corporate_actions import number


@dataclass(frozen=True)
class Financing:
    debit_rate: Decimal
    borrow_rates: Mapping[str, Decimal]
    maintenance: Decimal

    def __post_init__(self) -> None:
        for x in (self.debit_rate, self.maintenance, *self.borrow_rates.values()):
            if not isinstance(x, Decimal) or not x.is_finite() or x < 0:
                raise ValueError("Require finite nonnegative Decimal rates")
        if not 0 < self.maintenance <= 1:
            raise ValueError("Maintenance must be in (0,1]")


class FundingBook:
    def __init__(self, terms: Financing):
        self.terms = terms
        self.history: list[dict[str, Any]] = []
        self.halted = False
        self.debit = Decimal(0)
        self.borrow = Decimal(0)
        self.remaining: dict[str, Decimal] = {}

    def accrue(self, day: Any, days: int, ledger: Any) -> None:
        interest = self.debit * days / 365
        fee = self.borrow * days / 365
        ledger.cash = float(number(ledger.cash) - interest - fee)
        self.history.append(dict(session=day, days=days, interest=interest, borrow=fee))

    def close(
        self, day: Any, nav: Decimal, values: Mapping[str, float], ledger: Any, engine: Any
    ) -> bool:
        self.debit = max(Decimal(0), -number(ledger.cash)) * self.terms.debit_rate
        self.borrow = Decimal(0)
        gross = Decimal(0)
        for symbol, value in values.items():
            exposure = number(value)
            gross += abs(exposure)
            if exposure < 0:
                if symbol not in self.terms.borrow_rates:
                    raise ValueError("Missing short borrow rate for " + symbol)
                self.borrow -= exposure * self.terms.borrow_rates[symbol]
        if nav < gross * self.terms.maintenance or nav <= 0:
            self.halted = True
        if self.halted:
            engine.cancel_all()
            self.remaining = {s: number(q) for s, q in ledger.positions.items() if q}
            for symbol, qty in self.remaining.items():
                order = Order(
                    instrument=symbol,
                    quantity=float(abs(qty)),
                    side=OrderSide.SELL if qty > 0 else OrderSide.BUY,
                    tag="maintenance",
                )
                engine.submit(order)
                self.history.append(
                    dict(
                        session=day,
                        symbol=symbol,
                        quantity=qty,
                        status=order.status.value,
                        kind="liquidation",
                    )
                )
        return self.halted
