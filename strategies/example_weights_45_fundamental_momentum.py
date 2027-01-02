# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Example Weights 45 - Cross-Sectional Fundamental Momentum

Rank the fixed universe on year-over-year changes in trailing revenue, margin and earnings.
Hold up to three stocks. Submit at quarter end. Purchases can wait for sale proceeds.
"""

import asyncio
from decimal import Decimal

import pandas as pd

from backtester.observations.fundamentals import FundamentalBacktester
from backtester.research.cross_sectional import combine, equal_weight, rank, top_n, winsorize
from strategies.fundamentals import eligible, hold_targets, quarter_ends, run_study


class FundamentalMomentum(FundamentalBacktester):
    study = "W45_FundamentalMomentum"
    symbols = "AAPL ACN ADBE ADI ADP ADSK AKAM AMAT AMD ANET APH GOOGL".split()
    required_fields = (
        "revenue_growth",
        "margin_change",
        "earnings_growth",
    )
    slots = 3
    reserve = 0.05
    schedule = "BQS"
    initial_cash = Decimal("100000")
    commission_bps = 1
    slippage_bps = 5
    fill_at_price = "open"

    def _compute_signals(self) -> pd.DataFrame:
        self.portfolio_data.cash_buffer = self.reserve
        decisions = quarter_ends(self)
        panel = self.fundamentals_at(decisions, decision_date=self.universe.dates[-1])
        valid = eligible(panel, self.required_fields)
        self.scores = combine(
            rank(winsorize(panel["revenue_growth"].where(valid))),
            rank(winsorize(panel["margin_change"].where(valid))),
            rank(winsorize(panel["earnings_growth"].where(valid))),
        )
        self.selection = self.scores.notna() if self.reference else top_n(self.scores, self.slots)
        return hold_targets(self)

    def _compute_weights(self) -> pd.DataFrame:
        if self.reference:
            return self.signals.div(self.signals.sum(axis=1).clip(lower=1), axis=0)
        return equal_weight(self.signals, slots=self.slots)


async def main() -> None:
    await run_study(FundamentalMomentum)


if __name__ == "__main__":
    asyncio.run(main())
