# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Example Weights 48 - Fundamental improvement

Require positive year-over-year changes in revenue, earnings and operating margin.
Use the same eligible universe for the equal-weight reference.
"""

import asyncio
from decimal import Decimal

import pandas as pd

from backtester.observations.fundamentals import FundamentalBacktester
from backtester.research.cross_sectional import equal_weight
from strategies.fundamentals import eligible, hold_targets, quarter_ends, run_study


class FundamentalImprovement(FundamentalBacktester):
    study = "W48_FundamentalImprovement"
    symbols = "AAPL ACN ADBE ADI ADP ADSK AKAM AMAT AMD ANET APH GOOGL".split()
    required_fields = ("revenue_growth", "earnings_growth", "margin_change")
    score_method = "improvement"
    validation_parameter = "growth_floor_pct"
    growth_floor_pct = 0
    tail = None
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
        selected = (
            (panel["revenue_growth"] > self.growth_floor_pct / 100)
            & (panel["earnings_growth"] > 0)
            & (panel["margin_change"] > 0)
        )
        self.scores = selected.astype(float).where(valid)
        self.selection = valid if self.reference else valid & selected
        return hold_targets(self)

    def _compute_weights(self) -> pd.DataFrame:
        return equal_weight(self.signals)


async def main() -> None:
    await run_study(FundamentalImprovement)


if __name__ == "__main__":
    asyncio.run(main())
