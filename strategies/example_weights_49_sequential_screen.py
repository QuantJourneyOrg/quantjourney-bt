# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Example Weights 49 - Sequential screening

Keep the ten highest earnings yields. Then select up to three by cash return on assets.
Use the same eligible universe for the equal-weight reference.
"""

import asyncio
from decimal import Decimal

import pandas as pd

from backtester.observations.fundamentals import FundamentalBacktester
from backtester.research.cross_sectional import equal_weight, top_n
from strategies.fundamentals import eligible, hold_targets, quarter_ends, run_study


class SequentialScreen(FundamentalBacktester):
    study = "W49_SequentialScreen"
    symbols = "AAPL ACN ADBE ADI ADP ADSK AKAM AMAT AMD ANET APH GOOGL".split()
    required_fields = ("earnings_yield", "cash_return_on_assets")
    score_method = "sequential"
    tail = None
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
        self.shortlist = top_n(panel["earnings_yield"].where(valid), 10)
        cash_return = panel["cash_return_on_assets"].where(self.shortlist)
        selected = top_n(cash_return, self.slots)
        self.scores = selected.astype(float).where(valid)
        self.selection = valid if self.reference else valid & selected
        return hold_targets(self)

    def _compute_weights(self) -> pd.DataFrame:
        return equal_weight(self.signals, slots=None if self.reference else self.slots)


async def main() -> None:
    await run_study(SequentialScreen)


if __name__ == "__main__":
    asyncio.run(main())
