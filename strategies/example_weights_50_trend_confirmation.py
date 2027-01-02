# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Example Weights 50 - Fundamental and technical confirmation

Require operating margin above 15%, rising earnings and a close above its 200-session mean.
Use the same eligible universe for the equal-weight reference.
"""

import asyncio
from decimal import Decimal

import pandas as pd

from backtester.observations.fundamentals import FundamentalBacktester
from backtester.research.cross_sectional import equal_weight
from strategies.fundamentals import eligible, hold_targets, quarter_ends, run_study


class TrendConfirmation(FundamentalBacktester):
    study = "W50_TrendConfirmation"
    symbols = "AAPL ACN ADBE ADI ADP ADSK AKAM AMAT AMD ANET APH GOOGL".split()
    required_fields = ("operating_margin", "earnings_growth")
    score_method = "confirmation"
    validation_parameter = "trend_sessions"
    trend_sessions = 200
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
        close = self.data.get_feature("adj_close")
        average = close.rolling(self.trend_sessions, min_periods=self.trend_sessions).mean()
        valid &= average.loc[decisions].notna()
        selected = (
            (panel["operating_margin"] > 0.15)
            & (panel["earnings_growth"] > 0)
            & (close > average).loc[decisions]
        )
        self.scores = selected.astype(float).where(valid)
        self.selection = valid if self.reference else valid & selected
        return hold_targets(self)

    def _compute_weights(self) -> pd.DataFrame:
        return equal_weight(self.signals)


async def main() -> None:
    await run_study(TrendConfirmation)


if __name__ == "__main__":
    asyncio.run(main())
