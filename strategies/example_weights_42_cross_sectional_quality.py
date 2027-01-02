# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Example Weights 42 - Cross-Sectional Quality

Rank the fixed universe on operating margin, cash return, low debt and low accruals.
Hold up to three stocks. Submit at quarter end. Purchases can wait for sale proceeds.
"""

import asyncio
from decimal import Decimal

import pandas as pd

from backtester.observations.fundamentals import FundamentalBacktester
from backtester.research.cross_sectional import (
    combine,
    equal_weight,
    rank,
    top_n,
    winsorize,
    zscore,
)
from strategies.fundamentals import eligible, hold_targets, quarter_ends, run_study


class Quality(FundamentalBacktester):
    study = "W42_Quality"
    symbols = "AAPL ACN ADBE ADI ADP ADSK AKAM AMAT AMD ANET APH GOOGL".split()
    required_fields = (
        "operating_margin",
        "cash_return_on_assets",
        "debt_to_assets",
        "accruals_ratio",
    )
    slots = 3
    reserve = 0.05
    schedule = "BQS"
    initial_cash = Decimal("100000")
    commission_bps = 1
    slippage_bps = 5
    fill_at_price = "open"
    score_method = "rank"  # Set to "zscore" to compare standardized values.

    def _compute_signals(self) -> pd.DataFrame:
        self.portfolio_data.cash_buffer = self.reserve
        decisions = quarter_ends(self)
        panel = self.fundamentals_at(decisions, decision_date=self.universe.dates[-1])
        valid = eligible(panel, self.required_fields)
        if self.score_method not in ("rank", "zscore"):
            raise ValueError("Choose rank or zscore")
        scale = rank if self.score_method == "rank" else zscore
        quality = combine(
            scale(winsorize(panel["operating_margin"].where(valid))),
            scale(winsorize(panel["cash_return_on_assets"].where(valid))),
            scale(winsorize(-panel["debt_to_assets"].where(valid))),
            scale(winsorize(-panel["accruals_ratio"].where(valid))),
        )
        self.scores = quality
        self.selection = self.scores.notna() if self.reference else top_n(self.scores, self.slots)
        return hold_targets(self)

    def _compute_weights(self) -> pd.DataFrame:
        if self.reference:
            return self.signals.div(self.signals.sum(axis=1).clip(lower=1), axis=0)
        return equal_weight(self.signals, slots=self.slots)


async def main() -> None:
    await run_study(Quality)


if __name__ == "__main__":
    asyncio.run(main())
