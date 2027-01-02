# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Example Weights 46 - Cross-Sectional Quality and Price Momentum

Rank the fixed universe on quality and price momentum over sessions t-252 to t-21.
Hold up to three stocks. Submit at quarter end. Purchases can wait for sale proceeds.
"""

import asyncio
from decimal import Decimal

import pandas as pd

from backtester.observations.fundamentals import FundamentalBacktester
from backtester.research.cross_sectional import combine, equal_weight, rank, top_n, winsorize
from strategies.fundamentals import eligible, hold_targets, quarter_ends, run_study


class QualityPriceMomentum(FundamentalBacktester):
    study = "W46_QualityPriceMomentum"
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

    def _compute_signals(self) -> pd.DataFrame:
        self.portfolio_data.cash_buffer = self.reserve
        decisions = quarter_ends(self)
        panel = self.fundamentals_at(decisions, decision_date=self.universe.dates[-1])
        valid = eligible(panel, self.required_fields)
        close = self.data.get_feature("adj_close")
        momentum = (close.shift(21) / close.shift(252) - 1).loc[decisions]
        valid &= momentum.notna()
        quality = combine(
            rank(winsorize(panel["operating_margin"].where(valid))),
            rank(winsorize(panel["cash_return_on_assets"].where(valid))),
            rank(winsorize(-panel["debt_to_assets"].where(valid))),
            rank(winsorize(-panel["accruals_ratio"].where(valid))),
        )
        self.scores = combine(quality, rank(winsorize(momentum.where(valid))))
        self.selection = self.scores.notna() if self.reference else top_n(self.scores, self.slots)
        return hold_targets(self)

    def _compute_weights(self) -> pd.DataFrame:
        if self.reference:
            return self.signals.div(self.signals.sum(axis=1).clip(lower=1), axis=0)
        return equal_weight(self.signals, slots=self.slots)


async def main() -> None:
    await run_study(QualityPriceMomentum)


if __name__ == "__main__":
    asyncio.run(main())
