# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Example Weights 27 - Cash yield and exposure-matched benchmark.

Mode: weights, long/cash. Universe: AAPL and ABBV, 2020.
Idea: hold each stock above its 20-session average at a 25% target. Credit an
assumed annual rate on idle cash. Compare the result with a daily market/cash
mix that holds the same opening equity fraction as the strategy.
Default: deterministic sample prices. Pass --data-file for real local prices.

Usage:
    ./strategy.sh example_weights_27_cash_yield_benchmark --data-file prices.csv
"""

import asyncio
import os

import pandas as pd

from backtester import Backtester
from backtester.portfolio.accounting.cash_yield import annual_cash_rate, cash_period_returns

# Scenario rate. Replace it with the rate the account could earn in the period.
CASH_YIELD_ANNUAL = 0.0365


class CashTrend(Backtester):
    def _compute_signals(self) -> pd.DataFrame:
        close = self.instruments_data.get_feature("close")
        return close.gt(close.rolling(20, min_periods=20).mean()).astype(float)

    def _compute_weights(self) -> pd.DataFrame:
        return self.signals * 0.25


def _price_file() -> str | None:
    data_file, legacy_file = os.getenv("QJ_DATA_FILE"), os.getenv("QJ_DATA_CSV")
    if data_file and legacy_file:
        raise ValueError("Choose only one local price file")
    return data_file or legacy_file


def _build(cash_yield_annual: float) -> CashTrend:
    price_file = _price_file()
    return CashTrend(
        source="local" if price_file else "sample",
        local_data=price_file,
        strategy_name="ExampleWeights27_CashYieldBenchmark",
        strategy_type="Long / Cash research check",
        instruments=["AAPL", "ABBV"],
        backtest_period={"start": "2020-01-02", "end": "2020-12-31"},
        initial_capital=100_000,
        cash_yield_annual=cash_yield_annual,
        skip_analysis=True,
        show_text_reports=False,
    )


async def main() -> None:
    flat, strategy = _build(0.0), _build(CASH_YIELD_ANNUAL)
    await flat.run_strategy()
    await strategy.run_strategy()

    nav = strategy.portfolio_data.net_asset_value
    flat_nav = flat.portfolio_data.net_asset_value
    rates = cash_period_returns(nav.index, annual_cash_rate(CASH_YIELD_ANNUAL))
    prior_cash = strategy.portfolio_data.cash.shift(1, fill_value=strategy.initial_capital)
    interest = (prior_cash * rates).sum()

    close = strategy.instruments_data.get_feature("close")
    market = close.pct_change(fill_method=None).mean(axis=1)
    market.iloc[0] = 0.0  # The run starts flat: the first session has no exposure.
    matched = strategy.exposure_adjusted_benchmark(market)

    rows = [
        ("Ending value at a zero rate", f"{flat_nav.iloc[-1]:,.2f}"),
        (f"Ending value at {CASH_YIELD_ANNUAL:.2%}", f"{nav.iloc[-1]:,.2f}"),
        ("Interest on prior-close cash", f"{interest:,.2f}"),
        ("Mean cash fraction at the close", f"{(strategy.portfolio_data.cash / nav).mean():.2%}"),
        ("Mean opening equity exposure", f"{matched.opening_exposure.mean():.2%}"),
        ("Strategy return", f"{nav.iloc[-1] / strategy.initial_capital - 1:.2%}"),
        ("Exposure-matched benchmark return", f"{(1 + matched.benchmark_return).prod() - 1:.2%}"),
        ("Fully invested market return", f"{(1 + market).prod() - 1:.2%}"),
    ]
    for label, value in rows:
        print(f"{label + ':':<36}{value:>14}")


if __name__ == "__main__":
    asyncio.run(main())
