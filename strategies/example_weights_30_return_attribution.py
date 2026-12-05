# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Example Weights 30 - Daily return attribution.

Mode: weights, long/cash. Universe: AAPL and ABBV, 2020.
Idea: run the 20-session trend rule with an assumed cash rate. Split each day's
net return into cash, a fixed market allocation, timing, selection, sizing,
costs and residual. Show how the timing result depends on the reference.
Default: deterministic sample prices with a constant prior beta of 1.0.
Pass --data-file for real local prices; the file must contain at least 61
sessions before the start, so the betas use only earlier data.

Usage:
    ./strategy.sh example_weights_30_return_attribution --data-file prices.csv
"""

import asyncio
import os
from pathlib import Path

import pandas as pd

from backtester import Backtester

CASH_YIELD_ANNUAL = 0.0365  # Scenario rate.
REFERENCE_EXPOSURE = 0.5  # Fix the reference allocation before the run.
REFERENCE_SENSITIVITY = (0.0, 0.475, 1.0)
BETA_WINDOW = 60
INSTRUMENTS = ["AAPL", "ABBV"]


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


def _prior_betas(path: str, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Rolling betas to the equal-weight basket, known at each prior close."""
    prices = pd.read_parquet(path) if Path(path).suffix == ".parquet" else pd.read_csv(path)
    history = (
        prices.loc[prices["symbol"].isin(INSTRUMENTS)]
        .pivot(index="date", columns="symbol", values="adj_close")
        .sort_index()
    )
    history.index = pd.to_datetime(history.index, utc=True)
    asset = history.pct_change(fill_method=None)
    cash = history.index.to_series().diff().dt.days * CASH_YIELD_ANNUAL / 365
    premium = asset.mean(axis=1) - cash
    betas = asset.sub(cash, axis=0).rolling(BETA_WINDOW).cov(premium)
    betas = betas.div(premium.rolling(BETA_WINDOW).var(), axis=0).shift(1)
    return betas.reindex(sessions)


async def main() -> None:
    price_file = _price_file()
    strategy = CashTrend(
        source="local" if price_file else "sample",
        local_data=price_file,
        strategy_name="ExampleWeights30_ReturnAttribution",
        strategy_type="Long / Cash research check",
        instruments=INSTRUMENTS,
        backtest_period={"start": "2020-01-02", "end": "2020-12-31"},
        initial_capital=100_000,
        cash_yield_annual=CASH_YIELD_ANNUAL,
        skip_analysis=True,
        show_text_reports=False,
    )
    await strategy.run_strategy()

    nav = strategy.portfolio_data.net_asset_value
    symbols = strategy.portfolio_data.exposure_weights.columns
    close = strategy.instruments_data.get_feature("close")
    market = close.pct_change(fill_method=None).mean(axis=1)
    market.iloc[0] = 0.0  # The run starts flat: the first session has no exposure.
    if price_file:
        betas = _prior_betas(price_file, nav.index)[symbols]
    else:
        # Synthetic sample prices have no earlier history: use a fixed prior beta.
        betas = pd.DataFrame(1.0, index=nav.index, columns=symbols)

    wealth = nav.shift(1, fill_value=strategy.initial_capital) / strategy.initial_capital
    parts = strategy.alpha_decomposition(market, betas, reference_exposure=REFERENCE_EXPOSURE)
    points = 100 * parts.mul(wealth, axis=0).sum()
    print(
        f"Contributions in percentage points of starting capital "
        f"(reference exposure {REFERENCE_EXPOSURE:.1%}):"
    )
    print(points.round(3).to_string())
    print(f"Sum of the parts: {points.sum():.3f}")
    print(f"Largest absolute daily residual: {parts.residual.abs().max():.2e}")

    print("Reference exposure   market   timing")
    for reference in (REFERENCE_EXPOSURE, *REFERENCE_SENSITIVITY):
        other = strategy.alpha_decomposition(market, betas, reference_exposure=reference)
        moved = 100 * other.mul(wealth, axis=0).sum()
        print(f"{reference:>18.2%}  {moved['market']:+7.3f}  {moved['timing']:+7.3f}")


if __name__ == "__main__":
    asyncio.run(main())
