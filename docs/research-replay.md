# Reproduce the equity research checks

Use a checkout that includes the six research changes. Create its locked environment with `uv sync --frozen --extra dev`. Run the following example with `uv run --no-sync python replay.py prices.csv`. Use a daily USD equity CSV in the [local data format](../_docs/local-csv.md).

The recorded sandbox input was a local Yahoo Finance adjusted-price snapshot. Its SHA-256 digest was `b5835c9906ceb5b6992e1554afb3145b7646c83a53c9751a6471f2f44d6ffc0e`. The selection uses surviving companies. This file is outside the distribution. A later provider revision, a different calendar, or different prices can change every result below.

The two-stock replay uses AAPL and ABBV in 2020. Keep earlier data in the input for the rolling beta estimates. The 3.65% cash rate is an assumed scenario. The market proxy invests equally in these two stocks daily. It is not a US equity index.

```python
import asyncio
import sys
import pandas as pd

from backtester import Backtester
from backtester.walkforward.statistics.aggregation import paired_active_return_test

data = pd.read_csv(sys.argv[1])
universe = data.loc[data.symbol.isin(["AAPL", "ABBV"])]
sample = universe.loc[universe.date.between("2020-01-02", "2020-12-31")]

class Trend(Backtester):
    def _compute_signals(self):
        close = self.instruments_data.get_feature("close")
        return close.gt(close.rolling(20, min_periods=20).mean()).astype(float)

    def _compute_weights(self):
        return self.signals * 0.25

def run(**options):
    strategy = Trend(
        source="local", local_data=sample.copy(), instruments=["AAPL", "ABBV"],
        backtest_period={"start": "2020-01-02", "end": "2020-12-31"},
        initial_capital=100_000, skip_analysis=True, show_text_reports=False,
        **options,
    )
    asyncio.run(strategy.run_strategy())
    return strategy

flat = run()
strategy = run(cash_yield_annual=0.0365)
nav = strategy.portfolio_data.net_asset_value
print("Ending capital at each cash rate", flat.portfolio_data.net_asset_value.iloc[-1], nav.iloc[-1])
market = strategy.instruments_data.get_feature("close").pct_change(fill_method=None).fillna(0).mean(axis=1)
matched = strategy.exposure_adjusted_benchmark(market)
print("Exposure and benchmark return", matched.opening_exposure.mean(), (1 + matched.benchmark_return).prod() - 1)
net = nav.div(nav.shift(1, fill_value=strategy.initial_capital)).sub(1)
print(paired_active_return_test(net, matched.benchmark_return, seed=2026))

orders = run(weight_execution="orders", fill_at="close")
episodes = orders.position_loss_duration()
print("Fills, episodes, open positions", len(orders.fill_engine.fill_history), len(episodes), episodes.open_at_end.sum())
print(episodes.groupby("instrument").agg({"loss_sessions": "sum", "longest_loss_streak": "max"}))

history = universe.pivot(index="date", columns="symbol", values="adj_close").sort_index()
history.index = pd.to_datetime(history.index, utc=True)
asset = history.pct_change(fill_method=None)
proxy = asset.mean(axis=1)
cash = history.index.to_series().diff().dt.days * 0.0365 / 365
premium = proxy - cash
betas = asset.sub(cash, axis=0).rolling(60).cov(premium)
betas = betas.div(premium.rolling(60).var(), axis=0).shift(1)
parts = strategy.alpha_decomposition(
    proxy.loc[nav.index], betas.loc[nav.index, strategy.portfolio_data.exposure_weights.columns],
    reference_exposure=0.5,
)
wealth = nav.shift(1, fill_value=strategy.initial_capital) / strategy.initial_capital
print("Percentage points of starting capital", 100 * parts.mul(wealth, axis=0).sum())
print("Largest absolute daily residual", parts.residual.abs().max())
```

| To change the experiment | Change this input or method | Measured results |
|---|---|---|
| Interest on positive cash | Set `cash_yield_annual` in the constructor. | [Cash accounting](cash-yield.md) |
| Exposure-matched reference | Pass a different market return series on the same sessions. | [Benchmark](exposure-benchmark.md) |
| Entry timing | Supply entry masks, a fresh replay callback, probability, seed, and draw count. | [Complete randomized replay example](randomized-entries.md) |
| Uncertainty in daily performance | Change the prespecified block length, draw count, or confidence level. | [Paired inference](paired-inference.md) |
| Loss duration | Run an equity strategy with executed orders. Read the resulting position episodes. | [Position duration](position-loss-duration.md) |
| Attribution | Change the prespecified reference exposure or supply another set of prior market betas. | [Return contributions](alpha-decomposition.md) |
