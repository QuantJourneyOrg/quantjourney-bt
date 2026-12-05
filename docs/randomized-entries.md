# Randomize entry signals and replay the strategy

Choose the eligible instruments and sessions using information available at each decision. Supply a boolean table of observed entry signals on the same grid. Set the entry probability before reviewing the results. Each simulation draws an independent entry signal for each eligible instrument and session.

The callback must create a fresh strategy and run the complete simulation. Keep its exit rule, sizing, cash rate, costs, and execution timing fixed. An entry signal can arrive while a trade is open. The strategy decides whether to ignore it. The benchmark counts signals and reports actual turnover and average closing gross exposure.

## Reproduce the sandbox replay

Save this example as a Python file. Pass a local price CSV as its first argument. Install the candidate package first. The example uses AAPL in 2020, a 20-session average, a five-session holding rule, a 50% target and five basis points of cost per unit traded.

```python
import asyncio
import sys

import pandas as pd

from backtester import Backtester
from backtester.engines.random_entries import randomized_entry_benchmark
from backtester.portfolio.weight_cost import FixedBpsWeightCostModel

# Supply an adjusted, daily USD equity CSV in the public local-data format.
prices = pd.read_csv(sys.argv[1])
prices = prices.loc[prices.symbol.eq("AAPL") & prices.date.between("2020-01-02", "2020-12-31")]
close = prices.pivot(index="date", columns="symbol", values="adj_close")
close.index = pd.to_datetime(close.index, utc=True)
average = close.rolling(20).mean()
eligible = average.notna()
observed = (close > average) & (close.shift(1) <= average.shift(1))

class FiveSessionHold(Backtester):
    def _compute_signals(self):
        return self.entries.astype(float)

    def _compute_weights(self):
        weights = self.signals.copy() * 0.0
        remaining = 0
        for row, signal in enumerate(self.signals.iloc[:, 0]):
            if remaining == 0 and signal:
                remaining = 5
            if remaining:
                weights.iloc[row, 0] = 0.5
                remaining -= 1
        return weights

def replay(entries):
    run = FiveSessionHold(
        source="local", local_data=prices, instruments=["AAPL"],
        backtest_period={"start": "2020-01-02", "end": "2020-12-31"},
        initial_capital=100_000, weight_cost_model=FixedBpsWeightCostModel(total_bps=5),
        skip_analysis=True, show_text_reports=False,
    )
    run.entries = entries
    asyncio.run(run.run_strategy())
    return run

runs = randomized_entry_benchmark(observed, eligible, replay, probability=0.1, draws=39, seed=2026)
print(runs.iloc[0])
print(runs.iloc[1:].median(numeric_only=True))
print(runs.attrs)

```

## Sandbox results

The observed strategy returned 15.39% net. The median of 39 random runs returned 9.13%. Eleven random runs equalled or exceeded the observed return. With the observed path included, the upper-tail rank was 12/40, or 0.30.

The median random run received 22 entry signals. The observed strategy received eight. Their mean gross exposures were 14.08% and 5.63%, respectively. This experiment tests the stated entry-generation rule. A small sample of draws, one selected stock, and unequal exposure limit the inference. The rank becomes a calibrated randomization p-value only under an appropriate exchangeable null.

Change `probability`, `draws`, and `seed` for another prespecified experiment. Row zero is always the observed replay. Turnover is total absolute traded value divided by each session's opening portfolio value and summed across sessions.

Run `python -m pytest -q tests/test_random_entries.py` for the seed and eligibility checks.
