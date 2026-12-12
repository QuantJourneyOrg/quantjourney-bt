# Match fills into round trips and measure their excursions

Use this check after a run on the order engine, or a weight strategy with `weight_execution="orders"`. It matches the blotter's fills into FIFO round trips and measures how far each round trip moved for and against you between its entry and exit fills.

```python
from backtester.portfolio.calc.round_trips import RoundTripAnalyzer

trades = strategy.blotter.get_trades_dataframe()
nav = strategy.portfolio_data.net_asset_value
returns = nav / nav.shift(1, fill_value=strategy.initial_capital) - 1.0
analyzer = RoundTripAnalyzer(
    trades, returns, strategy.initial_capital,
    prices=strategy.instruments_data.prices, fill_at="close",
)
print(analyzer.round_trips[["instrument", "entry_time", "exit_time", "return_pct", "mfe_pct", "mae_pct"]])
print(analyzer.summary()["win_rate_trade"], len(analyzer.open_lots))
```

A round trip is one matched quantity: an opening fill, or part of one, and the closing fill, or part of one, that closes it. `round_trips` has one row per round trip with `instrument`, `direction`, `quantity`, `entry_price`, `exit_price`, `entry_time`, `exit_time`, `entry_cost`, `exit_cost`, `pnl_gross`, `pnl_net`, `holding_days`, `return_pct`, `mfe_pct` and `mae_pct`. `open_lots` lists the quantity that is still open at the end. `summary()` returns one flat dictionary: trade counts, volume and turnover, commission, round-trip statistics, holding periods, excursion statistics and three consistency checks. `summary_by_direction()` and `instrument_summary()` split the round-trip statistics by long and short and by instrument.

The maximum favorable excursion (`mfe_pct`) is the best price after the entry fill, as a return on the entry price. The maximum adverse excursion (`mae_pct`) is the worst price, as a return on the entry price. For a long round trip, the best price is the highest high and the worst price is the lowest low. For a short round trip, it is the reverse.

How it works:

- Fills are matched first in, first out (FIFO) for each instrument. A buy closes the oldest short quantity first; a sell closes the oldest long quantity first. A fill that crosses zero closes the old position and opens a new one. Quantities within `1e-9` of each other count as equal.
- Commissions (`TransactionCost`) are split in proportion to the matched quantity. Slippage is already in the fill price. `return_pct` is `pnl_net` over the entry notional. `holding_days` counts calendar days.
- The excursion path is the entry fill price, the exit fill price, and the highs and lows of the bars between the two fills. The fill timing decides which bars are between them. A fill at the close comes after its bar's high and low, so `fill_at="close"` leaves out the entry bar and keeps the exit bar. A fill at the open comes before them, so `fill_at="open"` keeps the entry bar and leaves out the exit bar. MFE is therefore never below zero, MAE is never above zero, and the gross return lies between them.
- The blotter does not record the fill timing. The analyzer refuses `prices` without `fill_at`. On the order engine, `strategy.fill_engine.fill_at` holds the value that the run used.

Requirements:

- Blotter columns `Timestamp`, `Instrument`, `Side` (`"buy"` or `"sell"`), `Quantity` (unsigned) and `Price`. Any `Side` other than `"buy"` (in any case) counts as a sell, and a negative `Quantity` reverses the side; neither raises an error. `TransactionCost` and `TradeValue` are optional. The engine's blotter has all of them.
- `prices` with MultiIndex columns (instrument, field) that include `high` and `low`, as in `strategy.instruments_data.prices`, or a close-only frame. Trade timestamps must be the bar timestamps of this frame. The bars must be on the same price basis as the fills.
- Limit and stop orders can fill inside a bar. No `fill_at` value is exact for them: `"open"` can count extremes from before the fill, and `"close"` can miss extremes after it.
- An instrument without bars in `prices`, or a run without `prices`, gets excursions from the two fill prices only. MFE and MAE then only clip the realized return at zero.
- An entry price that is not finite or not above zero gives `NaN` for `mfe_pct` and `mae_pct`.
- The time sort is stable. Two trades of one instrument with the same timestamp keep their input order, so give them in the order in which they filled.

A round trip is not a trading decision. A rule that rebalances to a fixed weight sells a little after each rise and buys a little after each fall. Each sale closes the oldest quantity first. In a rising position that quantity was usually bought at a lower price, so most of these partial round trips win. `strategy.position_loss_duration()` gives the position episodes instead: one row from flat to flat. The realized P&L of a closed episode is the same for any matching order, but the number of round trips and their win rate are not.

## Sandbox results

[`example_weights_36_round_trips.py`](../strategies/example_weights_36_round_trips.py) runs the 20-session trend rule on AAPL and ABBV in 2020, with a 25% target for each stock and orders filled at the close, on a local Yahoo Finance snapshot. The 281 blotter trades became 252 round trips and 10 open lots. The round-trip win rate was 76.2%, but only 8 of the 19 closed position episodes had a realized gain. Round trips closed by a trim won 93.0% of the time; round trips closed by the episode's final sale won 54.5%. The median MFE was 12.62% and the median MAE was −0.81%. The prices below use the same adjustment as the fills. The first round trip bought AAPL at the 2020-01-31 close for 74.475677. Its MFE was 1.29%: the day's high of 77.64, which came before the fill, would give 4.26%. This overstates the gain by 2.97 percentage points. The largest error across all lots was 4.25 points. With rebalancing only on a change of the target weights, the same rule made 62 trades and 39 round trips, with a win rate of 59.0% and the same 21 episodes. Nineteen closed and two stayed open.

The focused tests cover FIFO matching for long, short, scaled and partial trades, commission allocation, summaries, the consistency checks, both fill timings, fills outside their bar's range, the required fill timing, and the order engine's blotter as input. Run `python -m pytest -q tests/test_round_trips.py`.

[Technical reference](../_docs/round-trips.md)
