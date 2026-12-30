Tags: backtester, research-toolkit, exposures, turnover
Created: 2026-12-05
Updated: 2026-12-30
ADRs: ADR-431 (related execution correctness constraints)
Repos: quantjourney-bt

# Exposure, turnover and volume participation analytics

The 0.20.0 source distribution includes this guide.
The module measures how much a book held, how much it traded, and what share of the market's volume its trades needed.
It lives in `backtester/portfolio/calc/exposures.py` and works on the positions of a finished run.

## What it answers

Target weights show what a strategy wants. They do not show the market value that the book really held, or the value that it traded.
Exposure is the market value of a position: units times price. Units are the signed share quantities of the book.
Turnover is the value that the book traded. Participation is the traded shares divided by the shares that the whole market traded in that session.

Use the module after a run to:

- measure the long and the short exposure on each session, and their drift between rebalances;
- measure the traded value in multiples of the account value;
- find trades that need a large share of a stock's volume, and the bad price rows behind them.

Do not use it as a cost model, a risk model or a capacity estimate. It measures market value and traded value. It does not estimate market impact, beta or the days needed to sell a position.

## Module boundaries

| Function | Responsibility |
|---|---|
| `compute_exposures` | Market value per instrument and session: units times price. |
| `compute_short_long_exposure` | Sum of the long and of the short market value per session. |
| `compute_turnover` | Traded value per instrument and session with prices; a 0/1 change flag without prices. |
| `market_cap_participation` | Position value divided by market capitalization, times a scale factor. |
| `volume_participation` | Traded units divided by session volume. |

The functions take date × instrument frames and return frames. They do not read the engine state.
The package `backtester.portfolio.calc` does not re-export the module. Import from the module path.

## Use it

```python
from backtester.portfolio.calc.exposures import (
    compute_short_long_exposure,
    compute_turnover,
    volume_participation,
)

units = strategy.portfolio_data.positions  # signed units per session
price = strategy.instruments_data.get_feature("adj_close")
volume = strategy.instruments_data.get_feature("volume")
nav = strategy.portfolio_data.net_asset_value

book = compute_short_long_exposure(price, units).div(nav, axis=0)  # Long >= 0, Short <= 0
traded = compute_turnover(units, list(units.columns), add_total=True, prices=price)
rate = volume_participation(units.diff().abs(), volume)  # traded units / session volume
```

## How it works

1. `compute_exposures` reindexes the unit columns to the price columns. Then it multiplies the two NumPy arrays element by element.
2. `compute_short_long_exposure` keeps the positive units for `Long` and the negative units for `Short`, multiplies each by price, and sums across instruments.
3. `compute_turnover` takes the absolute change of units from the previous row. With prices, it aligns the prices to the units, forward-fills them and multiplies. Without prices, it returns 1.0 where the change is not zero.
4. `market_cap_participation` divides units times price by the market cap and multiplies by `trade_value`.
5. `volume_participation` converts both inputs to numbers, replaces zero volume with NaN and divides.

```text
L_t     = sum_i max(q_it, 0) * p_it
S_t     = sum_i min(q_it, 0) * p_it            (zero or negative)
T_it    = |q_it - q_i,t-1| * p_it              (with prices)
F_it    = 1 if q_it - q_i,t-1 != 0 else 0      (without prices)
M_it    = trade_value * q_it * p_it / cap_it
pi_it   = traded_units_it / V_it
```

Here `q` is units, `p` is price, `V` is session volume and `cap` is market capitalization.

## Inputs and contracts

- All frames have dates as the index and instruments as the columns.
- `compute_exposures(prices_adj_close, units)` matches columns by label and rows by position, not by date. Give two frames with the same index in the same order. A different number of rows raises `ValueError` (NumPy broadcasting).
- `compute_short_long_exposure(prices_adj_close, units)` aligns rows and columns by label.
- `compute_turnover(units, instruments, add_total=False, prices=None)` uses `instruments` only when `units` has MultiIndex columns: it keeps the columns whose first level is in the list. For flat columns it ignores the list. It drops non-numeric columns.
- `market_cap_participation(units, prices, market_cap, *, trade_value=100_000_000)`: `trade_value` is keyword-only.
- `volume_participation(traded_units, volumes, *, trade_value=None)`: pass absolute traded units in the same share unit as the volume. `trade_value` is keyword-only.
- In weight mode with the default `weight_execution="fast"`, the engine stores units as the target value divided by `adj_close`. Use `adj_close` as the price. Then `compute_exposures` equals `portfolio_data.exposure_values`.
- The local data format has no market cap column. Supply your own market cap frame.
- The functions use no random numbers and take no seed. No function raises its own error.

## Outputs

- `compute_exposures`: a frame with the price index and price columns, in the currency of the prices.
- `compute_short_long_exposure`: columns `Long` (zero or more) and `Short` (zero or less), in the currency of the prices.
- `compute_turnover` with prices: traded value per instrument and session, in the currency of the prices. Buys and sells both count, so the value is two-sided. Without prices: 0.0 or 1.0. `add_total=True` adds a `Total` column, the row sum with NaN skipped.
- `market_cap_participation`: with `trade_value=1`, the fraction of the company that the position holds. With the default, that fraction times 10⁸.
- `volume_participation`: a ratio. Multiply by 100 for percent.

`PortfolioCalculations.compute_turnover` is a different measure: half the sum of absolute weight changes. Weights change when prices move, so that measure includes price drift.

## Limits and silent cases

- `compute_exposures` does not compare the two indexes. Two frames with different dates but the same length multiply without a warning.
- `compute_short_long_exposure` skips a held position with a NaN price, and a cell present in only one frame. The sums can understate the exposure.
- `compute_turnover`, first row: with prices it is NaN, so an opening position on the first row is not counted. Without prices it is 1.0 for every column, also with zero units.
- `compute_turnover` without prices flags any nonzero change, also floating-point noise of 1e-12 units. A missing unit value gives 1.0 on its own row and the next row. With prices, the same rows are NaN.
- If the price index does not match the units index (for example a time zone difference), every traded value is NaN and `Total` is 0.0.
- With MultiIndex columns, `add_total=True` adds a column named `("Total", "")`.
- `market_cap_participation` reindexes the market cap to the dates of units times price without a forward fill. A missing date or a zero market cap gives NaN.
- `volume_participation` ignores `trade_value`. Zero volume gives NaN, also when nothing traded. Non-numeric values give NaN. A negative input gives a negative rate.
- Participation uses the same session's volume, which a trader does not know in advance. In weight mode, units scale with the account value, so participation scales with it too.

## Implementation and runnable examples

- [`exposures.py`](../backtester/portfolio/calc/exposures.py): the five functions.
- [W39 example](../strategies/example_weights_39_exposures_turnover.py): a monthly long/short book, with exposure, traded value, the 0/1 flag and participation.
- [`test_exposures.py`](../tests/test_exposures.py): hand-computed values for alignment, signs, traded value, the first row, the flag, the MultiIndex filter and the participation helpers.
- [Guide](../docs/exposures-turnover.md): usage and requirements. Results on real data are in its section "Sandbox results".

## Related engine examples

- [Check target weights and order limits](risk-management.md)
- [Separate a rebalance decision from its fill](rebalancing.md)
- [Combine strategy accounts in one book](strategy-book.md)

## Changelog

- 2026-12-30 — Link the related engine examples — ADR-431.

- 2026-12-05 — Add the exposure, turnover and volume participation description — owner request; research toolkit addition, unreleased.

## Roadmap

- `compute_exposures` will check that the price and unit indexes are equal. No delivery date is set.
- `compute_short_long_exposure` will return NaN instead of zero for a held position without a price. No delivery date is set.
- `compute_turnover` will raise an error when the price index does not match the units index. No delivery date is set.
- The 0/1 flag will accept a tolerance for floating-point noise. No delivery date is set.
- `compute_turnover` will offer an option to count the opening position on the first row. No delivery date is set.
- `volume_participation` will validate or take the absolute value of its input, and `trade_value` will be removed or implemented. No delivery date is set.
