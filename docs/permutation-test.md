# Test a strategy against scrambled markets

Use this check when you want to know if a strategy needs the real order of the prices. A Monte Carlo permutation test (MCPT) scores the strategy on many permuted copies of the data, and ranks the real score among them. The permuted copies keep some properties of the data and destroy others. The rank is the p-value.

```python
from backtester.validation import MCPTConfig, MCPTRunner

config = MCPTConfig(mode="bar_permutation", n_permutations=999, cost_bps=5.0, seed=2026)
result = MCPTRunner(config).run_bars(close, weight_fn)  # weight_fn: prices -> target weights
print(result.summary())
result.save("reports/mcpt")  # mcpt.json and mcpt_null_distribution.csv
```

The runner has one entry point for each mode. The mode in `MCPTConfig` must match the entry point.

- `run(weights, instrument_returns)` and `run_portfolio(portfolio_data)`, mode `"signal_timing"`. The weight path moves in time against fixed instrument returns. The default `weight_null="circular_shift"` rolls all rows by one random offset. `"block_permutation"` moves blocks of about the square root of the number of rows. `"row_permutation"` shuffles single rows and also destroys holding periods and turnover; use it only as a sensitivity check. `run_portfolio` reads the realized end-of-session weights (after price drift and the cash buffer, not the target weights) and the `close` prices of a weight-mode backtest. With `cost_bps`, the drift between rebalances also counts as turnover. It also reports the Sharpe ratio of the engine's account value for reference.
- `run_bars(prices, weight_fn)`, mode `"bar_permutation"`. Each permutation shuffles the daily log returns of all instruments with one shared order, rebuilds the prices from the first price, and calls `weight_fn` on the new prices. The permuted market keeps each instrument's set of daily returns, its first and last price, and the correlation between instruments on the same day. It destroys trends, autocorrelation and volatility clusters.
- `run_training(prices, train_fn)`, mode `"training_process"`. Each permutation runs your whole research process, for example a parameter search, on a permuted market. `train_fn` returns the score of the variant that the process selects. This mode counts the selection of the best variant. With the same seed and permutation count, `run_bars` and `run_training` use the same permuted markets.

How it works:

- The score is computed the same way for the real data and for every permutation. Weights decided on day t earn the instrument returns of day t + 1. `cost_bps` charges a linear cost on each path's own traded weight. The metric is the per-period Sharpe ratio (`"sharpe"`), `"total_return"` or `"profit_factor"`. In `run_training`, `train_fn` computes the score itself.
- The p-value is one-sided: (1 + the number of permutation scores at or above the real score) / (the number of permutation scores that are not `NaN` + 1). It can never be zero. `NaN` scores are dropped with a warning; infinite scores stay in the count.
- The result holds the full null distribution, quantiles, a z-score, a verdict, and up to `store_null_paths` account-value paths for a chart. `save` writes JSON and CSV only. It writes no figure and no pickle.

Requirements:

- An explicit integer `seed` (Python or NumPy). `MCPTConfig` has no default seed and rejects `None`, and `MCPTRunner` needs a config.
- Finite weights. Fill warm-up rows with 0.0, not `NaN`.
- For `run_bars` and `run_training`: positive prices without gaps inside the series or at its end. Leading gaps are allowed. `weight_fn` and `train_fn` must read only the prices that they receive.
- `n_permutations` of at least 1. Use several hundred. The p-value resolution is about `1 / n_permutations`.

Limits:

- A circular shift of a rule built on trailing returns can move the weights backward in time. Then a weight chosen from a return window can earn a return inside that window, and the null contains look-ahead paths. For a trend rule, these paths make the upper tail of the null too long and the p-value too high. For a contrarian rule, they lower the null and make the p-value too low. They inflate the null standard deviation, so the z-score is not reliable. `run_bars` has no such problem, because it rebuilds the weights from the permuted prices.
- The permuted market keeps each instrument's full-period return. A rule that prefers instruments with high average returns earns them on permuted data too. The test measures what the order of the returns adds, not the selection of good instruments. Each permuted market also ends at the real last price: an instrument with a strong ranking window has less of its fixed total left for later days.
- The score comes from held weights times returns. With `run` and `run_bars`, the weights are held as given every day. `run_portfolio` reads the engine's realized weights, which include drift and the cash buffer. The score is not the engine's account value, and it ignores cost models other than a linear rate.
- Warm-up rows with zero weight count as zero returns in the score. Every permutation has the same warm-up, so the comparison stays like-for-like. The zero rows pull the Sharpe ratio toward zero, and they count as a loss of the risk-free rate when `risk_free_rate` is above zero. They do not change `total_return` or `profit_factor`.
- The test is in-sample. It does not replace walk-forward validation.

## Sandbox results

[`example_weights_33_permutation_test.py`](../strategies/example_weights_33_permutation_test.py) tests cross-sectional momentum on 50 US large caps, 2,514 sessions from 31 October 2016 to 30 October 2026, with 999 permutations, seed 2026 and 5 basis points of cost. The score is the annualized Sharpe ratio of the daily return above the equal-weight basket. The 63-session, top-5 variant, the best of the 20 variants, scored 0.344. With shifted weights its p-value was 0.283. With scrambled prices it was 0.228. When the whole 20-variant search ran on each scrambled market, the p-value was 0.704: in 896 of 999 scrambled markets, another variant beat the 63-session, top-5 variant. For this rule, circular shifts from 22 to 106 sessions backward are look-ahead paths (see Limits), so the scrambled-prices result is the better single-variant test.

The focused tests cover a look-ahead strategy, a strategy without information, determinism, costs, the three weight nulls, `NaN` handling, the bar permutation invariants, the training mode, the shared permuted markets, `run_portfolio`, `save`, and the required seed. Run `python -m pytest -q tests/test_mcpt.py tests/test_permutation.py`.

[Technical reference](../_docs/permutation-test.md)
