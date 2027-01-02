Tags: backtester, research-toolkit, validation, permutation-test
Created: 2026-12-05
Updated: 2027-01-02
ADRs: ADR-431 (related execution correctness constraints)
Repos: quantjourney-bt

# Monte Carlo permutation test of a strategy or a search

The 0.20.0 source distribution includes this guide.
A Monte Carlo permutation test (MCPT) scores a strategy on many permuted copies of its data, then ranks the real
score among the permuted scores. A permutation changes the time order of the data: it keeps some properties of the
data and destroys others. The code is in `backtester/validation/mcpt.py` and `backtester/validation/permutation.py`.

## What it answers

The test answers one question: does the result need the real time order of the data? The score is the value of the
metric for one return series. The scores of all permutations make the null distribution. The p-value tells you how
often the null distribution reached the real score. A low p-value tells you that permuted data rarely gave that score.
Use the test after a weight-mode backtest, or on a function that makes target weights from prices. When a parameter
search selected the strategy, use `run_training`: each permutation repeats the search, so the test includes the
selection of the best variant. Do not use the test as out-of-sample evidence: it uses the same data that made the
strategy (in-sample). Do not use it to test the selection of good instruments: a permuted market (a price frame
with permuted returns) keeps the full-period return of each instrument.

## Module boundaries

| Name | Responsibility |
|---|---|
| `MCPTConfig` | Settings that cannot change after construction: `mode`, `n_permutations`, `metric`, `cost_bps`, `weight_null`, `block_size`, `risk_free_rate`, `seed`, `store_null_paths`. It validates them. |
| `MCPTRunner(config)` | Runs one test. Each entry point runs one mode and must match `config.mode`. |
| `MCPTRunner.run`, `MCPTRunner.run_portfolio` | Mode `"signal_timing"`. `run` moves a weight path in time against fixed instrument returns. `run_portfolio` reads the weights and prices of a weight-mode backtest result, then calls `run`. |
| `MCPTRunner.run_bars` | Mode `"bar_permutation"`. Permutes the prices, then calls your `weight_fn` on each permuted market. |
| `MCPTRunner.run_training` | Mode `"training_process"`. Calls your `train_fn`, which runs the whole search, on each permuted market. |
| `MCPTResult` | The null distribution, p-value, z-score, verdict and display paths, with `null_quantiles()`, `summary()`, `to_dict()` and `save()`. |
| `circular_shift_weight_rows`, `block_permute_weight_rows`, `permute_weight_rows`, `resample_weight_rows` | The weight-path nulls. Each one takes a seeded `numpy.random.Generator` as `rng`. |
| `permute_bars` | Permutes the log returns of a price frame with one row order for all instruments. |

## Use it

```python
from backtester.validation import MCPTConfig, MCPTRunner

def weight_fn(prices):  # prices -> target weights; read only this frame
    above = prices > prices.rolling(50).mean()
    return above.astype(float) / prices.shape[1]

config = MCPTConfig(mode="bar_permutation", n_permutations=999, cost_bps=5.0, seed=2026)
result = MCPTRunner(config).run_bars(close, weight_fn)  # close: positive prices, dates x instruments
print(result.summary())
result.save("reports/mcpt")  # mcpt.json and mcpt_null_distribution.csv
```

## How it works

`run`, `run_portfolio` and `run_bars` use one scoring path for the real data and for each permutation. `W[t]` is the
weight row decided on date t, `r[t]` is the simple return of date t, and `rf = risk_free_rate / periods_per_year`.
The cost term applies only when `cost_bps` is set and not zero.

```text
held[t] = W[t-1], held[0] = 0;   turnover[t] = sum_i |W[t,i] - W[t-1,i]|, turnover[0] = sum_i |W[0,i]|
net[t]  = sum_i held[t,i] * r[t,i] - cost_bps * 1e-4 * turnover[t]
sharpe        = mean(net - rf) / std(net - rf, ddof=1)    per period; NaN only when the std is exactly 0
total_return  = prod(1 + net) - 1
profit_factor = sum of gains / sum of losses           +inf with gains and no losses; NaN with neither
p = (1 + count(null >= observed)) / (n_permutations + 1)
z = (observed - mean(finite null)) / std(finite null, ddof=1)
```

1. The runner scores the real data, then each permutation in the same way. `run_bars` calls `weight_fn` on each
   permuted market; `run_training` uses `float(train_fn(permuted))` as the score. A row is `NaN` when an instrument
   with a non-zero held weight has a non-finite return. The metric uses only finite rows; with fewer than 3, the
   score is `NaN`.
2. `numpy.random.default_rng(seed)` makes one generator for the run. Each permutation takes the next values from it.
   - `weight_null="circular_shift"` (default): all rows move by one offset from 1 to T - 1, with wrap-around.
   - `"block_permutation"`: contiguous blocks of `block_size` rows change order, and the last block can be shorter.
     The default size is round(sqrt(T)), at most T // 2 and at least 1. Blocks do not wrap.
   - `"row_permutation"`: single rows change order. This also destroys holding periods and turnover, so the result
     gets a warning. Use it only as a sensitivity check.
   - Bar permutation (`run_bars`, `run_training`): `permute_bars` takes the log returns, shuffles the rows where all
     instruments have a finite return with one order, and rebuilds each instrument from its first price. With the
     same `seed` and `n_permutations`, `run_bars` and `run_training` use the same permuted markets.
3. The runner calculates the p-value `p` and the z-score `z`. The p-value is right-tailed: a higher score is better.
   An undefined score blocks the test. Infinite scores keep their rank. A valid p-value is positive. Its
   resolution is about 1 / `n_permutations`. The verdict starts with "strong evidence" below 0.01, "evidence" below
   0.05 and "weak evidence — borderline" below 0.10; otherwise it is "consistent with luck (p >= 0.10)".

## Inputs and contracts

- `seed` is required, keyword-only and an integer (a Python `int` or a NumPy integer). `MCPTConfig` stores a NumPy
  integer in `seed`, `n_permutations`, `store_null_paths` or `block_size` as a Python `int`, so the JSON fingerprint
  of the result works.
- `run(weights, instrument_returns, *, periods_per_year=252, engine_nav_sharpe=None)`: weights are decided on date t
  and held over t + 1. Returns are simple returns. The runner reindexes the returns to the weight index and columns.
- `run_portfolio(portfolio_data, *, price_field="close")` reads `portfolio_data.weights`: the realized end-of-session
  weights, with price drift and the cash buffer, not the target weights. The returns are `pct_change(fill_method=None)` of
  `portfolio_data.instruments.get_prices(price_field)`. `periods_per_year` is `int(portfolio_data.periods_per_year)`,
  at least 1 (default 252).
- `run_bars(prices, weight_fn, *, periods_per_year=252)`: prices are positive, and leading `NaN` values are allowed.
  `weight_fn` must return a DataFrame. The runner reindexes it to the price index and columns: it removes extra dates
  and columns, and a missing date or column gives the "non-finite weights" error.
- `run_training(prices, train_fn, *, periods_per_year=252)`: `train_fn` returns one higher-is-better number. A loss
  or a drawdown score tests the wrong tail without a warning.

Errors:

- `TypeError`: `MCPTRunner()` has no config, or `seed` is missing, `None`, a `bool`, a float or another non-integer.
- `ValueError` from `MCPTConfig`: unknown `mode`, `metric` or `weight_null`; `n_permutations < 1`; `cost_bps < 0`;
  `block_size < 1`; `store_null_paths < 0`.
- `ValueError` from each entry point when it does not match `config.mode`. `run_portfolio` checks its weights first.
- `ValueError` from `run`: a column of `weights` is not in `instrument_returns`; `weights` contain `NaN` or `inf`, or
  have fewer than 2 rows; with `"block_permutation"`, `block_size` is not smaller than the number of rows.
- `ValueError` from `run_portfolio`: `portfolio_data.weights` is missing or empty.
- `ValueError` from `run_bars`: `weight_fn` returns no DataFrame, or weights that are not finite.
- `ValueError` from `permute_bars` (`run_bars`, `run_training`): a price at or below zero, a column with no finite
  price, or a `NaN` after the first price of a column (a gap or a missing last price).
- These errors occur after the real score (in `run_training`, after one full `train_fn` call): the `permute_bars`
  errors, a negative `seed` (NumPy `ValueError`), and a float `n_permutations`, `store_null_paths` or `block_size`
  (`TypeError`). `MCPTConfig` accepts that seed and those floats.
- Python, NumPy or pandas errors: `periods_per_year=0` in `run` or `run_bars`, or a negative value with `"sharpe"`;
  a duplicate index label; a `train_fn` result that is not a number; `MCPTRunner(None)` (at run time).

## Outputs

- `observed`: the real score; per period for `sharpe`. `observed_annualized` is `observed * sqrt(periods_per_year)`
  for `sharpe` in `run`, `run_portfolio` and `run_bars`, and `None` in other cases.
- `p_value` is `None` if the real score or any permutation score is undefined. The verdict reports the reason.
  The z-score is unavailable in this case. `z_score` is also `NaN` when the real score is infinite, when there are fewer than 2
  finite scores, or when their std is exactly 0.
- `null_distribution`: all `n_permutations` scores in run order, `NaN` included. `n_null_finite` counts the finite
  scores only. `null_quantiles()` gives `q01`, `q05`, `q25`, `q50`, `q75`, `q95` and `q99` of the finite scores,
  or `{}` when there are none.
- `seed`, `periods_per_year`, `config_dict` (all config fields) and `warnings` (strings). In `run_portfolio`,
  `engine_nav_sharpe` is `(mean - rf) / std(ddof=1)` of `portfolio_data.returns_for_metrics`; it is `None` when those
  returns are missing, have 2 values or fewer, or have a std of 0. In `run`, it is the value that you give.
- `observed_nav`, `null_nav_paths` and `nav_index`: growth of 1 for the real data and for the first
  `min(store_null_paths, n_permutations)` permutations. They are for display only, and a `NaN` row stays flat.
  They are `None` in `run_training` and when `store_null_paths=0`.
- `fingerprint`: the first 16 hexadecimal characters of a SHA-256 hash of the config, `observed`, `p_value` and
  `n_null_finite`.
- `save(output_dir)` makes the folder and writes over `mcpt.json` (the `to_dict()` keys, with no null distribution
  and no paths) and `mcpt_null_distribution.csv` (columns `permutation` and `null_<metric>`). It returns
  `{"json": path, "csv": path}`. It writes no figure and no pickle.

## Limits and silent cases

- Circular shift and past returns: when a rule chooses weights from a trailing window, some backward shifts let a
  weight earn returns inside the window that chose it (look-ahead). The window, the skip and the holding period set
  which shifts do this. For a trend rule, these permutations make the upper tail too long and the p-value too high.
  For a contrarian rule, they make the lower tail too long and the p-value too low. In both cases the z-score is not
  reliable. The code has no minimum-shift window. `run_bars` does not have this problem, because it makes the
  weights again from the permuted prices.
- The bar null keeps the full-period return and the last price of each instrument. A rule that prefers instruments
  with a high average return also scores well on permuted data. After a strong window, less of the fixed total is
  left for later dates. When one instrument starts late, the rows before its start stay in their real order for all
  instruments.
- The score is not the engine's account value. For `run` and `run_bars`, it holds each weight row for one date, with
  no cash buffer and a linear cost only. In `run_portfolio` the weights include drift, so with `cost_bps` the drift
  between rebalances counts as turnover.
- Warm-up rows with zero weight count as zero returns. They move the Sharpe ratio toward zero, and with
  `risk_free_rate > 0` they count as `-rf`. They do not change `total_return` or `profit_factor`.
- A weight path that does not change in time gives the same score for each weight-null permutation: the result is
  p = 1.0 and "consistent with luck", and the z-score has no meaning.
- The runner removes each `NaN` row from the metric without a warning. A weight date without a return gets a `NaN`
  return, and a moved weight can hold an instrument on a date with no finite return (for example, before a late
  start). So the real path and each permutation can use different rows. Extra return dates and columns are ignored.
- `run_portfolio` computes returns with `pct_change(fill_method=None)`. A price gap inside a series gives a `NaN`
  return on the gap date and on the next date. When the instrument is held on such a date, the runner removes the
  row from the metric without a warning; a `NaN` return under zero weight adds nothing. `run_bars` does not score a
  gap: `permute_bars` raises `ValueError` for a gap inside a series, so forward-fill the prices first.
- Settings that a mode does not use give no warning: `run` ignores `block_size` unless `weight_null` is
  `"block_permutation"`, and `run_bars` ignores `weight_null` and `block_size`.
  `run_training` also ignores `cost_bps`, `store_null_paths` and `risk_free_rate`, and `metric` is only a label.
- `MCPTConfig` accepts a `NaN` `cost_bps` and any `risk_free_rate`. A `NaN` cost makes the p-value unavailable.
- The code cannot check that `weight_fn` and `train_fn` read only the frame that they receive, or that the real and
  the permuted searches use the same search space and budget. Other data brings the real market into the null.
- `save` writes `NaN` and `Infinity` tokens. Strict JSON readers reject them.

## Implementation and runnable examples

- [`mcpt.py`](../backtester/validation/mcpt.py): config, runner, result, scoring, ranking and `save`.
- [`permutation.py`](../backtester/validation/permutation.py): the weight-path nulls and `permute_bars`.
- [W33](../strategies/example_weights_33_permutation_test.py): the three modes on a family of momentum rules.
- [`test_mcpt.py`](../tests/test_mcpt.py) and [`test_permutation.py`](../tests/test_permutation.py): run
  `python -m pytest -q tests/test_mcpt.py tests/test_permutation.py`.
- [Permutation test guide](../docs/permutation-test.md): results on real data are in "Sandbox results".

## Null distribution checks in 0.22.0

The signal timing test scores all paths on the same dates with complete instrument returns.
The warnings give the count of excluded dates and the count at the start of the history.
If one permutation has an undefined score, the result has no p-value.
Inspect the warnings and the stored null distribution before using the test.

## Changelog

- 2027-01-02 — Document null distribution checks in the local candidate — ADR-431.

- 2026-12-30 — Confirm that the 0.20.0 source distribution includes this guide — ADR-431.

- 2026-12-05 — Add the Monte Carlo permutation test description — owner request; research toolkit addition, unreleased.
- 2026-12-05 — Correct the price-gap note: `run_portfolio` drops a gap row only when the instrument is held, and `run_bars` raises for a gap — a probe found the first wording wrong; unreleased.

## Roadmap

- A minimum-shift window for the circular shift, which removes the look-ahead permutations. No delivery date is set.
- An evaluation window, so that warm-up rows with zero weight are not scored. No delivery date is set.
- Strict JSON in `save`, with `null` in place of `NaN` and `Infinity`. No delivery date is set.
- A public scoring function, so that a `train_fn` does not have to copy the score calculation. No delivery date is set.
