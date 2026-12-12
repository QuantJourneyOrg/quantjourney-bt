Tags: backtester, research-toolkit, multiple-testing
Created: 2026-12-05
Updated: 2026-12-05
ADRs: ADR-431 (related execution correctness constraints)
Repos: quantjourney-bt

# Romano–Wolf stepdown for a family of strategy variants

Status: implemented in the source checkout. This addition is not a tagged package release.
The function `romano_wolf_stepdown` gives a corrected p-value for each strategy variant in a family.
It is in `backtester/validation/multiple_testing.py` and is exported by `backtester.validation`.

## What it answers

A research program often tests many variants: a parameter grid, an optimizer study or a list of rules.
A p-value is the probability of a result at least as good as the observed one when the variant has no true edge.
If you test 20 variants without an edge, about one of them can show p < 0.05 by chance.
The familywise error rate (FWER) is the probability of at least one false discovery in the family.

`romano_wolf_stepdown` answers this question: which variants beat their benchmark after you count every variant that you tried?
It controls the FWER. It is less strict than the Bonferroni correction, because it resamples all variants together and keeps their correlation.

Use it when you report the best variants of a search.
Do not use it for one strategy alone: the function needs at least two columns.
For one strategy, use a plain bootstrap or a permutation test.

## Module boundaries

| Name | Responsibility |
|---|---|
| `romano_wolf_stepdown` | Validate the input, compute the statistic, run the joint bootstrap and the stepdown, return one row for each variant. |
| `stationary_bootstrap_indices` (in `backtester.walkforward.statistics.aggregation`) | Draw one index sequence of random-length blocks. The function uses one sequence for all columns in each resample. |
| W32 example | Build 20 momentum variants, run them through the engine, and call the function on their active returns. |

## Use it

```python
from backtester.validation import romano_wolf_stepdown

active = variants.sub(benchmark, axis=0)  # T x K: daily return above the benchmark
table = romano_wolf_stepdown(active, statistic="sharpe", n_resamples=1999, seed=2026)
survivors = table[table["p_adjusted"] < 0.05]
```

Each column is one variant. Each row is one session. All columns use the same dates.

## How it works

1. The function computes one statistic for each variant. With `"sharpe"`, the statistic is the per-period mean excess return divided by its sample standard deviation. For an active return, this is the information ratio. With `"mean"`, it is the per-period mean return. The null hypothesis of each variant is that its statistic is zero or less.
2. The function draws `n_resamples` stationary-bootstrap index sequences. A stationary bootstrap resamples blocks of consecutive rows with random lengths and wraps around the end of the sample. This keeps the autocorrelation of each column. One index sequence is applied to all columns, so the correlation between variants is also kept.
3. For each resample b and variant k, it centers the statistic: `delta[b, k] = theta_b[k] - theta[k]`.
4. The single-test p-value of variant k compares `theta[k]` with its own centered values.
5. The stepdown starts with the best observed statistic. Each step compares the variant with the maximum of the centered values over the variants that remain. Then it removes the variant from the set. Adjusted p-values never decrease down the ranking.

```text
p_naive[k]    = (1 + #{b : delta[b, k] >= theta[k]}) / (B + 1)
p_adjusted[k] = max over earlier steps of (1 + #{b : max_{j in remaining} delta[b, j] >= theta[k]}) / (B + 1)
```

This is the basic, non-studentized form of the method of Romano and Wolf (2005).

## Inputs and contracts

- `returns`: a T x K `DataFrame` of per-period returns. K must be at least 2, and T must be at least 20. All values must be finite. Align the variants to one calendar before the call.
- `statistic`: `"sharpe"` (default) or `"mean"`. Another value raises `ValueError`.
- `n_resamples`: at least 100 (default 1000). The p-value resolution is about `1 / n_resamples`.
- `seed`: required, keyword-only, an integer. `None`, a `bool` or a float raises `TypeError`, because `None` would let NumPy draw a seed from the operating system.
- `expected_block`: the mean block length. The default is the rounded square root of T. A value below 1 raises `ValueError`.
- `risk_free_rate`: annual rate for `"sharpe"`, divided by `periods_per_year` (default 252) for each period.

Errors: fewer than two columns, fewer than 20 rows, a non-finite value or `n_resamples < 100` raise `ValueError`.

## Outputs

A `DataFrame` indexed by the variant names and sorted by the observed statistic, best first:

- `statistic`: the observed per-period statistic.
- `statistic_annualized`: the statistic times the square root of `periods_per_year` for `"sharpe"`; `NaN` for `"mean"`.
- `p_naive`: the single-test bootstrap p-value.
- `p_adjusted`: the Romano–Wolf FWER-adjusted p-value.
- `rank`: 1 for the best observed statistic.

## Limits and silent cases

- With `"sharpe"`, a variant with zero variance gets `NaN` statistics and p-values. The function logs a warning and leaves the variant out of the stepdown. With `"mean"`, it is tested like any other variant.
- With `"mean"`, the most volatile variant has the widest bootstrap spread, so it dominates the maximum. Prefer `"sharpe"` when variants have different volatility.
- The test counts only the columns that you pass. A variant that you dropped before the call still belongs to the family.
- The test does not correct for a benchmark that you chose after you saw the results.
- The Deflated Sharpe ratio in `backtester.walkforward.statistics` corrects only the best Sharpe ratio of a search. This function gives an adjusted p-value for each variant.

## Implementation and runnable examples

- [`multiple_testing.py`](../backtester/validation/multiple_testing.py): the function and its input checks.
- [`aggregation.py`](../backtester/walkforward/statistics/aggregation.py): the stationary-bootstrap index draw.
- [W32 example](../strategies/example_weights_32_multiple_testing.py): 20 momentum variants against an equal-weight basket.
- [Tests](../tests/test_multiple_testing.py): noise family, one real variant, identical columns, zero variance, determinism, monotonic p-values and input checks.
- [Research guide](../docs/multiple-testing.md): usage notes and the results on a local price file (section "Sandbox results").

## Changelog

- 2026-12-05 — Add the Romano–Wolf stepdown description — owner request; research toolkit addition, unreleased.

## Roadmap

- A studentized variant of the stepdown, which divides each statistic by its bootstrap standard error. No delivery date is set.
- A k-FWER option, which allows a fixed number of false discoveries. No delivery date is set.
