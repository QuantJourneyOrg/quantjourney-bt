Tags: backtester, research-toolkit, multiple-testing
Created: 2026-12-05
Updated: 2027-01-02
ADRs: ADR-431 (related execution correctness constraints)
Repos: quantjourney-bt

# Multiple testing and strategy selection

Use [selection diagnostics](#selection-diagnostics) for Sharpe statistics and overfitting.
Use the Romano–Wolf method below for adjusted p-values.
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
- `expected_block`: the mean block length. The default is the rounded square root of T. A value below 1 or at least T raises `ValueError`.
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

## Selection diagnostics

Since 0.18.0, [selection](../backtester/research/validation.py) counts distinct paths on the dates that enter the partitions.
Use it to check a parameter search within one strategy. Use [CPCV](combinatorial-validation.md) to reconstruct alternative test paths.
These functions take different inputs.

Pass `selection(panel, control, out, risk_free_rate=...)` a table of positive, finite daily net asset values (NAV).
Use at least 17 aligned observations and two uniquely named columns. Include the fixed control.
Use increasing unique dates. Supply an existing output directory for each run. The two CSV files use fixed names.
Use an explicit annual rate for reproducibility. Daily Sharpe equals (mean return − annual rate / 252) divided by sample standard deviation.
A constant full-sample series stops the calculation.

### Interpret the three statistics

- **Probabilistic Sharpe ratio (PSR)** compares the fixed control's daily Sharpe with zero.
- **Deflated Sharpe ratio (DSR)** compares the best full-sample Sharpe with a threshold for multiple trials.
  The threshold uses the population spread of trial Sharpes and the expected maximum across the supplied trial count.
  All columns count, including duplicates. This correction excludes searches outside the panel.
- **Probability of backtest overfitting (PBO)** measures how often training winners rank at or below the test median.
  A winner can have a positive return and still rank poorly against its peers.

For daily Sharpe S, threshold B and T returns, PSR is the standard normal cumulative probability at
`(S − B) × sqrt(T − 1) / sqrt(1 − skewness × S + (raw kurtosis − 1) × S² / 4)`.
The Sharpe helper uses the normal-return denominator if the variance expression is nonpositive.
DSR uses the winner's moments and the corrected threshold. Zero spread gives no extra penalty.
See the [threshold implementation](../backtester/walkforward/statistics/deflated_sharpe.py).

### Read the partition results

The engine drops up to seven trailing returns to form eight equal consecutive blocks.
It selects four training blocks in each of 70 combinations. The other four form the test sample.
Full-sample Sharpe statistics and `selection_returns.csv` retain the tail.
Only the partition sample determines `unique_paths` and `duplicates`.

The engine rounds each half's scores to 12 decimal places. Both halves need finite scores and more than one score value.
Each training winner gets its average test rank divided by the number of columns plus one.
Higher scores receive higher ranks. Average the failure indicators across tied winners, then across valid partitions.

| Field | Interpretation |
|---|---|
| `diagnostic_pbo` | Raw diagnostic with rank ≤ 0.5. Missing if no partition is valid. |
| `pbo` | Same evidence requirements as `headline_pbo`. |
| `strict_pbo_diagnostic` | Same calculation with rank < 0.5. The difference measures median ties. |
| `headline_pbo` | Report only with at least ten distinct paths and all 70 valid partitions. Otherwise return `None`. |
| `valid`, `omitted_tail`, `duplicates` | Evidence for the reporting decision |
| `matrix_sha256` | Digest of the exported daily return CSV |

For three columns, the middle rank is 2 / (3 + 1) = 0.5. It counts only under the inclusive rule.
A withheld headline means insufficient evidence. Do not display it as zero.

### Inspect a small search

Run from the repository root with the bundled price fixture.
The example compares lagged filters with no costs. It illustrates the evidence threshold.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
from backtester.research.validation import selection

bars = pd.read_csv("tests/fixtures/observations/prices_two_years.csv", parse_dates=["date"])
price = bars.loc[bars.symbol == "AAPL"].set_index("date").close
daily = price.pct_change(fill_method=None)
returns = pd.DataFrame({
    str(n): daily * (price > price.rolling(n).mean()).shift(1).astype(float)
    for n in (5, 20)
}).iloc[20:]
nav = (1 + returns).cumprod()
with TemporaryDirectory() as folder:
    out = Path(folder)
    stats = selection(nav, "5", out, risk_free_rate=0.0)
    assert stats["trials"] == 2 and stats["headline_pbo"] is None
    assert len(pd.read_csv(out / "selection.csv")) == 70
    print(stats["unique_paths"], stats["valid"], stats["omitted_tail"])
```

The first NAV is the starting observation. The engine computes returns between rows.
The fixture prints `2 70 5`. Two paths enter 70 valid partitions. The calculation excludes five final returns.
Inspect `selection.csv` for training winners, ranks and both failure measures.
The [tail regression case](../tests/unit/test_research_audit.py) starts with 82 NAV rows.
Of 81 returns, 80 enter the partitions. Two columns differ only on the last row.
Ten columns therefore produce nine distinct paths and no headline PBO.

## Related engine examples

- [Check performance ratios and turnover](performance-metrics.md)

## Changes in 0.21.1

Use a bootstrap block shorter than the sample.
The selection report records raw trials and distinct paths.
Duplicate paths do not change the rank or the deflated Sharpe ratio.

## Check evidence before ranking in 0.23.1

A diagnostic value describes the available partitions. Use the headline value for selection.
A missing out-of-sample Sharpe ratio gives an unverified verdict for deflated Sharpe and break-even costs.
A zero or negative score gives a red verdict. The statistics remain available for inspection.

## Changelog

- 2027-01-02 — Check evidence before ranking (0.23.1) — ADR-431.

- 2027-01-02 — Document the calculation and its limits — ADR-431.

- 2026-12-30 — Link the related engine examples — ADR-431.

- 2026-12-30 — Describe selection diagnostics and limits — ff3841f.

- 2026-12-05 — Add the Romano–Wolf stepdown description — owner request; research toolkit addition, unreleased.

## Roadmap

- A studentized variant of the stepdown, which divides each statistic by its bootstrap standard error. No delivery date is set.
- A k-FWER option, which allows a fixed number of false discoveries. No delivery date is set.
