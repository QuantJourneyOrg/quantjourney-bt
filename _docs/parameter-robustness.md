Tags: backtester, research-toolkit, parameter-robustness, walk-forward
Created: 2026-12-05
Updated: 2026-12-30
ADRs: ADR-431 (related execution correctness constraints)
Repos: quantjourney-bt

# Parameter robustness: in-sample and out-of-sample parameter topology

The 0.20.0 source distribution includes this guide.
This feature compares the scores of one parameter grid on an in-sample window and on a later out-of-sample window.
It tells whether the best in-sample setting and its neighbours keep their rank in the later window.
The record types are in `backtester.research`. The statistics are in `backtester.walkforward.statistics`.

## What it answers

A parameter search always finds a best cell. A plateau is a region of the grid where neighbouring cells score about the same.
A spike is one cell that scores far above its neighbours. A spike often fits the noise of the window that selected it.
In-sample (IS) means the window that selects the parameters. Out-of-sample (OOS) means a later window that the selection did not see.

Use this feature after a search over two parameters, when you can score every cell on both windows.
Use several walk-forward folds when you have enough data.
Do not use it as a significance test, as a parameter optimizer, or for one parameter only.

## Module boundaries

| Public name | Responsibility |
|---|---|
| `EvaluationRecord` | One immutable score: one parameter set, one split (`"is"` or `"oos"`), one fold, one seed. |
| `ParameterStudy` | All records of one fold. Pairs IS and OOS records, audits them and reads or writes JSON Lines. |
| `analyze_parameter_study` | Computes the topology measures of one fold. Returns `FoldParameterTopology`. |
| `aggregate_parameter_topology` | Takes the median of the fold measures and builds one `ParameterTopologyCell` for each grid coordinate. Returns `ParameterTopologySummary`. |

The functions only read records. They do not select parameters, run strategies or draw figures.
The walk-forward engine does not build a `ParameterStudy`. The caller builds the records.

## Use it

```python
from backtester.research import EvaluationRecord, ParameterStudy
from backtester.walkforward.statistics import aggregate_parameter_topology, analyze_parameter_study

records = [
    EvaluationRecord(run_id="grid", fold_id=0, split=split, trial_id=i, params=params,
                     metric_name="sharpe", metric_value=score, seed=2026)
    for split, scores in (("is", is_scores), ("oos", oos_scores))
    for i, (params, score) in enumerate(zip(grid, scores))
]
study = ParameterStudy(run_id="grid", fold_id=0, metric_name="sharpe", records=tuple(records))
best = max(study.records_for("is"), key=lambda record: record.metric_value)  # select on IS only
fold = analyze_parameter_study(study, param_x="lookback", param_y="stocks", selected_params=best.params)
summary = aggregate_parameter_topology(
    [fold], param_x="lookback", param_y="stocks", metric_name="sharpe", studies=[study]
)
```

## How it works

1. `ParameterStudy.audit_frame()` matches the IS and OOS record of each `trial_id`. It gives each IS record a `pair_status`:
   `is_failed`, `missing_oos`, `parameter_mismatch`, `oos_failed` or `complete`.
   A record fails when its `status` is not `"COMPLETE"` or its score is not finite.
   A mismatch compares the canonical JSON of the two parameter sets (sorted keys, `default=str`).
2. `paired_frame()` keeps the complete pairs. Each analysis uses this one population of cells.
3. `analyze_parameter_study` computes these measures:

```text
spearman, pearson     = corr(IS scores, OOS scores); None if n < 3 or a split is constant
top_quantile_overlap  = |top_k(IS) ∩ top_k(OOS)| / k,  k = max(1, ceil(n * top_fraction))
selected_oos_percentile = average rank of the selected OOS score / n   (1.0 = best)
local mean, dispersion  = mean and population std (ddof=0) of OOS scores in the
                          neighbourhood: |x index - x*| <= 1 and |y index - y*| <= 1
plateau P             = {c : IS_c >= max IS - tolerance * (max IS - min IS)}
plateau_oos_survival  = |P ∩ top_|P|(OOS)| / |P|
median_degradation    = median(OOS_c - IS_c)
median_retention      = median(OOS_c / IS_c) over cells with IS_c > retention_min_is
```

   An index is a position in the sorted list of distinct values on one axis. It is not a distance.
   A correlation within `1e-12` of ±1 is reported as exactly ±1.
4. `aggregate_parameter_topology` takes the median of each measure over the folds with `available=True`.
   With `studies`, it first takes the median of duplicate coordinates inside each fold.
   Then, for each coordinate, it reports the median OOS score, the interquartile range, the share of folds
   with an OOS score above `positive_threshold` and the median degradation.

## Inputs and contracts

- `seed` is a required keyword-only field of `EvaluationRecord`. A record without it raises `TypeError`.
  The library never picks a seed. A deterministic grid records the seed only as a label.
- `EvaluationRecord.from_dict` raises `KeyError` when `run_id`, `fold_id`, `split`, `trial_id`, `metric_name` or `seed` is missing.
  `ParameterStudy.read_jsonl` uses `from_dict`, so an old file without seeds raises `KeyError`.
- Use the same `trial_id` for the IS and the OOS record of one cell. Use a new `trial_id` for each cell.
- Higher scores must be better. Negate positive loss magnitudes. Keep signed negative drawdowns unchanged.
- Take `selected_params` from the selected IS record. It must be equal to the stored parameters after JSON encoding.
- Defaults: `top_fraction=0.2`, `retention_min_is=None` (retention off), `plateau_tolerance_fraction=0.1`, `positive_threshold=0.0`.
- The windows are the caller's responsibility. Each score must use only data available at its date.
  The OOS window must come after the IS window.

## Outputs

- `FoldParameterTopology`: `n_pairs`, `spearman`, `pearson`, `top_quantile_overlap`, `median_degradation`,
  `median_retention`, `selected_is`, `selected_oos`, `selected_oos_percentile`, `selected_local_oos_mean`,
  `selected_local_oos_dispersion`, `is_plateau_size`, `is_plateau_fraction`, `plateau_oos_survival`,
  the settings, `available` and `reason`. Scores keep the unit of `metric_value`. Fractions are between 0 and 1.
- `available` is `True` when the rank correlation exists. Otherwise `reason` is one of:
  `"only N complete IS/OOS pairs (need >= 3)"`, `"constant or non-finite IS/OOS topology"`, or
  `"missing topology parameter columns: ..."`.
- `ParameterTopologySummary`: the fold medians, `n_available_folds`, `n_coordinate_folds`, `cells`, `folds`,
  `available` and `reason` (`"no fold has a valid non-constant paired topology"` when no fold is available).
- `ParameterTopologyCell`: `n_folds`, `fold_coverage`, `median_oos`, `oos_iqr`, `positive_fold_fraction`, `median_degradation`.
- Each result has `to_dict()`. The cell method needs `param_x` and `param_y`. `write_jsonl` writes strict JSON: a non-finite value becomes `null`.

## Limits and silent cases

- No p-value. Neighbouring cells are often correlated, so the cells are not independent observations.
- The plateau is a count of near-best cells anywhere on the grid, relative to the grid range. It is not spatial.
  The local statistics are spatial, but they use OOS scores only.
- If `selected_params` matches no record, the selected fields are `None` and no error is raised.
  A NumPy integer such as `numpy.int64(126)` does not match the stored integer `126`.
- Non-numeric parameter values give `None` local statistics. The other measures still work.
- With more than two parameters, the neighbourhood ignores the other parameters.
- When `available` is `False`, the overlap and plateau fields can still hold values. Read `available` first.
- Each split requires unique trial IDs. Only `"is"` and `"oos"` are valid splits. An OOS record alone cannot form a pair.
- `top_fraction`, `plateau_tolerance_fraction` and `retention_min_is` are not validated.
  For example, a negative tolerance gives an empty plateau.
- `ParameterStudy` checks the run, fold and metric of each record. This check also applies to `read_jsonl`.
- JSON Lines turn a non-finite parameter value into `null`, so it reads back as `None`.

## Implementation and runnable examples

- Records: [`../backtester/research/evaluation.py`](../backtester/research/evaluation.py)
- Statistics: [`../backtester/walkforward/statistics/parameter_topology.py`](../backtester/walkforward/statistics/parameter_topology.py)
- Example W35: [`../strategies/example_weights_35_parameter_robustness.py`](../strategies/example_weights_35_parameter_robustness.py)
- Tests: [`../tests/test_parameter_topology.py`](../tests/test_parameter_topology.py)
- Guide and real-data results: [`../docs/parameter-robustness.md`](../docs/parameter-robustness.md), section "Sandbox results"

## Related engine examples

- [Interpret chronological walk-forward results](walk-forward-validation.md)

## Changelog

- 2026-12-30 — Link the related engine examples — ADR-431.

- 2026-12-12 — Check trial identities and explain the sign of a drawdown. — ADR-431.

- 2026-12-05 — Add the parameter robustness description — owner request; research toolkit addition, unreleased.

## Roadmap

- Add a spatial in-sample plateau measure, based on neighbouring cells. No delivery date is set.
- Add an in-sample local mean around the selected cell. No delivery date is set.
- Raise an error, or normalize types, when `selected_params` matches no record. No delivery date is set.
- Accept an optional seed (`int | None`) for deterministic evaluations. No delivery date is set.
- Compute a combinatorially symmetric cross-validation (CSCV) overfitting probability from a `ParameterStudy`. No delivery date is set.
