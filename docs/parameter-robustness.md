# Check whether the best parameter is a plateau or a spike

Use this check after a parameter search on two parameters, for example a lookback and a portfolio size. Score every cell of the grid on an in-sample window, select the best cell on that score only, and score the same cells again on a later out-of-sample window. The check then measures how much of the in-sample ranking survives out of sample, and how the out-of-sample scores look around the selected cell.

```python
from backtester.research import EvaluationRecord, ParameterStudy
from backtester.walkforward.statistics.parameter_topology import analyze_parameter_study

records = [
    EvaluationRecord(run_id="grid", fold_id=0, split=split, trial_id=i, params=params,
                     metric_name="sharpe", metric_value=score, seed=2026)
    for split, scores in (("is", is_scores), ("oos", oos_scores))
    for i, (params, score) in enumerate(zip(grid, scores))
]
study = ParameterStudy(run_id="grid", fold_id=0, metric_name="sharpe", records=tuple(records))
best = max(study.records_for("is"), key=lambda record: record.metric_value)
topology = analyze_parameter_study(
    study, param_x="lookback", param_y="stocks", selected_params=best.params
)
print(topology.to_dict())
```

You build the records. The walk-forward engine does not build a `ParameterStudy` for you. An `EvaluationRecord` is one score of one parameter set on one split (`"is"` or `"oos"`). The `trial_id` pairs the two splits: give each cell one id and use it in both splits. The `seed` is a required keyword. It records the seed of the run that produced the score. The library never picks one, and `EvaluationRecord.from_dict` rejects a record without a seed.

What it measures (`FoldParameterTopology`):

- `spearman` and `pearson`: the rank and linear correlation between the in-sample and out-of-sample scores of all complete pairs. A value near 1 means the in-sample ranking transfers. A value near 0 means it does not.
- `top_quantile_overlap`: the share of the best `top_fraction` of cells in sample (default 20%) that are also in the best `top_fraction` out of sample. It moves in steps of `1 / k`, with `k = ceil(n * top_fraction)`. If the scores were unrelated, the expected overlap would be about `top_fraction`.
- `selected_is`, `selected_oos` and `selected_oos_percentile`: the scores of the selected cell, and the percentile rank of its out-of-sample score among all cells (1.0 is the best cell).
- `selected_local_oos_mean` and `selected_local_oos_dispersion`: the mean and the population standard deviation (`ddof=0`) of the out-of-sample scores in the neighbourhood of the selected cell. The neighbourhood is the selected cell and the cells one grid step away on each axis: up to 3 x 3 cells, fewer at an edge. A grid step is one position in the sorted list of values, not a fixed distance.
- `is_plateau_size`, `is_plateau_fraction` and `plateau_oos_survival`: the in-sample plateau is the set of cells whose in-sample score is within `plateau_tolerance_fraction` (default 10%) of the in-sample range below the best score. The cells do not have to be next to each other on the grid. `plateau_oos_survival` is the share of the plateau cells that are among the same number of best cells out of sample.
- `median_degradation`: the median of out-of-sample minus in-sample score. `median_retention`: the median ratio of out-of-sample to in-sample score, only for cells whose in-sample score is above `retention_min_is`. Retention is off by default.

`aggregate_parameter_topology` summarizes several folds. It gives the median of each measure over the folds with a valid topology. With `studies=...`, it also gives one `ParameterTopologyCell` for each grid coordinate: the median out-of-sample score over the folds, the interquartile range, the share of folds above `positive_threshold`, and the median degradation.

How it works:

- `ParameterStudy.paired_frame()` keeps only complete pairs. A pair is dropped if the in-sample record failed, the out-of-sample record is missing or failed, the score is not finite, or the parameters of the two records differ. `audit_frame()` shows every in-sample cell with its `pair_status`.
- The functions only read the records. They do not select parameters. Select on the in-sample scores before you call them, so that the out-of-sample scores cannot change the selection.
- `write_jsonl` and `read_jsonl` store the records as strict JSON Lines. A non-finite score is written as `null` and read back as `NaN`.

Requirements and limits:

- At least three complete pairs and non-constant scores in both splits. Otherwise `available` is `False` and `reason` says why.
- Higher scores must be better. Keep negative drawdowns as they are. A smaller loss already has a higher score. Negate positive loss magnitudes or volatility.
- Use one run, fold and metric per study. Each trial ID can occur only once in each split. The constructor rejects invalid records.
- `selected_params` must match the stored parameters exactly, after JSON encoding. Take it from the in-sample record. A NumPy integer such as `np.int64(63)` does not match the integer `63`. If no record matches, the selected fields are `None` and the function does not raise an error.
- The local statistics need numeric parameter values. The in-sample plateau is a count of near-best cells, not a measure of how smooth the surface is.
- The correlations have no p-value. The scores of neighbouring cells are often strongly correlated, so 30 cells are not 30 independent observations.
- The windows are your responsibility. A score at a date must use only data up to that date, and the out-of-sample window must come after the in-sample window.

## Sandbox results

[`example_weights_35_parameter_robustness.py`](../strategies/example_weights_35_parameter_robustness.py) runs 30 cross-sectional momentum settings on the 50-stock file: lookbacks of 42 to 252 sessions and 5 to 25 stocks, with stocks picked at month-end, equal weights reset every session, and 5 basis points of trading cost. The score is the annualized Sharpe ratio of the daily net returns. With the fixed split (in-sample 2018 to 2021, out-of-sample January 2022 to October 2026), the best in-sample cell was a 126-session lookback with 10 stocks. Its Sharpe ratio fell from 1.127 to 0.572, at the 26.7th percentile of the 30 out-of-sample scores. The rank correlation was 0.057, and 1 of the 6 best in-sample cells stayed in the best 6 out of sample. The out-of-sample neighbourhood had a mean of 0.559 and a dispersion of 0.100. Only 2 cells were on the in-sample plateau, and neither was among the 2 best out of sample. Over six rolling folds (three years in sample, the next calendar year out of sample), the median rank correlation was -0.076 and the median out-of-sample rank of the selected cell was the 15th percentile. The 50 stocks are today's survivors, not a point-in-time universe, so the scores carry survivorship bias.

The focused tests cover the required seed, perfect and reversed rank transfer, constant scores, pairing failures, strict JSON Lines, the local neighbourhood, the plateau count and the fold aggregate. Run `python -m pytest -q tests/test_parameter_topology.py`.

[Technical reference](../_docs/parameter-robustness.md)
