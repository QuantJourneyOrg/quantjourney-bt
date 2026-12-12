# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Evaluation records and in-sample/out-of-sample parameter-topology statistics."""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

from backtester.research import EvaluationRecord, ParameterStudy
from backtester.walkforward.statistics.parameter_topology import (
    aggregate_parameter_topology,
    analyze_parameter_study,
)

SEED = 7


def _study(
    is_values: list[float],
    oos_values: list[float],
    *,
    fold_id: int = 0,
) -> ParameterStudy:
    records = []
    for trial_id, (is_value, oos_value) in enumerate(zip(is_values, oos_values, strict=True)):
        params = {"fast": trial_id % 3, "slow": trial_id // 3}
        records.extend(
            [
                EvaluationRecord(
                    run_id="run-1",
                    fold_id=fold_id,
                    split="is",
                    trial_id=trial_id,
                    params=params,
                    metric_name="sharpe",
                    metric_value=is_value,
                    seed=SEED,
                ),
                EvaluationRecord(
                    run_id="run-1",
                    fold_id=fold_id,
                    split="oos",
                    trial_id=trial_id,
                    params=params,
                    metric_name="sharpe",
                    metric_value=oos_value,
                    seed=SEED,
                    metadata={"diagnostic_only": True},
                ),
            ]
        )
    return ParameterStudy(
        run_id="run-1",
        fold_id=fold_id,
        metric_name="sharpe",
        records=tuple(records),
    )


def _record_dict() -> dict:
    return _study([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]).records[0].to_dict()


# --- seed contract -----------------------------------------------------------


def test_seed_is_a_required_keyword() -> None:
    seed_field = next(f for f in dataclasses.fields(EvaluationRecord) if f.name == "seed")
    assert seed_field.default is dataclasses.MISSING
    assert seed_field.kw_only
    with pytest.raises(TypeError, match="seed"):
        EvaluationRecord(  # type: ignore[call-arg]  # no seed on purpose
            run_id="run-1",
            fold_id=0,
            split="is",
            trial_id=0,
            params={"fast": 1},
            metric_name="sharpe",
            metric_value=1.0,
        )


def test_from_dict_rejects_a_missing_seed() -> None:
    payload = _record_dict()
    assert EvaluationRecord.from_dict(payload).seed == SEED
    del payload["seed"]
    with pytest.raises(KeyError, match="seed"):
        EvaluationRecord.from_dict(payload)


def test_read_jsonl_rejects_a_line_without_seed(tmp_path) -> None:
    payload = _record_dict()
    del payload["seed"]
    path = tmp_path / "records.jsonl"
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    with pytest.raises(KeyError, match="seed"):
        ParameterStudy.read_jsonl(path, run_id="run-1", fold_id=0, metric_name="sharpe")


def test_jsonl_round_trip_keeps_each_seed(tmp_path) -> None:
    study = _study([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    path = study.write_jsonl(tmp_path / "records.jsonl")
    restored = ParameterStudy.read_jsonl(path, run_id="run-1", fold_id=0, metric_name="sharpe")
    assert [record.seed for record in restored.records] == [SEED] * len(study.records)


# --- rank transfer, pairing and persistence ----------------------------------


def test_identical_topology_has_perfect_rank_transfer() -> None:
    values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    metrics = analyze_parameter_study(
        _study(values, values),
        param_x="fast",
        param_y="slow",
        selected_params={"fast": 2, "slow": 2},
        retention_min_is=0.0,
    )

    assert metrics.available
    assert metrics.spearman == 1.0
    assert metrics.pearson == 1.0
    assert metrics.top_quantile_overlap == 1.0
    assert metrics.median_degradation == 0.0
    assert metrics.median_retention == 1.0
    assert metrics.selected_oos_percentile == 1.0
    assert metrics.plateau_oos_survival == 1.0


def test_retention_is_disabled_by_default_and_masks_weak_or_negative_is() -> None:
    study = _study([-0.5, 0.01, 0.5, 1.0], [-0.4, 0.5, 0.25, 0.5])

    disabled = analyze_parameter_study(
        study,
        param_x="fast",
        param_y="slow",
        selected_params={"fast": 0, "slow": 0},
    )
    guarded = analyze_parameter_study(
        study,
        param_x="fast",
        param_y="slow",
        selected_params={"fast": 0, "slow": 0},
        retention_min_is=0.25,
    )

    assert disabled.median_retention is None
    assert guarded.median_retention == 0.5
    assert guarded.retention_min_is == 0.25


def test_reversed_topology_has_negative_rank_transfer() -> None:
    values = [float(i) for i in range(1, 10)]
    metrics = analyze_parameter_study(
        _study(values, list(reversed(values))),
        param_x="fast",
        param_y="slow",
        selected_params={"fast": 2, "slow": 2},
    )

    assert metrics.available
    assert metrics.spearman == -1.0
    assert metrics.top_quantile_overlap == 0.0


def test_constant_topology_abstains() -> None:
    metrics = analyze_parameter_study(
        _study([1.0] * 9, [0.5] * 9),
        param_x="fast",
        param_y="slow",
        selected_params={"fast": 0, "slow": 0},
    )

    assert not metrics.available
    assert metrics.spearman is None
    assert "constant" in (metrics.reason or "")


def test_pairing_fails_closed_on_parameter_mismatch() -> None:
    study = _study([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    records = list(study.records)
    mismatched = records[1]
    records[1] = EvaluationRecord(
        run_id=mismatched.run_id,
        fold_id=mismatched.fold_id,
        split="oos",
        trial_id=mismatched.trial_id,
        params={"fast": 999, "slow": 999},
        metric_name=mismatched.metric_name,
        metric_value=mismatched.metric_value,
        seed=mismatched.seed,
    )
    changed = ParameterStudy(
        run_id=study.run_id,
        fold_id=study.fold_id,
        metric_name=study.metric_name,
        records=tuple(records),
    )

    assert len(changed.paired_frame()) == 2
    assert "parameter_mismatch" in set(changed.audit_frame()["pair_status"])


def test_failed_and_non_finite_oos_records_are_not_ranked() -> None:
    study = _study([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    records = list(study.records)
    failed = records[-1]
    records[-1] = EvaluationRecord(
        run_id=failed.run_id,
        fold_id=failed.fold_id,
        split="oos",
        trial_id=failed.trial_id,
        params=failed.params,
        metric_name=failed.metric_name,
        metric_value=float("nan"),
        status="FAIL",
        seed=failed.seed,
    )
    changed = ParameterStudy(
        run_id=study.run_id,
        fold_id=study.fold_id,
        metric_name=study.metric_name,
        records=tuple(records),
    )

    assert len(changed.paired_frame()) == 2
    assert "oos_failed" in set(changed.audit_frame()["pair_status"])


def test_jsonl_round_trip_is_strict_json(tmp_path) -> None:
    study = _study([1.0, 2.0, 3.0], [1.0, 2.0, np.nan])
    path = study.write_jsonl(tmp_path / "records.jsonl")
    for line in path.read_text().splitlines():
        assert "NaN" not in line
        json.loads(line)

    restored = ParameterStudy.read_jsonl(
        path,
        run_id="run-1",
        fold_id=0,
        metric_name="sharpe",
    )
    assert len(restored.records) == len(study.records)


# --- local statistics, plateau and abstention --------------------------------


def test_local_oos_statistics_use_the_neighbouring_grid_cells() -> None:
    values = [float(i) for i in range(9)]  # trial t sits at fast=t % 3, slow=t // 3
    study = _study(values, values)

    centre = analyze_parameter_study(
        study, param_x="fast", param_y="slow", selected_params={"fast": 1, "slow": 1}
    )
    corner = analyze_parameter_study(
        study, param_x="fast", param_y="slow", selected_params={"fast": 0, "slow": 0}
    )

    # The centre sees all nine cells; the corner sees itself and three neighbours.
    assert centre.selected_local_oos_mean == pytest.approx(4.0)
    assert centre.selected_local_oos_dispersion == pytest.approx(float(np.std(values)))
    assert corner.selected_local_oos_mean == pytest.approx(2.0)
    assert corner.selected_local_oos_dispersion == pytest.approx(math.sqrt(2.5))


def test_plateau_counts_near_best_in_sample_cells_anywhere_on_the_grid() -> None:
    is_values = [0.0, 0.5, 0.95, 1.0, 0.2, 0.3, 0.92, 0.1, 0.4]
    oos_values = [0.0, 0.9, 0.8, 0.1, 0.2, 0.3, 0.7, 0.4, 0.5]
    metrics = analyze_parameter_study(
        _study(is_values, oos_values),
        param_x="fast",
        param_y="slow",
        selected_params={"fast": 0, "slow": 1},
    )

    # Trials 2, 3 and 6 lie within 10% of the range below the best. Trial 2 is not next
    # to trials 3 and 6 on the grid, but it still counts.
    assert metrics.is_plateau_size == 3
    assert metrics.is_plateau_fraction == pytest.approx(3 / 9)
    # The three best out-of-sample trials are 1, 2 and 6: two of the plateau survive.
    assert metrics.plateau_oos_survival == pytest.approx(2 / 3)
    assert metrics.selected_is == 1.0
    assert metrics.selected_oos == pytest.approx(0.1)


def test_unmatched_selected_params_leave_the_selected_fields_empty() -> None:
    values = [float(i) for i in range(9)]
    study = _study(values, values)
    for selected in ({"fast": 7, "slow": 7}, {"fast": np.int64(2), "slow": np.int64(2)}):
        metrics = analyze_parameter_study(
            study, param_x="fast", param_y="slow", selected_params=selected
        )
        assert metrics.available
        assert metrics.selected_is is None
        assert metrics.selected_oos_percentile is None
        assert metrics.selected_local_oos_mean is None


def test_missing_parameter_column_abstains() -> None:
    metrics = analyze_parameter_study(
        _study([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),
        param_x="lookback",
        param_y="slow",
        selected_params={"fast": 0, "slow": 0},
    )

    assert not metrics.available
    assert metrics.reason == "missing topology parameter columns: lookback"


# --- aggregation across folds ------------------------------------------------


def test_aggregate_uses_available_folds_only() -> None:
    good = analyze_parameter_study(
        _study(list(range(9)), list(range(9))),
        param_x="fast",
        param_y="slow",
        selected_params={"fast": 2, "slow": 2},
    )
    constant = analyze_parameter_study(
        _study([1.0] * 9, [1.0] * 9),
        param_x="fast",
        param_y="slow",
        selected_params={"fast": 0, "slow": 0},
    )
    summary = aggregate_parameter_topology(
        [good, constant], param_x="fast", param_y="slow", metric_name="sharpe"
    )

    assert summary.available
    assert summary.n_available_folds == 1
    assert summary.median_spearman == 1.0


def test_aggregate_builds_exact_coordinate_oos_surfaces_across_folds() -> None:
    first = _study(
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        fold_id=0,
    )
    second = _study(
        [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1],
        fold_id=1,
    )
    fold_metrics = [
        analyze_parameter_study(
            study,
            param_x="fast",
            param_y="slow",
            selected_params={"fast": 2, "slow": 2},
        )
        for study in (first, second)
    ]

    summary = aggregate_parameter_topology(
        fold_metrics,
        param_x="fast",
        param_y="slow",
        metric_name="sharpe",
        studies=[first, second],
        positive_threshold=0.0,
    )

    assert summary.n_coordinate_folds == 2
    assert len(summary.cells) == 9
    first_cell = summary.cells[0]
    assert first_cell.n_folds == 2
    assert first_cell.fold_coverage == 1.0
    assert first_cell.median_oos == 0.2
    assert first_cell.oos_iqr == 0.1
    assert first_cell.positive_fold_fraction == 1.0


def test_coordinate_aggregate_reduces_duplicate_trials_within_fold_first() -> None:
    def duplicate_study(fold_id: int, oos_values: list[float]) -> ParameterStudy:
        records = []
        for trial_id, oos_value in enumerate(oos_values):
            params = {"fast": 1, "slow": 10}
            for split, value in (("is", 1.0), ("oos", oos_value)):
                records.append(
                    EvaluationRecord(
                        run_id="duplicate-run",
                        fold_id=fold_id,
                        split=split,
                        trial_id=trial_id,
                        params=params,
                        metric_name="sharpe",
                        metric_value=value,
                        seed=SEED,
                    )
                )
        return ParameterStudy(
            run_id="duplicate-run",
            fold_id=fold_id,
            metric_name="sharpe",
            records=tuple(records),
        )

    first = duplicate_study(0, [0.0, 100.0])
    second = duplicate_study(1, [0.0])
    summary = aggregate_parameter_topology(
        [],
        param_x="fast",
        param_y="slow",
        metric_name="sharpe",
        studies=[first, second],
    )

    assert len(summary.cells) == 1
    # Fold 0 contributes its within-fold median 50 once; fold 1 contributes 0.
    assert summary.cells[0].median_oos == 25.0
    assert summary.cells[0].n_folds == 2


def test_study_checks_record_identity_before_pairing() -> None:
    train = EvaluationRecord(
        run_id="run",
        fold_id=0,
        split="is",
        trial_id=0,
        params={"x": 1},
        metric_name="sharpe",
        metric_value=0.5,
        seed=7,
    )
    later = dataclasses.replace(train, split="oos")
    for record in (
        dataclasses.replace(later, fold_id=1),
        dataclasses.replace(later, run_id="other"),
        dataclasses.replace(later, metric_name="return"),
        train,
    ):
        with pytest.raises(ValueError):
            ParameterStudy("run", 0, "sharpe", (train, record))
