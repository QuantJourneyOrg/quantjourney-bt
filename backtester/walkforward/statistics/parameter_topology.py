# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""IS/OOS parameter-topology statistics.

All functions operate on immutable research records. They never select or
mutate strategy parameters; OOS data is diagnostic only.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from backtester.research.evaluation import ParameterStudy


def _plain_value(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


@dataclass(frozen=True)
class ParameterTopologyCell:
    """Exact-coordinate OOS aggregate across walk-forward folds."""

    param_x_value: Any
    param_y_value: Any
    n_folds: int
    fold_coverage: float
    median_oos: float
    oos_iqr: float
    positive_fold_fraction: float
    median_degradation: float

    def to_dict(self, *, param_x: str, param_y: str) -> dict[str, Any]:
        return {
            param_x: _plain_value(self.param_x_value),
            param_y: _plain_value(self.param_y_value),
            "n_folds": self.n_folds,
            "fold_coverage": self.fold_coverage,
            "median_oos": self.median_oos,
            "oos_iqr": self.oos_iqr,
            "positive_fold_fraction": self.positive_fold_fraction,
            "median_degradation": self.median_degradation,
        }


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


@dataclass(frozen=True)
class FoldParameterTopology:
    """Topology diagnostics for one walk-forward fold."""

    fold_id: int
    param_x: str
    param_y: str
    metric_name: str
    n_pairs: int
    spearman: float | None
    pearson: float | None
    top_quantile_overlap: float | None
    median_degradation: float | None
    median_retention: float | None
    retention_min_is: float | None
    selected_is: float | None
    selected_oos: float | None
    selected_oos_percentile: float | None
    selected_local_oos_mean: float | None
    selected_local_oos_dispersion: float | None
    is_plateau_size: int | None
    is_plateau_fraction: float | None
    plateau_oos_survival: float | None
    plateau_tolerance_fraction: float
    available: bool
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "fold_id": self.fold_id,
            "param_x": self.param_x,
            "param_y": self.param_y,
            "metric_name": self.metric_name,
            "n_pairs": self.n_pairs,
            "spearman": self.spearman,
            "pearson": self.pearson,
            "top_quantile_overlap": self.top_quantile_overlap,
            "median_degradation": self.median_degradation,
            "median_retention": self.median_retention,
            "retention_min_is": self.retention_min_is,
            "selected_is": self.selected_is,
            "selected_oos": self.selected_oos,
            "selected_oos_percentile": self.selected_oos_percentile,
            "selected_local_oos_mean": self.selected_local_oos_mean,
            "selected_local_oos_dispersion": self.selected_local_oos_dispersion,
            "is_plateau_size": self.is_plateau_size,
            "is_plateau_fraction": self.is_plateau_fraction,
            "plateau_oos_survival": self.plateau_oos_survival,
            "plateau_tolerance_fraction": self.plateau_tolerance_fraction,
            "available": self.available,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ParameterTopologySummary:
    """Aggregate parameter-topology diagnostics across walk-forward folds."""

    param_x: str
    param_y: str
    metric_name: str
    folds: tuple[FoldParameterTopology, ...]
    n_available_folds: int
    median_spearman: float | None
    median_pearson: float | None
    median_top_quantile_overlap: float | None
    median_degradation: float | None
    median_retention: float | None
    median_selected_oos_percentile: float | None
    median_is_plateau_fraction: float | None
    median_plateau_oos_survival: float | None
    cells: tuple[ParameterTopologyCell, ...]
    n_coordinate_folds: int
    positive_threshold: float
    available: bool
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "param_x": self.param_x,
            "param_y": self.param_y,
            "metric_name": self.metric_name,
            "n_folds": len(self.folds),
            "n_available_folds": self.n_available_folds,
            "median_spearman": self.median_spearman,
            "median_pearson": self.median_pearson,
            "median_top_quantile_overlap": self.median_top_quantile_overlap,
            "median_degradation": self.median_degradation,
            "median_retention": self.median_retention,
            "median_selected_oos_percentile": self.median_selected_oos_percentile,
            "median_is_plateau_fraction": self.median_is_plateau_fraction,
            "median_plateau_oos_survival": self.median_plateau_oos_survival,
            "n_coordinate_folds": self.n_coordinate_folds,
            "positive_threshold": self.positive_threshold,
            "cells": [
                cell.to_dict(param_x=self.param_x, param_y=self.param_y) for cell in self.cells
            ],
            "available": self.available,
            "reason": self.reason,
            "folds": [fold.to_dict() for fold in self.folds],
        }


def _correlation(frame: pd.DataFrame, method: Literal["pearson", "spearman"]) -> float | None:
    if len(frame) < 3:
        return None
    if frame["is_objective"].nunique() < 2 or frame["oos_objective"].nunique() < 2:
        return None
    correlation = _optional_float(frame["is_objective"].corr(frame["oos_objective"], method=method))
    if correlation is not None and math.isclose(abs(correlation), 1.0, abs_tol=1e-12):
        return math.copysign(1.0, correlation)
    return correlation


def _top_quantile_overlap(frame: pd.DataFrame, fraction: float) -> float | None:
    if frame.empty:
        return None
    k = max(1, int(math.ceil(len(frame) * fraction)))
    is_top = set(frame.nlargest(k, "is_objective")["trial_id"].astype(int))
    oos_top = set(frame.nlargest(k, "oos_objective")["trial_id"].astype(int))
    return float(len(is_top & oos_top) / k)


def _selected_row(frame: pd.DataFrame, selected_params: dict[str, Any]) -> pd.Series | None:
    selected_key = json.dumps(selected_params, sort_keys=True, separators=(",", ":"), default=str)
    selected = frame.loc[frame["params_json"] == selected_key]
    return None if selected.empty else selected.nlargest(1, "is_objective").iloc[0]


def _local_oos_stats(
    frame: pd.DataFrame,
    *,
    param_x: str,
    param_y: str,
    selected: pd.Series | None,
) -> tuple[float | None, float | None]:
    if selected is None or frame.empty:
        return None, None
    try:
        x_values = sorted(pd.to_numeric(frame[param_x]).unique())
        y_values = sorted(pd.to_numeric(frame[param_y]).unique())
        x_index = {float(value): i for i, value in enumerate(x_values)}
        y_index = {float(value): i for i, value in enumerate(y_values)}
        sx = x_index[float(selected[param_x])]
        sy = y_index[float(selected[param_y])]
        mask = frame.apply(
            lambda row: (
                abs(x_index[float(row[param_x])] - sx) <= 1
                and abs(y_index[float(row[param_y])] - sy) <= 1
            ),
            axis=1,
        )
    except (KeyError, TypeError, ValueError):
        return None, None

    local = frame.loc[mask, "oos_objective"].astype(float)
    if local.empty:
        return None, None
    return _optional_float(local.mean()), _optional_float(local.std(ddof=0))


def analyze_parameter_study(
    study: ParameterStudy,
    *,
    param_x: str,
    param_y: str,
    selected_params: dict[str, Any],
    top_fraction: float = 0.2,
    retention_min_is: float | None = None,
    plateau_tolerance_fraction: float = 0.1,
) -> FoldParameterTopology:
    """Analyze the same frozen candidate population on IS and OOS."""
    frame = study.paired_frame()
    missing = [param for param in (param_x, param_y) if param not in frame.columns]
    if missing:
        missing_reason = f"missing topology parameter columns: {', '.join(missing)}"
        return FoldParameterTopology(
            fold_id=study.fold_id,
            param_x=param_x,
            param_y=param_y,
            metric_name=study.metric_name,
            n_pairs=len(frame),
            spearman=None,
            pearson=None,
            top_quantile_overlap=None,
            median_degradation=None,
            median_retention=None,
            retention_min_is=retention_min_is,
            selected_is=None,
            selected_oos=None,
            selected_oos_percentile=None,
            selected_local_oos_mean=None,
            selected_local_oos_dispersion=None,
            is_plateau_size=None,
            is_plateau_fraction=None,
            plateau_oos_survival=None,
            plateau_tolerance_fraction=plateau_tolerance_fraction,
            available=False,
            reason=missing_reason,
        )

    spearman = _correlation(frame, "spearman")
    pearson = _correlation(frame, "pearson")
    selected = _selected_row(frame, selected_params)
    local_mean, local_dispersion = _local_oos_stats(
        frame, param_x=param_x, param_y=param_y, selected=selected
    )
    degradation = frame["oos_objective"] - frame["is_objective"]
    retention = pd.Series(dtype=float)
    if retention_min_is is not None:
        stable_denominator = frame["is_objective"] > retention_min_is
        retention = (
            frame.loc[stable_denominator, "oos_objective"]
            / frame.loc[stable_denominator, "is_objective"]
        )

    selected_oos_percentile = None
    if selected is not None:
        oos_percentiles = frame["oos_objective"].rank(method="average", pct=True)
        selected_oos_percentile = _optional_float(oos_percentiles.loc[cast(Any, selected.name)])

    plateau_size = None
    plateau_fraction = None
    plateau_oos_survival = None
    if not frame.empty:
        is_values = frame["is_objective"].astype(float)
        value_range = float(is_values.max() - is_values.min())
        plateau_floor = float(is_values.max() - plateau_tolerance_fraction * value_range)
        plateau_ids = set(frame.loc[is_values >= plateau_floor, "trial_id"].astype(int))
        plateau_size = len(plateau_ids)
        plateau_fraction = float(plateau_size / len(frame))
        if plateau_size:
            oos_top_ids = set(frame.nlargest(plateau_size, "oos_objective")["trial_id"].astype(int))
            plateau_oos_survival = float(len(plateau_ids & oos_top_ids) / plateau_size)

    reason: str | None
    if len(frame) < 3:
        reason = f"only {len(frame)} complete IS/OOS pairs (need >= 3)"
    elif spearman is None:
        reason = "constant or non-finite IS/OOS topology"
    else:
        reason = None

    return FoldParameterTopology(
        fold_id=study.fold_id,
        param_x=param_x,
        param_y=param_y,
        metric_name=study.metric_name,
        n_pairs=len(frame),
        spearman=spearman,
        pearson=pearson,
        top_quantile_overlap=_top_quantile_overlap(frame, top_fraction),
        median_degradation=_optional_float(degradation.median()) if not degradation.empty else None,
        median_retention=_optional_float(retention.median()) if not retention.empty else None,
        retention_min_is=retention_min_is,
        selected_is=_optional_float(selected["is_objective"]) if selected is not None else None,
        selected_oos=_optional_float(selected["oos_objective"]) if selected is not None else None,
        selected_oos_percentile=selected_oos_percentile,
        selected_local_oos_mean=local_mean,
        selected_local_oos_dispersion=local_dispersion,
        is_plateau_size=plateau_size,
        is_plateau_fraction=plateau_fraction,
        plateau_oos_survival=plateau_oos_survival,
        plateau_tolerance_fraction=plateau_tolerance_fraction,
        available=spearman is not None,
        reason=reason,
    )


def _median(values: list[float | None]) -> float | None:
    finite = [float(value) for value in values if value is not None and math.isfinite(value)]
    return float(np.median(finite)) if finite else None


def aggregate_parameter_topology(
    folds: list[FoldParameterTopology],
    *,
    param_x: str,
    param_y: str,
    metric_name: str,
    studies: list[ParameterStudy] | None = None,
    positive_threshold: float = 0.0,
) -> ParameterTopologySummary:
    available = [fold for fold in folds if fold.available]
    reason = None if available else "no fold has a valid non-constant paired topology"
    coordinate_folds: list[pd.DataFrame] = []
    for study in studies or []:
        frame = study.paired_frame()
        if frame.empty or param_x not in frame or param_y not in frame:
            continue
        per_fold = (
            frame.assign(
                fold_id=study.fold_id,
                degradation=frame["oos_objective"] - frame["is_objective"],
            )
            .groupby(["fold_id", param_x, param_y], as_index=False, dropna=False)[
                ["is_objective", "oos_objective", "degradation"]
            ]
            .median()
        )
        coordinate_folds.append(per_fold)

    cells: list[ParameterTopologyCell] = []
    n_coordinate_folds = len(coordinate_folds)
    if coordinate_folds:
        combined = pd.concat(coordinate_folds, ignore_index=True)
        for coordinates, group in combined.groupby([param_x, param_y], dropna=False, sort=True):
            x_value, y_value = coordinates
            oos = group["oos_objective"].astype(float)
            cells.append(
                ParameterTopologyCell(
                    param_x_value=_plain_value(x_value),
                    param_y_value=_plain_value(y_value),
                    n_folds=int(group["fold_id"].nunique()),
                    fold_coverage=float(group["fold_id"].nunique() / n_coordinate_folds),
                    median_oos=float(oos.median()),
                    oos_iqr=float(oos.quantile(0.75) - oos.quantile(0.25)),
                    positive_fold_fraction=float((oos > positive_threshold).mean()),
                    median_degradation=float(group["degradation"].median()),
                )
            )

    return ParameterTopologySummary(
        param_x=param_x,
        param_y=param_y,
        metric_name=metric_name,
        folds=tuple(folds),
        n_available_folds=len(available),
        median_spearman=_median([fold.spearman for fold in available]),
        median_pearson=_median([fold.pearson for fold in available]),
        median_top_quantile_overlap=_median([fold.top_quantile_overlap for fold in available]),
        median_degradation=_median([fold.median_degradation for fold in available]),
        median_retention=_median([fold.median_retention for fold in available]),
        median_selected_oos_percentile=_median(
            [fold.selected_oos_percentile for fold in available]
        ),
        median_is_plateau_fraction=_median([fold.is_plateau_fraction for fold in available]),
        median_plateau_oos_survival=_median([fold.plateau_oos_survival for fold in available]),
        cells=tuple(cells),
        n_coordinate_folds=n_coordinate_folds,
        positive_threshold=positive_threshold,
        available=bool(available),
        reason=reason,
    )
