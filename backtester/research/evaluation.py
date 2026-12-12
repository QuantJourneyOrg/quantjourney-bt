# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Immutable parameter-evaluation records used by research diagnostics.

The optimizer owns selection on in-sample data.  This module deliberately
stores later out-of-sample evaluations as separate records so validation data
cannot be mistaken for optimizer input.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd

Split = Literal["is", "oos"]


def _canonical_params(params: dict[str, Any]) -> str:
    """Stable JSON representation used to audit IS/OOS parameter identity."""
    return json.dumps(params, sort_keys=True, separators=(",", ":"), default=str)


def _json_value(value: Any) -> Any:
    """Convert non-finite floats and nested containers to strict JSON values."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    return value


@dataclass(frozen=True)
class EvaluationRecord:
    """One immutable metric evaluation for one parameter candidate and split.

    ``seed`` is a required keyword: the caller records the seed of the run
    that produced the value. The library never picks one.
    """

    run_id: str
    fold_id: int
    split: Split
    trial_id: int
    params: dict[str, Any]
    metric_name: str
    metric_value: float
    status: str = "COMPLETE"
    seed: int = field(kw_only=True)
    duration_seconds: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def params_key(self) -> str:
        return _canonical_params(self.params)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "fold_id": self.fold_id,
            "split": self.split,
            "trial_id": self.trial_id,
            "params": _json_value(self.params),
            "metric_name": self.metric_name,
            "metric_value": _json_value(float(self.metric_value)),
            "status": self.status,
            "seed": self.seed,
            "duration_seconds": round(float(self.duration_seconds), 6),
            "metadata": _json_value(self.metadata),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> EvaluationRecord:
        metric_value = value.get("metric_value")
        return cls(
            run_id=str(value["run_id"]),
            fold_id=int(value["fold_id"]),
            split=value["split"],
            trial_id=int(value["trial_id"]),
            params=dict(value.get("params") or {}),
            metric_name=str(value["metric_name"]),
            metric_value=float("nan") if metric_value is None else float(metric_value),
            status=str(value.get("status", "COMPLETE")),
            # A record without a seed is rejected: inventing one would hide the gap.
            seed=int(value["seed"]),
            duration_seconds=float(value.get("duration_seconds", 0.0)),
            metadata=dict(value.get("metadata") or {}),
        )


@dataclass(frozen=True)
class ParameterStudy:
    """IS and diagnostic OOS records for a frozen parameter population."""

    run_id: str
    fold_id: int
    metric_name: str
    records: tuple[EvaluationRecord, ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        identity = (self.run_id, self.fold_id, self.metric_name)
        seen: set[tuple[Split, int]] = set()
        for record in self.records:
            if (record.run_id, record.fold_id, record.metric_name) != identity:
                raise ValueError("Record run, fold and metric must match the study")
            if record.split not in ("is", "oos"):
                raise ValueError(f"Unknown evaluation split: {record.split}")
            key = (record.split, record.trial_id)
            if key in seen:
                raise ValueError(f"Duplicate trial in split: {key}")
            seen.add(key)

    def records_for(self, split: Split) -> tuple[EvaluationRecord, ...]:
        return tuple(record for record in self.records if record.split == split)

    def to_frame(self) -> pd.DataFrame:
        """Return a long-form table with explicit parameter columns."""
        rows: list[dict[str, Any]] = []
        for record in self.records:
            row = {
                "run_id": record.run_id,
                "fold_id": record.fold_id,
                "split": record.split,
                "trial_id": record.trial_id,
                "params_json": record.params_key,
                "metric_name": record.metric_name,
                "metric_value": record.metric_value,
                "status": record.status,
                "seed": record.seed,
                "duration_seconds": record.duration_seconds,
            }
            row.update(record.params)
            rows.append(row)
        return pd.DataFrame(rows)

    def paired_frame(self) -> pd.DataFrame:
        """Return complete, finite IS/OOS pairs after fail-closed identity checks."""
        audit = self.audit_frame()
        if audit.empty:
            return audit
        paired = audit.loc[audit["pair_status"] == "complete"].copy()
        metadata_columns = {
            "is_status",
            "oos_status",
            "pair_status",
            "is_duration_seconds",
            "oos_duration_seconds",
            "is_n_observations",
            "oos_n_observations",
        }
        return paired[[column for column in paired.columns if column not in metadata_columns]]

    def audit_frame(self) -> pd.DataFrame:
        """Return every IS candidate with explicit OOS availability and audit metadata."""
        is_by_trial = {record.trial_id: record for record in self.records_for("is")}
        oos_by_trial = {record.trial_id: record for record in self.records_for("oos")}
        rows: list[dict[str, Any]] = []
        for trial_id in sorted(is_by_trial):
            is_record = is_by_trial[trial_id]
            oos_record = oos_by_trial.get(trial_id)
            is_valid = is_record.status == "COMPLETE" and math.isfinite(is_record.metric_value)
            same_params = oos_record is not None and is_record.params_key == oos_record.params_key
            oos_valid = (
                oos_record is not None
                and oos_record.status == "COMPLETE"
                and math.isfinite(oos_record.metric_value)
            )
            if not is_valid:
                pair_status = "is_failed"
            elif oos_record is None:
                pair_status = "missing_oos"
            elif not same_params:
                pair_status = "parameter_mismatch"
            elif not oos_valid:
                pair_status = "oos_failed"
            else:
                pair_status = "complete"

            oos_metadata = oos_record.metadata if oos_record is not None else {}
            row = {
                "trial_id": trial_id,
                "params_json": is_record.params_key,
                "is_objective": (float(is_record.metric_value) if is_valid else float("nan")),
                "oos_objective": (
                    float(oos_record.metric_value)
                    if oos_record is not None and oos_valid and same_params
                    else float("nan")
                ),
                "is_status": is_record.status,
                "oos_status": oos_record.status if oos_record is not None else "MISSING",
                "pair_status": pair_status,
                "is_duration_seconds": float(is_record.duration_seconds),
                "oos_duration_seconds": (
                    float(oos_record.duration_seconds) if oos_record is not None else float("nan")
                ),
                "is_n_observations": oos_metadata.get("is_n_observations"),
                "oos_n_observations": oos_metadata.get("oos_n_observations"),
            }
            row.update(is_record.params)
            rows.append(row)
        return pd.DataFrame(rows)

    def oos_scores_by_trial(self) -> dict[int, float]:
        return {
            record.trial_id: float(record.metric_value)
            for record in self.records_for("oos")
            if record.status == "COMPLETE" and math.isfinite(record.metric_value)
        }

    def write_jsonl(self, path: str | Path) -> Path:
        """Persist strict JSON Lines records without an optional parquet engine."""
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as handle:
            for record in self.records:
                handle.write(json.dumps(record.to_dict(), sort_keys=True, allow_nan=False))
                handle.write("\n")
        return output

    @classmethod
    def read_jsonl(
        cls,
        path: str | Path,
        *,
        run_id: str,
        fold_id: int,
        metric_name: str,
        metadata: dict[str, Any] | None = None,
    ) -> ParameterStudy:
        records: list[EvaluationRecord] = []
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    records.append(EvaluationRecord.from_dict(json.loads(line)))
        return cls(
            run_id=run_id,
            fold_id=fold_id,
            metric_name=metric_name,
            records=tuple(records),
            metadata=dict(metadata or {}),
        )
