"""Persist validated walk-forward folds as strict JSON. Never deserialize executable code.

Copyright (c) 2026 QuantJourney.
Licensed under the Apache License 2.0.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from dataclasses import fields
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import pandas as pd

from backtester.mixins.reporting import _evidence
from backtester.research.audit import _configuration, fingerprint
from backtester.research.evaluation import _json_value
from backtester.version import __version__
from backtester.walkforward.folds.base import Fold
from backtester.walkforward.result import FoldResult


def _input(value: Any) -> Any:
    if isinstance(value, os.PathLike):
        path = Path(value)
        return (
            str(path),
            hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None,
        )
    if inspect.ismodule(value):
        return (value.__name__, getattr(value, "__version__", None))
    if inspect.isfunction(value) or inspect.isclass(value):
        try:
            return dict(
                source=inspect.getsource(value), module=value.__module__, name=value.__qualname__
            )
        except (TypeError, OSError) as exc:
            raise ValueError("Cannot verify checkpoint strategy source") from exc
    if isinstance(value, dict):
        return {k: _input(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_input(v) for v in value]
    return value


def _check_inputs(value: Any) -> None:
    if isinstance(value, dict):
        if value.get("parameters") == "undeclared" and "model" in value:
            raise ValueError("Cannot verify undeclared checkpoint inputs")
        for item in value.values():
            _check_inputs(item)
    elif isinstance(value, list):
        for item in value:
            _check_inputs(item)


def _identity(engine: Any, account: Any) -> str:
    """Bind the checkpoint to the supplied account, data and factory."""
    factory = engine._backtester_factory
    code = None
    closure: dict[str, Any] = {}
    if factory is not None:
        try:
            code = inspect.getsource(factory)
            function = factory.__func__ if inspect.ismethod(factory) else factory
            if inspect.isfunction(function):
                names = inspect.getclosurevars(function)
                closure = _input(
                    dict(
                        local=names.nonlocals,
                        external=names.globals,
                        defaults=function.__defaults__,
                        keywords=function.__kwdefaults__,
                    )
                )
                if inspect.ismethod(factory):
                    owner = factory.__self__
                    owner_type = owner if inspect.isclass(owner) else type(owner)
                    if any("__slots__" in vars(cls) for cls in owner_type.__mro__):
                        raise ValueError("Cannot verify slotted checkpoint factory state")
                    # Class attributes can affect a method even with an empty instance dictionary.
                    closure["owner"] = _input(
                        dict(
                            source=owner_type,
                            state={} if inspect.isclass(owner) else vars(owner),
                            attributes={
                                key: inspect.getattr_static(owner_type, key)
                                for key in function.__code__.co_names
                                if any(key in vars(cls) for cls in owner_type.__mro__)
                            },
                        )
                    )
        except (OSError, TypeError, RecursionError) as error:
            raise ValueError("Cannot verify checkpoint factory source") from error
    config = dict(engine._base_config)
    for k in ("data_csv", "local_data"):
        if isinstance(config.get(k), (str, os.PathLike)):
            config[k] = hashlib.sha256(Path(config[k]).read_bytes()).hexdigest()
    optimizer = engine._optimizer
    trades = engine._blotter.get_trades_dataframe() if engine._blotter is not None else None
    evidence = _evidence(
        dict(
            version=__version__,
            trades=trades,
            strategy=getattr(account, "source_sha256", None),
            nav=account.net_asset_value,
            valuation=getattr(account, "stale_mark_exposure", None),
            risk_free_rate=engine._risk_free_rate,
            periods=engine._periods_per_year,
            capital=engine._initial_capital,
            config=engine._config,
            base=_input(config),
            factory=code,
            closure=closure,
            optimizer=type(optimizer).__qualname__,
            options=_input(vars(optimizer)) if optimizer is not None else None,
        )
    )
    _check_inputs(evidence)
    return fingerprint(evidence)


def _encode(series: pd.Series) -> dict[str, Any]:
    base = series.attrs.get("base")
    return dict(
        dates=[v.isoformat() for v in series.index],
        name=series.name,
        index_name=series.index.name,
        values=series.tolist(),
        timezone=str(series.index.tz)
        if isinstance(series.index, pd.DatetimeIndex) and series.index.tz is not None
        else None,
        base=base.isoformat() if base is not None else None,
    )


def _decode(d: dict[str, Any]) -> pd.Series:
    index = pd.DatetimeIndex(
        pd.to_datetime(d["dates"], utc=d["timezone"] is not None), name=d["index_name"]
    )
    if d["timezone"] is not None:
        index = index.tz_convert(d["timezone"])
    if index.hasnans or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("Invalid checkpoint sessions")
    s = pd.Series(d["values"], index=index, dtype=float, name=d["name"])
    if d["base"] is not None:
        s.attrs["base"] = pd.Timestamp(d["base"])
    return s


def save_checkpoint(
    checkpoint_dir: str, completed_results: dict[int, FoldResult], *, identity: str | None = None
) -> None:
    path = Path(checkpoint_dir)
    path.mkdir(parents=True, exist_ok=True)
    data = {}
    for fold_id, fr in completed_results.items():
        row = {f.name: getattr(fr, f.name) for f in fields(fr)}
        row["fold"] = {
            f.name: (v.isoformat() if isinstance(v, pd.Timestamp) else v)
            for f in fields(fr.fold)
            for v in [getattr(fr.fold, f.name)]
        }
        for name in ("oos_returns", "oos_nav"):
            row[name] = _encode(row[name])
        row = _configuration(_json_value(row))
        row["configuration_sha256"] = identity
        row["sha256"] = fingerprint(row)
        data[str(fold_id)] = row
    with NamedTemporaryFile("w", dir=path, delete=False, encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path / "wf_checkpoint.json")


def load_checkpoint(
    checkpoint_dir: str, *, identity: str | None = None, folds: list[Fold] | None = None
) -> dict[int, FoldResult]:
    path = Path(checkpoint_dir) / "wf_checkpoint.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        results = {}
        expected = {f.fold_id: f for f in folds or []}
        for key, row in data.items():
            checksum = row.pop("sha256")
            if fingerprint(row) != checksum or row.pop("configuration_sha256") != identity:
                raise ValueError("Mismatched checkpoint")
            geometry = row["fold"]
            for name in geometry.keys() - {"fold_id", "scheme"}:
                if geometry[name] is not None:
                    geometry[name] = pd.Timestamp(geometry[name])
            fold = Fold(**geometry)
            if key != str(fold.fold_id) or (
                folds is not None and expected.get(fold.fold_id) != fold
            ):
                raise ValueError("Invalid checkpoint fold")
            row["fold"] = expected.get(fold.fold_id, fold)
            for name in ("oos_returns", "oos_nav"):
                row[name] = _decode(row[name])
            if not row["oos_returns"].index.equals(row["oos_nav"].index):
                raise ValueError("Mismatched checkpoint series")
            if row["cost_sensitivity"] is not None:
                row["cost_sensitivity"] = {int(k): v for k, v in row["cost_sensitivity"].items()}
            for field in fields(FoldResult):
                if str(field.type) == "float" and row[field.name] is None:
                    row[field.name] = float("nan")
            if row["fold_status"] == "ok":
                results[fold.fold_id] = FoldResult(**row)
        return results
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError) as error:
        raise ValueError("Invalid or incompatible walk-forward checkpoint") from error
