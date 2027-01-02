# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.
import json

import numpy as np
import pandas as pd
import pytest

from backtester.research.audit import fingerprint, verify
from backtester.research.experiments import record_experiment
from backtester.research.validation import selection
from backtester.walkforward.folds.cpcv import CPCVFoldScheme


def test_reconstruction_and_purge():
    dates = pd.bdate_range("2020", periods=120)
    scheme = CPCVFoldScheme()
    calls = []

    def fit(train, test):
        calls.append(test)
        assert train.intersection(test).empty
        for t in test:
            i = dates.get_loc(t)
            assert train.intersection(dates[max(i - 5, 0) : i + 6]).empty
        return pd.Series(len(calls) / 100, index=test)

    result = scheme.evaluate(dates, fit)
    assert len(calls) == 15 and result.shape == (120, 5)
    assert (result.nunique(axis=1) == 5).all()
    for i, dates_used in enumerate(calls):
        assert result.index[(result == (i + 1) / 100).any(axis=1)].equals(dates_used)
    with pytest.raises(ValueError, match="exactly"):
        scheme.evaluate(dates, lambda train, test: pd.Series(0, index=train))
    end = dates.to_series()
    end.iloc[0] = dates[42]
    for fold in scheme.generate_folds(dates, label_end=end):
        if 2 in fold.groups:
            assert dates[0] not in fold.train


def test_select_excludes_missing_and_is_order_invariant():
    r = pd.DataFrame(
        np.random.default_rng(42).normal(size=(120, 3)), index=pd.bdate_range("2020", periods=120)
    )
    scheme = CPCVFoldScheme()
    pd.testing.assert_frame_equal(
        scheme.select(r, annual_rate=0), scheme.select(r.iloc[:, ::-1], annual_rate=0)
    )
    r.iloc[2, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        scheme.select(r, annual_rate=0)


def test_pbo_excludes_unused_tail(tmp_path):
    r = np.random.default_rng(41).normal(0, 0.01, (82, 10))
    r[:-1, 1] = r[:-1, 0]
    nav = pd.DataFrame((1 + r).cumprod(axis=0), columns=list("abcdefghij"))
    stats = selection(nav, "a", tmp_path)
    assert stats["unique_paths"] == 9 and stats["headline_pbo"] is None
    assert stats["strict_pbo_diagnostic"] <= stats["diagnostic_pbo"]
    assert stats["pbo"] is None


def test_ledger_checkpoint(tmp_path):
    path = tmp_path / "experiments.jsonl"

    def record(key):
        return record_experiment(
            path,
            run_id=key,
            strategy="W02",
            family="etf",
            configuration={"x": 2},
            inputs={"prices": fingerprint("data")},
            source_sha256=fingerprint("code"),
            outcome="rejected",
            trials={"a": "rejected"},
            artifacts={},
        )

    first = record("one")
    last = record("two")
    assert verify(path, checkpoint=last)[1]["previous"] == first
    with pytest.raises(ValueError, match="already"):
        record("one")
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(lines[0])
    with pytest.raises(ValueError, match="tip"):
        verify(path, checkpoint=last)
    path.write_bytes(b"".join(lines).replace(b"W02", b"W03"))
    with pytest.raises(ValueError, match="Invalid"):
        record("three")
    assert json.loads(lines[0])["data"]["trials"] == {"a": "rejected"}
