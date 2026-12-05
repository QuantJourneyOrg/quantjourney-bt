# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Run the W27-W31 research examples offline on deterministic sample prices."""

import asyncio
import importlib.util
import re
from pathlib import Path

import pytest

STRATEGIES = Path(__file__).resolve().parents[1] / "strategies"
EXAMPLES = {
    "example_weights_27_cash_yield_benchmark.py": ["Exposure-matched benchmark return:"],
    "example_weights_28_randomized_entries.py": ["Upper-tail rank:", "Column medians across 39"],
    "example_weights_29_paired_inference.py": ["Paired sessions:", "block   mean bp/day"],
    "example_weights_30_return_attribution.py": ["Sum of the parts:", "Reference exposure"],
    "example_weights_31_position_loss_duration.py": ["position episodes", "longest_loss_streak"],
}


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), STRATEGIES / name)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", sorted(EXAMPLES))
def test_research_example_runs_on_sample_prices(name, monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("QJ_DATA_FILE", raising=False)
    monkeypatch.delenv("QJ_DATA_CSV", raising=False)
    monkeypatch.setenv("QJ_OUTPUT_DIR", str(tmp_path))
    asyncio.run(_load(name).main())
    printed = capsys.readouterr().out
    for label in EXAMPLES[name]:
        assert label in printed


def test_attribution_example_reconciles(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("QJ_DATA_FILE", raising=False)
    monkeypatch.delenv("QJ_DATA_CSV", raising=False)
    monkeypatch.setenv("QJ_OUTPUT_DIR", str(tmp_path))
    asyncio.run(_load("example_weights_30_return_attribution.py").main())
    printed = capsys.readouterr().out
    residual = float(re.search(r"Largest absolute daily residual: (\S+)", printed).group(1))
    assert residual < 1e-12
