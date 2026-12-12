# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Run the W27-W41 research examples offline on deterministic sample prices.

W33 is left out: its 999 permutations take more than a minute. tests/test_mcpt.py covers the module.
"""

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
    "example_weights_32_multiple_testing.py": ["Candidates: 20", "Median pairwise correlation"],
    "example_weights_34_monte_carlo_bootstrap.py": ["Historical path:", "P(max_dd < historical)"],
    "example_weights_35_parameter_robustness.py": [
        "Selected on in-sample Sharpe:",
        "Folds with a valid topology:",
    ],
    "example_weights_36_round_trips.py": ["FIFO round trips:", "Position episodes"],
    "example_weights_37_crisis_periods.py": ["Crisis windows defined:", "With regimes:"],
    "example_weights_38_factor_attribution.py": [
        "Regression sessions:",
        "Sum of the daily residuals:",
    ],
    "example_weights_39_exposures_turnover.py": ["Units x price against the engine", "Long  Short"],
    "example_weights_40_liquidity.py": ["sorted by Amihud", "amihud_bp_per_100m"],
    "example_weights_41_stress_scenarios.py": ["Historical windows", "change_vs_none"],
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


def test_crisis_example_outside_all_windows(monkeypatch, capsys):
    import pandas as pd

    example = _load("example_weights_37_crisis_periods.py")

    async def outside(prices, trend):
        return pd.Series([0.01, -0.02], index=pd.bdate_range("1900-01-01", periods=2))

    monkeypatch.setattr(example, "_local_prices", lambda: None)
    monkeypatch.setattr(example, "_run", outside)
    asyncio.run(example.main())
    assert "covered by the data: 0" in capsys.readouterr().out
