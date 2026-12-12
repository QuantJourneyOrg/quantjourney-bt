# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Crisis-period analysis: bundled periods, hand-computed statistics, coverage rules."""

import json
import math
import tomllib
from pathlib import Path

import pandas as pd
import pytest

from backtester.portfolio import crisis_analysis
from backtester.portfolio.calc.risk import compute_drawdowns
from backtester.portfolio.crisis_analysis import compute_crisis_analysis, load_crisis_periods

ROOT = Path(__file__).resolve().parents[1]
INSIDE = [0.01, 0.02, -0.03, 0.01, -0.02, 0.04]


def _config(tmp_path: Path, periods: dict[str, tuple[str, str]]) -> Path:
    path = tmp_path / "periods.json"
    spec = {name: {"start": a, "end": b, "category": "test"} for name, (a, b) in periods.items()}
    path.write_text(json.dumps({"periods": spec}), encoding="utf-8")
    return path


def _series(values: list[float], start: str = "2024-01-01", tz: str | None = None) -> pd.Series:
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values), tz=tz))


def _strategy_and_benchmark(tz: str | None = None) -> tuple[pd.Series, pd.Series]:
    # Two large returns on each side of the window: any leak across its edges breaks the asserts.
    strategy = _series([0.5, 0.5, *INSIDE, 0.5, 0.5], tz=tz)
    benchmark = _series([0.3, 0.3, *[x / 2 for x in INSIDE], 0.3, 0.3], tz=tz)
    return strategy, benchmark


def test_bundled_periods_load_sorted() -> None:
    periods = load_crisis_periods()
    by_name = {p.name: p for p in periods}
    assert len(periods) == 20 and len(by_name) == 20
    assert [p.start for p in periods] == sorted(p.start for p in periods)
    covid = by_name["COVID Crash"]
    assert (covid.start, covid.end, covid.category) == (
        pd.Timestamp("2020-02-19"),
        pd.Timestamp("2020-04-07"),
        "market_crash",
    )
    assert (by_name["2022 Rate Shock"].start, by_name["2022 Rate Shock"].end) == (
        pd.Timestamp("2022-01-03"),
        pd.Timestamp("2022-10-12"),
    )
    assert (by_name["Q4 2018 Selloff"].start, by_name["Q4 2018 Selloff"].end) == (
        pd.Timestamp("2018-10-01"),
        pd.Timestamp("2018-12-31"),
    )
    with_regimes = load_crisis_periods(include_regimes=True)
    assert len(with_regimes) == 26
    assert sum(p.category == "regime" for p in with_regimes) == 6


def test_bundled_config_ships_as_package_data() -> None:
    config = crisis_analysis._DEFAULT_CONFIG
    assert config == ROOT / "backtester" / "metrics" / "configs" / "crisis_periods.json"
    assert config.is_file()
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "metrics/configs/*.json" in pyproject["tool"]["setuptools"]["package-data"]["backtester"]
    manifest = (ROOT / "release" / "public_artifacts.txt").read_text(encoding="utf-8")
    assert "both backtester/metrics/configs/crisis_periods.json" in manifest.splitlines()


def test_hand_computed_period_statistics(tmp_path: Path) -> None:
    strategy, benchmark = _strategy_and_benchmark()
    window = (str(strategy.index[2].date()), str(strategy.index[7].date()))
    result = compute_crisis_analysis(
        strategy, benchmark, config_path=_config(tmp_path, {"Window": window})
    )
    row = result["details"]["Window"]

    # 1.01 * 1.02 * 0.97 * 1.01 * 0.98 * 1.04 = 1.028665249248
    assert row["strategy_return"] == pytest.approx(0.028665249248, abs=1e-12)
    # Peak 1.0302 after day 2, trough 0.9891012012 after day 5.
    assert row["strategy_max_dd"] == pytest.approx(0.9891012012 / 1.0302 - 1, abs=1e-12)
    # Mean 0.005; squared deviations sum to 0.00335, so the sample variance is 0.00067.
    assert row["strategy_sharpe"] == pytest.approx(0.005 / math.sqrt(0.00067) * math.sqrt(252))
    assert row["strategy_vol"] == pytest.approx(math.sqrt(0.00067) * math.sqrt(252))
    assert (row["trading_days"], row["strategy_worst_day"], row["strategy_best_day"]) == (
        6,
        -0.03,
        0.04,
    )
    bench_total = 1.005 * 1.01 * 0.985 * 1.005 * 0.99 * 1.02 - 1
    assert row["benchmark_return"] == pytest.approx(bench_total, abs=1e-12)
    assert row["excess_return"] == pytest.approx(0.028665249248 - bench_total, abs=1e-12)
    assert row["beta_during"] == pytest.approx(2.0)  # the strategy is twice the benchmark
    assert row["start"] == window[0] and row["end"] == window[1]

    summary = result["summary"][0]
    assert summary["Return"] == row["strategy_return"]
    assert summary["Benchmark"] == row["benchmark_return"]
    assert summary["Days"] == 6


def test_timezone_aware_index_gives_the_same_numbers(tmp_path: Path) -> None:
    naive, naive_bench = _strategy_and_benchmark()
    aware, aware_bench = _strategy_and_benchmark(tz="UTC")
    window = (str(naive.index[2].date()), str(naive.index[7].date()))
    config = _config(tmp_path, {"Window": window})
    expected = compute_crisis_analysis(naive, naive_bench, config_path=config)["details"]
    actual = compute_crisis_analysis(aware, aware_bench, config_path=config)["details"]
    assert actual == expected


def test_drawdown_peak_starts_at_the_first_close_in_the_window(tmp_path: Path) -> None:
    # Documented behavior: a loss on the first session counts in the return, not in the drawdown.
    returns = _series([0.0, -0.10, 0.0, 0.0])
    window = (str(returns.index[1].date()), str(returns.index[3].date()))
    row = compute_crisis_analysis(returns, config_path=_config(tmp_path, {"Shock": window}))
    detail = row["details"]["Shock"]
    assert detail["strategy_return"] == pytest.approx(-0.10)
    assert detail["strategy_max_dd"] == 0.0
    assert detail["strategy_worst_day"] == pytest.approx(-0.10)


def test_window_partly_outside_the_data(tmp_path: Path) -> None:
    returns = _series(INSIDE, start="2024-01-01")
    config = _config(tmp_path, {"Straddle": ("2023-12-01", "2024-01-03")})
    result = compute_crisis_analysis(returns, config_path=config)
    row = result["details"]["Straddle"]
    # Only 1 to 3 January are measured, but the row keeps the configured dates.
    assert row["trading_days"] == 3
    assert row["strategy_return"] == pytest.approx(1.01 * 1.02 * 0.97 - 1, abs=1e-12)
    assert (row["start"], row["end"]) == ("2023-12-01", "2024-01-03")
    assert result["summary"][0]["Dates"] == "2023-12-01 → 2024-01-03"
    assert row["benchmark_return"] is None and row["beta_during"] is None


def test_window_fully_outside_the_data_is_dropped(tmp_path: Path) -> None:
    returns = _series(INSIDE, start="2024-01-01")
    config = _config(
        tmp_path,
        {
            "Before": ("2020-03-01", "2020-03-31"),
            "Covered": ("2024-01-01", "2024-01-08"),
            "One session": ("2024-01-08", "2024-02-28"),
        },
    )
    result = compute_crisis_analysis(returns, config_path=config)
    assert list(result["details"]) == ["Covered"]
    assert (result["overlapping_count"], result["total_defined"]) == (1, 3)
    assert result["worst_crisis"] == result["best_crisis"] == "Covered"
    assert result["crisis_hit_rate"] == 100.0


def test_aggregates_average_every_covered_window(tmp_path: Path) -> None:
    returns = _series([0.02, 0.01, -0.03, -0.01, 0.0, 0.01])
    config = _config(
        tmp_path,
        {
            "Up": ("2024-01-01", "2024-01-02"),
            "Down": ("2024-01-03", "2024-01-04"),
            "Overlap": ("2024-01-02", "2024-01-05"),
        },
    )
    result = compute_crisis_analysis(returns, config_path=config)
    totals = {
        "Up": 1.02 * 1.01 - 1,
        "Down": 0.97 * 0.99 - 1,
        "Overlap": 1.01 * 0.97 * 0.99 * 1.0 - 1,
    }
    assert result["avg_crisis_return"] == pytest.approx(sum(totals.values()) / 3)
    assert result["worst_crisis"] == "Down" and result["best_crisis"] == "Up"
    assert result["crisis_hit_rate"] == pytest.approx(100 / 3)


def test_missing_config_raises(tmp_path: Path) -> None:
    # A mistyped path must not look like "no crisis overlapped the returns".
    with pytest.raises(FileNotFoundError, match="absent.json"):
        compute_crisis_analysis(_series(INSIDE), config_path=tmp_path / "absent.json")
    with pytest.raises(FileNotFoundError):
        compute_crisis_analysis(_series(INSIDE), config_path=str(tmp_path / "absent.json"))


def test_config_path_accepts_a_string(tmp_path: Path) -> None:
    table = tmp_path / "periods.json"
    table.write_text(
        '{"periods": {"Window — test": {"start": "2020-03-02", "end": "2020-03-06",'
        ' "category": "market_crash"}}}',
        encoding="utf-8",
    )
    result = compute_crisis_analysis(_series(INSIDE), config_path=str(table))
    assert result["total_defined"] == 1


def test_first_return_uses_initial_wealth() -> None:
    returns = pd.DataFrame({"loss": [-0.1, 0.0, -0.1], "gain": [0.1, 0.0, -0.1]})
    drawdowns = compute_drawdowns(returns)
    assert drawdowns["loss"].tolist() == pytest.approx([-0.1, -0.1, -0.19])
    assert drawdowns["gain"].tolist() == pytest.approx([0.0, 0.0, -0.1])


def test_crisis_comparison_requires_matching_sessions() -> None:
    dates = pd.bdate_range("2020-03-02", periods=4)
    strategy = pd.Series([-0.10, 0.01, 0.0, 0.02], index=dates)
    for benchmark in (strategy.drop(dates[0]), strategy.mask(strategy.index == dates[0])):
        row = compute_crisis_analysis(strategy, benchmark)["details"]["COVID Crash"]
        assert row["trading_days"] == 4
        assert row["strategy_return"] == pytest.approx(0.9 * 1.01 * 1.02 - 1)
        assert row["benchmark_return"] is None
        assert row["excess_return"] is None
        assert row["beta_during"] is None
    matched = compute_crisis_analysis(strategy, strategy)["details"]["COVID Crash"]
    assert matched["excess_return"] == pytest.approx(0.0)
