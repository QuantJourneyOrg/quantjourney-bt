# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Historical date windows and constant or per-date return shocks."""

import numpy as np
import pandas as pd
import pytest

from backtester.portfolio.calc.scenario import (
    historical_scenario_analysis,
    stress_test,
    stress_test_vectorized,
)


@pytest.fixture
def scenario_returns() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2020-01-02", periods=500, freq="B")
    return pd.DataFrame(
        {
            "AAPL": rng.normal(0.001, 0.02, 500),
            "MSFT": rng.normal(0.0008, 0.015, 500),
        },
        index=dates,
    )


def _three_days() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=3, tz="UTC")
    return pd.DataFrame({"A": [0.01, 0.02, 0.03], "B": [0.0, -0.01, 0.02]}, index=dates)


def _compounded(values: list[float]) -> float:
    return float(np.prod([1.0 + v for v in values]) - 1.0)


class TestHistoricalScenario:
    def test_basic(self, scenario_returns) -> None:
        scenarios = {"COVID": ("2020-03-01", "2020-04-30")}
        result = historical_scenario_analysis(scenario_returns, scenarios)
        assert "COVID" in result.columns
        assert isinstance(result, pd.DataFrame)

    def test_multiple_scenarios(self, scenario_returns) -> None:
        scenarios = {
            "Q1": ("2020-01-02", "2020-03-31"),
            "Q2": ("2020-04-01", "2020-06-30"),
        }
        result = historical_scenario_analysis(scenario_returns, scenarios)
        assert set(result.columns) == {"Q1", "Q2"}

    def test_compounds_inclusive_window_by_hand(self) -> None:
        returns = _three_days()
        result = historical_scenario_analysis(returns, {"w": ("2024-01-03", "2024-01-04")})
        assert list(result.index) == ["A", "B"]
        assert result.loc["A", "w"] == pytest.approx(1.02 * 1.03 - 1.0, abs=1e-15)
        assert result.loc["B", "w"] == pytest.approx(0.99 * 1.02 - 1.0, abs=1e-15)

    def test_window_without_rows_returns_zero(self) -> None:
        result = historical_scenario_analysis(_three_days(), {"none": ("2030-01-01", "2030-12-31")})
        assert result["none"].tolist() == [0.0, 0.0]

    def test_missing_return_counts_as_zero(self) -> None:
        returns = _three_days()
        returns.iloc[1, 0] = np.nan
        result = historical_scenario_analysis(returns, {"all": ("2024-01-02", "2024-01-04")})
        assert result.loc["A", "all"] == pytest.approx(1.01 * 1.03 - 1.0, abs=1e-15)


class TestStressTest:
    def test_basic(self, scenario_returns) -> None:
        shocks = {
            "market_crash": {"AAPL": -0.10, "MSFT": -0.08},
            "tech_boom": {"AAPL": 0.05, "MSFT": 0.03},
        }
        result = stress_test(scenario_returns, shocks)
        assert "market_crash" in result.columns
        assert "tech_boom" in result.columns

    def test_unknown_instrument_ignored(self, scenario_returns) -> None:
        result = stress_test(scenario_returns, {"shock": {"UNKNOWN": -0.10}})
        unshocked = (1 + scenario_returns).prod() - 1
        pd.testing.assert_series_equal(result["shock"], unshocked, check_names=False)

    def test_shock_is_added_to_every_period_by_hand(self) -> None:
        result = stress_test(_three_days(), {"down": {"A": -0.01}})
        assert result.loc["A", "down"] == pytest.approx(_compounded([0.0, 0.01, 0.02]), abs=1e-15)
        assert result.loc["B", "down"] == pytest.approx(_compounded([0.0, -0.01, 0.02]), abs=1e-15)

    def test_constant_shock_compounds_over_the_window(self) -> None:
        dates = pd.bdate_range("2024-01-01", periods=21)
        flat = pd.DataFrame({"A": np.zeros(21)}, index=dates)
        result = stress_test(flat, {"down": {"A": -0.05}})
        assert result.loc["A", "down"] == pytest.approx(0.95**21 - 1.0, abs=1e-15)
        assert result.loc["A", "down"] < -0.65  # Not a single 5% fall.


class TestStressTestVectorized:
    def test_additive_series(self, scenario_returns) -> None:
        shock = pd.Series({"AAPL": -0.05, "MSFT": -0.03})
        result = stress_test_vectorized(scenario_returns, {"down": shock}, mode="additive")
        assert "down" in result.columns

    def test_multiplicative_series(self, scenario_returns) -> None:
        shock = pd.Series({"AAPL": -0.05, "MSFT": -0.03})
        result = stress_test_vectorized(scenario_returns, {"down": shock}, mode="multiplicative")
        assert "down" in result.columns

    def test_dataframe_shock(self, scenario_returns) -> None:
        shock_df = pd.DataFrame(
            np.full((len(scenario_returns), 2), -0.01),
            index=scenario_returns.index,
            columns=scenario_returns.columns,
        )
        result = stress_test_vectorized(scenario_returns, {"persistent": shock_df})
        assert "persistent" in result.columns

    def test_invalid_shock_type_raises(self, scenario_returns) -> None:
        with pytest.raises(TypeError, match="Series or DataFrame"):
            stress_test_vectorized(scenario_returns, {"bad": 42})  # type: ignore[dict-item]  # invalid on purpose

    def test_additive_series_matches_stress_test(self) -> None:
        returns = _three_days()
        vectorized = stress_test_vectorized(returns, {"s": pd.Series({"A": -0.01})})
        looped = stress_test(returns, {"s": {"A": -0.01}})
        pd.testing.assert_frame_equal(vectorized, looped)

    def test_multiplicative_series_by_hand(self) -> None:
        result = stress_test_vectorized(
            _three_days(), {"s": pd.Series({"A": -0.01})}, mode="multiplicative"
        )
        expected = (1.01 * 0.99) * (1.02 * 0.99) * (1.03 * 0.99) - 1.0
        assert result.loc["A", "s"] == pytest.approx(expected, abs=1e-15)

    def test_multiplicative_zero_series_shock_leaves_returns_unchanged(self) -> None:
        # A zero shock must leave every column at its unshocked compounded return.
        returns = _three_days()
        result = stress_test_vectorized(
            returns, {"s": pd.Series({"A": 0.0})}, mode="multiplicative"
        )
        assert result.loc["A", "s"] == pytest.approx(_compounded([0.01, 0.02, 0.03]), abs=1e-15)
        assert result.loc["B", "s"] == pytest.approx(_compounded([0.0, -0.01, 0.02]), abs=1e-15)

    def test_multiplicative_series_equals_repeated_dataframe_rows(self) -> None:
        returns = _three_days()
        series = pd.Series({"A": -0.02, "B": 0.01})
        frame = pd.DataFrame([series] * len(returns), index=returns.index)
        by_series = stress_test_vectorized(returns, {"s": series}, mode="multiplicative")
        by_frame = stress_test_vectorized(returns, {"s": frame}, mode="multiplicative")
        pd.testing.assert_frame_equal(by_series, by_frame)

    def test_one_date_dataframe_shock_additive_by_hand(self) -> None:
        returns = _three_days()
        shock = pd.DataFrame({"A": [-0.10]}, index=returns.index[[1]])
        result = stress_test_vectorized(returns, {"one_day": shock}, mode="additive")
        assert result.loc["A", "one_day"] == pytest.approx(1.01 * 0.92 * 1.03 - 1.0, abs=1e-15)
        assert result.loc["B", "one_day"] == pytest.approx(_compounded([0.0, -0.01, 0.02]))

    def test_one_date_dataframe_shock_multiplicative_by_hand(self) -> None:
        returns = _three_days()
        shock = pd.DataFrame({"A": [-0.10]}, index=returns.index[[1]])
        result = stress_test_vectorized(returns, {"one_day": shock}, mode="multiplicative")
        expected = 1.01 * (1.02 * 0.90) * 1.03 - 1.0
        assert result.loc["A", "one_day"] == pytest.approx(expected, abs=1e-15)

    def test_shock_date_outside_the_index_is_dropped(self) -> None:
        returns = _three_days()  # UTC index
        naive = pd.DataFrame({"A": [-0.10]}, index=pd.to_datetime(["2024-01-03"]))
        result = stress_test_vectorized(returns, {"naive": naive})
        assert result.loc["A", "naive"] == pytest.approx(_compounded([0.01, 0.02, 0.03]))

    def test_unknown_mode_is_multiplicative(self) -> None:
        returns = _three_days()
        shock = {"s": pd.Series({"A": -0.01})}
        typo = stress_test_vectorized(returns, shock, mode="additve")
        multiplicative = stress_test_vectorized(returns, shock, mode="multiplicative")
        pd.testing.assert_frame_equal(typo, multiplicative)
