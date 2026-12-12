# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Full-sample OLS factor exposures, alpha and factor contributions."""

import numpy as np
import pandas as pd
import pytest

from backtester.portfolio.calc.attribution import (
    compute_factor_alpha,
    compute_factor_attribution,
    compute_factor_exposures_ols,
    compute_performance_attribution,
)


@pytest.fixture
def factor_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(99)
    n = 200
    dates = pd.bdate_range("2023-01-02", periods=n, freq="B")
    mkt = rng.normal(0.0005, 0.01, n)
    smb = rng.normal(0.0001, 0.008, n)
    hml = rng.normal(0.0000, 0.007, n)
    factors = pd.DataFrame({"MKT": mkt, "SMB": smb, "HML": hml}, index=dates)
    asset_returns = pd.DataFrame(
        {
            "A": 1.2 * mkt + 0.3 * smb + rng.normal(0, 0.005, n),
            "B": 0.8 * mkt - 0.2 * hml + rng.normal(0, 0.004, n),
        },
        index=dates,
    )
    return asset_returns, factors


def _two_factors(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame(rng.normal(0.0, 0.01, size=(n, 2)), index=dates, columns=["F1", "F2"])


class TestFactorExposures:
    def test_shape(self, factor_data) -> None:
        returns, factors = factor_data
        coefs = compute_factor_exposures_ols(returns, factors)
        assert coefs.shape == (2, 4)
        assert list(coefs.columns) == ["alpha", "MKT", "SMB", "HML"]

    def test_no_intercept(self, factor_data) -> None:
        returns, factors = factor_data
        coefs = compute_factor_exposures_ols(returns, factors, add_intercept=False)
        assert "alpha" not in coefs.columns
        assert coefs.shape == (2, 3)

    def test_beta_recovery(self, factor_data) -> None:
        returns, factors = factor_data
        coefs = compute_factor_exposures_ols(returns, factors)
        assert abs(coefs.loc["A", "MKT"] - 1.2) < 0.2

    def test_known_alpha_and_betas_come_back_exactly_without_noise(self) -> None:
        factors = _two_factors()
        strategy = 0.0004 + 1.5 * factors["F1"] - 0.5 * factors["F2"]
        coefs = compute_factor_exposures_ols(strategy.to_frame("S"), factors)
        assert coefs.loc["S", "alpha"] == pytest.approx(0.0004, abs=1e-12)
        assert coefs.loc["S", "F1"] == pytest.approx(1.5, abs=1e-10)
        assert coefs.loc["S", "F2"] == pytest.approx(-0.5, abs=1e-10)

    def test_four_point_regression_matches_hand_calculation(self) -> None:
        # mean f = 0.005, mean y = 0.01125, Sxy = 0.000675, Sxx = 0.0005:
        # slope = 1.35, intercept = 0.01125 - 1.35 * 0.005 = 0.0045.
        dates = pd.bdate_range("2024-01-01", periods=4)
        factor = pd.DataFrame({"F": [0.01, 0.02, -0.01, 0.0]}, index=dates)
        returns = pd.DataFrame({"Y": [0.02, 0.03, -0.01, 0.005]}, index=dates)
        coefs = compute_factor_exposures_ols(returns, factor)
        assert coefs.loc["Y", "F"] == pytest.approx(1.35, abs=1e-12)
        assert coefs.loc["Y", "alpha"] == pytest.approx(0.0045, abs=1e-12)

    def test_alpha_is_per_period_mean_identity(self) -> None:
        # With an intercept, alpha = mean(y) - sum_k beta_k mean(f_k), in input units.
        factors = _two_factors()
        rng = np.random.default_rng(3)
        y = 0.0002 + 0.9 * factors["F1"] + rng.normal(0.0, 0.002, len(factors))
        coefs = compute_factor_exposures_ols(y.to_frame("S"), factors).loc["S"]
        implied = y.mean() - coefs["F1"] * factors["F1"].mean() - coefs["F2"] * factors["F2"].mean()
        assert coefs["alpha"] == pytest.approx(implied, abs=1e-14)

    def test_uses_only_shared_dates(self) -> None:
        factors = _two_factors()
        strategy = (0.0001 + factors["F1"]).to_frame("S")
        extra = pd.DataFrame({"S": [0.5, -0.5]}, index=pd.bdate_range("2030-01-01", periods=2))
        longer = pd.concat([strategy, extra])
        pd.testing.assert_frame_equal(
            compute_factor_exposures_ols(longer, factors),
            compute_factor_exposures_ols(strategy, factors),
        )

    def test_collinear_factors_get_the_minimum_norm_split(self) -> None:
        factors = _two_factors()[["F1"]]
        factors["F1x2"] = 2.0 * factors["F1"]
        strategy = (1.0 * factors["F1"]).to_frame("S")
        coefs = compute_factor_exposures_ols(strategy, factors, add_intercept=False).loc["S"]
        # b1 + 2 b2 = 1 with the smallest b1^2 + b2^2 gives b1 = 0.2, b2 = 0.4.
        assert coefs["F1"] == pytest.approx(0.2, abs=1e-10)
        assert coefs["F1x2"] == pytest.approx(0.4, abs=1e-10)

    def test_nan_return_gives_nan_coefficients(self) -> None:
        factors = _two_factors(20)
        strategy = factors["F1"].to_frame("S").copy()
        strategy.iloc[3, 0] = np.nan
        coefs = compute_factor_exposures_ols(strategy, factors)
        assert coefs.loc["S"].isna().all()

    def test_nan_factor_raises(self) -> None:
        factors = _two_factors(20)
        strategy = factors["F1"].to_frame("S").copy()
        factors.iloc[3, 1] = np.nan
        with pytest.raises(np.linalg.LinAlgError):
            compute_factor_exposures_ols(strategy, factors)


class TestFactorAlpha:
    def test_alpha_series(self, factor_data) -> None:
        returns, factors = factor_data
        alpha = compute_factor_alpha(returns, factors)
        assert isinstance(alpha, pd.Series)
        assert len(alpha) == 2

    def test_alpha_matches_exposure_intercept(self) -> None:
        factors = _two_factors()
        strategy = (0.0003 + 0.7 * factors["F2"]).to_frame("S")
        assert compute_factor_alpha(strategy, factors)["S"] == pytest.approx(0.0003, abs=1e-12)

    def test_no_intercept_returns_zero(self) -> None:
        factors = _two_factors()
        strategy = (0.0003 + 0.7 * factors["F2"]).to_frame("S")
        alpha = compute_factor_alpha(strategy, factors, add_intercept=False)
        assert alpha.to_dict() == {"S": 0.0}


class TestFactorAttribution:
    def test_valid(self, factor_data) -> None:
        returns, factors = factor_data
        coefs = compute_factor_exposures_ols(returns, factors, add_intercept=False)
        attr = compute_factor_attribution(factors, coefs)
        assert isinstance(attr, pd.DataFrame)
        assert len(attr) == len(factors)

    def test_no_overlap_raises(self) -> None:
        f1 = pd.DataFrame({"X": [1, 2]})
        f2 = pd.DataFrame({"Y": [1, 2]})
        with pytest.raises(ValueError, match="No overlapping"):
            compute_factor_attribution(f1, f2)

    def test_sums_beta_times_factor_and_ignores_alpha(self) -> None:
        # Row A: 2 * 0.01 - 1 * 0.005 = 0.015 and 2 * -0.02 - 1 * 0.0 = -0.04.
        factors = pd.DataFrame({"F1": [0.01, -0.02], "F2": [0.005, 0.0]})
        exposures = pd.DataFrame({"alpha": [0.5], "F1": [2.0], "F2": [-1.0]}, index=["A"])
        attr = compute_factor_attribution(factors, exposures)
        assert list(attr.columns) == ["A"]
        assert attr["A"].tolist() == pytest.approx([0.015, -0.04], abs=1e-15)

    def test_one_factor_at_a_time_gives_per_factor_lines(self) -> None:
        factors = pd.DataFrame({"F1": [0.01, -0.02], "F2": [0.005, 0.0]})
        exposures = pd.DataFrame({"F1": [2.0], "F2": [-1.0]}, index=["A"])
        per_factor = pd.DataFrame(
            {k: compute_factor_attribution(factors[[k]], exposures)["A"] for k in ["F1", "F2"]}
        )
        assert per_factor["F1"].tolist() == pytest.approx([0.02, -0.04], abs=1e-15)
        assert per_factor["F2"].tolist() == pytest.approx([-0.005, 0.0], abs=1e-15)
        total = compute_factor_attribution(factors, exposures)["A"]
        pd.testing.assert_series_equal(per_factor.sum(axis=1), total, check_names=False)

    def test_alpha_factor_parts_and_residual_reconcile(self) -> None:
        factors = _two_factors()
        rng = np.random.default_rng(11)
        y = 0.0002 + 1.1 * factors["F1"] - 0.3 * factors["F2"] + rng.normal(0, 0.003, 120)
        coefs = compute_factor_exposures_ols(y.to_frame("S"), factors)
        explained = compute_factor_attribution(factors, coefs)["S"]
        residual = y - coefs.loc["S", "alpha"] - explained
        assert abs(residual.sum()) < 1e-14  # OLS with an intercept: residuals sum to zero.
        rebuilt = coefs.loc["S", "alpha"] + explained + residual
        assert np.allclose(rebuilt, y, atol=1e-15)


class TestPerformanceAttribution:
    def test_total_column(self) -> None:
        df = pd.DataFrame({"A": [0.01, -0.02], "B": [0.03, 0.01]})
        result = compute_performance_attribution(df)
        assert "Total" in result.columns
        assert result["Total"].iloc[0] == pytest.approx(0.04)

    def test_total_is_plain_row_sum_skipping_nan(self) -> None:
        df = pd.DataFrame({"alpha": [0.001, 0.001], "MKT": [0.02, np.nan], "res": [-0.003, 0.0]})
        result = compute_performance_attribution(df)
        assert list(result.columns) == ["alpha", "MKT", "res", "Total"]
        assert result["Total"].tolist() == pytest.approx([0.018, 0.001], abs=1e-15)


def test_regression_without_enough_shared_dates_raises() -> None:
    # The pseudo-inverse of an empty design returns zeros, not an error.
    dates = pd.bdate_range("2024-01-01", periods=30)
    returns = pd.DataFrame({"S": np.linspace(-0.01, 0.01, 30)}, index=dates)
    factors = pd.DataFrame(
        {"MKT": np.linspace(0.01, -0.01, 30)}, index=dates + pd.Timedelta(hours=21)
    )
    with pytest.raises(ValueError, match="shared dates"):
        compute_factor_exposures_ols(returns, factors)
    with pytest.raises(ValueError, match="shared dates"):
        compute_factor_exposures_ols(returns.iloc[:2], factors.set_axis(dates).iloc[:2])
