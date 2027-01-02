# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.
"""Regression checks for the equal-risk solver."""

import numpy as np
import pytest

from backtester.risk.risk_parity import RiskParityModel


def test_equal_risk_is_stable_under_small_price_scale_changes():
    cov = np.array([[1.0, -0.72, 0.4], [-0.72, 1.0, -0.21], [0.4, -0.21, 1.0]])
    model = RiskParityModel()
    w = model._solve_erc(cov, 3)
    np.testing.assert_allclose(w * (cov @ w) / (w @ cov @ w), [1 / 3] * 3, atol=1e-8, rtol=0)
    np.testing.assert_allclose(model._solve_erc(cov * 1e-20, 3), w, atol=1e-9)
    np.testing.assert_allclose(model._solve_erc(cov + np.eye(3) * 1e-6, 3), w, atol=1e-6)


def test_iteration_limit_is_not_a_valid_solution():
    with pytest.raises(ValueError, match="converge"):
        RiskParityModel(max_iter=1)._solve_erc(
            np.array([[1.0, 0.6, 0], [0.6, 1.0, 0.2], [0, 0.2, 1.0]]), 3
        )


@pytest.mark.parametrize(
    "matrix", [[[1.0, -1.0], [-1.0, 1.0]], [[1.0, 2.0], [2.0, 1.0]], [[1.0, 0.0], [0.0, 0.0]]]
)
def test_unusable_covariance_is_reported(matrix):
    with pytest.raises(ValueError):
        RiskParityModel()._solve_erc(np.asarray(matrix), 2)
