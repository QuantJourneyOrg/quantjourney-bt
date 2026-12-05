# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from backtester.engines.benchmark import exposure_adjusted_returns


def test_match_opening_exposure_and_cash_exactly():
    dates = pd.bdate_range("2024-01-05", periods=3)
    weights = pd.DataFrame({"A": [0.0, 0.5, 1.0]}, index=dates)
    market = pd.Series([0.0, -0.1, 0.2], index=dates)
    result = exposure_adjusted_returns(weights, market, Decimal("0.0365"))
    np.testing.assert_allclose(result.benchmark_return, [0.0, -0.04985, 0.2])
    with pytest.raises(ValueError, match="every portfolio session"):
        exposure_adjusted_returns(weights, market.iloc[1:])
    with pytest.raises(ValueError, match="long-only"):
        exposure_adjusted_returns(weights * 2, market)
