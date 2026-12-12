# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Amihud illiquidity, average daily range and zero-return days."""

import numpy as np
import pandas as pd
import pytest

from backtester.portfolio.calc.liquidity import (
    amihud_illiquidity,
    average_daily_range,
    compute_liquidity_summary,
    zero_return_days_ratio,
)

IDX = pd.date_range("2024-01-01", periods=4)


@pytest.fixture
def liq_data():
    rng = np.random.default_rng(77)
    n = 200
    dates = pd.bdate_range("2024-01-02", periods=n, freq="B")
    returns = pd.Series(rng.normal(0.0005, 0.015, n), index=dates)
    volume = pd.Series(rng.integers(500_000, 5_000_000, n).astype(float), index=dates)
    nav = pd.Series(100 + np.cumsum(rng.normal(0.1, 0.5, n)), index=dates)
    high = nav + rng.uniform(0, 2, n)
    low = nav - rng.uniform(0, 2, n)
    return returns, volume, high, low, nav


class TestAmihud:
    def test_basic(self, liq_data):
        returns, volume, *_ = liq_data
        result = amihud_illiquidity(returns, volume)
        assert isinstance(result, float)
        assert result > 0

    def test_empty(self):
        r = pd.Series(dtype=float)
        v = pd.Series(dtype=float)
        assert np.isnan(amihud_illiquidity(r, v))

    def test_none(self):
        assert np.isnan(amihud_illiquidity(None, None))

    def test_hand_computed_with_zero_volume_dropped(self):
        returns = pd.Series([0.01, -0.02, 0.03], index=IDX[:3])
        dollar_volume = pd.Series([1e6, 2e6, 0.0, 5e6], index=IDX)  # extra date
        # |0.01|/1e6 = 1e-8 and |-0.02|/2e6 = 1e-8; the zero-volume day is dropped.
        assert amihud_illiquidity(returns, dollar_volume) == pytest.approx(1e-8)

    def test_unit_follows_the_volume_proxy(self):
        returns = pd.Series([0.01, 0.03], index=IDX[:2])
        shares = pd.Series([1_000.0, 1_000.0], index=IDX[:2])
        dollars = shares * 50.0
        assert amihud_illiquidity(returns, shares) == pytest.approx(2e-5)
        assert amihud_illiquidity(returns, dollars) == pytest.approx(2e-5 / 50.0)

    def test_no_shared_date_gives_nan(self):
        returns = pd.Series([0.01], index=IDX[:1])
        volume = pd.Series([1e6], index=IDX[1:2])
        assert np.isnan(amihud_illiquidity(returns, volume))


class TestADR:
    def test_basic(self, liq_data):
        _, _, high, low, nav = liq_data
        result = average_daily_range(high, low, nav)
        assert result is not None
        assert result > 0

    def test_none_inputs(self):
        assert average_daily_range(None, None, None) is None

    def test_hand_computed_with_the_close_as_denominator(self):
        high = pd.Series([11.0, 22.0, 30.0], index=IDX[:3])
        low = pd.Series([9.0, 18.0, 30.0], index=IDX[:3])
        close = pd.Series([10.0, 20.0, 0.0], index=IDX[:3])
        # (11 - 9) / 10 = 0.2 and (22 - 18) / 20 = 0.2; a zero denominator is dropped.
        assert average_daily_range(high, low, close) == pytest.approx(0.2)

    def test_divides_by_whatever_nav_is(self):
        high = pd.Series([11.0, 22.0], index=IDX[:2])
        low = pd.Series([9.0, 18.0], index=IDX[:2])
        account_value = pd.Series([100_000.0, 100_000.0], index=IDX[:2])
        assert average_daily_range(high, low, account_value) == pytest.approx(3.0 / 100_000.0)

    def test_uses_only_dates_of_all_three_series(self):
        high = pd.Series([11.0, 12.0, 99.0], index=IDX[:3])
        low = pd.Series([9.0, 10.0], index=IDX[:2])
        nav = pd.Series([10.0, 20.0, 1.0], index=[IDX[0], IDX[1], IDX[3]])
        assert average_daily_range(high, low, nav) == pytest.approx((0.2 + 0.1) / 2)

    def test_missing_overlap_gives_none_or_nan(self):
        high = pd.Series([11.0], index=IDX[:1])
        low = pd.Series([9.0], index=IDX[:1])
        assert average_daily_range(high, pd.Series([9.0], index=IDX[1:2]), low) is None
        result = average_daily_range(high, low, pd.Series([10.0], index=IDX[2:3]))
        assert result is not None and np.isnan(result)


class TestZeroReturnDays:
    def test_basic(self, liq_data):
        returns, *_ = liq_data
        ratio = zero_return_days_ratio(returns)
        assert 0 <= ratio <= 1

    def test_all_zero(self):
        r = pd.Series(np.zeros(50))
        assert zero_return_days_ratio(r) == 1.0

    def test_empty(self):
        assert np.isnan(zero_return_days_ratio(pd.Series(dtype=float)))

    def test_hand_computed_skips_missing_returns(self):
        returns = pd.Series([0.0, np.nan, 0.01, -0.0, 1e-12])
        assert zero_return_days_ratio(returns) == pytest.approx(2 / 4)

    def test_all_missing_gives_nan(self):
        assert np.isnan(zero_return_days_ratio(pd.Series([np.nan, np.nan])))


class TestLiquiditySummary:
    def test_all_fields(self, liq_data):
        returns, volume, high, low, nav = liq_data
        result = compute_liquidity_summary(
            returns=returns,
            volume_proxy=volume,
            high=high,
            low=low,
            nav=nav,
        )
        assert "amihud_illiquidity" in result
        assert "avg_daily_range" in result
        assert "zero_return_days" in result

    def test_hand_computed_summary(self):
        returns = pd.Series([0.0, 0.02, -0.01, 0.0], index=IDX)
        dollar_volume = pd.Series([1e6, 1e6, 2e6, 1e6], index=IDX)
        result = compute_liquidity_summary(returns=returns, volume_proxy=dollar_volume)
        assert result["amihud_illiquidity"] == pytest.approx((0.0 + 2e-8 + 5e-9 + 0.0) / 4)
        assert result["avg_daily_range"] is None
        assert result["zero_return_days"] == pytest.approx(0.5)
