# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

import numpy as np
import pandas as pd

from backtester.execution.order_types import Fill, OrderSide
from backtester.portfolio.calc.position_loss_duration import position_loss_duration


def test_long_scale_partial_close_reversal_missing_and_open_short():
    dates = pd.bdate_range("2020-01-02", periods=7)
    closes = pd.DataFrame({"A": [99, 101, np.nan, 100, 103, 103, 99]}, index=dates)

    def fill(i, side, qty, price, fee=0):
        return Fill(
            order_id=str(i),
            instrument="A",
            side=side,
            quantity=qty,
            fill_price=price,
            commission=fee,
            timestamp=dates[i],
        )

    fills = [
        fill(0, OrderSide.BUY, 1, 100, 2),
        fill(1, OrderSide.BUY, 1, 102),
        fill(3, OrderSide.SELL, 1, 100),
        fill(4, OrderSide.SELL, 2, 101),
    ]
    actual = position_loss_duration(fills, closes, {"A": 1})
    assert actual.direction.tolist() == ["long", "short"]
    assert actual.loss_sessions.tolist() == [3, 2]
    assert actual.longest_loss_streak.tolist() == [2, 2]
    assert actual.missing_sessions.tolist() == [1, 0]
    assert actual.open_at_end.tolist() == [False, True]
    assert actual.exit.iloc[0] == dates[4]
