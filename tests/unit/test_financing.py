# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

from decimal import Decimal as D

import pytest

from backtester.portfolio.corporate_actions import EquityEvents
from backtester.portfolio.financing import Financing
from tests.unit.test_corporate_actions import replay


@pytest.mark.parametrize("qty,expected", [(12, 99.94), (-2, 99.94)])
def test_weekend_cost(qty, expected):
    terms = Financing(D("0.365"), {"AAPL": D("0.365")}, D("0.25"))
    _, r = replay(EquityEvents("raw"), {0: qty}, [10] * 5, terms)
    assert r.nav.iloc[2] == pytest.approx(expected)


def test_liquidate_next_open():
    terms = Financing(D(0), {}, D("0.4"))
    sim, r = replay(EquityEvents("raw"), {0: 15, 3: 1}, [10, 10, 5, 6, 7], terms)
    assert r.positions.AAPL.tolist() == [0, 15, 15, 0, 0]
    assert r.cash.iloc[-1] == 40
    assert sim.funding_book.halted and not sim.funding_book.remaining


def test_unknown_borrow():
    with pytest.raises(ValueError, match="Missing short"):
        replay(EquityEvents("raw"), {0: -1}, [10] * 5, Financing(D(0), {}, D("0.4")))
