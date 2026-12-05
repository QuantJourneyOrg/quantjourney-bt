# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

import numpy as np
import pandas as pd
import pytest

from backtester.walkforward.statistics.aggregation import paired_active_return_test


def test_paired_null_and_reproducibility():
    r = pd.Series(np.sin(np.arange(90)) / 100, index=pd.bdate_range("2020-01-02", periods=90))
    same = paired_active_return_test(r, r, seed=8)
    assert (same["p_value"], same["lower"], same["upper"]) == (1, 0, 0)
    args = dict(seed=8, draws=199, mean_block=4)
    shifted = r + 0.002 + r.shift().fillna(0) * 0.1
    result = paired_active_return_test(shifted, r, **args)
    assert result == paired_active_return_test(shifted, r, **args)
    assert 0 < result["p_value"] < 0.05 and 0 < result["lower"] < result["upper"]
    with pytest.raises(ValueError, match="internal"):
        paired_active_return_test(r.drop(r.index[20]), r, **args)
