# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Statistical validation of strategy families and single strategies."""

from backtester.validation.mcpt import MCPTConfig, MCPTResult, MCPTRunner
from backtester.validation.multiple_testing import romano_wolf_stepdown
from backtester.validation.permutation import (
    block_permute_weight_rows,
    circular_shift_weight_rows,
    permute_bars,
    permute_weight_rows,
    resample_weight_rows,
)

__all__ = [
    "MCPTConfig",
    "MCPTResult",
    "MCPTRunner",
    "block_permute_weight_rows",
    "circular_shift_weight_rows",
    "permute_bars",
    "permute_weight_rows",
    "resample_weight_rows",
    "romano_wolf_stepdown",
]
