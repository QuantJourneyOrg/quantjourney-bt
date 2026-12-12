# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Example Weights 35 - Is the best momentum setting a plateau or a spike?

Mode: weights, long/cash. Universe: 50 US large caps, Oct 2016 - Oct 2026.
Idea: run a 6 x 5 grid of cross-sectional momentum settings (lookback x stocks
held, stocks picked at month-end, equal weights reset every session) once
over the full period. Score each cell by its
Sharpe ratio inside fixed in-sample and out-of-sample date windows. Select the
best in-sample cell, then measure how the in-sample ranking and its
neighbourhood held up out of sample: one fixed split, and six rolling folds.
Default: deterministic sample prices. Pass --data-file for real local prices.

Usage:
    ./strategy.sh example_weights_35_parameter_robustness --data-file prices.csv
"""

import asyncio
import itertools
import math
import os
from pathlib import Path

import pandas as pd

from backtester import Backtester
from backtester.portfolio.weight_cost import FixedBpsWeightCostModel
from backtester.research import EvaluationRecord, ParameterStudy
from backtester.walkforward.statistics.parameter_topology import (
    FoldParameterTopology,
    aggregate_parameter_topology,
    analyze_parameter_study,
)

# Fix the grid, the windows and the metric before you look at any result.
LOOKBACKS, SIZES, SKIP = [42, 84, 126, 168, 210, 252], [5, 10, 15, 20, 25], 21
SPLIT = ("2018-01-01", "2021-12-31", "2022-01-01", "2026-10-30")  # IS start/end, OOS start/end
# Rolling folds: three calendar years in-sample, the next calendar year out-of-sample.
OOS_YEARS = range(2021, 2027)
FOLDS = [(f"{y - 3}-01-01", f"{y - 1}-12-31", f"{y}-01-01", f"{y}-12-31") for y in OOS_YEARS]
RETENTION_MIN_IS = 0.5  # OOS/IS retention only where the in-sample Sharpe exceeds 0.5
SEED = 2026  # Recorded on every record; this grid draws no random numbers.
INSTRUMENTS = (
    "A AAPL ABBV ABT ACGL ACN ADBE ADI ADM ADP ADSK AEE AEP AES AFL AIG AIZ AJG AKAM ALB "
    "ALGN ALL ALLE AMAT AMCR AMD AME AMGN AMP AMT AMZN ANET AON AOS APA APD APH APO APTV "
    "ARE ARES ATO AWK AXP AZO GOOGL LNT MMM MO T"
).split()
PERIOD = {"start": "2016-10-31", "end": "2026-10-30"}
GRID = [{"lookback": lb, "stocks": n} for lb, n in itertools.product(LOOKBACKS, SIZES)]


class Momentum(Backtester):
    lookback: int = 126
    size: int = 10

    def _compute_signals(self) -> pd.DataFrame:
        close = self.instruments_data.get_feature("adj_close")
        # Return from L+21 sessions ago to 21 sessions ago: skip the latest month.
        past = close.shift(SKIP) / close.shift(SKIP + self.lookback) - 1.0
        picks = past.rank(axis=1, ascending=False, method="first").le(self.size)
        picks = picks.astype(float).where(past.notna().all(axis=1), axis=0)
        month = pd.Series(close.index.month, index=close.index)
        month_end = month.ne(month.shift(-1))
        # Choose on the last session of each month and hold to the next choice.
        return picks.where(month_end, axis=0).ffill().fillna(0.0)

    def _compute_weights(self) -> pd.DataFrame:
        return self.signals / self.size


def _local_prices() -> pd.DataFrame | None:
    data_file, legacy_file = os.getenv("QJ_DATA_FILE"), os.getenv("QJ_DATA_CSV")
    if data_file and legacy_file:
        raise ValueError("Choose only one local price file")
    path = data_file or legacy_file
    if not path:
        return None
    # Read the file once; every cell then uses the same in-memory table.
    prices = pd.read_parquet(path) if Path(path).suffix == ".parquet" else pd.read_csv(path)
    dates = pd.to_datetime(prices["date"]).dt.strftime("%Y-%m-%d")
    keep = prices["symbol"].isin(INSTRUMENTS) & dates.between(PERIOD["start"], PERIOD["end"])
    return prices.loc[keep].reset_index(drop=True)


async def _run(
    prices: pd.DataFrame | None, lookback: int, size: int
) -> tuple[pd.Series, pd.Timestamp]:
    strategy = Momentum(
        source="local" if prices is not None else "sample",
        local_data=None if prices is None else prices.copy(),
        strategy_name="ExampleWeights35_ParameterRobustness",
        strategy_type="Parameter robustness research check",
        instruments=INSTRUMENTS,
        backtest_period=PERIOD,
        initial_capital=100_000,
        weight_cost_model=FixedBpsWeightCostModel(total_bps=5),
        skip_analysis=True,
        show_text_reports=False,
    )
    strategy.lookback, strategy.size = lookback, size
    await strategy.run_strategy()
    nav = strategy.portfolio_data.net_asset_value
    invested = strategy.portfolio_data.exposure_weights.abs().sum(axis=1) > 0
    returns = nav / nav.shift(1, fill_value=strategy.initial_capital) - 1.0
    return returns, invested.idxmax()


def _sharpe(returns: pd.Series) -> float:
    volatility = returns.std()
    return float(returns.mean() / volatility * math.sqrt(252)) if volatility > 0 else math.nan


def _window(returns: pd.DataFrame, start: str, end: str, first: pd.Timestamp) -> pd.DataFrame:
    dates = returns.index.tz_localize(None).normalize()
    return returns.loc[(dates >= max(pd.Timestamp(start), first)) & (dates <= pd.Timestamp(end))]


def _study(
    returns: pd.DataFrame, window: tuple[str, str, str, str], fold_id: int, first: pd.Timestamp
) -> ParameterStudy:
    """One IS and one OOS record per cell; the trial id pairs them."""
    records = []
    for split, (start, end) in (("is", window[:2]), ("oos", window[2:])):
        scores = _window(returns, start, end, first).apply(_sharpe)
        for trial_id, params in enumerate(GRID):
            records.append(
                EvaluationRecord(
                    run_id="w35",
                    fold_id=fold_id,
                    split=split,
                    trial_id=trial_id,
                    params=dict(params),
                    metric_name="sharpe",
                    metric_value=float(scores.loc[trial_id]),
                    seed=SEED,
                )
            )
    return ParameterStudy(
        run_id="w35", fold_id=fold_id, metric_name="sharpe", records=tuple(records)
    )


def _analyze(study: ParameterStudy) -> tuple[FoldParameterTopology, dict]:
    # Select on in-sample scores only; take the params from the record itself.
    best = max(study.records_for("is"), key=lambda record: record.metric_value)
    metrics = analyze_parameter_study(
        study,
        param_x="lookback",
        param_y="stocks",
        selected_params=best.params,
        retention_min_is=RETENTION_MIN_IS,
    )
    return metrics, best.params


def _fmt(value: float | None, spec: str = ".3f") -> str:
    return "n/a" if value is None else format(value, spec)


def _surface(study: ParameterStudy, split: str) -> pd.DataFrame:
    frame = study.to_frame()
    frame = frame.loc[frame["split"] == split]
    return frame.pivot(index="lookback", columns="stocks", values="metric_value")


async def main() -> None:
    prices = _local_prices()
    runs = [await _run(prices, cell["lookback"], cell["stocks"]) for cell in GRID]
    returns = pd.DataFrame({i: r for i, (r, _) in enumerate(runs)})
    first = max(start for _, start in runs).tz_localize(None).normalize()
    print(f"Grid: {len(LOOKBACKS)} lookbacks x {len(SIZES)} sizes = {len(GRID)} cells")
    print("One full-period run per cell; each window is scored from its daily returns")
    print(f"Every cell invested from: {first.date()}")
    print("Metric: annualized Sharpe ratio of daily net returns, 5 bp cost, zero risk-free rate")

    fixed = _study(returns, SPLIT, 0, first)
    is_days, oos_days = (len(_window(returns, *SPLIT[i : i + 2], first)) for i in (0, 2))
    print(f"\nFixed split: in-sample {SPLIT[0]}..{SPLIT[1]} ({is_days} sessions), ", end="")
    print(f"out-of-sample {SPLIT[2]}..{SPLIT[3]} ({oos_days} sessions)")
    for name, label in (("is", "In-sample"), ("oos", "Out-of-sample")):
        print(f"{label} Sharpe (rows: lookback in sessions, columns: stocks held)")
        print(_surface(fixed, name).round(2).to_string())
    metrics, best = _analyze(fixed)
    print(f"Selected on in-sample Sharpe: lookback {best['lookback']}, {best['stocks']} stocks")
    print(f"  selected_is                   {_fmt(metrics.selected_is)}")
    print(f"  selected_oos                  {_fmt(metrics.selected_oos)}")
    print(f"  selected_oos_percentile       {_fmt(metrics.selected_oos_percentile)}")
    print(f"  spearman / pearson            {_fmt(metrics.spearman)} / {_fmt(metrics.pearson)}")
    print(f"  top_quantile_overlap (20%)    {_fmt(metrics.top_quantile_overlap)}")
    print(f"  selected_local_oos_mean       {_fmt(metrics.selected_local_oos_mean)}")
    print(f"  selected_local_oos_dispersion {_fmt(metrics.selected_local_oos_dispersion)}")
    plateau = f"{metrics.is_plateau_size} / {_fmt(metrics.is_plateau_fraction)}"
    print(f"  is_plateau_size / fraction    {plateau}")
    print(f"  plateau_oos_survival          {_fmt(metrics.plateau_oos_survival)}")
    print(f"  median_degradation            {_fmt(metrics.median_degradation)}")
    print(f"  median_retention (IS > {RETENTION_MIN_IS})   {_fmt(metrics.median_retention)}")

    print("\nRolling folds: three years in-sample, the next calendar year out-of-sample")
    print("fold  oos   selected   is_sharpe  oos_sharpe  oos_pct  spearman  overlap  plateau")
    studies, folds = [], []
    for fold_id, window in enumerate(FOLDS):
        study = _study(returns, window, fold_id, first)
        fold, chosen = _analyze(study)
        studies.append(study)
        folds.append(fold)
        print(
            f"{fold_id:>4}  {window[2][:4]}  L{chosen['lookback']:<3} N{chosen['stocks']:<3}"
            f"  {_fmt(fold.selected_is, '9.2f')}  {_fmt(fold.selected_oos, '10.2f')}"
            f"  {_fmt(fold.selected_oos_percentile, '7.2f')}  {_fmt(fold.spearman, '8.2f')}"
            f"  {_fmt(fold.top_quantile_overlap, '7.2f')}  {fold.is_plateau_size:>7}"
        )
    summary = aggregate_parameter_topology(
        folds, param_x="lookback", param_y="stocks", metric_name="sharpe", studies=studies
    )
    print(f"Folds with a valid topology: {summary.n_available_folds} of {len(folds)}")
    print(f"  median_spearman                {_fmt(summary.median_spearman)}")
    print(f"  median_top_quantile_overlap    {_fmt(summary.median_top_quantile_overlap)}")
    print(f"  median_selected_oos_percentile {_fmt(summary.median_selected_oos_percentile)}")
    print(f"  median_plateau_oos_survival    {_fmt(summary.median_plateau_oos_survival)}")
    cells = pd.DataFrame([c.to_dict(param_x="lookback", param_y="stocks") for c in summary.cells])
    print("Median out-of-sample Sharpe across folds (rows: lookback, columns: stocks held)")
    print(cells.pivot(index="lookback", columns="stocks", values="median_oos").round(2).to_string())


if __name__ == "__main__":
    asyncio.run(main())
