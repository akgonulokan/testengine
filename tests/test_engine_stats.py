from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.engine.stats import (
    annualized_return,
    calmar_ratio,
    daily_returns,
    max_drawdown,
    sharpe_daily,
    sortino_daily,
    trade_sharpe,
)


def _daily_equity(returns: list[float], start: float = 100.0) -> pd.Series:
    idx = pd.date_range("2024-01-01", periods=len(returns) + 1, freq="1D", tz="UTC")
    values = [start]
    for r in returns:
        values.append(values[-1] * (1 + r))
    return pd.Series(values, index=idx)


def test_daily_returns_resamples_hourly_to_daily():
    idx = pd.date_range("2024-01-01", periods=48, freq="1h", tz="UTC")
    equity = pd.Series(np.linspace(100, 148, 48), index=idx)
    rets = daily_returns(equity)
    assert len(rets) == 1


def test_sharpe_daily_matches_manual_computation():
    rets = [0.01, -0.01, 0.02, 0.0]
    equity = _daily_equity(rets)
    expected = np.mean(rets) / np.std(rets, ddof=1) * np.sqrt(365)
    assert sharpe_daily(equity) == pytest.approx(expected, rel=1e-9)


def test_sharpe_daily_none_when_flat():
    equity = _daily_equity([0.0] * 10)
    assert sharpe_daily(equity) is None


def test_sharpe_daily_none_when_too_few_points():
    assert sharpe_daily(_daily_equity([0.01])) is None


def test_max_drawdown_exact():
    idx = pd.date_range("2024-01-01", periods=4, freq="1D", tz="UTC")
    equity = pd.Series([100.0, 120.0, 90.0, 110.0], index=idx)
    assert max_drawdown(equity) == pytest.approx(-0.25)


def test_max_drawdown_zero_when_monotonic():
    idx = pd.date_range("2024-01-01", periods=4, freq="1D", tz="UTC")
    equity = pd.Series([100.0, 101.0, 102.0, 103.0], index=idx)
    assert max_drawdown(equity) == pytest.approx(0.0)


def test_annualized_return_two_years():
    idx = pd.DatetimeIndex(["2022-01-01", "2023-01-01", "2024-01-01"], tz="UTC")
    equity = pd.Series([100.0, 110.0, 121.0], index=idx)
    assert annualized_return(equity) == pytest.approx(0.10, rel=1e-6)


def test_sortino_uses_standard_downside_deviation():
    rets = [0.01, -0.01, 0.02, -0.005]
    equity = _daily_equity(rets)
    downside = np.sqrt(np.mean(np.minimum(rets, 0.0) ** 2))
    expected = np.mean(rets) / downside * np.sqrt(365)
    assert sortino_daily(equity) == pytest.approx(expected, rel=1e-9)


def test_sortino_none_when_no_negative_returns():
    equity = _daily_equity([0.01, 0.02, 0.005, 0.0])
    assert sortino_daily(equity) is None


def test_calmar_ratio_uses_annual_return_and_max_dd():
    idx = pd.DatetimeIndex(["2023-01-01", "2024-01-01"], tz="UTC")
    equity = pd.Series([100.0, 120.0], index=idx)
    assert calmar_ratio(equity) is None


def test_trade_sharpe_annualizes_by_trades_per_year():
    pnls = pd.Series([10.0, -5.0, 8.0, -2.0])
    expected = pnls.mean() / pnls.std(ddof=1) * np.sqrt(100.0)
    assert trade_sharpe(pnls, trades_per_year=100.0) == pytest.approx(expected)
