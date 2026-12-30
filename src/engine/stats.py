from __future__ import annotations

import math

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = 365.0


def daily_equity(equity: pd.Series) -> pd.Series:
    if not isinstance(equity, pd.Series):
        raise TypeError("equity must be a pandas Series.")
    if not isinstance(equity.index, pd.DatetimeIndex):
        raise TypeError(
            "equity must have a DatetimeIndex; daily Sharpe cannot be computed "
            "from positional indices."
        )
    if equity.empty:
        return equity.astype("float64")
    return equity.resample("1D").last().dropna()


def daily_returns(equity: pd.Series) -> pd.Series:
    daily = daily_equity(equity)
    return daily.pct_change().dropna()


def sharpe_daily(equity: pd.Series, periods_per_year: float = PERIODS_PER_YEAR) -> float | None:
    rets = daily_returns(equity)
    if len(rets) < 2:
        return None
    std = float(rets.std(ddof=1))
    if not np.isfinite(std) or std <= 0:
        return None
    return float(rets.mean()) / std * math.sqrt(periods_per_year)


def sortino_daily(equity: pd.Series, periods_per_year: float = PERIODS_PER_YEAR) -> float | None:
    rets = daily_returns(equity)
    if len(rets) < 2:
        return None
    downside_sq = np.minimum(rets.to_numpy(dtype=np.float64), 0.0) ** 2
    dd = float(math.sqrt(float(np.mean(downside_sq))))
    if not np.isfinite(dd) or dd <= 0:
        return None
    return float(rets.mean()) / dd * math.sqrt(periods_per_year)


def max_drawdown(equity: pd.Series) -> float:
    values = equity.to_numpy(dtype=np.float64)
    if len(values) == 0:
        return 0.0
    peak = np.maximum.accumulate(values)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where(peak > 0, values / peak - 1.0, 0.0)
    return float(np.nanmin(dd))


def annualized_return(equity: pd.Series) -> float | None:
    if equity.empty or len(equity) < 2:
        return None
    start, end = float(equity.iloc[0]), float(equity.iloc[-1])
    if start <= 0 or end <= 0:
        return None
    days = (equity.index[-1] - equity.index[0]).total_seconds() / 86400.0
    if days <= 0:
        return None
    years = days / PERIODS_PER_YEAR
    return (end / start) ** (1.0 / years) - 1.0


def calmar_ratio(equity: pd.Series) -> float | None:
    ann = annualized_return(equity)
    mdd = max_drawdown(equity)
    if ann is None or mdd >= -1e-12:
        return None
    return ann / abs(mdd)


def trade_sharpe(pnls: pd.Series, trades_per_year: float) -> float | None:
    if len(pnls) < 2:
        return None
    std = float(pnls.std(ddof=1))
    if not np.isfinite(std) or std <= 0:
        return None
    return float(pnls.mean()) / std * math.sqrt(float(trades_per_year))
