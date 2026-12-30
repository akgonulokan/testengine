from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import INIT_CASH
from src.engine.fills import FillConfig
from src.engine.portfolio import PortfolioConfig, PortfolioEngine, SymbolData


def _symbol(n: int = 12, long_at=(0,)) -> SymbolData:
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    frame = pd.DataFrame(
        {
            "open": np.full(n, 100.0),
            "high": np.full(n, 101.0),
            "low": np.full(n, 99.0),
            "close": np.full(n, 100.0),
            "volume": np.full(n, 1e6),
            "atr": np.full(n, 2.0),
            "adv_quote": np.full(n, 1e12),
            "long_sig": np.zeros(n, dtype=bool),
            "short_sig": np.zeros(n, dtype=bool),
        },
        index=idx,
    )
    for i in long_at:
        frame.iloc[i, frame.columns.get_loc("long_sig")] = True
    return SymbolData("BTCUSDT", frame)


def _engine(latency: int) -> PortfolioEngine:
    return PortfolioEngine(
        PortfolioConfig(
            init_cash=INIT_CASH,
            risk_pct=0.01,
            trailing_atr_mult=50.0,
            gross_cap=50.0,
            per_symbol_cap=50.0,
            daily_max_loss_pct=1.0,
            fill=FillConfig(
                commission_pct=0.0, half_spread_pct=0.0, impact_coef=0.0,
                latency_bars=latency, max_participation=1.0,
                min_notional=1.0, tick_size=0.01, step_size=0.000001,
            ),
        )
    )


def test_zero_latency_enters_next_bar():
    data = _symbol(long_at=(0,))
    result = _engine(0).run({"BTCUSDT": data})
    assert result.trades[0].entry_time == data.frame.index[1]


def test_one_bar_latency_enters_two_bars_later():
    data = _symbol(n=12, long_at=(0,))
    result = _engine(1).run({"BTCUSDT": data})
    assert result.trades[0].entry_time == data.frame.index[2]


def test_two_bar_latency_enters_three_bars_later():
    data = _symbol(n=12, long_at=(0,))
    result = _engine(2).run({"BTCUSDT": data})
    assert result.trades[0].entry_time == data.frame.index[3]


def test_latency_ignores_signal_that_arrives_too_late():
    data = _symbol(n=5, long_at=(3,))
    result = _engine(2).run({"BTCUSDT": data})
    assert result.trades == []
