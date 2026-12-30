from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import INIT_CASH
from src.engine.fills import FillConfig
from src.engine.portfolio import PortfolioConfig, PortfolioEngine, SymbolData


def _symbol(n: int = 12) -> SymbolData:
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
    frame.iloc[0, frame.columns.get_loc("long_sig")] = True
    frame.iloc[3, frame.columns.get_loc("low")] = 60.0
    frame.iloc[5, frame.columns.get_loc("long_sig")] = True
    return SymbolData("BTCUSDT", frame)


def _cfg() -> PortfolioConfig:
    return PortfolioConfig(
        init_cash=INIT_CASH,
        risk_pct=5.0,
        trailing_atr_mult=50.0,
        max_concurrent=3,
        max_same_direction=2,
        gross_cap=100.0,
        per_symbol_cap=100.0,
        daily_max_loss_pct=1.0,
        fill=FillConfig(
            commission_pct=0.0004,
            half_spread_pct=0.0,
            impact_coef=0.0,
            latency_bars=0,
            max_participation=1.0,
            min_notional=1.0,
            tick_size=0.01,
            step_size=0.000001,
        ),
    )


def test_equity_floors_at_zero_after_liquidation():
    result = PortfolioEngine(_cfg()).run({"BTCUSDT": _symbol()})
    assert result.liquidations == 1
    assert min(result.equity.values) >= 0.0
    assert result.equity.iloc[-1] == 0.0
    assert result.bankruptcy_shortfall > 0.0
    assert result.equity_identity_error < 1e-9


def test_no_new_entries_after_bankruptcy():
    result = PortfolioEngine(_cfg()).run({"BTCUSDT": _symbol()})
    assert len(result.trades) == 1
    assert result.trades[0].reason == "LIQUIDATION"
