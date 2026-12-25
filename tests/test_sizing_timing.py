from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import INIT_CASH
from src.engine.fills import FillConfig
from src.engine.portfolio import PortfolioConfig, PortfolioEngine, SymbolData


def _frame(n: int = 12, close_at: dict[int, float] | None = None) -> pd.DataFrame:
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
    for i, value in (close_at or {}).items():
        frame.iloc[i, frame.columns.get_loc("close")] = value
        frame.iloc[i, frame.columns.get_loc("high")] = max(value * 1.01, 101.0)
    return frame


def _cfg() -> PortfolioConfig:
    return PortfolioConfig(
        init_cash=INIT_CASH,
        risk_pct=0.01,
        trailing_atr_mult=50.0,
        gross_cap=50.0,
        per_symbol_cap=50.0,
        daily_max_loss_pct=1.0,
        fill=FillConfig(
            commission_pct=0.0, half_spread_pct=0.0, impact_coef=0.0,
            latency_bars=0, max_participation=1.0,
            min_notional=1.0, tick_size=0.01, step_size=0.000001,
        ),
    )


def _run(a_close: float):
    a = _frame(close_at={2: a_close})
    a.iloc[2, a.columns.get_loc("low")] = 99.0
    a.iloc[0, a.columns.get_loc("long_sig")] = True

    b = _frame()
    b.iloc[1, b.columns.get_loc("long_sig")] = True

    data = {"AAAUSDT": SymbolData("AAAUSDT", a), "BBBUSDT": SymbolData("BBBUSDT", b)}
    result = PortfolioEngine(_cfg()).run(data)
    return next(t for t in result.trades if t.symbol == "BBBUSDT")


def test_entry_size_is_independent_of_other_symbols_close():
    flat = _run(a_close=100.0)
    pumped = _run(a_close=180.0)

    assert pumped.qty == flat.qty, (
        "B'nin boyutu, A'nın aynı barın KAPANIŞINA göre değişti → "
        "boyutlandırma close[i] kullanıyor (look-ahead)."
    )
