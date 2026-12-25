from __future__ import annotations

import pandas as pd
import pytest

from src.engine.margin import maintenance_margin, portfolio_liquidated
from src.engine.position import Position

TS = pd.Timestamp("2024-01-01", tz="UTC")
MMR = {"BTCUSDT": 0.004, "ETHUSDT": 0.005, "BNBUSDT": 0.005}


def _pos(symbol="BTCUSDT", direction=1, qty=1.0, entry=100.0):
    return Position(
        symbol=symbol,
        direction=direction,
        qty=qty,
        entry_price=entry,
        entry_time=TS,
        stop_price=entry * 0.95,
    )


def test_maintenance_margin_sums_absolute_notional():
    positions = {"BTCUSDT": _pos("BTCUSDT", 1, 1.0, 100.0)}
    mm = maintenance_margin(positions, {"BTCUSDT": 100.0}, MMR)
    assert mm == pytest.approx(100.0 * 0.004)


def test_maintenance_margin_short_is_absolute():
    positions = {"ETHUSDT": _pos("ETHUSDT", -1, 2.0, 50.0)}
    mm = maintenance_margin(positions, {"ETHUSDT": 50.0}, MMR)
    assert mm == pytest.approx(100.0 * 0.005)


def test_maintenance_margin_multi_symbol():
    positions = {
        "BTCUSDT": _pos("BTCUSDT", 1, 1.0, 100.0),
        "ETHUSDT": _pos("ETHUSDT", -1, 2.0, 50.0),
    }
    mm = maintenance_margin(positions, {"BTCUSDT": 100.0, "ETHUSDT": 50.0}, MMR)
    assert mm == pytest.approx(100.0 * 0.004 + 100.0 * 0.005)


def test_maintenance_margin_missing_mark_raises():
    positions = {"BTCUSDT": _pos("BTCUSDT", 1, 1.0, 100.0)}
    with pytest.raises(ValueError, match="BTCUSDT"):
        maintenance_margin(positions, {}, MMR)


def test_portfolio_liquidated_when_equity_below_maintenance():
    assert portfolio_liquidated(equity=10.0, maintenance=10.0) is True
    assert portfolio_liquidated(equity=10.01, maintenance=10.0) is False


def test_no_liquidation_when_equity_far_above_maintenance():
    equity = 1000.0
    pos = _pos(qty=1.0, entry=100.0)
    mm = maintenance_margin({"BTCUSDT": pos}, {"BTCUSDT": 100.0}, MMR)
    assert portfolio_liquidated(equity=equity - 10.0, maintenance=mm) is False
