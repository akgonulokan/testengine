from __future__ import annotations

import pytest

from src.engine.fills import FillConfig, FillModel, OrderRejected


def _model() -> FillModel:
    return FillModel(
        FillConfig(
            commission_pct=0.0004,
            half_spread_pct=0.0005,
            impact_coef=0.0,
            max_participation=1.0,
            min_notional=50.0,
            tick_size=0.1,
            step_size=0.001,
        )
    )


def test_symbol_override_allows_smaller_min_notional():
    m = _model()
    with pytest.raises(OrderRejected):
        m.build(1, 100.0, 25.0, 1e9, 1e9)
    qty, price, fee = m.build(1, 100.0, 25.0, 1e9, 1e9, min_notional=20.0)
    assert qty > 0 and price > 0 and fee > 0


def test_symbol_override_changes_tick_size():
    m = _model()
    price_default = m.fill_price(1, 100.0, 1000.0, 1e9)
    price_override = m.fill_price(1, 100.0, 1000.0, 1e9, tick_size=0.5)
    assert abs(price_default / 0.1 - round(price_default / 0.1)) < 1e-9
    assert abs(price_override / 0.5 - round(price_override / 0.5)) < 1e-9
    assert price_override >= 100.0


def test_symbol_override_changes_step_size():
    m = _model()
    assert m.round_qty(0.123456, step_size=0.01) == pytest.approx(0.12)
    assert m.round_qty(0.123456, step_size=0.001) == pytest.approx(0.123)
