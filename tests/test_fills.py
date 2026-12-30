from __future__ import annotations

import pytest

from src.engine.fills import FillConfig, FillModel, OrderRejected


def _model(**kw):
    cfg = FillConfig(
        commission_pct=0.0004,
        half_spread_pct=kw.get("half_spread_pct", 0.0005),
        impact_coef=kw.get("impact_coef", 0.10),
        latency_bars=kw.get("latency_bars", 0),
        max_participation=kw.get("max_participation", 0.01),
        min_notional=kw.get("min_notional", 5.0),
        tick_size=kw.get("tick_size", 0.1),
        step_size=kw.get("step_size", 0.001),
    )
    return FillModel(cfg)


def test_long_fill_is_adverse():
    m = _model()
    price = m.fill_price(direction=1, ref_price=100.0, notional=1000.0, adv_quote=1e9)
    assert price > 100.0


def test_short_fill_is_adverse():
    m = _model()
    price = m.fill_price(direction=-1, ref_price=100.0, notional=1000.0, adv_quote=1e9)
    assert price < 100.0


def test_exit_price_is_adverse_for_long_and_short():
    m = _model(tick_size=0.01)
    assert m.exit_price(1, ref_price=100.0, notional=1000.0, adv_quote=1e9) < 100.0
    assert m.exit_price(-1, ref_price=100.0, notional=1000.0, adv_quote=1e9) > 100.0


def test_impact_grows_with_notional():
    m = _model()
    small = m.fill_price(1, 100.0, notional=1_000.0, adv_quote=1e8)
    large = m.fill_price(1, 100.0, notional=1_000_000.0, adv_quote=1e8)
    assert large > small


def test_tick_rounding_is_adverse_for_long():
    m = _model(tick_size=0.5)
    price = m.fill_price(1, 100.03, notional=100.0, adv_quote=1e9)
    assert abs(price / 0.5 - round(price / 0.5)) < 1e-9
    assert price >= 100.03


def test_tick_rounding_is_adverse_for_short():
    m = _model(tick_size=0.5)
    price = m.fill_price(-1, 100.03, notional=100.0, adv_quote=1e9)
    assert abs(price / 0.5 - round(price / 0.5)) < 1e-9
    assert price <= 100.03


def test_qty_rounds_down_to_step():
    m = _model(step_size=0.001)
    assert m.round_qty(0.123456) == pytest.approx(0.123)


def test_qty_below_step_is_rejected():
    m = _model(step_size=0.001)
    with pytest.raises(OrderRejected) as exc:
        m.round_qty(0.0004)
    assert exc.value.code == "qty_below_step"


def test_min_notional_rejection():
    m = _model(min_notional=10.0)
    with pytest.raises(OrderRejected, match="min") as exc:
        m.validate_order(notional=9.0, price=100.0, adv_quote=1e9, bar_quote_volume=1e9)
    assert exc.value.code == "min_notional"


def test_min_notional_checked_after_step_rounding():
    m = _model(
        half_spread_pct=0.0,
        impact_coef=0.0,
        tick_size=0.01,
        step_size=0.1,
        min_notional=12.0,
        max_participation=1.0,
    )
    with pytest.raises(OrderRejected) as exc:
        m.build(1, ref_price=100.0, target_notional=15.0, adv_quote=1e9, bar_quote_volume=1e9)
    assert exc.value.code == "min_notional"


def test_participation_rejection():
    m = _model(max_participation=0.01)
    with pytest.raises(OrderRejected, match="(?i)liquidity") as exc:
        m.validate_order(
            notional=2000.0, price=100.0, adv_quote=100_000.0, bar_quote_volume=1e9
        )
    assert exc.value.code == "liquidity"


def test_participation_ok_below_cap():
    m = _model(max_participation=0.01)
    m.validate_order(
        notional=500.0, price=100.0, adv_quote=100_000.0, bar_quote_volume=1e9
    )


def test_bar_volume_cap_rejection():
    m = _model(max_participation=0.01)
    with pytest.raises(OrderRejected, match="(?i)liquidity") as exc:
        m.validate_order(
            notional=100.0, price=100.0, adv_quote=1e9, bar_quote_volume=100.0
        )
    assert exc.value.code == "liquidity"


def test_fee_is_commission_times_notional():
    m = _model()
    assert m.fee(qty=2.0, price=100.0) == pytest.approx(0.08)


def test_latency_bars_is_exposed():
    assert _model(latency_bars=1).latency_bars == 1


def test_fill_config_rejects_invalid_bounds():
    with pytest.raises(ValueError, match="latency_bars"):
        FillConfig(latency_bars=-1)
    with pytest.raises(ValueError, match="commission_pct"):
        FillConfig(commission_pct=-0.001)
    with pytest.raises(ValueError, match="max_participation"):
        FillConfig(max_participation=1.5)
