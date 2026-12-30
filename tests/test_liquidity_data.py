from __future__ import annotations

import numpy as np
import pytest

from src.engine.fills import FillConfig, FillModel, OrderRejected


def _model() -> FillModel:
    return FillModel(
        FillConfig(
            commission_pct=0.0004,
            half_spread_pct=0.0005,
            impact_coef=0.0,
            max_participation=0.01,
            min_notional=1.0,
            tick_size=0.01,
            step_size=0.001,
        )
    )


def test_nan_adv_is_rejected():
    with pytest.raises(OrderRejected, match="(?i)liquidity") as exc:
        _model().validate_order(
            100.0, 100.0, adv_quote=float("nan"), bar_quote_volume=1e9
        )
    assert exc.value.code == "liquidity"


def test_nan_bar_volume_is_rejected():
    with pytest.raises(OrderRejected, match="(?i)liquidity") as exc:
        _model().validate_order(
            100.0, 100.0, adv_quote=1e9, bar_quote_volume=float("nan")
        )
    assert exc.value.code == "liquidity"


def test_infinite_adv_is_rejected():
    with pytest.raises(OrderRejected, match="(?i)liquidity") as exc:
        _model().validate_order(
            100.0, 100.0, adv_quote=np.inf, bar_quote_volume=1e9
        )
    assert exc.value.code == "liquidity"
