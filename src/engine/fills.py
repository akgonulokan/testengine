from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

from src.config import (
    COMMISSION_PCT,
    HALF_SPREAD_PCT,
    IMPACT_COEF,
    LATENCY_BARS,
    MAX_PARTICIPATION,
)


class OrderRejected(RuntimeError):

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class FillConfig:

    commission_pct: float = COMMISSION_PCT
    half_spread_pct: float = HALF_SPREAD_PCT
    impact_coef: float = IMPACT_COEF
    latency_bars: int = LATENCY_BARS
    max_participation: float = MAX_PARTICIPATION
    min_notional: float = 0.0
    tick_size: float = 0.0
    step_size: float = 0.0

    def __post_init__(self) -> None:
        if self.latency_bars < 0:
            raise ValueError("latency_bars negatif olamaz.")
        if self.commission_pct < 0:
            raise ValueError("commission_pct negatif olamaz.")
        if self.half_spread_pct < 0:
            raise ValueError("half_spread_pct negatif olamaz.")
        if self.impact_coef < 0:
            raise ValueError("impact_coef negatif olamaz.")
        if self.max_participation < 0 or self.max_participation > 1:
            raise ValueError("max_participation [0, 1] aralığında olmalı.")
        if self.min_notional < 0:
            raise ValueError("min_notional negatif olamaz.")
        if self.tick_size < 0:
            raise ValueError("tick_size negatif olamaz.")
        if self.step_size < 0:
            raise ValueError("step_size negatif olamaz.")


class FillModel:
    def __init__(self, config: FillConfig) -> None:
        self.config = config

    @property
    def latency_bars(self) -> int:
        return self.config.latency_bars

    def fill_price(
        self,
        direction: int,
        ref_price: float,
        notional: float,
        adv_quote: float,
        tick_size: float | None = None,
    ) -> float:
        if direction not in (1, -1):
            raise ValueError("direction +1 veya -1 olmalı.")
        if ref_price <= 0:
            raise ValueError("ref_price pozitif olmalı.")

        slip = float(self.config.half_spread_pct)
        if adv_quote is not None:
            adv = float(adv_quote)
            if math.isfinite(adv) and adv > 0 and notional > 0:
                ratio = min(float(notional) / adv, 1.0)
                slip += float(self.config.impact_coef) * math.sqrt(ratio)

        raw = ref_price * (1.0 + slip * direction)
        return self.round_price(raw, direction, tick_size=tick_size)

    def exit_price(
        self,
        position_direction: int,
        ref_price: float,
        notional: float,
        adv_quote: float,
        tick_size: float | None = None,
    ) -> float:
        if position_direction not in (1, -1):
            raise ValueError("position_direction +1 veya -1 olmalı.")
        return self.fill_price(
            -position_direction,
            ref_price,
            notional,
            adv_quote,
            tick_size=tick_size,
        )

    def round_price(
        self, price: float, direction: int, tick_size: float | None = None
    ) -> float:
        tick = float(self.config.tick_size if tick_size is None else tick_size)
        if tick <= 0:
            return float(price)
        d_price = Decimal(str(float(price)))
        d_tick = Decimal(str(tick))
        rounding = ROUND_CEILING if direction == 1 else ROUND_FLOOR
        units = (d_price / d_tick).to_integral_value(rounding=rounding)
        return float(units * d_tick)

    def round_qty(self, qty: float, step_size: float | None = None) -> float:
        step = float(self.config.step_size if step_size is None else step_size)
        if step <= 0:
            if qty <= 0:
                raise OrderRejected(
                    "qty_below_step", f"Miktar pozitif değil (qty={qty})."
                )
            return float(qty)
        d_qty = Decimal(str(float(qty)))
        d_step = Decimal(str(step))
        units = (d_qty / d_step).to_integral_value(rounding=ROUND_FLOOR)
        rounded = float(units * d_step)
        if rounded <= 0:
            raise OrderRejected(
                "qty_below_step",
                f"Miktar step altına düştü (qty={qty}, step={step}).",
            )
        return rounded

    def fee(self, qty: float, price: float) -> float:
        return float(qty) * float(price) * float(self.config.commission_pct)

    def _validate_liquidity_inputs(
        self, adv_quote: float, bar_quote_volume: float
    ) -> tuple[float, float]:
        adv = float(adv_quote)
        bar_volume = float(bar_quote_volume)
        if not (math.isfinite(adv) and math.isfinite(bar_volume)):
            raise OrderRejected(
                "liquidity",
                "Likidite verisi eksik (ADV veya bar hacmi NaN/sonsuz); "
                "bilinmeyen likiditeyle emir gönderilmez.",
            )
        return adv, bar_volume

    def validate_order(
        self,
        notional: float,
        price: float,
        adv_quote: float,
        bar_quote_volume: float,
        min_notional: float | None = None,
    ) -> None:
        floor = float(self.config.min_notional if min_notional is None else min_notional)
        if notional <= 0 or (floor > 0 and notional < floor):
            raise OrderRejected(
                "min_notional",
                f"Emir min notional altında ({notional:.2f} < {floor}).",
            )

        if float(self.config.max_participation) > 0.0:
            adv, bar_volume = self._validate_liquidity_inputs(adv_quote, bar_quote_volume)
            liquidity = min(adv, bar_volume)
            cap = float(self.config.max_participation) * liquidity
            if cap <= 0 or notional > cap:
                raise OrderRejected(
                    "liquidity",
                    f"Likidite tavanı aşıldı ({notional:.2f} > {cap:.2f}; "
                    f"%{self.config.max_participation * 100:.2f} ADV/bar hacmi).",
                )

    def build(
        self,
        direction: int,
        ref_price: float,
        target_notional: float,
        adv_quote: float,
        bar_quote_volume: float,
        tick_size: float | None = None,
        step_size: float | None = None,
        min_notional: float | None = None,
    ) -> tuple[float, float, float]:
        if float(self.config.max_participation) > 0.0:
            self._validate_liquidity_inputs(adv_quote, bar_quote_volume)
        if target_notional <= 0:
            raise OrderRejected(
                "min_notional",
                f"Hedef notional pozitif değil ({target_notional:.2f}).",
            )

        price = self.fill_price(
            direction, ref_price, target_notional, adv_quote, tick_size=tick_size
        )
        qty = self.round_qty(target_notional / price, step_size=step_size)
        actual_notional = qty * price
        self.validate_order(
            actual_notional,
            price,
            adv_quote,
            bar_quote_volume,
            min_notional=min_notional,
        )
        fee = self.fee(qty, price)
        return qty, price, fee
