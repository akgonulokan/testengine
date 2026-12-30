from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class Position:

    symbol: str
    direction: int
    qty: float
    entry_price: float
    entry_time: pd.Timestamp
    stop_price: float
    funding_acc: float = 0.0
    entry_fee: float = 0.0
    bars_held: int = 0
    tp_price: float | None = None

    def __post_init__(self) -> None:
        if self.direction not in (1, -1):
            raise ValueError("direction must be +1 or -1.")
        if self.qty <= 0:
            raise ValueError("qty must be positive.")
        if self.entry_price <= 0:
            raise ValueError("entry_price must be positive.")
        if self.tp_price is not None and self.tp_price <= 0:
            raise ValueError("tp_price must be positive.")

    @property
    def is_long(self) -> bool:
        return self.direction == 1

    def notional(self, mark: float) -> float:
        return self.qty * mark

    def unrealized(self, mark: float) -> float:
        return self.qty * (mark - self.entry_price) * self.direction

    def update_trailing_stop(self, close: float, atr_value: float, mult: float) -> bool:
        if atr_value is None or not (atr_value > 0):
            return False
        if self.is_long:
            candidate = close - mult * atr_value
            if candidate > self.stop_price:
                self.stop_price = candidate
                return True
        else:
            candidate = close + mult * atr_value
            if candidate < self.stop_price:
                self.stop_price = candidate
                return True
        return False
