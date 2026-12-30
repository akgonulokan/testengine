from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.engine.position import Position


class AccountingError(RuntimeError):
    pass


@dataclass
class Trade:
    symbol: str
    direction: int
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    qty: float
    gross_pnl: float
    fee: float
    funding: float
    net_pnl: float
    reason: str
    bars_held: int = 0

    def as_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "direction": self.direction,
            "entry_time": self.entry_time,
            "exit_time": self.exit_time,
            "entry_price": self.entry_price,
            "exit_price": self.exit_price,
            "qty": self.qty,
            "gross_pnl": self.gross_pnl,
            "fee": self.fee,
            "funding": self.funding,
            "net_pnl": self.net_pnl,
            "reason": self.reason,
            "bars_held": self.bars_held,
        }


@dataclass
class Account:
    cash: float
    positions: dict[str, Position] = field(default_factory=dict)

    def has(self, symbol: str) -> bool:
        return symbol in self.positions

    def equity(self, marks: dict[str, float]) -> float:
        total = self.cash
        for symbol, pos in self.positions.items():
            mark = marks.get(symbol)
            if mark is None:
                raise AccountingError(f"Missing mark price for {symbol}.")
            total += pos.unrealized(float(mark))
        return float(total)

    def gross_notional(self, marks: dict[str, float]) -> float:
        total = 0.0
        for symbol, pos in self.positions.items():
            mark = marks.get(symbol)
            if mark is None:
                raise AccountingError(f"Missing mark price for {symbol}.")
            total += abs(pos.notional(float(mark)))
        return float(total)

    def count(self) -> int:
        return len(self.positions)

    def count_direction(self, direction: int) -> int:
        return sum(1 for p in self.positions.values() if p.direction == direction)

    def add_position(self, position: Position) -> None:
        if position.symbol in self.positions:
            raise AccountingError(f"{position.symbol} is already open.")
        self.positions[position.symbol] = position

    def charge_fee(self, fee: float) -> None:
        if fee < 0:
            raise AccountingError("fee cannot be negative.")
        self.cash -= float(fee)

    def apply_funding(self, symbol: str, rate: float, mark: float) -> float:
        pos = self.positions.get(symbol)
        if pos is None:
            raise AccountingError(f"{symbol} is not open; cannot apply funding.")
        cost = pos.qty * float(mark) * float(rate) * pos.direction
        self.cash -= cost
        pos.funding_acc += cost
        return float(cost)

    def close_position(
        self,
        symbol: str,
        price: float,
        fee: float,
        time: pd.Timestamp,
        reason: str,
    ) -> Trade:
        pos = self.positions.get(symbol)
        if pos is None:
            raise AccountingError(f"{symbol} is not open; cannot close.")
        if price <= 0:
            raise AccountingError("exit price must be positive.")

        gross = pos.qty * (float(price) - pos.entry_price) * pos.direction
        self.cash += gross - float(fee)

        total_fee = float(pos.entry_fee) + float(fee)
        trade = Trade(
            symbol=symbol,
            direction=pos.direction,
            entry_time=pos.entry_time,
            exit_time=time,
            entry_price=pos.entry_price,
            exit_price=float(price),
            qty=pos.qty,
            gross_pnl=float(gross),
            fee=total_fee,
            funding=float(pos.funding_acc),
            net_pnl=float(gross - total_fee - pos.funding_acc),
            reason=reason,
            bars_held=pos.bars_held,
        )
        del self.positions[symbol]
        return trade
