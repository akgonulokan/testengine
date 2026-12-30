from __future__ import annotations

from src.engine.position import Position


def maintenance_margin(
    positions: dict[str, Position],
    marks: dict[str, float],
    mmr_map: dict[str, float],
    default_mmr: float = 0.005,
) -> float:
    total = 0.0
    for symbol, pos in positions.items():
        mark = marks.get(symbol)
        if mark is None:
            raise ValueError(f"Missing mark price for {symbol}.")
        total += abs(pos.notional(float(mark))) * float(mmr_map.get(symbol, default_mmr))
    return float(total)


def portfolio_liquidated(equity: float, maintenance: float) -> bool:
    return float(equity) <= float(maintenance)
