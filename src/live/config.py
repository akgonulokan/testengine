from __future__ import annotations

import re
from dataclasses import dataclass

from src.config import (
    DAILY_MAX_LOSS_PCT,
    GROSS_CAP,
    MAX_CONCURRENT_POSITIONS,
    MAX_SAME_DIRECTION,
    PER_SYMBOL_CAP,
    RISK_PCT,
    SYMBOLS,
    TRAILING_ATR_MULT,
)

_SAFE_SESSION_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_VALID_WORKING_TYPES = ("CONTRACT_PRICE", "MARK_PRICE")
_VALID_MARGIN_MODES = ("cross", "isolated")
_VALID_REVERSE_MODES = ("none", "close", "flip")


@dataclass(frozen=True)
class LiveConfig:
    session_id: str
    strategy: str
    timeframe: str = "4h"
    symbols: tuple[str, ...] = tuple(SYMBOLS)
    risk_pct: float = RISK_PCT
    trailing_atr_mult: float = TRAILING_ATR_MULT
    initial_stop_atr_mult: float | None = None
    reverse_mode: str = "none"
    use_strategy_exit: bool = False
    enable_trailing: bool = True
    max_dd_stop: float | None = 0.25
    daily_max_loss_pct: float = DAILY_MAX_LOSS_PCT
    warmup_bars: int = 1000
    max_concurrent: int = MAX_CONCURRENT_POSITIONS
    max_same_direction: int = MAX_SAME_DIRECTION
    gross_cap: float = GROSS_CAP
    per_symbol_cap: float = PER_SYMBOL_CAP
    min_adv_quote: float | None = None
    max_bar_range_pct: float | None = None
    max_adverse_funding_rate: float | None = None
    htf_ema_period: int | None = None
    fixed_notional: float | None = None
    max_participation: float = 0.10
    leverage: int = 5
    margin_mode: str = "cross"
    working_type: str = "CONTRACT_PRICE"
    mode: str = "demo"
    max_signal_age_sec: int = 900
    dry_run: bool = False
    close_on_kill_switch: bool = True

    def __post_init__(self) -> None:
        if not self.session_id or ".." in self.session_id or not _SAFE_SESSION_RE.match(self.session_id):
            raise ValueError(f"Invalid session_id: {self.session_id!r}")
        if not self.strategy:
            raise ValueError("strategy must be specified.")
        if self.mode != "demo":
            raise ValueError("Only mode='demo' is supported; mainnet is disabled for safety.")
        if self.working_type not in _VALID_WORKING_TYPES:
            raise ValueError(f"working_type must be one of {_VALID_WORKING_TYPES}.")
        if self.margin_mode not in _VALID_MARGIN_MODES:
            raise ValueError(f"margin_mode must be one of {_VALID_MARGIN_MODES}.")
        if self.reverse_mode not in _VALID_REVERSE_MODES:
            raise ValueError(f"reverse_mode must be one of {_VALID_REVERSE_MODES}.")
        if self.leverage < 1 or self.leverage > 20:
            raise ValueError("leverage must be in [1, 20].")
        if self.risk_pct <= 0 or self.risk_pct > 0.1:
            raise ValueError("risk_pct must be in (0, 0.1].")
        if self.trailing_atr_mult <= 0:
            raise ValueError("trailing_atr_mult must be positive.")
        if self.max_signal_age_sec < 0:
            raise ValueError("max_signal_age_sec cannot be negative.")
        if not self.symbols:
            raise ValueError("At least one symbol must be provided.")
        if self.max_concurrent < 1 or self.max_same_direction < 1:
            raise ValueError("max_concurrent and max_same_direction must be >= 1.")
        if self.gross_cap <= 0 or self.per_symbol_cap <= 0:
            raise ValueError("gross_cap and per_symbol_cap must be positive.")
        if self.max_participation < 0 or self.max_participation > 1:
            raise ValueError("max_participation must be in [0, 1].")
        min_warmup = max(250, (self.htf_ema_period or 0) + 50)
        if self.warmup_bars < min_warmup:
            raise ValueError(f"warmup_bars ({self.warmup_bars}) must be at least {min_warmup}.")

    def meta_dict(self) -> dict:
        return {
            "mode": self.mode,
            "strategy": str(self.strategy),
            "timeframe": str(self.timeframe),
            "symbols": sorted(self.symbols),
            "risk_pct": float(self.risk_pct),
            "trailing_atr_mult": float(self.trailing_atr_mult),
            "initial_stop_atr_mult": float(self.initial_stop_atr_mult) if self.initial_stop_atr_mult is not None else None,
            "reverse_mode": str(self.reverse_mode),
            "use_strategy_exit": bool(self.use_strategy_exit),
            "enable_trailing": bool(self.enable_trailing),
            "max_dd_stop": float(self.max_dd_stop) if self.max_dd_stop is not None else None,
            "daily_max_loss_pct": float(self.daily_max_loss_pct),
            "max_concurrent": int(self.max_concurrent),
            "max_same_direction": int(self.max_same_direction),
            "gross_cap": float(self.gross_cap),
            "per_symbol_cap": float(self.per_symbol_cap),
            "min_adv_quote": float(self.min_adv_quote) if self.min_adv_quote is not None else None,
            "max_bar_range_pct": float(self.max_bar_range_pct) if self.max_bar_range_pct is not None else None,
            "max_adverse_funding_rate": float(self.max_adverse_funding_rate) if self.max_adverse_funding_rate is not None else None,
            "htf_ema_period": int(self.htf_ema_period) if self.htf_ema_period is not None else None,
            "fixed_notional": float(self.fixed_notional) if self.fixed_notional is not None else None,
            "max_participation": float(self.max_participation),
            "leverage": int(self.leverage),
            "margin_mode": self.margin_mode,
            "working_type": self.working_type,
        }
