from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.strategies.registry import register

# Minimal baseline strategy for verifying the engine end-to-end.
ADV_WINDOW = 480


@dataclass(frozen=True)
class EmaCrossParams:
    fast: int = 12
    slow: int = 48
    atr_period: int = 14


@register
class EmaCrossStrategy:
    name = "ema_cross"
    params_cls = EmaCrossParams
    frozen = ("slow", "atr_period")
    tunable = ("fast",)

    def __init__(self, params: EmaCrossParams | None = None) -> None:
        self.params = params if params is not None else self.params_cls()

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        required = ("open", "high", "low", "close", "volume")
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise KeyError(f"Missing columns: {missing}")

        out = df.copy()
        close = out["close"].astype("float64")

        fast = close.ewm(span=self.params.fast, adjust=False).mean()
        slow = close.ewm(span=self.params.slow, adjust=False).mean()

        prev_close = close.shift(1)
        true_range = pd.concat(
            [
                out["high"] - out["low"],
                (out["high"] - prev_close).abs(),
                (out["low"] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        out["atr"] = (
            true_range.rolling(self.params.atr_period, min_periods=self.params.atr_period)
            .mean()
            .astype("float64")
        )

        atr_ready = out["atr"].notna()
        cross_up = (fast > slow) & (fast.shift(1) <= slow.shift(1))
        cross_dn = (fast < slow) & (fast.shift(1) >= slow.shift(1))
        out["long_sig"] = (cross_up & atr_ready).astype(bool)
        out["short_sig"] = (cross_dn & atr_ready).astype(bool)

        quote_volume = out["volume"].astype("float64") * close
        out["adv_quote"] = quote_volume.rolling(ADV_WINDOW, min_periods=1).median().astype("float64")
        return out
