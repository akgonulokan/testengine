from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.strategies.registry import register

_FROZEN_FIELDS = (
    "kama_fast",
    "atr_period",
    "use_rsi_slope_filter",
    "use_atr_filter",
    "use_kama_slope_magnitude",
    "start_use_breakout_confirm",
    "enable_impulse_start",
    "impulse_rsi_base",
    "start_one_per_direction",
    "use_rsi_extreme_filter",
    "extreme_affects_start",
)

_TUNABLE_FIELDS = (
    "kama_er_period",
    "kama_slow",
    "rsi_period",
    "rsi_buy_level",
    "rsi_sell_level",
    "rsi_slope_bars",
    "min_rsi_slope_delta",
    "atr_avg_lookback",
    "atr_min_k",
    "kama_slope_bars",
    "slope_atr_factor",
    "start_kama_trend_bars",
    "start_min_dist_atr",
    "start_breakout_bars",
    "start_near_lookback",
    "start_near_atr_frac",
    "impulse_body_atr",
    "impulse_close_dist_atr",
    "start_rearm_opp_bars",
    "start_cooldown_bars",
    "start_opp_cooldown_bars",
    "rsi_overbought",
    "rsi_oversold",
)


@dataclass(frozen=True)
class KamaStartV1Params:

    kama_er_period: int = 10
    kama_fast: int = 2
    kama_slow: int = 30
    rsi_period: int = 14
    rsi_buy_level: float = 55.0
    rsi_sell_level: float = 45.0
    use_rsi_slope_filter: bool = True
    rsi_slope_bars: int = 3
    min_rsi_slope_delta: float = 0.20
    atr_period: int = 14
    use_atr_filter: bool = True
    atr_avg_lookback: int = 50
    atr_min_k: float = 0.80
    use_kama_slope_magnitude: bool = True
    kama_slope_bars: int = 5
    slope_atr_factor: float = 0.12
    start_kama_trend_bars: int = 2
    start_min_dist_atr: float = 0.08
    start_use_breakout_confirm: bool = True
    start_breakout_bars: int = 2
    enable_impulse_start: bool = True
    start_near_lookback: int = 10
    start_near_atr_frac: float = 0.12
    impulse_body_atr: float = 0.45
    impulse_close_dist_atr: float = 0.12
    impulse_rsi_base: float = 50.0
    start_one_per_direction: bool = True
    start_rearm_opp_bars: int = 2
    start_cooldown_bars: int = 12
    start_opp_cooldown_bars: int = 2
    use_rsi_extreme_filter: bool = True
    rsi_overbought: float = 72.0
    rsi_oversold: float = 28.0
    extreme_affects_start: bool = True


@dataclass(frozen=True)
class KamaStartV2Params:

    kama_er_period: int = 12
    kama_fast: int = 2
    kama_slow: int = 24
    rsi_period: int = 10
    rsi_buy_level: float = 54.0
    rsi_sell_level: float = 46.0
    use_rsi_slope_filter: bool = True
    rsi_slope_bars: int = 8
    min_rsi_slope_delta: float = 0.35
    atr_period: int = 14
    use_atr_filter: bool = True
    atr_avg_lookback: int = 100
    atr_min_k: float = 0.95
    use_kama_slope_magnitude: bool = True
    kama_slope_bars: int = 7
    slope_atr_factor: float = 0.16
    start_kama_trend_bars: int = 3
    start_min_dist_atr: float = 0.12
    start_use_breakout_confirm: bool = True
    start_breakout_bars: int = 6
    enable_impulse_start: bool = True
    start_near_lookback: int = 30
    start_near_atr_frac: float = 0.15
    impulse_body_atr: float = 0.65
    impulse_close_dist_atr: float = 0.15
    impulse_rsi_base: float = 50.0
    start_one_per_direction: bool = True
    start_rearm_opp_bars: int = 6
    start_cooldown_bars: int = 36
    start_opp_cooldown_bars: int = 8
    use_rsi_extreme_filter: bool = True
    rsi_overbought: float = 80.0
    rsi_oversold: float = 20.0
    extreme_affects_start: bool = True


def calc_kama(close: np.ndarray, er_period: int, fast: int, slow: int) -> np.ndarray:
    n = len(close)
    kama = np.empty(n, dtype=np.float64)
    if n == 0:
        return kama

    kama[0] = close[0]
    fast_sc = 2.0 / (fast + 1.0)
    slow_sc = 2.0 / (slow + 1.0)
    abs_diff = np.abs(np.diff(close, prepend=close[0]))
    csum = np.cumsum(abs_diff)

    for t in range(1, n):
        j = t - er_period if t > er_period else 0
        change = abs(close[t] - close[j])
        volatility = csum[t] - csum[j]
        er = (change / volatility) if volatility > 0.0 else 0.0
        sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
        kama[t] = kama[t - 1] + sc * (close[t] - kama[t - 1])
    return kama


def calc_wilder_rsi(close: np.ndarray, period: int) -> np.ndarray:
    n = len(close)
    rsi = np.full(n, np.nan, dtype=np.float64)
    if n <= period or period < 1:
        return rsi

    delta = np.diff(close)
    gains = np.maximum(delta, 0.0)
    losses = np.maximum(-delta, 0.0)

    avg_g = float(np.mean(gains[:period]))
    avg_l = float(np.mean(losses[:period]))
    if avg_l == 0.0:
        rsi[period] = 50.0 if avg_g == 0.0 else 100.0
    else:
        rsi[period] = 100.0 - 100.0 / (1.0 + avg_g / avg_l)

    inv_p = 1.0 / period
    pm1 = period - 1.0
    for t in range(period + 1, n):
        avg_g = (avg_g * pm1 + gains[t - 1]) * inv_p
        avg_l = (avg_l * pm1 + losses[t - 1]) * inv_p
        if avg_l == 0.0:
            rsi[t] = 50.0 if avg_g == 0.0 else 100.0
        else:
            rsi[t] = 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    return rsi


def _build_kama_start_features(
    df: pd.DataFrame, params: KamaStartV1Params | KamaStartV2Params
) -> pd.DataFrame:
    required = ("open", "high", "low", "close", "volume")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Eksik sütunlar: {missing}")

    out = df.copy()
    n = len(out)
    if n == 0:
        out["atr"] = pd.Series(dtype="float64", index=out.index)
        out["adv_quote"] = pd.Series(dtype="float64", index=out.index)
        out["long_sig"] = pd.Series(dtype=bool, index=out.index)
        out["short_sig"] = pd.Series(dtype=bool, index=out.index)
        return out

    o = out["open"].to_numpy(dtype=np.float64)
    h = out["high"].to_numpy(dtype=np.float64)
    l = out["low"].to_numpy(dtype=np.float64)
    c = out["close"].to_numpy(dtype=np.float64)
    v = out["volume"].to_numpy(dtype=np.float64)

    kama = calc_kama(c, params.kama_er_period, params.kama_fast, params.kama_slow)
    rsi = calc_wilder_rsi(c, params.rsi_period)

    prev_c = np.roll(c, 1)
    prev_c[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    tr[0] = h[0] - l[0]

    atr_series = (
        pd.Series(tr, index=out.index)
        .rolling(params.atr_period, min_periods=params.atr_period)
        .mean()
        .astype("float64")
    )
    atr = atr_series.to_numpy(dtype=np.float64)
    atr_avg = (
        atr_series.rolling(params.atr_avg_lookback, min_periods=1)
        .mean()
        .to_numpy(dtype=np.float64)
    )

    idx_arr = np.arange(n)
    idx_rsi = np.maximum(0, idx_arr - params.rsi_slope_bars)
    rsi_ref = rsi[idx_rsi]

    valid = (idx_arr >= 1) & (~np.isnan(atr)) & (atr > 0.0) & (~np.isnan(rsi))
    if params.use_rsi_slope_filter:
        valid = valid & (~np.isnan(rsi_ref))

    a_arr = np.maximum(np.where(np.isnan(atr), 0.0, atr), 1e-8)
    atr_ok = (atr >= atr_avg * params.atr_min_k) if params.use_atr_filter else np.ones(n, dtype=bool)

    if params.use_rsi_extreme_filter:
        rsi_too_high = rsi >= params.rsi_overbought
        rsi_too_low = rsi <= params.rsi_oversold
    else:
        rsi_too_high = np.zeros(n, dtype=bool)
        rsi_too_low = np.zeros(n, dtype=bool)

    rsi_buy_ok = rsi >= params.rsi_buy_level
    rsi_sell_ok = rsi <= params.rsi_sell_level

    if params.use_rsi_slope_filter:
        dr = rsi - rsi_ref
        rsi_slope_up_ok = dr >= params.min_rsi_slope_delta
        rsi_slope_dn_ok = dr <= -params.min_rsi_slope_delta
    else:
        rsi_slope_up_ok = np.ones(n, dtype=bool)
        rsi_slope_dn_ok = np.ones(n, dtype=bool)

    if params.use_kama_slope_magnitude:
        idx_kama = np.maximum(0, idx_arr - params.kama_slope_bars)
        dk = kama - kama[idx_kama]
        need = a_arr * params.slope_atr_factor
        kama_slope_up_ok = dk >= need
        kama_slope_dn_ok = (-dk) >= need
    else:
        kama_slope_up_ok = np.ones(n, dtype=bool)
        kama_slope_dn_ok = np.ones(n, dtype=bool)

    kama_up_step = np.ones(n, dtype=bool)
    kama_dn_step = np.ones(n, dtype=bool)
    if n > 1:
        kama_up_step[1:] = kama[1:] > kama[:-1]
        kama_dn_step[1:] = kama[1:] < kama[:-1]

    if params.start_kama_trend_bars <= 0:
        kama_trend_up_ok = np.ones(n, dtype=bool)
        kama_trend_dn_ok = np.ones(n, dtype=bool)
    else:
        kama_trend_up_ok = (
            pd.Series(kama_up_step.astype(np.float64))
            .rolling(params.start_kama_trend_bars, min_periods=1)
            .min()
            .to_numpy(dtype=np.float64)
            > 0.5
        )
        kama_trend_dn_ok = (
            pd.Series(kama_dn_step.astype(np.float64))
            .rolling(params.start_kama_trend_bars, min_periods=1)
            .min()
            .to_numpy(dtype=np.float64)
            > 0.5
        )

    close_dist_up_ok = (c - kama) >= a_arr * params.start_min_dist_atr
    close_dist_dn_ok = (kama - c) >= a_arr * params.start_min_dist_atr

    cross_up = np.zeros(n, dtype=bool)
    cross_dn = np.zeros(n, dtype=bool)
    if n > 1:
        cross_up[1:] = (c[:-1] <= kama[:-1]) & (c[1:] > kama[1:])
        cross_dn[1:] = (c[:-1] >= kama[:-1]) & (c[1:] < kama[1:])

    if params.start_use_breakout_confirm:
        hh = (
            pd.Series(h)
            .shift(1)
            .rolling(params.start_breakout_bars, min_periods=1)
            .max()
            .to_numpy(dtype=np.float64)
        )
        ll = (
            pd.Series(l)
            .shift(1)
            .rolling(params.start_breakout_bars, min_periods=1)
            .min()
            .to_numpy(dtype=np.float64)
        )
        start_break_up_ok = c > hh
        start_break_dn_ok = c < ll
    else:
        start_break_up_ok = np.ones(n, dtype=bool)
        start_break_dn_ok = np.ones(n, dtype=bool)

    start_buy_cross = (
        cross_up
        & atr_ok
        & rsi_buy_ok
        & rsi_slope_up_ok
        & kama_trend_up_ok
        & close_dist_up_ok
        & kama_slope_up_ok
        & start_break_up_ok
    )
    start_sell_cross = (
        cross_dn
        & atr_ok
        & rsi_sell_ok
        & rsi_slope_dn_ok
        & kama_trend_dn_ok
        & close_dist_dn_ok
        & kama_slope_dn_ok
        & start_break_dn_ok
    )

    if params.enable_impulse_start:
        tol = a_arr * params.start_near_atr_frac
        touched = (~np.isnan(atr)) & (
            (np.abs(c - kama) <= tol)
            | (np.abs(h - kama) <= tol)
            | (np.abs(l - kama) <= tol)
        )
        near = (
            pd.Series(touched.astype(np.float64))
            .shift(1)
            .rolling(params.start_near_lookback, min_periods=1)
            .max()
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
            > 0.5
        )
        body = np.abs(c - o)
        bull_imp = (c > o) & (body >= a_arr * params.impulse_body_atr)
        bear_imp = (c < o) & (body >= a_arr * params.impulse_body_atr)

        start_buy_impulse = (
            atr_ok
            & near
            & (c > kama)
            & (rsi >= params.impulse_rsi_base)
            & rsi_slope_up_ok
            & kama_up_step
            & bull_imp
            & ((c - kama) >= a_arr * params.impulse_close_dist_atr)
        )
        start_sell_impulse = (
            atr_ok
            & near
            & (c < kama)
            & (rsi <= params.impulse_rsi_base)
            & rsi_slope_dn_ok
            & kama_dn_step
            & bear_imp
            & ((kama - c) >= a_arr * params.impulse_close_dist_atr)
        )
    else:
        start_buy_impulse = np.zeros(n, dtype=bool)
        start_sell_impulse = np.zeros(n, dtype=bool)

    raw_buy = valid & (start_buy_cross | start_buy_impulse)
    raw_sell = valid & (start_sell_cross | start_sell_impulse)
    if params.use_rsi_extreme_filter and params.extreme_affects_start:
        raw_buy = raw_buy & (~rsi_too_high)
        raw_sell = raw_sell & (~rsi_too_low)

    raw_buy_list = raw_buy.tolist()
    raw_sell_list = raw_sell.tolist()
    below_list = (c < kama).tolist()
    above_list = (c > kama).tolist()

    long_sig = [False] * n
    short_sig = [False] * n

    last_start_dir = 0
    last_start_idx = -1
    buy_armed = True
    sell_armed = True
    below_count = 0
    above_count = 0
    rearm_bars = params.start_rearm_opp_bars
    one_per_dir = params.start_one_per_direction
    cd_bars = params.start_cooldown_bars
    opp_cd_bars = params.start_opp_cooldown_bars

    for t in range(1, n):
        if not buy_armed and below_count >= rearm_bars:
            buy_armed = True
        if not sell_armed and above_count >= rearm_bars:
            sell_armed = True

        sb = raw_buy_list[t]
        ss = raw_sell_list[t]

        if sb or ss:
            if last_start_idx >= 0:
                bars_since = t - last_start_idx
                if last_start_dir == 1:
                    if bars_since < cd_bars:
                        sb = False
                    if bars_since < opp_cd_bars:
                        ss = False
                elif last_start_dir == -1:
                    if bars_since < cd_bars:
                        ss = False
                    if bars_since < opp_cd_bars:
                        sb = False

            if one_per_dir:
                if not buy_armed:
                    sb = False
                if not sell_armed:
                    ss = False

            if sb:
                long_sig[t] = True
                last_start_dir = 1
                last_start_idx = t
                if one_per_dir:
                    buy_armed = False
                    sell_armed = True
            elif ss:
                short_sig[t] = True
                last_start_dir = -1
                last_start_idx = t
                if one_per_dir:
                    sell_armed = False
                    buy_armed = True

        if below_list[t]:
            below_count += 1
            above_count = 0
        elif above_list[t]:
            above_count += 1
            below_count = 0

    out["atr"] = atr_series
    out["long_sig"] = pd.Series(long_sig, index=out.index, dtype=bool)
    out["short_sig"] = pd.Series(short_sig, index=out.index, dtype=bool)

    delta_sec = max(1.0, float((out.index[1] - out.index[0]).total_seconds())) if n >= 2 else 3600.0
    bars_per_day = max(1, int(round(86400.0 / delta_sec)))
    quote_vol = pd.Series(v * c, index=out.index, dtype="float64")
    daily_quote_vol = quote_vol.rolling(bars_per_day, min_periods=1).mean() * float(bars_per_day)
    out["adv_quote"] = (
        daily_quote_vol.rolling(20 * bars_per_day, min_periods=1)
        .median()
        .astype("float64")
    )
    return out


@register
class KamaStartStandardStrategy:

    name = "kama_start_v1"
    params_cls = KamaStartV1Params
    frozen = _FROZEN_FIELDS
    tunable = _TUNABLE_FIELDS

    def __init__(self, params: KamaStartV1Params | None = None) -> None:
        self.params = params if params is not None else self.params_cls()

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        return _build_kama_start_features(df, self.params)


@register
class KamaStartQualityStrategy:

    name = "kama_start_v2"
    params_cls = KamaStartV2Params
    frozen = _FROZEN_FIELDS
    tunable = _TUNABLE_FIELDS

    def __init__(self, params: KamaStartV2Params | None = None) -> None:
        self.params = params if params is not None else self.params_cls()

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        return _build_kama_start_features(df, self.params)
