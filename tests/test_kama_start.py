from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.engine.fills import FillConfig
from src.engine.portfolio import PortfolioConfig, PortfolioEngine, SymbolData
from src.pipeline import config_from_snapshot
from src.strategies.base import (
    assert_causal_features,
    validate_features,
    validate_param_spec,
)
from src.strategies.kama_start import (
    KamaStartQualityStrategy,
    KamaStartStandardStrategy,
    calc_kama,
    calc_wilder_rsi,
)
from src.strategies.registry import discover
from src.validation import normalize_pandas_freq, validate_ohlcv_frame


def _synthetic_ohlcv(n: int = 500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    rets = rng.normal(0.0, 0.008, n) + 0.006 * np.sin(np.arange(n) / 18.0)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.006, n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.006, n))
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.full(n, 50_000.0),
        },
        index=idx,
    )


def _zero_cost_fill() -> FillConfig:
    return FillConfig(
        commission_pct=0.0,
        half_spread_pct=0.0,
        impact_coef=0.0,
        max_participation=1.0,
        min_notional=1.0,
        tick_size=0.01,
        step_size=0.000001,
    )


def _simple_symbol(
    n: int = 10,
    price: float = 100.0,
    atr_value: float = 2.0,
    long_at: tuple[int, ...] = (),
    short_at: tuple[int, ...] = (),
    highs: dict[int, float] | None = None,
    lows: dict[int, float] | None = None,
) -> SymbolData:
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    frame = pd.DataFrame(
        {
            "open": np.full(n, price),
            "high": np.full(n, price * 1.001),
            "low": np.full(n, price * 0.999),
            "close": np.full(n, price),
            "volume": np.full(n, 1e6),
            "atr": np.full(n, atr_value),
            "adv_quote": np.full(n, 1e12),
            "long_sig": np.zeros(n, dtype=bool),
            "short_sig": np.zeros(n, dtype=bool),
        },
        index=idx,
    )
    for i in long_at:
        frame.iloc[i, frame.columns.get_loc("long_sig")] = True
    for i in short_at:
        frame.iloc[i, frame.columns.get_loc("short_sig")] = True
    for i, val in (highs or {}).items():
        frame.iloc[i, frame.columns.get_loc("high")] = val
    for i, val in (lows or {}).items():
        frame.iloc[i, frame.columns.get_loc("low")] = val
    return SymbolData("BTCUSDT", frame)


@pytest.mark.parametrize(
    "cls", [KamaStartStandardStrategy, KamaStartQualityStrategy]
)
def test_kama_start_contract_and_causality(cls):
    validate_param_spec(cls)
    names = discover()
    assert cls.name in names

    raw = _synthetic_ohlcv(500)
    inst = cls()
    feat = inst.build_features(raw)
    validate_features(feat)
    assert_causal_features(inst, raw, feat, cuts=(120, 250, 380))
    assert not (feat["long_sig"] & feat["short_sig"]).any()


def test_fixed_notional_10k_and_60usd_tp_long_and_short():
    data_l = _simple_symbol(long_at=(0,), highs={2: 100.80})
    cfg = PortfolioConfig(
        init_cash=10_000.0,
        trailing_atr_mult=3.0,
        per_symbol_cap=1.05,
        gross_cap=3.15,
        fixed_notional=10_000.0,
        take_profit_pct=0.006,
        fill=_zero_cost_fill(),
    )
    res_l = PortfolioEngine(cfg).run({"BTCUSDT": data_l})
    assert len(res_l.trades) == 1
    t_l = res_l.trades[0]
    assert t_l.reason == "TP"
    assert t_l.gross_pnl == pytest.approx(60.0, abs=1e-6)
    assert res_l.equity_identity_error < 1e-9

    data_s = _simple_symbol(short_at=(0,), lows={2: 99.20})
    res_s = PortfolioEngine(cfg).run({"BTCUSDT": data_s})
    assert len(res_s.trades) == 1
    t_s = res_s.trades[0]
    assert t_s.reason == "TP"
    assert t_s.gross_pnl == pytest.approx(60.0, abs=1e-6)
    assert res_s.equity_identity_error < 1e-9


def test_pessimistic_intrabar_stop_before_tp():
    data = _simple_symbol(long_at=(0,), highs={2: 102.0}, lows={2: 97.0})
    cfg = PortfolioConfig(
        init_cash=10_000.0,
        trailing_atr_mult=1.0,
        per_symbol_cap=1.05,
        gross_cap=3.15,
        fixed_notional=10_000.0,
        take_profit_pct=0.006,
        fill=_zero_cost_fill(),
    )
    res = PortfolioEngine(cfg).run({"BTCUSDT": data})
    assert len(res.trades) == 1
    assert res.trades[0].reason == "STOP"
    assert res.trades[0].net_pnl < 0
    assert res.equity_identity_error < 1e-9


def test_tp_atr_mult_and_config_validation():
    data = _simple_symbol(long_at=(0,), highs={3: 113.0})
    cfg = PortfolioConfig(
        init_cash=10_000.0,
        risk_pct=0.01,
        trailing_atr_mult=2.0,
        tp_atr_mult=6.0,
        enable_trailing=False,
        fill=_zero_cost_fill(),
    )
    res = PortfolioEngine(cfg).run({"BTCUSDT": data})
    assert len(res.trades) == 1
    assert res.trades[0].reason == "TP"
    assert res.trades[0].gross_pnl == pytest.approx(300.0, abs=1e-6)
    assert res.equity_identity_error < 1e-9

    with pytest.raises(ValueError, match="birlikte"):
        PortfolioConfig(take_profit_pct=0.01, tp_atr_mult=3.0)


def test_normalize_pandas_freq_and_5m_validation():
    assert normalize_pandas_freq("5m") == "5min"
    assert normalize_pandas_freq("15m") == "15min"
    assert normalize_pandas_freq("1h") == "1h"
    assert normalize_pandas_freq("1d") == "1D"

    idx = pd.date_range("2024-01-01", periods=600, freq="5min", tz="UTC")
    raw = _synthetic_ohlcv(600)
    raw.index = idx
    validate_ohlcv_frame(raw, "BTCUSDT", freq="5m")

    for cls in (KamaStartStandardStrategy, KamaStartQualityStrategy):
        inst = cls()
        feat = inst.build_features(raw)
        validate_features(feat)
        assert_causal_features(inst, raw, feat, cuts=(200, 400))


def test_reverse_mode_close_and_flip():
    data = _simple_symbol(n=8, long_at=(0,), short_at=(3,))

    cfg_close = PortfolioConfig(
        init_cash=10_000.0,
        trailing_atr_mult=10.0,
        reverse_mode="close",
        fill=_zero_cost_fill(),
    )
    res_close = PortfolioEngine(cfg_close).run({"BTCUSDT": data})
    assert len(res_close.trades) == 1
    assert res_close.trades[0].direction == 1
    assert res_close.trades[0].reason == "SIGNAL_EXIT"
    assert res_close.trades[0].exit_time == data.frame.index[4]
    assert res_close.equity_identity_error < 1e-9

    cfg_flip = PortfolioConfig(
        init_cash=10_000.0,
        trailing_atr_mult=10.0,
        reverse_mode="flip",
        fill=_zero_cost_fill(),
    )
    res_flip = PortfolioEngine(cfg_flip).run({"BTCUSDT": data})
    assert len(res_flip.trades) == 2
    assert res_flip.trades[0].direction == 1
    assert res_flip.trades[0].reason == "SIGNAL_EXIT"
    assert res_flip.trades[0].exit_time == data.frame.index[4]
    assert res_flip.trades[1].direction == -1
    assert res_flip.trades[1].entry_time == data.frame.index[4]
    assert res_flip.trades[1].reason == "EOD"
    assert res_flip.equity_identity_error < 1e-9


def test_realistic_cost_profile_override(tmp_path):
    from tests._snapshot_fixture import build_synthetic_snapshot
    from src.data.snapshot import load_snapshot

    root, _ = build_synthetic_snapshot(tmp_path, n=120, snapshot_id="cost-test")
    snap = load_snapshot("cost-test", root=root)
    cfg_cons = config_from_snapshot(snap, cost_profile="conservative")
    cfg_real = config_from_snapshot(snap, cost_profile="realistic", reverse_mode="close")
    assert cfg_real.fill.impact_coef < cfg_cons.fill.impact_coef
    assert cfg_real.fill.half_spread_pct < cfg_cons.fill.half_spread_pct
    assert cfg_real.fill.max_participation == pytest.approx(0.10)
    assert cfg_real.reverse_mode == "close"


def test_initial_stop_atr_mult_decoupled_from_trailing():
    data = _simple_symbol(n=8, long_at=(0,), lows={2: 95.5})
    cfg = PortfolioConfig(
        init_cash=10_000.0,
        risk_pct=0.01,
        initial_stop_atr_mult=2.0,
        trailing_atr_mult=6.0,
        fill=_zero_cost_fill(),
    )
    res = PortfolioEngine(cfg).run({"BTCUSDT": data})
    assert len(res.trades) == 1
    assert res.trades[0].reason == "STOP"
    assert res.trades[0].net_pnl == pytest.approx(-100.0, abs=1e-6)
    assert res.equity_identity_error < 1e-9

    with pytest.raises(ValueError, match="initial_stop_atr_mult"):
        PortfolioConfig(initial_stop_atr_mult=0.0)


def test_use_strategy_exit_closes_with_strategy_exit_reason():
    data = _simple_symbol(n=8, long_at=(0,))
    data.frame["exit_long_sig"] = False
    data.frame["exit_short_sig"] = False
    data.frame.iloc[3, data.frame.columns.get_loc("exit_long_sig")] = True

    cfg = PortfolioConfig(
        init_cash=10_000.0,
        trailing_atr_mult=10.0,
        use_strategy_exit=True,
        fill=_zero_cost_fill(),
    )
    res = PortfolioEngine(cfg).run({"BTCUSDT": data})
    assert len(res.trades) == 1
    assert res.trades[0].reason == "STRATEGY_EXIT"
    assert res.trades[0].exit_time == data.frame.index[4]
    assert res.equity_identity_error < 1e-9


def test_max_participation_zero_disables_volume_cap():
    data = _simple_symbol(n=6, long_at=(0,))
    data.frame["volume"] = 0.0
    data.frame["adv_quote"] = 0.0
    cfg = PortfolioConfig(
        init_cash=10_000.0,
        trailing_atr_mult=10.0,
        fill=FillConfig(
            commission_pct=0.0001,
            half_spread_pct=0.00015,
            impact_coef=0.0,
            max_participation=0.0,
            min_notional=10.0,
            tick_size=0.01,
            step_size=0.001,
        ),
    )
    res = PortfolioEngine(cfg).run({"BTCUSDT": data})
    assert len(res.trades) == 1
    assert res.equity_identity_error < 1e-9


def _bar_by_bar_reference(df: pd.DataFrame, params) -> tuple[np.ndarray, np.ndarray]:
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    n = len(df)

    kama = calc_kama(c, params.kama_er_period, params.kama_fast, params.kama_slow)
    rsi = calc_wilder_rsi(c, params.rsi_period)
    prev_c = np.roll(c, 1)
    prev_c[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    tr[0] = h[0] - l[0]
    atr_s = pd.Series(tr, index=df.index).rolling(params.atr_period, min_periods=params.atr_period).mean()
    atr = atr_s.to_numpy(dtype=np.float64)
    atr_avg = atr_s.rolling(params.atr_avg_lookback, min_periods=1).mean().to_numpy(dtype=np.float64)

    long_sig = np.zeros(n, dtype=bool)
    short_sig = np.zeros(n, dtype=bool)
    last_dir = 0
    last_idx = -1
    buy_armed = True
    sell_armed = True
    below_cnt = 0
    above_cnt = 0

    for t in range(1, n):
        if not buy_armed and below_cnt >= params.start_rearm_opp_bars:
            buy_armed = True
        if not sell_armed and above_cnt >= params.start_rearm_opp_bars:
            sell_armed = True

        t_rsi = max(0, t - params.rsi_slope_bars)
        if np.isnan(atr[t]) or atr[t] <= 0.0 or np.isnan(rsi[t]) or (params.use_rsi_slope_filter and np.isnan(rsi[t_rsi])):
            if c[t] < kama[t]:
                below_cnt += 1
                above_cnt = 0
            elif c[t] > kama[t]:
                above_cnt += 1
                below_cnt = 0
            continue

        a = max(atr[t], 1e-8)
        atr_ok = (atr[t] >= atr_avg[t] * params.atr_min_k) if params.use_atr_filter else True
        dr = rsi[t] - rsi[t_rsi]
        rsi_sl_up = (dr >= params.min_rsi_slope_delta) if params.use_rsi_slope_filter else True
        rsi_sl_dn = (dr <= -params.min_rsi_slope_delta) if params.use_rsi_slope_filter else True

        dk = kama[t] - kama[max(0, t - params.kama_slope_bars)]
        kama_sl_up = (dk >= a * params.slope_atr_factor) if params.use_kama_slope_magnitude else True
        kama_sl_dn = (-dk >= a * params.slope_atr_factor) if params.use_kama_slope_magnitude else True

        kt_up = all(kama[m] > kama[m - 1] for m in range(max(1, t - params.start_kama_trend_bars + 1), t + 1)) if params.start_kama_trend_bars > 0 else True
        kt_dn = all(kama[m] < kama[m - 1] for m in range(max(1, t - params.start_kama_trend_bars + 1), t + 1)) if params.start_kama_trend_bars > 0 else True

        hh = float(np.max(h[max(0, t - params.start_breakout_bars):t]))
        ll = float(np.min(l[max(0, t - params.start_breakout_bars):t]))
        sb_cross = (
            (c[t - 1] <= kama[t - 1]) and (c[t] > kama[t]) and atr_ok
            and (rsi[t] >= params.rsi_buy_level) and rsi_sl_up and kt_up
            and ((c[t] - kama[t]) >= a * params.start_min_dist_atr) and kama_sl_up
            and ((c[t] > hh) if params.start_use_breakout_confirm else True)
        )
        ss_cross = (
            (c[t - 1] >= kama[t - 1]) and (c[t] < kama[t]) and atr_ok
            and (rsi[t] <= params.rsi_sell_level) and rsi_sl_dn and kt_dn
            and ((kama[t] - c[t]) >= a * params.start_min_dist_atr) and kama_sl_dn
            and ((c[t] < ll) if params.start_use_breakout_confirm else True)
        )

        sb_imp = False
        ss_imp = False
        if params.enable_impulse_start and atr_ok:
            near = False
            for m in range(max(0, t - params.start_near_lookback), t):
                if np.isnan(atr[m]):
                    continue
                tol = max(atr[m], 1e-8) * params.start_near_atr_frac
                if abs(c[m] - kama[m]) <= tol or abs(h[m] - kama[m]) <= tol or abs(l[m] - kama[m]) <= tol:
                    near = True
                    break
            if near:
                body = abs(c[t] - o[t])
                sb_imp = (
                    (c[t] > kama[t]) and (rsi[t] >= params.impulse_rsi_base) and rsi_sl_up
                    and (kama[t] > kama[t - 1]) and (c[t] > o[t]) and (body >= a * params.impulse_body_atr)
                    and ((c[t] - kama[t]) >= a * params.impulse_close_dist_atr)
                )
                ss_imp = (
                    (c[t] < kama[t]) and (rsi[t] <= params.impulse_rsi_base) and rsi_sl_dn
                    and (kama[t] < kama[t - 1]) and (c[t] < o[t]) and (body >= a * params.impulse_body_atr)
                    and ((kama[t] - c[t]) >= a * params.impulse_close_dist_atr)
                )

        sb = sb_cross or sb_imp
        ss = ss_cross or ss_imp
        if params.use_rsi_extreme_filter and params.extreme_affects_start:
            if rsi[t] >= params.rsi_overbought:
                sb = False
            if rsi[t] <= params.rsi_oversold:
                ss = False

        if last_idx >= 0:
            bs = t - last_idx
            if last_dir == 1:
                if bs < params.start_cooldown_bars:
                    sb = False
                if bs < params.start_opp_cooldown_bars:
                    ss = False
            elif last_dir == -1:
                if bs < params.start_cooldown_bars:
                    ss = False
                if bs < params.start_opp_cooldown_bars:
                    sb = False

        if params.start_one_per_direction:
            if not buy_armed:
                sb = False
            if not sell_armed:
                ss = False

        if sb:
            long_sig[t] = True
            last_dir = 1
            last_idx = t
            if params.start_one_per_direction:
                buy_armed = False
                sell_armed = True
        elif ss:
            short_sig[t] = True
            last_dir = -1
            last_idx = t
            if params.start_one_per_direction:
                sell_armed = False
                buy_armed = True

        if c[t] < kama[t]:
            below_cnt += 1
            above_cnt = 0
        elif c[t] > kama[t]:
            above_cnt += 1
            below_cnt = 0

    return long_sig, short_sig


@pytest.mark.parametrize("cls", [KamaStartStandardStrategy, KamaStartQualityStrategy])
def test_vectorized_matches_bar_by_bar_reference(cls):
    raw = _synthetic_ohlcv(800, seed=7)
    inst = cls()
    feat = inst.build_features(raw)
    ref_l, ref_s = _bar_by_bar_reference(raw, inst.params)
    assert ref_l.any() and ref_s.any()
    assert np.array_equal(feat["long_sig"].to_numpy(dtype=bool), ref_l)
    assert np.array_equal(feat["short_sig"].to_numpy(dtype=bool), ref_s)
