from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import INIT_CASH
from src.engine.fills import FillConfig
from src.engine.portfolio import PortfolioConfig, PortfolioEngine, SymbolData
from tests._strategies import EmaCrossStrategy


def _random_walk(n: int = 240, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="1h", tz="UTC")
    rets = rng.normal(0.0002, 0.004, n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(open_, close) * 1.002
    low = np.minimum(open_, close) * 0.998
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.full(n, 5000.0),
        },
        index=idx,
    )


def _config(**kw) -> PortfolioConfig:
    base = dict(
        init_cash=INIT_CASH,
        risk_pct=0.01,
        trailing_atr_mult=1.0,
        max_concurrent=3,
        max_same_direction=2,
        gross_cap=50.0,
        per_symbol_cap=50.0,
        daily_max_loss_pct=1.0,
        fill=FillConfig(
            commission_pct=0.0,
            half_spread_pct=0.0,
            impact_coef=0.0,
            max_participation=1.0,
            min_notional=1.0,
            tick_size=0.01,
            step_size=0.000001,
        ),
    )
    base.update(kw)
    return PortfolioConfig(**base)


def _frame_with_signals(df: pd.DataFrame) -> pd.DataFrame:
    return EmaCrossStrategy().build_features(df)


@pytest.mark.parametrize("cut", [120, 180, 220])
def test_prefix_invariance(cut):
    df = _frame_with_signals(_random_walk())
    full = PortfolioEngine(_config()).run({"BTCUSDT": SymbolData("BTCUSDT", df)})
    part = PortfolioEngine(_config()).run({"BTCUSDT": SymbolData("BTCUSDT", df.iloc[:cut])})

    cutoff = df.index[cut - 1]
    full_past = [t for t in full.trades if t.exit_time < cutoff and t.reason != "EOD"]
    part_past = [t for t in part.trades if t.exit_time < cutoff and t.reason != "EOD"]

    assert len(full_past) == len(part_past)
    for a, b in zip(full_past, part_past):
        assert a.entry_time == b.entry_time
        assert a.exit_time == b.exit_time
        assert a.direction == b.direction
        assert a.net_pnl == pytest.approx(b.net_pnl, abs=1e-9)


def test_indicators_are_prefix_stable():
    df = _random_walk(300)
    strategy = EmaCrossStrategy()
    full = strategy.build_features(df)
    part = strategy.build_features(df.iloc[:200])
    assert np.array_equal(full["long_sig"].to_numpy()[:200], part["long_sig"].to_numpy())
    assert np.array_equal(full["short_sig"].to_numpy()[:200], part["short_sig"].to_numpy())


def test_every_entry_uses_previous_bar_signal():
    df = _frame_with_signals(_random_walk(1200))
    result = PortfolioEngine(_config()).run({"BTCUSDT": SymbolData("BTCUSDT", df)})
    assert result.trades

    position_of = {ts: i for i, ts in enumerate(df.index)}
    for trade in result.trades:
        i = position_of[trade.entry_time]
        assert i >= 1, "Entry cannot occur on the first bar (no prior signal)."
        if trade.direction == 1:
            assert bool(df["long_sig"].iloc[i - 1]) is True
        else:
            assert bool(df["short_sig"].iloc[i - 1]) is True


def test_signal_bar_does_not_enter_same_bar():
    df = _drift_path(20, 0.002, 1)
    df.iloc[5, df.columns.get_loc("long_sig")] = True
    result = PortfolioEngine(_config(risk_pct=1.0, trailing_atr_mult=100.0)).run(
        {"BTCUSDT": SymbolData("BTCUSDT", df)}
    )
    assert len(result.trades) == 1
    assert result.trades[0].entry_time == df.index[6]


def test_signal_on_last_bar_produces_no_trade():
    df = _drift_path(20, 0.002, 1)
    df.iloc[-1, df.columns.get_loc("long_sig")] = True
    result = PortfolioEngine(_config(risk_pct=1.0, trailing_atr_mult=100.0)).run(
        {"BTCUSDT": SymbolData("BTCUSDT", df)}
    )
    assert result.trades == []


def _drift_path(n: int, drift: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    noise = rng.normal(0.0, 0.0005, n)
    close = 100.0 * np.exp(np.cumsum(np.full(n, drift) + noise))
    open_ = np.concatenate([[100.0], close[:-1]])
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * 1.001,
            "low": np.minimum(open_, close) * 0.999,
            "close": close,
            "volume": np.full(n, 1e6),
            "atr": np.full(n, 1.0),
            "adv_quote": np.full(n, 1e12),
            "long_sig": np.zeros(n, dtype=bool),
            "short_sig": np.zeros(n, dtype=bool),
        },
        index=idx,
    )


def _single_trade_return(direction: int, drift: float, seed: int) -> float:
    df = _drift_path(24, drift, seed)
    if direction == 1:
        df.iloc[0, df.columns.get_loc("long_sig")] = True
    else:
        df.iloc[0, df.columns.get_loc("short_sig")] = True
    cfg = _config(risk_pct=1.0, trailing_atr_mult=100.0)
    result = PortfolioEngine(cfg).run({"BTCUSDT": SymbolData("BTCUSDT", df)})
    return float(result.metrics["return_pct"])


def test_positive_control_leaky_signal_beats_uninformed():
    leaks = []
    honest = []
    for seed in range(40):
        drift = 0.002 if seed % 2 == 0 else -0.002
        leaks.append(_single_trade_return(1 if drift > 0 else -1, drift, seed))
        honest.append(_single_trade_return(1, drift, seed))

    leak_total = sum(leaks)
    honest_total = sum(honest)
    assert leak_total > 50.0, f"Leaky signal did not produce expected return: {leak_total:.2f}"
    assert abs(honest_total) < 0.25 * leak_total, (
        f"Uninformed signal matched leaky return: {honest_total:.2f} vs {leak_total:.2f}"
    )


def test_random_signals_do_not_produce_edge():
    df = _random_walk(400, seed=11)
    base = EmaCrossStrategy().build_features(df)[
        ["open", "high", "low", "close", "volume", "atr", "adv_quote"]
    ]

    atr_ready = base["atr"].notna().to_numpy()
    rng = np.random.default_rng(123)
    returns = []
    for _ in range(15):
        frame = base.copy()
        frame["long_sig"] = (rng.random(len(frame)) < 0.02) & atr_ready
        frame["short_sig"] = (rng.random(len(frame)) < 0.02) & atr_ready
        result = PortfolioEngine(_config()).run({"BTCUSDT": SymbolData("BTCUSDT", frame)})
        returns.append(float(result.metrics["return_pct"]))

    mean = float(np.mean(returns))
    stderr = float(np.std(returns, ddof=1)) / np.sqrt(len(returns))
    assert abs(mean) < 3.0 * max(stderr, 0.5), (
        f"Random signals produced systematic return: mean={mean:.2f}, se={stderr:.2f}"
    )
