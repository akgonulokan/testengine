from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pytest

from src.config import TRAILING_ATR_MULT, Period
from src.data.snapshot import load_snapshot
from src.engine.portfolio import PortfolioConfig
from src.pipeline import (
    config_from_snapshot,
    load_symbol_data,
    run_portfolio_backtest,
)
from src.strategies.base import validate_features
from src.validation import DataValidationError

from tests._snapshot_fixture import build_synthetic_snapshot
from tests._strategies import EmaCrossParams, EmaCrossStrategy

TEST_PERIOD = Period("TEST", "2023-01-01", "2023-01-26")


@pytest.fixture()
def snapshot(tmp_path):
    root, frames = build_synthetic_snapshot(tmp_path)
    return load_snapshot("test-01", root=root), frames


def test_load_symbol_data_aligns_all_symbols(snapshot):
    snap, frames = snapshot
    data = load_symbol_data(snap, EmaCrossStrategy, EmaCrossParams())
    assert sorted(data) == sorted(frames)
    for symbol in frames:
        assert data[symbol].frame.index.equals(frames[symbol].index)
        assert "long_sig" in data[symbol].frame.columns
        assert data[symbol].funding is not None
        validate_features(data[symbol].frame)


def test_run_portfolio_backtest_returns_metrics(snapshot):
    snap, _ = snapshot
    result = run_portfolio_backtest(
        snap, EmaCrossStrategy, EmaCrossParams(), TEST_PERIOD, trailing_atr_mult=3.0
    )
    assert result.equity_identity_error < 1e-9
    assert "sharpe_daily" in result.metrics
    assert result.metrics["n"] >= 0


def test_run_is_deterministic(snapshot):
    snap, _ = snapshot
    a = run_portfolio_backtest(
        snap, EmaCrossStrategy, EmaCrossParams(), TEST_PERIOD, trailing_atr_mult=3.0
    )
    b = run_portfolio_backtest(
        snap, EmaCrossStrategy, EmaCrossParams(), TEST_PERIOD, trailing_atr_mult=3.0
    )
    assert a.equity.equals(b.equity)
    assert float((a.equity - b.equity).abs().max()) == 0.0
    assert [t.as_dict() for t in a.trades] == [t.as_dict() for t in b.trades]


def test_period_slicing_restricts_equity(snapshot):
    snap, _ = snapshot
    full = run_portfolio_backtest(
        snap, EmaCrossStrategy, EmaCrossParams(), TEST_PERIOD, trailing_atr_mult=3.0
    )
    part = run_portfolio_backtest(
        snap,
        EmaCrossStrategy,
        EmaCrossParams(),
        Period("PART", "2023-01-05", "2023-01-10"),
        trailing_atr_mult=3.0,
    )
    assert part.equity.index[0] >= full.equity.index[0]
    assert part.equity.index[-1] < part.equity.index[0] + pd.Timedelta(days=6)


def test_config_from_snapshot_uses_manifest_and_defaults(snapshot):
    snap, frames = snapshot
    cfg_default = config_from_snapshot(snap)
    assert isinstance(cfg_default, PortfolioConfig)
    assert sorted(cfg_default.mmr_map) == sorted(frames)
    assert cfg_default.symbol_meta["BTCUSDT"]["tick_size"] == 0.01
    assert cfg_default.trailing_atr_mult == TRAILING_ATR_MULT

    cfg_override = config_from_snapshot(snap, trailing_atr_mult=2.5)
    assert cfg_override.trailing_atr_mult == 2.5


def test_params_must_match_strategy_params_cls(snapshot):
    snap, _ = snapshot

    @dataclass(frozen=True)
    class OtherParams:
        x: int = 1

    with pytest.raises(ValueError, match="params_cls"):
        load_symbol_data(snap, EmaCrossStrategy, OtherParams())


def test_strategy_instance_is_rejected(snapshot):
    snap, _ = snapshot
    with pytest.raises(TypeError, match="sınıf"):
        run_portfolio_backtest(
            snap, EmaCrossStrategy(), EmaCrossParams(), TEST_PERIOD
        )


def test_mutating_ohlcv_in_build_features_is_rejected(snapshot):
    snap, _ = snapshot

    class MutatingStrategy(EmaCrossStrategy):
        name = "mutating_test"

        def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
            out = super().build_features(df)
            out["close"] = out["close"] * 1.01
            return out

    with pytest.raises(DataValidationError, match="OHLCV"):
        load_symbol_data(snap, MutatingStrategy, EmaCrossParams())


def test_leaky_strategy_is_rejected_in_load_symbol_data(snapshot):
    snap, _ = snapshot

    class LeakyStrategy(EmaCrossStrategy):
        name = "leaky_pipeline_test"

        def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
            out = super().build_features(df)
            out["long_sig"] = (
                (out["close"].shift(-1) > out["close"]).fillna(False)
                & out["atr"].notna()
            ).astype(bool)
            return out

    with pytest.raises(DataValidationError, match="look-ahead"):
        load_symbol_data(snap, LeakyStrategy, EmaCrossParams())


def test_unknown_symbol_raises_data_validation_error(snapshot):
    snap, _ = snapshot
    with pytest.raises(DataValidationError, match="SOLUSDT"):
        load_symbol_data(snap, EmaCrossStrategy, EmaCrossParams(), symbols=["SOLUSDT"])
