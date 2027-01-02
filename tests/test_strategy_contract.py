from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from src.strategies.base import (
    REQUIRED_FEATURES,
    assert_causal_features,
    validate_features,
    validate_param_spec,
)
from tests._strategies import EmaCrossStrategy


def _raw_frame(n: int = 300) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    close = 100.0 + np.sin(np.arange(n) / 7.0) * 2.0
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.003,
            "low": close * 0.997,
            "close": close,
            "volume": np.full(n, 500.0),
        },
        index=idx,
    )


def _features() -> pd.DataFrame:
    return EmaCrossStrategy().build_features(_raw_frame())


def test_required_features_are_exact():
    assert REQUIRED_FEATURES == ("atr", "long_sig", "short_sig", "adv_quote")


def test_fixture_output_passes_contract():
    frame = _features()
    validate_features(frame)
    assert all(c in frame.columns for c in REQUIRED_FEATURES)


def test_fixture_param_spec_is_valid():
    validate_param_spec(EmaCrossStrategy)


def test_missing_feature_column_rejected():
    frame = _features().drop(columns=["atr"])
    with pytest.raises(ValueError, match="atr"):
        validate_features(frame)


def test_nan_signal_rejected():
    frame = _features()
    frame["long_sig"] = frame["long_sig"].astype(object)
    frame.iloc[5, frame.columns.get_loc("long_sig")] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_features(frame)


def test_non_bool_signal_rejected():
    frame = _features()
    frame["short_sig"] = frame["short_sig"].astype(int)
    with pytest.raises(ValueError, match="bool"):
        validate_features(frame)


def test_infinite_atr_on_signal_bar_rejected():
    frame = _features()
    signal_rows = np.flatnonzero(frame["long_sig"].to_numpy())
    assert signal_rows.size > 0, "fixture en az bir long sinyal uretmeli"
    frame.iloc[signal_rows[0], frame.columns.get_loc("atr")] = np.inf
    with pytest.raises(ValueError, match="atr"):
        validate_features(frame)


def test_negative_atr_on_signal_bar_rejected():
    frame = _features()
    signal_rows = np.flatnonzero(frame["short_sig"].to_numpy())
    assert signal_rows.size > 0, "fixture en az bir short sinyal uretmeli"
    frame.iloc[signal_rows[0], frame.columns.get_loc("atr")] = -1.0
    with pytest.raises(ValueError, match="atr"):
        validate_features(frame)


def test_non_datetime_index_rejected():
    frame = _features().reset_index(drop=True)
    with pytest.raises(ValueError, match="DatetimeIndex"):
        validate_features(frame)


def test_non_increasing_index_rejected():
    frame = _features().iloc[::-1]
    with pytest.raises(ValueError, match="sorted"):
        validate_features(frame)


def test_duplicate_index_rejected():
    frame = _features()
    frame.index = pd.DatetimeIndex([frame.index[0]] * len(frame))
    with pytest.raises(ValueError, match="unique"):
        validate_features(frame)


def test_param_overlap_rejected():
    @dataclass(frozen=True)
    class Params:
        a: int = 1
        b: int = 2

    class Broken:
        name = "broken_overlap"
        params_cls = Params
        frozen = ("a", "b")
        tunable = ("b",)

    with pytest.raises(ValueError, match="frozen"):
        validate_param_spec(Broken)


def test_mutable_params_rejected():
    @dataclass
    class MutableParams:
        a: int = 1

    class MutableStrategy:
        name = "mutable_params"
        params_cls = MutableParams
        frozen = ("a",)
        tunable = ()

    with pytest.raises(ValueError, match="frozen"):
        validate_param_spec(MutableStrategy)


def test_param_partition_incomplete_rejected():
    @dataclass(frozen=True)
    class Params:
        a: int = 1
        b: int = 2

    class Broken:
        name = "broken_partition"
        params_cls = Params
        frozen = ("a",)
        tunable = ()

    with pytest.raises(ValueError, match="b"):
        validate_param_spec(Broken)


def test_fixture_signals_are_causal_under_truncation():
    raw = _raw_frame(400)
    strategy = EmaCrossStrategy()
    full = strategy.build_features(raw)
    for cut in (150, 250, 350):
        part = strategy.build_features(raw.iloc[:cut])
        assert np.array_equal(
            full["long_sig"].to_numpy()[:cut], part["long_sig"].to_numpy()
        )
        assert np.array_equal(
            full["short_sig"].to_numpy()[:cut], part["short_sig"].to_numpy()
        )
        assert np.allclose(
            full["atr"].to_numpy()[:cut], part["atr"].to_numpy(), equal_nan=True
        )
        assert np.allclose(
            full["adv_quote"].to_numpy()[:cut],
            part["adv_quote"].to_numpy(),
            equal_nan=True,
        )


def test_fixture_source_has_no_lookahead_tokens():
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "src" / "strategies" / "ema_cross.py").read_text(encoding="utf-8")
    for token in ("shift(-", "center=True", "bfill"):
        assert token not in source, f"look-ahead token found: {token}"


def test_assert_causal_features_rejects_future_shift():
    class LeakyShift(EmaCrossStrategy):
        name = "leaky_shift_test"

        def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
            out = super().build_features(df)
            out["long_sig"] = (out["close"].shift(-1) > out["close"]).fillna(False).astype(bool)
            return out

    idx = pd.date_range("2024-01-01", periods=200, freq="1h", tz="UTC")
    close = np.linspace(100.0, 200.0, 200)
    raw = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.002,
            "low": close * 0.998,
            "close": close,
            "volume": np.full(200, 500.0),
        },
        index=idx,
    )
    with pytest.raises(ValueError, match="look-ahead"):
        assert_causal_features(LeakyShift(), raw)


def test_assert_causal_features_rejects_full_sample_mean():
    class LeakyMean(EmaCrossStrategy):
        name = "leaky_mean_test"

        def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
            out = super().build_features(df)
            global_mean = out["close"].mean()
            out["long_sig"] = ((out["close"] > global_mean) & out["atr"].notna()).astype(bool)
            return out

    idx = pd.date_range("2024-01-01", periods=200, freq="1h", tz="UTC")
    close = np.linspace(100.0, 200.0, 200)
    raw = pd.DataFrame(
        {
            "open": close,
            "high": close * 1.002,
            "low": close * 0.998,
            "close": close,
            "volume": np.full(200, 500.0),
        },
        index=idx,
    )
    with pytest.raises(ValueError, match="look-ahead"):
        assert_causal_features(LeakyMean(), raw)
