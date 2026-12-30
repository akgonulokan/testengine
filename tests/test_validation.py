from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.validation import (
    DataValidationError,
    assert_finite,
    assert_ohlc_consistency,
    assert_positive,
    assert_series,
    validate_ohlcv_frame,
)


def _frame(n: int = 4) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        {
            "open": np.full(n, 100.0),
            "high": np.full(n, 101.0),
            "low": np.full(n, 99.0),
            "close": np.full(n, 100.0),
            "volume": np.full(n, 10.0),
        },
        index=idx,
    )


def test_assert_finite_accepts_clean_series():
    assert_finite(pd.Series([1.0, 2.0, 3.0]), "close")


def test_assert_finite_rejects_nan():
    with pytest.raises(DataValidationError, match="NaN"):
        assert_finite(pd.Series([1.0, np.nan, 3.0]), "close")


def test_assert_finite_rejects_inf():
    with pytest.raises(DataValidationError, match="infinite"):
        assert_finite(pd.Series([1.0, np.inf]), "close")


def test_assert_positive_rejects_zero():
    with pytest.raises(DataValidationError, match="positive"):
        assert_positive(pd.Series([1.0, 0.0]), "price")


def test_assert_series_rejects_unsorted_index():
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2024-01-02", "2024-01-01"]))
    with pytest.raises(DataValidationError, match="chronologically sorted"):
        assert_series(s, "close")


def test_assert_series_rejects_duplicate_index():
    idx = pd.to_datetime(["2024-01-01", "2024-01-01"])
    s = pd.Series([1.0, 2.0], index=idx)
    with pytest.raises(DataValidationError, match="unique"):
        assert_series(s, "close")


def test_ohlc_consistency_accepts_valid_frame():
    assert_ohlc_consistency(_frame())


def test_ohlc_consistency_rejects_high_below_close():
    df = _frame()
    df.loc[df.index[1], "high"] = 99.0
    with pytest.raises(DataValidationError, match="high"):
        assert_ohlc_consistency(df)


def test_ohlc_consistency_rejects_low_above_open():
    df = _frame()
    df.loc[df.index[2], "low"] = 100.5
    with pytest.raises(DataValidationError, match="low"):
        assert_ohlc_consistency(df)


def test_validate_ohlcv_frame_accepts_clean_frame():
    validate_ohlcv_frame(_frame(), "BTCUSDT")


def test_validate_ohlcv_frame_rejects_gap():
    df = _frame()
    df = df.drop(df.index[2])
    with pytest.raises(DataValidationError, match="gap"):
        validate_ohlcv_frame(df, "BTCUSDT")


def test_validate_ohlcv_frame_rejects_empty():
    with pytest.raises(DataValidationError, match="empty"):
        validate_ohlcv_frame(_frame().iloc[:0], "BTCUSDT")


def test_validate_ohlcv_frame_rejects_nan_volume():
    df = _frame()
    df.iloc[1, df.columns.get_loc("volume")] = np.nan
    with pytest.raises(DataValidationError, match="NaN"):
        validate_ohlcv_frame(df, "BTCUSDT")


def test_validate_ohlcv_frame_rejects_negative_volume():
    df = _frame()
    df.iloc[1, df.columns.get_loc("volume")] = -1.0
    with pytest.raises(DataValidationError, match="negative"):
        validate_ohlcv_frame(df, "BTCUSDT")
