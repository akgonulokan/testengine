from __future__ import annotations

import numpy as np
import pandas as pd

OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")


class DataValidationError(ValueError):
    pass


def assert_series(series: pd.Series, name: str) -> pd.Series:
    if not isinstance(series, pd.Series):
        raise DataValidationError(f"{name} must be a pandas Series.")
    if not series.index.is_unique:
        raise DataValidationError(f"{name} index values must be unique.")
    if not series.index.is_monotonic_increasing:
        raise DataValidationError(f"{name} must be strictly chronologically sorted.")
    return series


def assert_finite(series: pd.Series, name: str) -> pd.Series:
    assert_series(series, name)
    values = series.to_numpy(dtype=np.float64, na_value=np.nan)
    if np.isnan(values).any():
        raise DataValidationError(
            f"{name} contains NaN ({int(np.isnan(values).sum())} bars). "
            "Implicit filling is disallowed; clean data at the source."
        )
    if np.isinf(values).any():
        raise DataValidationError(f"{name} contains infinite values.")
    return series


def assert_positive(series: pd.Series, name: str) -> pd.Series:
    assert_finite(series, name)
    values = series.to_numpy(dtype=np.float64)
    if (values <= 0).any():
        raise DataValidationError(f"{name} must contain only positive values.")
    return series


def assert_non_negative(series: pd.Series, name: str) -> pd.Series:
    assert_finite(series, name)
    values = series.to_numpy(dtype=np.float64)
    if (values < 0).any():
        raise DataValidationError(f"{name} cannot contain negative values.")
    return series


def assert_ohlc_consistency(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in OHLCV_COLUMNS[:4] if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing OHLC columns: {missing}")

    for column in OHLCV_COLUMNS[:4]:
        assert_positive(df[column], column)

    high, low = df["high"], df["low"]
    top = df[["open", "close"]].max(axis=1)
    bottom = df[["open", "close"]].min(axis=1)

    bad_high = high < top
    if bad_high.any():
        first = df.index[bad_high][0]
        raise DataValidationError(
            f"OHLC inconsistency: high < max(open, close) ({first})."
        )

    bad_low = low > bottom
    if bad_low.any():
        first = df.index[bad_low][0]
        raise DataValidationError(
            f"OHLC inconsistency: low > min(open, close) ({first})."
        )

    return df


def normalize_pandas_freq(freq: str) -> str:
    if len(freq) >= 2 and freq[:-1].isdigit():
        unit = freq[-1]
        num = freq[:-1]
        if unit == "m":
            return f"{num}min"
        if unit == "d":
            return f"{num}D"
        if unit == "w":
            return f"{num}W"
    return freq


def assert_contiguous(index: pd.DatetimeIndex, freq: str = "1h") -> pd.DatetimeIndex:
    if len(index) < 2:
        return index
    expected = pd.date_range(index[0], index[-1], freq=normalize_pandas_freq(freq))
    if len(expected) != len(index):
        missing = expected.difference(index)
        first = missing[0] if len(missing) else "?"
        raise DataValidationError(
            f"Data gap detected: {len(missing)} missing bars (first: {first})."
        )
    if not index.equals(expected):
        raise DataValidationError("Index is not aligned to the expected frequency.")
    return index


def validate_ohlcv_frame(
    df: pd.DataFrame,
    symbol: str,
    freq: str = "1h",
    require_contiguous: bool = True,
) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise DataValidationError(f"{symbol}: expected a DataFrame.")
    if df.empty:
        raise DataValidationError(f"{symbol}: data is empty.")

    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"{symbol}: missing columns {missing}.")

    if not isinstance(df.index, pd.DatetimeIndex):
        raise DataValidationError(f"{symbol}: index must be a DatetimeIndex.")
    if df.index.tz is None:
        raise DataValidationError(f"{symbol}: index must be UTC tz-aware.")

    assert_series(df["close"], f"{symbol}.close")
    assert_ohlc_consistency(df)
    assert_non_negative(df["volume"], f"{symbol}.volume")

    if require_contiguous:
        assert_contiguous(df.index, freq=freq)

    return df
