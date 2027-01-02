from __future__ import annotations

from dataclasses import fields, is_dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

REQUIRED_FEATURES = ("atr", "long_sig", "short_sig", "adv_quote")
SIGNAL_FEATURES = ("long_sig", "short_sig")


@runtime_checkable
class Strategy(Protocol):

    name: str
    params_cls: type
    frozen: tuple[str, ...]
    tunable: tuple[str, ...]

    def build_features(self, df: pd.DataFrame) -> pd.DataFrame: ...


def validate_features(frame: pd.DataFrame) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("validate_features: expected a DataFrame.")

    missing = [c for c in REQUIRED_FEATURES if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    index = frame.index
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("Feature index must be a DatetimeIndex.")
    if not index.is_unique:
        raise ValueError("Feature index must be unique.")
    if not index.is_monotonic_increasing:
        raise ValueError("Feature index must be strictly sorted.")

    for column in SIGNAL_FEATURES:
        series = frame[column]
        if series.isna().any():
            raise ValueError(f"{column} contains NaN; signal bars must be boolean.")
        if series.dtype != bool:
            raise ValueError(f"{column} must have bool dtype, got: {series.dtype}.")

    signal_rows = (
        frame["long_sig"].to_numpy(dtype=bool)
        | frame["short_sig"].to_numpy(dtype=bool)
    )
    if not signal_rows.any():
        return

    atr_values = frame["atr"].to_numpy(dtype="float64", na_value=np.nan)
    signal_atr = atr_values[signal_rows]
    if not np.isfinite(signal_atr).all():
        raise ValueError("atr must be finite on signal bars (no NaN/inf).")
    if (signal_atr <= 0).any():
        raise ValueError("atr must be positive on signal bars.")


def assert_causal_features(
    instance,
    raw_frame: pd.DataFrame,
    full_features: pd.DataFrame | None = None,
    cuts: tuple[int, ...] | None = None,
) -> None:
    n = len(raw_frame)
    if n < 4:
        return

    full = full_features if full_features is not None else instance.build_features(raw_frame)
    if cuts is None:
        cut_points = tuple(sorted({n // 4, n // 2, (3 * n) // 4} - {0, n}))
    else:
        cut_points = tuple(c for c in cuts if 0 < c < n)

    sig_cols = list(SIGNAL_FEATURES)
    for opt_col in ("exit_long_sig", "exit_short_sig"):
        if opt_col in full.columns:
            sig_cols.append(opt_col)

    # Compare prefix slices against the full run to catch lookahead leakage in features/signals.
    for cut in cut_points:
        part = instance.build_features(raw_frame.iloc[:cut])
        for col in sig_cols:
            if not np.array_equal(
                full[col].to_numpy(dtype=bool)[:cut],
                part[col].to_numpy(dtype=bool),
            ):
                raise ValueError(
                    f"Causality (look-ahead) violation (cut={cut}/{n}): "
                    f"'{col}' depends on future bars."
                )
        for col in ("atr", "adv_quote"):
            full_arr = full[col].to_numpy(dtype=np.float64, na_value=np.nan)[:cut]
            part_arr = part[col].to_numpy(dtype=np.float64, na_value=np.nan)
            if not np.allclose(full_arr, part_arr, rtol=1e-12, atol=1e-12, equal_nan=True):
                raise ValueError(
                    f"Causality (look-ahead) violation (cut={cut}/{n}): "
                    f"'{col}' depends on future bars."
                )


def validate_param_spec(cls: type) -> None:
    params_cls = getattr(cls, "params_cls", None)
    if params_cls is None or not is_dataclass(params_cls):
        raise ValueError("params_cls must be a frozen dataclass.")
    if not getattr(params_cls.__dataclass_params__, "frozen", False):
        raise ValueError(
            "params_cls must be a frozen dataclass; mutable params are disallowed."
        )

    names = {f.name for f in fields(params_cls)}
    frozen = tuple(getattr(cls, "frozen", ()))
    tunable = tuple(getattr(cls, "tunable", ()))

    overlap = sorted(set(frozen) & set(tunable))
    if overlap:
        raise ValueError(
            f"frozen and tunable overlap: {overlap}. Fields cannot appear in both."
        )

    declared = set(frozen) | set(tunable)
    missing = sorted(names - declared)
    unknown = sorted(declared - names)
    if missing or unknown:
        raise ValueError(
            f"Parameter spec mismatch: missing={missing}, unknown={unknown}."
        )
