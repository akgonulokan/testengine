from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.manifest import build_manifest, write_manifest

SYMBOLS = ("BTCUSDT", "ETHUSDT", "BNBUSDT")


def _frame(n: int, drift: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="1h", tz="UTC")
    rets = rng.normal(drift, 0.003, n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[100.0], close[:-1]])
    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) * 1.001,
            "low": np.minimum(open_, close) * 0.999,
            "close": close,
            "volume": rng.uniform(500, 1500, n),
        },
        index=idx,
    )


def build_synthetic_snapshot(tmp_path, n: int = 600, snapshot_id: str = "test-01"):
    root = tmp_path / "snapshots" / snapshot_id
    (root / "ohlcv").mkdir(parents=True)
    (root / "funding").mkdir(parents=True)

    frames = {}
    for i, symbol in enumerate(SYMBOLS):
        df = _frame(n, drift=0.0002 * (i - 1), seed=10 + i)
        df.to_parquet(root / "ohlcv" / f"{symbol}_1h.parquet")
        frames[symbol] = df

        stamps = df.index[::8]
        funding = pd.DataFrame(
            {"funding_rate": np.full(len(stamps), 0.0001)}, index=stamps
        )
        funding.to_parquet(root / "funding" / f"{symbol}.parquet")

    meta = {
        s: {"tick_size": 0.01, "step_size": 0.0001, "min_notional": 5.0, "mmr": 0.005}
        for s in SYMBOLS
    }
    manifest = build_manifest(
        root=root,
        snapshot_id=snapshot_id,
        symbols=list(SYMBOLS),
        timeframe="1h",
        start=str(frames["BTCUSDT"].index[0]),
        end=str(frames["BTCUSDT"].index[-1]),
        symbol_meta=meta,
    )
    write_manifest(root / "manifest.json", manifest)
    return root.parent, frames
