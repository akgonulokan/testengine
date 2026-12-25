from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.data.manifest import (
    ManifestError,
    build_manifest,
    code_hash,
    read_manifest,
    sha256_file,
    write_manifest,
)
from src.data.snapshot import SnapshotError, load_snapshot

SYMBOLS = ("BTCUSDT", "ETHUSDT")

DEFAULT_META = {
    symbol: {
        "tick_size": 0.1,
        "step_size": 0.001,
        "min_notional": 5.0,
        "mmr": 0.004,
    }
    for symbol in SYMBOLS
}


def _ohlcv(n: int = 48, price: float = 100.0) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        {
            "open": np.full(n, price),
            "high": np.full(n, price * 1.01),
            "low": np.full(n, price * 0.99),
            "close": np.full(n, price),
            "volume": np.full(n, 1000.0),
        },
        index=idx,
    )


def _funding(idx: pd.DatetimeIndex, rows: int = 6) -> pd.DataFrame:
    stamps = idx[::8][:rows]
    return pd.DataFrame({"funding_rate": np.full(len(stamps), 0.0001)}, index=stamps)


def _build(tmp_path, symbols=SYMBOLS, n=48, drop_bar=False, skip_funding=()):
    root = tmp_path / "snapshots" / "test-01"
    (root / "ohlcv").mkdir(parents=True)
    (root / "funding").mkdir(parents=True)

    frames = {}
    for symbol in symbols:
        df = _ohlcv(n)
        if drop_bar:
            df = df.drop(df.index[10])
        df.to_parquet(root / "ohlcv" / f"{symbol}_1h.parquet")
        frames[symbol] = df
        if symbol not in skip_funding:
            _funding(df.index).to_parquet(root / "funding" / f"{symbol}.parquet")

    meta = {
        symbol: {
            "tick_size": 0.1,
            "step_size": 0.001,
            "min_notional": 5.0,
            "mmr": 0.004,
        }
        for symbol in symbols
    }
    manifest = build_manifest(
        root=root,
        snapshot_id="test-01",
        symbols=list(symbols),
        timeframe="1h",
        start="2024-01-01",
        end="2024-01-03",
        symbol_meta=meta,
    )
    write_manifest(root / "manifest.json", manifest)
    return root, manifest, frames


def test_build_manifest_records_rows_and_hashes(tmp_path):
    root, manifest, frames = _build(tmp_path)
    for symbol in SYMBOLS:
        entry = manifest["symbols"][symbol]
        assert entry["rows"] == len(frames[symbol])
        assert entry["sha256"] == sha256_file(root / "ohlcv" / f"{symbol}_1h.parquet")
        assert entry["funding_rows"] == 6


def test_manifest_roundtrip(tmp_path):
    root, manifest, _ = _build(tmp_path)
    again = read_manifest(root / "manifest.json")
    assert again == manifest


def test_load_snapshot_returns_frames(tmp_path):
    root, _, frames = _build(tmp_path)
    snap = load_snapshot("test-01", root=root.parent)
    df = snap.ohlcv("BTCUSDT")
    pd.testing.assert_frame_equal(df, frames["BTCUSDT"], check_freq=False)
    assert len(snap.funding("BTCUSDT")) == 6


def test_load_snapshot_rejects_hash_mismatch(tmp_path):
    root, _, frames = _build(tmp_path)
    df = frames["BTCUSDT"].copy()
    df.iloc[3, df.columns.get_loc("close")] = 999.0
    df.to_parquet(root / "ohlcv" / "BTCUSDT_1h.parquet")
    with pytest.raises(SnapshotError, match="sha256"):
        load_snapshot("test-01", root=root.parent)


def test_load_snapshot_rejects_missing_sha256(tmp_path):
    root, manifest, _ = _build(tmp_path)
    manifest["symbols"]["BTCUSDT"]["sha256"] = None
    write_manifest(root / "manifest.json", manifest)
    with pytest.raises(SnapshotError, match="sha256"):
        load_snapshot("test-01", root=root.parent)


def test_load_snapshot_rejects_missing_tick_size(tmp_path):
    root, manifest, _ = _build(tmp_path)
    del manifest["symbols"]["BTCUSDT"]["tick_size"]
    write_manifest(root / "manifest.json", manifest)
    with pytest.raises(SnapshotError, match="tick_size"):
        load_snapshot("test-01", root=root.parent)


def test_load_snapshot_rejects_missing_funding(tmp_path):
    root, _, _ = _build(tmp_path, skip_funding=("ETHUSDT",))
    with pytest.raises(SnapshotError, match="funding"):
        load_snapshot("test-01", root=root.parent)


def test_load_snapshot_rejects_nan_funding(tmp_path):
    root, _, frames = _build(tmp_path)
    idx = frames["BTCUSDT"].index
    funding = _funding(idx)
    funding.iloc[2, 0] = np.nan
    funding.to_parquet(root / "funding" / "BTCUSDT.parquet")
    manifest = build_manifest(
        root=root,
        snapshot_id="test-01",
        symbols=list(SYMBOLS),
        timeframe="1h",
        start="2024-01-01",
        end="2024-01-03",
        symbol_meta=DEFAULT_META,
    )
    write_manifest(root / "manifest.json", manifest)
    with pytest.raises(SnapshotError, match="NaN"):
        load_snapshot("test-01", root=root.parent)


def test_load_snapshot_rejects_gap(tmp_path):
    root, _, _ = _build(tmp_path, drop_bar=True)
    with pytest.raises(SnapshotError, match="boşluk"):
        load_snapshot("test-01", root=root.parent)


def test_load_snapshot_rejects_interior_funding_gap(tmp_path):
    root, _, frames = _build(tmp_path)
    idx = frames["BTCUSDT"].index
    funding = _funding(idx).drop(idx[16])
    funding.to_parquet(root / "funding" / "BTCUSDT.parquet")
    manifest = build_manifest(
        root=root,
        snapshot_id="test-01",
        symbols=list(SYMBOLS),
        timeframe="1h",
        start="2024-01-01",
        end="2024-01-03",
        symbol_meta=DEFAULT_META,
    )
    write_manifest(root / "manifest.json", manifest)
    with pytest.raises(SnapshotError, match="boşluk"):
        load_snapshot("test-01", root=root.parent)


def test_load_snapshot_accepts_small_funding_offset(tmp_path):
    root, _, frames = _build(tmp_path)
    idx = frames["BTCUSDT"].index
    shifted = idx[::8].copy() + pd.Timedelta(milliseconds=9)
    df = pd.DataFrame({"funding_rate": np.full(len(shifted), 0.0001)}, index=shifted)
    df.to_parquet(root / "funding" / "BTCUSDT.parquet")

    manifest = build_manifest(
        root=root,
        snapshot_id="test-01",
        symbols=list(SYMBOLS),
        timeframe="1h",
        start="2024-01-01",
        end="2024-01-03",
        symbol_meta=DEFAULT_META,
    )
    write_manifest(root / "manifest.json", manifest)
    load_snapshot("test-01", root=root.parent)


def test_load_snapshot_missing_id_raises(tmp_path):
    _build(tmp_path)
    with pytest.raises(SnapshotError, match="bulunamadı"):
        load_snapshot("nope", root=tmp_path)


def test_read_manifest_rejects_invalid_json(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ManifestError):
        read_manifest(path)


def test_code_hash_is_stable_and_hex():
    first = code_hash()
    second = code_hash()
    assert first == second
    assert len(first) == 64
    int(first, 16)


def test_code_hash_covers_src_and_scripts(tmp_path):
    files = {
        "src/a.py": "x = 1\n",
        "scripts/b.py": "x = 1\n",
    }
    for relative, text in files.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    base = code_hash(tmp_path)
    (tmp_path / "README.md").write_text("yok sayılmalı\n", encoding="utf-8")
    assert code_hash(tmp_path) == base

    for relative in ("src/a.py", "scripts/b.py"):
        path = tmp_path / relative
        path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        changed = code_hash(tmp_path)
        assert changed != base, f"{relative} hash'e girmiyor"
        base = changed


def test_snapshot_lists_symbols(tmp_path):
    root, _, _ = _build(tmp_path)
    snap = load_snapshot("test-01", root=root.parent)
    assert snap.symbols == list(SYMBOLS)


def test_manifest_json_is_valid_file(tmp_path):
    root, _, _ = _build(tmp_path)
    payload = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert payload["snapshot_id"] == "test-01"
