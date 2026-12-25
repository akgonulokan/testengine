"""Manifest üretimi ve doğrulaması.

Manifest, bir snapshot'ın kimlik belgesidir: hangi sembol, hangi bar aralığı,
kaç satır, borsa metadata'sı ve hangi sha256. Bir dosya değişirse yükleme durur.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ManifestError(RuntimeError):
    """Manifest okunamadı veya sözleşmeye uymuyor."""


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


CODE_HASH_DIRS = ("src", "scripts")
CODE_HASH_SUFFIXES = (".py",)


def code_hash(root: Path | None = None) -> str:
    """Koşu çıktısına yazılan kod kimliği (`src/` ve `scripts/` altındaki `.py` dosyaları)."""
    root = root or PROJECT_ROOT
    files: list[Path] = []
    for dirname in CODE_HASH_DIRS:
        base = root / dirname
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.suffix in CODE_HASH_SUFFIXES:
                files.append(path)

    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(root)).replace("\\", "/").encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _frame_meta(path: Path) -> dict:
    if not path.exists():
        raise ManifestError(f"Dosya yok: {path}")
    df = pd.read_parquet(path)
    return {
        "rows": int(len(df)),
        "first": str(df.index[0]) if len(df) else None,
        "last": str(df.index[-1]) if len(df) else None,
        "sha256": sha256_file(path),
    }


def build_manifest(
    root: Path,
    snapshot_id: str,
    symbols: list[str],
    timeframe: str,
    start: str,
    end: str,
    symbol_meta: dict[str, dict] | None = None,
    source: str = "binanceusdm",
    extra: dict | None = None,
) -> dict:
    """Snapshot dizinini tarayıp manifest sözlüğü üret."""
    root = Path(root)
    symbol_meta = symbol_meta or {}
    entries: dict[str, dict] = {}

    for symbol in symbols:
        ohlcv_path = root / "ohlcv" / f"{symbol}_{timeframe}.parquet"
        funding_path = root / "funding" / f"{symbol}.parquet"
        entry = _frame_meta(ohlcv_path)
        entry["timeframe"] = timeframe

        if funding_path.exists():
            entry["funding_rows"] = int(len(pd.read_parquet(funding_path)))
            entry["funding_sha256"] = sha256_file(funding_path)
        else:
            entry["funding_rows"] = 0
            entry["funding_sha256"] = None

        entry.update(symbol_meta.get(symbol, {}))
        entries[symbol] = entry

    manifest = {
        "snapshot_id": snapshot_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "timeframe": timeframe,
        "start": start,
        "end": end,
        "symbols": entries,
    }
    if extra:
        manifest.update(extra)
    return manifest


def write_manifest(path: Path, manifest: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def read_manifest(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise ManifestError(f"Manifest bulunamadı: {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"Manifest geçersiz JSON: {exc}") from exc
    for key in ("snapshot_id", "timeframe", "symbols"):
        if key not in manifest:
            raise ManifestError(f"Manifest alanı eksik: {key}")
    return manifest
