"""Dondurulmuş snapshot yükleme: ağ yok, doğrulama var.

Her yüklemede:
  - manifest okunur ve zorunlu sembol metadata alanları kontrol edilir
  - `verify=True` iken her dosyanın sha256'sı manifest ile doğrulanır
  - OHLCV sözleşmesi (sonlu, OHLC tutarlı, negatif olmayan hacim, boşluksuz)
    ve satır sayısı / ilk-son bar tarihleri kontrol edilir
  - funding dosyası zorunludur; tz-aware, sonlu olmalı ve dönemi kapsamalıdır

Eksik veya bozuk veri sessizce geçmez; `SnapshotError` fırlatır.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.config import DATA_ROOT
from src.data.manifest import ManifestError, read_manifest, sha256_file
from src.validation import DataValidationError, assert_finite, validate_ohlcv_frame

REQUIRED_META_KEYS = ("tick_size", "step_size", "min_notional", "mmr")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class SnapshotError(RuntimeError):
    """Snapshot sözleşmesi ihlali."""


@dataclass(frozen=True)
class Snapshot:
    snapshot_id: str
    root: Path
    manifest: dict

    @property
    def symbols(self) -> list[str]:
        return sorted(self.manifest["symbols"])

    @property
    def timeframe(self) -> str:
        return self.manifest["timeframe"]

    def ohlcv_path(self, symbol: str) -> Path:
        return self.root / "ohlcv" / f"{symbol}_{self.timeframe}.parquet"

    def funding_path(self, symbol: str) -> Path:
        return self.root / "funding" / f"{symbol}.parquet"

    def ohlcv(self, symbol: str) -> pd.DataFrame:
        return pd.read_parquet(self.ohlcv_path(symbol))

    def funding(self, symbol: str) -> pd.Series:
        df = pd.read_parquet(self.funding_path(symbol))
        if isinstance(df, pd.DataFrame):
            if "funding_rate" not in df.columns:
                raise SnapshotError(f"{symbol}: funding_rate sütunu yok.")
            return df["funding_rate"].astype("float64")
        return df.astype("float64")


def _verify_hash(path: Path, expected: str | None, label: str) -> None:
    if not path.exists():
        raise SnapshotError(f"{label} dosyası yok: {path}")
    if not expected:
        raise SnapshotError(f"{label} manifest sha256 alanı eksik.")
    actual = sha256_file(path)
    if actual != expected:
        raise SnapshotError(
            f"{label} sha256 uyuşmuyor ({path.name}): {actual[:12]} != {expected[:12]}"
        )


def load_snapshot(
    snapshot_id: str,
    root: Path | None = None,
    verify: bool = True,
) -> Snapshot:
    if not snapshot_id or ".." in snapshot_id or not _SAFE_ID_RE.match(snapshot_id):
        raise SnapshotError(f"Geçersiz snapshot_id: {snapshot_id!r}")
    base = (Path(root) if root is not None else DATA_ROOT / "snapshots").resolve()
    snap_root = (base / snapshot_id).resolve()
    try:
        snap_root.relative_to(base)
    except ValueError as exc:
        raise SnapshotError(f"Geçersiz snapshot_id yolu: {snapshot_id!r}") from exc

    if not snap_root.exists():
        raise SnapshotError(f"Snapshot bulunamadı: {snap_root}")

    try:
        manifest = read_manifest(snap_root / "manifest.json")
    except ManifestError as exc:
        raise SnapshotError(str(exc)) from exc

    if manifest["snapshot_id"] != snapshot_id:
        raise SnapshotError(
            f"Manifest snapshot_id uyuşmuyor: {manifest['snapshot_id']} != {snapshot_id}"
        )

    snapshot = Snapshot(snapshot_id=snapshot_id, root=snap_root, manifest=manifest)
    _validate(snapshot, verify=verify)
    return snapshot


def _validate(snapshot: Snapshot, verify: bool) -> None:
    for symbol, entry in snapshot.manifest["symbols"].items():
        for key in REQUIRED_META_KEYS:
            val = entry.get(key)
            if val is None or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0:
                raise SnapshotError(
                    f"{symbol}: manifest '{key}' alanı eksik veya pozitif değil ({val!r})."
                )

        ohlcv_path = snapshot.ohlcv_path(symbol)
        if verify:
            _verify_hash(ohlcv_path, entry.get("sha256"), f"{symbol} OHLCV")

        try:
            frame = snapshot.ohlcv(symbol)
        except Exception as exc:  # pragma: no cover - bozuk parquet
            raise SnapshotError(f"{symbol}: OHLCV okunamadı ({exc})") from exc

        try:
            validate_ohlcv_frame(frame, symbol, freq=snapshot.timeframe)
        except DataValidationError as exc:
            raise SnapshotError(str(exc)) from exc

        expected_rows = entry.get("rows")
        if expected_rows is None or len(frame) != int(expected_rows):
            raise SnapshotError(
                f"{symbol}: satır sayısı manifest ile uyuşmuyor "
                f"({len(frame)} != {expected_rows})."
            )

        expected_first = entry.get("first")
        expected_last = entry.get("last")
        if not expected_first or not expected_last:
            raise SnapshotError(f"{symbol}: manifest first/last alanları eksik.")
        if frame.index[0] != pd.Timestamp(expected_first):
            raise SnapshotError(
                f"{symbol}: ilk bar manifest ile uyuşmuyor "
                f"({frame.index[0]} != {expected_first})."
            )
        if frame.index[-1] != pd.Timestamp(expected_last):
            raise SnapshotError(
                f"{symbol}: son bar manifest ile uyuşmuyor "
                f"({frame.index[-1]} != {expected_last})."
            )

        funding_path = snapshot.funding_path(symbol)
        if not funding_path.exists():
            raise SnapshotError(f"{symbol}: funding dosyası yok. Sessiz sıfır funding yasak.")
        if verify:
            _verify_hash(funding_path, entry.get("funding_sha256"), f"{symbol} funding")

        funding = snapshot.funding(symbol)
        if funding.empty:
            raise SnapshotError(f"{symbol}: funding serisi boş.")
        if not isinstance(funding.index, pd.DatetimeIndex) or funding.index.tz is None:
            raise SnapshotError(f"{symbol}: funding index UTC tz taşımalı.")
        try:
            assert_finite(funding, f"{symbol}.funding")
        except DataValidationError as exc:
            raise SnapshotError(str(exc)) from exc

        # Funding dönemi kapsamalı: ilk funding olayı ilk bardan en fazla 8 saat
        # sonra olabilir (8h'lik funding kadansı), son olay son bardan en fazla
        # 8 saat önce.
        if funding.index[0] > frame.index[0] + pd.Timedelta(hours=8):
            raise SnapshotError(
                f"{symbol}: funding ilk barı kapsamıyor "
                f"({funding.index[0]} > {frame.index[0]} + 8h)."
            )
        if funding.index[-1] < frame.index[-1] - pd.Timedelta(hours=8):
            raise SnapshotError(
                f"{symbol}: funding son barı kapsamıyor "
                f"({funding.index[-1]} < {frame.index[-1]} - 8h)."
            )
        if len(funding) >= 2:
            max_gap = (funding.index[1:] - funding.index[:-1]).max()
            if max_gap > pd.Timedelta(hours=8, minutes=5):
                raise SnapshotError(
                    f"{symbol}: funding serisinde 8 saati aşan boşluk var (max={max_gap})."
                )
