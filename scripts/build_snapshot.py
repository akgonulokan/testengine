from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import ccxt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DATA_END,
    DATA_ROOT,
    DATA_START,
    MAINTENANCE_MARGIN_RATE,
    SNAPSHOT_ID,
    SYMBOLS,
)
from src.data.manifest import build_manifest, write_manifest  # noqa: E402
from src.validation import normalize_pandas_freq, validate_ohlcv_frame  # noqa: E402


def _retry(func, label: str, attempts: int = 5):
    last = None
    for attempt in range(attempts):
        try:
            return func()
        except Exception as exc:
            last = exc
            wait = 2.0 * (attempt + 1)
            print(f"  [{label}] error ({exc}); retrying in {wait:.0f}s...")
            time.sleep(wait)
    raise RuntimeError(f"{label} failed: {last}") from last


def _to_ms(date: str) -> int:
    return int(pd.Timestamp(date, tz="UTC").timestamp() * 1000)


def fetch_ohlcv(exchange, symbol: str, timeframe: str, start: str, end: str) -> pd.DataFrame:
    start_ms, end_ms = _to_ms(start), _to_ms(end)
    tf_ms = exchange.parse_timeframe(timeframe) * 1000

    rows: list[list] = []
    since = start_ms
    while since < end_ms:
        batch = _retry(
            lambda: exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=1500),
            f"{symbol} ohlcv",
        )
        if not batch:
            break
        raw_last = batch[-1][0]
        rows.extend([r for r in batch if start_ms <= r[0] < end_ms])
        if raw_last <= since:
            break
        since = raw_last + tf_ms
        if len(rows) % 10000 < 1500:
            print(f"  {symbol}: {len(rows)} bars (last {pd.Timestamp(raw_last, unit='ms', tz='UTC')})")

    if not rows:
        raise RuntimeError(f"{symbol}: no OHLCV data returned.")

    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df.index = pd.to_datetime(df.pop("ts"), unit="ms", utc=True)
    df = df[~df.index.duplicated(keep="last")].sort_index()

    expected = pd.date_range(
        pd.Timestamp(start, tz="UTC"),
        pd.Timestamp(end, tz="UTC"),
        freq=normalize_pandas_freq(timeframe),
        inclusive="left",
    )
    missing = expected.difference(df.index)
    if len(missing):
        raise RuntimeError(
            f"{symbol}: {len(missing)} missing bars (first: {missing[0]}). "
            "Implicit gap filling is disallowed; check the data source."
        )
    df = df.reindex(expected)
    return df.astype("float64")


def fetch_funding(exchange, symbol: str, start: str, end: str) -> pd.DataFrame:
    start_ms, end_ms = _to_ms(start), _to_ms(end)
    since = start_ms
    rows: list[dict] = []

    while since < end_ms:
        batch = _retry(
            lambda: exchange.fetch_funding_rate_history(symbol, since=since, limit=1000),
            f"{symbol} funding",
        )
        if not batch:
            break
        rows.extend(batch)
        last = batch[-1].get("timestamp")
        if last is None or last <= since:
            break
        since = last + 1

    if not rows:
        raise RuntimeError(f"{symbol}: no funding history returned.")

    records = []
    for rec in rows:
        info = rec.get("info") or {}
        ts = rec.get("timestamp") or info.get("timestamp")
        rate = rec.get("fundingRate")
        if rate is None:
            rate = info.get("fundingRate")
        records.append({"timestamp": ts, "funding_rate": rate})

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df["funding_rate"] = pd.to_numeric(df["funding_rate"], errors="coerce")
    df = df.dropna()
    df.index = pd.to_datetime(df.pop("timestamp"), unit="ms", utc=True)
    df = df[["funding_rate"]].sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df.loc[(df.index >= pd.Timestamp(start, tz="UTC")) & (df.index < pd.Timestamp(end, tz="UTC"))]


def symbol_meta(exchange, symbol: str) -> dict:
    market = exchange.market(symbol)
    precision = market.get("precision") or {}
    limits = market.get("limits") or {}

    tick_size = precision.get("price")
    step_size = precision.get("amount")
    min_notional = (limits.get("cost") or {}).get("min")

    for label, value in (
        ("tick_size", tick_size),
        ("step_size", step_size),
        ("min_notional", min_notional),
    ):
        if value is None or float(value) <= 0:
            raise RuntimeError(
                f"{symbol}: failed to fetch valid {label} from exchange ({value!r})."
            )

    base_id = market["id"]
    if base_id not in MAINTENANCE_MARGIN_RATE:
        raise RuntimeError(
            f"{base_id}: not defined in src/config.py MAINTENANCE_MARGIN_RATE."
        )

    return {
        "tick_size": float(tick_size),
        "step_size": float(step_size),
        "min_notional": float(min_notional),
        "mmr": float(MAINTENANCE_MARGIN_RATE[base_id]),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot-id", default=SNAPSHOT_ID)
    parser.add_argument("--start", default=DATA_START)
    parser.add_argument("--end", default=DATA_END)
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--symbols", nargs="*", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    symbols = args.symbols or [f"{s[:-4]}/USDT:USDT" for s in SYMBOLS]
    if not args.snapshot_id or ".." in args.snapshot_id or not re.match(r"^[A-Za-z0-9._-]+$", args.snapshot_id):
        raise ValueError(f"Invalid snapshot_id: {args.snapshot_id!r}")
    out_root = (Path(args.out) if args.out else DATA_ROOT / "snapshots").resolve()
    root = (out_root / args.snapshot_id).resolve()
    root.relative_to(out_root)
    (root / "ohlcv").mkdir(parents=True, exist_ok=True)
    (root / "funding").mkdir(parents=True, exist_ok=True)

    exchange = ccxt.binanceusdm({"enableRateLimit": True, "options": {"defaultType": "future"}})
    exchange.load_markets()

    meta = {}
    for symbol in symbols:
        print(f"\n=== {symbol} ===")
        df = fetch_ohlcv(exchange, symbol, args.timeframe, args.start, args.end)
        funding = fetch_funding(exchange, symbol, args.start, args.end)

        base = exchange.market(symbol)["id"]
        validate_ohlcv_frame(df, base, freq=args.timeframe)

        df.to_parquet(root / "ohlcv" / f"{base}_{args.timeframe}.parquet")
        funding.to_parquet(root / "funding" / f"{base}.parquet")
        meta[base] = symbol_meta(exchange, symbol)

        print(f"  OHLCV: {len(df)} bars | {df.index[0]} -> {df.index[-1]}")
        print(f"  funding: {len(funding)} rows | {funding.index[0]} -> {funding.index[-1]}")

    manifest = build_manifest(
        root=root,
        snapshot_id=args.snapshot_id,
        symbols=list(meta),
        timeframe=args.timeframe,
        start=args.start,
        end=args.end,
        symbol_meta=meta,
        extra={
            "exchange": "binanceusdm",
            "ccxt_version": ccxt.__version__,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
        },
    )
    write_manifest(root / "manifest.json", manifest)
    print(f"\nManifest written: {root / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
