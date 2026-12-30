from __future__ import annotations

import ctypes
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import MAINTENANCE_MARGIN_RATE
from src.engine.portfolio import SymbolData
from src.strategies.base import assert_causal_features, validate_features
from src.validation import OHLCV_COLUMNS, validate_ohlcv_frame

_SAFE_SESSION_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def retry_call(func, attempts: int = 3, base_delay: float = 1.5):
    last_exc = None
    for attempt in range(attempts):
        try:
            return func()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(base_delay * (attempt + 1))
    raise last_exc  # type: ignore[misc]


def pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return int(kernel32.GetLastError()) == 5
        try:
            code = ctypes.c_ulong(0)
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok and code.value == 259)
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@contextmanager
def session_lock(session_id: str, base_dir: Path, run_dir: Path | None = None):
    if run_dir is not None:
        lock_dir = Path(run_dir)
    else:
        if not session_id or ".." in session_id or not _SAFE_SESSION_RE.match(session_id):
            raise ValueError(f"Invalid session_id: {session_id!r}")
        base = Path(base_dir).resolve()
        lock_dir = (base / session_id).resolve()
        lock_dir.relative_to(base)
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / "session.lock"
    if lock_path.exists():
        try:
            raw_pid = lock_path.read_text(encoding="ascii").strip()
            pid = int(raw_pid) if raw_pid else -1
        except (OSError, ValueError):
            pid = -1
        if pid > 0 and pid_is_alive(pid):
            raise RuntimeError(f"Session lock is active (session={session_id}, pid={pid}).")
        if pid > 0 or (time.time() - lock_path.stat().st_mtime) > 60:
            lock_path.unlink(missing_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    try:
        os.write(fd, str(os.getpid()).encode("ascii"))
        os.close(fd)
        yield
    finally:
        try:
            if lock_path.exists() and lock_path.read_text(encoding="ascii").strip() == str(os.getpid()):
                lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def to_ccxt_symbol(symbol: str) -> str:
    if symbol.endswith("USDT") and "/" not in symbol:
        return f"{symbol[:-4]}/USDT:USDT"
    return symbol


def from_ccxt_symbol(ccxt_symbol: str) -> str:
    if "/" in ccxt_symbol:
        base, rest = ccxt_symbol.split("/", 1)
        quote = rest.split(":", 1)[0]
        return f"{base}{quote}"
    return ccxt_symbol


def build_validated_features(
    strategy_cls,
    ohlcv_map: dict[str, pd.DataFrame],
    funding_map: dict[str, pd.Series],
) -> dict[str, SymbolData]:
    inst = strategy_cls()
    data: dict[str, SymbolData] = {}
    for sym in sorted(ohlcv_map):
        raw_df = ohlcv_map[sym]
        feat = inst.build_features(raw_df)
        validate_features(feat)
        if not feat.index.equals(raw_df.index):
            raise RuntimeError(f"{sym}: build_features modified the index.")
        for col in OHLCV_COLUMNS:
            if col not in feat.columns or not np.array_equal(feat[col].to_numpy(), raw_df[col].to_numpy()):
                raise RuntimeError(f"{sym}: build_features modified OHLCV column ({col}).")
        assert_causal_features(inst, raw_df, feat)
        data[sym] = SymbolData(sym, feat, funding_map[sym])
    return data


def fetch_live_binance_data(
    symbols: tuple[str, ...],
    timeframe: str,
    warmup_bars: int,
    *,
    min_warmup_bars: int = 250,
    exchange=None,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.Series], dict[str, dict], dict[str, float], dict[str, float], int]:
    if warmup_bars < min_warmup_bars:
        raise ValueError(f"warmup_bars ({warmup_bars}) must be at least {min_warmup_bars}.")
    if exchange is None:
        import ccxt

        exchange = ccxt.binanceusdm(
            {"enableRateLimit": True, "timeout": 15000, "options": {"defaultType": "future"}}
        )
    retry_call(exchange.load_markets)
    tf_ms = int(exchange.parse_timeframe(timeframe) * 1000)
    server_now_ms = int(retry_call(exchange.fetch_time))
    now_ms = server_now_ms - 5_000
    closed_cutoff_ms = (now_ms // tf_ms) * tf_ms - tf_ms
    since_ms = closed_cutoff_ms - warmup_bars * tf_ms

    ccxt_syms = [to_ccxt_symbol(s) for s in symbols]
    tickers: dict = {}
    if hasattr(exchange, "fetch_tickers"):
        try:
            tickers = retry_call(lambda: exchange.fetch_tickers(ccxt_syms)) or {}
        except Exception:
            tickers = {}

    ohlcv_map: dict[str, pd.DataFrame] = {}
    funding_map: dict[str, pd.Series] = {}
    meta_map: dict[str, dict] = {}
    mmr_map: dict[str, float] = {}
    live_prices: dict[str, float] = {}

    for sym in symbols:
        cs = to_ccxt_symbol(sym)
        market = exchange.market(cs)
        precision = market.get("precision") or {}
        limits = market.get("limits") or {}
        meta_map[sym] = {
            "tick_size": float(precision["price"]),
            "step_size": float(precision["amount"]),
            "min_notional": float((limits.get("cost") or {}).get("min") or 5.0),
        }
        mmr_map[sym] = float(MAINTENANCE_MARGIN_RATE.get(sym, 0.005))

        trec = tickers.get(cs) or tickers.get(sym) or {}
        px = trec.get("last") or trec.get("mark") or trec.get("close")
        if px is not None and float(px) > 0:
            live_prices[sym] = float(px)

        rows: list[list] = []
        cur = since_ms
        while cur <= closed_cutoff_ms:
            batch = retry_call(
                lambda c=cur, s=cs: exchange.fetch_ohlcv(s, timeframe=timeframe, since=c, limit=1500)
            )
            if not batch:
                break
            rows.extend([r for r in batch if r[0] <= closed_cutoff_ms])
            last_ts = int(batch[-1][0])
            if last_ts <= cur or last_ts >= closed_cutoff_ms:
                break
            cur = last_ts + tf_ms

        df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
        df.index = pd.to_datetime(df.pop("ts"), unit="ms", utc=True)
        df = df[~df.index.duplicated(keep="last")].sort_index().astype("float64")
        validate_ohlcv_frame(df, sym, freq=timeframe, require_contiguous=True)
        ohlcv_map[sym] = df

        f_start = min(since_ms, closed_cutoff_ms - 30 * 86400 * 1000)
        f_end = closed_cutoff_ms + tf_ms
        f_rows: list[dict] = []
        f_cur = f_start
        while f_cur <= f_end:
            batch = retry_call(
                lambda c=f_cur, s=cs: exchange.fetch_funding_rate_history(s, since=c, limit=1000)
            )
            if not batch:
                break
            f_rows.extend(batch)
            last_f_ts = int(batch[-1]["timestamp"])
            if len(batch) < 1000 or last_f_ts <= f_cur or last_f_ts >= f_end:
                break
            f_cur = last_f_ts + 1
        f_recs = [
            {"ts": rec["timestamp"], "funding_rate": float(rec["fundingRate"])}
            for rec in f_rows
            if rec.get("timestamp") is not None and rec.get("fundingRate") is not None
        ]
        if not f_recs:
            raise RuntimeError(f"{sym}: Binance funding history returned empty.")
        fdf = pd.DataFrame(f_recs)
        fdf.index = pd.to_datetime(fdf.pop("ts"), unit="ms", utc=True)
        fdf = fdf[~fdf.index.duplicated(keep="last")].sort_index()
        funding_map[sym] = fdf["funding_rate"].astype("float64")

    common_idx = None
    for df in ohlcv_map.values():
        common_idx = df.index if common_idx is None else common_idx.intersection(df.index)
    for sym in list(ohlcv_map):
        ohlcv_map[sym] = ohlcv_map[sym].loc[common_idx]

    return ohlcv_map, funding_map, meta_map, mmr_map, live_prices, server_now_ms
