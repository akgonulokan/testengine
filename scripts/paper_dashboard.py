from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.snapshot import load_snapshot  # noqa: E402
from src.strategies.registry import discover, get  # noqa: E402

DEFAULT_SYMBOLS_4H = (
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT",
    "DOGEUSDT", "AVAXUSDT", "LINKUSDT", "LTCUSDT", "DOTUSDT", "TRXUSDT",
)

_PRICE_CACHE: dict[str, object] = {"ts": 0.0, "prices": {}}
_KLINE_CACHE: dict[tuple[str, str], tuple[float, pd.DataFrame]] = {}
_HTTP = requests.Session()
_HTTP.headers.update({"User-Agent": "Mozilla/5.0"})
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SAFE_SYMBOL_RE = re.compile(r"^[A-Z0-9]{2,20}$")


def _resolve_session_dir(session_id: str, paper_root: Path | None) -> Path:
    if not session_id or ".." in session_id or not _SAFE_ID_RE.match(session_id):
        raise ValueError("invalid session")
    root = (paper_root if paper_root is not None else PROJECT_ROOT / "paper_runs").resolve()
    sdir = (root / session_id).resolve()
    try:
        sdir.relative_to(root)
    except ValueError as exc:
        raise ValueError("invalid session") from exc
    return sdir


def _validate_symbol(symbol: str) -> str:
    sym = str(symbol or "").strip().upper()
    if not _SAFE_SYMBOL_RE.match(sym):
        raise ValueError("invalid symbol")
    return sym


def _fetch_live_prices(timeout: float = 8.0) -> tuple[dict[str, float], str]:
    now = time.time()
    if now - float(_PRICE_CACHE["ts"]) < 10.0 and _PRICE_CACHE["prices"]:
        return dict(_PRICE_CACHE["prices"]), "binance"  # type: ignore[arg-type]
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            resp = _HTTP.get("https://fapi.binance.com/fapi/v1/ticker/price", timeout=timeout)
            resp.raise_for_status()
            raw = resp.json()
            prices = {str(item["symbol"]): float(item["price"]) for item in raw if "symbol" in item and "price" in item}
            if prices:
                _PRICE_CACHE["ts"] = now
                _PRICE_CACHE["prices"] = prices
                return dict(prices), "binance"
        except Exception as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))
    print(f"[paper_dashboard] ticker price fetch failed: {last_err}", file=sys.stderr)
    return {}, "offline"


def _fetch_live_klines(symbol: str, timeframe: str = "4h", limit: int = 1000, timeout: float = 10.0) -> pd.DataFrame | None:
    now = time.time()
    key = (symbol, timeframe)
    cached = _KLINE_CACHE.get(key)
    if cached is not None and (now - cached[0]) < 60.0:
        return cached[1]
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            resp = _HTTP.get(
                "https://fapi.binance.com/fapi/v1/klines",
                params={"symbol": symbol, "interval": timeframe, "limit": limit},
                timeout=timeout,
            )
            resp.raise_for_status()
            rows = resp.json()
            if not rows:
                return None
            df = pd.DataFrame(
                [
                    {
                        "ts": int(r[0]),
                        "open": float(r[1]),
                        "high": float(r[2]),
                        "low": float(r[3]),
                        "close": float(r[4]),
                        "volume": float(r[5]),
                    }
                    for r in rows
                ]
            )
            df.index = pd.to_datetime(df.pop("ts"), unit="ms", utc=True)
            df = df[~df.index.duplicated(keep="last")].sort_index().astype("float64")
            _KLINE_CACHE[key] = (now, df)
            return df
        except Exception as exc:
            last_err = exc
            if attempt < 2:
                time.sleep(0.5 if attempt == 0 else 1.5)
    print(f"[paper_dashboard] klines fetch failed ({symbol} {timeframe}): {last_err}", file=sys.stderr)
    return None


def _read_state(session_dir: Path) -> dict:
    p = session_dir / "state.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _read_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _read_events(path: Path, limit: int = 120) -> list[str]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return list(reversed(lines[-limit:]))


def build_overview_payload(
    session_id: str,
    *,
    paper_root: Path | None = None,
    allow_live: bool = True,
) -> dict:
    sdir = _resolve_session_dir(session_id, paper_root)
    state = _read_state(sdir)
    eq_rows = _read_csv_rows(sdir / "equity.csv")
    trade_rows = _read_csv_rows(sdir / "trades.csv")
    events = _read_events(sdir / "events.log")

    live_prices, price_source = (_fetch_live_prices() if allow_live else ({}, "offline"))
    cash = float(state.get("cash", 0.0))
    peak_equity = float(state.get("peak_equity", cash))
    raw_positions = state.get("positions", {}) or {}

    open_positions = []
    pos_value = 0.0
    total_upnl = 0.0
    for sym in sorted(raw_positions):
        pos = raw_positions[sym]
        direction = int(pos["direction"])
        qty = float(pos["qty"])
        entry_px = float(pos["entry_price"])
        stop_px = float(pos["stop_price"])
        mark_px = float(live_prices.get(sym, entry_px))
        upnl = (mark_px - entry_px) * qty * direction
        pos_value += upnl
        total_upnl += upnl
        stop_dist_pct = ((mark_px - stop_px) / mark_px * 100.0 * direction) if mark_px > 0 else 0.0
        open_positions.append(
            {
                "symbol": sym,
                "side": "LONG" if direction == 1 else "SHORT",
                "direction": direction,
                "qty": qty,
                "entry_price": entry_px,
                "mark_price": mark_px,
                "stop_price": stop_px,
                "stop_dist_pct": stop_dist_pct,
                "upnl": upnl,
                "entry_time": pos.get("entry_time"),
                "bars_held": int(pos.get("bars_held", 0)),
            }
        )

    equity = cash + pos_value
    if not raw_positions and state.get("last_equity") is not None:
        equity = float(state["last_equity"])
    eff_peak = max(peak_equity, equity)
    dd_pct = ((equity / eff_peak) - 1.0) * 100.0 if eff_peak > 0 else 0.0

    equity_curve = []
    for row in eq_rows:
        try:
            ts = int(pd.Timestamp(row["timestamp"]).timestamp())
            equity_curve.append({"time": ts, "value": float(row["equity"])})
        except Exception:
            continue

    trades = []
    for row in reversed(trade_rows[-100:]):
        trades.append(
            {
                "symbol": row.get("symbol", ""),
                "side": "LONG" if int(float(row.get("direction", 1))) == 1 else "SHORT",
                "qty": float(row.get("qty", 0.0)),
                "entry_price": float(row.get("entry_price", 0.0)),
                "exit_price": float(row.get("exit_price", 0.0)),
                "entry_time": row.get("entry_time", ""),
                "exit_time": row.get("exit_time", ""),
                "net_pnl": float(row.get("net_pnl", 0.0)),
                "reason": row.get("reason", ""),
            }
        )

    symbols = sorted(set(DEFAULT_SYMBOLS_4H) | set(raw_positions.keys()) | {t["symbol"] for t in trades if t["symbol"]})
    return {
        "session": session_id,
        "cash": cash,
        "equity": equity,
        "peak_equity": eff_peak,
        "drawdown_pct": dd_pct,
        "total_upnl": total_upnl,
        "kill_switch_active": bool(state.get("kill_switch_active", False)),
        "last_bar_time": state.get("last_bar_time"),
        "bars_processed": int(state.get("bars_processed", 0)),
        "price_source": price_source,
        "symbols": symbols,
        "open_positions": open_positions,
        "equity_curve": equity_curve,
        "trades": trades,
        "events": events,
    }


def build_portfolio_payload(
    session_ids: list[str],
    *,
    paper_root: Path | None = None,
    allow_live: bool = True,
) -> dict:
    sleeves = [build_overview_payload(sid, paper_root=paper_root, allow_live=allow_live) for sid in session_ids]
    tot_eq = sum(s["equity"] for s in sleeves)
    tot_cash = sum(s["cash"] for s in sleeves)
    tot_upnl = sum(s["total_upnl"] for s in sleeves)
    tot_peak = sum(s["peak_equity"] for s in sleeves)
    tot_dd = ((tot_eq / tot_peak) - 1.0) * 100.0 if tot_peak > 0 else 0.0
    tot_open = sum(len(s["open_positions"]) for s in sleeves)
    price_source = "binance" if any(s["price_source"] == "binance" for s in sleeves) else "offline"
    return {
        "sessions": session_ids,
        "total_equity": tot_eq,
        "total_cash": tot_cash,
        "total_upnl": tot_upnl,
        "total_peak_equity": tot_peak,
        "total_drawdown_pct": tot_dd,
        "total_open_positions": tot_open,
        "price_source": price_source,
        "sleeves": [
            {
                "session": s["session"],
                "equity": s["equity"],
                "upnl": s["total_upnl"],
                "open_count": len(s["open_positions"]),
                "drawdown_pct": s["drawdown_pct"],
            }
            for s in sleeves
        ],
    }


def _simulate_chart_trades(
    feat: pd.DataFrame,
    trailing_atr_mult: float,
    reverse_mode: str,
    min_ts: int,
    htf_ema: np.ndarray | None = None,
) -> list[dict]:
    n = len(feat)
    if n < 2:
        return []

    opens = feat["open"].to_numpy(dtype=np.float64)
    highs = feat["high"].to_numpy(dtype=np.float64)
    lows = feat["low"].to_numpy(dtype=np.float64)
    closes = feat["close"].to_numpy(dtype=np.float64)
    atrs = feat["atr"].to_numpy(dtype=np.float64)
    long_sigs = feat["long_sig"].to_numpy(dtype=bool)
    short_sigs = feat["short_sig"].to_numpy(dtype=bool)
    times = [int(pd.Timestamp(ts).timestamp()) for ts in feat.index]

    trades: list[dict] = []
    pos_dir = 0
    entry_price = 0.0
    entry_time = 0
    stop_price = 0.0

    for i in range(1, n):
        sig = 1 if long_sigs[i - 1] else (-1 if short_sigs[i - 1] else 0)
        prev_atr = atrs[i - 1]

        closed_on_signal = False
        if pos_dir != 0 and reverse_mode == "close" and sig == -pos_dir:
            exit_p = float(opens[i])
            ret_pct = ((exit_p / entry_price) - 1.0) * pos_dir * 100.0
            if times[i] >= min_ts:
                trades.append(
                    {
                        "entry_time": entry_time,
                        "exit_time": times[i],
                        "entry_price": entry_price,
                        "exit_price": exit_p,
                        "direction": pos_dir,
                        "ret_pct": ret_pct,
                        "reason": "REVERSE",
                    }
                )
            pos_dir = 0
            closed_on_signal = True

        if pos_dir == 0 and not closed_on_signal and sig != 0 and np.isfinite(prev_atr) and prev_atr > 0.0:
            blocked_htf = False
            if htf_ema is not None:
                ema_val = float(htf_ema[i - 1])
                c_val = float(closes[i - 1])
                if np.isfinite(ema_val) and ((sig == 1 and c_val < ema_val) or (sig == -1 and c_val > ema_val)):
                    blocked_htf = True
            if not blocked_htf:
                pos_dir = sig
                entry_price = float(opens[i])
                entry_time = times[i]
                stop_price = (
                    entry_price - trailing_atr_mult * prev_atr
                    if pos_dir == 1
                    else entry_price + trailing_atr_mult * prev_atr
                )

        if pos_dir != 0:
            hit_stop = (lows[i] <= stop_price) if pos_dir == 1 else (highs[i] >= stop_price)
            if hit_stop:
                exit_p = (
                    min(float(opens[i]), stop_price)
                    if pos_dir == 1
                    else max(float(opens[i]), stop_price)
                )
                ret_pct = ((exit_p / entry_price) - 1.0) * pos_dir * 100.0
                if times[i] >= min_ts:
                    trades.append(
                        {
                            "entry_time": entry_time,
                            "exit_time": times[i],
                            "entry_price": entry_price,
                            "exit_price": exit_p,
                            "direction": pos_dir,
                            "ret_pct": ret_pct,
                            "reason": "STOP",
                        }
                    )
                pos_dir = 0
            elif np.isfinite(atrs[i]) and atrs[i] > 0.0:
                if pos_dir == 1:
                    stop_price = max(stop_price, float(closes[i]) - trailing_atr_mult * float(atrs[i]))
                else:
                    stop_price = min(stop_price, float(closes[i]) + trailing_atr_mult * float(atrs[i]))

    return trades


def build_chart_payload(
    session_id: str,
    symbol: str,
    bars: int = 300,
    *,
    paper_root: Path | None = None,
    snapshot_fallback: str | None = None,
    allow_live: bool = True,
) -> dict:
    bars = min(max(50, int(bars)), 900)
    symbol = _validate_symbol(symbol)
    sdir = _resolve_session_dir(session_id, paper_root)
    state = _read_state(sdir)
    meta = state.get("meta") or {}
    tf = str(meta.get("timeframe") or "4h")
    fb_snap = snapshot_fallback or "2021-2026-4h"

    df = _fetch_live_klines(symbol, tf, limit=1000) if allow_live else None
    source = "binance"
    if df is None:
        source = "snapshot"
        snap = load_snapshot(fb_snap)
        df = snap.ohlcv(symbol)

    strat_name = meta.get("strategy")
    feat = df.copy()
    has_signals = False
    overlay_name = ""
    overlay_col = None
    if strat_name:
        discover()
        try:
            strat_cls = get(str(strat_name))
            strat_inst = strat_cls()
            feat = strat_inst.build_features(df).copy()
            has_signals = "long_sig" in feat.columns and "short_sig" in feat.columns
            overlay_name = str(strat_name)
            for cand in ("kama", "overlay", "fast_ema"):
                if cand in feat.columns:
                    overlay_col = cand
                    break
        except KeyError:
            has_signals = False

    raw_pos = (state.get("positions", {}) or {}).get(symbol)
    open_pos = None
    if raw_pos is not None:
        et_val = raw_pos.get("entry_time")
        open_pos = {
            "direction": int(raw_pos["direction"]),
            "entry_price": float(raw_pos["entry_price"]),
            "stop_price": float(raw_pos["stop_price"]),
            "qty": float(raw_pos["qty"]),
            "entry_time": int(pd.Timestamp(et_val).timestamp()) if et_val else None,
        }

    htf_period = meta.get("htf_ema_period")
    htf_ema_full = (
        feat["close"].ewm(span=int(htf_period), adjust=False).mean()
        if htf_period is not None and int(htf_period) >= 2
        else None
    )
    tail = feat.iloc[-bars:]
    candles = []
    overlay_pts = []
    htf_ema_pts = []
    signals = []
    for idx_ts, row in tail.iterrows():
        ts = int(pd.Timestamp(idx_ts).timestamp())
        candles.append(
            {
                "time": ts,
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
            }
        )
        if overlay_col is not None:
            ov = float(row[overlay_col])
            if np.isfinite(ov):
                overlay_pts.append({"time": ts, "value": ov})
        if htf_ema_full is not None:
            hv = float(htf_ema_full.loc[idx_ts])
            if np.isfinite(hv):
                htf_ema_pts.append({"time": ts, "value": hv})
        if has_signals and bool(row["long_sig"]):
            signals.append({"time": ts, "direction": 1, "price": float(row["low"])})
        if has_signals and bool(row["short_sig"]):
            signals.append({"time": ts, "direction": -1, "price": float(row["high"])})

    min_ts = candles[0]["time"] if candles else 0
    trail_mult = float(meta.get("trailing_atr_mult") or 3.0)
    rev_mode = str(meta.get("reverse_mode") or "none")
    sim_trades = (
        _simulate_chart_trades(
            feat,
            trailing_atr_mult=trail_mult,
            reverse_mode=rev_mode,
            min_ts=min_ts,
            htf_ema=htf_ema_full.to_numpy(dtype=np.float64) if htf_ema_full is not None else None,
        )
        if has_signals and "atr" in feat.columns
        else []
    )
    paper_trades = []
    for row in _read_csv_rows(sdir / "trades.csv"):
        if row.get("symbol") != symbol:
            continue
        try:
            et = int(pd.Timestamp(row["entry_time"]).timestamp())
            xt = int(pd.Timestamp(row["exit_time"]).timestamp())
            d = int(float(row["direction"]))
            pnl = float(row["net_pnl"])
            if et >= min_ts:
                paper_trades.append({"time": et, "kind": "ENTRY", "direction": d, "pnl": pnl})
            if xt >= min_ts:
                paper_trades.append({"time": xt, "kind": "EXIT", "direction": d, "pnl": pnl})
        except Exception:
            continue

    return {
        "symbol": symbol,
        "timeframe": tf,
        "overlay_name": overlay_name,
        "source": source,
        "candles": candles,
        "kama": overlay_pts,
        "htf_ema": htf_ema_pts,
        "signals": signals,
        "sim_trades": sim_trades,
        "paper_trades": paper_trades,
        "open_position": open_pos,
    }


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Paper Trading</title>
  <script src="https://unpkg.com/lightweight-charts@4.2.1/dist/lightweight-charts.standalone.production.js" integrity="sha384-6pZys+XyCH0tACkmBDDBmI3cqbXjHWKKPtaZLx45PUShrKwmpQljmRsBkU58Ln1F" crossorigin="anonymous"></script>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 16px 20px;
      background: #fff;
      color: #111;
      font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
      font-size: 14px;
    }
    .header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; flex-wrap: wrap; gap: 8px; }
    .title { font-size: 18px; font-weight: 600; }
    .sub { color: #666; font-size: 12px; margin-top: 2px; }
    .badge { display: inline-block; padding: 1px 6px; border: 1px solid #aaa; font-size: 12px; }
    .btn { background: #fff; color: #111; border: 1px solid #888; padding: 4px 10px; cursor: pointer; }
    .btn:hover { background: #eee; }
    .kpis { display: flex; gap: 24px; margin-bottom: 12px; flex-wrap: wrap; }
    .card { border: 1px solid #ccc; padding: 10px 12px; }
    .kpis .card { border: none; padding: 0; }
    .kpi-label { color: #666; font-size: 12px; }
    .kpi-val { font-size: 18px; font-weight: 600; margin-top: 2px; }
    .grid-main { display: grid; grid-template-columns: 2fr 1fr; gap: 12px; margin-bottom: 12px; }
    @media (max-width: 1100px) { .grid-main { grid-template-columns: 1fr; } }
    .panel-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; gap: 8px; flex-wrap: wrap; }
    .panel-title { font-weight: 600; }
    select { background: #fff; color: #111; border: 1px solid #888; padding: 3px 6px; font-size: 13px; }
    #candle-chart { width: 100%; height: 460px; }
    #equity-chart { width: 100%; height: 220px; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { text-align: left; padding: 5px 8px; border-bottom: 1px solid #ddd; }
    th { color: #666; font-weight: 500; }
    tr.clickable:hover { background: #f2f2f2; cursor: pointer; }
    .grid-bottom { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    @media (max-width: 1100px) { .grid-bottom { grid-template-columns: 1fr; } }
    .log-box { max-height: 260px; overflow-y: auto; font-family: ui-monospace, Consolas, monospace; font-size: 12px; line-height: 1.5; }
    .legend { font-size: 12px; color: #666; display: flex; gap: 12px; flex-wrap: wrap; }
  </style>
</head>
<body>
  <div class="header">
    <div>
      <div class="title"><span id="sess-name">...</span></div>
      <div class="sub"><span id="sleeve-wrap">Sleeve: <select id="sleeve-select" onchange="switchSleeve()"></select> | </span>Last bar: <span id="last-bar">-</span> | Bars: <span id="bars-proc">0</span></div>
    </div>
    <div style="display:flex; gap:8px; align-items:center;">
      <span id="price-src" class="badge">...</span>
      <button class="btn" onclick="refreshAll()">Refresh</button>
    </div>
  </div>

  <div class="kpis">
    <div class="card total"><div class="kpi-label">Total Equity</div><div class="kpi-val" id="tot-eq">-</div></div>
    <div class="card total"><div class="kpi-label">Open uPnL</div><div class="kpi-val" id="tot-upnl">-</div></div>
    <div class="card total"><div class="kpi-label">Open Positions</div><div class="kpi-val" id="tot-pos">-</div></div>
    <div class="card" id="card-sel-eq" style="display:none;"><div class="kpi-label">Selected Equity</div><div class="kpi-val" id="kpi-eq">-</div></div>
    <div class="card"><div class="kpi-label">Drawdown (-25%)</div><div class="kpi-val" id="kpi-dd">-</div></div>
  </div>

  <div class="grid-main">
    <div class="card">
      <div class="panel-head">
        <div>
          <span class="panel-title" id="chart-title">Candles &amp; Historical Signals</span>
          <span id="chart-src" class="badge" style="margin-left:8px;">-</span>
        </div>
        <div style="display:flex; gap:8px;">
          <select id="sym-select" onchange="loadChart()"></select>
          <select id="bars-select" onchange="loadChart()">
            <option value="150">150 Bars</option>
            <option value="300" selected>300 Bars</option>
            <option value="600">600 Bars</option>
          </select>
          <label style="font-size:12px; color:var(--muted); display:flex; align-items:center; gap:5px; cursor:pointer;">
            <input type="checkbox" id="show-trades" checked onchange="loadChart()"> Past Trades
          </label>
        </div>
      </div>
      <div class="legend" style="margin-bottom:8px;">
        <span style="color:#000000;" id="overlay-legend">● Indicator</span>
        <span style="color:#888888;" id="htf-legend">● HTF EMA</span>
        <span style="color:#000000;">▲ BUY / Winning Trade</span>
        <span style="color:#777777;">▼ SELL / Losing Trade</span>
        <span style="color:#444444;">— Entry / Trailing Stop</span>
      </div>
      <div id="candle-chart"></div>
    </div>

    <div style="display:flex; flex-direction:column; gap:14px;">
      <div class="card">
        <div class="panel-head"><span class="panel-title">Equity Curve</span></div>
        <div id="equity-chart"></div>
      </div>
      <div class="card" style="flex:1;">
        <div class="panel-head"><span class="panel-title">Open Positions</span></div>
        <div style="overflow-x:auto;">
          <table>
            <thead><tr><th>Symbol</th><th>Side</th><th>Entry</th><th>Live</th><th>Stop</th><th>uPnL</th></tr></thead>
            <tbody id="open-pos-body"><tr><td colspan="6" style="color:var(--muted);">No open positions</td></tr></tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

  <div class="grid-bottom">
    <div class="card">
      <div class="panel-head"><span class="panel-title">Closed Trades</span></div>
      <div style="overflow-x:auto; max-height:260px;">
        <table>
          <thead><tr><th>Symbol</th><th>Side</th><th>Entry</th><th>Exit</th><th>Reason</th><th>Net PnL</th></tr></thead>
          <tbody id="trades-body"><tr><td colspan="6" style="color:var(--muted);">No closed trades yet</td></tr></tbody>
        </table>
      </div>
    </div>
    <div class="card">
      <div class="panel-head"><span class="panel-title">Event Log</span></div>
      <div id="events-box" class="log-box">Loading...</div>
    </div>
  </div>

<script>
let candleChart, candleSeries, kamaSeries, htfSeries, eqChart, eqSeries;
let activeLines = [];
let tradeSeries = [];
let initializedSleeves = false;
let currentSession = "";

function initCharts() {
  const cEl = document.getElementById("candle-chart");
  candleChart = LightweightCharts.createChart(cEl, {
    layout: { background: { color: "#ffffff" }, textColor: "#444444" },
    grid: { vertLines: { color: "#eeeeee" }, horzLines: { color: "#eeeeee" } },
    timeScale: { timeVisible: true, secondsVisible: false, borderColor: "#cccccc" },
    rightPriceScale: { borderColor: "#cccccc" },
  });
  candleSeries = candleChart.addCandlestickSeries({
    upColor: "#ffffff", downColor: "#000000",
    borderUpColor: "#000000", borderDownColor: "#000000",
    wickUpColor: "#000000", wickDownColor: "#000000",
  });
  kamaSeries = candleChart.addLineSeries({ color: "#000000", lineWidth: 2, priceLineVisible: false });
  htfSeries = candleChart.addLineSeries({ color: "#888888", lineWidth: 2, priceLineVisible: false });

  const eEl = document.getElementById("equity-chart");
  eqChart = LightweightCharts.createChart(eEl, {
    layout: { background: { color: "#ffffff" }, textColor: "#444444" },
    grid: { vertLines: { color: "#eeeeee" }, horzLines: { color: "#eeeeee" } },
    timeScale: { timeVisible: true, secondsVisible: false, borderColor: "#cccccc" },
    rightPriceScale: { borderColor: "#cccccc" },
  });
  eqSeries = eqChart.addAreaSeries({
    lineColor: "#000000",
    topColor: "rgba(0,0,0,0.08)",
    bottomColor: "rgba(0,0,0,0)",
    lineWidth: 2,
  });

  window.addEventListener("resize", () => {
    candleChart.applyOptions({ width: cEl.clientWidth });
    eqChart.applyOptions({ width: eEl.clientWidth });
  });
}

const TZ_OFFSET_SEC = -new Date().getTimezoneOffset() * 60;

function toLocalTs(utcSec) {
  return utcSec + TZ_OFFSET_SEC;
}

function fmtLocalIso(iso) {
  if (!iso) return "-";
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return iso;
  return dt.toLocaleString("en-GB", {
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }) + " (Local)";
}

function esc(v) {
  return String(v).replace(/[&<>"']/g, c => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[c]));
}

function fmtUsd(v) {
  return "$" + Number(v).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

function selectSymbol(sym) {
  document.getElementById("sym-select").value = sym;
  loadChart();
}

async function switchSleeve() {
  currentSession = document.getElementById("sleeve-select").value;
  await loadOverview(true);
}

async function loadPortfolio() {
  const res = await fetch("/api/portfolio");
  const p = await res.json();
  document.getElementById("tot-eq").textContent = fmtUsd(p.total_equity);
  const uEl = document.getElementById("tot-upnl");
  uEl.textContent = (p.total_upnl >= 0 ? "+" : "") + fmtUsd(p.total_upnl);
  uEl.className = "kpi-val";
  document.getElementById("tot-pos").textContent = p.total_open_positions;

  if (!initializedSleeves && p.sleeves.length) {
    const single = p.sleeves.length <= 1;
    document.getElementById("sleeve-wrap").style.display = single ? "none" : "inline";
    document.getElementById("card-sel-eq").style.display = single ? "none" : "block";
    const sel = document.getElementById("sleeve-select");
    sel.innerHTML = p.sleeves.map(s => `<option value="${esc(s.session)}">${esc(s.session)} (${esc(fmtUsd(s.equity))})</option>`).join("");
    currentSession = p.sleeves[0].session;
    sel.value = currentSession;
    initializedSleeves = true;
  } else if (initializedSleeves) {
    const sel = document.getElementById("sleeve-select");
    for (const opt of sel.options) {
      const m = p.sleeves.find(s => s.session === opt.value);
      if (m) opt.textContent = `${m.session} (${fmtUsd(m.equity)})`;
    }
  }
}

async function loadOverview(resetSyms = false) {
  await loadPortfolio();
  const res = await fetch(`/api/overview?session=${encodeURIComponent(currentSession)}`);
  const d = await res.json();

  document.getElementById("sess-name").textContent = d.session;
  document.getElementById("last-bar").textContent = fmtLocalIso(d.last_bar_time);
  document.getElementById("bars-proc").textContent = d.bars_processed;
  const pBadge = document.getElementById("price-src");
  pBadge.textContent = d.price_source === "binance" ? "Binance" : "offline";
  pBadge.className = "badge";

  document.getElementById("kpi-eq").textContent = fmtUsd(d.equity);
  const ddEl = document.getElementById("kpi-dd");
  ddEl.textContent = d.drawdown_pct.toFixed(2) + "%" + (d.kill_switch_active ? " (LOCKED)" : "");
  ddEl.className = "kpi-val";

  const sel = document.getElementById("sym-select");
  if (resetSyms || !sel.options.length) {
    sel.innerHTML = d.symbols.map(s => `<option value="${esc(s)}">${esc(s)}</option>`).join("");
    if (d.open_positions.length) sel.value = d.open_positions[0].symbol;
    loadChart();
  }

  if (d.equity_curve.length) {
    eqSeries.setData(d.equity_curve.map(pt => ({ ...pt, time: toLocalTs(pt.time) })));
    eqChart.timeScale().fitContent();
  }

  const posBody = document.getElementById("open-pos-body");
  if (!d.open_positions.length) {
    posBody.innerHTML = `<tr><td colspan="6" style="color:var(--muted);">No open positions</td></tr>`;
  } else {
    posBody.innerHTML = d.open_positions.map(p => `
      <tr class="clickable" data-sym="${esc(p.symbol)}" onclick="selectSymbol(this.dataset.sym)">
        <td><b>${esc(p.symbol)}</b></td>
        <td class="${p.direction === 1 ? "pos" : "neg"}">${esc(p.side)}</td>
        <td>${p.entry_price.toFixed(4)}</td>
        <td>${p.mark_price.toFixed(4)}</td>
        <td>${p.stop_price.toFixed(4)} (${p.stop_dist_pct.toFixed(1)}%)</td>
        <td class="${p.upnl >= 0 ? "pos" : "neg"}">${p.upnl >= 0 ? "+" : ""}${esc(fmtUsd(p.upnl))}</td>
      </tr>
    `).join("");
  }

  const trBody = document.getElementById("trades-body");
  if (!d.trades.length) {
    trBody.innerHTML = `<tr><td colspan="6" style="color:var(--muted);">No closed trades yet</td></tr>`;
  } else {
    trBody.innerHTML = d.trades.map(t => `
      <tr class="clickable" data-sym="${esc(t.symbol)}" onclick="selectSymbol(this.dataset.sym)">
        <td><b>${esc(t.symbol)}</b></td>
        <td class="${t.side === "LONG" ? "pos" : "neg"}">${esc(t.side)}</td>
        <td>${t.entry_price.toFixed(4)}</td>
        <td>${t.exit_price.toFixed(4)}</td>
        <td>${esc(t.reason)}</td>
        <td class="${t.net_pnl >= 0 ? "pos" : "neg"}">${t.net_pnl >= 0 ? "+" : ""}${esc(fmtUsd(t.net_pnl))}</td>
      </tr>
    `).join("");
  }

  const evBox = document.getElementById("events-box");
  evBox.innerHTML = d.events.length
    ? d.events.map(l => `<div>${esc(l.replace(/^\\[([^\\]]+)\\]/, (_, ts) => "[" + fmtLocalIso(ts) + "]"))}</div>`).join("")
    : "No events yet.";
}

async function loadChart() {
  const sym = document.getElementById("sym-select").value || "BTCUSDT";
  const bars = document.getElementById("bars-select").value || "300";
  const res = await fetch(`/api/chart?session=${encodeURIComponent(currentSession)}&symbol=${encodeURIComponent(sym)}&bars=${bars}`);
  const d = await res.json();

  document.getElementById("chart-title").textContent = `${d.timeframe} Candles, ${d.overlay_name} & Historical Signals`;
  document.getElementById("overlay-legend").textContent = `● ${d.overlay_name}`;
  document.getElementById("chart-src").textContent = d.source === "binance" ? `Live ${d.timeframe}` : "Snapshot";
  candleSeries.setData(d.candles.map(c => ({ ...c, time: toLocalTs(c.time) })));
  kamaSeries.setData(d.kama.map(k => ({ ...k, time: toLocalTs(k.time) })));
  const hasHtf = Array.isArray(d.htf_ema) && d.htf_ema.length > 0;
  htfSeries.setData(hasHtf ? d.htf_ema.map(h => ({ ...h, time: toLocalTs(h.time) })) : []);
  document.getElementById("htf-legend").style.display = hasHtf ? "inline" : "none";

  for (const ts of tradeSeries) candleChart.removeSeries(ts);
  tradeSeries = [];

  const firstTs = d.candles.length ? d.candles[0].time : 0;
  const showTrades = document.getElementById("show-trades").checked;
  const markers = [];
  for (const s of d.signals) {
    markers.push({
      time: toLocalTs(s.time),
      position: s.direction === 1 ? "belowBar" : "aboveBar",
      color: s.direction === 1 ? "#000000" : "#777777",
      shape: s.direction === 1 ? "arrowUp" : "arrowDown",
      text: s.direction === 1 ? "BUY" : "SELL",
    });
  }
  if (showTrades && d.sim_trades) {
    for (const st of d.sim_trades) {
      const win = st.ret_pct >= 0;
      const col = win ? "#000000" : "#777777";
      if (st.entry_time >= firstTs && st.exit_time > st.entry_time) {
        const ls = candleChart.addLineSeries({
          color: col,
          lineWidth: 2,
          lineStyle: LightweightCharts.LineStyle.Dashed,
          priceLineVisible: false,
          lastValueVisible: false,
          crosshairMarkerVisible: false,
        });
        ls.setData([
          { time: toLocalTs(st.entry_time), value: st.entry_price },
          { time: toLocalTs(st.exit_time), value: st.exit_price },
        ]);
        tradeSeries.push(ls);
      }
      if (st.entry_time >= firstTs) {
        markers.push({
          time: toLocalTs(st.entry_time),
          position: st.direction === 1 ? "belowBar" : "aboveBar",
          color: "#000000",
          shape: "circle",
          text: st.direction === 1 ? "IN L" : "IN S",
        });
      }
      markers.push({
        time: toLocalTs(st.exit_time),
        position: st.direction === 1 ? "aboveBar" : "belowBar",
        color: col,
        shape: "square",
        text: `${win ? "+" : ""}${st.ret_pct.toFixed(1)}%`,
      });
    }
  }
  if (d.open_position && d.open_position.entry_time && d.open_position.entry_time >= firstTs) {
    markers.push({
      time: toLocalTs(d.open_position.entry_time),
      position: d.open_position.direction === 1 ? "belowBar" : "aboveBar",
      color: "#000000",
      shape: "circle",
      text: d.open_position.direction === 1 ? "OPEN L" : "OPEN S",
    });
  }
  for (const pt of d.paper_trades) {
    markers.push({
      time: toLocalTs(pt.time),
      position: pt.direction === 1 ? "belowBar" : "aboveBar",
      color: pt.kind === "ENTRY" ? "#000000" : (pt.pnl >= 0 ? "#000000" : "#444444"),
      shape: "circle",
      text: pt.kind === "ENTRY" ? "PAPER IN" : `${pt.pnl >= 0 ? "+" : ""}${pt.pnl.toFixed(1)}$`,
    });
  }
  markers.sort((a, b) => a.time - b.time);
  candleSeries.setMarkers(markers);

  for (const line of activeLines) candleSeries.removePriceLine(line);
  activeLines = [];
  if (d.open_position) {
    activeLines.push(candleSeries.createPriceLine({
      price: d.open_position.entry_price,
      color: "#000000",
      lineWidth: 1,
      lineStyle: LightweightCharts.LineStyle.Dashed,
      axisLabelVisible: true,
      title: "Entry",
    }));
    activeLines.push(candleSeries.createPriceLine({
      price: d.open_position.stop_price,
      color: "#444444",
      lineWidth: 2,
      lineStyle: LightweightCharts.LineStyle.Dashed,
      axisLabelVisible: true,
      title: "Trailing Stop",
    }));
  }
  candleChart.timeScale().fitContent();
}

async function refreshAll() {
  await loadOverview(false);
  await loadChart();
}

initCharts();
loadOverview(true);
setInterval(() => loadOverview(false), 15000);
</script>
</body>
</html>
"""


def make_handler(session_ids: list[str], snapshot_fallback: str | None):
    allowed_sessions = set(session_ids)
    default_sid = session_ids[0]

    class DashboardHandler(BaseHTTPRequestHandler):
        def _send_security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")

        def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self._send_security_headers()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            sid = (qs.get("session") or [default_sid])[0]
            if parsed.path == "/api/portfolio":
                self._send_json(build_portfolio_payload(session_ids))
                return
            if parsed.path == "/api/overview":
                if sid not in allowed_sessions:
                    self._send_json({"error": "invalid session"}, status=HTTPStatus.BAD_REQUEST)
                    return
                try:
                    payload = build_overview_payload(sid)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(payload)
                return
            if parsed.path == "/api/chart":
                if sid not in allowed_sessions:
                    self._send_json({"error": "invalid session"}, status=HTTPStatus.BAD_REQUEST)
                    return
                sym = (qs.get("symbol") or ["BTCUSDT"])[0]
                try:
                    bars = int((qs.get("bars") or ["300"])[0])
                    payload = build_chart_payload(
                        sid,
                        sym,
                        bars=bars,
                        snapshot_fallback=snapshot_fallback,
                    )
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(payload)
                return
            body = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self._send_security_headers()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            return

    return DashboardHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="Paper trading web dashboard.")
    parser.add_argument("--sessions", nargs="+", default=["live-4h"], help="Paper session IDs.")
    parser.add_argument("--session", default=None, help="Single session ID (optional).")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address.")
    parser.add_argument("--port", type=int, default=8501, help="HTTP port.")
    parser.add_argument("--snapshot-fallback", default=None, help="Offline chart snapshot ID.")
    args = parser.parse_args()

    sids = [args.session] if args.session else list(args.sessions)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(sids, args.snapshot_fallback))
    print(f"Paper trading dashboard ready: http://{args.host}:{args.port} (sessions={','.join(sids)})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
