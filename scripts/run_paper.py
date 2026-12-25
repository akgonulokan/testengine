from __future__ import annotations

import argparse
import ctypes
import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DAILY_MAX_LOSS_PCT, MAINTENANCE_MARGIN_RATE, SYMBOLS, Period  # noqa: E402
from src.data.snapshot import load_snapshot  # noqa: E402
from src.engine.portfolio import PortfolioEngine, SymbolData  # noqa: E402
from src.paper.runner import PaperConfig, PaperEngine  # noqa: E402
from src.pipeline import load_symbol_data  # noqa: E402
from src.strategies.base import assert_causal_features, validate_features  # noqa: E402
from src.strategies.registry import discover, get  # noqa: E402
from src.validation import OHLCV_COLUMNS, validate_ohlcv_frame  # noqa: E402


def _retry(func, attempts: int = 3):
    last_exc = None
    for attempt in range(attempts):
        try:
            return func()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(2.0 * (attempt + 1))
    raise last_exc  # type: ignore[misc]


def _pid_is_alive(pid: int) -> bool:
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
def _session_lock(session_id: str, run_dir: Path | None = None):
    if run_dir is not None:
        lock_dir = Path(run_dir)
    else:
        if not session_id or ".." in session_id or not re.match(r"^[A-Za-z0-9._-]+$", session_id):
            raise ValueError(f"Geçersiz session_id: {session_id!r}")
        base = (PROJECT_ROOT / "paper_runs").resolve()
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
        if pid > 0 and _pid_is_alive(pid):
            raise RuntimeError(f"Oturum kilidi aktif (session={session_id}, pid={pid}).")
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


def _fetch_live_binance(
    symbols: tuple[str, ...],
    timeframe: str,
    warmup_bars: int,
    *,
    min_warmup_bars: int = 250,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.Series], dict[str, dict], dict[str, float]]:
    if warmup_bars < min_warmup_bars:
        raise ValueError(f"warmup_bars ({warmup_bars}) en az {min_warmup_bars} olmalı.")
    import ccxt

    exchange = ccxt.binanceusdm(
        {"enableRateLimit": True, "timeout": 15000, "options": {"defaultType": "future"}}
    )
    _retry(exchange.load_markets)
    tf_ms = int(exchange.parse_timeframe(timeframe) * 1000)
    now_ms = int(_retry(exchange.fetch_time)) - 5_000
    closed_cutoff_ms = (now_ms // tf_ms) * tf_ms - tf_ms
    since_ms = closed_cutoff_ms - warmup_bars * tf_ms

    ohlcv_map: dict[str, pd.DataFrame] = {}
    funding_map: dict[str, pd.Series] = {}
    meta_map: dict[str, dict] = {}
    mmr_map: dict[str, float] = {}

    for sym in symbols:
        ccxt_sym = f"{sym[:-4]}/USDT:USDT"
        market = exchange.market(ccxt_sym)
        precision = market.get("precision") or {}
        limits = market.get("limits") or {}
        meta_map[sym] = {
            "tick_size": float(precision["price"]),
            "step_size": float(precision["amount"]),
            "min_notional": float((limits.get("cost") or {}).get("min") or 5.0),
        }
        mmr_map[sym] = float(MAINTENANCE_MARGIN_RATE.get(sym, 0.005))

        rows: list[list] = []
        cur = since_ms
        while cur <= closed_cutoff_ms:
            batch = _retry(
                lambda c=cur: exchange.fetch_ohlcv(ccxt_sym, timeframe=timeframe, since=c, limit=1500)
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
            batch = _retry(
                lambda c=f_cur: exchange.fetch_funding_rate_history(ccxt_sym, since=c, limit=1000)
            )
            if not batch:
                break
            f_rows.extend(batch)
            last_f_ts = int(batch[-1]["timestamp"])
            if len(batch) < 1000 or last_f_ts <= f_cur or last_f_ts >= f_end:
                break
            f_cur = last_f_ts + 1
        f_recs = []
        for rec in f_rows:
            ts = rec.get("timestamp")
            rate = rec.get("fundingRate")
            if ts is not None and rate is not None:
                f_recs.append({"ts": ts, "funding_rate": float(rate)})
        if not f_recs:
            raise RuntimeError(f"{sym}: Binance funding geçmişi boş döndü.")
        fdf = pd.DataFrame(f_recs)
        fdf.index = pd.to_datetime(fdf.pop("ts"), unit="ms", utc=True)
        fdf = fdf[~fdf.index.duplicated(keep="last")].sort_index()
        funding_map[sym] = fdf["funding_rate"].astype("float64")

    common_idx = None
    for df in ohlcv_map.values():
        common_idx = df.index if common_idx is None else common_idx.intersection(df.index)
    for sym in list(ohlcv_map):
        ohlcv_map[sym] = ohlcv_map[sym].loc[common_idx]

    return ohlcv_map, funding_map, meta_map, mmr_map


def _print_summary(engine: PaperEngine, last_closes: dict[str, float], processed: int) -> None:
    st = engine.state
    equity = engine.acct.equity(last_closes) if last_closes else st.last_equity
    dd_pct = ((equity / st.peak_equity) - 1.0) * 100.0 if st.peak_equity > 0 else 0.0
    print(f"\n=== PAPER SESSION: {engine.paper_cfg.session_id} ===")
    print(f"  Strateji     : {engine.paper_cfg.strategy} ({engine.paper_cfg.timeframe})")
    print(f"  İşlenen bar  : +{processed} (toplam {st.bars_processed}, son={st.last_bar_time})")
    print(f"  Nakit / Eq.  : ${engine.acct.cash:,.2f} / ${equity:,.2f} (Peak=${st.peak_equity:,.2f}, DD={dd_pct:.2f}%)")
    print(f"  Kill-Switch  : {'AKTIF' if st.kill_switch_active else 'Normal'} (limit=-{(engine.paper_cfg.max_dd_stop or 0)*100:.1f}%)")
    print(f"  Açık Poz.    : {engine.acct.count()}")
    for sym, pos in sorted(engine.acct.positions.items()):
        mark = last_closes.get(sym, pos.entry_price)
        upnl = pos.unrealized(mark)
        side = "LONG" if pos.is_long else "SHORT"
        print(
            f"    - {sym} {side} qty={pos.qty} entry={pos.entry_price:.4f} "
            f"mark={mark:.4f} stop={pos.stop_price:.4f} uPnL=${upnl:+.2f}"
        )


def _run_once_live(args, base_cfg: PaperConfig, strategy_cls) -> int:
    run_dir = Path(args.run_dir) if getattr(args, "run_dir", None) else None
    with _session_lock(base_cfg.session_id, run_dir=run_dir):
        min_warmup = max(250, (base_cfg.htf_ema_period or 0) + 50)
        ohlcv_map, funding_map, meta_map, mmr_map = _fetch_live_binance(
            base_cfg.symbols,
            base_cfg.timeframe,
            base_cfg.warmup_bars,
            min_warmup_bars=min_warmup,
        )
        cfg = PaperConfig(
            session_id=base_cfg.session_id,
            strategy=base_cfg.strategy,
            timeframe=base_cfg.timeframe,
            symbols=base_cfg.symbols,
            init_cash=base_cfg.init_cash,
            risk_pct=base_cfg.risk_pct,
            trailing_atr_mult=base_cfg.trailing_atr_mult,
            initial_stop_atr_mult=base_cfg.initial_stop_atr_mult,
            reverse_mode=base_cfg.reverse_mode,
            cost_profile=base_cfg.cost_profile,
            take_profit_pct=base_cfg.take_profit_pct,
            tp_atr_mult=base_cfg.tp_atr_mult,
            enable_trailing=base_cfg.enable_trailing,
            use_strategy_exit=base_cfg.use_strategy_exit,
            max_dd_stop=base_cfg.max_dd_stop,
            warmup_bars=base_cfg.warmup_bars,
            max_concurrent=base_cfg.max_concurrent,
            max_same_direction=base_cfg.max_same_direction,
            gross_cap=base_cfg.gross_cap,
            per_symbol_cap=base_cfg.per_symbol_cap,
            daily_max_loss_pct=base_cfg.daily_max_loss_pct,
            min_adv_quote=base_cfg.min_adv_quote,
            max_bar_range_pct=base_cfg.max_bar_range_pct,
            max_adverse_funding_rate=base_cfg.max_adverse_funding_rate,
            htf_ema_period=base_cfg.htf_ema_period,
            fixed_notional=base_cfg.fixed_notional,
            mmr_map=mmr_map,
            symbol_meta=meta_map,
        )
        inst = strategy_cls()
        data = {}
        for sym in sorted(ohlcv_map):
            raw_df = ohlcv_map[sym]
            feat = inst.build_features(raw_df)
            validate_features(feat)
            if not feat.index.equals(raw_df.index):
                raise RuntimeError(f"{sym}: build_features index'i değiştirdi.")
            for col in OHLCV_COLUMNS:
                if col not in feat.columns or not np.array_equal(
                    feat[col].to_numpy(), raw_df[col].to_numpy()
                ):
                    raise RuntimeError(f"{sym}: build_features OHLCV sütununu değiştirdi ({col}).")
            assert_causal_features(inst, raw_df, feat)
            data[sym] = SymbolData(sym, feat, funding_map[sym])
        engine = PaperEngine(cfg, run_dir=run_dir)
        processed = engine.process_series(data, start_from_now=not args.replay_warmup)
        last_closes = {sym: float(data[sym].frame["close"].iloc[-1]) for sym in data}
        _print_summary(engine, last_closes, processed)
        return 0


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Canlı ve offline Paper Trading CLI.")
    parser.add_argument("--session", required=True, help="Paper oturum kimliği (paper_runs/<session>/).")
    parser.add_argument("--strategy", default="kama_start_v2", help="Strateji adı (varsayılan: kama_start_v2).")
    parser.add_argument("--timeframe", default="4h", help="Zaman dilimi (varsayılan: 4h).")
    parser.add_argument("--symbols", nargs="*", default=list(SYMBOLS), help="Semboller.")
    parser.add_argument("--init-cash", type=float, default=10000.0, help="Başlangıç sermayesi.")
    parser.add_argument("--risk-pct", type=float, default=0.01, help="İşlem başına risk oranı.")
    parser.add_argument("--trailing-atr", type=float, default=6.0, help="Trailing stop ATR çarpanı.")
    parser.add_argument("--initial-stop-atr", type=float, default=None, help="İlk stop ATR çarpanı.")
    parser.add_argument("--reverse-mode", choices=["none", "close", "flip"], default="none")
    parser.add_argument("--cost-profile", choices=["realistic", "conservative"], default="realistic")
    parser.add_argument("--max-dd-stop", type=float, default=0.125, help="MaxDD kill-switch eşiği (ör. 0.125).")
    parser.add_argument("--warmup-bars", type=int, default=1000, help="Canlı modda çekilecek geçmiş mum sayısı.")
    parser.add_argument("--max-concurrent", type=int, default=3, help="Maksimum eşzamanlı pozisyon sayısı.")
    parser.add_argument("--max-same-direction", type=int, default=2, help="Aynı yönde maksimum pozisyon sayısı.")
    parser.add_argument("--gross-cap", type=float, default=3.0, help="Portföy toplam notional/equity tavanı.")
    parser.add_argument("--per-symbol-cap", type=float, default=0.50, help="Sembol başına notional/equity tavanı.")
    parser.add_argument("--min-adv-usd", type=float, default=None, help="Minimum 20g medyan günlük hacim USD (ör. 50000000).")
    parser.add_argument("--max-bar-range-pct", type=float, default=None, help="Önceki bar max (high-low)/open eşiği (ör. 0.15).")
    parser.add_argument("--max-adverse-funding", type=float, default=None, help="Yön aleyhine max 8h funding oranı (ör. 0.0005).")
    parser.add_argument("--htf-ema-period", type=int, default=None, help="Üst trend giriş filtresi EMA periyodu (ör. 168).")
    parser.add_argument("--fixed-notional", type=float, default=None, help="Sabit pozisyon notional tutarı (USD).")
    parser.add_argument("--tp-pct", type=float, default=None, help="Sabit yüzde take-profit.")
    parser.add_argument("--tp-atr", type=float, default=None, help="ATR çarpanı bazlı take-profit.")
    parser.add_argument("--no-trailing", action="store_true", help="Trailing stop güncellemesini kapat.")
    parser.add_argument("--use-strategy-exit", action="store_true", help="Strateji çıkış sinyallerini etkinleştir.")
    parser.add_argument("--daily-max-loss-pct", type=float, default=None, help="Günlük maksimum zarar oranı.")
    parser.add_argument("--run-dir", default=None, help="Özel oturum dizini (varsayılan: paper_runs/<session>).")

    mode_grp = parser.add_mutually_exclusive_group(required=True)
    mode_grp.add_argument("--replay-snapshot", default=None, help="Offline snapshot ID üzerinden tekrar oynat.")
    mode_grp.add_argument("--once", action="store_true", help="Canlı Binance verisiyle tek sefer çalıştır.")
    mode_grp.add_argument("--loop", action="store_true", help="Canlı 7/24 mum kapanışı döngüsü.")

    parser.add_argument("--snapshot-root", default=None, help="Özel snapshot kök dizini (opsiyonel).")
    parser.add_argument("--start", default=None, help="Replay başlangıç tarihi (UTC).")
    parser.add_argument("--end", default=None, help="Replay bitiş tarihi (UTC, hariç).")
    parser.add_argument("--verify-parity", action="store_true", help="Replay sonrası PortfolioEngine parity kontrolü.")
    parser.add_argument(
        "--replay-warmup",
        action="store_true",
        help="Canlı oturumda ilk açılışta geçmiş warmup barlarını da simüle et (varsayılan: sadece yeni kapanacak barlar).",
    )
    args = parser.parse_args(argv)

    discover()
    strategy_cls = get(args.strategy)

    base_cfg = PaperConfig(
        session_id=args.session,
        strategy=args.strategy,
        timeframe=args.timeframe,
        symbols=tuple(args.symbols),
        init_cash=args.init_cash,
        risk_pct=args.risk_pct,
        trailing_atr_mult=args.trailing_atr,
        initial_stop_atr_mult=args.initial_stop_atr,
        reverse_mode=args.reverse_mode,
        cost_profile=args.cost_profile,
        max_dd_stop=args.max_dd_stop,
        warmup_bars=args.warmup_bars,
        max_concurrent=args.max_concurrent,
        max_same_direction=args.max_same_direction,
        gross_cap=args.gross_cap,
        per_symbol_cap=args.per_symbol_cap,
        min_adv_quote=args.min_adv_usd,
        max_bar_range_pct=args.max_bar_range_pct,
        max_adverse_funding_rate=args.max_adverse_funding,
        htf_ema_period=args.htf_ema_period,
        fixed_notional=args.fixed_notional,
        take_profit_pct=args.tp_pct,
        tp_atr_mult=args.tp_atr,
        enable_trailing=not args.no_trailing,
        use_strategy_exit=bool(args.use_strategy_exit),
        daily_max_loss_pct=(
            float(args.daily_max_loss_pct)
            if args.daily_max_loss_pct is not None
            else DAILY_MAX_LOSS_PCT
        ),
    )

    if args.replay_snapshot:
        snap = load_snapshot(
            args.replay_snapshot,
            root=Path(args.snapshot_root) if args.snapshot_root else None,
        )
        if args.timeframe != snap.timeframe:
            print(
                f"[UYARI] Replay modunda snapshot timeframe'i ({snap.timeframe}) kullanılıyor "
                f"(verilen --timeframe={args.timeframe} yoksayıldı)."
            )
        entries = snap.manifest["symbols"]
        mmr_map = {s: float(entries[s]["mmr"]) for s in base_cfg.symbols}
        meta_map = {
            s: {
                "tick_size": float(entries[s]["tick_size"]),
                "step_size": float(entries[s]["step_size"]),
                "min_notional": float(entries[s]["min_notional"]),
            }
            for s in base_cfg.symbols
        }
        cfg = PaperConfig(
            session_id=base_cfg.session_id,
            strategy=base_cfg.strategy,
            timeframe=snap.timeframe,
            symbols=base_cfg.symbols,
            init_cash=base_cfg.init_cash,
            risk_pct=base_cfg.risk_pct,
            trailing_atr_mult=base_cfg.trailing_atr_mult,
            initial_stop_atr_mult=base_cfg.initial_stop_atr_mult,
            reverse_mode=base_cfg.reverse_mode,
            cost_profile=base_cfg.cost_profile,
            take_profit_pct=base_cfg.take_profit_pct,
            tp_atr_mult=base_cfg.tp_atr_mult,
            enable_trailing=base_cfg.enable_trailing,
            use_strategy_exit=base_cfg.use_strategy_exit,
            max_dd_stop=None if args.verify_parity else base_cfg.max_dd_stop,
            max_concurrent=base_cfg.max_concurrent,
            max_same_direction=base_cfg.max_same_direction,
            gross_cap=base_cfg.gross_cap,
            per_symbol_cap=base_cfg.per_symbol_cap,
            daily_max_loss_pct=base_cfg.daily_max_loss_pct,
            min_adv_quote=base_cfg.min_adv_quote,
            max_bar_range_pct=base_cfg.max_bar_range_pct,
            max_adverse_funding_rate=base_cfg.max_adverse_funding_rate,
            htf_ema_period=base_cfg.htf_ema_period,
            fixed_notional=base_cfg.fixed_notional,
            mmr_map=mmr_map,
            symbol_meta=meta_map,
        )
        data = load_symbol_data(snap, strategy_cls, strategy_cls.params_cls(), symbols=list(cfg.symbols))
        run_dir = Path(args.run_dir) if args.run_dir else None
        engine = PaperEngine(cfg, run_dir=run_dir)
        processed = engine.process_series(data, start=args.start, end=args.end)

        idx = data[sorted(data)[0]].frame.index
        if args.start:
            idx = idx[idx >= pd.Timestamp(args.start, tz="UTC")]
        if args.end:
            idx = idx[idx < pd.Timestamp(args.end, tz="UTC")]
        last_closes = {s: float(data[s].frame.loc[idx[-1], "close"]) for s in data}
        _print_summary(engine, last_closes, processed)

        if args.verify_parity:
            if not (args.start and args.end):
                raise ValueError("--verify-parity için --start ve --end verilmelidir.")
            p_cfg = cfg.to_portfolio_config()
            bt_res = PortfolioEngine(p_cfg).run(data, period=Period("PARITY", args.start, args.end))
            bt_non_eod = [t for t in bt_res.trades if t.reason != "EOD"]
            if len(engine.trades) != len(bt_non_eod):
                raise RuntimeError(
                    f"İşlem sayısı uyuşmuyor: paper={len(engine.trades)} vs bt={len(bt_non_eod)}"
                )
            for idx_t, (pt, bt) in enumerate(zip(engine.trades, bt_non_eod)):
                if (
                    pt.symbol != bt.symbol
                    or pt.direction != bt.direction
                    or pt.entry_time != bt.entry_time
                    or pt.exit_time != bt.exit_time
                    or pt.reason != bt.reason
                    or pt.bars_held != bt.bars_held
                ):
                    raise RuntimeError(f"Trade#{idx_t} meta uyuşmazlığı: paper={pt} vs bt={bt}")
                for fname in ("qty", "entry_price", "exit_price", "gross_pnl", "fee", "funding", "net_pnl"):
                    if abs(getattr(pt, fname) - getattr(bt, fname)) >= 1e-8:
                        raise RuntimeError(
                            f"Trade#{idx_t} ({pt.symbol}) {fname} uyuşmazlığı: "
                            f"paper={getattr(pt, fname)} vs bt={getattr(bt, fname)}"
                        )
            paper_eq = engine.acct.equity(last_closes)
            bt_eod = [t for t in bt_res.trades if t.reason == "EOD"]
            bt_eq_before_eod = float(bt_res.equity.iloc[-1]) + sum(
                t.qty * (last_closes[t.symbol] - t.exit_price) * t.direction
                + engine.fill_model.fee(t.qty, t.exit_price)
                for t in bt_eod
            )
            if abs(paper_eq - bt_eq_before_eod) >= 1e-6:
                raise RuntimeError(
                    f"Dönem sonu equity uyuşmazlığı: paper={paper_eq:.6f} vs bt={bt_eq_before_eod:.6f}"
                )
            print(
                f"  PARITY OK    : {len(engine.trades)} kapanan işlem birebir eşleşti | "
                f"Paper Eq=${paper_eq:,.2f} (BT EOD öncesi=${bt_eq_before_eod:,.2f})"
            )
        return 0

    if args.once:
        return _run_once_live(args, base_cfg, strategy_cls)

    tf_sec = int(pd.Timedelta(base_cfg.timeframe.replace("m", "min")).total_seconds())
    print(f"Paper trading döngüsü başlatıldı ({base_cfg.session_id}, {base_cfg.timeframe})...")
    while True:
        try:
            _run_once_live(args, base_cfg, strategy_cls)
        except Exception as exc:
            print(f"[HATA] Canlı tur başarısız ({exc}); sonraki mumda tekrar denenecek.", flush=True)
        now_s = time.time()
        next_close = ((int(now_s) // tf_sec) + 1) * tf_sec + 10
        sleep_s = max(5.0, next_close - now_s)
        print(f"Sonraki mum kapanışına {sleep_s:.0f}s bekleniyor...")
        time.sleep(sleep_s)


if __name__ == "__main__":
    raise SystemExit(run())
