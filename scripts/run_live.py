from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DAILY_MAX_LOSS_PCT,
    GROSS_CAP,
    MAX_CONCURRENT_POSITIONS,
    MAX_SAME_DIRECTION,
    PER_SYMBOL_CAP,
    RISK_PCT,
    SYMBOLS,
    TRAILING_ATR_MULT,
)
from src.live.config import LiveConfig  # noqa: E402
from src.live.executor import BinanceDemoExecutor  # noqa: E402
from src.live.runner import LiveEngine  # noqa: E402
from src.runtime import build_validated_features, fetch_live_binance_data, session_lock  # noqa: E402
from src.strategies.registry import discover, get  # noqa: E402


def load_dotenv_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _print_summary(engine: LiveEngine, snapshot, processed: int) -> None:
    st = engine.state
    dd_pct = ((snapshot.equity / st.peak_equity) - 1.0) * 100.0 if st.peak_equity > 0 else 0.0
    print(f"\n=== DEMO LIVE SESSION: {engine.cfg.session_id} ===")
    print(f"  Strategy     : {engine.cfg.strategy} ({engine.cfg.timeframe}) dry_run={engine.cfg.dry_run}")
    print(f"  Bars proc.   : +{processed} (total {st.bars_processed}, last={st.last_bar_time})")
    print(
        f"  Wallet / Eq. : ${snapshot.wallet_balance:,.2f} / ${snapshot.equity:,.2f} "
        f"(Peak=${st.peak_equity:,.2f}, DD={dd_pct:.2f}%)"
    )
    print(
        f"  Status       : kill_switch={st.kill_switch_active} daily_locked={st.daily_locked} "
        f"reconcile_halted={st.reconcile_halted}"
    )
    if st.reconcile_reason:
        print(f"  Halt Reason  : {st.reconcile_reason}")
    print(f"  Open Pos.    : {len(snapshot.positions)} (local={len(st.positions)})")
    for sym, ep in sorted(snapshot.positions.items()):
        stops = snapshot.stop_orders.get(sym, [])
        stop_str = ",".join(f"{o.trigger_price}" for o in stops) if stops else "NONE"
        side = "LONG" if ep.direction == 1 else "SHORT"
        print(
            f"    - {sym} {side} qty={ep.qty} entry={ep.entry_price:.4f} "
            f"uPnL=${ep.unrealized_pnl:+.2f} stops=[{stop_str}]"
        )


def _run_once(
    cfg: LiveConfig,
    strategy_cls,
    executor: BinanceDemoExecutor,
    *,
    run_dir: Path | None = None,
    setup_account: bool = False,
) -> int:
    live_runs_root = PROJECT_ROOT / "live_runs"
    with session_lock(cfg.session_id, live_runs_root, run_dir=run_dir):
        if setup_account and not cfg.dry_run:
            executor.setup_account(cfg.symbols, margin_mode=cfg.margin_mode, leverage=cfg.leverage)
        rules_map = executor.fetch_symbol_rules(cfg.symbols)
        snapshot = executor.fetch_snapshot(cfg.symbols)
        min_warmup = max(250, (cfg.htf_ema_period or 0) + 50)
        ohlcv_map, funding_map, _meta, _mmr, live_prices, server_now_ms = fetch_live_binance_data(
            cfg.symbols,
            cfg.timeframe,
            cfg.warmup_bars,
            min_warmup_bars=min_warmup,
        )
        data = build_validated_features(strategy_cls, ohlcv_map, funding_map)
        engine = LiveEngine(cfg, executor, run_dir=run_dir)
        processed = engine.process_latest_bar(
            data,
            snapshot,
            rules_map,
            live_prices,
            start_from_now=True,
            server_time_ms=server_now_ms,
        )
        _print_summary(engine, engine.last_snapshot or snapshot, processed)
        return 0


def run(argv: list[str] | None = None) -> int:
    load_dotenv_file(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Binance Demo Trading execution CLI.")
    parser.add_argument("--session", required=True, help="Live session ID (live_runs/<session>/).")
    parser.add_argument("--strategy", required=True, help="Registered strategy name.")
    parser.add_argument("--timeframe", default="4h")
    parser.add_argument("--symbols", nargs="*", default=list(SYMBOLS))
    parser.add_argument("--risk-pct", type=float, default=RISK_PCT)
    parser.add_argument("--trailing-atr", type=float, default=TRAILING_ATR_MULT)
    parser.add_argument("--initial-stop-atr", type=float, default=None)
    parser.add_argument("--reverse-mode", choices=["none", "close", "flip"], default="none")
    parser.add_argument("--use-strategy-exit", action="store_true")
    parser.add_argument("--no-trailing", action="store_true")
    parser.add_argument("--max-dd-stop", type=float, default=0.25)
    parser.add_argument("--daily-max-loss-pct", type=float, default=DAILY_MAX_LOSS_PCT)
    parser.add_argument("--warmup-bars", type=int, default=1000)
    parser.add_argument("--max-concurrent", type=int, default=MAX_CONCURRENT_POSITIONS)
    parser.add_argument("--max-same-direction", type=int, default=MAX_SAME_DIRECTION)
    parser.add_argument("--gross-cap", type=float, default=GROSS_CAP)
    parser.add_argument("--per-symbol-cap", type=float, default=PER_SYMBOL_CAP)
    parser.add_argument("--min-adv-usd", type=float, default=None)
    parser.add_argument("--max-bar-range-pct", type=float, default=None)
    parser.add_argument("--max-adverse-funding", type=float, default=None)
    parser.add_argument("--htf-ema-period", type=int, default=None)
    parser.add_argument("--fixed-notional", type=float, default=None)
    parser.add_argument("--max-participation", type=float, default=0.10)
    parser.add_argument("--leverage", type=int, default=5)
    parser.add_argument("--margin-mode", choices=["cross", "isolated"], default="cross")
    parser.add_argument("--working-type", choices=["CONTRACT_PRICE", "MARK_PRICE"], default="CONTRACT_PRICE")
    parser.add_argument("--max-signal-age-sec", type=int, default=900)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--setup-account", action="store_true")
    parser.add_argument("--run-dir", default=None)

    mode_grp = parser.add_mutually_exclusive_group(required=True)
    mode_grp.add_argument("--once", action="store_true")
    mode_grp.add_argument("--loop", action="store_true")
    mode_grp.add_argument("--status", action="store_true")
    args = parser.parse_args(argv)

    api_key = os.getenv("BINANCE_DEMO_KEY", "").strip()
    secret = os.getenv("BINANCE_DEMO_SECRET", "").strip()
    if not api_key or not secret:
        print(
            "ERROR: BINANCE_DEMO_KEY and BINANCE_DEMO_SECRET environment variables (or .env) must be set.",
            file=sys.stderr,
        )
        return 2

    cfg = LiveConfig(
        session_id=args.session,
        strategy=args.strategy,
        timeframe=args.timeframe,
        symbols=tuple(args.symbols),
        risk_pct=args.risk_pct,
        trailing_atr_mult=args.trailing_atr,
        initial_stop_atr_mult=args.initial_stop_atr,
        reverse_mode=args.reverse_mode,
        use_strategy_exit=bool(args.use_strategy_exit),
        enable_trailing=not args.no_trailing,
        max_dd_stop=args.max_dd_stop,
        daily_max_loss_pct=args.daily_max_loss_pct,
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
        max_participation=args.max_participation,
        leverage=args.leverage,
        margin_mode=args.margin_mode,
        working_type=args.working_type,
        mode="demo",
        max_signal_age_sec=args.max_signal_age_sec,
        dry_run=bool(args.dry_run or args.status),
    )

    run_dir = Path(args.run_dir) if args.run_dir else None
    executor = BinanceDemoExecutor(api_key, secret)

    if args.status:
        rules_map = executor.fetch_symbol_rules(cfg.symbols)
        snapshot = executor.fetch_snapshot(cfg.symbols)
        engine = LiveEngine(cfg, executor, run_dir=run_dir)
        now_ts = (
            pd.Timestamp(snapshot.server_time_ms, unit="ms", tz="UTC")
            if snapshot.server_time_ms
            else pd.Timestamp.now(tz="UTC")
        )
        issues = engine.reconcile(snapshot, rules_map, now_ts)
        _print_summary(engine, snapshot, 0)
        print("  Reconcile    :", " | ".join(issues) if issues else "OK")
        return 0

    discover()
    strategy_cls = get(cfg.strategy)

    if args.once:
        return _run_once(
            cfg,
            strategy_cls,
            executor,
            run_dir=run_dir,
            setup_account=bool(args.setup_account),
        )

    tf_sec = int(pd.Timedelta(cfg.timeframe.replace("m", "min")).total_seconds())
    first_cycle = True
    print(f"Binance Demo Trading loop started ({cfg.session_id}, {cfg.timeframe}, dry_run={cfg.dry_run})...")
    while True:
        try:
            _run_once(
                cfg,
                strategy_cls,
                executor,
                run_dir=run_dir,
                setup_account=bool(args.setup_account and first_cycle),
            )
            first_cycle = False
        except Exception as exc:
            print(f"[ERROR] Demo cycle failed ({exc}); retrying on next bar close.", flush=True)
        try:
            now_s = executor.fetch_server_time_ms() / 1000.0
        except Exception:
            now_s = time.time()
        next_close = ((int(now_s) // tf_sec) + 1) * tf_sec + 15
        sleep_s = max(5.0, next_close - now_s)
        print(f"Waiting {sleep_s:.0f}s until next bar close...", flush=True)
        time.sleep(sleep_s)


if __name__ == "__main__":
    raise SystemExit(run())
