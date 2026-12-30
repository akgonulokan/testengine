from __future__ import annotations

import argparse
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
    Period,
)
from src.data.snapshot import load_snapshot  # noqa: E402
from src.engine.portfolio import PortfolioEngine  # noqa: E402
from src.paper.runner import PaperConfig, PaperEngine  # noqa: E402
from src.pipeline import load_symbol_data  # noqa: E402
from src.runtime import build_validated_features, fetch_live_binance_data, session_lock  # noqa: E402
from src.strategies.registry import discover, get  # noqa: E402


def _print_summary(engine: PaperEngine, last_closes: dict[str, float], processed: int) -> None:
    st = engine.state
    equity = engine.acct.equity(last_closes) if last_closes else st.last_equity
    dd_pct = ((equity / st.peak_equity) - 1.0) * 100.0 if st.peak_equity > 0 else 0.0
    print(f"\n=== PAPER SESSION: {engine.paper_cfg.session_id} ===")
    print(f"  Strategy     : {engine.paper_cfg.strategy} ({engine.paper_cfg.timeframe})")
    print(f"  Bars proc.   : +{processed} (total {st.bars_processed}, last={st.last_bar_time})")
    print(f"  Cash / Eq.   : ${engine.acct.cash:,.2f} / ${equity:,.2f} (Peak=${st.peak_equity:,.2f}, DD={dd_pct:.2f}%)")
    print(f"  Kill-Switch  : {'ACTIVE' if st.kill_switch_active else 'Normal'} (limit=-{(engine.paper_cfg.max_dd_stop or 0)*100:.1f}%)")
    print(f"  Open Pos.    : {engine.acct.count()}")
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
    with session_lock(base_cfg.session_id, PROJECT_ROOT / "paper_runs", run_dir=run_dir):
        min_warmup = max(250, (base_cfg.htf_ema_period or 0) + 50)
        ohlcv_map, funding_map, meta_map, mmr_map, _live_prices, _now_ms = fetch_live_binance_data(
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
        data = build_validated_features(strategy_cls, ohlcv_map, funding_map)
        engine = PaperEngine(cfg, run_dir=run_dir)
        processed = engine.process_series(data, start_from_now=not args.replay_warmup)
        last_closes = {sym: float(data[sym].frame["close"].iloc[-1]) for sym in data}
        _print_summary(engine, last_closes, processed)
        return 0


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live and offline paper trading CLI.")
    parser.add_argument("--session", required=True, help="Paper session ID (paper_runs/<session>/).")
    parser.add_argument("--strategy", required=True, help="Registered strategy name.")
    parser.add_argument("--timeframe", default="4h", help="Timeframe (default: 4h).")
    parser.add_argument("--symbols", nargs="*", default=list(SYMBOLS), help="Symbols.")
    parser.add_argument("--init-cash", type=float, default=10000.0, help="Initial capital.")
    parser.add_argument("--risk-pct", type=float, default=RISK_PCT, help="Risk fraction per trade.")
    parser.add_argument("--trailing-atr", type=float, default=TRAILING_ATR_MULT, help="Trailing stop ATR multiplier.")
    parser.add_argument("--initial-stop-atr", type=float, default=None, help="Initial stop ATR multiplier.")
    parser.add_argument("--reverse-mode", choices=["none", "close", "flip"], default="none")
    parser.add_argument("--cost-profile", choices=["realistic", "conservative"], default="realistic")
    parser.add_argument("--max-dd-stop", type=float, default=0.125, help="MaxDD kill-switch threshold (e.g. 0.125).")
    parser.add_argument("--warmup-bars", type=int, default=1000, help="Historical bars fetched in live mode.")
    parser.add_argument("--max-concurrent", type=int, default=MAX_CONCURRENT_POSITIONS, help="Maximum concurrent positions.")
    parser.add_argument("--max-same-direction", type=int, default=MAX_SAME_DIRECTION, help="Maximum positions in the same direction.")
    parser.add_argument("--gross-cap", type=float, default=GROSS_CAP, help="Portfolio gross notional/equity cap.")
    parser.add_argument("--per-symbol-cap", type=float, default=PER_SYMBOL_CAP, help="Per-symbol notional/equity cap.")
    parser.add_argument("--min-adv-usd", type=float, default=None, help="Minimum 20d median daily volume in USD.")
    parser.add_argument("--max-bar-range-pct", type=float, default=None, help="Max prior bar (high-low)/open ratio.")
    parser.add_argument("--max-adverse-funding", type=float, default=None, help="Max adverse 8h funding rate.")
    parser.add_argument("--htf-ema-period", type=int, default=None, help="Higher-timeframe EMA entry filter period.")
    parser.add_argument("--fixed-notional", type=float, default=None, help="Fixed position notional (USD).")
    parser.add_argument("--tp-pct", type=float, default=None, help="Fixed percentage take-profit.")
    parser.add_argument("--tp-atr", type=float, default=None, help="ATR-multiple take-profit.")
    parser.add_argument("--no-trailing", action="store_true", help="Disable trailing stop updates.")
    parser.add_argument("--use-strategy-exit", action="store_true", help="Enable strategy exit signals.")
    parser.add_argument("--daily-max-loss-pct", type=float, default=None, help="Daily maximum loss fraction.")
    parser.add_argument("--run-dir", default=None, help="Custom session directory (default: paper_runs/<session>).")

    mode_grp = parser.add_mutually_exclusive_group(required=True)
    mode_grp.add_argument("--replay-snapshot", default=None, help="Replay offline from snapshot ID.")
    mode_grp.add_argument("--once", action="store_true", help="Run once against live Binance market data.")
    mode_grp.add_argument("--loop", action="store_true", help="Run continuously on every bar close.")

    parser.add_argument("--snapshot-root", default=None, help="Custom snapshot root directory (optional).")
    parser.add_argument("--start", default=None, help="Replay start timestamp (UTC).")
    parser.add_argument("--end", default=None, help="Replay end timestamp (UTC, exclusive).")
    parser.add_argument("--verify-parity", action="store_true", help="Verify PortfolioEngine parity after replay.")
    parser.add_argument(
        "--replay-warmup",
        action="store_true",
        help="Simulate warmup history on initial live run (default: anchor to newly closing bars only).",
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
                f"[WARN] Replay uses snapshot timeframe ({snap.timeframe}); "
                f"ignoring --timeframe={args.timeframe}."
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
                raise ValueError("--verify-parity requires both --start and --end.")
            p_cfg = cfg.to_portfolio_config()
            bt_res = PortfolioEngine(p_cfg).run(data, period=Period("PARITY", args.start, args.end))
            bt_non_eod = [t for t in bt_res.trades if t.reason != "EOD"]
            if len(engine.trades) != len(bt_non_eod):
                raise RuntimeError(
                    f"Trade count mismatch: paper={len(engine.trades)} vs bt={len(bt_non_eod)}"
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
                    raise RuntimeError(f"Trade#{idx_t} metadata mismatch: paper={pt} vs bt={bt}")
                for fname in ("qty", "entry_price", "exit_price", "gross_pnl", "fee", "funding", "net_pnl"):
                    if abs(getattr(pt, fname) - getattr(bt, fname)) >= 1e-8:
                        raise RuntimeError(
                            f"Trade#{idx_t} ({pt.symbol}) {fname} mismatch: "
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
                    f"End-of-period equity mismatch: paper={paper_eq:.6f} vs bt={bt_eq_before_eod:.6f}"
                )
            print(
                f"  PARITY OK    : {len(engine.trades)} closed trades matched | "
                f"Paper Eq=${paper_eq:,.2f} (BT pre-EOD=${bt_eq_before_eod:,.2f})"
            )
        return 0

    if args.once:
        return _run_once_live(args, base_cfg, strategy_cls)

    tf_sec = int(pd.Timedelta(base_cfg.timeframe.replace("m", "min")).total_seconds())
    print(f"Paper trading loop started ({base_cfg.session_id}, {base_cfg.timeframe})...")
    while True:
        try:
            _run_once_live(args, base_cfg, strategy_cls)
        except Exception as exc:
            print(f"[ERROR] Live cycle failed ({exc}); retrying on next bar close.", flush=True)
        now_s = time.time()
        next_close = ((int(now_s) // tf_sec) + 1) * tf_sec + 10
        sleep_s = max(5.0, next_close - now_s)
        print(f"Waiting {sleep_s:.0f}s until next bar close...")
        time.sleep(sleep_s)


if __name__ == "__main__":
    raise SystemExit(run())
