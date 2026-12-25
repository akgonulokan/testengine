from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse  # noqa: E402
import json  # noqa: E402
from collections import Counter  # noqa: E402
from dataclasses import asdict, fields  # noqa: E402
from datetime import datetime, timezone  # noqa: E402

import pandas as pd  # noqa: E402

from src.config import PERIODS, RUNS_ROOT, SNAPSHOT_ID, Period  # noqa: E402
from src.data.manifest import code_hash  # noqa: E402
from src.data.snapshot import load_snapshot  # noqa: E402
from src.engine.accounting import Trade  # noqa: E402
from src.pipeline import config_from_snapshot, run_portfolio_backtest  # noqa: E402
from src.strategies.registry import discover, get, list_strategies  # noqa: E402
from src.validation import DataValidationError  # noqa: E402

TRADE_COLUMNS = [f.name for f in fields(Trade)]
REJECTION_COLUMNS = ["time", "symbol", "direction", "reason", "detail"]


def _print_strategies() -> None:
    names = list_strategies()
    if not names:
        print(
            "src/strategies altında kayıtlı strateji yok. "
            "Yeni strateji eklemek için README.md 'Strateji ekleme' bölümüne bakın."
        )
        return
    print("Kayıtlı stratejiler:")
    for name in names:
        print(f"  - {name}")
    print("Kullanım: --strategy <ad> [--period IS | --start YYYY-MM-DD --end YYYY-MM-DD]")


def _resolve_period(args) -> Period:
    has_custom = args.start is not None or args.end is not None
    if args.period is not None and has_custom:
        raise ValueError("--period ile --start/--end birlikte verilemez.")
    if has_custom:
        if not (args.start and args.end):
            raise ValueError("--start ve --end birlikte verilmelidir.")
        start_ts = pd.Timestamp(args.start, tz="UTC")
        end_ts = pd.Timestamp(args.end, tz="UTC")
        if not start_ts < end_ts:
            raise ValueError(
                f"--start < --end olmalı ({args.start} >= {args.end})."
            )
        return Period("CUSTOM", args.start, args.end)
    label = args.period or "IS"
    return PERIODS[label]


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Portföy backtest koşusu.")
    parser.add_argument("--strategy", default=None, help="Kayıtlı strateji adı.")
    parser.add_argument(
        "--list",
        action="store_true",
        help="Kayıtlı stratejileri listele ve çık.",
    )
    parser.add_argument(
        "--params",
        default="{}",
        help="Strateji parametre override'ları (JSON nesnesi).",
    )
    parser.add_argument(
        "--period",
        default=None,
        choices=sorted(PERIODS),
        help="Önceden tanımlı dönem etiketi (varsayılan: IS).",
    )
    parser.add_argument("--start", default=None, help="Özel dönem başlangıcı (UTC ISO).")
    parser.add_argument("--end", default=None, help="Özel dönem bitişi (UTC ISO, hariç).")
    parser.add_argument(
        "--trailing-atr",
        type=float,
        default=None,
        help="Motor trailing stop ATR çarpanı (varsayılan: src/config.py).",
    )
    parser.add_argument("--init-cash", type=float, default=None, help="Başlangıç sermayesi (USD).")
    parser.add_argument("--risk-pct", type=float, default=None, help="İşlem başına risk oranı.")
    parser.add_argument("--per-symbol-cap", type=float, default=None, help="Sembol notional / equity tavanı.")
    parser.add_argument("--gross-cap", type=float, default=None, help="Toplam gross notional / equity tavanı.")
    parser.add_argument("--fixed-notional", type=float, default=None, help="Sabit pozisyon notional tutarı (USD).")
    parser.add_argument("--tp-pct", type=float, default=None, help="Sabit yüzde take-profit (ör. 0.006 = %%0.60).")
    parser.add_argument("--tp-atr", type=float, default=None, help="ATR çarpanı bazlı take-profit (ör. 9.0).")
    parser.add_argument(
        "--no-trailing",
        action="store_true",
        help="Trailing stop güncellemesini kapat (ilk stop sabit kalır).",
    )
    parser.add_argument(
        "--reverse-mode",
        choices=["none", "close", "flip"],
        default=None,
        help="Ters sinyal davranışı: none (reddet), close (kapat), flip (kapat ve ters aç).",
    )
    parser.add_argument(
        "--cost-profile",
        choices=["conservative", "realistic"],
        default=None,
        help="Maliyet profili: conservative (varsayılan) veya realistic (Binance USD-M kalibreli).",
    )
    parser.add_argument("--half-spread-pct", type=float, default=None, help="Özel yarı-spread oranı.")
    parser.add_argument("--impact-coef", type=float, default=None, help="Özel market impact katsayısı.")
    parser.add_argument("--max-participation", type=float, default=None, help="Özel bar hacmi katılım tavanı.")
    parser.add_argument(
        "--initial-stop-atr",
        type=float,
        default=None,
        help="İlk giriş stop-loss ATR çarpanı (belirtilmezse --trailing-atr kullanılır).",
    )
    parser.add_argument(
        "--use-strategy-exit",
        action="store_true",
        help="Stratejinin exit_long_sig / exit_short_sig çıkış sinyallerini etkinleştir.",
    )
    parser.add_argument("--max-concurrent", type=int, default=None, help="Maksimum eşzamanlı pozisyon sayısı.")
    parser.add_argument("--max-same-direction", type=int, default=None, help="Aynı yönde maksimum pozisyon sayısı.")
    parser.add_argument("--daily-max-loss-pct", type=float, default=None, help="Günlük maksimum zarar oranı.")
    parser.add_argument("--min-adv-usd", type=float, default=None, help="Minimum 20g medyan günlük hacim USD.")
    parser.add_argument("--max-bar-range-pct", type=float, default=None, help="Önceki bar max (high-low)/open eşiği.")
    parser.add_argument("--max-adverse-funding", type=float, default=None, help="Yön aleyhine max funding oranı.")
    parser.add_argument("--htf-ema-period", type=int, default=None, help="Üst trend giriş filtresi EMA periyodu.")
    parser.add_argument("--symbols", nargs="*", default=None)
    parser.add_argument("--snapshot-id", default=SNAPSHOT_ID)
    parser.add_argument("--snapshot-root", default=None)
    parser.add_argument("--out", default=None, help="Çıktı kök dizini (varsayılan: runs/).")
    args = parser.parse_args(argv)

    discover()

    if args.list or not args.strategy:
        _print_strategies()
        return 1

    try:
        strategy_cls = get(args.strategy)
    except KeyError as exc:
        print(f"HATA: {exc}")
        return 2

    try:
        raw_params = json.loads(args.params)
    except json.JSONDecodeError as exc:
        print(f"HATA: --params geçerli JSON değil: {exc}")
        return 2
    if not isinstance(raw_params, dict):
        print("HATA: --params bir JSON nesnesi olmalı.")
        return 2

    allowed_params = {f.name for f in fields(strategy_cls.params_cls)}
    unknown_params = sorted(set(raw_params) - allowed_params)
    if unknown_params:
        print(
            f"HATA: bilinmeyen parametre(ler): {unknown_params}. "
            f"İzin verilenler: {sorted(allowed_params)}"
        )
        return 2

    try:
        params = strategy_cls.params_cls(**raw_params)
    except TypeError as exc:
        print(f"HATA: parametreler oluşturulamadı: {exc}")
        return 2

    try:
        period = _resolve_period(args)
    except ValueError as exc:
        print(f"HATA: {exc}")
        return 2

    try:
        snapshot = load_snapshot(
            args.snapshot_id,
            root=Path(args.snapshot_root) if args.snapshot_root else None,
        )
    except Exception as exc:
        print(f"HATA: snapshot yüklenemedi: {exc}")
        return 2

    try:
        cfg = config_from_snapshot(
            snapshot,
            trailing_atr_mult=args.trailing_atr,
            init_cash=args.init_cash,
            risk_pct=args.risk_pct,
            per_symbol_cap=args.per_symbol_cap,
            gross_cap=args.gross_cap,
            fixed_notional=args.fixed_notional,
            take_profit_pct=args.tp_pct,
            tp_atr_mult=args.tp_atr,
            enable_trailing=(False if args.no_trailing else None),
            reverse_mode=args.reverse_mode,
            cost_profile=args.cost_profile,
            half_spread_pct=args.half_spread_pct,
            impact_coef=args.impact_coef,
            max_participation=args.max_participation,
            initial_stop_atr_mult=args.initial_stop_atr,
            use_strategy_exit=(True if args.use_strategy_exit else None),
            max_concurrent=args.max_concurrent,
            max_same_direction=args.max_same_direction,
            daily_max_loss_pct=args.daily_max_loss_pct,
            min_adv_quote=args.min_adv_usd,
            max_bar_range_pct=args.max_bar_range_pct,
            max_adverse_funding_rate=args.max_adverse_funding,
            htf_ema_period=args.htf_ema_period,
        )
    except ValueError as exc:
        print(f"HATA: {exc}")
        return 2

    print(f"Snapshot : {args.snapshot_id} ({len(snapshot.symbols)} sembol)")
    print(f"Strateji : {args.strategy}")
    print(f"Params   : {params}")
    print(f"Dönem    : {period.label} [{period.start} -> {period.end})")
    print(f"Trailing : {cfg.trailing_atr_mult}")
    print(f"Semboller: {args.symbols or snapshot.symbols}")

    try:
        result = run_portfolio_backtest(
            snapshot,
            strategy_cls,
            params,
            period,
            symbols=args.symbols,
            config=cfg,
        )
    except (DataValidationError, ValueError) as exc:
        print(f"HATA: {exc}")
        return 2

    metrics = result.metrics
    reason_counts = dict(Counter(r["reason"] for r in result.rejections))
    print("\n--- METRİKLER ---")
    print(
        f"  işlem                : {metrics['n']} "
        f"(L={metrics['n_long']} S={metrics['n_short']})"
    )
    print(f"  getiri               : {metrics['return_pct']:+.2f}%")
    print(f"  final equity         : {metrics['final_equity']:.2f}")
    print(f"  max drawdown         : {metrics['maxdd_pct']:.2f}%")
    print(f"  sharpe (günlük)      : {metrics['sharpe_daily']}")
    print(f"  sortino (günlük)     : {metrics['sortino_daily']}")
    print(f"  calmar               : {metrics['calmar']}")
    print(f"  cagr                 : {metrics['cagr']}")
    print(f"  profit factor        : {metrics['profit_factor']}")
    print(f"  turnover             : {metrics['turnover']:.2f}x/yıl")
    print(f"  time in market       : {metrics['time_in_market'] * 100:.1f}%")
    print(f"  max gross            : {result.max_gross_ratio:.2f}x")
    print(f"  max symbol           : {result.max_symbol_ratio:.2f}x")
    print(f"  likidasyon           : {result.liquidations}")
    print(f"  iflas açığı          : {result.bankruptcy_shortfall:.2f}")
    print(f"  günlük limit günleri : {result.daily_limit_days}")
    print(f"  reddedilen sinyal    : {len(result.rejections)}")
    print(f"  muhasebe hatası      : {result.equity_identity_error:.2e}")
    if reason_counts:
        print(f"  red dağılımı         : {reason_counts}")

    now_utc = datetime.now(timezone.utc)
    chash = code_hash()
    run_id = (
        f"{now_utc:%Y%m%dT%H%M%S%f}_{args.strategy}_{period.label}_{chash[:8]}"
    )
    out_root = Path(args.out) if args.out else RUNS_ROOT
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    selected_symbols = args.symbols or snapshot.symbols
    snapshot_hashes = {
        s: {
            "ohlcv_sha256": snapshot.manifest["symbols"][s]["sha256"],
            "funding_sha256": snapshot.manifest["symbols"][s]["funding_sha256"],
        }
        for s in selected_symbols
        if s in snapshot.manifest["symbols"]
    }

    run_payload = {
        "run_id": run_id,
        "timestamp_utc": now_utc.isoformat(),
        "strategy": args.strategy,
        "params": {f.name: getattr(params, f.name) for f in fields(params)},
        "period": {
            "label": period.label,
            "start": period.start,
            "end": period.end,
        },
        "snapshot_id": args.snapshot_id,
        "snapshot_hashes": snapshot_hashes,
        "code_hash": chash,
        "portfolio_config": asdict(cfg),
        "metrics": metrics,
        "equity_identity_error": result.equity_identity_error,
        "max_gross_ratio": result.max_gross_ratio,
        "max_symbol_ratio": result.max_symbol_ratio,
    }
    (run_dir / "run.json").write_text(
        json.dumps(run_payload, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )

    trades_df = (
        result.trades_frame()
        if result.trades
        else pd.DataFrame(columns=TRADE_COLUMNS)
    )
    trades_df.to_csv(run_dir / "trades.csv", index=False)

    equity_df = pd.DataFrame(
        {
            "equity": result.equity,
            "in_market": result.in_market,
            "positions_count": result.positions_count,
        },
        index=result.equity.index,
    )
    equity_df.to_csv(run_dir / "equity.csv", index_label="timestamp")

    rejections_df = (
        pd.DataFrame(result.rejections, columns=REJECTION_COLUMNS)
        if result.rejections
        else pd.DataFrame(columns=REJECTION_COLUMNS)
    )
    rejections_df.to_csv(run_dir / "rejections.csv", index=False)

    print(f"\nrun_id   : {run_id}")
    print(f"run_dir  : {run_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
