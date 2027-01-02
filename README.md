# testengine

Multi symbol backtest, paper trading, and demo execution engine for Binance USD-M perpetual futures.

Signals generated on bar `i - 1` fill at `open[i]` with half spread, square root market impact, tick/step rounding, taker fees, and historical funding rates. `PortfolioEngine` (backtest) and `PaperEngine` (stateful runner) share the same fill, margin, and accounting code and can be checked for exact trade level parity with `--verify-parity`.

## Setup

```bash
pip install -r requirements.txt
pytest
```

Or with Docker:

```bash
docker build -t testengine .
docker run --rm testengine
```

To persist snapshots or open the dashboard from Docker:

```bash
docker run --rm -v "$(pwd)/data:/app/data" testengine python scripts/build_snapshot.py --snapshot-id 2021-2026-4h --timeframe 4h --start 2021-11-01 --end 2026-11-01
docker run --rm -p 127.0.0.1:8501:8501 -v "$(pwd)/paper_runs:/app/paper_runs" testengine python scripts/paper_dashboard.py --session live-4h --host 0.0.0.0 --port 8501
```

## Usage

Download an OHLCV + funding snapshot (Parquet + SHA-256 manifest):

```bash
python scripts/build_snapshot.py --snapshot-id 2021-2026-4h --timeframe 4h --start 2021-11-01 --end 2026-11-01
```

Run a backtest (using the built-in `ema_cross` baseline example strategy, or any custom strategy registered under `src/strategies/`):

```bash
python scripts/run_backtest.py --snapshot-id 2021-2026-4h --strategy ema_cross --period FULL --cost-profile realistic
```

Replay a snapshot through the paper engine and check parity against the backtest engine:

```bash
python scripts/run_paper.py --session replay-check --replay-snapshot 2021-2026-4h --strategy ema_cross --start 2026-01-01 --end 2026-11-01 --verify-parity
```

Poll closed Binance USD-M candles once and open the local chart view:

```bash
python scripts/run_paper.py --session live-4h --strategy ema_cross --timeframe 4h --once
python scripts/paper_dashboard.py --session live-4h --port 8501
```

Check or run the Binance Demo Trading executor (requires `BINANCE_DEMO_KEY` and `BINANCE_DEMO_SECRET` in `.env` or environment):

```bash
python scripts/run_live.py --session demo-4h --strategy ema_cross --status
python scripts/run_live.py --session demo-4h --strategy ema_cross --once --dry-run
```

## Notes

- `ema_cross` (`src/strategies/ema_cross.py`) is a minimal baseline example strategy included to verify the engine end-to-end, not a live trading recommendation.
- Strategies live in `src/strategies/`, register via `@register`, and add `atr`, `adv_quote`, `long_sig`, `short_sig` without modifying input OHLCV columns. Prefix truncation checks run automatically on load to catch lookahead bugs.
- Bar execution order: UTC day rollover, funding at `open[i]`, signal exits, new entries, cross margin liquidation check, stop loss / take profit, trailing stop update at `close[i]`, and ledger identity check (`equity == cash + unrealized`).
- Paper state is persisted atomically in `paper_runs/<session>/state.json`; CSV logs flush only after a bar commits.
- Demo execution reads market data from public Binance USD-M endpoints (`fapi.binance.com`) and sends orders to Binance Demo Trading (`demo-fapi.binance.com`) with One-Way Mode, deterministic `clientOrderId`, algo `STOP_MARKET` protection, and exchange reconciliation.
- Margin checks use a flat per symbol maintenance margin rate stressed at bar extremes (`low` for longs, `high` for shorts). Tiered exchange brackets, mark price divergence, and live queue priority are not modeled.

## License

[MIT](LICENSE)
