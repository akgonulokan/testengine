from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass, field, fields
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DAILY_MAX_LOSS_PCT,
    GROSS_CAP,
    MAINTENANCE_MARGIN_RATE,
    MAX_CONCURRENT_POSITIONS,
    MAX_SAME_DIRECTION,
    PER_SYMBOL_CAP,
)
from src.engine.accounting import Account, AccountingError, Trade
from src.engine.fills import FillConfig, FillModel, OrderRejected
from src.engine.margin import maintenance_margin, portfolio_liquidated
from src.engine.portfolio import PortfolioConfig, SymbolData, _align_funding, _last_known_funding_series
from src.engine.position import Position

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SAFE_SESSION_RE = re.compile(r"^[A-Za-z0-9._-]+$")
TRADE_COLUMNS = [f.name for f in fields(Trade)]
EQUITY_COLUMNS = ["timestamp", "equity", "cash", "in_market", "positions_count", "peak_equity", "drawdown_pct"]


@dataclass(frozen=True)
class PaperConfig:
    session_id: str
    strategy: str = "kama_start_v2"
    timeframe: str = "4h"
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
    init_cash: float = 10000.0
    risk_pct: float = 0.01
    trailing_atr_mult: float = 6.0
    initial_stop_atr_mult: float | None = None
    reverse_mode: str = "none"
    cost_profile: str = "realistic"
    take_profit_pct: float | None = None
    tp_atr_mult: float | None = None
    enable_trailing: bool = True
    use_strategy_exit: bool = False
    max_dd_stop: float | None = 0.125
    warmup_bars: int = 1000
    max_concurrent: int = MAX_CONCURRENT_POSITIONS
    max_same_direction: int = MAX_SAME_DIRECTION
    gross_cap: float = GROSS_CAP
    per_symbol_cap: float = PER_SYMBOL_CAP
    daily_max_loss_pct: float = DAILY_MAX_LOSS_PCT
    min_adv_quote: float | None = None
    max_bar_range_pct: float | None = None
    max_adverse_funding_rate: float | None = None
    htf_ema_period: int | None = None
    fixed_notional: float | None = None
    mmr_map: dict[str, float] = field(default_factory=lambda: dict(MAINTENANCE_MARGIN_RATE))
    symbol_meta: dict[str, dict] = field(default_factory=dict)

    def to_portfolio_config(self) -> PortfolioConfig:
        if self.cost_profile == "realistic":
            fill = FillConfig(
                commission_pct=0.0004,
                half_spread_pct=0.00015,
                impact_coef=0.015,
                max_participation=0.10,
            )
        elif self.cost_profile == "conservative":
            fill = FillConfig()
        else:
            raise ValueError("cost_profile 'realistic' veya 'conservative' olmalı.")

        return PortfolioConfig(
            init_cash=float(self.init_cash),
            risk_pct=float(self.risk_pct),
            trailing_atr_mult=float(self.trailing_atr_mult),
            initial_stop_atr_mult=self.initial_stop_atr_mult,
            max_concurrent=self.max_concurrent,
            max_same_direction=self.max_same_direction,
            gross_cap=self.gross_cap,
            per_symbol_cap=self.per_symbol_cap,
            daily_max_loss_pct=self.daily_max_loss_pct,
            mmr_map=dict(self.mmr_map),
            symbol_meta={k: dict(v) for k, v in self.symbol_meta.items()},
            fill=fill,
            take_profit_pct=self.take_profit_pct,
            tp_atr_mult=self.tp_atr_mult,
            enable_trailing=self.enable_trailing,
            reverse_mode=self.reverse_mode,
            use_strategy_exit=self.use_strategy_exit,
            min_adv_quote=self.min_adv_quote,
            max_bar_range_pct=self.max_bar_range_pct,
            max_adverse_funding_rate=self.max_adverse_funding_rate,
            htf_ema_period=self.htf_ema_period,
            fixed_notional=self.fixed_notional,
        )


@dataclass
class PaperState:
    cash: float
    positions: dict[str, Position] = field(default_factory=dict)
    last_bar_time: pd.Timestamp | None = None
    current_day: date | None = None
    day_start_equity: float = 10000.0
    last_equity: float = 10000.0
    peak_equity: float = 10000.0
    daily_locked: bool = False
    kill_switch_active: bool = False
    realized_net_sum: float = 0.0
    bankruptcy_shortfall: float = 0.0
    daily_limit_days: int = 0
    liquidations: int = 0
    bars_processed: int = 0
    meta: dict | None = None

    def to_dict(self) -> dict:
        return {
            "cash": float(self.cash),
            "positions": {
                sym: {
                    "symbol": p.symbol,
                    "direction": int(p.direction),
                    "qty": float(p.qty),
                    "entry_price": float(p.entry_price),
                    "entry_time": p.entry_time.isoformat(),
                    "stop_price": float(p.stop_price),
                    "funding_acc": float(p.funding_acc),
                    "entry_fee": float(p.entry_fee),
                    "bars_held": int(p.bars_held),
                    "tp_price": float(p.tp_price) if p.tp_price is not None else None,
                }
                for sym, p in sorted(self.positions.items())
            },
            "last_bar_time": self.last_bar_time.isoformat() if self.last_bar_time is not None else None,
            "current_day": self.current_day.isoformat() if self.current_day is not None else None,
            "day_start_equity": float(self.day_start_equity),
            "last_equity": float(self.last_equity),
            "peak_equity": float(self.peak_equity),
            "daily_locked": bool(self.daily_locked),
            "kill_switch_active": bool(self.kill_switch_active),
            "realized_net_sum": float(self.realized_net_sum),
            "bankruptcy_shortfall": float(self.bankruptcy_shortfall),
            "daily_limit_days": int(self.daily_limit_days),
            "liquidations": int(self.liquidations),
            "bars_processed": int(self.bars_processed),
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> PaperState:
        positions: dict[str, Position] = {}
        for sym, raw in (payload.get("positions") or {}).items():
            positions[sym] = Position(
                symbol=str(raw["symbol"]),
                direction=int(raw["direction"]),
                qty=float(raw["qty"]),
                entry_price=float(raw["entry_price"]),
                entry_time=pd.Timestamp(raw["entry_time"]),
                stop_price=float(raw["stop_price"]),
                funding_acc=float(raw.get("funding_acc", 0.0)),
                entry_fee=float(raw.get("entry_fee", 0.0)),
                bars_held=int(raw.get("bars_held", 0)),
                tp_price=float(raw["tp_price"]) if raw.get("tp_price") is not None else None,
            )
        last_bt = payload.get("last_bar_time")
        cur_day = payload.get("current_day")
        return cls(
            cash=float(payload["cash"]),
            positions=positions,
            last_bar_time=pd.Timestamp(last_bt) if last_bt else None,
            current_day=date.fromisoformat(cur_day) if cur_day else None,
            day_start_equity=float(payload["day_start_equity"]),
            last_equity=float(payload["last_equity"]),
            peak_equity=float(payload["peak_equity"]),
            daily_locked=bool(payload.get("daily_locked", False)),
            kill_switch_active=bool(payload.get("kill_switch_active", False)),
            realized_net_sum=float(payload.get("realized_net_sum", 0.0)),
            bankruptcy_shortfall=float(payload.get("bankruptcy_shortfall", 0.0)),
            daily_limit_days=int(payload.get("daily_limit_days", 0)),
            liquidations=int(payload.get("liquidations", 0)),
            bars_processed=int(payload.get("bars_processed", 0)),
            meta=payload.get("meta"),
        )


class PaperEngine:

    def __init__(
        self,
        paper_cfg: PaperConfig,
        portfolio_cfg: PortfolioConfig | None = None,
        run_dir: Path | None = None,
    ) -> None:
        self.paper_cfg = paper_cfg
        self.cfg = portfolio_cfg if portfolio_cfg is not None else paper_cfg.to_portfolio_config()
        self.fill_model = FillModel(self.cfg.fill)
        if run_dir is not None:
            self.run_dir = Path(run_dir)
        else:
            sid = paper_cfg.session_id
            if not sid or ".." in sid or not _SAFE_SESSION_RE.match(sid):
                raise ValueError(f"Geçersiz session_id: {sid!r}")
            base = (PROJECT_ROOT / "paper_runs").resolve()
            self.run_dir = (base / sid).resolve()
            self.run_dir.relative_to(base)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.state_path = self.run_dir / "state.json"
        self.trades_path = self.run_dir / "trades.csv"
        self.equity_path = self.run_dir / "equity.csv"
        self.events_path = self.run_dir / "events.log"

        self.state = self._load_or_init_state()
        self.acct = Account(cash=self.state.cash, positions=dict(self.state.positions))
        self.trades: list[Trade] = []
        self.rejections: list[dict] = []
        self._buffering: bool = False
        self._pending_trades: list[Trade] = []
        self._pending_events: list[tuple[pd.Timestamp, str]] = []
        self._pending_equity: list[tuple[pd.Timestamp, float, float, int, int, float, float]] = []

    def _load_or_init_state(self) -> PaperState:
        expected_meta = {
            "init_cash": float(self.cfg.init_cash),
            "strategy": str(self.paper_cfg.strategy),
            "timeframe": str(self.paper_cfg.timeframe),
            "risk_pct": float(self.paper_cfg.risk_pct),
            "trailing_atr_mult": float(self.paper_cfg.trailing_atr_mult),
            "initial_stop_atr_mult": float(self.cfg.initial_stop_atr_mult) if self.cfg.initial_stop_atr_mult is not None else None,
            "reverse_mode": str(self.cfg.reverse_mode),
            "cost_profile": str(self.paper_cfg.cost_profile),
            "take_profit_pct": float(self.cfg.take_profit_pct) if self.cfg.take_profit_pct is not None else None,
            "tp_atr_mult": float(self.cfg.tp_atr_mult) if self.cfg.tp_atr_mult is not None else None,
            "enable_trailing": bool(self.cfg.enable_trailing),
            "use_strategy_exit": bool(self.cfg.use_strategy_exit),
            "gross_cap": float(self.paper_cfg.gross_cap),
            "per_symbol_cap": float(self.paper_cfg.per_symbol_cap),
            "max_concurrent": int(self.paper_cfg.max_concurrent),
            "max_same_direction": int(self.paper_cfg.max_same_direction),
            "daily_max_loss_pct": float(self.cfg.daily_max_loss_pct),
            "max_dd_stop": float(self.paper_cfg.max_dd_stop) if self.paper_cfg.max_dd_stop is not None else None,
            "min_adv_quote": float(self.cfg.min_adv_quote) if self.cfg.min_adv_quote is not None else None,
            "max_bar_range_pct": float(self.cfg.max_bar_range_pct) if self.cfg.max_bar_range_pct is not None else None,
            "max_adverse_funding_rate": float(self.cfg.max_adverse_funding_rate) if self.cfg.max_adverse_funding_rate is not None else None,
            "htf_ema_period": int(self.paper_cfg.htf_ema_period) if self.paper_cfg.htf_ema_period is not None else None,
            "fixed_notional": float(self.cfg.fixed_notional) if self.cfg.fixed_notional is not None else None,
            "symbols": sorted(self.paper_cfg.symbols),
        }
        if self.state_path.exists():
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            st = PaperState.from_dict(raw)
            if st.meta is not None:
                for key, exp_val in expected_meta.items():
                    if key not in st.meta:
                        continue
                    disk_val = st.meta[key]
                    if isinstance(exp_val, bool) or isinstance(disk_val, bool):
                        mismatch = not (
                            isinstance(disk_val, bool)
                            and isinstance(exp_val, bool)
                            and disk_val is exp_val
                        )
                    elif isinstance(exp_val, float) and isinstance(disk_val, (int, float)):
                        mismatch = abs(float(disk_val) - exp_val) > 1e-6
                    else:
                        mismatch = disk_val != exp_val
                    if mismatch:
                        raise ValueError(
                            f"Oturum meta uyuşmazlığı ({self.paper_cfg.session_id}, alan='{key}'): "
                            f"disk={disk_val!r} != beklenen={exp_val!r}"
                        )
                merged = dict(expected_meta)
                merged.update(st.meta)
                for key, exp_val in expected_meta.items():
                    if key not in st.meta:
                        merged[key] = exp_val
                st.meta = merged
            else:
                st.meta = expected_meta
            return st
        init = float(self.cfg.init_cash)
        return PaperState(
            cash=init,
            day_start_equity=init,
            last_equity=init,
            peak_equity=init,
            meta=expected_meta,
        )

    def save_state(self) -> None:
        self.state.cash = float(self.acct.cash)
        self.state.positions = dict(self.acct.positions)
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(self.state.to_dict(), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        tmp.replace(self.state_path)

    def _append_event(self, t: pd.Timestamp, msg: str) -> None:
        if self._buffering:
            self._pending_events.append((t, msg))
            return
        with open(self.events_path, "a", encoding="utf-8") as fh:
            fh.write(f"[{t.isoformat()}] {msg}\n")

    def _append_trade_csv(self, trade: Trade) -> None:
        if self._buffering:
            self._pending_trades.append(trade)
            return
        write_header = not self.trades_path.exists()
        with open(self.trades_path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=TRADE_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(trade.as_dict())

    def _write_equity_row(
        self,
        t: pd.Timestamp,
        equity: float,
        cash: float,
        in_market: int,
        positions_count: int,
        peak_equity: float,
        dd_pct: float,
    ) -> None:
        write_header = not self.equity_path.exists()
        with open(self.equity_path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=EQUITY_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(
                {
                    "timestamp": t.isoformat(),
                    "equity": f"{equity:.8f}",
                    "cash": f"{cash:.8f}",
                    "in_market": in_market,
                    "positions_count": positions_count,
                    "peak_equity": f"{peak_equity:.8f}",
                    "drawdown_pct": f"{dd_pct:.4f}",
                }
            )

    def _append_equity_csv(
        self,
        t: pd.Timestamp,
        equity: float,
        in_market: int,
        positions_count: int,
    ) -> None:
        dd_pct = ((equity / self.state.peak_equity) - 1.0) * 100.0 if self.state.peak_equity > 0 else 0.0
        if self._buffering:
            self._pending_equity.append(
                (
                    t,
                    float(equity),
                    float(self.acct.cash),
                    int(in_market),
                    int(positions_count),
                    float(self.state.peak_equity),
                    float(dd_pct),
                )
            )
            return
        self._write_equity_row(
            t,
            float(equity),
            float(self.acct.cash),
            int(in_market),
            int(positions_count),
            float(self.state.peak_equity),
            float(dd_pct),
        )

    def _clear_pending_io(self) -> None:
        self._pending_trades.clear()
        self._pending_events.clear()
        self._pending_equity.clear()

    def _flush_pending_io(self) -> None:
        if self._pending_trades:
            write_header = not self.trades_path.exists()
            with open(self.trades_path, "a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=TRADE_COLUMNS)
                if write_header:
                    writer.writeheader()
                for trade in self._pending_trades:
                    writer.writerow(trade.as_dict())
            self._pending_trades.clear()
        if self._pending_events:
            with open(self.events_path, "a", encoding="utf-8") as fh:
                for t, msg in self._pending_events:
                    fh.write(f"[{t.isoformat()}] {msg}\n")
            self._pending_events.clear()
        if self._pending_equity:
            write_header = not self.equity_path.exists()
            with open(self.equity_path, "a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=EQUITY_COLUMNS)
                if write_header:
                    writer.writeheader()
                for t, equity, cash, in_market, positions_count, peak_equity, dd_pct in self._pending_equity:
                    writer.writerow(
                        {
                            "timestamp": t.isoformat(),
                            "equity": f"{equity:.8f}",
                            "cash": f"{cash:.8f}",
                            "in_market": in_market,
                            "positions_count": positions_count,
                            "peak_equity": f"{peak_equity:.8f}",
                            "drawdown_pct": f"{dd_pct:.4f}",
                        }
                    )
            self._pending_equity.clear()

    def process_series(
        self,
        data: dict[str, SymbolData],
        *,
        start: str | None = None,
        end: str | None = None,
        start_from_now: bool = False,
    ) -> int:
        if not data:
            return 0
        symbols = sorted(data)
        index = data[symbols[0]].frame.index
        n_full = len(index)
        bar_delta = index[1] - index[0] if n_full > 1 else pd.Timedelta(hours=4)

        mask = np.ones(n_full, dtype=bool)
        if start is not None:
            mask &= index >= pd.Timestamp(start, tz="UTC")
        if end is not None:
            mask &= index < pd.Timestamp(end, tz="UTC")
        indices = np.flatnonzero(mask)
        if len(indices) == 0:
            return 0

        if start_from_now and self.state.last_bar_time is None:
            anchor_t = index[indices[-1]]
            self.state.last_bar_time = anchor_t
            self.state.current_day = anchor_t.date()
            self.state.day_start_equity = float(self.cfg.init_cash)
            self.state.daily_locked = False
            self.state.last_equity = float(self.cfg.init_cash)
            self.state.peak_equity = float(self.cfg.init_cash)
            self.save_state()
            self._append_equity_csv(anchor_t, float(self.cfg.init_cash), 0, 0)
            self._append_event(
                anchor_t,
                f"INIT session={self.paper_cfg.session_id} cash={self.acct.cash:.2f} warmup_bars={len(indices)}",
            )
            return 0

        first_t = index[indices[0]]
        if (
            start is None
            and self.state.last_bar_time is not None
            and first_t > self.state.last_bar_time + bar_delta
        ):
            raise ValueError(
                f"Veri kopması tespit edildi ({self.paper_cfg.session_id}): "
                f"last_bar_time={self.state.last_bar_time.isoformat()}, "
                f"gelen ilk bar={first_t.isoformat()} "
                f"(beklenen <= {(self.state.last_bar_time + bar_delta).isoformat()}). "
                "Aradaki barları kaçırmamak için --warmup-bars değerini artırın."
            )

        rate_per_bar = {
            s: _align_funding(s, data[s].funding, index, bar_delta)
            for s in symbols
        }
        last_funding = {
            s: _last_known_funding_series(data[s].funding, index)
            for s in symbols
        }
        htf_ema = (
            {
                s: data[s]
                .frame["close"]
                .ewm(span=int(self.cfg.htf_ema_period), adjust=False)
                .mean()
                .to_numpy(dtype=np.float64)
                for s in symbols
            }
            if self.cfg.htf_ema_period is not None
            else None
        )

        processed = 0
        for i in indices:
            t = index[i]
            if self.state.last_bar_time is not None and t <= self.state.last_bar_time:
                continue
            self._buffering = True
            try:
                self._process_single_bar(data, symbols, rate_per_bar, last_funding, int(i), t, htf_ema=htf_ema)
            except Exception:
                self._clear_pending_io()
                self._buffering = False
                raise
            self._buffering = False
            self.save_state()
            self._flush_pending_io()
            processed += 1

        if processed == 0:
            self.save_state()
        return processed

    def _process_single_bar(
        self,
        data: dict[str, SymbolData],
        symbols: list[str],
        rate_per_bar: dict[str, np.ndarray],
        last_funding: dict[str, np.ndarray],
        i: int,
        t: pd.Timestamp,
        *,
        htf_ema: dict[str, np.ndarray] | None = None,
    ) -> None:
        cfg = self.cfg
        acct = self.acct
        st = self.state
        identity_tol = 1e-6 * max(1.0, float(cfg.init_cash))

        day = t.date()
        if st.current_day is None:
            st.current_day = day
            st.day_start_equity = float(cfg.init_cash)
            st.daily_locked = False
        elif day != st.current_day:
            st.current_day = day
            st.day_start_equity = float(st.last_equity)
            st.daily_locked = False

        for symbol in sorted(acct.positions):
            rate = float(rate_per_bar[symbol][i])
            if rate != 0.0:
                acct.apply_funding(symbol, rate, float(data[symbol].frame["open"].iloc[i]))

        closed_on_signal: set[str] = set()
        signal_index = i - 1 - int(cfg.fill.latency_bars)
        if (cfg.use_strategy_exit or cfg.reverse_mode in ("close", "flip")) and acct.positions and signal_index >= 0:
            for symbol in sorted(list(acct.positions)):
                pos = acct.positions[symbol]
                frame = data[symbol].frame
                long_sig = bool(frame["long_sig"].iloc[signal_index])
                short_sig = bool(frame["short_sig"].iloc[signal_index])
                conflict = long_sig and short_sig
                opp = (not conflict) and ((pos.is_long and short_sig) or ((not pos.is_long) and long_sig))
                strat_exit = False
                if cfg.use_strategy_exit:
                    col = "exit_long_sig" if pos.is_long else "exit_short_sig"
                    if col in frame.columns:
                        strat_exit = bool(frame[col].iloc[signal_index])

                reason: str | None = None
                if strat_exit:
                    reason = "STRATEGY_EXIT"
                elif cfg.reverse_mode in ("close", "flip") and opp:
                    reason = "SIGNAL_EXIT"

                if reason is None:
                    continue

                open_ = float(frame["open"].iloc[i])
                tick = cfg.symbol_meta.get(symbol, {}).get("tick_size")
                adv_prev = float(frame["adv_quote"].iloc[i - 1]) if i > 0 else float("nan")
                price = self.fill_model.exit_price(
                    pos.direction, open_, pos.qty * open_, adv_prev, tick_size=tick
                )
                fee = self.fill_model.fee(pos.qty, price)
                trade = acct.close_position(symbol, price, fee, t, reason)
                self._record_closed_trade(trade)
                if reason == "STRATEGY_EXIT":
                    if not (cfg.reverse_mode == "flip" and opp):
                        closed_on_signal.add(symbol)
                elif cfg.reverse_mode == "close":
                    closed_on_signal.add(symbol)

        if signal_index >= 0 and i >= 1:
            self._entries(data, symbols, i, signal_index, t, closed_on_signal, last_funding, htf_ema=htf_ema)

        if acct.positions:
            stress = {
                symbol: float(
                    data[symbol].frame["low"].iloc[i]
                    if pos.is_long
                    else data[symbol].frame["high"].iloc[i]
                )
                for symbol, pos in acct.positions.items()
            }
            stress_equity = acct.equity(stress)
            stress_mm = maintenance_margin(acct.positions, stress, cfg.mmr_map)
            if portfolio_liquidated(stress_equity, stress_mm):
                st.liquidations += 1
                for symbol in sorted(list(acct.positions)):
                    pos = acct.positions[symbol]
                    frame = data[symbol].frame
                    ref = stress[symbol]
                    tick = cfg.symbol_meta.get(symbol, {}).get("tick_size")
                    adv_prev = float(frame["adv_quote"].iloc[i - 1]) if i > 0 else float("nan")
                    price = self.fill_model.exit_price(
                        pos.direction, ref, pos.qty * ref, adv_prev, tick_size=tick
                    )
                    fee = self.fill_model.fee(pos.qty, price)
                    trade = acct.close_position(symbol, price, fee, t, "LIQUIDATION")
                    self._record_closed_trade(trade)
                if acct.cash < 0.0:
                    st.bankruptcy_shortfall += -acct.cash
                    acct.cash = 0.0

        for symbol in sorted(list(acct.positions)):
            pos = acct.positions[symbol]
            frame = data[symbol].frame
            low = float(frame["low"].iloc[i])
            high = float(frame["high"].iloc[i])
            open_ = float(frame["open"].iloc[i])
            hit = (pos.is_long and low <= pos.stop_price) or ((not pos.is_long) and high >= pos.stop_price)
            if not hit:
                continue
            if pos.is_long:
                base = min(open_, pos.stop_price)
                reason = "STOP_GAP" if base < pos.stop_price else "STOP"
            else:
                base = max(open_, pos.stop_price)
                reason = "STOP_GAP" if base > pos.stop_price else "STOP"
            tick = cfg.symbol_meta.get(symbol, {}).get("tick_size")
            adv_prev = float(frame["adv_quote"].iloc[i - 1]) if i > 0 else float("nan")
            price = self.fill_model.exit_price(
                pos.direction, base, pos.qty * base, adv_prev, tick_size=tick
            )
            fee = self.fill_model.fee(pos.qty, price)
            trade = acct.close_position(symbol, price, fee, t, reason)
            self._record_closed_trade(trade)

        for symbol in sorted(list(acct.positions)):
            pos = acct.positions[symbol]
            if pos.tp_price is None:
                continue
            frame = data[symbol].frame
            low = float(frame["low"].iloc[i])
            high = float(frame["high"].iloc[i])
            open_ = float(frame["open"].iloc[i])
            hit = (pos.is_long and high >= pos.tp_price) or ((not pos.is_long) and low <= pos.tp_price)
            if not hit:
                continue
            base = max(open_, pos.tp_price) if pos.is_long else min(open_, pos.tp_price)
            tick = cfg.symbol_meta.get(symbol, {}).get("tick_size")
            adv_prev = float(frame["adv_quote"].iloc[i - 1]) if i > 0 else float("nan")
            price = self.fill_model.exit_price(
                pos.direction, base, pos.qty * base, adv_prev, tick_size=tick
            )
            fee = self.fill_model.fee(pos.qty, price)
            trade = acct.close_position(symbol, price, fee, t, "TP")
            self._record_closed_trade(trade)

        closes = {s: float(data[s].frame["close"].iloc[i]) for s in symbols}
        for symbol in acct.positions:
            pos = acct.positions[symbol]
            pos.bars_held += 1
            if cfg.enable_trailing:
                pos.update_trailing_stop(
                    closes[symbol],
                    float(data[symbol].frame["atr"].iloc[i]),
                    cfg.trailing_atr_mult,
                )

        equity = acct.equity(closes)
        if equity > st.peak_equity:
            st.peak_equity = equity
        if (
            self.paper_cfg.max_dd_stop is not None
            and self.paper_cfg.max_dd_stop > 0
            and st.peak_equity > 0
            and not st.kill_switch_active
        ):
            if (equity / st.peak_equity - 1.0) <= -float(self.paper_cfg.max_dd_stop):
                st.kill_switch_active = True
                self._append_event(
                    t,
                    f"KILL_SWITCH TETIKLENDI: equity={equity:.2f}, peak={st.peak_equity:.2f}, "
                    f"dd={(equity / st.peak_equity - 1.0) * 100:.2f}%",
                )
                for symbol in sorted(list(acct.positions)):
                    pos = acct.positions[symbol]
                    ref = closes[symbol]
                    tick = cfg.symbol_meta.get(symbol, {}).get("tick_size")
                    adv_prev = float(data[symbol].frame["adv_quote"].iloc[i - 1]) if i > 0 else float("nan")
                    price = self.fill_model.exit_price(
                        pos.direction, ref, pos.qty * ref, adv_prev, tick_size=tick
                    )
                    fee = self.fill_model.fee(pos.qty, price)
                    trade = acct.close_position(symbol, price, fee, t, "KILL_SWITCH")
                    self._record_closed_trade(trade)
                equity = acct.equity(closes)

        if not st.daily_locked and st.day_start_equity > 0.0:
            if equity - st.day_start_equity <= -cfg.daily_max_loss_pct * st.day_start_equity:
                st.daily_locked = True
                st.daily_limit_days += 1

        rhs = (
            float(cfg.init_cash)
            + st.realized_net_sum
            + sum(
                pos.unrealized(closes[s]) - pos.entry_fee - pos.funding_acc
                for s, pos in acct.positions.items()
            )
            + st.bankruptcy_shortfall
        )
        err = abs(equity - rhs)
        if err > identity_tol:
            raise AccountingError(
                f"Paper muhasebe kimliği bozuldu ({t}): equity={equity:.8f}, beklenen={rhs:.8f}, fark={err:.2e}."
            )

        st.last_equity = float(equity)
        st.last_bar_time = t
        st.bars_processed += 1
        self._append_equity_csv(t, equity, 1 if acct.count() > 0 else 0, acct.count())

    def _record_closed_trade(self, trade: Trade) -> None:
        self.trades.append(trade)
        self.state.realized_net_sum += trade.net_pnl
        self._append_trade_csv(trade)
        self._append_event(
            trade.exit_time,
            f"CLOSE {trade.symbol} dir={trade.direction:+d} reason={trade.reason} "
            f"exit={trade.exit_price:.4f} net_pnl=${trade.net_pnl:+.2f}",
        )

    def _entries(
        self,
        data: dict[str, SymbolData],
        symbols: list[str],
        i: int,
        signal_index: int,
        t: pd.Timestamp,
        closed_on_signal: set[str],
        last_funding: dict[str, np.ndarray] | None = None,
        htf_ema: dict[str, np.ndarray] | None = None,
    ) -> None:
        cfg = self.cfg
        acct = self.acct
        st = self.state
        marks = {s: float(data[s].frame["open"].iloc[i]) for s in symbols}
        equity = acct.equity(marks)

        def reject(symbol: str, direction: int, reason: str, detail: str) -> None:
            self.rejections.append(
                {
                    "time": t,
                    "symbol": symbol,
                    "direction": direction,
                    "reason": reason,
                    "detail": detail,
                }
            )
            if reason in ("low_liquidity", "extreme_volatility", "adverse_funding", "kill_switch", "htf_trend_filter"):
                self._append_event(t, f"REJECT {symbol} dir={direction:+d} reason={reason} ({detail})")

        for symbol in symbols:
            if symbol in closed_on_signal:
                continue
            frame = data[symbol].frame
            long_sig = bool(frame["long_sig"].iloc[signal_index])
            short_sig = bool(frame["short_sig"].iloc[signal_index])
            if not long_sig and not short_sig:
                continue
            if long_sig and short_sig:
                reject(symbol, 0, "conflict", "long ve short sinyal aynı anda aktif")
                continue

            direction = 1 if long_sig else -1
            if st.kill_switch_active:
                reject(symbol, direction, "kill_switch", "max_dd_stop kill-switch aktif")
                continue
            if st.daily_locked:
                reject(symbol, direction, "daily_limit", "günlük zarar limiti aktif")
                continue
            if equity <= 0.0:
                reject(symbol, direction, "no_equity", f"equity <= 0 ({equity:.2f})")
                continue
            if acct.has(symbol):
                reject(symbol, direction, "in_position", "sembolde açık pozisyon var")
                continue
            if htf_ema is not None and symbol in htf_ema:
                c_sig = float(frame["close"].iloc[signal_index])
                ema_sig = float(htf_ema[symbol][signal_index])
                if np.isfinite(ema_sig) and (
                    (direction == 1 and c_sig < ema_sig)
                    or (direction == -1 and c_sig > ema_sig)
                ):
                    reject(
                        symbol,
                        direction,
                        "htf_trend_filter",
                        f"close {c_sig:.4f} vs EMA({cfg.htf_ema_period})={ema_sig:.4f}",
                    )
                    continue
            if acct.count() >= cfg.max_concurrent:
                reject(symbol, direction, "max_concurrent", f"eşzamanlı sınır ({cfg.max_concurrent})")
                continue
            if acct.count_direction(direction) >= cfg.max_same_direction:
                reject(symbol, direction, "max_same_direction", f"aynı yön sınırı ({cfg.max_same_direction})")
                continue

            if cfg.min_adv_quote is not None:
                adv_prev = float(frame["adv_quote"].iloc[i - 1])
                if (not np.isfinite(adv_prev)) or adv_prev < cfg.min_adv_quote:
                    reject(
                        symbol,
                        direction,
                        "low_liquidity",
                        f"ADV {adv_prev / 1e6:.1f}M < {cfg.min_adv_quote / 1e6:.1f}M",
                    )
                    continue

            if cfg.max_bar_range_pct is not None:
                prev_o = float(frame["open"].iloc[i - 1])
                prev_h = float(frame["high"].iloc[i - 1])
                prev_l = float(frame["low"].iloc[i - 1])
                prev_rng = ((prev_h - prev_l) / prev_o) if prev_o > 0.0 else float("inf")
                if prev_rng > cfg.max_bar_range_pct:
                    reject(
                        symbol,
                        direction,
                        "extreme_volatility",
                        f"bar range {prev_rng * 100:.1f}% > {cfg.max_bar_range_pct * 100:.1f}%",
                    )
                    continue

            if cfg.max_adverse_funding_rate is not None and last_funding is not None:
                adv_f = direction * float(last_funding[symbol][i - 1])
                if adv_f > cfg.max_adverse_funding_rate:
                    reject(
                        symbol,
                        direction,
                        "adverse_funding",
                        f"adverse funding {adv_f * 100:.4f}% > {cfg.max_adverse_funding_rate * 100:.4f}%",
                    )
                    continue

            atr_val = float(frame["atr"].iloc[i - 1])
            init_mult = (
                float(cfg.initial_stop_atr_mult)
                if cfg.initial_stop_atr_mult is not None
                else float(cfg.trailing_atr_mult)
            )
            stop_distance = init_mult * atr_val
            if not np.isfinite(atr_val) or atr_val <= 0.0 or stop_distance <= 0.0:
                reject(symbol, direction, "invalid_atr", f"geçersiz ATR ({atr_val})")
                continue

            gross_now = acct.gross_notional(marks)
            max_notional = min(
                cfg.per_symbol_cap * equity,
                cfg.gross_cap * equity - gross_now,
            )
            if max_notional <= 0.0:
                reject(symbol, direction, "cap_exhausted", f"notional tavanı dolu ({gross_now:.2f})")
                continue

            entry_ref = marks[symbol]
            if cfg.fixed_notional is not None:
                notional = min(float(cfg.fixed_notional), max_notional)
            else:
                notional = min((equity * cfg.risk_pct / stop_distance) * entry_ref, max_notional)

            try:
                meta = cfg.symbol_meta.get(symbol, {})
                qty, price, fee = self.fill_model.build(
                    direction,
                    entry_ref,
                    notional,
                    float(frame["adv_quote"].iloc[i - 1]),
                    float(frame["volume"].iloc[i - 1]) * entry_ref,
                    tick_size=meta.get("tick_size"),
                    step_size=meta.get("step_size"),
                    min_notional=meta.get("min_notional"),
                )
            except OrderRejected as exc:
                reject(symbol, direction, exc.code, str(exc))
                continue

            if cfg.take_profit_pct is not None:
                tp_price: float | None = price * (1.0 + float(cfg.take_profit_pct) * direction)
            elif cfg.tp_atr_mult is not None:
                tp_price = price + float(cfg.tp_atr_mult) * atr_val * direction
            else:
                tp_price = None

            stop_price = price - stop_distance * direction
            position = Position(
                symbol=symbol,
                direction=direction,
                qty=qty,
                entry_price=price,
                entry_time=t,
                stop_price=stop_price,
                entry_fee=fee,
                tp_price=tp_price,
            )
            acct.add_position(position)
            acct.charge_fee(fee)
            self._append_event(
                t,
                f"OPEN {symbol} dir={direction:+d} qty={qty} entry={price:.4f} "
                f"stop={stop_price:.4f} fee=${fee:.2f}",
            )
