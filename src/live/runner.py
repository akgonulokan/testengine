from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.engine.portfolio import SymbolData, _last_known_funding_series
from src.live.config import LiveConfig
from src.live.executor import (
    ExchangeOrder,
    ExchangeSnapshot,
    SymbolRules,
    build_client_order_id,
    round_price_tick,
    round_qty_floor,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXECUTION_COLUMNS = [
    "timestamp",
    "symbol",
    "action",
    "direction",
    "qty",
    "ref_price",
    "fill_price",
    "slippage_bps",
    "fee",
    "order_id",
    "client_order_id",
    "reason",
]
EQUITY_COLUMNS = [
    "timestamp",
    "equity",
    "wallet_balance",
    "positions_count",
    "peak_equity",
    "drawdown_pct",
    "daily_locked",
    "kill_switch_active",
    "reconcile_halted",
]


@dataclass
class LivePosition:
    symbol: str
    direction: int
    qty: float
    entry_price: float
    entry_time: pd.Timestamp
    stop_price: float
    stop_order_id: str | None = None
    entry_fee: float = 0.0
    expected_entry_price: float = 0.0
    bars_held: int = 0

    @property
    def is_long(self) -> bool:
        return self.direction == 1

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "direction": int(self.direction),
            "qty": float(self.qty),
            "entry_price": float(self.entry_price),
            "entry_time": self.entry_time.isoformat(),
            "stop_price": float(self.stop_price),
            "stop_order_id": self.stop_order_id,
            "entry_fee": float(self.entry_fee),
            "expected_entry_price": float(self.expected_entry_price),
            "bars_held": int(self.bars_held),
        }

    @classmethod
    def from_dict(cls, raw: dict) -> LivePosition:
        return cls(
            symbol=str(raw["symbol"]),
            direction=int(raw["direction"]),
            qty=float(raw["qty"]),
            entry_price=float(raw["entry_price"]),
            entry_time=pd.Timestamp(raw["entry_time"]),
            stop_price=float(raw["stop_price"]),
            stop_order_id=str(raw["stop_order_id"]) if raw.get("stop_order_id") else None,
            entry_fee=float(raw.get("entry_fee", 0.0)),
            expected_entry_price=float(raw.get("expected_entry_price", raw["entry_price"])),
            bars_held=int(raw.get("bars_held", 0)),
        )


@dataclass
class LiveState:
    positions: dict[str, LivePosition] = field(default_factory=dict)
    last_bar_time: pd.Timestamp | None = None
    current_day: date | None = None
    day_start_equity: float = 0.0
    last_equity: float = 0.0
    peak_equity: float = 0.0
    daily_locked: bool = False
    kill_switch_active: bool = False
    reconcile_halted: bool = False
    reconcile_reason: str = ""
    bars_processed: int = 0
    meta: dict | None = None

    def to_dict(self) -> dict:
        return {
            "positions": {s: p.to_dict() for s, p in sorted(self.positions.items())},
            "last_bar_time": self.last_bar_time.isoformat() if self.last_bar_time is not None else None,
            "current_day": self.current_day.isoformat() if self.current_day is not None else None,
            "day_start_equity": float(self.day_start_equity),
            "last_equity": float(self.last_equity),
            "peak_equity": float(self.peak_equity),
            "daily_locked": bool(self.daily_locked),
            "kill_switch_active": bool(self.kill_switch_active),
            "reconcile_halted": bool(self.reconcile_halted),
            "reconcile_reason": self.reconcile_reason,
            "bars_processed": int(self.bars_processed),
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> LiveState:
        positions = {
            sym: LivePosition.from_dict(raw)
            for sym, raw in (payload.get("positions") or {}).items()
        }
        last_bt = payload.get("last_bar_time")
        cur_day = payload.get("current_day")
        return cls(
            positions=positions,
            last_bar_time=pd.Timestamp(last_bt) if last_bt else None,
            current_day=date.fromisoformat(cur_day) if cur_day else None,
            day_start_equity=float(payload.get("day_start_equity", 0.0)),
            last_equity=float(payload.get("last_equity", 0.0)),
            peak_equity=float(payload.get("peak_equity", 0.0)),
            daily_locked=bool(payload.get("daily_locked", False)),
            kill_switch_active=bool(payload.get("kill_switch_active", False)),
            reconcile_halted=bool(payload.get("reconcile_halted", False)),
            reconcile_reason=str(payload.get("reconcile_reason", "")),
            bars_processed=int(payload.get("bars_processed", 0)),
            meta=payload.get("meta"),
        )


def _is_valid_stop_order(order: ExchangeOrder, pos_direction: int) -> bool:
    # ccxt maps Binance Algo STOP_MARKET orders to order_type='MARKET' with is_trigger=True.
    expected_side = "sell" if pos_direction == 1 else "buy"
    otype = order.order_type.upper()
    return (
        order.is_trigger
        and order.side == expected_side
        and order.trigger_price is not None
        and order.trigger_price > 0
        and ("STOP" in otype or (order.reduce_only and otype in ("MARKET", "LIMIT", "")))
    )


def _slippage_bps(direction: int, ref_price: float, fill_price: float) -> float:
    if ref_price <= 0 or fill_price <= 0:
        return 0.0
    return ((fill_price - ref_price) / ref_price) * 10000.0 * direction


class LiveEngine:
    def __init__(
        self,
        cfg: LiveConfig,
        executor,
        *,
        run_dir: Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.executor = executor
        if run_dir is not None:
            self.run_dir = Path(run_dir)
        else:
            base = (PROJECT_ROOT / "live_runs").resolve()
            self.run_dir = (base / cfg.session_id).resolve()
            self.run_dir.relative_to(base)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.run_dir / "state.json"
        self.events_path = self.run_dir / "events.log"
        self.executions_path = self.run_dir / "executions.csv"
        self.equity_path = self.run_dir / "equity.csv"
        self.state = self._load_or_init_state()
        self.last_snapshot: ExchangeSnapshot | None = None
        self._bar_traded = False

    def _load_or_init_state(self) -> LiveState:
        expected_meta = self.cfg.meta_dict()
        if self.state_path.exists():
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            st = LiveState.from_dict(raw)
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
                            f"Live session meta mismatch ({self.cfg.session_id}, field='{key}'): "
                            f"disk={disk_val!r} != expected={exp_val!r}"
                        )
                merged = dict(expected_meta)
                merged.update(st.meta)
                st.meta = merged
            else:
                st.meta = expected_meta
            return st
        return LiveState(meta=expected_meta)

    def save_state(self) -> None:
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.state_path)

    def _event(self, ts: pd.Timestamp, msg: str) -> None:
        with open(self.events_path, "a", encoding="utf-8") as fh:
            fh.write(f"[{ts.isoformat()}] {msg}\n")

    def _record_execution(
        self,
        ts: pd.Timestamp,
        symbol: str,
        action: str,
        direction: int,
        qty: float,
        ref_price: float,
        fill_price: float,
        fee: float,
        order_id: str,
        client_order_id: str,
        reason: str,
    ) -> None:
        write_header = not self.executions_path.exists()
        with open(self.executions_path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=EXECUTION_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(
                {
                    "timestamp": ts.isoformat(),
                    "symbol": symbol,
                    "action": action,
                    "direction": int(direction),
                    "qty": f"{qty:.10g}",
                    "ref_price": f"{ref_price:.10g}",
                    "fill_price": f"{fill_price:.10g}",
                    "slippage_bps": f"{_slippage_bps(direction, ref_price, fill_price):.2f}",
                    "fee": f"{fee:.6f}",
                    "order_id": order_id,
                    "client_order_id": client_order_id,
                    "reason": reason,
                }
            )

    def _record_equity(self, ts: pd.Timestamp, snapshot: ExchangeSnapshot) -> None:
        dd_pct = (
            ((snapshot.equity / self.state.peak_equity) - 1.0) * 100.0
            if self.state.peak_equity > 0
            else 0.0
        )
        write_header = not self.equity_path.exists()
        with open(self.equity_path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=EQUITY_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(
                {
                    "timestamp": ts.isoformat(),
                    "equity": f"{snapshot.equity:.8f}",
                    "wallet_balance": f"{snapshot.wallet_balance:.8f}",
                    "positions_count": len(self.state.positions),
                    "peak_equity": f"{self.state.peak_equity:.8f}",
                    "drawdown_pct": f"{dd_pct:.4f}",
                    "daily_locked": int(self.state.daily_locked),
                    "kill_switch_active": int(self.state.kill_switch_active),
                    "reconcile_halted": int(self.state.reconcile_halted),
                }
            )

    def reconcile(
        self,
        snapshot: ExchangeSnapshot,
        rules_map: dict[str, SymbolRules],
        now_ts: pd.Timestamp,
    ) -> list[str]:
        issues: list[str] = []
        halt_reasons: list[str] = []
        st = self.state
        exch_syms = set(snapshot.positions)
        local_syms = set(st.positions)

        for sym in sorted(local_syms - exch_syms):
            old_pos = st.positions.pop(sym)
            msg = f"EXTERNAL_CLOSE {sym} dir={old_pos.direction:+d} qty={old_pos.qty}"
            self._event(now_ts, msg)
            issues.append(msg)
            for stray in snapshot.stop_orders.get(sym, []):
                if not self.cfg.dry_run:
                    self.executor.cancel_stop_order(sym, stray.order_id)
                self._event(now_ts, f"CLEANUP_STRAY_STOP {sym} oid={stray.order_id}")

        for sym in sorted(exch_syms - local_syms):
            ep = snapshot.positions[sym]
            msg = f"UNEXPECTED_EXCHANGE_POS {sym} dir={ep.direction:+d} qty={ep.qty}"
            self._event(now_ts, msg)
            issues.append(msg)
            halt_reasons.append(msg)

        for sym in sorted(local_syms & exch_syms):
            lp = st.positions[sym]
            ep = snapshot.positions[sym]
            step = rules_map[sym].step_size if sym in rules_map else 0.0
            tol = max(step * 0.5, 1e-8)
            if lp.direction != ep.direction or abs(lp.qty - ep.qty) > tol:
                msg = (
                    f"POS_MISMATCH {sym} local=({lp.direction:+d},{lp.qty}) "
                    f"vs exch=({ep.direction:+d},{ep.qty})"
                )
                self._event(now_ts, msg)
                issues.append(msg)
                halt_reasons.append(msg)
                continue

            valid_stops = [
                o for o in snapshot.stop_orders.get(sym, []) if _is_valid_stop_order(o, lp.direction)
            ]
            if not valid_stops:
                msg = f"MISSING_STOP {sym} dir={lp.direction:+d} restoring stop={lp.stop_price:.6g}"
                self._event(now_ts, msg)
                issues.append(msg)
                if not self.cfg.dry_run:
                    try:
                        cid = build_client_order_id(self.cfg.session_id, sym, now_ts, "rstp")
                        created = self.executor.place_stop_market(
                            sym,
                            lp.direction,
                            ep.qty,
                            lp.stop_price,
                            working_type=self.cfg.working_type,
                            client_order_id=cid,
                        )
                        lp.stop_order_id = created.order_id
                        self._event(now_ts, f"RESTORED_STOP {sym} oid={created.order_id} stop={created.trigger_price}")
                    except Exception as exc:
                        err = f"RESTORE_STOP_FAILED {sym}: {exc}"
                        self._event(now_ts, err)
                        issues.append(err)
                        halt_reasons.append(err)
            else:
                if lp.is_long:
                    valid_stops.sort(key=lambda o: float(o.trigger_price or 0.0), reverse=True)
                else:
                    valid_stops.sort(key=lambda o: float(o.trigger_price or float("inf")))
                keep = valid_stops[0]
                lp.stop_order_id = keep.order_id
                if keep.trigger_price is not None:
                    if lp.is_long and keep.trigger_price > lp.stop_price:
                        lp.stop_price = float(keep.trigger_price)
                    elif (not lp.is_long) and keep.trigger_price < lp.stop_price:
                        lp.stop_price = float(keep.trigger_price)
                for dup in valid_stops[1:]:
                    if not self.cfg.dry_run:
                        self.executor.cancel_stop_order(sym, dup.order_id)
                    self._event(now_ts, f"CANCEL_DUP_STOP {sym} oid={dup.order_id}")

        if halt_reasons:
            st.reconcile_halted = True
            st.reconcile_reason = "; ".join(halt_reasons)
        else:
            st.reconcile_halted = False
            st.reconcile_reason = ""
        return issues

    def _cancel_symbol_stops(self, sym: str, snapshot: ExchangeSnapshot, tracked_id: str | None) -> None:
        if self.cfg.dry_run:
            return
        ids: set[str] = set()
        if tracked_id:
            ids.add(tracked_id)
        for o in snapshot.stop_orders.get(sym, []):
            if o.order_id:
                ids.add(o.order_id)
        for oid in sorted(ids):
            self.executor.cancel_stop_order(sym, oid)

    def _close_position(
        self,
        sym: str,
        pos: LivePosition,
        ref_price: float,
        ts: pd.Timestamp,
        reason: str,
        snapshot: ExchangeSnapshot,
    ) -> None:
        cid = build_client_order_id(self.cfg.session_id, sym, ts, "cls")
        if self.cfg.dry_run:
            self._event(ts, f"DRY_CLOSE {sym} dir={pos.direction:+d} qty={pos.qty} ref={ref_price:.6g} reason={reason}")
            return
        fill = self.executor.place_market_order(
            sym,
            -pos.direction,
            pos.qty,
            reduce_only=True,
            client_order_id=cid,
        )
        self._bar_traded = True
        self._cancel_symbol_stops(sym, snapshot, pos.stop_order_id)
        self.state.positions.pop(sym, None)
        self._record_execution(
            ts,
            sym,
            "CLOSE",
            -pos.direction,
            fill.qty,
            ref_price,
            fill.avg_price,
            fill.fee,
            fill.order_id,
            fill.client_order_id,
            reason,
        )
        self._event(
            ts,
            f"CLOSE {sym} dir={pos.direction:+d} qty={fill.qty} reason={reason} "
            f"ref={ref_price:.6g} fill={fill.avg_price:.6g} fee=${fill.fee:.4f}",
        )

    def _update_trailing_stop(
        self,
        sym: str,
        pos: LivePosition,
        close_px: float,
        atr_val: float,
        rules: SymbolRules,
        ts: pd.Timestamp,
        bar_seq: int,
    ) -> None:
        if not self.cfg.enable_trailing or not math.isfinite(atr_val) or atr_val <= 0:
            return
        candidate = (
            close_px - self.cfg.trailing_atr_mult * atr_val
            if pos.is_long
            else close_px + self.cfg.trailing_atr_mult * atr_val
        )
        rounded_cand = round_price_tick(candidate, -pos.direction, rules.tick_size)
        improved = (pos.is_long and rounded_cand > pos.stop_price) or (
            (not pos.is_long) and rounded_cand < pos.stop_price
        )
        if not improved:
            return
        if self.cfg.dry_run:
            self._event(ts, f"DRY_TRAIL {sym} {pos.stop_price:.6g} -> {rounded_cand:.6g}")
            return
        old_oid = pos.stop_order_id
        cid = build_client_order_id(self.cfg.session_id, sym, ts, "trl", seq=bar_seq)
        # Place the new stop before cancelling the old one to avoid an unprotected gap.
        try:
            new_stop = self.executor.place_stop_market(
                sym,
                pos.direction,
                pos.qty,
                rounded_cand,
                working_type=self.cfg.working_type,
                client_order_id=cid,
            )
        except Exception as exc:
            self._event(ts, f"TRAIL_UPDATE_FAILED {sym} cand={rounded_cand:.6g}: {exc}")
            return
        pos.stop_price = float(new_stop.trigger_price or rounded_cand)
        pos.stop_order_id = new_stop.order_id
        if old_oid and old_oid != new_stop.order_id:
            try:
                self.executor.cancel_stop_order(sym, old_oid)
            except Exception as exc:
                self._event(ts, f"OLD_STOP_CANCEL_FAILED {sym} oid={old_oid}: {exc}")
        self._event(ts, f"TRAIL_STOP {sym} dir={pos.direction:+d} new_stop={pos.stop_price:.6g} oid={new_stop.order_id}")

    def process_latest_bar(
        self,
        data: dict[str, SymbolData],
        snapshot: ExchangeSnapshot,
        rules_map: dict[str, SymbolRules],
        live_prices: dict[str, float],
        *,
        start_from_now: bool = False,
        server_time_ms: int | None = None,
    ) -> int:
        if not data:
            return 0
        symbols = sorted(data)
        index = data[symbols[0]].frame.index
        k = len(index) - 1
        bar_t = index[k]
        bar_delta = index[1] - index[0] if len(index) > 1 else pd.Timedelta(hours=4)
        bar_close_t = bar_t + bar_delta
        now_ms = server_time_ms if server_time_ms is not None else snapshot.server_time_ms
        now_ts = pd.Timestamp(now_ms, unit="ms", tz="UTC") if now_ms > 0 else bar_close_t
        st = self.state

        self.reconcile(snapshot, rules_map, now_ts)
        self.last_snapshot = snapshot
        self._bar_traded = False

        if start_from_now and st.last_bar_time is None:
            st.last_bar_time = bar_t
            st.current_day = bar_t.date()
            st.day_start_equity = float(snapshot.equity)
            st.last_equity = float(snapshot.equity)
            st.peak_equity = float(snapshot.equity)
            st.daily_locked = False
            self.save_state()
            self._record_equity(bar_t, snapshot)
            self._event(
                bar_t,
                f"INIT session={self.cfg.session_id} mode={self.cfg.mode} "
                f"equity={snapshot.equity:.2f} warmup_bars={len(index)}",
            )
            return 0

        if st.last_bar_time is not None and index[0] > st.last_bar_time + bar_delta:
            raise ValueError(
                f"Data gap detected ({self.cfg.session_id}): "
                f"last_bar_time={st.last_bar_time.isoformat()}, first received bar={index[0].isoformat()}."
            )

        day = bar_t.date()
        if st.current_day is None:
            st.current_day = day
            st.day_start_equity = float(snapshot.equity)
            st.daily_locked = False
        elif day != st.current_day:
            st.current_day = day
            st.day_start_equity = float(st.last_equity if st.last_equity > 0 else snapshot.equity)
            st.daily_locked = False

        if snapshot.equity > st.peak_equity:
            st.peak_equity = float(snapshot.equity)

        if (
            self.cfg.max_dd_stop is not None
            and self.cfg.max_dd_stop > 0
            and st.peak_equity > 0
            and not st.kill_switch_active
            and (snapshot.equity / st.peak_equity - 1.0) <= -float(self.cfg.max_dd_stop)
        ):
            st.kill_switch_active = True
            self._event(
                now_ts,
                f"KILL_SWITCH TRIGGERED: equity={snapshot.equity:.2f}, peak={st.peak_equity:.2f}, "
                f"dd={(snapshot.equity / st.peak_equity - 1.0) * 100:.2f}%",
            )
            if self.cfg.close_on_kill_switch:
                for sym in sorted(list(st.positions)):
                    ref = float(live_prices.get(sym) or data[sym].frame["close"].iloc[k])
                    self._close_position(sym, st.positions[sym], ref, now_ts, "KILL_SWITCH", snapshot)

        if not st.daily_locked and st.day_start_equity > 0.0:
            if snapshot.equity - st.day_start_equity <= -self.cfg.daily_max_loss_pct * st.day_start_equity:
                st.daily_locked = True
                self._event(
                    now_ts,
                    f"DAILY_LOCK equity={snapshot.equity:.2f} day_start={st.day_start_equity:.2f}",
                )

        if st.last_bar_time is not None and bar_t <= st.last_bar_time:
            snapshot = self._refresh_snapshot_if_traded(snapshot, symbols, now_ts)
            st.last_equity = float(snapshot.equity)
            self.save_state()
            return 0

        # Skip stale new entries after downtime while still allowing stop/exit maintenance.
        age_sec = (now_ts - bar_close_t).total_seconds()
        is_stale = self.cfg.max_signal_age_sec > 0 and age_sec > float(self.cfg.max_signal_age_sec)
        if is_stale:
            self._event(
                now_ts,
                f"STALE_BAR bar={bar_t.isoformat()} age={age_sec:.0f}s > {self.cfg.max_signal_age_sec}s; skipping new entries",
            )

        last_funding = {s: _last_known_funding_series(data[s].funding, index) for s in symbols}
        htf_ema = (
            {
                s: data[s].frame["close"].ewm(span=int(self.cfg.htf_ema_period), adjust=False).mean().to_numpy(dtype=np.float64)
                for s in symbols
            }
            if self.cfg.htf_ema_period is not None
            else None
        )

        closed_on_signal: set[str] = set()
        if self.cfg.use_strategy_exit or self.cfg.reverse_mode in ("close", "flip"):
            for sym in sorted(list(st.positions)):
                pos = st.positions[sym]
                frame = data[sym].frame
                long_sig = bool(frame["long_sig"].iloc[k])
                short_sig = bool(frame["short_sig"].iloc[k])
                conflict = long_sig and short_sig
                opp = (not conflict) and ((pos.is_long and short_sig) or ((not pos.is_long) and long_sig))
                strat_exit = False
                if self.cfg.use_strategy_exit:
                    col = "exit_long_sig" if pos.is_long else "exit_short_sig"
                    if col in frame.columns:
                        strat_exit = bool(frame[col].iloc[k])
                reason: str | None = None
                if strat_exit:
                    reason = "STRATEGY_EXIT"
                elif self.cfg.reverse_mode in ("close", "flip") and opp:
                    reason = "SIGNAL_EXIT"
                if reason is None:
                    continue
                ref = float(live_prices.get(sym) or frame["close"].iloc[k])
                self._close_position(sym, pos, ref, bar_t, reason, snapshot)
                if reason == "STRATEGY_EXIT":
                    if not (self.cfg.reverse_mode == "flip" and opp):
                        closed_on_signal.add(sym)
                elif self.cfg.reverse_mode == "close":
                    closed_on_signal.add(sym)

        existing_before_entries = {s: p.entry_time for s, p in st.positions.items()}
        if not is_stale:
            self._entries(data, symbols, k, bar_t, closed_on_signal, last_funding, htf_ema, snapshot, rules_map, live_prices)

        for sym in sorted(existing_before_entries):
            if sym not in st.positions:
                continue
            pos = st.positions[sym]
            if pos.entry_time != existing_before_entries[sym]:
                continue
            pos.bars_held += 1
            frame = data[sym].frame
            self._update_trailing_stop(
                sym,
                pos,
                float(frame["close"].iloc[k]),
                float(frame["atr"].iloc[k]),
                rules_map[sym],
                bar_t,
                st.bars_processed + 1,
            )

        snapshot = self._refresh_snapshot_if_traded(snapshot, symbols, now_ts)
        st.last_equity = float(snapshot.equity)
        st.last_bar_time = bar_t
        st.bars_processed += 1
        self.save_state()
        self._record_equity(bar_t, snapshot)
        return 1

    # Re-fetch balance/positions after fills so equity.csv reflects fees and opened positions.
    def _refresh_snapshot_if_traded(
        self,
        snapshot: ExchangeSnapshot,
        symbols: list[str],
        now_ts: pd.Timestamp,
    ) -> ExchangeSnapshot:
        if self._bar_traded and not self.cfg.dry_run and hasattr(self.executor, "fetch_snapshot"):
            try:
                snapshot = self.executor.fetch_snapshot(tuple(symbols))
                if snapshot.equity > self.state.peak_equity:
                    self.state.peak_equity = float(snapshot.equity)
            except Exception as exc:
                self._event(now_ts, f"POST_TRADE_SNAPSHOT_FAILED: {exc}")
        self.last_snapshot = snapshot
        return snapshot

    def _entries(
        self,
        data: dict[str, SymbolData],
        symbols: list[str],
        k: int,
        bar_t: pd.Timestamp,
        closed_on_signal: set[str],
        last_funding: dict[str, np.ndarray],
        htf_ema: dict[str, np.ndarray] | None,
        snapshot: ExchangeSnapshot,
        rules_map: dict[str, SymbolRules],
        live_prices: dict[str, float],
    ) -> None:
        cfg = self.cfg
        st = self.state
        marks = {s: float(live_prices.get(s) or data[s].frame["close"].iloc[k]) for s in symbols}
        equity = float(snapshot.equity)

        def reject(sym: str, direction: int, reason: str, detail: str) -> None:
            if reason in (
                "low_liquidity",
                "extreme_volatility",
                "adverse_funding",
                "kill_switch",
                "htf_trend_filter",
                "reconcile_halted",
            ):
                self._event(bar_t, f"REJECT {sym} dir={direction:+d} reason={reason} ({detail})")

        for sym in symbols:
            if sym in closed_on_signal:
                continue
            frame = data[sym].frame
            long_sig = bool(frame["long_sig"].iloc[k])
            short_sig = bool(frame["short_sig"].iloc[k])
            if not long_sig and not short_sig:
                continue
            if long_sig and short_sig:
                reject(sym, 0, "conflict", "long and short signals active simultaneously")
                continue

            direction = 1 if long_sig else -1
            if st.reconcile_halted:
                reject(sym, direction, "reconcile_halted", st.reconcile_reason)
                continue
            if st.kill_switch_active:
                reject(sym, direction, "kill_switch", "max_dd_stop kill-switch active")
                continue
            if st.daily_locked:
                reject(sym, direction, "daily_limit", "daily loss limit active")
                continue
            if equity <= 0.0:
                reject(sym, direction, "no_equity", f"equity <= 0 ({equity:.2f})")
                continue
            if sym in st.positions:
                continue

            if htf_ema is not None and sym in htf_ema:
                c_sig = float(frame["close"].iloc[k])
                ema_sig = float(htf_ema[sym][k])
                if np.isfinite(ema_sig) and (
                    (direction == 1 and c_sig < ema_sig)
                    or (direction == -1 and c_sig > ema_sig)
                ):
                    reject(
                        sym,
                        direction,
                        "htf_trend_filter",
                        f"close {c_sig:.4f} vs EMA({cfg.htf_ema_period})={ema_sig:.4f}",
                    )
                    continue

            if len(st.positions) >= cfg.max_concurrent:
                reject(sym, direction, "max_concurrent", f"limit {cfg.max_concurrent}")
                continue
            same_dir = sum(1 for p in st.positions.values() if p.direction == direction)
            if same_dir >= cfg.max_same_direction:
                reject(sym, direction, "max_same_direction", f"limit {cfg.max_same_direction}")
                continue

            adv_val = float(frame["adv_quote"].iloc[k])
            if cfg.min_adv_quote is not None:
                if (not np.isfinite(adv_val)) or adv_val < cfg.min_adv_quote:
                    reject(sym, direction, "low_liquidity", f"ADV {adv_val / 1e6:.1f}M < {cfg.min_adv_quote / 1e6:.1f}M")
                    continue

            if cfg.max_bar_range_pct is not None:
                prev_o = float(frame["open"].iloc[k])
                prev_h = float(frame["high"].iloc[k])
                prev_l = float(frame["low"].iloc[k])
                prev_rng = ((prev_h - prev_l) / prev_o) if prev_o > 0.0 else float("inf")
                if prev_rng > cfg.max_bar_range_pct:
                    reject(sym, direction, "extreme_volatility", f"bar range {prev_rng * 100:.1f}%")
                    continue

            if cfg.max_adverse_funding_rate is not None:
                adv_f = direction * float(last_funding[sym][k])
                if adv_f > cfg.max_adverse_funding_rate:
                    reject(sym, direction, "adverse_funding", f"adverse funding {adv_f * 100:.4f}%")
                    continue

            atr_val = float(frame["atr"].iloc[k])
            init_mult = float(cfg.initial_stop_atr_mult) if cfg.initial_stop_atr_mult is not None else float(cfg.trailing_atr_mult)
            stop_distance = init_mult * atr_val
            if not np.isfinite(atr_val) or atr_val <= 0.0 or stop_distance <= 0.0:
                reject(sym, direction, "invalid_atr", f"atr={atr_val}")
                continue

            gross_now = sum(p.qty * float(marks.get(ps, p.entry_price)) for ps, p in st.positions.items())
            max_notional = min(cfg.per_symbol_cap * equity, cfg.gross_cap * equity - gross_now)
            if max_notional <= 0.0:
                reject(sym, direction, "cap_exhausted", f"gross={gross_now:.2f}")
                continue

            entry_ref = marks[sym]
            if cfg.fixed_notional is not None:
                notional = min(float(cfg.fixed_notional), max_notional)
            else:
                notional = min((equity * cfg.risk_pct / stop_distance) * entry_ref, max_notional)

            if cfg.max_participation > 0.0:
                bar_vol_quote = float(frame["volume"].iloc[k]) * entry_ref
                if not (math.isfinite(adv_val) and math.isfinite(bar_vol_quote)):
                    reject(sym, direction, "liquidity", "ADV/volume is NaN")
                    continue
                liq_cap = cfg.max_participation * min(adv_val, bar_vol_quote)
                if liq_cap <= 0 or notional > liq_cap:
                    reject(sym, direction, "liquidity", f"notional {notional:.2f} > {liq_cap:.2f}")
                    continue

            rules = rules_map[sym]
            qty = round_qty_floor(notional / entry_ref, rules.step_size)
            if qty <= 0 or (rules.min_qty > 0 and qty < rules.min_qty):
                reject(sym, direction, "qty_below_step", f"qty={qty}")
                continue
            actual_notional = qty * entry_ref
            if rules.min_notional > 0 and actual_notional < rules.min_notional:
                reject(sym, direction, "min_notional", f"{actual_notional:.2f} < {rules.min_notional}")
                continue

            est_stop = round_price_tick(entry_ref - stop_distance * direction, -direction, rules.tick_size)
            if cfg.dry_run:
                self._event(
                    bar_t,
                    f"DRY_OPEN {sym} dir={direction:+d} qty={qty} ref={entry_ref:.6g} stop={est_stop:.6g}",
                )
                continue

            cid = build_client_order_id(cfg.session_id, sym, bar_t, "opn")
            fill = self.executor.place_market_order(
                sym,
                direction,
                qty,
                reduce_only=False,
                client_order_id=cid,
            )
            self._bar_traded = True
            fill_price = fill.avg_price if fill.avg_price > 0 else entry_ref
            stop_price = round_price_tick(fill_price - stop_distance * direction, -direction, rules.tick_size)
            self._record_execution(
                bar_t,
                sym,
                "OPEN",
                direction,
                fill.qty,
                entry_ref,
                fill_price,
                fill.fee,
                fill.order_id,
                fill.client_order_id,
                "SIGNAL_ENTRY",
            )
            stop_cid = build_client_order_id(cfg.session_id, sym, bar_t, "stp")
            try:
                stop_order = self.executor.place_stop_market(
                    sym,
                    direction,
                    fill.qty,
                    stop_price,
                    working_type=cfg.working_type,
                    client_order_id=stop_cid,
                )
            except Exception as exc:
                self._event(
                    bar_t,
                    f"STOP_PLACEMENT_FAILED {sym}: {exc}; initiating emergency close",
                )
                emer_cid = build_client_order_id(cfg.session_id, sym, bar_t, "emr")
                emer_fill = self.executor.place_market_order(
                    sym,
                    -direction,
                    fill.qty,
                    reduce_only=True,
                    client_order_id=emer_cid,
                )
                self._record_execution(
                    bar_t,
                    sym,
                    "CLOSE",
                    -direction,
                    emer_fill.qty,
                    fill_price,
                    emer_fill.avg_price,
                    emer_fill.fee,
                    emer_fill.order_id,
                    emer_fill.client_order_id,
                    "EMERGENCY_NO_STOP",
                )
                st.reconcile_halted = True
                st.reconcile_reason = f"STOP_PLACEMENT_FAILED {sym}: {exc}"
                continue

            st.positions[sym] = LivePosition(
                symbol=sym,
                direction=direction,
                qty=fill.qty,
                entry_price=fill_price,
                entry_time=bar_t,
                stop_price=float(stop_order.trigger_price or stop_price),
                stop_order_id=stop_order.order_id,
                entry_fee=fill.fee,
                expected_entry_price=entry_ref,
                bars_held=0,
            )
            self._event(
                bar_t,
                f"OPEN {sym} dir={direction:+d} qty={fill.qty} ref={entry_ref:.6g} "
                f"fill={fill_price:.6g} stop={st.positions[sym].stop_price:.6g} fee=${fill.fee:.4f}",
            )
