from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from scripts import run_live
from src.engine.portfolio import SymbolData
from src.live.config import LiveConfig
from src.live.executor import (
    BinanceDemoExecutor,
    ExchangeOrder,
    ExchangePosition,
    ExchangeSnapshot,
    FillResult,
    SymbolRules,
    build_client_order_id,
    round_price_tick,
    round_qty_floor,
)
from src.live.runner import LiveEngine, LivePosition


def _make_frame(
    n: int = 260,
    *,
    base_price: float = 100.0,
    atr: float = 2.0,
    adv: float = 100_000_000.0,
    volume: float = 500_000.0,
    long_last: bool = False,
    short_last: bool = False,
    bar_range_pct: float = 0.02,
    freq: str = "4h",
) -> pd.DataFrame:
    idx = pd.date_range("2026-11-01", periods=n, freq=freq, tz="UTC")
    closes = np.full(n, base_price, dtype=np.float64)
    opens = np.full(n, base_price, dtype=np.float64)
    highs = closes * (1.0 + bar_range_pct / 2.0)
    lows = closes * (1.0 - bar_range_pct / 2.0)
    long_sig = np.zeros(n, dtype=bool)
    short_sig = np.zeros(n, dtype=bool)
    if long_last:
        long_sig[-1] = True
    if short_last:
        short_sig[-1] = True
    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": np.full(n, volume, dtype=np.float64),
            "atr": np.full(n, atr, dtype=np.float64),
            "adv_quote": np.full(n, adv, dtype=np.float64),
            "long_sig": long_sig,
            "short_sig": short_sig,
        },
        index=idx,
    )


def _make_funding(index: pd.DatetimeIndex, rate: float = 0.0) -> pd.Series:
    return pd.Series(np.full(len(index), rate, dtype=np.float64), index=index)


def _make_rules(*syms: str) -> dict[str, SymbolRules]:
    return {
        s: SymbolRules(symbol=s, tick_size=0.01, step_size=0.01, min_notional=5.0, min_qty=0.01)
        for s in syms
    }


def _make_snapshot(
    equity: float = 5000.0,
    wallet: float = 5000.0,
    positions: dict[str, ExchangePosition] | None = None,
    stop_orders: dict[str, list[ExchangeOrder]] | None = None,
    server_time_ms: int = 0,
) -> ExchangeSnapshot:
    return ExchangeSnapshot(
        equity=equity,
        wallet_balance=wallet,
        positions=positions or {},
        stop_orders=stop_orders or {},
        server_time_ms=server_time_ms,
    )


class FakeExecutor:
    def __init__(self, *, fail_stop: bool = False, fill_slip: float = 0.001) -> None:
        self.calls: list[tuple] = []
        self.fail_stop = fail_stop
        self.fill_slip = fill_slip
        self._oid = 1
        self.last_price: dict[str, float] = {}

    def _next_id(self, prefix: str) -> str:
        val = f"{prefix}-{self._oid}"
        self._oid += 1
        return val

    def place_market_order(self, symbol, direction, qty, *, reduce_only=False, client_order_id=None):
        self.calls.append(("market", symbol, direction, qty, reduce_only, client_order_id))
        ref = self.last_price.get(symbol, 100.0)
        avg = ref * (1.0 + self.fill_slip * direction)
        return FillResult(
            order_id=self._next_id("m"),
            client_order_id=client_order_id or "",
            symbol=symbol,
            direction=direction,
            qty=qty,
            avg_price=avg,
            fee=qty * avg * 0.0004,
        )

    def place_stop_market(self, symbol, position_direction, qty, stop_price, *, working_type="CONTRACT_PRICE", client_order_id=None):
        self.calls.append(("stop", symbol, position_direction, qty, stop_price, working_type, client_order_id))
        if self.fail_stop:
            raise RuntimeError("stop rejected")
        side = "sell" if position_direction == 1 else "buy"
        return ExchangeOrder(
            order_id=self._next_id("s"),
            client_order_id=client_order_id or "",
            symbol=symbol,
            side=side,
            order_type="STOP_MARKET",
            qty=qty,
            trigger_price=stop_price,
            reduce_only=True,
            is_trigger=True,
        )

    def cancel_stop_order(self, symbol, order_id):
        self.calls.append(("cancel_stop", symbol, order_id))
        return True


def _base_cfg(session_id: str = "demo-test", **overrides) -> LiveConfig:
    params = dict(
        session_id=session_id,
        strategy="ema_cross",
        symbols=("BTCUSDT", "ETHUSDT"),
        warmup_bars=250,
        htf_ema_period=50,
        min_adv_quote=50_000_000.0,
        max_bar_range_pct=0.15,
        max_adverse_funding_rate=0.0005,
        max_concurrent=2,
        max_same_direction=2,
        gross_cap=3.0,
        per_symbol_cap=1.0,
        risk_pct=0.015,
        trailing_atr_mult=6.0,
        reverse_mode="close",
        max_dd_stop=0.25,
    )
    params.update(overrides)
    return LiveConfig(**params)


def test_live_config_guards() -> None:
    with pytest.raises(ValueError):
        _base_cfg(mode="mainnet")
    with pytest.raises(ValueError):
        _base_cfg(session_id="../escape")
    with pytest.raises(ValueError):
        _base_cfg(strategy="")
    with pytest.raises(ValueError):
        _base_cfg(warmup_bars=100, htf_ema_period=200)
    with pytest.raises(ValueError):
        _base_cfg(leverage=50)
    with pytest.raises(ValueError):
        _base_cfg(working_type="INVALID")


def test_client_order_id_and_rounding() -> None:
    cid1 = build_client_order_id("demo-4h", "BTCUSDT", "2026-12-30T04:00:00+00:00", "open")
    cid2 = build_client_order_id("demo-4h", "BTCUSDT", "2026-12-30T04:00:00+00:00", "open")
    cid3 = build_client_order_id("demo-4h", "BTCUSDT", "2026-12-30T04:00:00+00:00", "stop")
    assert cid1 == cid2
    assert cid1 != cid3
    assert len(cid1) <= 36
    assert round_qty_floor(1.239, 0.01) == pytest.approx(1.23)
    assert round_price_tick(10.012, 1, 0.01) == pytest.approx(10.02)
    assert round_price_tick(10.019, -1, 0.01) == pytest.approx(10.01)


def test_binance_demo_executor_uses_demo_trading_and_algo_stops() -> None:
    fake_ccxt_ex = MagicMock()
    fake_ccxt_ex.market.return_value = {
        "precision": {"price": 0.1, "amount": 0.001},
        "limits": {"cost": {"min": 5.0}, "amount": {"min": 0.001}},
    }
    fake_ccxt_ex.fetch_time.return_value = 1_767_000_000_000
    fake_ccxt_ex.fetch_balance.return_value = {
        "info": {"assets": [{"asset": "USDT", "walletBalance": "4900", "marginBalance": "5012.5"}]}
    }
    fake_ccxt_ex.fetch_positions.return_value = [
        {
            "symbol": "BTC/USDT:USDT",
            "side": "long",
            "contracts": 0.1,
            "entryPrice": 50000.0,
            "unrealizedPnl": 112.5,
            "info": {"positionSide": "BOTH"},
        }
    ]
    fake_ccxt_ex.fetch_open_orders.return_value = [
        {"id": "a1", "clientOrderId": "c1", "side": "sell", "type": "market", "amount": 0.1, "triggerPrice": 47000.0, "reduceOnly": True}
    ]
    fake_ccxt_ex.create_order.side_effect = [
        {"id": "m1", "clientOrderId": "cid-m1", "filled": 0.1, "average": 50010.0, "fee": {"cost": 2.0}, "status": "closed"},
        {"id": "s1", "clientOrderId": "cid-s1", "side": "sell", "type": "STOP_MARKET", "amount": 0.1, "triggerPrice": 47000.0, "reduceOnly": True, "status": "open"},
    ]
    with patch("ccxt.binanceusdm", return_value=fake_ccxt_ex):
        ex = BinanceDemoExecutor("k", "s")
    fake_ccxt_ex.enable_demo_trading.assert_called_once_with(True)
    fake_ccxt_ex.set_sandbox_mode.assert_not_called()

    rules = ex.fetch_symbol_rules(("BTCUSDT",))
    assert rules["BTCUSDT"].step_size == 0.001
    snap = ex.fetch_snapshot(("BTCUSDT",))
    assert snap.equity == pytest.approx(5012.5)
    assert snap.wallet_balance == pytest.approx(4900.0)
    assert snap.positions["BTCUSDT"].qty == pytest.approx(0.1)
    assert snap.stop_orders["BTCUSDT"][0].order_id == "a1"

    fill = ex.place_market_order("BTCUSDT", 1, 0.1009, client_order_id="cid-m1")
    assert fill.qty == pytest.approx(0.1)
    assert fake_ccxt_ex.create_order.call_args_list[0].args == ("BTC/USDT:USDT", "market", "buy", 0.1, None, {"newClientOrderId": "cid-m1"})

    stop = ex.place_stop_market("BTCUSDT", 1, 0.1, 47000.09, working_type="MARK_PRICE", client_order_id="cid-s1")
    assert stop.order_id == "s1"
    stop_params = fake_ccxt_ex.create_order.call_args_list[1].args[5]
    assert stop_params == {
        "triggerPrice": 47000.0,
        "reduceOnly": True,
        "workingType": "MARK_PRICE",
        "newClientOrderId": "cid-s1",
    }

    assert ex.cancel_stop_order("BTCUSDT", "s1") is True
    fake_ccxt_ex.cancel_order.assert_called_once_with("s1", "BTC/USDT:USDT", params={"trigger": True})


def test_executor_enriches_missing_avg_and_fee() -> None:
    fake_ccxt_ex = MagicMock()
    fake_ccxt_ex.market.return_value = {
        "precision": {"price": 0.1, "amount": 0.001},
        "limits": {"cost": {"min": 5.0}, "amount": {"min": 0.001}},
    }
    fake_ccxt_ex.create_order.return_value = {
        "id": "m9",
        "clientOrderId": "cid-m9",
        "filled": 0.01,
        "average": None,
        "price": None,
        "status": "closed",
    }
    fake_ccxt_ex.fetch_order.return_value = {"id": "m9", "average": 50000.0, "filled": 0.01}
    fake_ccxt_ex.fetch_my_trades.return_value = [
        {"order": "m9", "amount": 0.01, "price": 50000.0, "fee": {"cost": 0.2}}
    ]
    ex = BinanceDemoExecutor("k", "s", exchange=fake_ccxt_ex)
    ex.fetch_symbol_rules(("BTCUSDT",))
    fill = ex.place_market_order("BTCUSDT", 1, 0.01, client_order_id="cid-m9")
    assert fill.avg_price == pytest.approx(50000.0)
    assert fill.fee == pytest.approx(0.2)


def test_executor_duplicate_order_idempotency_and_hedge_guard() -> None:
    fake_ccxt_ex = MagicMock()
    fake_ccxt_ex.market.return_value = {
        "precision": {"price": 0.1, "amount": 0.01},
        "limits": {"cost": {"min": 5.0}, "amount": {"min": 0.01}},
    }
    fake_ccxt_ex.create_order.side_effect = [
        RuntimeError("-4116 ClientOrderId is duplicated"),
        RuntimeError("-4116 ClientAlgoId is duplicated"),
    ]
    fake_ccxt_ex.fetch_order.return_value = {
        "id": "existing-m",
        "clientOrderId": "cid-1",
        "filled": 0.5,
        "average": 100.0,
        "status": "closed",
    }
    fake_ccxt_ex.fetch_open_orders.return_value = [
        {"id": "existing-s", "clientOrderId": "cid-s", "side": "sell", "type": "STOP_MARKET", "amount": 0.5, "triggerPrice": 90.0, "reduceOnly": True}
    ]
    ex = BinanceDemoExecutor("k", "s", exchange=fake_ccxt_ex)
    ex.fetch_symbol_rules(("BTCUSDT",))
    fill = ex.place_market_order("BTCUSDT", 1, 0.5, client_order_id="cid-1")
    assert fill.order_id == "existing-m"
    stop = ex.place_stop_market("BTCUSDT", 1, 0.5, 90.0, client_order_id="cid-s")
    assert stop.order_id == "existing-s"

    fake_ccxt_ex.fetch_time.return_value = 1_767_000_000_000
    fake_ccxt_ex.fetch_balance.return_value = {"USDT": {"total": 1000.0}}
    fake_ccxt_ex.fetch_positions.return_value = [
        {"symbol": "BTC/USDT:USDT", "side": "long", "contracts": 0.1, "info": {"positionSide": "LONG"}}
    ]
    with pytest.raises(RuntimeError, match="Hedge mode"):
        ex.fetch_snapshot(("BTCUSDT",))


def test_reconcile_cases(tmp_path: Path) -> None:
    cfg = _base_cfg()
    fx = FakeExecutor()
    eng = LiveEngine(cfg, fx, run_dir=tmp_path)
    rules = _make_rules("BTCUSDT", "ETHUSDT")
    now_ts = pd.Timestamp("2026-12-30T12:00:00Z")

    eng.state.positions["BTCUSDT"] = LivePosition(
        "BTCUSDT", 1, 1.0, 100.0, now_ts, 90.0, stop_order_id="old-s"
    )
    stray = ExchangeOrder("stray-1", "c", "BTCUSDT", "sell", "STOP_MARKET", 1.0, 90.0, True, True)
    snap_ext = _make_snapshot(stop_orders={"BTCUSDT": [stray]})
    issues = eng.reconcile(snap_ext, rules, now_ts)
    assert "BTCUSDT" not in eng.state.positions
    assert any("EXTERNAL_CLOSE" in x for x in issues)
    assert ("cancel_stop", "BTCUSDT", "stray-1") in fx.calls

    fx.calls.clear()
    snap_unexp = _make_snapshot(positions={"ETHUSDT": ExchangePosition("ETHUSDT", -1, 2.0, 50.0)})
    issues = eng.reconcile(snap_unexp, rules, now_ts)
    assert eng.state.reconcile_halted is True
    assert any("UNEXPECTED_EXCHANGE_POS" in x for x in issues)

    eng.state.positions["ETHUSDT"] = LivePosition(
        "ETHUSDT", -1, 2.0, 50.0, now_ts, 60.0, stop_order_id=None
    )
    fx.calls.clear()
    snap_nostop = _make_snapshot(positions={"ETHUSDT": ExchangePosition("ETHUSDT", -1, 2.0, 50.0)})
    issues = eng.reconcile(snap_nostop, rules, now_ts)
    assert eng.state.reconcile_halted is False
    assert any("MISSING_STOP" in x for x in issues)
    assert eng.state.positions["ETHUSDT"].stop_order_id is not None

    fx.calls.clear()
    s_wide = ExchangeOrder("s-wide", "c1", "ETHUSDT", "buy", "MARKET", 2.0, 62.0, True, True)
    s_tight = ExchangeOrder("s-tight", "c2", "ETHUSDT", "buy", "MARKET", 2.0, 58.0, True, True)
    snap_dup = _make_snapshot(
        positions={"ETHUSDT": ExchangePosition("ETHUSDT", -1, 2.0, 50.0)},
        stop_orders={"ETHUSDT": [s_wide, s_tight]},
    )
    eng.reconcile(snap_dup, rules, now_ts)
    assert eng.state.positions["ETHUSDT"].stop_order_id == "s-tight"
    assert eng.state.positions["ETHUSDT"].stop_price == pytest.approx(58.0)
    assert ("cancel_stop", "ETHUSDT", "s-wide") in fx.calls


def test_process_latest_bar_anchor_entry_and_stop_failure(tmp_path: Path) -> None:
    cfg = _base_cfg(symbols=("BTCUSDT",))
    fx = FakeExecutor(fill_slip=0.001)
    fx.last_price["BTCUSDT"] = 100.0
    eng = LiveEngine(cfg, fx, run_dir=tmp_path / "ok")
    rules = _make_rules("BTCUSDT")

    f1 = _make_frame(260, long_last=True)
    d1 = {"BTCUSDT": SymbolData("BTCUSDT", f1, _make_funding(f1.index))}
    t_close_ms = int((f1.index[-1] + pd.Timedelta(hours=4) + pd.Timedelta(seconds=10)).timestamp() * 1000)
    assert eng.process_latest_bar(d1, _make_snapshot(server_time_ms=t_close_ms), rules, {"BTCUSDT": 100.0}, start_from_now=True) == 0
    assert fx.calls == []

    f2 = _make_frame(261, long_last=True)
    d2 = {"BTCUSDT": SymbolData("BTCUSDT", f2, _make_funding(f2.index))}
    t2_ms = int((f2.index[-1] + pd.Timedelta(hours=4) + pd.Timedelta(seconds=10)).timestamp() * 1000)
    assert eng.process_latest_bar(d2, _make_snapshot(server_time_ms=t2_ms), rules, {"BTCUSDT": 100.0}) == 1
    assert [c[0] for c in fx.calls] == ["market", "stop"]
    assert "BTCUSDT" in eng.state.positions
    with open(eng.executions_path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert float(rows[0]["slippage_bps"]) == pytest.approx(10.0, abs=0.05)

    fx_ref = FakeExecutor(fill_slip=0.0)
    fx_ref.last_price["BTCUSDT"] = 100.0
    refreshed = _make_snapshot(equity=4999.5, wallet=4999.7, server_time_ms=t2_ms)
    fx_ref.fetch_snapshot = MagicMock(return_value=refreshed)
    eng_ref = LiveEngine(cfg, fx_ref, run_dir=tmp_path / "refresh")
    eng_ref.state.last_bar_time = f1.index[-1]
    eng_ref.state.peak_equity = 5000.0
    eng_ref.state.day_start_equity = 5000.0
    eng_ref.state.current_day = f1.index[-1].date()
    eng_ref.process_latest_bar(d2, _make_snapshot(server_time_ms=t2_ms), rules, {"BTCUSDT": 100.0})
    fx_ref.fetch_snapshot.assert_called_once_with(("BTCUSDT",))
    assert eng_ref.state.last_equity == pytest.approx(4999.5)
    assert eng_ref.last_snapshot is refreshed
    with open(eng_ref.equity_path, encoding="utf-8") as fh:
        eq_rows = list(csv.DictReader(fh))
    assert float(eq_rows[-1]["equity"]) == pytest.approx(4999.5)
    assert float(eq_rows[-1]["wallet_balance"]) == pytest.approx(4999.7)

    fx_bad = FakeExecutor(fail_stop=True)
    fx_bad.last_price["BTCUSDT"] = 100.0
    eng_bad = LiveEngine(cfg, fx_bad, run_dir=tmp_path / "bad")
    eng_bad.state.last_bar_time = f1.index[-1]
    eng_bad.state.peak_equity = 5000.0
    eng_bad.state.day_start_equity = 5000.0
    eng_bad.state.current_day = f1.index[-1].date()
    eng_bad.process_latest_bar(d2, _make_snapshot(server_time_ms=t2_ms), rules, {"BTCUSDT": 100.0})
    assert [c[0] for c in fx_bad.calls] == ["market", "stop", "market"]
    assert fx_bad.calls[2][4] is True
    assert "BTCUSDT" not in eng_bad.state.positions
    assert eng_bad.state.reconcile_halted is True


def test_filters_trailing_order_flip_stale_and_kill_switch(tmp_path: Path) -> None:
    cfg = _base_cfg(symbols=("BTCUSDT",))
    fx = FakeExecutor(fill_slip=0.0)
    fx.last_price["BTCUSDT"] = 100.0
    eng = LiveEngine(cfg, fx, run_dir=tmp_path / "flt")
    rules = _make_rules("BTCUSDT")
    f_prev = _make_frame(260)
    eng.state.last_bar_time = f_prev.index[-1]
    eng.state.peak_equity = 5000.0
    eng.state.day_start_equity = 5000.0
    eng.state.current_day = f_prev.index[-1].date()

    f_low_adv = _make_frame(261, long_last=True, adv=10_000_000.0)
    t_ms = int((f_low_adv.index[-1] + pd.Timedelta(hours=4) + pd.Timedelta(seconds=10)).timestamp() * 1000)
    eng.process_latest_bar(
        {"BTCUSDT": SymbolData("BTCUSDT", f_low_adv, _make_funding(f_low_adv.index))},
        _make_snapshot(server_time_ms=t_ms),
        rules,
        {"BTCUSDT": 100.0},
    )
    assert fx.calls == []

    fx_tr = FakeExecutor(fill_slip=0.0)
    eng_tr = LiveEngine(cfg, fx_tr, run_dir=tmp_path / "trail")
    eng_tr.state.last_bar_time = f_prev.index[-1]
    eng_tr.state.peak_equity = 5000.0
    eng_tr.state.day_start_equity = 5000.0
    eng_tr.state.current_day = f_prev.index[-1].date()
    eng_tr.state.positions["BTCUSDT"] = LivePosition(
        "BTCUSDT", 1, 1.0, 100.0, f_prev.index[-1], 88.0, stop_order_id="old-stop"
    )
    f_up = _make_frame(261, base_price=110.0, atr=1.0)
    old_ord = ExchangeOrder("old-stop", "c0", "BTCUSDT", "sell", "STOP_MARKET", 1.0, 88.0, True, True)
    stale_ms = int((f_up.index[-1] + pd.Timedelta(hours=5)).timestamp() * 1000)
    snap_tr = _make_snapshot(
        equity=5010.0,
        positions={"BTCUSDT": ExchangePosition("BTCUSDT", 1, 1.0, 100.0)},
        stop_orders={"BTCUSDT": [old_ord]},
        server_time_ms=stale_ms,
    )
    eng_tr.process_latest_bar(
        {"BTCUSDT": SymbolData("BTCUSDT", f_up, _make_funding(f_up.index))},
        snap_tr,
        rules,
        {"BTCUSDT": 110.0},
    )
    assert [c[0] for c in fx_tr.calls] == ["stop", "cancel_stop"]
    assert fx_tr.calls[0][4] == pytest.approx(104.0)
    assert fx_tr.calls[1][2] == "old-stop"

    fx_fl = FakeExecutor(fill_slip=0.0)
    fx_fl.last_price["BTCUSDT"] = 100.0
    eng_fl = LiveEngine(_base_cfg(symbols=("BTCUSDT",), reverse_mode="flip"), fx_fl, run_dir=tmp_path / "flip")
    eng_fl.state.last_bar_time = f_prev.index[-1]
    eng_fl.state.peak_equity = 5000.0
    eng_fl.state.day_start_equity = 5000.0
    eng_fl.state.current_day = f_prev.index[-1].date()
    eng_fl.state.positions["BTCUSDT"] = LivePosition(
        "BTCUSDT", 1, 1.0, 100.0, f_prev.index[-1], 88.0, stop_order_id="old-stop"
    )
    f_flip = _make_frame(261, base_price=100.0, atr=2.0, short_last=True)
    snap_fl = _make_snapshot(
        equity=5000.0,
        positions={"BTCUSDT": ExchangePosition("BTCUSDT", 1, 1.0, 100.0)},
        stop_orders={"BTCUSDT": [old_ord]},
        server_time_ms=t_ms,
    )
    eng_fl.process_latest_bar(
        {"BTCUSDT": SymbolData("BTCUSDT", f_flip, _make_funding(f_flip.index))},
        snap_fl,
        rules,
        {"BTCUSDT": 100.0},
    )
    assert [c[0] for c in fx_fl.calls] == ["market", "cancel_stop", "market", "stop"]
    assert eng_fl.state.positions["BTCUSDT"].direction == -1
    assert eng_fl.state.positions["BTCUSDT"].bars_held == 0

    fx_ks = FakeExecutor(fill_slip=0.0)
    fx_ks.last_price["BTCUSDT"] = 100.0
    eng_ks = LiveEngine(cfg, fx_ks, run_dir=tmp_path / "ks")
    eng_ks.state.last_bar_time = f_prev.index[-1]
    eng_ks.state.peak_equity = 5000.0
    eng_ks.state.day_start_equity = 4000.0
    eng_ks.state.current_day = f_prev.index[-1].date()
    eng_ks.state.positions["BTCUSDT"] = LivePosition(
        "BTCUSDT", 1, 1.0, 100.0, f_prev.index[-1], 88.0, stop_order_id="old-stop"
    )
    snap_ks = _make_snapshot(
        equity=3700.0,
        positions={"BTCUSDT": ExchangePosition("BTCUSDT", 1, 1.0, 100.0)},
        stop_orders={"BTCUSDT": [old_ord]},
        server_time_ms=t_ms,
    )
    eng_ks.process_latest_bar(
        {"BTCUSDT": SymbolData("BTCUSDT", f_low_adv, _make_funding(f_low_adv.index))},
        snap_ks,
        rules,
        {"BTCUSDT": 100.0},
    )
    assert eng_ks.state.kill_switch_active is True
    assert [c[0] for c in fx_ks.calls] == ["market", "cancel_stop"]
    assert "BTCUSDT" not in eng_ks.state.positions


def test_dry_run_meta_mismatch_and_cli_dotenv(tmp_path: Path, monkeypatch) -> None:
    cfg = _base_cfg(symbols=("BTCUSDT",), dry_run=True)
    fx = FakeExecutor()
    eng = LiveEngine(cfg, fx, run_dir=tmp_path / "meta")
    f1 = _make_frame(260, long_last=True)
    eng.state.last_bar_time = f1.index[-2]
    eng.state.peak_equity = 5000.0
    eng.state.day_start_equity = 5000.0
    eng.state.current_day = f1.index[-2].date()
    t_ms = int((f1.index[-1] + pd.Timedelta(hours=4) + pd.Timedelta(seconds=10)).timestamp() * 1000)
    eng.process_latest_bar(
        {"BTCUSDT": SymbolData("BTCUSDT", f1, _make_funding(f1.index))},
        _make_snapshot(server_time_ms=t_ms),
        _make_rules("BTCUSDT"),
        {"BTCUSDT": 100.0},
    )
    assert fx.calls == []
    saved = json.loads(eng.state_path.read_text(encoding="utf-8"))
    assert saved["bars_processed"] == 1
    with pytest.raises(ValueError, match="meta mismatch"):
        LiveEngine(_base_cfg(symbols=("BTCUSDT",), risk_pct=0.02), fx, run_dir=tmp_path / "meta")

    env_path = tmp_path / ".env"
    env_path.write_text('BINANCE_DEMO_KEY="abc"\n# comment\nBINANCE_DEMO_SECRET=xyz\n', encoding="utf-8")
    monkeypatch.delenv("BINANCE_DEMO_KEY", raising=False)
    monkeypatch.delenv("BINANCE_DEMO_SECRET", raising=False)
    run_live.load_dotenv_file(env_path)
    assert run_live.os.environ["BINANCE_DEMO_KEY"] == "abc"
    assert run_live.os.environ["BINANCE_DEMO_SECRET"] == "xyz"

    monkeypatch.delenv("BINANCE_DEMO_KEY", raising=False)
    monkeypatch.delenv("BINANCE_DEMO_SECRET", raising=False)
    monkeypatch.setattr(run_live, "load_dotenv_file", lambda _p: None)
    rc = run_live.run(["--session", "s1", "--strategy", "ema_cross", "--status"])
    assert rc == 2
