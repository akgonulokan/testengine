from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
import pytest

from src.config import Period
from src.data.manifest import build_manifest, write_manifest
from src.data.snapshot import load_snapshot
from src.engine.accounting import AccountingError
from src.engine.fills import FillConfig, FillModel
from src.engine.portfolio import PortfolioEngine, SymbolData, _last_known_funding_series
from src.paper.runner import PaperConfig, PaperEngine
from src.pipeline import load_symbol_data
from src.strategies.kama_start import KamaStartQualityStrategy, KamaStartV2Params


def _build_4h_trend_snapshot(tmp_path, n: int = 900, snapshot_id: str = "synth-4h"):
    syms = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
    root = tmp_path / "snapshots" / snapshot_id
    (root / "ohlcv").mkdir(parents=True)
    (root / "funding").mkdir(parents=True)

    idx = pd.date_range("2025-01-01", periods=n, freq="4h", tz="UTC")
    for i, sym in enumerate(syms):
        rng = np.random.default_rng(100 + i)
        t = np.arange(n, dtype=np.float64)
        rets = (
            0.0045 * np.sin(2.0 * np.pi * t / 180.0 + i * 0.4)
            + 0.0065 * np.sin(2.0 * np.pi * t / 37.0 + i * 0.9)
            + rng.normal(0.0, 0.008, n)
        )
        close = 100.0 * (i + 1) * np.exp(np.cumsum(rets))
        open_ = np.concatenate([[100.0 * (i + 1)], close[:-1]])
        spread = rng.uniform(0.002, 0.012, n)
        high = np.maximum(open_, close) * (1.0 + spread)
        low = np.minimum(open_, close) * (1.0 - spread)
        vol = rng.uniform(8e5, 2e6, n) / close
        df = pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": vol},
            index=idx,
        )
        df.to_parquet(root / "ohlcv" / f"{sym}_4h.parquet")

        f_idx = idx[::2]
        funding = pd.DataFrame(
            {"funding_rate": np.full(len(f_idx), 0.0001)}, index=f_idx
        )
        funding.to_parquet(root / "funding" / f"{sym}.parquet")

    meta = {
        s: {"tick_size": 0.01, "step_size": 0.001, "min_notional": 5.0, "mmr": 0.005}
        for s in syms
    }
    manifest = build_manifest(
        root=root,
        snapshot_id=snapshot_id,
        symbols=list(syms),
        timeframe="4h",
        start=str(idx[0]),
        end=str(idx[-1]),
        symbol_meta=meta,
    )
    write_manifest(root / "manifest.json", manifest)
    return root.parent, snapshot_id, syms, str(idx[220].date()), str(idx[-1].date())


def test_last_known_funding_series_resets_on_zero():
    idx = pd.date_range("2024-01-01", periods=6, freq="4h", tz="UTC")
    funding = pd.Series([0.001, 0.0], index=[idx[0], idx[2]], name="funding_rate")
    out = _last_known_funding_series(funding, idx)
    assert out[0] == pytest.approx(0.001)
    assert out[1] == pytest.approx(0.001)
    assert out[2] == pytest.approx(0.0)
    assert out[5] == pytest.approx(0.0)


def test_round_price_and_qty_decimal_precision():
    fm = FillModel(FillConfig())
    assert fm.round_price(2000.01, 1, tick_size=0.01) == 2000.01
    assert fm.round_price(3123.45, 1, tick_size=0.01) == 3123.45
    assert fm.round_price(80000.20, -1, tick_size=0.01) == 80000.2
    assert fm.round_qty(1.23, step_size=0.01) == 1.23


def test_paper_state_meta_mismatch_raises(tmp_path):
    cfg1 = PaperConfig(session_id="meta_chk", init_cash=2500.0, strategy="kama_start_v2", timeframe="4h")
    eng1 = PaperEngine(cfg1, run_dir=tmp_path / "meta_chk")
    eng1.save_state()

    cfg_bad_cash = PaperConfig(session_id="meta_chk", init_cash=10000.0, strategy="kama_start_v2", timeframe="4h")
    with pytest.raises(ValueError, match="meta uyuşmazlığı"):
        PaperEngine(cfg_bad_cash, run_dir=tmp_path / "meta_chk")

    cfg_bad_strat = PaperConfig(session_id="meta_chk", init_cash=2500.0, strategy="kama_start_v1", timeframe="4h")
    with pytest.raises(ValueError, match="meta uyuşmazlığı"):
        PaperEngine(cfg_bad_strat, run_dir=tmp_path / "meta_chk")


def test_paper_kill_switch_closes_open_positions(tmp_path):
    idx = pd.date_range("2024-01-01", periods=6, freq="4h", tz="UTC")
    frame = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0, 94.0, 94.0, 94.0],
            "high": [100.5, 100.5, 100.5, 94.5, 94.5, 94.5],
            "low": [99.5, 99.5, 94.0, 93.5, 93.5, 93.5],
            "close": [100.0, 100.0, 94.0, 94.0, 94.0, 94.0],
            "volume": np.full(6, 1e6),
            "atr": np.full(6, 2.0),
            "adv_quote": np.full(6, 1e12),
            "long_sig": [True, False, False, False, False, False],
            "short_sig": np.zeros(6, dtype=bool),
        },
        index=idx,
    )
    data = {"BTCUSDT": SymbolData("BTCUSDT", frame, None)}
    cfg = PaperConfig(
        session_id="ks_close",
        init_cash=1000.0,
        risk_pct=0.10,
        trailing_atr_mult=5.0,
        per_symbol_cap=2.0,
        gross_cap=2.0,
        max_dd_stop=0.05,
        mmr_map={"BTCUSDT": 0.004},
        symbol_meta={"BTCUSDT": {"tick_size": 0.01, "step_size": 0.001, "min_notional": 5.0}},
    )
    eng = PaperEngine(cfg, run_dir=tmp_path / "ks_close")
    eng.process_series(data)

    assert eng.state.kill_switch_active is True
    assert eng.acct.count() == 0
    assert len(eng.trades) == 1
    assert eng.trades[0].reason == "KILL_SWITCH"


def test_htf_ema_filter_and_parity(tmp_path):
    snap_root, snap_id, syms, start_s, end_s = _build_4h_trend_snapshot(tmp_path)
    snap = load_snapshot(snap_id, root=snap_root)
    data = load_symbol_data(snap, KamaStartQualityStrategy, KamaStartV2Params(), symbols=list(syms))
    entries = snap.manifest["symbols"]
    mmr_map = {s: float(entries[s]["mmr"]) for s in syms}
    meta_map = {
        s: {
            "tick_size": float(entries[s]["tick_size"]),
            "step_size": float(entries[s]["step_size"]),
            "min_notional": float(entries[s]["min_notional"]),
        }
        for s in syms
    }

    pcfg = PaperConfig(
        session_id="htf_parity_chk",
        strategy="kama_start_v2",
        timeframe="4h",
        symbols=tuple(syms),
        init_cash=2500.0,
        risk_pct=0.015,
        trailing_atr_mult=6.0,
        reverse_mode="close",
        max_concurrent=12,
        max_same_direction=6,
        gross_cap=3.0,
        per_symbol_cap=1.0,
        max_dd_stop=None,
        htf_ema_period=168,
        mmr_map=mmr_map,
        symbol_meta=meta_map,
    )
    paper_eng = PaperEngine(pcfg, run_dir=tmp_path / "htf_paper")
    paper_eng.process_series(data, start=start_s, end=end_s)

    bt_res = PortfolioEngine(pcfg.to_portfolio_config()).run(
        data, period=Period("PARITY", start_s, end_s)
    )
    bt_non_eod = [t for t in bt_res.trades if t.reason != "EOD"]
    assert len(paper_eng.trades) == len(bt_non_eod) > 0
    assert any(r["reason"] == "htf_trend_filter" for r in paper_eng.rejections)
    for pt, bt in zip(paper_eng.trades, bt_non_eod):
        assert pt.symbol == bt.symbol and pt.direction == bt.direction
        assert pt.entry_time == bt.entry_time and pt.exit_time == bt.exit_time
        assert pt.reason == bt.reason
        assert abs(pt.net_pnl - bt.net_pnl) < 1e-8


def test_cli_verify_parity_passes_with_real_trade_fields(tmp_path, capsys):
    from scripts.run_paper import run as run_paper_cli

    snap_root, snap_id, syms, start_s, end_s = _build_4h_trend_snapshot(tmp_path)
    run_dir = tmp_path / "p_cli"
    code = run_paper_cli(
        [
            "--session",
            "p_cli",
            "--run-dir",
            str(run_dir),
            "--snapshot-root",
            str(snap_root),
            "--replay-snapshot",
            snap_id,
            "--strategy",
            "kama_start_v2",
            "--symbols",
            *syms,
            "--init-cash",
            "5000",
            "--risk-pct",
            "0.015",
            "--trailing-atr",
            "6.0",
            "--reverse-mode",
            "close",
            "--max-concurrent",
            "12",
            "--max-same-direction",
            "6",
            "--gross-cap",
            "3.0",
            "--per-symbol-cap",
            "1.0",
            "--htf-ema-period",
            "168",
            "--start",
            start_s,
            "--end",
            end_s,
            "--verify-parity",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0, out
    assert "PARITY OK" in out


def test_paper_gap_detection_raises_on_missing_bars(tmp_path):
    idx = pd.date_range("2024-01-01", periods=20, freq="4h", tz="UTC")
    frame = pd.DataFrame(
        {
            "open": np.full(20, 100.0),
            "high": np.full(20, 101.0),
            "low": np.full(20, 99.0),
            "close": np.full(20, 100.0),
            "volume": np.full(20, 1e6),
            "atr": np.full(20, 2.0),
            "adv_quote": np.full(20, 1e12),
            "long_sig": np.zeros(20, dtype=bool),
            "short_sig": np.zeros(20, dtype=bool),
        },
        index=idx,
    )
    cfg = PaperConfig(
        session_id="gap_chk",
        mmr_map={"BTCUSDT": 0.004},
        symbol_meta={"BTCUSDT": {"tick_size": 0.01, "step_size": 0.001, "min_notional": 5.0}},
    )
    eng = PaperEngine(cfg, run_dir=tmp_path / "gap_chk")
    eng.process_series({"BTCUSDT": SymbolData("BTCUSDT", frame.iloc[:10].copy(), None)})

    with pytest.raises(ValueError, match="Veri kopması"):
        eng.process_series({"BTCUSDT": SymbolData("BTCUSDT", frame.iloc[15:].copy(), None)})


def test_paper_buffered_io_writes_nothing_on_mid_bar_error(tmp_path, monkeypatch):
    idx = pd.date_range("2024-01-01", periods=4, freq="4h", tz="UTC")
    frame = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0, 100.0],
            "high": [100.5, 100.5, 100.5, 100.5],
            "low": [99.5, 99.5, 90.0, 99.5],
            "close": [100.0, 100.0, 100.0, 100.0],
            "volume": np.full(4, 1e6),
            "atr": np.full(4, 2.0),
            "adv_quote": np.full(4, 1e12),
            "long_sig": [True, False, False, False],
            "short_sig": np.zeros(4, dtype=bool),
        },
        index=idx,
    )
    cfg = PaperConfig(
        session_id="buf_err",
        init_cash=1000.0,
        risk_pct=0.05,
        trailing_atr_mult=2.0,
        max_dd_stop=None,
        mmr_map={"BTCUSDT": 0.004},
        symbol_meta={"BTCUSDT": {"tick_size": 0.01, "step_size": 0.001, "min_notional": 5.0}},
    )
    run_dir = tmp_path / "buf_err"
    eng = PaperEngine(cfg, run_dir=run_dir)
    eng.process_series({"BTCUSDT": SymbolData("BTCUSDT", frame.iloc[:2].copy(), None)})
    eq_before = eng.equity_path.read_text(encoding="utf-8")
    assert not eng.trades_path.exists()

    orig_equity = eng.acct.equity

    def corrupt_on_close(marks):
        if not eng.acct.positions:
            eng.acct.cash += 123.0
        return orig_equity(marks)

    monkeypatch.setattr(eng.acct, "equity", corrupt_on_close)
    with pytest.raises(AccountingError):
        eng.process_series({"BTCUSDT": SymbolData("BTCUSDT", frame, None)})

    assert not eng.trades_path.exists()
    assert eng.equity_path.read_text(encoding="utf-8") == eq_before


def test_session_lock_blocks_live_pid_and_cleans_dead_pid(tmp_path):
    from scripts.run_paper import _session_lock

    run_dir = tmp_path / "lock_test"
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = run_dir / "session.lock"

    lock_path.write_text(str(os.getpid()), encoding="ascii")
    old_t = time.time() - 1000
    os.utime(lock_path, (old_t, old_t))
    with pytest.raises(RuntimeError, match="Oturum kilidi aktif"):
        with _session_lock("lock_test", run_dir=run_dir):
            pass
    assert lock_path.exists()

    lock_path.write_text("999999", encoding="ascii")
    with _session_lock("lock_test", run_dir=run_dir):
        assert lock_path.exists()
        assert lock_path.read_text(encoding="ascii").strip() == str(os.getpid())
    assert not lock_path.exists()


def test_extended_meta_checks_reverse_mode_and_backfills_legacy_state(tmp_path):
    run_dir = tmp_path / "meta_ext"
    cfg_init = PaperConfig(
        session_id="meta_ext",
        init_cash=2500.0,
        reverse_mode="close",
        cost_profile="realistic",
    )
    eng = PaperEngine(cfg_init, run_dir=run_dir)
    eng.save_state()

    payload = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    for k in ("reverse_mode", "cost_profile", "enable_trailing", "use_strategy_exit"):
        payload["meta"].pop(k, None)
    (run_dir / "state.json").write_text(json.dumps(payload), encoding="utf-8")

    eng_reloaded = PaperEngine(cfg_init, run_dir=run_dir)
    assert eng_reloaded.state.meta["reverse_mode"] == "close"
    assert eng_reloaded.state.meta["cost_profile"] == "realistic"
    eng_reloaded.save_state()

    with pytest.raises(ValueError, match="reverse_mode"):
        PaperEngine(
            PaperConfig(session_id="meta_ext", init_cash=2500.0, reverse_mode="none", cost_profile="realistic"),
            run_dir=run_dir,
        )
    with pytest.raises(ValueError, match="cost_profile"):
        PaperEngine(
            PaperConfig(session_id="meta_ext", init_cash=2500.0, reverse_mode="close", cost_profile="conservative"),
            run_dir=run_dir,
        )


def test_backtest_cli_supports_risk_and_htf_flags(tmp_path, capsys):
    from scripts.run_backtest import run as run_bt_cli

    snap_root, snap_id, syms, start_s, end_s = _build_4h_trend_snapshot(tmp_path)
    out_dir = tmp_path / "bt_runs"
    code = run_bt_cli(
        [
            "--snapshot-root",
            str(snap_root),
            "--snapshot-id",
            snap_id,
            "--strategy",
            "kama_start_v2",
            "--symbols",
            syms[0],
            syms[1],
            "--start",
            start_s,
            "--end",
            end_s,
            "--init-cash",
            "5000",
            "--risk-pct",
            "0.015",
            "--trailing-atr",
            "6.0",
            "--reverse-mode",
            "close",
            "--cost-profile",
            "realistic",
            "--max-concurrent",
            "12",
            "--max-same-direction",
            "6",
            "--gross-cap",
            "3.0",
            "--per-symbol-cap",
            "1.0",
            "--min-adv-usd",
            "50000000",
            "--max-bar-range-pct",
            "0.15",
            "--max-adverse-funding",
            "0.0005",
            "--htf-ema-period",
            "168",
            "--out",
            str(out_dir),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0, out
    assert "METRİKLER" in out
