from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.engine.portfolio import PortfolioEngine, SymbolData
from src.paper.runner import PaperConfig, PaperEngine
from src.strategies.kama_start import KamaStartQualityStrategy


def _synth_data(n: int = 500) -> dict[str, SymbolData]:
    idx = pd.date_range("2024-01-01", periods=n, freq="4h", tz="UTC")
    strat = KamaStartQualityStrategy()
    out: dict[str, SymbolData] = {}
    for seed, sym in ((11, "BNBUSDT"), (22, "BTCUSDT"), (33, "ETHUSDT")):
        rng = np.random.default_rng(seed)
        rets = rng.normal(0.0, 0.012, n) + 0.008 * np.sin(np.arange(n) / 14.0)
        close = 100.0 * np.exp(np.cumsum(rets))
        open_ = np.concatenate([[100.0], close[:-1]])
        high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.008, n))
        low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.008, n))
        raw = pd.DataFrame(
            {
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": np.full(n, 50_000.0),
            },
            index=idx,
        )
        feat = strat.build_features(raw)
        funding = pd.Series(
            np.full(n // 2, 0.0001),
            index=idx[::2],
            name="funding_rate",
        )
        out[sym] = SymbolData(sym, feat, funding)
    return out


@pytest.mark.parametrize("rev_mode", ["none", "close"])
def test_paper_engine_exact_parity_with_portfolio_engine(tmp_path, rev_mode):
    data = _synth_data(500)
    meta = {
        s: {"tick_size": 0.01, "step_size": 0.001, "min_notional": 5.0}
        for s in data
    }
    mmr = {s: 0.005 for s in data}

    cfg = PaperConfig(
        session_id=f"parity_{rev_mode}",
        trailing_atr_mult=4.0,
        reverse_mode=rev_mode,
        max_dd_stop=None,
        mmr_map=mmr,
        symbol_meta=meta,
    )
    paper = PaperEngine(cfg, run_dir=tmp_path / f"paper_{rev_mode}")
    processed = paper.process_series(data)
    assert processed == 500

    bt_res = PortfolioEngine(cfg.to_portfolio_config()).run(data)
    bt_non_eod = [t for t in bt_res.trades if t.reason != "EOD"]

    assert len(paper.trades) == len(bt_non_eod)
    for pt, bt in zip(paper.trades, bt_non_eod):
        assert pt.symbol == bt.symbol
        assert pt.direction == bt.direction
        assert pt.entry_time == bt.entry_time
        assert pt.exit_time == bt.exit_time
        assert pt.reason == bt.reason
        assert pt.qty == pytest.approx(bt.qty, abs=1e-12)
        assert pt.entry_price == pytest.approx(bt.entry_price, abs=1e-9)
        assert pt.exit_price == pytest.approx(bt.exit_price, abs=1e-9)
        assert pt.net_pnl == pytest.approx(bt.net_pnl, abs=1e-8)

    eq_df = pd.read_csv(paper.equity_path)
    assert len(eq_df) == 500
    assert np.allclose(
        eq_df["equity"].to_numpy()[:-1],
        bt_res.equity.to_numpy()[:-1],
        atol=1e-7,
        rtol=0.0,
    )


def test_paper_state_persistence_across_restart(tmp_path):
    data = _synth_data(500)
    meta = {
        s: {"tick_size": 0.01, "step_size": 0.001, "min_notional": 5.0}
        for s in data
    }
    mmr = {s: 0.005 for s in data}

    cfg_full = PaperConfig(
        session_id="full",
        trailing_atr_mult=4.0,
        reverse_mode="close",
        mmr_map=mmr,
        symbol_meta=meta,
    )
    full_eng = PaperEngine(cfg_full, run_dir=tmp_path / "full")
    full_eng.process_series(data)

    cfg_split = PaperConfig(
        session_id="split",
        trailing_atr_mult=4.0,
        reverse_mode="close",
        mmr_map=mmr,
        symbol_meta=meta,
    )
    split_dir = tmp_path / "split"
    part1 = PaperEngine(cfg_split, run_dir=split_dir)
    mid_ts = data["BTCUSDT"].frame.index[250]
    p1_cnt = part1.process_series(data, end=mid_ts.isoformat())
    assert p1_cnt == 250

    part2 = PaperEngine(cfg_split, run_dir=split_dir)
    p2_cnt = part2.process_series(data)
    assert p2_cnt == 250
    assert part2.state.bars_processed == 500
    assert part2.state.last_equity == pytest.approx(full_eng.state.last_equity, abs=1e-9)

    eq_full = pd.read_csv(full_eng.equity_path)
    eq_split = pd.read_csv(part2.equity_path)
    assert np.allclose(eq_full["equity"].to_numpy(), eq_split["equity"].to_numpy(), atol=1e-9)


def test_paper_kill_switch_blocks_new_entries(tmp_path):
    idx = pd.date_range("2024-01-01", periods=10, freq="4h", tz="UTC")
    frame = pd.DataFrame(
        {
            "open": np.full(10, 100.0),
            "high": np.full(10, 100.5),
            "low": [99.5, 99.5, 90.0, 99.5, 99.5, 99.5, 99.5, 99.5, 99.5, 99.5],
            "close": np.full(10, 100.0),
            "volume": np.full(10, 1e6),
            "atr": np.full(10, 2.0),
            "adv_quote": np.full(10, 1e12),
            "long_sig": [True, False, False, False, True, False, False, False, False, False],
            "short_sig": np.zeros(10, dtype=bool),
        },
        index=idx,
    )
    data = {"BTCUSDT": SymbolData("BTCUSDT", frame, None)}
    cfg = PaperConfig(
        session_id="kill_test",
        risk_pct=0.05,
        trailing_atr_mult=1.0,
        per_symbol_cap=5.0,
        max_dd_stop=0.02,
        mmr_map={"BTCUSDT": 0.004},
        symbol_meta={"BTCUSDT": {"tick_size": 0.01, "step_size": 0.001, "min_notional": 5.0}},
    )
    eng = PaperEngine(cfg, run_dir=tmp_path / "kill_test")
    eng.process_series(data)

    assert eng.state.kill_switch_active is True
    assert any(r["reason"] == "kill_switch" for r in eng.rejections)
    assert len(eng.trades) == 1


def test_paper_start_from_now_skips_warmup_and_trades_next_bars(tmp_path):
    data = _synth_data(500)
    idx = data["BTCUSDT"].frame.index
    slice_490 = {
        sym: SymbolData(sym, sd.frame.iloc[:490].copy(), sd.funding)
        for sym, sd in data.items()
    }
    meta = {
        s: {"tick_size": 0.01, "step_size": 0.001, "min_notional": 5.0}
        for s in data
    }
    mmr = {s: 0.005 for s in data}
    cfg = PaperConfig(
        session_id="from_now",
        trailing_atr_mult=4.0,
        reverse_mode="close",
        mmr_map=mmr,
        symbol_meta=meta,
    )
    run_dir = tmp_path / "from_now"
    eng1 = PaperEngine(cfg, run_dir=run_dir)
    processed1 = eng1.process_series(slice_490, start_from_now=True)
    assert processed1 == 0
    assert eng1.acct.cash == pytest.approx(cfg.init_cash, abs=1e-9)
    assert eng1.acct.count() == 0
    assert len(eng1.trades) == 0
    assert eng1.state.bars_processed == 0
    assert eng1.state.last_bar_time == idx[489]

    eng2 = PaperEngine(cfg, run_dir=run_dir)
    processed2 = eng2.process_series(data, start_from_now=True)
    assert processed2 == 10
    assert eng2.state.bars_processed == 10
    assert eng2.state.last_bar_time == idx[499]


def test_dynamic_risk_guards_and_parity(tmp_path):
    idx = pd.date_range("2024-01-01", periods=20, freq="4h", tz="UTC")
    high = np.full(20, 101.0)
    low = np.full(20, 99.0)
    adv = np.full(20, 100_000_000.0)
    long_sig = np.zeros(20, dtype=bool)

    long_sig[2] = True
    adv[2] = 10_000_000.0
    long_sig[6] = True
    high[6] = 120.0
    low[6] = 95.0
    long_sig[10] = True
    long_sig[14] = True

    frame = pd.DataFrame(
        {
            "open": np.full(20, 100.0),
            "high": high,
            "low": low,
            "close": np.full(20, 100.0),
            "volume": np.full(20, 1e6),
            "atr": np.full(20, 2.0),
            "adv_quote": adv,
            "long_sig": long_sig,
            "short_sig": np.zeros(20, dtype=bool),
        },
        index=idx,
    )
    funding = pd.Series([0.001, -0.0001], index=[idx[9], idx[13]], name="funding_rate")
    data = {"BTCUSDT": SymbolData("BTCUSDT", frame, funding)}

    cfg = PaperConfig(
        session_id="guards",
        trailing_atr_mult=2.0,
        max_dd_stop=None,
        min_adv_quote=50_000_000.0,
        max_bar_range_pct=0.15,
        max_adverse_funding_rate=0.0005,
        mmr_map={"BTCUSDT": 0.004},
        symbol_meta={"BTCUSDT": {"tick_size": 0.01, "step_size": 0.001, "min_notional": 5.0}},
    )
    paper = PaperEngine(cfg, run_dir=tmp_path / "guards")
    paper.process_series(data)

    bt = PortfolioEngine(cfg.to_portfolio_config()).run(data)
    paper_reasons = [r["reason"] for r in paper.rejections]
    bt_reasons = [r["reason"] for r in bt.rejections]
    assert paper_reasons == ["low_liquidity", "extreme_volatility", "adverse_funding"]
    assert bt_reasons == paper_reasons
    assert len(bt.trades) == 1
    assert bt.trades[0].entry_time == idx[15]
    assert paper.acct.count() == 1
    assert paper.acct.positions["BTCUSDT"].entry_time == idx[15]
