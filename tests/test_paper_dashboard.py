from __future__ import annotations

import json

from scripts.paper_dashboard import build_chart_payload, build_overview_payload
from tests._snapshot_fixture import build_synthetic_snapshot


def test_dashboard_overview_and_chart_payload(tmp_path, monkeypatch):
    sdir = tmp_path / "demo-session"
    sdir.mkdir(parents=True)
    (sdir / "state.json").write_text(
        json.dumps(
            {
                "cash": 1950.0,
                "peak_equity": 2050.0,
                "last_equity": 2000.0,
                "kill_switch_active": False,
                "last_bar_time": "2024-01-10T00:00:00+00:00",
                "bars_processed": 12,
                "positions": {
                    "BTCUSDT": {
                        "direction": 1,
                        "qty": 0.01,
                        "entry_price": 45000.0,
                        "stop_price": 42000.0,
                        "entry_time": "2024-01-09T12:00:00+00:00",
                        "bars_held": 3,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (sdir / "equity.csv").write_text(
        "timestamp,equity,cash,in_market,positions_count,peak_equity,drawdown_pct\n"
        "2024-01-10T00:00:00+00:00,2000.0,1950.0,1,1,2050.0,-2.4390\n",
        encoding="utf-8",
    )
    (sdir / "events.log").write_text("[2024-01-09T12:00:00+00:00] OPEN BTCUSDT\n", encoding="utf-8")

    ov = build_overview_payload("demo-session", paper_root=tmp_path, allow_live=False)
    assert ov["session"] == "demo-session"
    assert len(ov["open_positions"]) == 1
    assert ov["open_positions"][0]["symbol"] == "BTCUSDT"
    assert len(ov["equity_curve"]) == 1
    assert len(ov["events"]) == 1

    root, _ = build_synthetic_snapshot(tmp_path, n=180, snapshot_id="dash-snap")
    import scripts.paper_dashboard as pdash

    monkeypatch.setattr(pdash, "load_snapshot", lambda sid: __import__("src.data.snapshot", fromlist=["load_snapshot"]).load_snapshot(sid, root=root))
    ch = build_chart_payload("demo-session", "BTCUSDT", bars=120, paper_root=tmp_path, snapshot_fallback="dash-snap", allow_live=False)
    assert ch["symbol"] == "BTCUSDT"
    assert ch["source"] == "snapshot"
    assert len(ch["candles"]) == 120
    assert len(ch["kama"]) > 0
    assert ch["open_position"]["entry_price"] == 45000.0
