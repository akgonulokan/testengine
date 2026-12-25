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


def test_dashboard_security_validation_and_headers(tmp_path):
    import threading
    import urllib.error
    import urllib.request
    from http.server import ThreadingHTTPServer

    import pytest

    from scripts.paper_dashboard import make_handler
    from src.data.snapshot import SnapshotError, load_snapshot
    from src.paper.runner import PaperConfig, PaperEngine

    for bad in ("../evil", "a/b", "a\\b", ".."):
        with pytest.raises(ValueError):
            build_overview_payload(bad, paper_root=tmp_path, allow_live=False)
        with pytest.raises(ValueError):
            build_chart_payload(bad, "BTCUSDT", paper_root=tmp_path, allow_live=False)
        with pytest.raises(SnapshotError):
            load_snapshot(bad, root=tmp_path)
        with pytest.raises(ValueError):
            PaperEngine(PaperConfig(session_id=bad))

    with pytest.raises(ValueError):
        build_chart_payload("demo-session", "../BTC", paper_root=tmp_path, allow_live=False)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(["allowed-session"], None))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert resp.headers["X-Content-Type-Options"] == "nosniff"
            assert resp.headers["X-Frame-Options"] == "DENY"
            assert resp.headers["Referrer-Policy"] == "no-referrer"
            assert 'integrity="sha384-' in html
            assert "function esc(v)" in html

        for path in (
            "/api/overview?session=../evil",
            "/api/overview?session=other-session",
            "/api/chart?session=allowed-session&symbol=../x",
            "/api/chart?session=allowed-session&symbol=BTCUSDT&bars=abc",
        ):
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(f"http://127.0.0.1:{port}{path}")
            assert exc.value.code == 400
            exc.value.close()
    finally:
        srv.shutdown()
        srv.server_close()
