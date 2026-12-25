from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_backtest  # noqa: E402
import tests._strategies  # noqa: E402,F401
from tests._snapshot_fixture import build_synthetic_snapshot  # noqa: E402


def _paths(tmp_path):
    snapshot_root, _frames = build_synthetic_snapshot(
        tmp_path, n=600, snapshot_id="cli-test"
    )
    return {
        "snapshot_root": snapshot_root,
        "snapshot_id": "cli-test",
        "out": tmp_path / "runs",
    }


def _backtest(paths, *extra):
    return run_backtest.run(
        [
            "--snapshot-root", str(paths["snapshot_root"]),
            "--snapshot-id", paths["snapshot_id"],
            "--out", str(paths["out"]),
            *extra,
        ]
    )


def _real_snapshot_mtimes():
    real = ROOT / "data" / "snapshots" / "2021-2026-4h-top12"
    if not real.exists():
        return {}
    return {p.name: p.stat().st_mtime_ns for p in real.rglob("*") if p.is_file()}


def test_no_arguments_and_list_print_strategies_and_exit_1(capsys):
    assert run_backtest.run([]) == 1
    output = capsys.readouterr().out
    assert "kayıtlı strateji" in output.lower()
    assert "ema_cross" in output

    assert run_backtest.run(["--list"]) == 1
    output = capsys.readouterr().out
    assert "ema_cross" in output


def test_empty_registry_prints_readme_hint_and_exits_1(monkeypatch, capsys):
    monkeypatch.setattr("src.strategies.registry._REGISTRY", {})
    monkeypatch.setattr(run_backtest, "discover", lambda: [])
    assert run_backtest.run([]) == 1
    output = capsys.readouterr().out
    assert "src/strategies" in output
    assert "README" in output


def test_backtest_is_period_writes_artifacts(tmp_path, capsys):
    paths = _paths(tmp_path)
    before = _real_snapshot_mtimes()

    code = _backtest(paths, "--strategy", "ema_cross", "--period", "IS")
    output = capsys.readouterr().out
    assert code == 0, output
    assert "METRİKLER" in output

    run_dirs = [p for p in paths["out"].iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    for fname in ("run.json", "trades.csv", "equity.csv", "rejections.csv"):
        assert (run_dir / fname).exists()

    payload = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert payload["strategy"] == "ema_cross"
    assert payload["period"]["label"] == "IS"
    assert payload["metrics"]["final_equity"] > 0
    assert payload["equity_identity_error"] < 1e-6

    equity_df = pd.read_csv(run_dir / "equity.csv")
    assert {"timestamp", "equity", "in_market", "positions_count"} <= set(equity_df.columns)
    assert len(equity_df) == 600

    assert _real_snapshot_mtimes() == before


def test_params_override_reflected_in_run_json(tmp_path, capsys):
    paths = _paths(tmp_path)
    code = _backtest(
        paths,
        "--strategy", "ema_cross",
        "--period", "IS",
        "--params", '{"fast": 10}',
    )
    assert code == 0, capsys.readouterr().out
    run_dir = next(p for p in paths["out"].iterdir() if p.is_dir())
    payload = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert payload["params"]["fast"] == 10


def test_unknown_param_exits_2(tmp_path, capsys):
    paths = _paths(tmp_path)
    code = _backtest(
        paths,
        "--strategy", "ema_cross",
        "--period", "IS",
        "--params", '{"nope": 1}',
    )
    assert code == 2
    assert "bilinmeyen" in capsys.readouterr().out.lower()


def test_custom_start_end_period(tmp_path, capsys):
    paths = _paths(tmp_path)
    code = _backtest(
        paths,
        "--strategy", "ema_cross",
        "--start", "2023-01-05",
        "--end", "2023-01-20",
    )
    assert code == 0, capsys.readouterr().out
    run_dir = next(p for p in paths["out"].iterdir() if p.is_dir())
    payload = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert payload["period"] == {
        "label": "CUSTOM",
        "start": "2023-01-05",
        "end": "2023-01-20",
    }


def test_unknown_symbol_and_invalid_trailing_exit_2(tmp_path, capsys):
    paths = _paths(tmp_path)
    assert _backtest(
        paths, "--strategy", "ema_cross", "--period", "IS", "--symbols", "SOLUSDT"
    ) == 2
    assert "HATA:" in capsys.readouterr().out

    assert _backtest(
        paths, "--strategy", "ema_cross", "--period", "IS", "--trailing-atr", "-1"
    ) == 2
    assert "HATA:" in capsys.readouterr().out
