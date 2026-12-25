from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import INIT_CASH
from src.engine.fills import FillConfig
from src.engine.portfolio import PortfolioConfig, PortfolioEngine, SymbolData


def _index(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")


def _symbol(
    symbol: str = "BTCUSDT",
    n: int = 10,
    price: float = 100.0,
    atr_value: float = 2.0,
    long_at: tuple[int, ...] = (),
    short_at: tuple[int, ...] = (),
    opens: dict[int, float] | None = None,
    closes: dict[int, float] | None = None,
    lows: dict[int, float] | None = None,
    highs: dict[int, float] | None = None,
    funding: pd.Series | pd.DataFrame | None = None,
    volume: float = 1000.0,
) -> SymbolData:
    idx = _index(n)
    frame = pd.DataFrame(
        {
            "open": np.full(n, price),
            "high": np.full(n, price * 1.01),
            "low": np.full(n, price * 0.99),
            "close": np.full(n, price),
            "volume": np.full(n, volume),
            "atr": np.full(n, atr_value),
            "adv_quote": np.full(n, 1e9),
            "long_sig": np.zeros(n, dtype=bool),
            "short_sig": np.zeros(n, dtype=bool),
        },
        index=idx,
    )
    for i in long_at:
        frame.iloc[i, frame.columns.get_loc("long_sig")] = True
    for i in short_at:
        frame.iloc[i, frame.columns.get_loc("short_sig")] = True
    for i, value in (opens or {}).items():
        frame.iloc[i, frame.columns.get_loc("open")] = value
        frame.iloc[i, frame.columns.get_loc("high")] = max(
            frame.iloc[i, frame.columns.get_loc("high")], value
        )
        frame.iloc[i, frame.columns.get_loc("low")] = min(
            frame.iloc[i, frame.columns.get_loc("low")], value
        )
    for i, value in (closes or {}).items():
        frame.iloc[i, frame.columns.get_loc("close")] = value
        frame.iloc[i, frame.columns.get_loc("high")] = max(
            frame.iloc[i, frame.columns.get_loc("high")], value
        )
        frame.iloc[i, frame.columns.get_loc("low")] = min(
            frame.iloc[i, frame.columns.get_loc("low")], value
        )
    for i, value in (lows or {}).items():
        frame.iloc[i, frame.columns.get_loc("low")] = value
    for i, value in (highs or {}).items():
        frame.iloc[i, frame.columns.get_loc("high")] = value
    return SymbolData(symbol=symbol, frame=frame, funding=funding)


def _config(**kw) -> PortfolioConfig:
    base = dict(
        init_cash=INIT_CASH,
        risk_pct=0.01,
        trailing_atr_mult=1.0,
        max_concurrent=3,
        max_same_direction=2,
        gross_cap=3.0,
        per_symbol_cap=0.5,
        daily_max_loss_pct=0.05,
        fill=FillConfig(
            commission_pct=0.0,
            half_spread_pct=0.0,
            impact_coef=0.0,
            max_participation=0.01,
            min_notional=1.0,
            tick_size=0.01,
            step_size=0.000001,
        ),
    )
    base.update(kw)
    return PortfolioConfig(**base)


def test_no_signal_no_trades():
    result = PortfolioEngine(_config()).run({"BTCUSDT": _symbol()})
    assert result.trades == []
    assert len(result.equity) == 10
    assert np.allclose(result.equity.values, INIT_CASH)


def test_long_entry_and_stop_loss():
    data = _symbol(long_at=(0,), lows={3: 94.0})
    result = PortfolioEngine(_config()).run({"BTCUSDT": data})
    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.symbol == "BTCUSDT"
    assert trade.direction == 1
    assert trade.reason in ("STOP", "STOP_GAP")
    assert trade.net_pnl < 0


def test_short_entry_and_stop_loss():
    data = _symbol(short_at=(0,), highs={3: 106.0})
    result = PortfolioEngine(_config()).run({"BTCUSDT": data})
    assert len(result.trades) == 1
    assert result.trades[0].direction == -1
    assert result.trades[0].reason in ("STOP", "STOP_GAP")
    assert result.trades[0].net_pnl < 0


def test_entry_uses_previous_bar_signal():
    data = _symbol(long_at=(0,))
    result = PortfolioEngine(_config()).run({"BTCUSDT": data})
    assert result.trades[0].entry_time == data.frame.index[1]


def test_no_entry_on_same_bar_as_exit():
    data = _symbol(long_at=(0, 2), lows={3: 94.0})
    result = PortfolioEngine(_config()).run({"BTCUSDT": data})
    assert len(result.trades) >= 1
    exits = {t.exit_time for t in result.trades}
    for trade in result.trades:
        assert trade.entry_time not in exits


def test_reentry_allowed_on_next_bar():
    data = _symbol(long_at=(0, 2, 3), lows={3: 94.0})
    result = PortfolioEngine(_config()).run({"BTCUSDT": data})
    assert len(result.trades) == 2
    assert result.trades[1].entry_time == data.frame.index[4]


def test_equity_identity_every_bar():
    data = _symbol(long_at=(0,), lows={4: 90.0})
    result = PortfolioEngine(_config()).run({"BTCUSDT": data})
    assert result.equity_identity_error < 1e-9


def test_alphabetical_priority_when_limit_binds():
    data = {
        "BTCUSDT": _symbol("BTCUSDT", long_at=(0,)),
        "ETHUSDT": _symbol("ETHUSDT", long_at=(0,)),
        "BNBUSDT": _symbol("BNBUSDT", long_at=(0,)),
    }
    result = PortfolioEngine(_config(max_concurrent=1)).run(data)
    assert len(result.trades) == 1
    assert result.trades[0].symbol == "BNBUSDT"


def test_max_same_direction_blocks_third_long():
    data = {
        "BTCUSDT": _symbol("BTCUSDT", long_at=(0,)),
        "ETHUSDT": _symbol("ETHUSDT", long_at=(0,)),
        "BNBUSDT": _symbol("BNBUSDT", long_at=(0,)),
    }
    result = PortfolioEngine(_config(max_same_direction=2)).run(data)
    assert len(result.trades) == 2


def test_gross_cap_respected():
    data = {
        "BTCUSDT": _symbol("BTCUSDT", long_at=(0,)),
        "ETHUSDT": _symbol("ETHUSDT", long_at=(0,)),
    }
    result = PortfolioEngine(_config(gross_cap=0.5)).run(data)
    assert result.max_gross_ratio <= 0.5 + 1e-9


def test_per_symbol_cap_respected():
    data = _symbol(long_at=(0,))
    result = PortfolioEngine(_config(per_symbol_cap=0.2, risk_pct=0.5)).run(
        {"BTCUSDT": data}
    )
    assert result.max_symbol_ratio <= 0.2 + 1e-9


def test_portfolio_pnl_equals_sum_of_trades_plus_fees():
    data = {
        "BTCUSDT": _symbol("BTCUSDT", long_at=(0,), lows={4: 94.0}),
        "ETHUSDT": _symbol("ETHUSDT", short_at=(0,), highs={5: 106.0}),
    }
    result = PortfolioEngine(_config()).run(data)
    expected = INIT_CASH + sum(t.net_pnl for t in result.trades)
    assert result.equity.iloc[-1] == pytest.approx(expected, abs=1e-6)


def test_deterministic_two_runs():
    data = {
        "BTCUSDT": _symbol("BTCUSDT", long_at=(0, 3), lows={4: 94.0}),
        "ETHUSDT": _symbol("ETHUSDT", short_at=(1,), highs={5: 106.0}),
    }
    a = PortfolioEngine(_config()).run(data)
    b = PortfolioEngine(_config()).run(data)
    assert [t.as_dict() for t in a.trades] == [t.as_dict() for t in b.trades]
    assert a.equity.equals(b.equity)


def test_funding_reduces_long_equity():
    idx = _index(10)
    funding = pd.DataFrame({"funding_rate": [0.001]}, index=idx[3:4])
    data = _symbol(long_at=(0,), funding=funding)
    result = PortfolioEngine(_config()).run({"BTCUSDT": data})
    assert len(result.trades) == 1
    assert result.trades[0].funding > 0


def test_funding_timing_and_open_mark():
    idx = _index(10)
    funding = pd.Series(
        [0.01, 0.002],
        index=pd.DatetimeIndex([idx[2], idx[4] + pd.Timedelta(milliseconds=9)]),
        name="funding_rate",
    )
    data = _symbol(
        long_at=(1,),
        opens={4: 100.0},
        closes={4: 100.5},
        funding=funding,
    )
    result = PortfolioEngine(_config(trailing_atr_mult=10.0)).run({"BTCUSDT": data})
    assert len(result.trades) == 1
    trade = result.trades[0]
    expected_funding = trade.qty * 100.0 * 0.002
    assert trade.funding == pytest.approx(expected_funding, rel=1e-9)


def test_intrabar_exit_does_not_affect_same_bar_entry_size():
    def run_case(a_low_at_bar2: float) -> float:
        a = _symbol("AAAUSDT", long_at=(0,), lows={2: a_low_at_bar2}, volume=100_000.0)
        b = _symbol("BBBUSDT", long_at=(1,), volume=100_000.0)
        cfg = _config(
            risk_pct=0.05,
            trailing_atr_mult=1.0,
            per_symbol_cap=5.0,
            gross_cap=10.0,
            daily_max_loss_pct=1.0,
        )
        res = PortfolioEngine(cfg).run({"AAAUSDT": a, "BBBUSDT": b})
        b_trade = next(t for t in res.trades if t.symbol == "BBBUSDT")
        return b_trade.qty

    qty_calm = run_case(99.5)
    qty_stop = run_case(80.0)
    assert qty_stop == pytest.approx(qty_calm, rel=1e-12)


def test_daily_limit_blocks_next_bars_and_resets_next_day():
    n = 30
    a = _symbol("AAAUSDT", n=n, long_at=(0,), lows={3: 90.0})
    b = _symbol("BBBUSDT", n=n, long_at=(2,))
    c = _symbol("CCCUSDT", n=n, long_at=(4, 24))
    cfg = _config(
        daily_max_loss_pct=0.005,
        max_concurrent=3,
        max_same_direction=3,
        trailing_atr_mult=1.0,
    )
    result = PortfolioEngine(cfg).run({"AAAUSDT": a, "BBBUSDT": b, "CCCUSDT": c})

    b_trades = [t for t in result.trades if t.symbol == "BBBUSDT"]
    c_trades = [t for t in result.trades if t.symbol == "CCCUSDT"]
    assert len(b_trades) == 1
    assert b_trades[0].entry_time == a.frame.index[3]
    assert len(c_trades) == 1
    assert c_trades[0].entry_time == a.frame.index[25]
    assert any(
        r["symbol"] == "CCCUSDT" and r["reason"] == "daily_limit"
        for r in result.rejections
    )
    assert result.daily_limit_days == 1


def test_exit_costs_applied_on_stop_and_eod():
    fill = FillConfig(
        commission_pct=0.0,
        half_spread_pct=0.005,
        impact_coef=0.0,
        max_participation=1.0,
        min_notional=1.0,
        tick_size=0.01,
        step_size=0.000001,
    )
    data_stop = _symbol(long_at=(0,), lows={3: 90.0})
    res_stop = PortfolioEngine(_config(fill=fill, trailing_atr_mult=1.0)).run(
        {"BTCUSDT": data_stop}
    )
    t_stop = res_stop.trades[0]
    expected_stop = t_stop.entry_price - 2.0
    assert t_stop.reason == "STOP"
    assert t_stop.exit_price < expected_stop

    data_eod = _symbol(long_at=(0,))
    res_eod = PortfolioEngine(_config(fill=fill, trailing_atr_mult=10.0)).run(
        {"BTCUSDT": data_eod}
    )
    t_eod = res_eod.trades[0]
    assert t_eod.reason == "EOD"
    assert t_eod.exit_price < 100.0


def test_rejection_codes_in_position_and_max_concurrent():
    data = {
        "AAAUSDT": _symbol("AAAUSDT", long_at=(0, 2)),
        "BBBUSDT": _symbol("BBBUSDT", long_at=(0,)),
    }
    result = PortfolioEngine(_config(max_concurrent=1)).run(data)
    reasons = {(r["symbol"], r["reason"]) for r in result.rejections}
    assert ("BBBUSDT", "max_concurrent") in reasons
    assert ("AAAUSDT", "in_position") in reasons


def test_liquidation_closes_position():
    data = _symbol(long_at=(0,), lows={3: 80.0}, volume=100_000.0)
    cfg = _config(
        risk_pct=5.0,
        trailing_atr_mult=50.0,
        per_symbol_cap=100.0,
        gross_cap=100.0,
    )
    result = PortfolioEngine(cfg).run({"BTCUSDT": data})
    assert len(result.trades) == 1
    assert result.trades[0].reason == "LIQUIDATION"
    assert result.liquidations == 1
    assert result.equity.iloc[-1] >= 0.0
    assert result.equity_identity_error < 1e-9


def test_metrics_present():
    data = _symbol(long_at=(0,), lows={4: 94.0})
    result = PortfolioEngine(_config()).run({"BTCUSDT": data})
    for key in (
        "n",
        "return_pct",
        "maxdd_pct",
        "sharpe_daily",
        "n_long",
        "n_short",
        "turnover",
        "time_in_market",
        "profit_factor",
        "liquidations",
        "bankruptcy_shortfall",
        "daily_limit_days",
        "n_rejections",
    ):
        assert key in result.metrics


def test_short_and_long_counted():
    data = {
        "BTCUSDT": _symbol("BTCUSDT", long_at=(0,)),
        "ETHUSDT": _symbol("ETHUSDT", short_at=(0,)),
    }
    result = PortfolioEngine(_config()).run(data)
    assert result.metrics["n_long"] == 1
    assert result.metrics["n_short"] == 1


def test_portfolio_config_rejects_non_positive_bounds():
    with pytest.raises(ValueError, match="trailing_atr_mult"):
        PortfolioConfig(trailing_atr_mult=0.0)
    with pytest.raises(ValueError, match="trailing_atr_mult"):
        PortfolioConfig(trailing_atr_mult=-1.0)
    with pytest.raises(ValueError, match="init_cash"):
        PortfolioConfig(init_cash=0.0)
