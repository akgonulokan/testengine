from __future__ import annotations

import pandas as pd
import pytest

from src.engine.accounting import Account, Position, Trade
from src.engine.accounting import AccountingError


TS = pd.Timestamp("2024-01-01", tz="UTC")


def _pos(symbol="BTCUSDT", direction=1, qty=1.0, entry=100.0, **kw):
    return Position(
        symbol=symbol,
        direction=direction,
        qty=qty,
        entry_price=entry,
        entry_time=TS,
        stop_price=kw.get("stop_price", 95.0),
        entry_fee=kw.get("entry_fee", 0.0),
    )


def test_equity_is_cash_plus_unrealized_long():
    acct = Account(cash=1000.0)
    acct.add_position(_pos(qty=2.0, entry=100.0))
    assert acct.equity({"BTCUSDT": 110.0}) == pytest.approx(1020.0)


def test_equity_is_cash_plus_unrealized_short():
    acct = Account(cash=1000.0)
    acct.add_position(_pos(direction=-1, qty=2.0, entry=100.0))
    assert acct.equity({"BTCUSDT": 90.0}) == pytest.approx(1020.0)


def test_equity_identity_holds_after_partial_close():
    acct = Account(cash=1000.0)
    acct.add_position(_pos(qty=2.0, entry=100.0))
    trade = acct.close_position("BTCUSDT", price=110.0, fee=1.0, time=TS, reason="TP")
    assert isinstance(trade, Trade)
    assert acct.cash == pytest.approx(1000.0 + 20.0 - 1.0)
    assert acct.equity({"BTCUSDT": 110.0}) == pytest.approx(1019.0)


def test_open_charges_fee_immediately():
    acct = Account(cash=1000.0)
    acct.add_position(_pos(qty=1.0, entry=100.0))
    acct.charge_fee(0.5)
    assert acct.cash == pytest.approx(999.5)
    assert acct.equity({"BTCUSDT": 100.0}) == pytest.approx(999.5)


def test_funding_long_pays_positive_rate():
    acct = Account(cash=1000.0)
    acct.add_position(_pos(qty=1.0, entry=100.0))
    acct.apply_funding("BTCUSDT", rate=0.001, mark=100.0)
    assert acct.cash == pytest.approx(999.9)


def test_funding_short_receives_positive_rate():
    acct = Account(cash=1000.0)
    acct.add_position(_pos(direction=-1, qty=1.0, entry=100.0))
    acct.apply_funding("BTCUSDT", rate=0.001, mark=100.0)
    assert acct.cash == pytest.approx(1000.1)


def test_gross_notional_sums_absolute_exposure():
    acct = Account(cash=1000.0)
    acct.add_position(_pos("BTCUSDT", 1, 1.0, 100.0))
    acct.add_position(_pos("ETHUSDT", -1, 2.0, 50.0))
    assert acct.gross_notional({"BTCUSDT": 100.0, "ETHUSDT": 50.0}) == pytest.approx(200.0)


def test_close_missing_symbol_raises():
    acct = Account(cash=1000.0)
    with pytest.raises(AccountingError):
        acct.close_position("BTCUSDT", price=100.0, fee=0.0, time=TS, reason="X")


def test_duplicate_symbol_raises():
    acct = Account(cash=1000.0)
    acct.add_position(_pos())
    with pytest.raises(AccountingError):
        acct.add_position(_pos())


def test_trade_records_gross_fee_funding_and_net():
    acct = Account(cash=1000.0)
    acct.add_position(_pos(qty=1.0, entry=100.0))
    acct.apply_funding("BTCUSDT", rate=0.001, mark=100.0)
    trade = acct.close_position("BTCUSDT", price=110.0, fee=0.5, time=TS, reason="TP")
    assert trade.gross_pnl == pytest.approx(10.0)
    assert trade.fee == pytest.approx(0.5)
    assert trade.funding == pytest.approx(0.1)
    assert trade.net_pnl == pytest.approx(10.0 - 0.5 - 0.1)


def test_net_pnl_includes_entry_fee():
    acct = Account(cash=1000.0)
    acct.add_position(_pos(qty=1.0, entry=100.0, entry_fee=0.5))
    acct.charge_fee(0.5)
    trade = acct.close_position("BTCUSDT", 110.0, 0.5, TS, "TP")
    assert trade.fee == pytest.approx(1.0)
    assert trade.net_pnl == pytest.approx(9.0)
    assert acct.cash == pytest.approx(1000.0 + 10.0 - 1.0)


def test_equity_after_all_positions_closed_equals_cash():
    acct = Account(cash=1000.0)
    acct.add_position(_pos("BTCUSDT", 1, 1.0, 100.0))
    acct.add_position(_pos("ETHUSDT", -1, 1.0, 50.0))
    acct.close_position("BTCUSDT", 110.0, 0.0, TS, "TP")
    acct.close_position("ETHUSDT", 45.0, 0.0, TS, "TP")
    assert acct.equity({}) == pytest.approx(acct.cash)
    assert acct.cash == pytest.approx(1000.0 + 10.0 + 5.0)
