from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR

import pandas as pd

from src.runtime import from_ccxt_symbol, retry_call, to_ccxt_symbol

_CID_PART_RE = re.compile(r"[^A-Za-z0-9]")


def build_client_order_id(
    session_id: str,
    symbol: str,
    bar_ts: pd.Timestamp | str,
    action: str,
    seq: int = 0,
) -> str:
    raw = f"{session_id}|{symbol}|{bar_ts}|{action}|{seq}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:14]
    act = _CID_PART_RE.sub("", action)[:4].lower() or "ord"
    sym = _CID_PART_RE.sub("", symbol)[:8].upper()
    return f"te-{act}-{sym}-{digest}"[:36]


def round_qty_floor(qty: float, step_size: float) -> float:
    if qty <= 0 or not math.isfinite(qty):
        return 0.0
    if step_size <= 0:
        return float(qty)
    d_qty = Decimal(str(float(qty)))
    d_step = Decimal(str(float(step_size)))
    units = (d_qty / d_step).to_integral_value(rounding=ROUND_FLOOR)
    return float(units * d_step)


def round_price_tick(price: float, direction: int, tick_size: float) -> float:
    if price <= 0 or not math.isfinite(price):
        raise ValueError(f"Invalid price: {price!r}")
    if tick_size <= 0:
        return float(price)
    d_price = Decimal(str(float(price)))
    d_tick = Decimal(str(float(tick_size)))
    rounding = ROUND_CEILING if direction >= 0 else ROUND_FLOOR
    units = (d_price / d_tick).to_integral_value(rounding=rounding)
    return float(units * d_tick)


def _is_ignorable_mode_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "no need to change" in msg or "-4046" in msg or "-4059" in msg


def _is_duplicate_order_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "-4116" in msg or "clientorderid is duplicated" in msg or "clientalgoid is duplicated" in msg


def _is_missing_order_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "-2011" in msg or "-2013" in msg or "unknown order" in msg or "order does not exist" in msg


@dataclass(frozen=True)
class SymbolRules:
    symbol: str
    tick_size: float
    step_size: float
    min_notional: float
    min_qty: float = 0.0


@dataclass(frozen=True)
class ExchangePosition:
    symbol: str
    direction: int
    qty: float
    entry_price: float
    unrealized_pnl: float = 0.0
    position_side: str = "BOTH"


@dataclass(frozen=True)
class ExchangeOrder:
    order_id: str
    client_order_id: str
    symbol: str
    side: str
    order_type: str
    qty: float
    trigger_price: float | None
    reduce_only: bool
    is_trigger: bool


@dataclass(frozen=True)
class FillResult:
    order_id: str
    client_order_id: str
    symbol: str
    direction: int
    qty: float
    avg_price: float
    fee: float


@dataclass
class ExchangeSnapshot:
    equity: float
    wallet_balance: float
    positions: dict[str, ExchangePosition] = field(default_factory=dict)
    stop_orders: dict[str, list[ExchangeOrder]] = field(default_factory=dict)
    server_time_ms: int = 0


def _parse_order(symbol: str, raw: dict, *, is_trigger: bool) -> ExchangeOrder:
    info = raw.get("info") or {}
    oid = str(raw.get("id") or info.get("algoId") or info.get("orderId") or "")
    cid = str(raw.get("clientOrderId") or info.get("clientAlgoId") or info.get("clientOrderId") or "")
    side = str(raw.get("side") or info.get("side") or "").lower()
    otype = str(info.get("orderType") or info.get("type") or raw.get("type") or "").upper()
    qty = float(raw.get("amount") or info.get("quantity") or info.get("origQty") or 0.0)
    trig_raw = raw.get("triggerPrice")
    if trig_raw is None:
        trig_raw = raw.get("stopPrice")
    if trig_raw is None:
        trig_raw = info.get("triggerPrice") or info.get("stopPrice")
    trig = float(trig_raw) if trig_raw not in (None, "", 0, "0") else None
    reduce_only = bool(raw.get("reduceOnly") or info.get("reduceOnly") in (True, "true", "True"))
    return ExchangeOrder(
        order_id=oid,
        client_order_id=cid,
        symbol=symbol,
        side=side,
        order_type=otype,
        qty=qty,
        trigger_price=trig,
        reduce_only=reduce_only,
        is_trigger=is_trigger,
    )


def _extract_usdt_balance(balance: dict) -> tuple[float, float]:
    info = balance.get("info") or {}
    for asset in info.get("assets") or []:
        if str(asset.get("asset", "")).upper() == "USDT":
            wallet = float(asset.get("walletBalance") or 0.0)
            margin_bal = asset.get("marginBalance")
            if margin_bal is not None:
                return float(margin_bal), wallet
            upnl = float(asset.get("unrealizedProfit") or 0.0)
            return wallet + upnl, wallet
    usdt = balance.get("USDT") or {}
    total = float(usdt.get("total") or 0.0)
    return total, total


def _extract_fee_usd(raw: dict) -> float:
    fee_obj = raw.get("fee")
    if isinstance(fee_obj, dict) and fee_obj.get("cost") is not None:
        return abs(float(fee_obj["cost"]))
    total = 0.0
    for f in raw.get("fees") or []:
        if isinstance(f, dict) and f.get("cost") is not None:
            total += abs(float(f["cost"]))
    return total


class BinanceDemoExecutor:
    def __init__(
        self,
        api_key: str,
        secret: str,
        *,
        exchange=None,
        timeout_ms: int = 15000,
    ) -> None:
        if not api_key or not secret:
            raise ValueError("BINANCE_DEMO_KEY and BINANCE_DEMO_SECRET must be set.")
        if exchange is not None:
            self.exchange = exchange
        else:
            import ccxt

            ex = ccxt.binanceusdm(
                {
                    "apiKey": api_key,
                    "secret": secret,
                    "enableRateLimit": True,
                    "timeout": int(timeout_ms),
                    "options": {"defaultType": "future", "adjustForTimeDifference": True},
                }
            )
            # Legacy set_sandbox_mode is deprecated for Binance USD-M signed endpoints.
            ex.enable_demo_trading(True)
            self.exchange = ex
        self._rules_cache: dict[str, SymbolRules] = {}

    def load_markets(self) -> dict:
        return retry_call(self.exchange.load_markets)

    def fetch_server_time_ms(self) -> int:
        return int(retry_call(self.exchange.fetch_time))

    def fetch_symbol_rules(self, symbols: tuple[str, ...]) -> dict[str, SymbolRules]:
        self.load_markets()
        out: dict[str, SymbolRules] = {}
        for sym in symbols:
            market = self.exchange.market(to_ccxt_symbol(sym))
            precision = market.get("precision") or {}
            limits = market.get("limits") or {}
            rules = SymbolRules(
                symbol=sym,
                tick_size=float(precision["price"]),
                step_size=float(precision["amount"]),
                min_notional=float((limits.get("cost") or {}).get("min") or 5.0),
                min_qty=float((limits.get("amount") or {}).get("min") or 0.0),
            )
            out[sym] = rules
            self._rules_cache[sym] = rules
        return out

    def setup_account(self, symbols: tuple[str, ...], *, margin_mode: str = "cross", leverage: int = 5) -> None:
        self.load_markets()
        try:
            self.exchange.set_position_mode(False)
        except Exception as exc:
            if not _is_ignorable_mode_error(exc):
                raise
        for sym in symbols:
            ccxt_sym = to_ccxt_symbol(sym)
            try:
                self.exchange.set_margin_mode(margin_mode, ccxt_sym)
            except Exception as exc:
                if not _is_ignorable_mode_error(exc):
                    raise
            try:
                self.exchange.set_leverage(int(leverage), ccxt_sym)
            except Exception as exc:
                if not _is_ignorable_mode_error(exc):
                    raise

    def fetch_snapshot(self, symbols: tuple[str, ...]) -> ExchangeSnapshot:
        self.load_markets()
        server_time_ms = self.fetch_server_time_ms()
        balance = retry_call(lambda: self.exchange.fetch_balance({"type": "future"}))
        equity, wallet = _extract_usdt_balance(balance)

        ccxt_syms = [to_ccxt_symbol(s) for s in symbols]
        allowed = set(symbols)
        positions: dict[str, ExchangePosition] = {}
        raw_positions = retry_call(lambda: self.exchange.fetch_positions(ccxt_syms))
        for rec in raw_positions or []:
            info = rec.get("info") or {}
            sym = from_ccxt_symbol(str(rec.get("symbol") or info.get("symbol") or ""))
            if sym not in allowed:
                continue
            contracts = float(rec.get("contracts") or 0.0)
            if contracts == 0.0:
                amt = float(info.get("positionAmt") or 0.0)
                if amt == 0.0:
                    continue
                qty = abs(amt)
                direction = 1 if amt > 0 else -1
            else:
                side_str = str(rec.get("side") or "").lower()
                direction = 1 if side_str == "long" else -1
                qty = abs(contracts)
            pos_side = str(info.get("positionSide") or "BOTH").upper()
            if pos_side in ("LONG", "SHORT"):
                raise RuntimeError(f"{sym}: Hedge mode detected (positionSide={pos_side}); One-Way Mode is required.")
            if sym in positions:
                raise RuntimeError(f"{sym}: Multiple position entries found; One-Way Mode is required.")
            entry_price = float(rec.get("entryPrice") or info.get("entryPrice") or 0.0)
            upnl = float(rec.get("unrealizedPnl") or info.get("unRealizedProfit") or 0.0)
            positions[sym] = ExchangePosition(
                symbol=sym,
                direction=direction,
                qty=qty,
                entry_price=entry_price,
                unrealized_pnl=upnl,
                position_side=pos_side,
            )

        stop_orders: dict[str, list[ExchangeOrder]] = {}
        for sym in symbols:
            cs = to_ccxt_symbol(sym)
            trig_raw = retry_call(lambda c=cs: self.exchange.fetch_open_orders(c, params={"trigger": True}))
            trig_parsed = [_parse_order(sym, r, is_trigger=True) for r in (trig_raw or [])]
            if trig_parsed:
                stop_orders[sym] = trig_parsed

        return ExchangeSnapshot(
            equity=equity,
            wallet_balance=wallet,
            positions=positions,
            stop_orders=stop_orders,
            server_time_ms=server_time_ms,
        )

    # Demo create_order often omits fill price/fee, so backfill from order/trade endpoints.
    def _enrich_fill(self, cs: str, oid: str, avg: float, fee: float, filled: float) -> tuple[float, float]:
        if oid and avg <= 0.0:
            try:
                fetched = self.exchange.fetch_order(oid, cs)
                if isinstance(fetched, dict):
                    avg = float(fetched.get("average") or fetched.get("price") or 0.0)
                    if avg <= 0.0 and fetched.get("cost") and filled > 0:
                        avg = float(fetched["cost"]) / filled
                    if fee <= 0.0:
                        fee = _extract_fee_usd(fetched)
            except Exception:
                pass
        if oid and (avg <= 0.0 or fee <= 0.0) and hasattr(self.exchange, "fetch_my_trades"):
            try:
                trades = self.exchange.fetch_my_trades(cs, limit=20)
                matched = [t for t in (trades or []) if str(t.get("order") or (t.get("info") or {}).get("orderId") or "") == oid]
                if matched:
                    tot_amt = sum(float(t.get("amount") or 0.0) for t in matched)
                    if avg <= 0.0 and tot_amt > 0.0:
                        tot_cost = sum(float(t.get("amount") or 0.0) * float(t.get("price") or 0.0) for t in matched)
                        avg = tot_cost / tot_amt
                    if fee <= 0.0:
                        fee = sum(_extract_fee_usd(t) for t in matched)
            except Exception:
                pass
        return avg, fee

    def place_market_order(
        self,
        symbol: str,
        direction: int,
        qty: float,
        *,
        reduce_only: bool = False,
        client_order_id: str | None = None,
    ) -> FillResult:
        if direction not in (1, -1):
            raise ValueError("direction must be +1 or -1.")
        rules = self._rules_cache.get(symbol)
        if rules is None:
            rules = self.fetch_symbol_rules((symbol,))[symbol]
        rounded_qty = round_qty_floor(qty, rules.step_size)
        if rounded_qty <= 0 or (rules.min_qty > 0 and rounded_qty < rules.min_qty):
            raise ValueError(f"{symbol}: Invalid quantity (qty={qty}, rounded={rounded_qty}, min={rules.min_qty}).")
        side = "buy" if direction == 1 else "sell"
        params: dict = {}
        if reduce_only:
            params["reduceOnly"] = True
        if client_order_id:
            params["newClientOrderId"] = client_order_id
        cs = to_ccxt_symbol(symbol)
        try:
            raw = self.exchange.create_order(cs, "market", side, rounded_qty, None, params)
        except Exception as exc:
            # Recover idempotently if a retry hits a clientOrderId already accepted by Binance.
            if client_order_id and _is_duplicate_order_error(exc):
                raw = self.exchange.fetch_order(None, cs, params={"origClientOrderId": client_order_id})
            else:
                raise
        oid = str(raw.get("id") or "")
        filled = float(raw.get("filled") or raw.get("amount") or rounded_qty)
        avg = float(raw.get("average") or raw.get("price") or 0.0)
        fee = _extract_fee_usd(raw)
        if avg <= 0.0 and raw.get("cost") and filled > 0:
            avg = float(raw["cost"]) / filled
        avg, fee = self._enrich_fill(cs, oid, avg, fee, filled)
        return FillResult(
            order_id=oid,
            client_order_id=str(raw.get("clientOrderId") or client_order_id or ""),
            symbol=symbol,
            direction=direction,
            qty=filled,
            avg_price=avg,
            fee=fee,
        )

    def place_stop_market(
        self,
        symbol: str,
        position_direction: int,
        qty: float,
        stop_price: float,
        *,
        working_type: str = "CONTRACT_PRICE",
        client_order_id: str | None = None,
    ) -> ExchangeOrder:
        if position_direction not in (1, -1):
            raise ValueError("position_direction must be +1 or -1.")
        rules = self._rules_cache.get(symbol)
        if rules is None:
            rules = self.fetch_symbol_rules((symbol,))[symbol]
        rounded_qty = round_qty_floor(qty, rules.step_size)
        if rounded_qty <= 0:
            raise ValueError(f"{symbol}: Invalid stop quantity (qty={qty}).")
        rounded_stop = round_price_tick(stop_price, -position_direction, rules.tick_size)
        stop_side = "sell" if position_direction == 1 else "buy"
        params: dict = {
            "triggerPrice": rounded_stop,
            "reduceOnly": True,
            "workingType": working_type,
        }
        if client_order_id:
            params["newClientOrderId"] = client_order_id
        cs = to_ccxt_symbol(symbol)
        # Passing type='market' with triggerPrice routes STOP_MARKET via Binance Algo Orders in ccxt.
        try:
            raw = self.exchange.create_order(cs, "market", stop_side, rounded_qty, None, params)
        except Exception as exc:
            # Recover idempotently if a retry hits a clientOrderId already accepted by Binance.
            if client_order_id and _is_duplicate_order_error(exc):
                open_trig = self.exchange.fetch_open_orders(cs, params={"trigger": True})
                for item in open_trig or []:
                    parsed = _parse_order(symbol, item, is_trigger=True)
                    if parsed.client_order_id == client_order_id:
                        return parsed
            raise
        parsed = _parse_order(symbol, raw, is_trigger=True)
        if parsed.trigger_price is None:
            return ExchangeOrder(
                order_id=parsed.order_id,
                client_order_id=parsed.client_order_id or (client_order_id or ""),
                symbol=symbol,
                side=stop_side,
                order_type="STOP_MARKET",
                qty=rounded_qty,
                trigger_price=rounded_stop,
                reduce_only=True,
                is_trigger=True,
            )
        return parsed

    def cancel_stop_order(self, symbol: str, order_id: str) -> bool:
        cs = to_ccxt_symbol(symbol)
        try:
            self.exchange.cancel_order(order_id, cs, params={"trigger": True})
            return True
        except Exception as exc:
            if _is_missing_order_error(exc):
                return False
            raise
