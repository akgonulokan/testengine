from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import (
    DAILY_MAX_LOSS_PCT,
    GROSS_CAP,
    INIT_CASH,
    MAINTENANCE_MARGIN_RATE,
    MAX_CONCURRENT_POSITIONS,
    MAX_SAME_DIRECTION,
    PER_SYMBOL_CAP,
    RISK_PCT,
    TRAILING_ATR_MULT,
)
from src.engine.accounting import Account, AccountingError, Trade
from src.engine.fills import FillConfig, FillModel, OrderRejected
from src.engine.margin import maintenance_margin, portfolio_liquidated
from src.engine.position import Position
from src.engine.stats import (
    annualized_return,
    calmar_ratio,
    max_drawdown,
    sharpe_daily,
    sortino_daily,
    trade_sharpe,
)
from src.strategies.base import validate_features
from src.validation import DataValidationError, assert_finite, assert_ohlc_consistency

REQUIRED_COLUMNS = (
    "open", "high", "low", "close", "volume", "atr",
    "adv_quote", "long_sig", "short_sig",
)


@dataclass
class SymbolData:

    symbol: str
    frame: pd.DataFrame
    funding: pd.Series | None = None


@dataclass
class PortfolioConfig:
    init_cash: float = INIT_CASH
    risk_pct: float = RISK_PCT
    trailing_atr_mult: float = TRAILING_ATR_MULT
    max_concurrent: int = MAX_CONCURRENT_POSITIONS
    max_same_direction: int = MAX_SAME_DIRECTION
    gross_cap: float = GROSS_CAP
    per_symbol_cap: float = PER_SYMBOL_CAP
    daily_max_loss_pct: float = DAILY_MAX_LOSS_PCT
    mmr_map: dict[str, float] = field(default_factory=lambda: dict(MAINTENANCE_MARGIN_RATE))
    symbol_meta: dict[str, dict] = field(default_factory=dict)
    fill: FillConfig = field(default_factory=FillConfig)
    fixed_notional: float | None = None
    take_profit_pct: float | None = None
    tp_atr_mult: float | None = None
    enable_trailing: bool = True
    reverse_mode: str = "none"
    initial_stop_atr_mult: float | None = None
    use_strategy_exit: bool = False
    min_adv_quote: float | None = None
    max_bar_range_pct: float | None = None
    max_adverse_funding_rate: float | None = None
    htf_ema_period: int | None = None

    def __post_init__(self) -> None:
        if self.init_cash <= 0:
            raise ValueError("init_cash must be positive.")
        if self.risk_pct <= 0:
            raise ValueError("risk_pct must be positive.")
        if self.trailing_atr_mult <= 0:
            raise ValueError("trailing_atr_mult must be positive.")
        if self.max_concurrent < 1:
            raise ValueError("max_concurrent must be at least 1.")
        if self.max_same_direction < 1:
            raise ValueError("max_same_direction must be at least 1.")
        if self.gross_cap <= 0:
            raise ValueError("gross_cap must be positive.")
        if self.per_symbol_cap <= 0:
            raise ValueError("per_symbol_cap must be positive.")
        if self.daily_max_loss_pct <= 0:
            raise ValueError("daily_max_loss_pct must be positive.")
        if self.fixed_notional is not None and self.fixed_notional <= 0:
            raise ValueError("fixed_notional must be positive.")
        if self.take_profit_pct is not None and self.take_profit_pct <= 0:
            raise ValueError("take_profit_pct must be positive.")
        if self.tp_atr_mult is not None and self.tp_atr_mult <= 0:
            raise ValueError("tp_atr_mult must be positive.")
        if self.take_profit_pct is not None and self.tp_atr_mult is not None:
            raise ValueError("take_profit_pct and tp_atr_mult cannot both be set.")
        if self.reverse_mode not in ("none", "close", "flip"):
            raise ValueError("reverse_mode must be 'none', 'close', or 'flip'.")
        if self.initial_stop_atr_mult is not None and self.initial_stop_atr_mult <= 0:
            raise ValueError("initial_stop_atr_mult must be positive.")
        if self.min_adv_quote is not None and self.min_adv_quote <= 0:
            raise ValueError("min_adv_quote must be positive.")
        if self.max_bar_range_pct is not None and self.max_bar_range_pct <= 0:
            raise ValueError("max_bar_range_pct must be positive.")
        if self.max_adverse_funding_rate is not None and self.max_adverse_funding_rate < 0:
            raise ValueError("max_adverse_funding_rate cannot be negative.")
        if self.htf_ema_period is not None and self.htf_ema_period < 2:
            raise ValueError("htf_ema_period must be at least 2.")


@dataclass
class PortfolioResult:
    equity: pd.Series
    trades: list[Trade]
    metrics: dict
    daily_limit_days: int
    in_market: pd.Series
    positions_count: pd.Series
    rejections: list[dict]
    equity_identity_error: float
    max_gross_ratio: float
    max_symbol_ratio: float
    liquidations: int = 0
    bankruptcy_shortfall: float = 0.0

    def trades_frame(self) -> pd.DataFrame:
        return pd.DataFrame([t.as_dict() for t in self.trades])


def _last_known_funding_series(
    raw_funding: pd.Series | pd.DataFrame | None,
    index: pd.DatetimeIndex,
) -> np.ndarray:
    n = len(index)
    out = np.zeros(n, dtype=np.float64)
    if raw_funding is None or len(raw_funding) == 0 or n == 0:
        return out
    ser = (
        raw_funding["funding_rate"]
        if isinstance(raw_funding, pd.DataFrame)
        else raw_funding
    )
    ser = ser.dropna().sort_index()
    if len(ser) == 0:
        return out
    f_ns = ser.index.as_unit("ns").asi8
    b_ns = index.as_unit("ns").asi8
    vals = ser.to_numpy(dtype=np.float64)
    pos = np.searchsorted(f_ns, b_ns, side="right") - 1
    valid = pos >= 0
    out[valid] = vals[pos[valid]]
    return out


def _align_funding(
    symbol: str,
    raw_funding: pd.Series | pd.DataFrame | None,
    index: pd.DatetimeIndex,
    bar_delta: pd.Timedelta,
) -> np.ndarray:
    n = len(index)
    if raw_funding is None:
        return np.zeros(n, dtype=np.float64)

    series = raw_funding
    if isinstance(series, pd.DataFrame):
        if "funding_rate" not in series.columns:
            raise DataValidationError(f"{symbol}: funding missing 'funding_rate' column.")
        series = series["funding_rate"]

    if not isinstance(series, pd.Series):
        raise DataValidationError(f"{symbol}: funding must be a pandas Series.")
    if not isinstance(series.index, pd.DatetimeIndex):
        raise DataValidationError(f"{symbol}: funding index must be a DatetimeIndex.")
    if series.index.tz is None:
        raise DataValidationError(f"{symbol}: funding index must be UTC tz-aware.")

    assert_finite(series, f"{symbol}.funding")

    rate_per_bar = np.zeros(n, dtype=np.float64)
    if series.empty or n == 0:
        return rate_per_bar

    idx_ns = index.tz_convert("UTC").as_unit("ns").asi8
    ev_ns = series.index.tz_convert("UTC").as_unit("ns").asi8
    delta_ns = int(bar_delta / pd.Timedelta(nanoseconds=1))

    # Assign funding events to [t, t + bar_delta) buckets so timestamps align without lookahead.
    pos = np.searchsorted(idx_ns, ev_ns, side="right") - 1
    valid = pos >= 0
    safe_pos = np.maximum(pos, 0)
    keep = valid & (ev_ns < idx_ns[safe_pos] + delta_ns)
    if keep.any():
        np.add.at(
            rate_per_bar,
            pos[keep],
            series.to_numpy(dtype=np.float64)[keep],
        )
    return rate_per_bar


class PortfolioEngine:
    def __init__(self, config: PortfolioConfig | None = None) -> None:
        self.config = config or PortfolioConfig()
        self.fill_model = FillModel(self.config.fill)

    def _prepare(
        self, data: dict[str, SymbolData], period=None
    ) -> tuple[list[str], pd.DatetimeIndex, dict[str, pd.DataFrame]]:
        if not data:
            raise DataValidationError("Portfolio requires at least one symbol.")

        symbols = sorted(data)
        index = data[symbols[0]].frame.index
        if not isinstance(index, pd.DatetimeIndex):
            raise DataValidationError("Symbol frame must have a DatetimeIndex.")
        if index.tz is None:
            raise DataValidationError("Symbol frame must be UTC tz-aware.")
        if not index.is_monotonic_increasing or not index.is_unique:
            raise DataValidationError("Index must be chronologically sorted and unique.")

        frames: dict[str, pd.DataFrame] = {}
        for symbol in symbols:
            frame = data[symbol].frame
            missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
            if missing:
                raise DataValidationError(f"{symbol}: missing columns {missing}.")
            if not frame.index.equals(index):
                raise DataValidationError(
                    f"{symbol}: index is not aligned with other symbols. "
                    "All snapshot symbols must share the same grid."
                )
            assert_ohlc_consistency(frame)
            try:
                validate_features(frame)
            except ValueError as exc:
                raise DataValidationError(f"{symbol}: {exc}") from exc
            frames[symbol] = frame

        if period is not None:
            mask = (index >= pd.Timestamp(period.start, tz="UTC")) & (
                index < pd.Timestamp(period.end, tz="UTC")
            )
            if not mask.any():
                raise DataValidationError(f"{period.label}: no bars in period.")
            index = index[mask]
            frames = {s: f.loc[index] for s, f in frames.items()}

        return symbols, index, frames

    def run(self, data: dict[str, SymbolData], period=None) -> PortfolioResult:
        cfg = self.config
        symbols, index, frames = self._prepare(data, period)
        n = len(index)
        bar_delta = index[1] - index[0] if n > 1 else pd.Timedelta(hours=1)

        acct = Account(cash=float(cfg.init_cash))
        trades: list[Trade] = []
        rejections: list[dict] = []

        equity_curve = np.full(n, np.nan, dtype=np.float64)
        in_market = np.zeros(n, dtype=np.float64)
        counts = np.zeros(n, dtype=np.float64)
        gross_ratio = np.zeros(n, dtype=np.float64)
        symbol_ratio = np.zeros(n, dtype=np.float64)

        identity_error = 0.0
        identity_tol = 1e-6 * max(1.0, float(cfg.init_cash))
        realized_net_sum = 0.0
        liquidations = 0
        bankruptcy_shortfall = 0.0

        daily_limit_days = 0
        current_day = None
        day_start_equity = float(cfg.init_cash)
        daily_locked = False

        arrays: dict[str, dict[str, np.ndarray]] = {}
        rate_per_bar: dict[str, np.ndarray] = {}
        last_funding: dict[str, np.ndarray] = {}
        for symbol in symbols:
            frame = frames[symbol]
            arrays[symbol] = {
                "open": frame["open"].to_numpy(dtype=np.float64),
                "high": frame["high"].to_numpy(dtype=np.float64),
                "low": frame["low"].to_numpy(dtype=np.float64),
                "close": frame["close"].to_numpy(dtype=np.float64),
                "atr": frame["atr"].to_numpy(dtype=np.float64),
                "adv_quote": frame["adv_quote"].to_numpy(dtype=np.float64),
                "volume": frame["volume"].to_numpy(dtype=np.float64),
                "long_sig": frame["long_sig"].to_numpy(dtype=bool),
                "short_sig": frame["short_sig"].to_numpy(dtype=bool),
                "exit_long_sig": (
                    frame["exit_long_sig"].to_numpy(dtype=bool)
                    if "exit_long_sig" in frame.columns
                    else np.zeros(n, dtype=bool)
                ),
                "exit_short_sig": (
                    frame["exit_short_sig"].to_numpy(dtype=bool)
                    if "exit_short_sig" in frame.columns
                    else np.zeros(n, dtype=bool)
                ),
            }
            if cfg.htf_ema_period is not None:
                full_ema = (
                    data[symbol]
                    .frame["close"]
                    .ewm(span=int(cfg.htf_ema_period), adjust=False)
                    .mean()
                )
                arrays[symbol]["htf_ema"] = full_ema.loc[index].to_numpy(dtype=np.float64)
            rate_per_bar[symbol] = _align_funding(
                symbol, data[symbol].funding, index, bar_delta
            )
            last_funding[symbol] = _last_known_funding_series(data[symbol].funding, index)

        for i in range(n):
            t = index[i]

            day = t.date()
            if current_day is None:
                current_day = day
                day_start_equity = float(cfg.init_cash)
                daily_locked = False
            elif day != current_day:
                current_day = day
                day_start_equity = float(equity_curve[i - 1])
                daily_locked = False

            for symbol in sorted(acct.positions):
                rate = float(rate_per_bar[symbol][i])
                if rate != 0.0:
                    acct.apply_funding(symbol, rate, float(arrays[symbol]["open"][i]))

            closed_on_signal: set[str] = set()
            if (cfg.use_strategy_exit or cfg.reverse_mode in ("close", "flip")) and acct.positions:
                signal_index = i - 1 - int(cfg.fill.latency_bars)
                if signal_index >= 0:
                    for symbol in sorted(list(acct.positions)):
                        pos = acct.positions[symbol]
                        long_sig = bool(arrays[symbol]["long_sig"][signal_index])
                        short_sig = bool(arrays[symbol]["short_sig"][signal_index])
                        conflict = long_sig and short_sig
                        opp = (not conflict) and (
                            (pos.is_long and short_sig) or ((not pos.is_long) and long_sig)
                        )
                        strat_exit = False
                        if cfg.use_strategy_exit:
                            strat_exit = bool(
                                arrays[symbol]["exit_long_sig"][signal_index]
                                if pos.is_long
                                else arrays[symbol]["exit_short_sig"][signal_index]
                            )

                        reason: str | None = None
                        if strat_exit:
                            reason = "STRATEGY_EXIT"
                        elif cfg.reverse_mode in ("close", "flip") and opp:
                            reason = "SIGNAL_EXIT"

                        if reason is None:
                            continue

                        open_ = float(arrays[symbol]["open"][i])
                        tick = cfg.symbol_meta.get(symbol, {}).get("tick_size")
                        adv_prev = (
                            float(arrays[symbol]["adv_quote"][i - 1])
                            if i > 0
                            else float("nan")
                        )
                        price = self.fill_model.exit_price(
                            pos.direction,
                            open_,
                            pos.qty * open_,
                            adv_prev,
                            tick_size=tick,
                        )
                        fee = self.fill_model.fee(pos.qty, price)
                        trade = acct.close_position(
                            symbol, price, fee, t, reason
                        )
                        trades.append(trade)
                        realized_net_sum += trade.net_pnl
                        if reason == "STRATEGY_EXIT":
                            if not (cfg.reverse_mode == "flip" and opp):
                                closed_on_signal.add(symbol)
                        elif cfg.reverse_mode == "close":
                            closed_on_signal.add(symbol)

            self._entries(
                acct,
                rejections,
                arrays,
                symbols,
                i,
                t,
                daily_locked,
                closed_on_signal=closed_on_signal,
                last_funding=last_funding,
            )

            if acct.positions:
                stress = {
                    symbol: float(
                        arrays[symbol]["low"][i]
                        if pos.is_long
                        else arrays[symbol]["high"][i]
                    )
                    for symbol, pos in acct.positions.items()
                }
                stress_equity = acct.equity(stress)
                stress_mm = maintenance_margin(acct.positions, stress, cfg.mmr_map)
                if portfolio_liquidated(stress_equity, stress_mm):
                    liquidations += 1
                    for symbol in sorted(list(acct.positions)):
                        pos = acct.positions[symbol]
                        ref = stress[symbol]
                        tick = cfg.symbol_meta.get(symbol, {}).get("tick_size")
                        adv_prev = (
                            float(arrays[symbol]["adv_quote"][i - 1])
                            if i > 0
                            else float("nan")
                        )
                        price = self.fill_model.exit_price(
                            pos.direction, ref, pos.qty * ref, adv_prev, tick_size=tick
                        )
                        fee = self.fill_model.fee(pos.qty, price)
                        trade = acct.close_position(symbol, price, fee, t, "LIQUIDATION")
                        trades.append(trade)
                        realized_net_sum += trade.net_pnl
                    if acct.cash < 0.0:
                        bankruptcy_shortfall += -acct.cash
                        acct.cash = 0.0

            for symbol in sorted(list(acct.positions)):
                pos = acct.positions[symbol]
                low = float(arrays[symbol]["low"][i])
                high = float(arrays[symbol]["high"][i])
                open_ = float(arrays[symbol]["open"][i])

                hit = (pos.is_long and low <= pos.stop_price) or (
                    (not pos.is_long) and high >= pos.stop_price
                )
                if not hit:
                    continue

                # Stop-loss is checked before take-profit to keep intrabar ambiguity pessimistic.
                if pos.is_long:
                    base = min(open_, pos.stop_price)
                    reason = "STOP_GAP" if base < pos.stop_price else "STOP"
                else:
                    base = max(open_, pos.stop_price)
                    reason = "STOP_GAP" if base > pos.stop_price else "STOP"

                tick = cfg.symbol_meta.get(symbol, {}).get("tick_size")
                adv_prev = (
                    float(arrays[symbol]["adv_quote"][i - 1])
                    if i > 0
                    else float("nan")
                )
                price = self.fill_model.exit_price(
                    pos.direction, base, pos.qty * base, adv_prev, tick_size=tick
                )
                fee = self.fill_model.fee(pos.qty, price)
                trade = acct.close_position(symbol, price, fee, t, reason)
                trades.append(trade)
                realized_net_sum += trade.net_pnl

            for symbol in sorted(list(acct.positions)):
                pos = acct.positions[symbol]
                if pos.tp_price is None:
                    continue
                low = float(arrays[symbol]["low"][i])
                high = float(arrays[symbol]["high"][i])
                open_ = float(arrays[symbol]["open"][i])

                hit = (pos.is_long and high >= pos.tp_price) or (
                    (not pos.is_long) and low <= pos.tp_price
                )
                if not hit:
                    continue

                base = (
                    max(open_, pos.tp_price)
                    if pos.is_long
                    else min(open_, pos.tp_price)
                )
                tick = cfg.symbol_meta.get(symbol, {}).get("tick_size")
                adv_prev = (
                    float(arrays[symbol]["adv_quote"][i - 1]) if i > 0 else float("nan")
                )
                price = self.fill_model.exit_price(
                    pos.direction, base, pos.qty * base, adv_prev, tick_size=tick
                )
                fee = self.fill_model.fee(pos.qty, price)
                trade = acct.close_position(symbol, price, fee, t, "TP")
                trades.append(trade)
                realized_net_sum += trade.net_pnl

            # Use close[i]/atr[i] for trailing updates so the new stop only takes effect on bar i + 1.
            closes = {s: float(arrays[s]["close"][i]) for s in symbols}
            for symbol in acct.positions:
                pos = acct.positions[symbol]
                pos.bars_held += 1
                if cfg.enable_trailing:
                    pos.update_trailing_stop(
                        closes[symbol], float(arrays[symbol]["atr"][i]), cfg.trailing_atr_mult
                    )

            equity = acct.equity(closes)
            equity_curve[i] = equity
            counts[i] = float(acct.count())
            in_market[i] = 1.0 if acct.count() > 0 else 0.0

            if equity > 0.0:
                gross = acct.gross_notional(closes)
                gross_ratio[i] = gross / equity
                if acct.positions:
                    symbol_ratio[i] = max(
                        abs(p.notional(closes[s])) for s, p in acct.positions.items()
                    ) / equity

            if not daily_locked and day_start_equity > 0.0:
                if equity - day_start_equity <= -cfg.daily_max_loss_pct * day_start_equity:
                    daily_locked = True
                    daily_limit_days += 1

            rhs = (
                float(cfg.init_cash)
                + realized_net_sum
                + sum(
                    pos.unrealized(closes[s]) - pos.entry_fee - pos.funding_acc
                    for s, pos in acct.positions.items()
                )
                + bankruptcy_shortfall
            )
            err = abs(equity - rhs)
            identity_error = max(identity_error, err)
            if err > identity_tol:
                raise AccountingError(
                    f"Accounting identity broken ({t}): equity={equity:.8f}, "
                    f"expected={rhs:.8f}, diff={err:.2e}."
                )

            if equity <= 0.0 and not acct.positions:
                equity_curve[i:] = 0.0
                break

        if acct.positions:
            t = index[-1]
            for symbol in sorted(list(acct.positions)):
                pos = acct.positions[symbol]
                base = float(arrays[symbol]["close"][n - 1])
                tick = cfg.symbol_meta.get(symbol, {}).get("tick_size")
                adv_last = float(arrays[symbol]["adv_quote"][n - 1])
                price = self.fill_model.exit_price(
                    pos.direction, base, pos.qty * base, adv_last, tick_size=tick
                )
                fee = self.fill_model.fee(pos.qty, price)
                trade = acct.close_position(symbol, price, fee, t, "EOD")
                trades.append(trade)
                realized_net_sum += trade.net_pnl
            equity_curve[-1] = acct.equity({})
            in_market[-1] = False
            counts[-1] = 0
            rhs_eod = float(cfg.init_cash) + realized_net_sum + bankruptcy_shortfall
            err_eod = abs(float(equity_curve[-1]) - rhs_eod)
            identity_error = max(identity_error, err_eod)
            if err_eod > identity_tol:
                raise AccountingError(
                    f"EOD accounting identity broken: equity={equity_curve[-1]:.8f}, "
                    f"expected={rhs_eod:.8f}, diff={err_eod:.2e}."
                )

        equity_series = pd.Series(equity_curve, index=index, name="equity")
        in_market_series = pd.Series(in_market, index=index, name="in_market")
        metrics = self._metrics(
            equity_series,
            trades,
            in_market,
            index,
            bar_delta,
            liquidations=liquidations,
            bankruptcy_shortfall=bankruptcy_shortfall,
            daily_limit_days=daily_limit_days,
            n_rejections=len(rejections),
        )

        return PortfolioResult(
            equity=equity_series,
            trades=trades,
            metrics=metrics,
            daily_limit_days=daily_limit_days,
            in_market=in_market_series,
            positions_count=pd.Series(counts, index=index, name="positions"),
            rejections=rejections,
            equity_identity_error=float(identity_error),
            max_gross_ratio=float(np.nanmax(gross_ratio)) if n else 0.0,
            max_symbol_ratio=float(np.nanmax(symbol_ratio)) if n else 0.0,
            liquidations=liquidations,
            bankruptcy_shortfall=float(bankruptcy_shortfall),
        )

    def _entries(
        self,
        acct: Account,
        rejections: list[dict],
        arrays: dict[str, dict[str, np.ndarray]],
        symbols: list[str],
        i: int,
        t: pd.Timestamp,
        daily_locked: bool,
        *,
        closed_on_signal: set[str] | None = None,
        last_funding: dict[str, np.ndarray] | None = None,
    ) -> None:
        cfg = self.config
        latency = int(cfg.fill.latency_bars)
        signal_index = i - 1 - latency
        if signal_index < 0:
            return

        marks = {s: float(arrays[s]["open"][i]) for s in symbols}
        equity = acct.equity(marks)

        def reject(symbol: str, direction: int, reason: str, detail: str) -> None:
            rejections.append(
                {
                    "time": t,
                    "symbol": symbol,
                    "direction": direction,
                    "reason": reason,
                    "detail": detail,
                }
            )

        for symbol in symbols:
            if closed_on_signal and symbol in closed_on_signal:
                continue
            long_sig = bool(arrays[symbol]["long_sig"][signal_index])
            short_sig = bool(arrays[symbol]["short_sig"][signal_index])
            if not long_sig and not short_sig:
                continue
            if long_sig and short_sig:
                reject(symbol, 0, "conflict", "long and short signals active simultaneously")
                continue

            direction = 1 if long_sig else -1

            if daily_locked:
                reject(symbol, direction, "daily_limit", "daily loss limit active")
                continue
            if equity <= 0.0:
                reject(symbol, direction, "no_equity", f"equity <= 0 ({equity:.2f})")
                continue
            if acct.has(symbol):
                reject(symbol, direction, "in_position", "symbol already has an open position")
                continue
            if "htf_ema" in arrays[symbol]:
                c_sig = float(arrays[symbol]["close"][signal_index])
                ema_sig = float(arrays[symbol]["htf_ema"][signal_index])
                if np.isfinite(ema_sig) and (
                    (direction == 1 and c_sig < ema_sig)
                    or (direction == -1 and c_sig > ema_sig)
                ):
                    reject(
                        symbol,
                        direction,
                        "htf_trend_filter",
                        f"close {c_sig:.4f} vs EMA({cfg.htf_ema_period})={ema_sig:.4f}",
                    )
                    continue
            if acct.count() >= cfg.max_concurrent:
                reject(
                    symbol,
                    direction,
                    "max_concurrent",
                    f"max concurrent limit ({cfg.max_concurrent})",
                )
                continue
            if acct.count_direction(direction) >= cfg.max_same_direction:
                reject(
                    symbol,
                    direction,
                    "max_same_direction",
                    f"max same-direction limit ({cfg.max_same_direction})",
                )
                continue

            if cfg.min_adv_quote is not None:
                adv_prev = float(arrays[symbol]["adv_quote"][i - 1])
                if (not np.isfinite(adv_prev)) or adv_prev < cfg.min_adv_quote:
                    reject(
                        symbol,
                        direction,
                        "low_liquidity",
                        f"ADV {adv_prev / 1e6:.1f}M < {cfg.min_adv_quote / 1e6:.1f}M",
                    )
                    continue

            if cfg.max_bar_range_pct is not None:
                prev_o = float(arrays[symbol]["open"][i - 1])
                prev_h = float(arrays[symbol]["high"][i - 1])
                prev_l = float(arrays[symbol]["low"][i - 1])
                prev_rng = ((prev_h - prev_l) / prev_o) if prev_o > 0.0 else float("inf")
                if prev_rng > cfg.max_bar_range_pct:
                    reject(
                        symbol,
                        direction,
                        "extreme_volatility",
                        f"bar range {prev_rng * 100:.1f}% > {cfg.max_bar_range_pct * 100:.1f}%",
                    )
                    continue

            if cfg.max_adverse_funding_rate is not None and last_funding is not None:
                adv_f = direction * float(last_funding[symbol][i - 1])
                if adv_f > cfg.max_adverse_funding_rate:
                    reject(
                        symbol,
                        direction,
                        "adverse_funding",
                        f"adverse funding {adv_f * 100:.4f}% > {cfg.max_adverse_funding_rate * 100:.4f}%",
                    )
                    continue

            atr_val = float(arrays[symbol]["atr"][i - 1])
            init_mult = (
                float(cfg.initial_stop_atr_mult)
                if cfg.initial_stop_atr_mult is not None
                else float(cfg.trailing_atr_mult)
            )
            stop_distance = init_mult * atr_val
            if not np.isfinite(atr_val) or atr_val <= 0.0 or stop_distance <= 0.0:
                reject(
                    symbol,
                    direction,
                    "invalid_atr",
                    f"invalid ATR or stop distance (atr={atr_val})",
                )
                continue

            gross_now = acct.gross_notional(marks)
            max_notional = min(
                cfg.per_symbol_cap * equity,
                cfg.gross_cap * equity - gross_now,
            )
            if max_notional <= 0.0:
                reject(
                    symbol,
                    direction,
                    "cap_exhausted",
                    f"notional cap exhausted (gross={gross_now:.2f})",
                )
                continue

            entry_ref = marks[symbol]
            if cfg.fixed_notional is not None:
                notional = min(float(cfg.fixed_notional), max_notional)
            else:
                risk_amount = equity * cfg.risk_pct
                qty = risk_amount / stop_distance
                notional = min(qty * entry_ref, max_notional)

            # adv_quote[i - 1] avoids using bar i's final volume during entry sizing/impact.
            try:
                meta = cfg.symbol_meta.get(symbol, {})
                qty, price, fee = self.fill_model.build(
                    direction,
                    entry_ref,
                    notional,
                    float(arrays[symbol]["adv_quote"][i - 1]),
                    float(arrays[symbol]["volume"][i - 1]) * entry_ref,
                    tick_size=meta.get("tick_size"),
                    step_size=meta.get("step_size"),
                    min_notional=meta.get("min_notional"),
                )
            except OrderRejected as exc:
                reject(symbol, direction, exc.code, str(exc))
                continue

            if cfg.take_profit_pct is not None:
                tp_price: float | None = price * (1.0 + float(cfg.take_profit_pct) * direction)
            elif cfg.tp_atr_mult is not None:
                tp_price = price + float(cfg.tp_atr_mult) * atr_val * direction
            else:
                tp_price = None

            position = Position(
                symbol=symbol,
                direction=direction,
                qty=qty,
                entry_price=price,
                entry_time=t,
                stop_price=price - stop_distance * direction,
                entry_fee=fee,
                tp_price=tp_price,
            )
            acct.add_position(position)
            acct.charge_fee(fee)

    def _metrics(
        self,
        equity: pd.Series,
        trades: list[Trade],
        in_market: np.ndarray,
        index: pd.DatetimeIndex,
        bar_delta: pd.Timedelta,
        *,
        liquidations: int,
        bankruptcy_shortfall: float,
        daily_limit_days: int,
        n_rejections: int,
    ) -> dict:
        n = len(trades)
        init = float(self.config.init_cash)
        final = float(equity.iloc[-1]) if len(equity) else init

        if len(index) > 0:
            head = pd.Series(
                [init],
                index=pd.DatetimeIndex([index[0] - bar_delta]),
                name="equity",
            )
            metric_equity = pd.concat([head, equity])
            years = (
                metric_equity.index[-1] - metric_equity.index[0]
            ).total_seconds() / (86400.0 * 365.0)
        else:
            metric_equity = equity
            years = 0.0

        if n:
            pnls = pd.Series([t.net_pnl for t in trades])
            gross_win = float(pnls[pnls > 0].sum())
            gross_loss = float(-pnls[pnls < 0].sum())
            profit_factor = gross_win / gross_loss if gross_loss > 0 else None
            avg_trade = float(pnls.mean())
        else:
            pnls = pd.Series(dtype=float)
            profit_factor = None
            avg_trade = 0.0

        traded_notional = sum(t.qty * t.entry_price + t.qty * t.exit_price for t in trades)
        avg_equity = float(equity.mean()) if len(equity) else init

        return {
            "n": n,
            "n_long": sum(1 for t in trades if t.direction == 1),
            "n_short": sum(1 for t in trades if t.direction == -1),
            "return_pct": (final / init - 1.0) * 100.0,
            "final_equity": final,
            "maxdd_pct": max_drawdown(metric_equity) * 100.0,
            "sharpe_daily": sharpe_daily(metric_equity),
            "sortino_daily": sortino_daily(metric_equity),
            "calmar": calmar_ratio(metric_equity),
            "cagr": annualized_return(metric_equity),
            "trade_sharpe": (
                trade_sharpe(pnls, n / years) if (n >= 2 and years > 0) else None
            ),
            "profit_factor": profit_factor,
            "avg_trade": avg_trade,
            "turnover": (traded_notional / avg_equity / years)
            if (years > 0 and avg_equity > 0)
            else 0.0,
            "time_in_market": float(np.mean(in_market)) if len(in_market) else 0.0,
            "win_rate": (sum(1 for t in trades if t.net_pnl > 0) / n * 100.0) if n else 0.0,
            "liquidations": int(liquidations),
            "bankruptcy_shortfall": float(bankruptcy_shortfall),
            "daily_limit_days": int(daily_limit_days),
            "n_rejections": int(n_rejections),
        }
