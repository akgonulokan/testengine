from __future__ import annotations

from dataclasses import replace

import numpy as np

from src.data.snapshot import Snapshot
from src.engine.portfolio import (
    PortfolioConfig,
    PortfolioEngine,
    PortfolioResult,
    SymbolData,
)
from src.strategies.base import (
    assert_causal_features,
    validate_features,
    validate_param_spec,
)
from src.validation import OHLCV_COLUMNS, DataValidationError


def _instantiate(strategy: type, params):
    if not isinstance(strategy, type):
        raise TypeError(
            "strategy bir sınıf olmalı (cls); hazır instance kabul edilmez."
        )
    validate_param_spec(strategy)
    if type(params) is not strategy.params_cls:
        raise ValueError(
            "params tipi strategy.params_cls ile uyuşmuyor: "
            f"{type(params).__name__} != {strategy.params_cls.__name__}."
        )
    return strategy(params)


def config_from_snapshot(
    snapshot: Snapshot,
    *,
    trailing_atr_mult: float | None = None,
    init_cash: float | None = None,
    risk_pct: float | None = None,
    per_symbol_cap: float | None = None,
    gross_cap: float | None = None,
    fixed_notional: float | None = None,
    take_profit_pct: float | None = None,
    tp_atr_mult: float | None = None,
    enable_trailing: bool | None = None,
    reverse_mode: str | None = None,
    cost_profile: str | None = None,
    commission_pct: float | None = None,
    half_spread_pct: float | None = None,
    impact_coef: float | None = None,
    max_participation: float | None = None,
    initial_stop_atr_mult: float | None = None,
    use_strategy_exit: bool | None = None,
    max_concurrent: int | None = None,
    max_same_direction: int | None = None,
    daily_max_loss_pct: float | None = None,
    min_adv_quote: float | None = None,
    max_bar_range_pct: float | None = None,
    max_adverse_funding_rate: float | None = None,
    htf_ema_period: int | None = None,
) -> PortfolioConfig:
    entries = snapshot.manifest["symbols"]
    mmr = {symbol: float(entry["mmr"]) for symbol, entry in entries.items()}
    symbol_meta = {
        symbol: {
            "tick_size": float(entry["tick_size"]),
            "step_size": float(entry["step_size"]),
            "min_notional": float(entry["min_notional"]),
        }
        for symbol, entry in entries.items()
    }
    cfg = PortfolioConfig(mmr_map=mmr, symbol_meta=symbol_meta)

    fill = cfg.fill
    if cost_profile is not None:
        if cost_profile == "realistic":
            fill = replace(
                fill,
                commission_pct=0.0004,
                half_spread_pct=0.00015,
                impact_coef=0.015,
                max_participation=0.10,
            )
        elif cost_profile != "conservative":
            raise ValueError("cost_profile 'conservative' veya 'realistic' olmalı.")

    fill_overrides: dict[str, object] = {}
    if commission_pct is not None:
        fill_overrides["commission_pct"] = float(commission_pct)
    if half_spread_pct is not None:
        fill_overrides["half_spread_pct"] = float(half_spread_pct)
    if impact_coef is not None:
        fill_overrides["impact_coef"] = float(impact_coef)
    if max_participation is not None:
        fill_overrides["max_participation"] = float(max_participation)
    if fill_overrides:
        fill = replace(fill, **fill_overrides)

    overrides: dict[str, object] = {}
    if fill is not cfg.fill:
        overrides["fill"] = fill
    if trailing_atr_mult is not None:
        overrides["trailing_atr_mult"] = float(trailing_atr_mult)
    if init_cash is not None:
        overrides["init_cash"] = float(init_cash)
    if risk_pct is not None:
        overrides["risk_pct"] = float(risk_pct)
    if per_symbol_cap is not None:
        overrides["per_symbol_cap"] = float(per_symbol_cap)
    if gross_cap is not None:
        overrides["gross_cap"] = float(gross_cap)
    if fixed_notional is not None:
        overrides["fixed_notional"] = float(fixed_notional)
    if take_profit_pct is not None:
        overrides["take_profit_pct"] = float(take_profit_pct)
    if tp_atr_mult is not None:
        overrides["tp_atr_mult"] = float(tp_atr_mult)
    if enable_trailing is not None:
        overrides["enable_trailing"] = bool(enable_trailing)
    if reverse_mode is not None:
        overrides["reverse_mode"] = str(reverse_mode)
    if initial_stop_atr_mult is not None:
        overrides["initial_stop_atr_mult"] = float(initial_stop_atr_mult)
    if use_strategy_exit is not None:
        overrides["use_strategy_exit"] = bool(use_strategy_exit)
    if max_concurrent is not None:
        overrides["max_concurrent"] = int(max_concurrent)
    if max_same_direction is not None:
        overrides["max_same_direction"] = int(max_same_direction)
    if daily_max_loss_pct is not None:
        overrides["daily_max_loss_pct"] = float(daily_max_loss_pct)
    if min_adv_quote is not None:
        overrides["min_adv_quote"] = float(min_adv_quote)
    if max_bar_range_pct is not None:
        overrides["max_bar_range_pct"] = float(max_bar_range_pct)
    if max_adverse_funding_rate is not None:
        overrides["max_adverse_funding_rate"] = float(max_adverse_funding_rate)
    if htf_ema_period is not None:
        overrides["htf_ema_period"] = int(htf_ema_period)
    if overrides:
        cfg = replace(cfg, **overrides)
    return cfg


def load_symbol_data(
    snapshot: Snapshot,
    strategy: type,
    params,
    symbols: list[str] | None = None,
) -> dict[str, SymbolData]:
    instance = _instantiate(strategy, params)
    selected = symbols or snapshot.symbols
    unknown = [s for s in selected if s not in snapshot.manifest["symbols"]]
    if unknown:
        raise DataValidationError(
            f"Snapshot içinde olmayan sembol(ler): {unknown}. Mevcut: {snapshot.symbols}"
        )
    data: dict[str, SymbolData] = {}
    aligned_index = None

    for symbol in selected:
        frame = snapshot.ohlcv(symbol)
        funding = snapshot.funding(symbol)
        if aligned_index is None:
            aligned_index = frame.index
        elif not frame.index.equals(aligned_index):
            raise DataValidationError(
                f"{symbol}: index diğer sembollerle hizalı değil. "
                "Snapshot tüm sembolleri aynı ızgarada sağlamalı."
            )
        features = instance.build_features(frame)
        try:
            validate_features(features)
        except ValueError as exc:
            raise DataValidationError(f"{symbol}: {exc}") from exc
        if not features.index.equals(frame.index):
            raise DataValidationError(
                f"{symbol}: build_features index'i değiştirdi."
            )
        for col in OHLCV_COLUMNS:
            if col not in features.columns or not np.array_equal(
                features[col].to_numpy(), frame[col].to_numpy()
            ):
                raise DataValidationError(
                    f"{symbol}: build_features OHLCV sütunlarını değiştirdi ({col})."
                )
        try:
            assert_causal_features(instance, frame, features)
        except ValueError as exc:
            raise DataValidationError(f"{symbol}: {exc}") from exc
        data[symbol] = SymbolData(symbol=symbol, frame=features, funding=funding)

    return data


def run_portfolio_backtest(
    snapshot: Snapshot,
    strategy: type,
    params,
    period=None,
    *,
    symbols: list[str] | None = None,
    config: PortfolioConfig | None = None,
    trailing_atr_mult: float | None = None,
) -> PortfolioResult:
    data = load_symbol_data(snapshot, strategy, params, symbols=symbols)
    cfg = config or config_from_snapshot(
        snapshot, trailing_atr_mult=trailing_atr_mult
    )
    return PortfolioEngine(cfg).run(data, period=period)
