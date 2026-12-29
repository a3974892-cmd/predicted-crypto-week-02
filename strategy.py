#!/usr/bin/env python3
"""
strategy.py: Pure signal and sizing logic for predicted-crypto-week-02.
Conservative crypto spot paper-trading bot on predicted.gg.
Spot only, long-or-flat, tiny positions, steady small gains, no leverage, no perps, no shorts.
Scored by annualized MPPM(gamma=10).
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
from typing import Dict, List, Optional, Tuple


DEADLINE_UTC = datetime(2027, 1, 4, 21, 30, 0, tzinfo=timezone.utc)


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    min_qty: Decimal
    qty_increment: Decimal
    price_increment: Decimal


DEFAULT_INSTRUMENTS: Dict[str, InstrumentSpec] = {
    "BTC-USD": InstrumentSpec(
        symbol="BTC-USD",
        min_qty=Decimal("0.00006"),
        qty_increment=Decimal("0.00000001"),
        price_increment=Decimal("0.1"),
    ),
    "ETH-USD": InstrumentSpec(
        symbol="ETH-USD",
        min_qty=Decimal("0.002"),
        qty_increment=Decimal("0.00000001"),
        price_increment=Decimal("0.01"),
    ),
    "SOL-USD": InstrumentSpec(
        symbol="SOL-USD",
        min_qty=Decimal("0.05"),
        qty_increment=Decimal("0.00000001"),
        price_increment=Decimal("0.01"),
    ),
}


@dataclass
class StrategyConfig:
    max_coin_notional: float = 6000.0
    max_total_notional: float = 15000.0
    slice_notional: float = 850.0
    hard_stop_loss_pct: float = 0.015  # 1.5% loss on position
    daily_loss_cap_pct: float = 0.004  # 0.4% drop in equity from UTC day start
    clear_threshold: float = 0.0005    # 0.05% difference between fast and slow EMA
    fast_period: int = 12
    slow_period: int = 48
    min_history_for_entry: int = 12
    deadline_utc: datetime = DEADLINE_UTC


@dataclass
class PositionState:
    symbol: str
    qty: Decimal = Decimal("0")
    avg_cost: Decimal = Decimal("0")
    cost_basis: Decimal = Decimal("0")
    market_value: Decimal = Decimal("0")


@dataclass
class OrderIntent:
    symbol: str
    side: str  # "buy" or "sell"
    qty: str   # string decimal representation
    notional: float
    reason: str


def quantize_qty(qty: float | Decimal, qty_increment: str | Decimal) -> Decimal:
    """Quantize quantity down to a multiple of qty_increment."""
    if not isinstance(qty, Decimal):
        qty = Decimal(str(qty))
    if not isinstance(qty_increment, Decimal):
        qty_increment = Decimal(str(qty_increment))
    steps = (qty / qty_increment).to_integral_value(rounding=ROUND_DOWN)
    return (steps * qty_increment).quantize(qty_increment)


def compute_ema(prices: List[float], period: int) -> Optional[float]:
    """
    Compute Exponential Moving Average (EMA) over prices.
    Uses SMA over first `period` elements as seed, then standard EMA recursion.
    If len(prices) < period, falls back to average of available prices.
    """
    if not prices:
        return None
    if len(prices) < period:
        return sum(prices) / len(prices)

    k = 2.0 / (period + 1)
    ema = sum(prices[:period]) / period
    for p in prices[period:]:
        ema = (p * k) + (ema * (1.0 - k))
    return ema


def evaluate_signal(
    prices: List[float],
    fast_period: int = 12,
    slow_period: int = 48,
    clear_threshold: float = 0.0005,
) -> Tuple[str, Optional[float], Optional[float]]:
    """
    Evaluate EMA(fast) vs EMA(slow) signal.
    Returns (signal_type, ema_fast, ema_slow).
    signal_type is one of:
      - "CLEAR_BULLISH": fast > slow * (1 + threshold)
      - "WEAK_BULLISH": slow < fast <= slow * (1 + threshold)
      - "BEARISH": fast < slow
      - "NEUTRAL": fast == slow
      - "INSUFFICIENT_DATA": not enough history
    """
    if len(prices) < fast_period:
        return "INSUFFICIENT_DATA", None, None

    fast_ema = compute_ema(prices, fast_period)
    slow_ema = compute_ema(prices, slow_period)

    if fast_ema is None or slow_ema is None or slow_ema <= 0:
        return "INSUFFICIENT_DATA", fast_ema, slow_ema

    diff_ratio = (fast_ema - slow_ema) / slow_ema

    if diff_ratio >= clear_threshold:
        return "CLEAR_BULLISH", fast_ema, slow_ema
    elif diff_ratio > 0:
        return "WEAK_BULLISH", fast_ema, slow_ema
    elif diff_ratio < 0:
        return "BEARISH", fast_ema, slow_ema
    else:
        return "NEUTRAL", fast_ema, slow_ema


def generate_orders(
    prices: Dict[str, float],
    price_history: Dict[str, List[float]],
    positions: Dict[str, PositionState],
    account_equity: float,
    day_start_equity: float,
    current_time: datetime,
    daily_halt: bool = False,
    config: Optional[StrategyConfig] = None,
    instruments: Optional[Dict[str, InstrumentSpec]] = None,
) -> Tuple[List[OrderIntent], bool, List[str]]:
    """
    Pure decision function for a single bot evaluation cycle.
    Returns (orders_to_send, new_daily_halt_state, log_messages).
    """
    if config is None:
        config = StrategyConfig()
    if instruments is None:
        instruments = DEFAULT_INSTRUMENTS

    orders: List[OrderIntent] = []
    logs: List[str] = []

    # 1. Deadline Check: Flatten all by 2027-01-04 21:30 UTC
    if current_time >= config.deadline_utc:
        logs.append(f"Competition deadline reached ({current_time.isoformat()} >= {config.deadline_utc.isoformat()}). Flattening all positions.")
        for sym, pos in positions.items():
            if pos.qty > Decimal("0"):
                spec = instruments.get(sym, DEFAULT_INSTRUMENTS[sym])
                qty = quantize_qty(pos.qty, spec.qty_increment)
                if qty >= spec.min_qty:
                    price = prices.get(sym, float(pos.avg_cost))
                    orders.append(OrderIntent(
                        symbol=sym,
                        side="sell",
                        qty=str(qty),
                        notional=float(qty) * price,
                        reason="deadline_flatten",
                    ))
        return orders, daily_halt, logs

    # 2. Daily Loss Cap Check: equity drops > 0.4% from day start
    if day_start_equity > 0:
        drawdown_from_day_start = (day_start_equity - account_equity) / day_start_equity
        if drawdown_from_day_start > config.daily_loss_cap_pct:
            daily_halt = True
            logs.append(f"Daily loss cap breached: drawdown {drawdown_from_day_start:.4%} > {config.daily_loss_cap_pct:.4%}. Flattening all and halting for the day.")
            for sym, pos in positions.items():
                if pos.qty > Decimal("0"):
                    spec = instruments.get(sym, DEFAULT_INSTRUMENTS[sym])
                    qty = quantize_qty(pos.qty, spec.qty_increment)
                    if qty >= spec.min_qty:
                        price = prices.get(sym, float(pos.avg_cost))
                        orders.append(OrderIntent(
                            symbol=sym,
                            side="sell",
                            qty=str(qty),
                            notional=float(qty) * price,
                            reason="daily_loss_cap_flatten",
                        ))
            return orders, daily_halt, logs

    # If already in daily halt, do not enter new positions; ensure flat
    if daily_halt:
        logs.append("Daily halt active. No new trades allowed today.")
        for sym, pos in positions.items():
            if pos.qty > Decimal("0"):
                spec = instruments.get(sym, DEFAULT_INSTRUMENTS[sym])
                qty = quantize_qty(pos.qty, spec.qty_increment)
                if qty >= spec.min_qty:
                    price = prices.get(sym, float(pos.avg_cost))
                    orders.append(OrderIntent(
                        symbol=sym,
                        side="sell",
                        qty=str(qty),
                        notional=float(qty) * price,
                        reason="daily_halt_ensure_flat",
                    ))
        return orders, daily_halt, logs

    # 3. Calculate current gross notional across all held positions
    current_total_gross = 0.0
    for sym, pos in positions.items():
        if pos.qty > Decimal("0"):
            curr_price = prices.get(sym, 0.0)
            if curr_price > 0:
                current_total_gross += float(pos.qty) * curr_price

    # 4. Evaluate each symbol
    for sym in ["BTC-USD", "ETH-USD", "SOL-USD"]:
        price = prices.get(sym)
        if not price or price <= 0:
            logs.append(f"{sym}: No valid price quote available ({price}). Skipping.")
            continue

        spec = instruments.get(sym, DEFAULT_INSTRUMENTS[sym])
        pos = positions.get(sym, PositionState(symbol=sym))
        history = price_history.get(sym, [])

        signal, fast_ema, slow_ema = evaluate_signal(
            history,
            fast_period=config.fast_period,
            slow_period=config.slow_period,
            clear_threshold=config.clear_threshold,
        )

        pos_qty = pos.qty
        pos_notional = float(pos_qty) * price

        # 4a. Hard stop loss check on existing position:
        # If position loses > 1.5% of its notional, close it immediately.
        if pos_qty > Decimal("0") and pos.avg_cost > Decimal("0"):
            entry_price = float(pos.avg_cost)
            position_loss_pct = (entry_price - price) / entry_price
            if position_loss_pct > config.hard_stop_loss_pct:
                logs.append(f"{sym}: Hard stop loss triggered (loss {position_loss_pct:.2%} > {config.hard_stop_loss_pct:.2%}). Closing position.")
                sell_qty = quantize_qty(pos_qty, spec.qty_increment)
                if sell_qty >= spec.min_qty:
                    orders.append(OrderIntent(
                        symbol=sym,
                        side="sell",
                        qty=str(sell_qty),
                        notional=float(sell_qty) * price,
                        reason="hard_stop_loss",
                    ))
                continue

        # 4b. Trend signal evaluation
        if signal == "BEARISH":
            # Signal flipped bearish: exit long position cleanly (never short)
            if pos_qty > Decimal("0"):
                logs.append(f"{sym}: EMA({config.fast_period}) {fast_ema:.2f} < EMA({config.slow_period}) {slow_ema:.2f} (Bearish). Closing position.")
                sell_qty = quantize_qty(pos_qty, spec.qty_increment)
                if sell_qty >= spec.min_qty:
                    orders.append(OrderIntent(
                        symbol=sym,
                        side="sell",
                        qty=str(sell_qty),
                        notional=float(sell_qty) * price,
                        reason="signal_exit",
                    ))
            else:
                logs.append(f"{sym}: Bearish signal, staying flat.")

        elif signal == "CLEAR_BULLISH":
            # Signal is clearly bullish: consider adding a slice
            # Check risk/sizing constraints:
            # - coin notional must not exceed max_coin_notional ($6,000)
            # - total gross notional must not exceed max_total_notional ($15,000)
            target_slice = config.slice_notional
            available_coin_budget = config.max_coin_notional - pos_notional
            available_total_budget = config.max_total_notional - current_total_gross

            if available_coin_budget < target_slice * 0.5:
                logs.append(f"{sym}: Bullish signal, but coin notional ${pos_notional:.2f} near max ${config.max_coin_notional:.2f}. Holding.")
            elif available_total_budget < target_slice * 0.5:
                logs.append(f"{sym}: Bullish signal, but portfolio gross ${current_total_gross:.2f} near max ${config.max_total_notional:.2f}. Holding.")
            else:
                # Size slice to notional (~$750 - $1,000)
                slice_notional = min(target_slice, available_coin_budget, available_total_budget)
                raw_qty = slice_notional / price
                buy_qty = quantize_qty(raw_qty, spec.qty_increment)

                if buy_qty >= spec.min_qty:
                    actual_notional = float(buy_qty) * price
                    orders.append(OrderIntent(
                        symbol=sym,
                        side="buy",
                        qty=str(buy_qty),
                        notional=actual_notional,
                        reason="trend_accumulate",
                    ))
                    current_total_gross += actual_notional
                    logs.append(f"{sym}: Clear bullish signal (EMA{config.fast_period}={fast_ema:.2f}, EMA{config.slow_period}={slow_ema:.2f}). Buying slice of {buy_qty} (~${actual_notional:.2f}).")
                else:
                    logs.append(f"{sym}: Calculated slice qty {buy_qty} below min_qty {spec.min_qty}. Skipping.")

        elif signal == "WEAK_BULLISH":
            # Positive trend but not clear enough to initiate a new slice
            logs.append(f"{sym}: Weak bullish signal (EMA{config.fast_period}={fast_ema:.2f} > EMA{config.slow_period}={slow_ema:.2f} but below clear threshold). Holding existing {pos_qty}.")

        elif signal == "NEUTRAL":
            logs.append(f"{sym}: Neutral signal. Holding existing {pos_qty}.")

        elif signal == "INSUFFICIENT_DATA":
            logs.append(f"{sym}: Insufficient price history ({len(history)} candles). Holding.")

    return orders, daily_halt, logs
