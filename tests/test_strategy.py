#!/usr/bin/env python3
"""
tests/test_strategy.py: Unit tests for strategy.py.
Runnable offline with plain asserts: python3 tests/test_strategy.py
"""

import sys
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

# Ensure repo root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from strategy import (
    DEFAULT_INSTRUMENTS,
    DEADLINE_UTC,
    InstrumentSpec,
    OrderIntent,
    PositionState,
    StrategyConfig,
    compute_ema,
    evaluate_signal,
    generate_orders,
    quantize_qty,
)


def test_quantize_qty():
    # BTC increment: 0.00000001
    q1 = quantize_qty(0.0172987899, "0.00000001")
    assert q1 == Decimal("0.01729878"), f"Expected 0.01729878, got {q1}"

    # ETH increment: 0.00000001
    q2 = quantize_qty("0.53767181234", Decimal("0.00000001"))
    assert q2 == Decimal("0.53767181"), f"Expected 0.53767181, got {q2}"

    # SOL increment: 0.00000001
    q3 = quantize_qty(14.133688069, "0.00000001")
    assert q3 == Decimal("14.13368806"), f"Expected 14.13368806, got {q3}"


def test_compute_ema():
    assert compute_ema([], 12) is None
    assert compute_ema([100.0], 12) == 100.0

    # Constant prices should have EMA equal to price
    const_prices = [50.0] * 50
    ema12 = compute_ema(const_prices, 12)
    ema48 = compute_ema(const_prices, 48)
    assert abs(ema12 - 50.0) < 1e-9, f"Expected 50.0, got {ema12}"
    assert abs(ema48 - 50.0) < 1e-9, f"Expected 50.0, got {ema48}"

    # Monotonic uptrend
    uptrend = [100.0 + i * 1.0 for i in range(60)]
    fast_up = compute_ema(uptrend, 12)
    slow_up = compute_ema(uptrend, 48)
    assert fast_up > slow_up, f"In uptrend, fast {fast_up} must exceed slow {slow_up}"

    # Monotonic downtrend
    downtrend = [200.0 - i * 1.0 for i in range(60)]
    fast_down = compute_ema(downtrend, 12)
    slow_down = compute_ema(downtrend, 48)
    assert fast_down < slow_down, f"In downtrend, fast {fast_down} must be below slow {slow_down}"


def test_evaluate_signal():
    # Insufficient data
    sig, _, _ = evaluate_signal([100.0] * 10, fast_period=12, slow_period=48)
    assert sig == "INSUFFICIENT_DATA"

    # Clear bullish: strong ramp
    uptrend = [100.0 + i * 2.0 for i in range(60)]
    sig_up, fast, slow = evaluate_signal(uptrend, fast_period=12, slow_period=48, clear_threshold=0.0005)
    assert sig_up == "CLEAR_BULLISH", f"Expected CLEAR_BULLISH, got {sig_up}"
    assert fast > slow

    # Downtrend: bearish
    downtrend = [200.0 - i * 2.0 for i in range(60)]
    sig_down, fast_d, slow_d = evaluate_signal(downtrend, fast_period=12, slow_period=48)
    assert sig_down == "BEARISH", f"Expected BEARISH, got {sig_down}"
    assert fast_d < slow_d


def test_buy_slice_sizing_and_caps():
    config = StrategyConfig(
        max_coin_notional=6000.0,
        max_total_notional=15000.0,
        slice_notional=850.0,
    )
    # Uptrend for BTC
    history = {"BTC-USD": [40000.0 + i * 200.0 for i in range(60)]}
    prices = {"BTC-USD": 52000.0}
    positions = {"BTC-USD": PositionState(symbol="BTC-USD", qty=Decimal("0"))}
    now = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)

    orders, halt, logs = generate_orders(
        prices=prices,
        price_history=history,
        positions=positions,
        account_equity=100000.0,
        day_start_equity=100000.0,
        current_time=now,
        config=config,
    )

    assert len(orders) == 1
    ord0 = orders[0]
    assert ord0.symbol == "BTC-USD"
    assert ord0.side == "buy"
    assert 800.0 <= ord0.notional <= 900.0, f"Expected slice ~$850, got {ord0.notional}"
    assert ord0.reason == "trend_accumulate"

    # Now test cap: if BTC is already at $5,900, can we add a full $850 slice?
    # No, only up to max_coin_notional ($6000), or hold if remaining budget is small
    btc_qty = quantize_qty(Decimal("5900.0") / Decimal("52000.0"), "0.00000001")
    positions_near_cap = {
        "BTC-USD": PositionState(symbol="BTC-USD", qty=btc_qty, avg_cost=Decimal("52000.0"))
    }
    orders_cap, _, _ = generate_orders(
        prices=prices,
        price_history=history,
        positions=positions_near_cap,
        account_equity=100000.0,
        day_start_equity=100000.0,
        current_time=now,
        config=config,
    )
    # Remaining budget ($100) is < slice_notional * 0.5 ($425), so should hold
    assert len(orders_cap) == 0, f"Expected 0 orders when near cap, got {orders_cap}"


def test_never_short_when_bearish():
    # Downtrend: signal is BEARISH
    downtrend = [50000.0 - i * 300.0 for i in range(60)]
    history = {"BTC-USD": downtrend}
    prices = {"BTC-USD": 32000.0}
    now = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)

    # 1. When position is 0, must NOT short
    positions_flat = {"BTC-USD": PositionState(symbol="BTC-USD", qty=Decimal("0"))}
    orders_flat, _, _ = generate_orders(
        prices=prices,
        price_history=history,
        positions=positions_flat,
        account_equity=100000.0,
        day_start_equity=100000.0,
        current_time=now,
    )
    assert len(orders_flat) == 0, f"Expected no orders when flat and bearish, got {orders_flat}"

    # 2. When long position exists, must sell to flatten, but never more than held qty
    held = Decimal("0.05")
    # Entry at 32,100, current price 32,000 (loss ~0.31%, well below 1.5% hard stop)
    positions_long = {"BTC-USD": PositionState(symbol="BTC-USD", qty=held, avg_cost=Decimal("32100.0"))}
    orders_exit, _, _ = generate_orders(
        prices=prices,
        price_history=history,
        positions=positions_long,
        account_equity=100000.0,
        day_start_equity=100000.0,
        current_time=now,
    )
    assert len(orders_exit) == 1
    assert orders_exit[0].side == "sell"
    assert Decimal(orders_exit[0].qty) == held
    assert orders_exit[0].reason == "signal_exit"


def test_hard_stop_loss():
    # Buy entry at 50,000. Current price 49,000 -> loss is (50000 - 49000)/50000 = 2.0% > 1.5% hard stop
    held = Decimal("0.05")
    prices = {"BTC-USD": 49000.0}
    history = {"BTC-USD": [50000.0] * 60}
    positions = {"BTC-USD": PositionState(symbol="BTC-USD", qty=held, avg_cost=Decimal("50000.0"))}
    now = datetime(2026, 12, 29, 12, 0, 0, tzinfo=timezone.utc)

    orders, _, logs = generate_orders(
        prices=prices,
        price_history=history,
        positions=positions,
        account_equity=100000.0,
        day_start_equity=100000.0,
        current_time=now,
    )
    assert len(orders) == 1
    assert orders[0].side == "sell"
    assert orders[0].reason == "hard_stop_loss"
    assert Decimal(orders[0].qty) == held

    # Sub-threshold drop (e.g. 1.0% drop from 50,000 to 49,500) must NOT trigger hard stop
    prices_small_drop = {"BTC-USD": 49500.0}
    orders_small_drop, _, _ = generate_orders(
        prices=prices_small_drop,
        price_history=history,
        positions=positions,
        account_equity=100000.0,
        day_start_equity=100000.0,
        current_time=now,
    )
    assert not any(o.reason == "hard_stop_loss" for o in orders_small_drop)


def test_daily_loss_cap():
    # Account equity starts day at 100,000. Drops to 99,500 -> 0.5% drop > 0.4% cap
    held_btc = Decimal("0.05")
    held_eth = Decimal("1.0")
    positions = {
        "BTC-USD": PositionState(symbol="BTC-USD", qty=held_btc, avg_cost=Decimal("50000.0")),
        "ETH-USD": PositionState(symbol="ETH-USD", qty=held_eth, avg_cost=Decimal("1600.0")),
    }
    prices = {"BTC-USD": 49500.0, "ETH-USD": 1580.0}
    history = {"BTC-USD": [50000.0] * 60, "ETH-USD": [1600.0] * 60}
    now = datetime(2026, 12, 29, 14, 0, 0, tzinfo=timezone.utc)

    orders, halt, logs = generate_orders(
        prices=prices,
        price_history=history,
        positions=positions,
        account_equity=99500.0,
        day_start_equity=100000.0,
        current_time=now,
    )
    assert halt is True, "Daily halt must be activated when equity drops > 0.4%"
    assert len(orders) == 2, f"Expected 2 flatten orders, got {len(orders)}"
    for o in orders:
        assert o.side == "sell"
        assert o.reason == "daily_loss_cap_flatten"


def test_deadline_flatten():
    held_sol = Decimal("20.0")
    positions = {"SOL-USD": PositionState(symbol="SOL-USD", qty=held_sol, avg_cost=Decimal("60.0"))}
    prices = {"SOL-USD": 62.0}
    history = {"SOL-USD": [50.0 + i for i in range(60)]}

    # At or after deadline 2027-01-04 21:30 UTC
    at_deadline = datetime(2027, 1, 4, 21, 30, 0, tzinfo=timezone.utc)
    orders, _, logs = generate_orders(
        prices=prices,
        price_history=history,
        positions=positions,
        account_equity=102000.0,
        day_start_equity=102000.0,
        current_time=at_deadline,
    )
    assert len(orders) == 1
    assert orders[0].symbol == "SOL-USD"
    assert orders[0].side == "sell"
    assert orders[0].reason == "deadline_flatten"
    assert Decimal(orders[0].qty) == held_sol


def run_all_tests():
    test_quantize_qty()
    test_compute_ema()
    test_evaluate_signal()
    test_buy_slice_sizing_and_caps()
    test_never_short_when_bearish()
    test_hard_stop_loss()
    test_daily_loss_cap()
    test_deadline_flatten()
    print("All strategy unit tests passed successfully.")


if __name__ == "__main__":
    run_all_tests()
    sys.exit(0)
