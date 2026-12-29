#!/usr/bin/env python3
"""
bot.py: Live crypto spot paper-trading bot for predicted-crypto-week-02.
Conservative strategy on predicted.gg scored by annualized MPPM(gamma=10).
Spot only, long-or-flat, tiny positions, steady small gains, no leverage, no perps, no shorts.
"""

import json
import logging
import os
import signal
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from strategy import (
    DEFAULT_INSTRUMENTS,
    DEADLINE_UTC,
    InstrumentSpec,
    OrderIntent,
    PositionState,
    StrategyConfig,
    generate_orders,
    quantize_qty,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("LanternTideSteady")

PREDICTED_API_BASE = os.environ.get("PREDICTED_API_BASE", "https://api.predicted.gg").rstrip("/")
KRAKEN_TICKER_URL = "https://api.kraken.com/0/public/Ticker?pair=XBTUSD,ETHUSD,SOLUSD"
KRAKEN_OHLC_BASE = "https://api.kraken.com/0/public/OHLC"
USER_AGENT = "LanternTideSteady/1.0"

SYMBOL_MAP = {
    "BTC-USD": "XXBTZUSD",
    "ETH-USD": "XETHZUSD",
    "SOL-USD": "SOLUSD",
}
REVERSE_SYMBOL_MAP = {v: k for k, v in SYMBOL_MAP.items()}


class PredictedClient:
    """Client for predicted.gg API with automatic backoff and retry."""

    def __init__(self, api_key: str, api_base: str = PREDICTED_API_BASE):
        self.api_key = api_key
        self.api_base = api_base
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Connection": "close",
        }

    def request(
        self,
        method: str,
        endpoint: str,
        body: Optional[Dict[str, Any]] = None,
        max_retries: int = 5,
        backoff_base: float = 1.0,
    ) -> Tuple[Optional[int], Optional[Any]]:
        url = f"{self.api_base}{endpoint}"
        data = json.dumps(body).encode("utf-8") if body is not None else None

        for attempt in range(max_retries):
            try:
                req = urllib.request.Request(url, data=data, headers=self.headers, method=method)
                with urllib.request.urlopen(req, timeout=15) as resp:
                    resp_body = resp.read().decode("utf-8")
                    if resp_body:
                        try:
                            return resp.status, json.loads(resp_body)
                        except json.JSONDecodeError:
                            return resp.status, resp_body
                    return resp.status, None
            except urllib.error.HTTPError as e:
                resp_text = e.read().decode("utf-8", errors="replace")
                parsed = None
                try:
                    parsed = json.loads(resp_text)
                except Exception:
                    parsed = resp_text

                # 422 order_refused or 400 invalid_request are logical failures: do not retry indefinitely
                if e.code in (400, 409, 422):
                    logger.warning(f"predicted.gg {method} {endpoint} returned HTTP {e.code}: {resp_text}")
                    return e.code, parsed

                if e.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                    sleep_sec = backoff_base * (2 ** attempt)
                    logger.warning(f"Transient HTTP {e.code} on {endpoint}, retrying in {sleep_sec:.1f}s (attempt {attempt + 1}/{max_retries})...")
                    time.sleep(sleep_sec)
                    continue

                return e.code, parsed
            except Exception as e:
                if attempt < max_retries - 1:
                    sleep_sec = backoff_base * (2 ** attempt)
                    logger.warning(f"Network error on {endpoint} ({e}), retrying in {sleep_sec:.1f}s (attempt {attempt + 1}/{max_retries})...")
                    time.sleep(sleep_sec)
                    continue
                logger.error(f"Failed {method} {endpoint} after {max_retries} attempts: {e}")
                return None, str(e)

        return None, "Max retries exceeded"

    def get_account(self) -> Optional[Dict[str, Any]]:
        status, data = self.request("GET", "/v1/account")
        if status == 200 and isinstance(data, dict):
            return data
        return None

    def get_positions(self) -> List[Dict[str, Any]]:
        status, data = self.request("GET", "/v1/positions")
        if status == 200 and isinstance(data, dict):
            return data.get("items", [])
        return []

    def get_fills_count(self) -> int:
        status, data = self.request("GET", "/v1/fills?asset_class=crypto&limit=500")
        if status == 200 and isinstance(data, dict):
            return len(data.get("items", []))
        return 0

    def get_instrument_specs(self) -> Dict[str, InstrumentSpec]:
        specs: Dict[str, InstrumentSpec] = dict(DEFAULT_INSTRUMENTS)
        for sym in ["BTC-USD", "ETH-USD", "SOL-USD"]:
            status, data = self.request("GET", f"/v1/instruments/{sym}")
            if status == 200 and isinstance(data, dict):
                try:
                    specs[sym] = InstrumentSpec(
                        symbol=sym,
                        min_qty=Decimal(str(data.get("min_qty", specs[sym].min_qty))),
                        qty_increment=Decimal(str(data.get("qty_increment", specs[sym].qty_increment))),
                        price_increment=Decimal(str(data.get("price_increment", specs[sym].price_increment))),
                    )
                except Exception as e:
                    logger.warning(f"Error parsing instrument spec for {sym}: {e}")
        return specs

    def place_order(self, order: Dict[str, Any]) -> Tuple[Optional[int], Optional[Any]]:
        return self.request("POST", "/v1/orders", body=order)


def fetch_kraken_ticker() -> Dict[str, float]:
    """Poll Kraken public ticker for XBTUSD, ETHUSD, SOLUSD."""
    req = urllib.request.Request(KRAKEN_TICKER_URL, headers={"User-Agent": USER_AGENT})
    prices: Dict[str, float] = {}
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            result = data.get("result", {})
            for kpair, sym in REVERSE_SYMBOL_MAP.items():
                if kpair in result:
                    trade_info = result[kpair].get("c", [])
                    if trade_info:
                        prices[sym] = float(trade_info[0])
    except Exception as e:
        logger.warning(f"Failed to fetch Kraken ticker: {e}")
    return prices


def warm_up_kraken_ohlc(symbol: str, kraken_pair: str) -> List[float]:
    """Seed initial 1-minute close prices from Kraken public OHLC."""
    url = f"{KRAKEN_OHLC_BASE}?pair={kraken_pair}&interval=1"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    closes: List[float] = []
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            result = data.get("result", {})
            for k, candles in result.items():
                if k != "last" and isinstance(candles, list):
                    # Each candle is [time, open, high, low, close, vwap, vol, count]
                    for c in candles[-60:]:
                        try:
                            closes.append(float(c[4]))
                        except (ValueError, IndexError):
                            pass
                    break
    except Exception as e:
        logger.warning(f"Could not warm up OHLC for {symbol}: {e}")
    return closes


class StateManager:
    """Persistent state file manager outside repository."""

    def __init__(self, state_path: Path):
        self.state_path = state_path
        self.data: Dict[str, Any] = {
            "order_counter": 1,
            "day_start_utc": "",
            "day_start_equity": 0.0,
            "daily_halt": False,
            "price_history": {
                "BTC-USD": [],
                "ETH-USD": [],
                "SOL-USD": [],
            },
            "fills_count": 0,
        }
        self.load()

    def load(self) -> None:
        if self.state_path.is_file():
            try:
                with open(self.state_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                    self.data.update(loaded)
                    logger.info(f"Loaded persistent state from {self.state_path} (counter={self.data.get('order_counter', 1)})")
            except Exception as e:
                logger.warning(f"Failed to read state from {self.state_path}: {e}")

    def save(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.state_path.with_suffix(".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2)
            tmp_path.replace(self.state_path)
        except Exception as e:
            logger.warning(f"Failed to save state to {self.state_path}: {e}")

    def next_order_counter(self) -> int:
        n = int(self.data.get("order_counter", 1))
        self.data["order_counter"] = n + 1
        self.save()
        return n


def run_bot() -> None:
    api_key = os.environ.get("CT_API_KEY", "").strip()
    dry_run = os.environ.get("DRY_RUN", "0").strip() == "1"

    if not api_key and not dry_run:
        logger.error("CT_API_KEY is not set. Exiting.")
        sys.exit(1)

    commit8 = os.environ.get("RACE_COMMIT8", "pending0").strip() or "pending0"
    state_file_str = os.environ.get("BOT_STATE", "~/.lantern-tide-state.json")
    state_path = Path(os.path.expanduser(state_file_str)).resolve()

    state_mgr = StateManager(state_path)
    client = PredictedClient(api_key=api_key)

    # Graceful shutdown handler
    def shutdown_handler(signum, frame):
        logger.info("Received termination signal. Saving state and exiting cleanly.")
        state_mgr.save()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)

    logger.info(f"Lantern Tide Steady booting. DRY_RUN={dry_run}, commit8={commit8}, state={state_path}")

    # Fetch instrument specs dynamically from predicted.gg
    instrument_specs = DEFAULT_INSTRUMENTS
    if not dry_run or api_key:
        try:
            instrument_specs = client.get_instrument_specs()
        except Exception as e:
            logger.warning(f"Using default instrument specs due to error: {e}")

    # Warm up price history if empty
    for sym, kpair in [("BTC-USD", "XBTUSD"), ("ETH-USD", "ETHUSD"), ("SOL-USD", "SOLUSD")]:
        history = state_mgr.data.get("price_history", {}).get(sym, [])
        if len(history) < 20:
            ohlc_closes = warm_up_kraken_ohlc(sym, kpair)
            if ohlc_closes:
                state_mgr.data.setdefault("price_history", {})[sym] = ohlc_closes
                logger.info(f"Seeded {len(ohlc_closes)} 1-minute candles for {sym} from Kraken OHLC")

    state_mgr.save()
    config = StrategyConfig()
    cycle = 0

    while True:
        cycle_start = time.time()
        cycle += 1
        utc_now = datetime.now(timezone.utc)
        today_str = utc_now.strftime("%Y-%m-%d")

        # 1. Day rollover check
        if state_mgr.data.get("day_start_utc") != today_str:
            state_mgr.data["day_start_utc"] = today_str
            state_mgr.data["daily_halt"] = False
            # Will be set below once account is fetched
            state_mgr.data["day_start_equity"] = 0.0
            state_mgr.save()

        # 2. Reconcile account and positions from predicted.gg
        account_data = None
        current_equity = 100000.0
        positions_raw: List[Dict[str, Any]] = []
        fills_count = state_mgr.data.get("fills_count", 0)

        if not dry_run or api_key:
            account_data = client.get_account()
            if account_data and "equity" in account_data:
                try:
                    current_equity = float(account_data["equity"])
                except Exception:
                    pass

            positions_raw = client.get_positions()
            try:
                fills_count = client.get_fills_count()
                state_mgr.data["fills_count"] = fills_count
            except Exception:
                pass

        if state_mgr.data.get("day_start_equity", 0.0) <= 0:
            state_mgr.data["day_start_equity"] = current_equity
            state_mgr.save()

        day_start_equity = float(state_mgr.data.get("day_start_equity", current_equity))
        daily_halt = bool(state_mgr.data.get("daily_halt", False))

        # Parse positions
        positions: Dict[str, PositionState] = {}
        for item in positions_raw:
            sym = item.get("symbol")
            if sym in ["BTC-USD", "ETH-USD", "SOL-USD"]:
                try:
                    p_qty = Decimal(str(item.get("qty", "0")))
                    p_avg_cost = Decimal(str(item.get("avg_cost", "0")))
                    p_cost_basis = Decimal(str(item.get("cost_basis", "0")))
                    p_mkt_val = Decimal(str(item.get("market_value", "0")))
                    positions[sym] = PositionState(
                        symbol=sym,
                        qty=p_qty,
                        avg_cost=p_avg_cost,
                        cost_basis=p_cost_basis,
                        market_value=p_mkt_val,
                    )
                except Exception as e:
                    logger.warning(f"Error parsing position item {item}: {e}")

        # Ensure all 3 symbols exist in positions map
        for sym in ["BTC-USD", "ETH-USD", "SOL-USD"]:
            if sym not in positions:
                positions[sym] = PositionState(symbol=sym)

        # 3. Poll Kraken public ticker for live prices
        live_prices = fetch_kraken_ticker()
        for sym, price in live_prices.items():
            hist = state_mgr.data.setdefault("price_history", {}).setdefault(sym, [])
            hist.append(price)
            # Keep last 200 candles
            if len(hist) > 200:
                state_mgr.data["price_history"][sym] = hist[-200:]

        state_mgr.save()

        # 4. Generate strategy orders
        orders_to_place, updated_daily_halt, log_messages = generate_orders(
            prices=live_prices,
            price_history=state_mgr.data.get("price_history", {}),
            positions=positions,
            account_equity=current_equity,
            day_start_equity=day_start_equity,
            current_time=utc_now,
            daily_halt=daily_halt,
            config=config,
            instruments=instrument_specs,
        )

        if updated_daily_halt != daily_halt:
            state_mgr.data["daily_halt"] = updated_daily_halt
            state_mgr.save()

        for log_line in log_messages:
            logger.info(log_line)

        # 5. Execute orders
        orders_placed_this_cycle = 0
        for intent in orders_to_place:
            order_n = state_mgr.next_order_counter()
            client_order_id = f"mf1.{commit8}.{order_n}"

            order_payload = {
                "client_order_id": client_order_id,
                "symbol": intent.symbol,
                "asset_class": "crypto",
                "side": intent.side,
                "type": "market",
                "time_in_force": "gtc",
                "qty": intent.qty,
            }

            if dry_run:
                logger.info(f"[DRY_RUN] Would place order: {json.dumps(order_payload)}")
                orders_placed_this_cycle += 1
            else:
                status, resp = client.place_order(order_payload)
                if status == 202:
                    logger.info(f"Order accepted ({client_order_id}): {intent.side} {intent.qty} {intent.symbol} (~${intent.notional:.2f})")
                    orders_placed_this_cycle += 1
                else:
                    logger.warning(f"Order {client_order_id} not accepted (HTTP {status}): {resp}")

        # 6. Cycle Status Line: Log exactly one line per cycle with equity/positions/fills count
        pos_str = ", ".join(f"{sym}: {float(pos.qty):.4f}" for sym, pos in positions.items())
        logger.info(
            f"[Cycle {cycle}] Equity: ${current_equity:,.2f} | Positions: [{pos_str}] | Fills: {fills_count} | Orders: {orders_placed_this_cycle}"
        )

        # 7. Sleep until next 60s window
        elapsed = time.time() - cycle_start
        sleep_duration = max(1.0, 60.0 - elapsed)
        time.sleep(sleep_duration)


if __name__ == "__main__":
    run_bot()
