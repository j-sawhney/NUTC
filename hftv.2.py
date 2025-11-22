"""
v.2 j-sawhney
Trading Strategy
Notes:

For HFT parameters: First trade 1:30 max PnL: 35000 (14000)
fee = 0.000           
base_size = 10.0      
size_scale = 2.0 (5.0)     
max_position = 1000.0 (10000.0) 
min_spread_pct = 0.01  
throttle = 0.005 {0.001 no trades were made}


For CRYP, ended at 2119
"""

from enum import Enum
import time

class Side(Enum):
    BUY = 0
    SELL = 1

class Ticker(Enum):
    ETH = 0
    BTC = 1
    LTC = 2

def place_market_order(side: Side, ticker: Ticker, quantity: float) -> bool:
    """Place a market order - DO NOT MODIFY

    Parameters
    ----------
    side
        Side of order to place (Side.BUY or Side.SELL)
    ticker
        Ticker of order to place (Ticker.ETH, Ticker.BTC, or "LTC")
    quantity
        Volume of order to place
    """
    return True

def place_limit_order(side: Side, ticker: Ticker, quantity: float, price: float, ioc: bool = False) -> int:
    """Place a limit order - DO NOT MODIFY

    Parameters
    ----------
    side
        Side of order to place (Side.BUY or Side.SELL)
    ticker
        Ticker of order to place (Ticker.ETH, Ticker.BTC, or "LTC")
    quantity
        Volume of order to place
    price
        Price of order to place

    Returns
    -------
    order_id
    """
    return 0

def cancel_order(ticker: Ticker, order_id: int) -> bool:
    """Place a limit order - DO NOT MODIFY
    Parameters
    ----------
    ticker
        Ticker of order to place (Ticker.ETH, Ticker.BTC, or "LTC")
    order_id
        order_id returned by place_limit_order
    """
    return True

# --- STRATEGY IMPLEMENTATION BELOW ---

class Strategy:
    """Fee-aware dynamic market maker for Crypto Case"""


    def __init__(self) -> None:
        self.tickers = [Ticker.ETH, Ticker.BTC, Ticker.LTC]
        self.best_bids = {t: None for t in self.tickers}
        self.best_asks = {t: None for t in self.tickers}
        self.active_orders = {t: {"buy": None, "sell": None} for t in self.tickers}
        self.positions = {t: 0.0 for t in self.tickers}
        self.capital_remaining = 100000.0

        # Parameters
        self.fee = 0.0#0.004        
        self.base_size = 10.0       
        self.size_scale = 2.0      
        self.max_position = 1000.0  
        self.min_spread_pct = 0.01 
        self.last_update = {t: 0 for t in self.tickers}
        self.rate = 0.005

    def on_orderbook_update(self, ticker: Ticker, side: Side, quantity: float, price: float) -> None:
        now = time.time()
        if now - self.last_update[ticker] < self.rate:
            return
        self.last_update[ticker] = now

        # Update best bid/ask
        if side == Side.BUY:
            self.best_bids[ticker] = price
        else:
            self.best_asks[ticker] = price

        best_bid = self.best_bids[ticker]
        best_ask = self.best_asks[ticker]
        if best_bid is None or best_ask is None:
            return

        spread = best_ask - best_bid
        mid = (best_ask + best_bid) / 2
        spread_pct = spread / mid

        # Skip if spread too small (after accounting for fees)
        if spread_pct < (2 * self.fee + self.min_spread_pct):
            return

        # Dynamic order sizing
        order_size = self.base_size * (1 + self.size_scale * (spread_pct / 0.01))

        buy_price = mid - spread / 4
        sell_price = mid + spread / 4

        # Cancel old orders
        if self.active_orders[ticker]["buy"] is not None:
            cancel_order(ticker, self.active_orders[ticker]["buy"])
        if self.active_orders[ticker]["sell"] is not None:
            cancel_order(ticker, self.active_orders[ticker]["sell"])

        # Position-based control
        pos = self.positions[ticker]
        if pos < self.max_position:
            self.active_orders[ticker]["buy"] = place_limit_order(Side.BUY, ticker, order_size, buy_price)
        if pos > -self.max_position:
            self.active_orders[ticker]["sell"] = place_limit_order(Side.SELL, ticker, order_size, sell_price)

        # Auto-flatten large positions
        if pos > self.max_position * 1.5:
            place_market_order(Side.SELL, ticker, order_size)
        elif pos < -self.max_position * 1.5:
            place_market_order(Side.BUY, ticker, order_size)

    def on_trade_update(self, ticker: Ticker, side: Side, quantity: float, price: float) -> None:
        pass  # Could be used for momentum detection

    def on_account_update(self, ticker: Ticker, side: Side, price: float, quantity: float, capital_remaining: float) -> None:
        if side == Side.BUY:
            self.positions[ticker] += quantity
        else:
            self.positions[ticker] -= quantity
        self.capital_remaining = capital_remaining