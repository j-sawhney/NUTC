"""
v.1 j-sawhney
"""

from enum import Enum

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
    """Simple Market-Making Strategy"""

    def __init__(self) -> None:
        # Manually list tickers instead of iterating over Enum
        self.tickers = [Ticker.ETH, Ticker.BTC, Ticker.LTC]

        # Track best bid/ask for each ticker
        self.best_bids = {t: None for t in self.tickers}
        self.best_asks = {t: None for t in self.tickers}

        # Track active orders
        self.active_orders = {t: {"buy": None, "sell": None} for t in self.tickers}

        # Track positions and capital
        self.positions = {t: 0.0 for t in self.tickers}
        self.capital_remaining = 100000.0


        # ---------------Parameters---------------- #
        self.spread = 1.3
        self.order_size = 20.0
        # ----------------------------------------- #

        print("Initialized simple market maker")

    def on_orderbook_update(self, ticker: Ticker, side: Side, quantity: float, price: float) -> None:
        if side == Side.BUY:
            self.best_bids[ticker] = price
        else:
            self.best_asks[ticker] = price

        best_bid = self.best_bids[ticker]
        best_ask = self.best_asks[ticker]
        if best_bid is None or best_ask is None:
            return

        mid = (best_bid + best_ask) / 2
        buy_price = mid - self.spread / 2
        sell_price = mid + self.spread / 2

        # Cancel old orders
        if self.active_orders[ticker]["buy"] is not None:
            cancel_order(ticker, self.active_orders[ticker]["buy"])
            self.active_orders[ticker]["buy"] = None
        if self.active_orders[ticker]["sell"] is not None:
            cancel_order(ticker, self.active_orders[ticker]["sell"])
            self.active_orders[ticker]["sell"] = None

        # Inventory control
        pos = self.positions[ticker]
        if pos < 100:
            self.active_orders[ticker]["buy"] = place_limit_order(Side.BUY, ticker, self.order_size, buy_price)
        if pos > -100:
            self.active_orders[ticker]["sell"] = place_limit_order(Side.SELL, ticker, self.order_size, sell_price)

        print(f"[{ticker.name}] B:{buy_price:.2f} S:{sell_price:.2f} Pos:{pos}")

    def on_trade_update(self, ticker: Ticker, side: Side, quantity: float, price: float) -> None:
        self.last_trade_price = price

    def on_account_update(self, ticker: Ticker, side: Side, price: float, quantity: float, capital_remaining: float) -> None:
        if side == Side.BUY:
            self.positions[ticker] += quantity
        else:
            self.positions[ticker] -= quantity
        self.capital_remaining = capital_remaining
        print(f"Filled {side.name} {quantity} {ticker.name} at {price}, Capital left: {capital_remaining}")