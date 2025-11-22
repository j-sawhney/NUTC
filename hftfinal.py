from enum import Enum

class Side(Enum):
    BUY = 0
    SELL = 1

class Ticker(Enum):
    ETH = 0
    BTC = 1
    LTC = 2

def place_market_order(side: Side, ticker: Ticker, quantity: float) -> bool:
    """Place a market order - DO NOT MODIFY"""
    return True

def place_limit_order(side: Side, ticker: Ticker, quantity: float, price: float, ioc: bool = False) -> int:
    """Place a limit order - DO NOT MODIFY"""
    return 0

def cancel_order(ticker: Ticker, order_id: int) -> bool:
    """Place a limit order - DO NOT MODIFY"""
    return True

class Strategy:
    """Aggressive profit-focused market making."""

    def __init__(self) -> None:
        """Initialize strategy state."""
        # Market state tracking
        self.tickers = [Ticker.ETH, Ticker.BTC, Ticker.LTC]
        self.best_bids = {t: None for t in self.tickers}
        self.best_asks = {t: None for t in self.tickers}
        
        # Position tracking
        self.positions = {t: 0.0 for t in self.tickers}
        self.capital = 100000.0
        
        # Order management
        self.active_orders = {t: [] for t in self.tickers}
        
        # AGGRESSIVE PARAMETERS for HFT (no fees)
        self.max_position = 50  # Maximum aggression
        self.order_size = 4.0  # Large orders
        self.spread_capture = 0.15  # Very aggressive - 15% of spread
        
        # Quick order refresh
        self.update_counter = {t: 0 for t in self.tickers}
        self.update_frequency = 2  # Update more often
        
        # Trade tracking
        self.recent_trades = {t: [] for t in self.tickers}
        self.trade_prices = {t: [] for t in self.tickers}
        self.last_mid = {t: None for t in self.tickers}
        
        # Performance tracking
        self.total_trades = 0
        self.profitable_trades = 0
        self.fill_count = {t: 0 for t in self.tickers}
        
        # Inventory management
        self.buy_prices = {t: [] for t in self.tickers}
        self.sell_prices = {t: [] for t in self.tickers}
        
        print("Strategy initialized: HFT Aggressive Market Maker")

    def _calculate_mid(self, ticker):
        """Calculate mid price from best bid/ask."""
        if self.best_bids[ticker] is not None and self.best_asks[ticker] is not None:
            return (self.best_bids[ticker] + self.best_asks[ticker]) / 2.0
        return None

    def _calculate_pnl(self):
        """Calculate total PnL."""
        total_value = self.capital
        for t in self.tickers:
            mid = self._calculate_mid(t)
            if mid:
                total_value += self.positions[t] * mid
        return total_value - 100000

    def _get_momentum(self, ticker):
        """Calculate short-term momentum."""
        if len(self.trade_prices[ticker]) < 5:
            return 0.0
        
        recent = self.trade_prices[ticker][-3:]
        older = self.trade_prices[ticker][-6:-3]
        
        if not older:
            return 0.0
        
        recent_avg = sum(recent) / len(recent)
        older_avg = sum(older) / len(older)
        
        return (recent_avg - older_avg) / older_avg if older_avg > 0 else 0.0

    def _calculate_inventory_skew(self, ticker):
        """Adjust prices based on inventory to encourage mean reversion."""
        pos = self.positions[ticker]
        if self.max_position == 0:
            return 0.0
        
        # Skew becomes stronger as position grows
        # Positive position = we own stock, skew to sell
        # Negative position = we're short, skew to buy
        return pos / self.max_position

    def _cancel_existing_orders(self, ticker):
        """Cancel all active orders for a ticker."""
        for order_id in self.active_orders[ticker]:
            cancel_order(ticker, order_id)
        self.active_orders[ticker] = []

    def _place_orders(self, ticker):
        """Place aggressive market making orders."""
        bid = self.best_bids[ticker]
        ask = self.best_asks[ticker]
        
        if bid is None or ask is None:
            return
        
        mid = self._calculate_mid(ticker)
        spread = ask - bid
        
        if spread <= 0 or mid <= 0:
            return
        
        # Track mid for momentum
        if self.last_mid[ticker]:
            price_change = (mid - self.last_mid[ticker]) / self.last_mid[ticker]
            self.trade_prices[ticker].append(mid)
            if len(self.trade_prices[ticker]) > 20:
                self.trade_prices[ticker].pop(0)
        self.last_mid[ticker] = mid
        
        # Get momentum and inventory signals
        momentum = self._get_momentum(ticker)
        inventory_skew = self._calculate_inventory_skew(ticker)
        
        # Calculate base prices - INSIDE the spread
        base_offset = spread * self.spread_capture
        
        # Adjust for momentum (follow the trend slightly)
        momentum_adjustment = momentum * spread * 0.3
        
        # Adjust for inventory (push prices to reduce position)
        inventory_adjustment = inventory_skew * spread * 0.25
        
        buy_price = bid + base_offset + momentum_adjustment - inventory_adjustment
        sell_price = ask - base_offset + momentum_adjustment - inventory_adjustment
        
        # Ensure we're still inside spread and profitable
        buy_price = max(bid + spread * 0.05, min(buy_price, mid - spread * 0.05))
        sell_price = min(ask - spread * 0.05, max(sell_price, mid + spread * 0.05))
        
        # Dynamic sizing based on confidence
        pos = self.positions[ticker]
        spread_pct = spread / mid
        
        # Size up when spread is wide
        size_multiplier = 1.0 + min(spread_pct * 10, 1.0)
        
        # Size down as position grows
        position_factor = max(0.3, 1 - abs(pos) / self.max_position)
        
        current_size = self.order_size * size_multiplier * position_factor
        current_size = max(1.0, min(current_size, 8.0))  # Clamp 1-8
        
        # Place buy order
        if pos < self.max_position and self.capital > buy_price * current_size:
            order_id = place_limit_order(Side.BUY, ticker, current_size, buy_price, ioc=False)
            self.active_orders[ticker].append(order_id)
        
        # Place sell order
        if pos > -self.max_position:
            order_id = place_limit_order(Side.SELL, ticker, current_size, sell_price, ioc=False)
            self.active_orders[ticker].append(order_id)

    def _opportunistic_trade(self, ticker):
        """Look for quick profit opportunities."""
        bid = self.best_bids[ticker]
        ask = self.best_asks[ticker]
        
        if bid is None or ask is None:
            return
        
        mid = self._calculate_mid(ticker)
        spread = ask - bid
        
        # If spread is very wide, take advantage
        spread_pct = spread / mid if mid > 0 else 0
        
        if spread_pct > 0.03:  # 3% spread
            pos = self.positions[ticker]
            quick_size = 2.0
            
            # Buy and immediately sell for profit
            if pos < self.max_position * 0.5 and self.capital > ask * quick_size:
                # Buy at ask, post sell order immediately
                place_market_order(Side.BUY, ticker, quick_size)
                place_limit_order(Side.SELL, ticker, quick_size, ask + spread * 0.3, ioc=False)

    def on_trade_update(self, ticker: Ticker, side: Side, quantity: float, price: float) -> None:
        """React to market trades."""
        self.recent_trades[ticker].append((side, price, quantity))
        if len(self.recent_trades[ticker]) > 10:
            self.recent_trades[ticker].pop(0)
        
        # On very large trades, jump in
        if quantity > 15:
            pos = self.positions[ticker]
            bid = self.best_bids[ticker]
            ask = self.best_asks[ticker]
            
            if bid is None or ask is None:
                return
            
            # Large buy = price likely going up
            if side == Side.BUY and pos < self.max_position * 0.7:
                quick_size = min(2.0, self.max_position - pos)
                if quick_size > 0:
                    place_market_order(Side.BUY, ticker, quick_size)
            
            # Large sell = price likely going down  
            elif side == Side.SELL and pos > -self.max_position * 0.7:
                quick_size = min(2.0, pos + self.max_position)
                if quick_size > 0:
                    place_market_order(Side.SELL, ticker, quick_size)

    def on_orderbook_update(self, ticker: Ticker, side: Side, quantity: float, price: float) -> None:
        """Update market state and place orders."""
        # Update best bid/ask
        if side == Side.BUY:
            self.best_bids[ticker] = price
        else:
            self.best_asks[ticker] = price
        
        # Throttle updates
        self.update_counter[ticker] += 1
        if self.update_counter[ticker] % self.update_frequency != 0:
            return
        
        if self.best_bids[ticker] is None or self.best_asks[ticker] is None:
            return
        
        # Refresh orders
        self._cancel_existing_orders(ticker)
        self._place_orders(ticker)
        
        # Look for opportunities
        if self.update_counter[ticker] % 10 == 0:
            self._opportunistic_trade(ticker)

    def on_account_update(self, ticker: Ticker, side: Side, price: float, quantity: float, capital_remaining: float) -> None:
        """Update position and capital after fill."""
        # Track fill prices
        if side == Side.BUY:
            self.positions[ticker] += quantity
            self.buy_prices[ticker].append(price)
        else:
            self.positions[ticker] -= quantity
            self.sell_prices[ticker].append(price)
            
            # Check if this was a profitable round trip
            if self.buy_prices[ticker]:
                avg_buy = sum(self.buy_prices[ticker]) / len(self.buy_prices[ticker])
                if price > avg_buy:
                    self.profitable_trades += 1
        
        self.capital = capital_remaining
        self.total_trades += 1
        self.fill_count[ticker] += 1
        
        # Calculate PnL
        pnl = self._calculate_pnl()
        
        # Calculate edge on this trade
        mid = self._calculate_mid(ticker)
        if mid:
            edge = (mid - price) if side == Side.BUY else (price - mid)
            edge_pct = edge / mid * 100 if mid > 0 else 0
            
            print(f"FILL: {side.name} {ticker.name} {quantity:.1f}@{price:.2f} Edge:{edge_pct:.2f}% | Pos={self.positions[ticker]:.1f} | PnL={pnl:.2f}")
        
        # Inventory management - if position too large, actively reduce
        if abs(self.positions[ticker]) > self.max_position * 0.8:
            print(f"INVENTORY: {ticker.name} position {self.positions[ticker]:.1f} near limit")
            
            # Aggressively close position
            if self.positions[ticker] > 0:
                # Long - sell at market if very large
                if self.positions[ticker] > self.max_position * 0.9:
                    reduce = self.positions[ticker] * 0.3
                    place_market_order(Side.SELL, ticker, reduce)
            else:
                # Short - buy at market if very large
                if abs(self.positions[ticker]) > self.max_position * 0.9:
                    reduce = abs(self.positions[ticker]) * 0.3
                    place_market_order(Side.BUY, ticker, reduce)
        
        # Status update
        if self.total_trades % 20 == 0:
            win_rate = self.profitable_trades / self.total_trades * 100 if self.total_trades > 0 else 0
            print(f"STATUS: Trades={self.total_trades} WinRate={win_rate:.1f}% PnL={pnl:.2f}")