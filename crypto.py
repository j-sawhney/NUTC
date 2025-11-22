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
    """Conservative market making optimized for 0.4% trading fees."""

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
        
        # CRYPTO PARAMETERS - Conservative for 0.4% fees
        self.max_position = 25  # Moderate position size
        self.order_size = 2.5  # Medium orders
        self.spread_capture = 0.40  # Need wide spread to cover fees
        self.min_spread_pct = 0.012  # Minimum 1.2% spread (3x fees for round trip)
        
        # Less frequent updates to avoid overtrading
        self.update_counter = {t: 0 for t in self.tickers}
        self.update_frequency = 4
        
        # Trade tracking
        self.trade_prices = {t: [] for t in self.tickers}
        self.last_mid = {t: None for t in self.tickers}
        self.recent_trades = {t: [] for t in self.tickers}
        
        # Performance tracking
        self.total_trades = 0
        self.profitable_trades = 0
        self.total_fees_paid = 0.0
        
        # Inventory management
        self.avg_entry_price = {t: None for t in self.tickers}
        
        print("Strategy initialized: Crypto Market Maker (0.4% fees)")

    def _calculate_mid(self, ticker):
        """Calculate mid price from best bid/ask."""
        if self.best_bids[ticker] is not None and self.best_asks[ticker] is not None:
            return (self.best_bids[ticker] + self.best_asks[ticker]) / 2.0
        return None

    def _calculate_pnl(self):
        """Calculate total PnL including fee estimates."""
        total_value = self.capital
        for t in self.tickers:
            mid = self._calculate_mid(t)
            if mid:
                total_value += self.positions[t] * mid
        return total_value - 100000

    def _get_momentum(self, ticker):
        """Calculate price momentum."""
        if len(self.trade_prices[ticker]) < 8:
            return 0.0
        
        recent = self.trade_prices[ticker][-4:]
        older = self.trade_prices[ticker][-8:-4]
        
        if not older:
            return 0.0
        
        recent_avg = sum(recent) / len(recent)
        older_avg = sum(older) / len(older)
        
        return (recent_avg - older_avg) / older_avg if older_avg > 0 else 0.0

    def _calculate_inventory_skew(self, ticker):
        """Adjust prices based on inventory."""
        pos = self.positions[ticker]
        if self.max_position == 0:
            return 0.0
        
        # Stronger skew for crypto to avoid holding bags
        skew = pos / self.max_position
        return skew * 1.5  # Amplify the skew

    def _is_spread_profitable(self, ticker, spread, mid):
        """Check if spread is wide enough to be profitable after fees."""
        if mid <= 0:
            return False
        
        spread_pct = spread / mid
        
        # Need at least 1.2% spread to cover round-trip fees (0.4% * 2) + profit
        return spread_pct >= self.min_spread_pct

    def _cancel_existing_orders(self, ticker):
        """Cancel all active orders for a ticker."""
        for order_id in self.active_orders[ticker]:
            cancel_order(ticker, order_id)
        self.active_orders[ticker] = []

    def _place_orders(self, ticker):
        """Place conservative market making orders."""
        bid = self.best_bids[ticker]
        ask = self.best_asks[ticker]
        
        if bid is None or ask is None:
            return
        
        mid = self._calculate_mid(ticker)
        spread = ask - bid
        
        if spread <= 0 or mid <= 0:
            return
        
        # Don't trade if spread too tight for profit after fees
        if not self._is_spread_profitable(ticker, spread, mid):
            return
        
        # Track mid for momentum
        if self.last_mid[ticker]:
            self.trade_prices[ticker].append(mid)
            if len(self.trade_prices[ticker]) > 30:
                self.trade_prices[ticker].pop(0)
        self.last_mid[ticker] = mid
        
        # Get signals
        momentum = self._get_momentum(ticker)
        inventory_skew = self._calculate_inventory_skew(ticker)
        
        # Calculate base prices - need wider capture for fees
        base_offset = spread * self.spread_capture
        
        # Momentum adjustment (smaller for crypto)
        momentum_adjustment = momentum * spread * 0.2
        
        # Inventory adjustment (stronger for crypto)
        inventory_adjustment = inventory_skew * spread * 0.3
        
        buy_price = bid + base_offset + momentum_adjustment - inventory_adjustment
        sell_price = ask - base_offset + momentum_adjustment - inventory_adjustment
        
        # Ensure minimum profit margin (must beat fees)
        min_margin = mid * 0.01  # 1% minimum margin
        buy_price = min(buy_price, mid - min_margin)
        sell_price = max(sell_price, mid + min_margin)
        
        # Ensure still in spread
        buy_price = max(bid + spread * 0.1, min(buy_price, mid - spread * 0.1))
        sell_price = min(ask - spread * 0.1, max(sell_price, mid + spread * 0.1))
        
        # Check that we have enough edge after fees
        edge_buy = mid - buy_price
        edge_sell = sell_price - mid
        fee_cost = mid * 0.004  # 0.4% fee
        
        if edge_buy < fee_cost * 1.5 or edge_sell < fee_cost * 1.5:
            return  # Not enough edge
        
        # Dynamic sizing
        pos = self.positions[ticker]
        spread_pct = spread / mid
        
        # Size up on wide spreads
        size_multiplier = 1.0 + min(spread_pct * 8, 0.8)
        
        # Size down on large positions
        position_factor = max(0.4, 1 - abs(pos) / self.max_position)
        
        current_size = self.order_size * size_multiplier * position_factor
        current_size = max(1.0, min(current_size, 6.0))
        
        # Place buy order
        if pos < self.max_position * 0.7 and self.capital > buy_price * current_size * 1.01:
            order_id = place_limit_order(Side.BUY, ticker, current_size, buy_price, ioc=False)
            self.active_orders[ticker].append(order_id)
        
        # Place sell order
        if pos > -self.max_position * 0.7:
            order_id = place_limit_order(Side.SELL, ticker, current_size, sell_price, ioc=False)
            self.active_orders[ticker].append(order_id)

    def on_trade_update(self, ticker: Ticker, side: Side, quantity: float, price: float) -> None:
        """Track market trades - minimal intervention for crypto."""
        self.recent_trades[ticker].append((side, price, quantity))
        if len(self.recent_trades[ticker]) > 15:
            self.recent_trades[ticker].pop(0)
        
        # Only trade on VERY large moves (fees make small trades unprofitable)
        if quantity > 25:  # Much higher threshold
            pos = self.positions[ticker]
            mid = self._calculate_mid(ticker)
            
            if mid is None:
                return
            
            # Only if we have strong conviction and room
            if side == Side.BUY and pos < self.max_position * 0.5:
                quick_size = min(1.5, self.max_position - pos)
                if quick_size > 0:
                    place_market_order(Side.BUY, ticker, quick_size)
            
            elif side == Side.SELL and pos > -self.max_position * 0.5:
                quick_size = min(1.5, pos + self.max_position)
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

    def on_account_update(self, ticker: Ticker, side: Side, price: float, quantity: float, capital_remaining: float) -> None:
        """Update position and capital after fill."""
        # Calculate fees on this trade
        trade_value = price * quantity
        fees = trade_value * 0.004
        self.total_fees_paid += fees
        
        # Update position and track entry price
        if side == Side.BUY:
            old_pos = self.positions[ticker]
            self.positions[ticker] += quantity
            
            # Update average entry price
            if old_pos <= 0:
                self.avg_entry_price[ticker] = price
            elif old_pos > 0:
                total_value = old_pos * self.avg_entry_price[ticker] + quantity * price
                self.avg_entry_price[ticker] = total_value / self.positions[ticker]
        else:
            self.positions[ticker] -= quantity
            
            # Check if this close was profitable
            if self.avg_entry_price[ticker] and self.positions[ticker] >= 0:
                profit = (price - self.avg_entry_price[ticker]) * quantity
                if profit > fees * 2:  # Profitable after fees
                    self.profitable_trades += 1
        
        self.capital = capital_remaining
        self.total_trades += 1
        
        # Calculate PnL
        pnl = self._calculate_pnl()
        
        # Calculate edge after fees
        mid = self._calculate_mid(ticker)
        if mid:
            gross_edge = (mid - price) if side == Side.BUY else (price - mid)
            net_edge = gross_edge - fees
            edge_pct = net_edge / mid * 100 if mid > 0 else 0
            
            print(f"FILL: {side.name} {ticker.name} {quantity:.1f}@{price:.2f} NetEdge:{edge_pct:.2f}% Fee:{fees:.2f} | Pos={self.positions[ticker]:.1f} | PnL={pnl:.2f}")
        
        # Inventory management - more aggressive for crypto
        if abs(self.positions[ticker]) > self.max_position * 0.75:
            print(f"INVENTORY: {ticker.name} position {self.positions[ticker]:.1f} high, managing...")
            
            # Reduce position at market if necessary
            if self.positions[ticker] > 0 and self.positions[ticker] > self.max_position * 0.85:
                reduce = self.positions[ticker] * 0.4
                place_market_order(Side.SELL, ticker, reduce)
            elif self.positions[ticker] < 0 and abs(self.positions[ticker]) > self.max_position * 0.85:
                reduce = abs(self.positions[ticker]) * 0.4
                place_market_order(Side.BUY, ticker, reduce)
        
        # Status update
        if self.total_trades % 15 == 0:
            win_rate = self.profitable_trades / max(1, self.total_trades // 2) * 100
            print(f"STATUS: Trades={self.total_trades} WinRate={win_rate:.1f}% Fees={self.total_fees_paid:.2f} PnL={pnl:.2f}")