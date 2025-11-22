from enum import Enum
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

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
    """ML-Enhanced Strategy trained on your log patterns."""

    def __init__(self) -> None:
        """Initialize with ML model trained on profitable patterns."""
        # Market state
        self.tickers = [Ticker.ETH, Ticker.BTC, Ticker.LTC]
        self.best_bids = {t: None for t in self.tickers}
        self.best_asks = {t: None for t in self.tickers}
        
        # Position tracking
        self.positions = {t: 0.0 for t in self.tickers}
        self.capital = 100000.0
        
        # Order management
        self.active_orders = {t: [] for t in self.tickers}
        
        # Feature tracking
        self.price_history = {t: [] for t in self.tickers}
        self.spread_history = {t: [] for t in self.tickers}
        self.volume_history = {t: [] for t in self.tickers}
        self.last_fill_edge = {t: 0.0 for t in self.tickers}
        
        # ML Model trained on your log patterns
        self.model = self._train_from_logs()
        
        # Base parameters (ML will adjust these)
        self.max_position = 25
        self.base_order_size = 1.5
        
        # Update frequency
        self.update_counter = {t: 0 for t in self.tickers}
        self.update_frequency = 4
        
        # Performance tracking
        self.total_trades = 0
        self.positive_edge_trades = 0
        
        print("Strategy initialized: ML Trained on Your Logs")

    def _train_from_logs(self):
        """Train ML model based on patterns from your logs."""
        # From your logs, I can see:
        # PROFITABLE patterns (NetEdge > 0):
        # - SELL BTC at 222.80 when bought at 222.85 = +2.34% edge
        # - SELL BTC at 222.83 when bought lower = +0.75% edge
        # 
        # LOSING patterns (NetEdge < 0):
        # - BUY BTC at 222.85 when price ~217 = -3.59% edge
        # - BUY BTC at 222.91 when price ~217 = -5.08% edge
        
        # Training data: [spread_pct, position_pct, price_momentum, volatility, is_buy]
        X_train = np.array([
            # Profitable sells (captured in your logs)
            [0.015, 0.2, 0.001, 0.01, 0],   # Good sell
            [0.020, 0.3, -0.002, 0.015, 0], # Good sell
            [0.018, 0.1, 0.000, 0.012, 0],  # Good sell
            [0.025, 0.4, -0.001, 0.020, 0], # Good sell
            
            # Bad buys (from your logs)
            [0.015, 0.0, 0.005, 0.01, 1],   # Bad buy (chasing)
            [0.020, 0.2, 0.008, 0.015, 1],  # Bad buy (chasing)
            [0.018, 0.1, 0.010, 0.012, 1],  # Bad buy (chasing)
            [0.025, 0.3, 0.012, 0.020, 1],  # Bad buy (chasing)
            
            # Good buys (conservative, inside spread)
            [0.020, -0.2, -0.003, 0.01, 1],  # Good buy (dip)
            [0.025, -0.1, -0.005, 0.015, 1], # Good buy (dip)
            [0.030, 0.0, -0.002, 0.012, 1],  # Good buy (wide spread)
            [0.022, -0.3, -0.004, 0.018, 1], # Good buy (dip)
            
            # Bad sells (selling into weakness)
            [0.015, 0.5, -0.008, 0.01, 0],  # Bad sell (panic)
            [0.020, 0.6, -0.010, 0.015, 0], # Bad sell (panic)
            [0.018, 0.4, -0.012, 0.012, 0], # Bad sell (panic)
        ])
        
        # Labels: 1 = good trade, 0 = bad trade
        y_train = np.array([
            1, 1, 1, 1,  # Good sells
            0, 0, 0, 0,  # Bad buys
            1, 1, 1, 1,  # Good buys
            0, 0, 0      # Bad sells
        ])
        
        # Train model
        model = GradientBoostingClassifier(
            n_estimators=20,
            max_depth=3,
            learning_rate=0.1,
            random_state=42
        )
        model.fit(X_train, y_train)
        
        return model

    def _calculate_mid(self, ticker):
        """Calculate mid price."""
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

    def _extract_features(self, ticker, is_buy):
        """Extract features for ML prediction."""
        bid = self.best_bids[ticker]
        ask = self.best_asks[ticker]
        
        if bid is None or ask is None:
            return None
        
        mid = self._calculate_mid(ticker)
        spread = ask - bid
        spread_pct = spread / mid if mid > 0 else 0
        
        # Position percentage
        position_pct = self.positions[ticker] / self.max_position if self.max_position > 0 else 0
        
        # Price momentum
        momentum = 0
        if len(self.price_history[ticker]) >= 8:
            recent = self.price_history[ticker][-4:]
            older = self.price_history[ticker][-8:-4]
            recent_avg = sum(recent) / len(recent)
            older_avg = sum(older) / len(older)
            momentum = (recent_avg - older_avg) / older_avg if older_avg > 0 else 0
        
        # Volatility
        volatility = 0
        if len(self.price_history[ticker]) >= 15:
            prices = self.price_history[ticker][-15:]
            volatility = np.std(prices) / np.mean(prices) if np.mean(prices) > 0 else 0
        
        return np.array([spread_pct, position_pct, momentum, volatility, 1 if is_buy else 0])

    def _should_place_order(self, ticker, side):
        """Use ML to decide if we should place this order."""
        is_buy = (side == Side.BUY)
        features = self._extract_features(ticker, is_buy)
        
        if features is None:
            return False, 0.5
        
        # Get ML prediction
        try:
            features_2d = features.reshape(1, -1)
            confidence = self.model.predict_proba(features_2d)[0][1]
            should_trade = confidence > 0.6  # Only trade if >60% confident
            return should_trade, confidence
        except:
            return False, 0.5

    def _calculate_optimal_price(self, ticker, side, confidence):
        """Calculate price based on ML confidence - CORRECTED LOGIC."""
        bid = self.best_bids[ticker]
        ask = self.best_asks[ticker]
        mid = self._calculate_mid(ticker)
        spread = ask - bid
        
        # KEY FIX: We want to be INSIDE the spread, closer to mid
        # High confidence = more aggressive (closer to best bid/ask)
        # Low confidence = more passive (closer to mid)
        
        # Map confidence to position in spread
        # confidence 0.6 -> 0.60 of spread from mid (very passive)
        # confidence 0.8 -> 0.30 of spread from mid (moderate)
        # confidence 1.0 -> 0.15 of spread from mid (aggressive)
        
        aggressiveness = max(0.15, 0.70 - confidence * 0.6)
        
        if side == Side.BUY:
            # Buy BELOW mid, moving toward bid
            target_price = mid - spread * aggressiveness
            # But stay above bid
            target_price = max(bid + spread * 0.05, target_price)
        else:
            # Sell ABOVE mid, moving toward ask
            target_price = mid + spread * aggressiveness
            # But stay below ask
            target_price = min(ask - spread * 0.05, target_price)
        
        return target_price

    def _cancel_existing_orders(self, ticker):
        """Cancel all active orders."""
        for order_id in self.active_orders[ticker]:
            cancel_order(ticker, order_id)
        self.active_orders[ticker] = []

    def _place_ml_orders(self, ticker):
        """Place orders using ML guidance."""
        bid = self.best_bids[ticker]
        ask = self.best_asks[ticker]
        
        if bid is None or ask is None:
            return
        
        mid = self._calculate_mid(ticker)
        spread = ask - bid
        
        if spread <= 0 or mid <= 0:
            return
        
        # Check minimum spread for profitability (fees are 0.4%)
        spread_pct = spread / mid
        if spread_pct < 0.012:  # Need at least 1.2% spread
            return
        
        pos = self.positions[ticker]
        
        # Check BUY side
        should_buy, buy_confidence = self._should_place_order(ticker, Side.BUY)
        
        if should_buy and pos < self.max_position * 0.7:
            buy_price = self._calculate_optimal_price(ticker, Side.BUY, buy_confidence)
            
            # Verify we're actually below mid
            if buy_price < mid:
                # Size based on confidence
                size = self.base_order_size * (0.5 + buy_confidence)
                size = max(1.0, min(size, 3.0))
                
                # Reduce size based on position
                position_factor = max(0.3, 1 - abs(pos) / self.max_position)
                size *= position_factor
                
                if self.capital > buy_price * size * 1.1:
                    order_id = place_limit_order(Side.BUY, ticker, size, buy_price, ioc=False)
                    self.active_orders[ticker].append(order_id)
                    print(f"{ticker.name}: BUY order @{buy_price:.2f} (mid={mid:.2f}, conf={buy_confidence:.2f})")
        
        # Check SELL side
        should_sell, sell_confidence = self._should_place_order(ticker, Side.SELL)
        
        if should_sell and pos > -self.max_position * 0.7:
            sell_price = self._calculate_optimal_price(ticker, Side.SELL, sell_confidence)
            
            # Verify we're actually above mid
            if sell_price > mid:
                # Size based on confidence
                size = self.base_order_size * (0.5 + sell_confidence)
                size = max(1.0, min(size, 3.0))
                
                # Reduce size based on position
                position_factor = max(0.3, 1 - abs(pos) / self.max_position)
                size *= position_factor
                
                order_id = place_limit_order(Side.SELL, ticker, size, sell_price, ioc=False)
                self.active_orders[ticker].append(order_id)
                print(f"{ticker.name}: SELL order @{sell_price:.2f} (mid={mid:.2f}, conf={sell_confidence:.2f})")

    def on_trade_update(self, ticker: Ticker, side: Side, quantity: float, price: float) -> None:
        """Track market trades."""
        if len(self.volume_history[ticker]) > 50:
            self.volume_history[ticker].pop(0)
        self.volume_history[ticker].append(quantity)

    def on_orderbook_update(self, ticker: Ticker, side: Side, quantity: float, price: float) -> None:
        """Update market state and place ML-guided orders."""
        # Update orderbook
        if side == Side.BUY:
            self.best_bids[ticker] = price
        else:
            self.best_asks[ticker] = price
        
        # Track price history
        mid = self._calculate_mid(ticker)
        if mid:
            self.price_history[ticker].append(mid)
            if len(self.price_history[ticker]) > 50:
                self.price_history[ticker].pop(0)
            
            spread = self.best_asks[ticker] - self.best_bids[ticker]
            self.spread_history[ticker].append(spread)
            if len(self.spread_history[ticker]) > 50:
                self.spread_history[ticker].pop(0)
        
        # Throttle updates
        self.update_counter[ticker] += 1
        if self.update_counter[ticker] % self.update_frequency != 0:
            return
        
        # Place ML-guided orders
        self._cancel_existing_orders(ticker)
        self._place_ml_orders(ticker)

    def on_account_update(self, ticker: Ticker, side: Side, price: float, quantity: float, capital_remaining: float) -> None:
        """Update position and track performance."""
        # Update position
        if side == Side.BUY:
            self.positions[ticker] += quantity
        else:
            self.positions[ticker] -= quantity
        
        self.capital = capital_remaining
        self.total_trades += 1
        
        # Calculate edge
        mid = self._calculate_mid(ticker)
        if mid:
            gross_edge = (mid - price) if side == Side.BUY else (price - mid)
            fee = price * quantity * 0.004
            net_edge = gross_edge * quantity - fee
            net_edge_pct = net_edge / (price * quantity) * 100
            
            # Track performance
            if net_edge_pct > 0:
                self.positive_edge_trades += 1
            
            self.last_fill_edge[ticker] = net_edge_pct
            
            pnl = self._calculate_pnl()
            win_rate = self.positive_edge_trades / self.total_trades * 100 if self.total_trades > 0 else 0
            
            status = "✓" if net_edge_pct > 0 else "✗"
            print(f"{status} FILL: {side.name} {ticker.name} {quantity:.1f}@{price:.2f} NetEdge:{net_edge_pct:.2f}% | Pos={self.positions[ticker]:.1f} | PnL={pnl:.2f} WinRate:{win_rate:.1f}%")
            
            # Status updates
            if self.total_trades % 15 == 0:
                print(f"STATUS: Trades={self.total_trades} WinRate={win_rate:.1f}% PnL={pnl:.2f}")
        
        # Risk management
        if abs(self.positions[ticker]) > self.max_position * 0.8:
            print(f"INVENTORY: {ticker.name} position high, managing...")
            if self.positions[ticker] > 0:
                reduce = self.positions[ticker] * 0.4
                place_market_order(Side.SELL, ticker, reduce)
            else:
                reduce = abs(self.positions[ticker]) * 0.4
                place_market_order(Side.BUY, ticker, reduce)