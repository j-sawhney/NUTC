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
    return True

def place_limit_order(side: Side, ticker: Ticker, quantity: float, price: float, ioc: bool = False) -> int:
    return 0

def cancel_order(ticker: Ticker, order_id: int) -> bool:
    return True

class Strategy:

    def __init__(self) -> None:
        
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
        
        # ML Model trained for fee-aware trading
        self.model = self._train_fee_aware_model()
        
        # CRYPTO-SPECIFIC parameters (more conservative than HFT)
        self.max_position = 30
        self.base_order_size = 2.0
        self.min_spread_pct = 0.015  # 1.5% minimum (covers fees + profit)
        
        # Update frequency (less than HFT)
        self.update_counter = {t: 0 for t in self.tickers}
        self.update_frequency = 5
        
        # Performance tracking
        self.total_trades = 0
        self.positive_edge_trades = 0
        self.total_fees_paid = 0.0
        
        print("Strategy initialized: ML Crypto")

    def _train_fee_aware_model(self):
        """Train ML model with fee considerations."""
        # Training data 
        # Features: [spread_pct, position_pct, momentum, volatility, is_buy]
        X_train = np.array([
            # Wide spread scenarios (profitable after fees)
            [0.025, 0.0, 0.000, 0.015, 1],   # Good buy - wide spread
            [0.030, 0.1, -0.002, 0.018, 1],  # Good buy - wide spread, slight dip
            [0.028, 0.2, 0.001, 0.020, 0],   # Good sell - wide spread
            [0.035, 0.3, 0.002, 0.022, 0],   # Good sell - wide spread
            [0.022, -0.1, -0.003, 0.016, 1], # Good buy - wide spread, negative position
            [0.026, 0.4, 0.000, 0.019, 0],   # Good sell - wide spread, positive position
            
            # Tight spread scenarios (avoid - fees eat profit)
            [0.008, 0.0, 0.001, 0.012, 1],   # Bad buy - spread too tight
            [0.010, 0.1, 0.002, 0.014, 1],   # Bad buy - spread too tight
            [0.009, 0.2, -0.001, 0.013, 0],  # Bad sell - spread too tight
            [0.012, 0.3, 0.000, 0.015, 0],   # Bad sell - spread too tight
            
            # Momentum chasing (avoid)
            [0.020, 0.0, 0.015, 0.018, 1],   # Bad buy - chasing up
            [0.022, 0.1, 0.018, 0.020, 1],   # Bad buy - chasing up
            [0.025, 0.3, -0.015, 0.019, 0],  # Bad sell - panic selling
            [0.028, 0.4, -0.018, 0.021, 0],  # Bad sell - panic selling
            
            # Position extremes (risky)
            [0.020, 0.8, 0.002, 0.016, 1],   # Bad buy - position too large
            [0.022, -0.8, -0.001, 0.018, 0], # Bad sell - position too large
            
            # Optimal scenarios
            [0.032, 0.2, -0.001, 0.017, 1],  # Excellent buy
            [0.038, 0.3, 0.001, 0.019, 0],   # Excellent sell
            [0.028, 0.0, 0.000, 0.016, 1],   # Good buy - neutral
            [0.030, 0.1, 0.000, 0.018, 0],   # Good sell - neutral
        ])
        
        # Labels: 1 = trade, 0 = don't trade
        y_train = np.array([
            1, 1, 1, 1, 1, 1,  # Wide spreads - trade
            0, 0, 0, 0,        # Tight spreads - don't trade
            0, 0, 0, 0,        # Momentum chasing - don't trade
            0, 0,              # Position extremes - don't trade
            1, 1, 1, 1         # Optimal - trade
        ])
        
        # Train model
        model = GradientBoostingClassifier(
            n_estimators=30,
            max_depth=4,
            learning_rate=0.1,
            random_state=42
        )
        model.fit(X_train, y_train)
        
        return model

    def _calculate_mid(self, ticker):
        if self.best_bids[ticker] is not None and self.best_asks[ticker] is not None:
            return (self.best_bids[ticker] + self.best_asks[ticker]) / 2.0
        return None

    def _calculate_pnl(self):
        total_value = self.capital
        for t in self.tickers:
            mid = self._calculate_mid(t)
            if mid:
                total_value += self.positions[t] * mid
        return total_value - 100000

    def _extract_features(self, ticker, is_buy):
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
        if len(self.price_history[ticker]) >= 10:
            recent = self.price_history[ticker][-5:]
            older = self.price_history[ticker][-10:-5]
            recent_avg = sum(recent) / len(recent)
            older_avg = sum(older) / len(older)
            momentum = (recent_avg - older_avg) / older_avg if older_avg > 0 else 0
        
        # Volatility
        volatility = 0
        if len(self.price_history[ticker]) >= 20:
            prices = self.price_history[ticker][-20:]
            volatility = np.std(prices) / np.mean(prices) if np.mean(prices) > 0 else 0
        
        return np.array([spread_pct, position_pct, momentum, volatility, 1 if is_buy else 0])

    def _should_place_order(self, ticker, side):
        bid = self.best_bids[ticker]
        ask = self.best_asks[ticker]
        mid = self._calculate_mid(ticker)
        spread = ask - bid
        
        # Hard constraint: spread must cover fees
        spread_pct = spread / mid if mid > 0 else 0
        if spread_pct < self.min_spread_pct:
            return False, 0.0
        
        is_buy = (side == Side.BUY)
        features = self._extract_features(ticker, is_buy)
        
        if features is None:
            return False, 0.5
        
        # Get ML prediction
        try:
            features_2d = features.reshape(1, -1)
            confidence = self.model.predict_proba(features_2d)[0][1]
            # Higher threshold for crypto (need more confidence due to fees)
            should_trade = confidence > 0.65
            return should_trade, confidence
        except:
            return False, 0.5

    def _calculate_optimal_price(self, ticker, side, confidence):
        bid = self.best_bids[ticker]
        ask = self.best_asks[ticker]
        mid = self._calculate_mid(ticker)
        spread = ask - bid
        
        # Base: stay at 45% of spread from mid
        # Adjust: ±15% based on confidence
        base_distance = 0.45
        confidence_adjustment = (confidence - 0.7) * 0.15  # -0.075 to +0.045
        distance_from_mid = base_distance - confidence_adjustment  # 0.375 to 0.525
        
        if side == Side.BUY:
            # Buy below mid
            target_price = mid - spread * distance_from_mid
            # Ensure we're not too aggressive (stay above bid + 10%)
            target_price = max(bid + spread * 0.10, target_price)
            # Ensure we're below mid
            target_price = min(target_price, mid - spread * 0.08)
        else:
            # Sell above mid
            target_price = mid + spread * distance_from_mid
            # Ensure we're not too aggressive (stay below ask - 10%)
            target_price = min(ask - spread * 0.10, target_price)
            # Ensure we're above mid
            target_price = max(target_price, mid + spread * 0.08)
        
        return target_price

    def _cancel_existing_orders(self, ticker):
        for order_id in self.active_orders[ticker]:
            cancel_order(ticker, order_id)
        self.active_orders[ticker] = []

    def _place_ml_orders(self, ticker):
        bid = self.best_bids[ticker]
        ask = self.best_asks[ticker]
        
        if bid is None or ask is None:
            return
        
        mid = self._calculate_mid(ticker)
        spread = ask - bid
        
        if spread <= 0 or mid <= 0:
            return
        
        pos = self.positions[ticker]
        
        # Check BUY side
        should_buy, buy_confidence = self._should_place_order(ticker, Side.BUY)
        
        if should_buy and pos < self.max_position * 0.7:
            buy_price = self._calculate_optimal_price(ticker, Side.BUY, buy_confidence)
            
            # Verify profitability after fees
            expected_edge = mid - buy_price
            fee_cost = buy_price * 0.004
            
            if expected_edge > fee_cost * 1.8 and buy_price < mid:  # Need 1.8x fee as edge
                # Size based on confidence
                size = self.base_order_size * (0.6 + buy_confidence * 0.8)
                size = max(1.0, min(size, 4.0))
                
                # Reduce size based on position
                position_factor = max(0.4, 1 - abs(pos) / self.max_position)
                size *= position_factor
                
                if self.capital > buy_price * size * 1.1:
                    order_id = place_limit_order(Side.BUY, ticker, size, buy_price, ioc=False)
                    self.active_orders[ticker].append(order_id)
        
        # Check SELL side
        should_sell, sell_confidence = self._should_place_order(ticker, Side.SELL)
        
        if should_sell and pos > -self.max_position * 0.7:
            sell_price = self._calculate_optimal_price(ticker, Side.SELL, sell_confidence)
            
            # Verify profitability after fees
            expected_edge = sell_price - mid
            fee_cost = sell_price * 0.004
            
            if expected_edge > fee_cost * 1.8 and sell_price > mid:  # Need 1.8x fee as edge
                # Size based on confidence
                size = self.base_order_size * (0.6 + sell_confidence * 0.8)
                size = max(1.0, min(size, 4.0))
                
                # Reduce size based on position
                position_factor = max(0.4, 1 - abs(pos) / self.max_position)
                size *= position_factor
                
                order_id = place_limit_order(Side.SELL, ticker, size, sell_price, ioc=False)
                self.active_orders[ticker].append(order_id)

    def on_trade_update(self, ticker: Ticker, side: Side, quantity: float, price: float) -> None:
        if len(self.volume_history[ticker]) > 50:
            self.volume_history[ticker].pop(0)
        self.volume_history[ticker].append(quantity)

    def on_orderbook_update(self, ticker: Ticker, side: Side, quantity: float, price: float) -> None:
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
        # Update position
        if side == Side.BUY:
            self.positions[ticker] += quantity
        else:
            self.positions[ticker] -= quantity
        
        self.capital = capital_remaining
        self.total_trades += 1
        
        # Calculate edge with fees
        mid = self._calculate_mid(ticker)
        if mid:
            gross_edge = (mid - price) if side == Side.BUY else (price - mid)
            fee = price * quantity * 0.004
            self.total_fees_paid += fee
            
            net_edge = gross_edge * quantity - fee
            net_edge_pct = net_edge / (price * quantity) * 100
            
            # Track performance
            if net_edge_pct > 0:
                self.positive_edge_trades += 1
            
            pnl = self._calculate_pnl()
            win_rate = self.positive_edge_trades / self.total_trades * 100 if self.total_trades > 0 else 0
            
            status = "✓" if net_edge_pct > 0 else "✗"
            print(f"{status} FILL: {side.name} {ticker.name} {quantity:.1f}@{price:.2f} NetEdge:{net_edge_pct:.2f}% Fee:{fee:.2f} | Pos={self.positions[ticker]:.1f} | PnL={pnl:.2f}")
            
            # Status updates
            if self.total_trades % 20 == 0:
                print(f"STATUS: Trades={self.total_trades} WinRate={win_rate:.1f}% Fees={self.total_fees_paid:.2f} PnL={pnl:.2f}")
        
        # Risk management - more aggressive for crypto
        if abs(self.positions[ticker]) > self.max_position * 0.75:
            print(f"INVENTORY: {ticker.name} position {self.positions[ticker]:.1f} high")
            if self.positions[ticker] > self.max_position * 0.85:
                reduce = self.positions[ticker] * 0.5
                place_market_order(Side.SELL, ticker, reduce)
            elif abs(self.positions[ticker]) > self.max_position * 0.85:
                reduce = abs(self.positions[ticker]) * 0.5
                place_market_order(Side.BUY, ticker, reduce)