from enum import Enum
from collections import deque
import math
import time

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
    """
    Hybrid pattern-based strategy with volume-weighted learning:
    - Online logistic regression predicts short-term midprice moves.
    - Recent high-volume trades have more influence on updates.
    - Aggressive (market) or passive (limit) actions based on model confidence.
    """

    def __init__(self):
        # Model parameters
        self.feature_dim = 5  # spread, imbalance, last_trade_dev, momentum, volume_feature
        self.w = [0.0] * self.feature_dim
        self.b = 0.0
        self.lr = 0.05
        self.l2 = 1e-4

        # Rolling stats
        self.mid_history = deque(maxlen=50)
        self.return_history = deque(maxlen=20)
        self.trade_price_history = deque(maxlen=50)
        self.trade_volume_history = deque(maxlen=50)

        # Orderbook per ticker
        self.ob = {Ticker.ETH: {}, Ticker.BTC: {}, Ticker.LTC: {}}

        # Bookkeeping
        self.position = {Ticker.ETH: 0.0, Ticker.BTC: 0.0, Ticker.LTC: 0.0}
        self.capital_remaining = 1e6
        self.open_orders = {}  # order_id -> (ticker, side, price, qty, ts)
        self.order_ts = {}
        self.next_action_ts = 0.0
        self.last_feature_per_ticker = {Ticker.ETH: None, Ticker.BTC: None, Ticker.LTC: None}

        # Thresholds and sizing
        self.buy_conf = 0.6
        self.sell_conf = 0.4
        self.aggressive_qty = 1.0
        self.passive_qty = 1.5
        self.max_pos = 50.0
        self.stale_order_seconds = 2.0

    # --- Utility functions ---
    def _sigmoid(self, x: float) -> float:
        if x >= 0:
            z = math.exp(-x)
            return 1 / (1 + z)
        else:
            z = math.exp(x)
            return z / (1 + z)

    def _dot(self, x, y):
        return sum(a*b for a,b in zip(x,y))

    def predict_prob_up(self, features):
        return self._sigmoid(self._dot(self.w, features) + self.b)

    def _sgd_update(self, features, label):
        pred = self._sigmoid(self._dot(self.w, features) + self.b)
        error = pred - label
        volume_factor = 1.0 + features[-1]  # weight updates by volume feature
        for i in range(self.feature_dim):
            grad = (error * features[i] + self.l2 * self.w[i]) * volume_factor
            self.w[i] -= self.lr * grad
        self.b -= self.lr * error * volume_factor

    # --- Feature extraction ---
    def extract_features(self, ticker: Ticker):
        ob = self.ob.get(ticker, {})
        best_bid = ob.get("best_bid")
        best_ask = ob.get("best_ask")
        bid_vol = ob.get("bid_vol", 0.0)
        ask_vol = ob.get("ask_vol", 0.0)

        if best_bid is None or best_ask is None:
            return [0.0]*self.feature_dim

        spread = best_ask - best_bid
        imbalance = (bid_vol - ask_vol) / (bid_vol + ask_vol) if (bid_vol + ask_vol) > 0 else 0.0
        mid = 0.5 * (best_bid + best_ask)
        last_trade = self.trade_price_history[-1] if self.trade_price_history else mid
        last_trade_dev = last_trade - mid
        momentum = sum(self.return_history)/len(self.return_history) if self.return_history else 0.0

        # Volume-weighted feature: sum of recent 5 trade volumes normalized
        recent_vol = sum(list(self.trade_volume_history)[-5:]) if self.trade_volume_history else 0.0
        volume_feature = recent_vol / 1000.0

        return [spread/(mid+1e-8), imbalance, last_trade_dev/(mid+1e-8), momentum, volume_feature]

    # --- Order management ---
    def cancel_stale_passive_orders(self):
        now = time.time()
        to_cancel = []
        for oid, (ticker, side, price, qty, ts) in list(self.open_orders.items()):
            if now - ts > self.stale_order_seconds:
                to_cancel.append((oid, ticker))
        for oid, ticker in to_cancel:
            try:
                cancel_order(ticker, oid)
            except Exception:
                pass
            self.open_orders.pop(oid, None)
            self.order_ts.pop(oid, None)

    # --- Callbacks ---
    def on_trade_update(self, ticker: Ticker, side: Side, quantity: float, price: float):
        self.trade_price_history.append(price)
        self.trade_volume_history.append(quantity)

        ob = self.ob.get(ticker, {})
        best_bid = ob.get("best_bid")
        best_ask = ob.get("best_ask")
        mid = 0.5 * (best_bid + best_ask) if best_bid and best_ask else price
        if self.mid_history:
            prev_mid = self.mid_history[-1]
            if prev_mid != 0:
                self.return_history.append((mid - prev_mid)/prev_mid)
        self.mid_history.append(mid)

        last_feat = self.last_feature_per_ticker.get(ticker)
        if last_feat:
            baseline_mid = last_feat["mid_at_feature"]
            label = 1 if price > baseline_mid else 0
            self._sgd_update(last_feat["features"], label)
            self.last_feature_per_ticker[ticker] = None

        feat = self.extract_features(ticker)
        self.last_feature_per_ticker[ticker] = {"features": feat, "mid_at_feature": mid}

        now = time.time()
        if now >= self.next_action_ts:
            self.next_action_ts = now + 0.01
            prob_up = self.predict_prob_up(feat)
            if prob_up > self.buy_conf:
                self._do_aggressive_buy(ticker)
            elif prob_up < self.sell_conf:
                self._do_aggressive_sell(ticker)
            else:
                self._do_passive_quotes(ticker)
            if int(now) % 1 == 0:
                self.cancel_stale_passive_orders()

    def on_orderbook_update(self, ticker: Ticker, side: Side, quantity: float, price: float):
        ob = self.ob.get(ticker, {})
        if side == Side.BUY:
            if "best_bid" not in ob or price > ob["best_bid"]:
                ob["best_bid"] = price
                ob["bid_vol"] = quantity
        else:
            if "best_ask" not in ob or price < ob["best_ask"]:
                ob["best_ask"] = price
                ob["ask_vol"] = quantity
        self.ob[ticker] = ob

        prob_up = self.predict_prob_up(self.extract_features(ticker))
        if prob_up > 0.75:
            self._place_small_aggressive_limit(ticker, Side.BUY)
        elif prob_up < 0.25:
            self._place_small_aggressive_limit(ticker, Side.SELL)

    def on_account_update(self, ticker: Ticker, side: Side, price: float, quantity: float, capital_remaining: float):
        if side == Side.BUY:
            self.position[ticker] += quantity
            self.capital_remaining = capital_remaining - price*quantity
        else:
            self.position[ticker] -= quantity
            self.capital_remaining = capital_remaining + price*quantity

        if abs(self.position[ticker]) > self.max_pos:
            self.lr = max(0.005, self.lr*0.8)

    # --- Helpers ---
    def _do_aggressive_buy(self, ticker: Ticker):
        if self.position[ticker] + self.aggressive_qty > self.max_pos:
            return
        try:
            place_market_order(Side.BUY, ticker, self.aggressive_qty)
        except Exception:
            self._place_small_aggressive_limit(ticker, Side.BUY)

    def _do_aggressive_sell(self, ticker: Ticker):
        if self.position[ticker] - self.aggressive_qty < -self.max_pos:
            return
        try:
            place_market_order(Side.SELL, ticker, self.aggressive_qty)
        except Exception:
            self._place_small_aggressive_limit(ticker, Side.SELL)

    def _place_small_aggressive_limit(self, ticker: Ticker, side: Side):
        ob = self.ob.get(ticker, {})
        price = ob.get("best_ask") if side == Side.BUY else ob.get("best_bid")
        if price is None:
            price = (ob.get("best_bid", 0)+0.01) if side == Side.BUY else (ob.get("best_ask", 0)-0.01)
        try:
            oid = place_limit_order(side, ticker, self.aggressive_qty, price, ioc=True)
            ts = time.time()
            self.open_orders[oid] = (ticker, side, price, self.aggressive_qty, ts)
            self.order_ts[oid] = ts
        except Exception:
            pass

    def _do_passive_quotes(self, ticker: Ticker):
        ob = self.ob.get(ticker, {})
        best_bid = ob.get("best_bid")
        best_ask = ob.get("best_ask")
        if best_bid is None or best_ask is None:
            return
        mid = 0.5*(best_bid + best_ask)
        buy_price = mid - 0.0005*mid
        sell_price = mid + 0.0005*mid
        try:
            buy_oid = place_limit_order(Side.BUY, ticker, self.passive_qty, buy_price, ioc=False)
            sell_oid = place_limit_order(Side.SELL, ticker, self.passive_qty, sell_price, ioc=False)
            ts = time.time()
            self.open_orders[buy_oid] = (ticker, Side.BUY, buy_price, self.passive_qty, ts)
            self.open_orders[sell_oid] = (ticker, Side.SELL, sell_price, self.passive_qty, ts)
            self.order_ts[buy_oid] = ts
            self.order_ts[sell_oid] = ts
        except Exception:
            pass