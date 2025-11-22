import logging
from enum import Enum
from collections import deque
import math
import time

# --- Setup logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

class Side(Enum):
    BUY = 0
    SELL = 1

class Ticker(Enum):
    ETH = 0
    BTC = 1
    LTC = 2

def place_market_order(side: Side, ticker: Ticker, quantity: float) -> bool:
    logging.info(f"MARKET ORDER: {side.name} {ticker.name} qty={quantity}")
    return True

def place_limit_order(side: Side, ticker: Ticker, quantity: float, price: float, ioc: bool = False) -> int:
    logging.info(f"LIMIT ORDER: {side.name} {ticker.name} qty={quantity} price={price} ioc={ioc}")
    return int(time.time()*1000) % 100000  # pseudo order_id

def cancel_order(ticker: Ticker, order_id: int) -> bool:
    logging.info(f"CANCEL ORDER: {ticker.name} order_id={order_id}")
    return True

class Strategy:
    """Hybrid HFT + ML + Dynamic Sizing + Failsafe with logging"""

    def __init__(self, sim_length_seconds=900, failsafe_window_seconds=120):
        self.tickers = [Ticker.ETH, Ticker.BTC, Ticker.LTC]
        self.positions = {t: 0.0 for t in self.tickers}
        self.capital_remaining = 100000.0
        self.active_orders = {t: {"buy": None, "sell": None} for t in self.tickers}
        self.order_ts = {}
        self.best_bids = {t: None for t in self.tickers}
        self.best_asks = {t: None for t in self.tickers}
        self.mid_history = deque(maxlen=50)
        self.return_history = deque(maxlen=20)
        self.trade_price_history = deque(maxlen=50)
        self.last_feature_per_ticker = {t: None for t in self.tickers}
        self.start_time = time.time()
        self.sim_length_seconds = sim_length_seconds
        self.failsafe_window_seconds = failsafe_window_seconds

        # ML params
        self.feature_dim = 4
        self.w = [0.0]*self.feature_dim
        self.b = 0.0
        self.lr = 0.05
        self.l2 = 1e-4

        # Trading params
        self.fee = 0.0
        self.base_size = 10.0
        self.size_scale = 2.0
        self.max_position = 1000.0
        self.min_spread_pct = 0.01
        self.rate = 0.005
        self.last_update = {t: 0 for t in self.tickers}
        self.buy_conf = 0.6
        self.sell_conf = 0.4
        self.aggressive_qty = 5.0
        self.passive_qty = 10.0
        self.stale_order_seconds = 2.0

    def _sigmoid(self, x):
        return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x)/(1+math.exp(x))

    def _dot(self, x, y):
        return sum(a*b for a,b in zip(x,y))

    def predict_prob_up(self, features):
        prob = self._sigmoid(self._dot(self.w, features) + self.b)
        logging.debug(f"ML predict: features={features} prob_up={prob}")
        return prob

    def _sgd_update(self, features, label):
        pred = self._sigmoid(self._dot(self.w, features) + self.b)
        error = pred - label
        for i in range(self.feature_dim):
            grad = error*features[i] + self.l2*self.w[i]
            self.w[i] -= self.lr * grad
        self.b -= self.lr * error
        logging.debug(f"ML update: features={features} label={label} pred={pred} w={self.w} b={self.b}")

    def extract_features(self, ticker):
        bid = self.best_bids.get(ticker)
        ask = self.best_asks.get(ticker)
        bid_vol = 1.0
        ask_vol = 1.0
        if bid is None or ask is None:
            return [0.0]*self.feature_dim
        spread = ask - bid
        imbalance = (bid_vol - ask_vol)/(bid_vol + ask_vol)
        mid = (bid+ask)/2
        last_trade = self.trade_price_history[-1] if self.trade_price_history else mid
        last_trade_dev = last_trade - mid
        momentum = sum(self.return_history)/len(self.return_history) if self.return_history else 0.0
        return [spread/(mid+1e-8), imbalance, last_trade_dev/(mid+1e-8), momentum]

    def on_orderbook_update(self, ticker, side, quantity, price):
        now = time.time()
        if now - self.last_update[ticker] < self.rate:
            return
        self.last_update[ticker] = now
        if side==Side.BUY:
            self.best_bids[ticker] = price
        else:
            self.best_asks[ticker] = price

        features = self.extract_features(ticker)
        prob_up = self.predict_prob_up(features)
        logging.info(f"Orderbook update {ticker.name} bid={self.best_bids[ticker]} ask={self.best_asks[ticker]} prob_up={prob_up}")

        if prob_up > self.buy_conf:
            self._do_aggressive_buy(ticker, quantity)
        elif prob_up < self.sell_conf:
            self._do_aggressive_sell(ticker, quantity)
        else:
            self._do_passive_quotes(ticker)

        self._cancel_stale_orders()

    def on_trade_update(self, ticker, side, quantity, price):
        self.trade_price_history.append(price)
        if len(self.mid_history):
            prev_mid = self.mid_history[-1]
            mid = (self.best_bids.get(ticker, price) + self.best_asks.get(ticker, price))/2
            ret = (mid-prev_mid)/prev_mid if prev_mid !=0 else 0.0
            self.return_history.append(ret)
        self.mid_history.append((self.best_bids.get(ticker, price)+self.best_asks.get(ticker, price))/2)

        last_feat = self.last_feature_per_ticker.get(ticker)
        if last_feat is not None:
            baseline_mid = last_feat["mid_at_feature"]
            label = 1 if price > baseline_mid else 0
            self._sgd_update(last_feat["features"], label)
        self.last_feature_per_ticker[ticker] = {"features": self.extract_features(ticker),
                                                "mid_at_feature": self.mid_history[-1]}
        logging.info(f"Trade update {ticker.name} {side.name} qty={quantity} price={price}")

    def on_account_update(self, ticker, side, price, quantity, capital_remaining):
        if side==Side.BUY:
            self.positions[ticker]+=quantity
        else:
            self.positions[ticker]-=quantity
        self.capital_remaining=capital_remaining
        logging.info(f"Account update {ticker.name} {side.name} qty={quantity} pos={self.positions[ticker]} capital={self.capital_remaining}")

        elapsed = time.time()-self.start_time
        time_remaining = self.sim_length_seconds - elapsed
        if time_remaining <= self.failsafe_window_seconds:
            logging.info("Failsafe window triggered")
            for t in self.tickers:
                pos=self.positions[t]
                if pos>0:
                    place_market_order(Side.SELL, t, pos)
                elif pos<0:
                    place_market_order(Side.BUY, t, -pos)

    def _do_aggressive_buy(self, ticker, volume):
        pos=self.positions[ticker]
        size=self.aggressive_qty * (1+volume)
        if pos+size<=self.max_position:
            place_market_order(Side.BUY, ticker, size)
            logging.info(f"Aggressive BUY {ticker.name} size={size} pos={pos}")

    def _do_aggressive_sell(self, ticker, volume):
        pos=self.positions[ticker]
        size=self.aggressive_qty * (1+volume)
        if pos-size>=-self.max_position:
            place_market_order(Side.SELL, ticker, size)
            logging.info(f"Aggressive SELL {ticker.name} size={size} pos={pos}")

    def _do_passive_quotes(self, ticker):
        bid=self.best_bids.get(ticker)
        ask=self.best_asks.get(ticker)
        if bid is None or ask is None:
            return
        mid=(bid+ask)/2
        buy_price=mid-0.0005*mid
        sell_price=mid+0.0005*mid
        buy_oid=place_limit_order(Side.BUY, ticker, self.passive_qty, buy_price)
        sell_oid=place_limit_order(Side.SELL, ticker, self.passive_qty, sell_price)
        self.active_orders[ticker]["buy"]=buy_oid
        self.active_orders[ticker]["sell"]=sell_oid
        ts=time.time()
        self.order_ts[buy_oid]=ts
        self.order_ts[sell_oid]=ts
        logging.info(f"Passive quotes {ticker.name} buy_oid={buy_oid} sell_oid={sell_oid} buy_price={buy_price} sell_price={sell_price}")

    def _cancel_stale_orders(self):
        now=time.time()
        stale_oids=[oid for oid,ts in self.order_ts.items() if now-ts>self.stale_order_seconds]
        for oid in stale_oids:
            for t in self.tickers:
                if self.active_orders[t]["buy"]==oid or self.active_orders[t]["sell"]==oid:
                    cancel_order(t, oid)
                    if self.active_orders[t]["buy"]==oid:
                        self.active_orders[t]["buy"]=None
                    if self.active_orders[t]["sell"]==oid:
                        self.active_orders[t]["sell"]=None
                    self.order_ts.pop(oid,None)
                    logging.info(f"Cancelled stale order {oid} for {t.name}")