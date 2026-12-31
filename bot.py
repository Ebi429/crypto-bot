#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ربات معامله‌گر کریپتو (اسپات / لانگ) با ccxt

استراتژی:
  • ورود: کراس صعودی EMA سریع روی EMA کند + RSI زیر حد مجاز
  • خروج: حد ضرر ATR، حد سود بر حسب R، یا کراس نزولی EMA
مدیریت ریسک: در هر معامله فقط درصد مشخصی از سرمایه ریسک می‌شود.

اجرا:
  pip install ccxt
  python bot.py        # به‌صورت پیش‌فرض حالت آزمایشی (dry-run)
"""

from __future__ import annotations

import json
import logging
import os
import signal
import time
from dataclasses import dataclass
from decimal import Decimal, ROUND_DOWN
from pathlib import Path
from typing import Optional

import ccxt

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("bot")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Config:
    # اتصال
    exchange_id: str = os.getenv("EXCHANGE", "binance")
    symbol: str = os.getenv("SYMBOL", "BTC/USDT")
    timeframe: str = os.getenv("TIMEFRAME", "1h")
    market_type: str = os.getenv("MARKET_TYPE", "spot")
    sandbox: bool = _env_bool("SANDBOX", False)
    dry_run: bool = _env_bool("DRY_RUN", True)
    dry_run_balance: float = float(os.getenv("DRY_RUN_BALANCE", "1000"))
    fee_rate: float = float(os.getenv("FEE_RATE", "0.001"))

    # استراتژی
    ema_fast: int = int(os.getenv("EMA_FAST", "20"))
    ema_slow: int = int(os.getenv("EMA_SLOW", "50"))
    rsi_len: int = int(os.getenv("RSI_LEN", "14"))
    rsi_max_buy: float = float(os.getenv("RSI_MAX_BUY", "70"))
    atr_len: int = int(os.getenv("ATR_LEN", "14"))
    atr_stop_mult: float = float(os.getenv("ATR_STOP_MULT", "2.0"))
    take_profit_rr: float = float(os.getenv("TAKE_PROFIT_RR", "2.0"))
    exit_on_cross: bool = _env_bool("EXIT_ON_CROSS", True)

    # مدیریت ریسک
    risk_per_trade: float = float(os.getenv("RISK_PER_TRADE", "0.01"))
    max_quote_per_trade: float = float(os.getenv("MAX_QUOTE_PER_TRADE", "100"))

    # اجرا
    poll_seconds: int = int(os.getenv("POLL_SECONDS", "20"))
    state_file: str = os.getenv("STATE_FILE", "bot_state.json")
    candle_limit: int = int(os.getenv("CANDLE_LIMIT", "400"))


# ----------------------------- اندیکاتورها -----------------------------

def ema(values: list[float], length: int) -> list[float]:
    """میانگین متحرک نمایی؛ خروجی هم‌طول ورودی است."""
    k = 2.0 / (length + 1)
    out = [values[0]]
    for v in values[1:]:
        out.append(v * k + out[-1] * (1 - k))
    return out


def rsi(closes: list[float], length: int) -> Optional[float]:
    """RSI با هموارسازی وحشی (Wilder)؛ فقط آخرین مقدار را برمی‌گرداند."""
    if len(closes) <= length:
        return None
    gains, losses = [], []
    for i in range(1, len(closes)):
        change = closes[i] - closes[i - 1]
        gains.append(max(change, 0.0))
        losses.append(max(-change, 0.0))
    avg_gain = sum(gains[:length]) / length
    avg_loss = sum(losses[:length]) / length
    for g, l in zip(gains[length:], losses[length:]):
        avg_gain = (avg_gain * (length - 1) + g) / length
        avg_loss = (avg_loss * (length - 1) + l) / length
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def atr(candles: list[list[float]], length: int) -> Optional[float]:
    """ATR با هموارسازی وحشی روی کندل‌های بسته."""
    if len(candles) <= length:
        return None
    trs = []
    for i in range(1, len(candles)):
        high, low, prev_close = candles[i][2], candles[i][3], candles[i - 1][4]
        trs.append(max(high - low, abs(high - prev_close), abs(low - prev_close)))
    value = sum(trs[:length]) / length
    for tr in trs[length:]:
        value = (value * (length - 1) + tr) / length
    return value


# ----------------------------- ربات -----------------------------

class Bot:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.exchange = self._make_exchange()
        self.market = self.exchange.market(cfg.symbol)
        self.quote = self.market.get("quote") or cfg.symbol.split("/")[1].split(":")[0]
        self.state = self._load_state()
        self.stop_flag = False

    def stop(self) -> None:
        self.stop_flag = True

    # ---------- اتصال و وضعیت ----------

    def _make_exchange(self) -> ccxt.Exchange:
        if not hasattr(ccxt, self.cfg.exchange_id):
            raise SystemExit(f"صرافی «{self.cfg.exchange_id}» در ccxt پیدا نشد")
        exchange_cls = getattr(ccxt, self.cfg.exchange_id)
        exchange = exchange_cls({
            "apiKey": os.getenv("API_KEY", ""),
            "secret": os.getenv("API_SECRET", ""),
            "password": os.getenv("API_PASSWORD", ""),  # برای صرافی‌هایی مثل OKX
            "enableRateLimit": True,
            "options": {"defaultType": self.cfg.market_type},
        })
        if self.cfg.sandbox:
            exchange.set_sandbox_mode(True)
        exchange.load_markets()
        return exchange

    def _default_state(self) -> dict:
        return {
            "position": None,          # {"amount", "entry_price", "cost_quote", "stop", "take_profit", ...}
            "quote_balance": self.cfg.dry_run_balance,
            "last_candle_ts": 0,
            "trades": [],
        }

    def _load_state(self) -> dict:
        path = Path(self.cfg.state_file)
        if path.exists():
            try:
                state = json.loads(path.read_text(encoding="utf-8"))
                for key, value in self._default_state().items():
                    state.setdefault(key, value)
                return state
            except Exception as exc:
                log.warning("خواندن فایل state ناموفق بود: %s", exc)
        return self._default_state()

    def _save_state(self) -> None:
        path = Path(self.cfg.state_file)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def _available_quote(self) -> float:
        if self.cfg.dry_run:
            return float(self.state["quote_balance"])
        balance = self.exchange.fetch_balance()
        return float(balance[self.quote]["free"])

    def _last_price(self) -> float:
        ticker = self.exchange.fetch_ticker(self.cfg.symbol)
        return float(ticker["last"])

    def _floor_amount(self, amount: float) -> float:
        """حجم را رو به پایین به دقت مجاز صرافی گرد می‌کند."""
        precision = (self.market.get("precision") or {}).get("amount")
        if precision is None or amount <= 0:
            return amount
        tick_size_mode = getattr(ccxt, "TICK_SIZE", 4)
        mode = self.market.get("precisionMode", tick_size_mode)
        if mode == tick_size_mode:
            step = Decimal(str(precision))
            if step <= 0:
                return amount
            return float((Decimal(str(amount)) / step).to_integral_value(rounding=ROUND_DOWN) * step)
        places = int(precision)
        return float(Decimal(str(amount)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_DOWN))

    # ---------- ورود و خروج ----------

    def _enter(self, price: float, stop_distance: float) -> None:
        cfg = self.cfg
        if stop_distance <= 0:
            log.warning("فاصله حد ضرر نامعتبر است؛ ورود انجام نشد")
            return
        equity = self._available_quote()
        if equity <= 0:
            log.warning("موجودی %s صفر است", self.quote)
            return

        # حجم بر اساس ریسک: اگر حد ضرر فعال شود، فقط risk_per_trade از سرمایه از دست برود
        quote_by_risk = (equity * cfg.risk_per_trade) / (stop_distance / price)
        quote_to_spend = min(quote_by_risk, equity, cfg.max_quote_per_trade)
        amount = self._floor_amount(quote_to_spend / price)

        limits = self.market.get("limits") or {}
        min_amount = (limits.get("amount") or {}).get("min")
        min_cost = (limits.get("cost") or {}).get("min")
        if amount <= 0 or (min_amount and amount < float(min_amount)):
            log.warning("حجم سفارش (%.8g) کمتر از حداقل صرافی است؛ ورود انجام نشد", amount)
            return
        if min_cost and amount * price < float(min_cost):
            log.warning("ارزش سفارش (%.2f %s) کمتر از حداقل صرافی (%.2f) است؛ ورود انجام نشد",
                        amount * price, self.quote, float(min_cost))
            return

        if cfg.dry_run:
            cost_quote = amount * price * (1 + cfg.fee_rate)
            if cost_quote > self.state["quote_balance"]:
                amount = self._floor_amount(self.state["quote_balance"] / (price * (1 + cfg.fee_rate)))
                if amount <= 0:
                    log.warning("موجودی کافی نیست")
                    return
                cost_quote = amount * price * (1 + cfg.fee_rate)
            self.state["quote_balance"] -= cost_quote
            fill_price = price
            order_id = "dry-run"
        else:
            order = self.exchange.create_order(cfg.symbol, "market", "buy", amount)
            fill_price = float(order.get("average") or order.get("price") or price)
            cost_quote = amount * fill_price
            order_id = order.get("id")

        position = {
            "amount": amount,
            "entry_price": fill_price,
            "cost_quote": cost_quote,
            "stop": fill_price - stop_distance,
            "take_profit": fill_price + stop_distance * cfg.take_profit_rr,
            "opened_at": int(time.time() * 1000),
            "order_id": order_id,
        }
        self.state["position"] = position
        self._save_state()
        log.info("🟢 ورود | %s %.8g @ %.8g | حد ضرر %.8g | حد سود %.8g | هزینه %.2f %s",
                 cfg.symbol, amount, fill_price, position["stop"], position["take_profit"],
                 cost_quote, self.quote)

    def _exit(self, price: float, reason: str) -> None:
        cfg = self.cfg
        pos = self.state["position"]
        if not pos:
            return
        amount = float(pos["amount"])

        if cfg.dry_run:
            proceeds = amount * price * (1 - cfg.fee_rate)
            self.state["quote_balance"] += proceeds
            fill_price = price
            order_id = "dry-run"
        else:
            order = self.exchange.create_order(cfg.symbol, "market", "sell", amount)
            fill_price = float(order.get("average") or order.get("price") or price)
            proceeds = amount * fill_price
            order_id = order.get("id")

        cost_quote = float(pos["cost_quote"])
        pnl = proceeds - cost_quote
        pnl_pct = (pnl / cost_quote * 100) if cost_quote else 0.0
        trade = {
            "symbol": cfg.symbol,
            "amount": amount,
            "entry_price": pos["entry_price"],
            "exit_price": fill_price,
            "reason": reason,
            "pnl_quote": round(pnl, 8),
            "pnl_pct": round(pnl_pct, 4),
            "opened_at": pos["opened_at"],
            "closed_at": int(time.time() * 1000),
            "entry_order_id": pos.get("order_id"),
            "exit_order_id": order_id,
        }
        self.state["trades"].append(trade)
        self.state["position"] = None
        self._save_state()
        icon = "✅" if pnl >= 0 else "🔻"
        log.info("%s خروج (%s) | %.8g @ %.8g | سود/زیان %.2f %s (%.2f%%)",
                 icon, reason, amount, fill_price, pnl, self.quote, pnl_pct)

    # ---------- منطق اصلی ----------

    def _on_candle_closed(self, closed: list[list[float]], last_price: float) -> None:
        cfg = self.cfg
        closes = [c[4] for c in closed]
        fast = ema(closes, cfg.ema_fast)
        slow = ema(closes, cfg.ema_slow)
        r = rsi(closes, cfg.rsi_len)
        a = atr(closed, cfg.atr_len)
        if r is None or a is None:
            return

        cross_up = fast[-2] <= slow[-2] and fast[-1] > slow[-1]
        cross_down = fast[-2] >= slow[-2] and fast[-1] < slow[-1]
        log.info("کندل بسته شد | قیمت %.8g | EMA%d=%.8g | EMA%d=%.8g | RSI=%.1f | ATR=%.8g",
                 closes[-1], cfg.ema_fast, fast[-1], cfg.ema_slow, slow[-1], r, a)

        if not self.state["position"]:
            if cross_up and r < cfg.rsi_max_buy:
                self._enter(last_price, a * cfg.atr_stop_mult)
            elif cross_up:
                log.info("سیگنال خرید بود ولی RSI=%.1f بالاتر از حد مجاز %.1f است", r, cfg.rsi_max_buy)
        elif cfg.exit_on_cross and cross_down:
            self._exit(last_price, "cross-down")

    def tick(self) -> None:
        cfg = self.cfg
        ohlcv = self.exchange.fetch_ohlcv(cfg.symbol, cfg.timeframe, limit=cfg.candle_limit)
        needed = max(cfg.ema_slow, cfg.rsi_len, cfg.atr_len) + 5
        if len(ohlcv) < needed:
            log.warning("کندل کافی نیست (%d از %d)", len(ohlcv), needed)
            return

        closed = ohlcv[:-1]          # کندل در حال تشکیل را کنار می‌گذاریم
        last_price = self._last_price()

        # بررسی حد ضرر / حد سود در هر پالس (نه فقط پایان کندل)
        pos = self.state["position"]
        if pos:
            if last_price <= pos["stop"]:
                self._exit(last_price, "stop-loss")
                return
            if last_price >= pos["take_profit"]:
                self._exit(last_price, "take-profit")
                return

        last_closed_ts = int(closed[-1][0])
        if last_closed_ts > int(self.state["last_candle_ts"]):
            self.state["last_candle_ts"] = last_closed_ts
            self._save_state()
            self._on_candle_closed(closed, last_price)

    def run(self) -> None:
        cfg = self.cfg
        log.info("شروع ربات | صرافی=%s | نماد=%s | تایم‌فریم=%s | حالت=%s | موجودی=%.2f %s",
                 cfg.exchange_id, cfg.symbol, cfg.timeframe,
                 "آزمایشی (dry-run)" if cfg.dry_run else "واقعی",
                 self._available_quote(), self.quote)
        while not self.stop_flag:
            try:
                self.tick()
            except ccxt.NetworkError as exc:
                log.warning("خطای شبکه: %s", exc)
            except ccxt.ExchangeError as exc:
                log.error("خطای صرافی: %s", exc)
            except Exception:
                log.exception("خطای پیش‌بینی‌نشده")

            deadline = time.time() + cfg.poll_seconds
            while time.time() < deadline and not self.stop_flag:
                time.sleep(min(1.0, max(0.0, deadline - time.time())))
        log.info("ربات متوقف شد")

def main() -> None:
    bot = Bot(Config())
        if _env_bool("ONCE", False):
        import report
        try:
            bot.tick()
        finally:
            report.write(bot)
        return
    signal.signal(signal.SIGINT, lambda *_: bot.stop())
    try:
        signal.signal(signal.SIGTERM, lambda *_: bot.stop())
    except (AttributeError, ValueError):
        pass
    bot.run()


if __name__ == "__main__":
    main()
