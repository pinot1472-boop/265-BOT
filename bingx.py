"""Cliente mínimo de la API de futuros USDT de BingX (swap v2). Firma HMAC-SHA256 del query string.
Los endpoints y nombres de campos son los de la documentación pública de BingX; verifícalos antes de operar en real."""
import hashlib
import hmac
import logging
import threading
import time
from datetime import datetime, timezone

import pandas as pd
import requests

import config

log = logging.getLogger("bingx")


class BingXError(Exception):
    pass


def to_df(rows, tf_ms):
    """Velas -> DataFrame (time, open, high, low, close, volume). Descarta la vela aún no cerrada."""
    if not rows:
        return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows)
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["time"] = pd.to_numeric(df["time"], errors="coerce").astype("int64")
    df = df.dropna(subset=["time", "open", "high", "low", "close"]).drop_duplicates("time")
    df = df.sort_values("time")
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    df = df[df["time"] + tf_ms <= now_ms]
    return df[["time", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


class BingX:
    def __init__(self):
        self.base = config.BINGX_BASE_URL
        self.key, self.secret = config.BINGX_API_KEY, config.BINGX_API_SECRET
        self._lock = threading.Lock()
        self._last = 0.0
        self._contracts = {}

    # ---------- bajo nivel
    def _throttle(self):
        with self._lock:
            gap = 1.0 / max(config.RATE_PER_SEC, 0.1)
            wait = self._last + gap - time.time()
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()

    def _request(self, method, path, params=None, signed=False):
        params = dict(params or {})
        self._throttle()
        headers = {}
        if signed:
            if not (self.key and self.secret):
                raise BingXError("faltan BINGX_API_KEY / BINGX_API_SECRET")
            params["timestamp"] = int(time.time() * 1000)
            qs = "&".join(f"{k}={params[k]}" for k in params)
            sig = hmac.new(self.secret.encode(), qs.encode(), hashlib.sha256).hexdigest()
            qs = f"{qs}&signature={sig}"
            headers["X-BX-APIKEY"] = self.key
            url = f"{self.base}{path}?{qs}"
            r = requests.request(method, url, headers=headers, timeout=20)
        else:
            url = f"{self.base}{path}"
            r = requests.request(method, url, params=params, headers=headers, timeout=20)
        try:
            body = r.json()
        except ValueError:
            raise BingXError(f"HTTP {r.status_code}: respuesta no JSON")
        if r.status_code != 200 or body.get("code", 0) != 0:
            raise BingXError(f"{body.get('code')}: {body.get('msg', r.text[:200])}")
        return body.get("data")

    # ---------- mercado
    def contracts(self):
        data = self._request("GET", "/openApi/swap/v2/quote/contracts") or []
        for c in data:
            self._contracts[c.get("symbol", "")] = c
        return data

    def _spec(self, sym):
        if sym not in self._contracts:
            self.contracts()
        return self._contracts.get(sym, {})

    def tickers(self):
        return self._request("GET", "/openApi/swap/v2/quote/ticker") or []

    def price(self, sym):
        d = self._request("GET", "/openApi/swap/v2/quote/price", {"symbol": sym}) or {}
        return float(d.get("price"))

    def klines(self, sym, tf, limit):
        data = self._request("GET", "/openApi/swap/v3/quote/klines", {"symbol": sym, "interval": tf, "limit": min(limit, 1440)}) or []
        return data

    def klines_hist(self, sym, tf, total):
        """Pagina hacia atrás hasta reunir `total` velas."""
        out, end = {}, None
        tf_ms = config.TF_SECONDS[tf] * 1000
        while len(out) < total:
            p = {"symbol": sym, "interval": tf, "limit": 1440}
            if end:
                p["endTime"] = end
            rows = self.klines(sym, tf, 1440) if not end else self._request("GET", "/openApi/swap/v3/quote/klines", p) or []
            if not rows:
                break
            new = 0
            for r in rows:
                t = int(r["time"])
                if t not in out:
                    out[t] = r
                    new += 1
            oldest = min(int(r["time"]) for r in rows)
            if new == 0 or (end and oldest >= end):
                break
            end = oldest - 1
            if end <= 0:
                break
        rows = [out[k] for k in sorted(out)]
        return rows[-total:] if len(rows) > total else rows

    # ---------- precisiones
    def _decimals(self, value):
        try:
            v = float(value)
        except (TypeError, ValueError):
            return 0
        if v <= 0:
            return 0
        s = f"{v:.12f}".rstrip("0")
        return len(s.split(".")[1]) if "." in s else 0

    def fmt_qty(self, sym, q):
        spec = self._spec(sym)
        dec = int(spec.get("quantityPrecision", self._decimals(spec.get("stepSize", 0.001))))
        step = 10 ** -dec
        return float(int(q / step + 1e-9) * step) if dec > 0 else float(int(q))

    def fmt_price(self, sym, p):
        spec = self._spec(sym)
        dec = int(spec.get("pricePrecision", self._decimals(spec.get("tickSize", 0.0001))))
        return round(float(p), dec)

    def min_qty(self, sym):
        spec = self._spec(sym)
        return float(spec.get("tradeMinQuantity", spec.get("minQty", 0)) or 0)

    # ---------- cuenta
    def set_hedge(self):
        try:
            self._request("POST", "/openApi/swap/v1/positionSide/dual", {"dualSidePosition": "true"}, signed=True)
        except BingXError as e:
            if "already" not in str(e).lower():
                raise

    def prepare_symbol(self, sym, lev):
        for side in ("LONG", "SHORT"):
            try:
                self._request("POST", "/openApi/swap/v2/trade/leverage",
                              {"symbol": sym, "side": side, "leverage": int(lev)}, signed=True)
            except BingXError as e:
                log.warning("leverage %s %s: %s", sym, side, e)

    def equity(self):
        d = self._request("GET", "/openApi/swap/v2/user/balance", signed=True) or {}
        b = d.get("balance", d) if isinstance(d, dict) else {}
        eq = float(b.get("equity") or b.get("balance") or 0)
        avail = float(b.get("availableMargin") or b.get("available") or eq)
        return eq, avail

    def positions(self, sym=None):
        p = {"symbol": sym} if sym else {}
        return self._request("GET", "/openApi/swap/v2/user/positions", p, signed=True) or []

    # ---------- órdenes
    def order(self, symbol, side, pos_side, otype, qty, stop_price=None):
        p = {"symbol": symbol, "side": side, "positionSide": pos_side, "type": otype, "quantity": qty}
        if stop_price is not None:
            p["stopPrice"] = stop_price
            p["workingType"] = "MARK_PRICE"
        d = self._request("POST", "/openApi/swap/v2/trade/order", p, signed=True) or {}
        o = d.get("order", d)
        return str(o.get("orderId"))

    def get_order(self, sym, oid):
        d = self._request("GET", "/openApi/swap/v2/trade/order", {"symbol": sym, "orderId": oid}, signed=True) or {}
        return d.get("order", d)

    def cancel(self, sym, oid):
        if not oid:
            return
        try:
            self._request("DELETE", "/openApi/swap/v2/trade/order", {"symbol": sym, "orderId": oid}, signed=True)
        except BingXError as e:
            log.warning("cancel %s %s: %s", sym, oid, e)

    def cancel_all(self, sym):
        try:
            self._request("DELETE", "/openApi/swap/v2/trade/allOpenOrders", {"symbol": sym}, signed=True)
        except BingXError as e:
            log.warning("cancel_all %s: %s", sym, e)
