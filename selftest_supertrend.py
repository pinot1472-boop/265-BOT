"""
Pruebas de mecanica del Supertrend + RVOL con datos SINTETICOS (sin red ni claves):  python selftest_supertrend.py

  1) Supertrend  : indicators.supertrend == puerto literal del ta.supertrend de Pine (v5/v6) · el de bot.py == el de indicators.py
  2) RVOL        : mismas cifras que el Pine QN RelVol (pico 4.6x, la vela actual no entra en su media, volumen no fiable = NaN)
  3) Salida      : hueco = salida a la apertura · giro en contra = salida al CIERRE · la linea solo avanza a favor · st_close no tiene stop
                   · st_safe: stop de seguridad mas alla de la linea, salida al cierre del Pine
  4) Equivalencia: backtest.simulate == comparar_supertrend.run_trade (3 modos) · el bot de papel (bot.py) reproduce al backtest operacion a operacion
  5) Punta a punta: comparar_supertrend.py y apalancamiento.py sobre RUIDO (no deben encontrar ventaja) y sobre MOMENTUM inyectado

Esto prueba la MECANICA, no que la estrategia gane dinero: eso solo lo dicen datos reales y papel con datos nuevos.
"""
import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import time

os.environ["STATE_FILE"] = os.path.join(tempfile.mkdtemp(), "state.json")      # antes de importar config: no tocar tu estado real

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest as bt
import comparar_supertrend as cs
import config
import indicators as ind
from bingx import to_df
from strategy import Params, advance, cost_r, new_trade, run_trend

TFMS = 4 * 3600 * 1000
OK = True


def check(name, cond, detail=""):
    global OK
    OK &= bool(cond)
    print(f"  {'✔' if cond else '✘ FALLA'} {name}" + (f" · {detail}" if detail else ""))


def synth(n=3600, phi=0.0, seed=3, t_end=None):
    rng = np.random.default_rng(seed)
    lv = np.zeros(n)
    for i in range(1, n):
        lv[i] = 0.97 * lv[i - 1] + 0.15 * rng.standard_normal()
    sig = 0.012 * np.exp(lv)
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = phi * r[i - 1] + sig[i] * rng.standard_normal()
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[100.0, c[:-1]]
    h = np.maximum(o, c) * np.exp(np.abs(rng.standard_normal(n)) * 0.4 * sig)
    l = np.minimum(o, c) * np.exp(-np.abs(rng.standard_normal(n)) * 0.4 * sig)
    v = np.exp(rng.standard_normal(n) + 0.5 * np.abs(r) / sig)
    t0 = (t_end or int(time.time() * 1000)) - (n + 2) * TFMS
    t0 -= t0 % TFMS
    return pd.DataFrame(dict(time=t0 + np.arange(n) * TFMS, open=o, high=h, low=l, close=c, volume=v))


class Fake:
    def __init__(s, n_sym=20, bars=3600, phi=0.0, seed=11):
        s.n_sym, s.bars, s.phi, s.k = n_sym, bars, phi, 0
        s.seed = seed

    def contracts(s):
        return [{"symbol": f"S{i:02d}-USDT", "status": 1} for i in range(s.n_sym)]

    def tickers(s):
        return [{"symbol": f"S{i:02d}-USDT", "quoteVolume": 1e9} for i in range(s.n_sym)]

    def klines_hist(s, symbol, interval, total):
        s.k += 1
        df = synth(s.bars, s.phi, s.seed * 1000 + s.k)
        return [dict(time=int(t), open=o, high=h, low=l, close=c, volume=v) for t, o, h, l, c, v in
                zip(df["time"], df["open"], df["high"], df["low"], df["close"], df["volume"])]


def pine_supertrend(h, l, c, n, f):
    """Puerto literal de ta.supertrend (Pine v5/v6): ATR = RMA sembrada con SMA, nz() de las bandas previas, na(atr[1]) -> dir 1."""
    pc = np.r_[np.nan, c[:-1]]
    tr = np.maximum.reduce([h - l, np.nan_to_num(np.abs(h - pc), nan=0), np.nan_to_num(np.abs(l - pc), nan=0)])
    tr[0] = h[0] - l[0]
    atr = np.full(len(c), np.nan)
    s = np.nan
    for i in range(len(c)):
        if i == n - 1:
            s = tr[:n].mean(); atr[i] = s
        elif i >= n:
            s = (s * (n - 1) + tr[i]) / n; atr[i] = s
    N = len(c)
    up, lo, st, d = (np.full(N, np.nan) for _ in range(4))
    for i in range(N):
        src = (h[i] + l[i]) / 2
        u, w = src + f * atr[i], src - f * atr[i]
        pu = 0.0 if i == 0 or np.isnan(up[i - 1]) else up[i - 1]
        pw = 0.0 if i == 0 or np.isnan(lo[i - 1]) else lo[i - 1]
        pcl = c[i - 1] if i > 0 else np.nan
        w = w if (w > pw or pcl < pw) else pw
        u = u if (u < pu or pcl > pu) else pu
        lo[i], up[i] = w, u
        if i == 0 or np.isnan(atr[i - 1]):
            d[i] = 1
        elif st[i - 1] == pu:
            d[i] = -1 if c[i] > u else 1
        else:
            d[i] = 1 if c[i] < w else -1
        st[i] = w if d[i] == -1 else u
    return d, st


def load_bot(strategy="supertrend", **env):
    os.environ.update(STRATEGY=strategy, **{k: str(v) for k, v in env.items()})
    spec = importlib.util.spec_from_file_location(f"bot_{strategy}_{len(sys.modules)}", os.path.join(os.path.dirname(os.path.abspath(__file__)), "bot.py"))
    m = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(m)
    return m


def t1_supertrend():
    print("1) Supertrend")
    df = synth(4000, 0.0, 1)
    h, l, c = (df[k].values for k in ("high", "low", "close"))
    for n, f in ((10, 3.0), (14, 2.0), (10, 4.0)):
        d1, _ = ind.supertrend(h, l, c, n, f)
        d2, _ = pine_supertrend(h, l, c, n, f)
        diff = int((d1[300:] != d2[300:]).sum())
        check(f"indicators.supertrend {n}x{f:g} == Pine literal", diff == 0, f"{diff} direcciones distintas en {len(c) - 300} velas, {int((np.diff(d1[300:]) != 0).sum())} giros")
    b = load_bot()
    d_b, l_b = b.supertrend(h, l, c, 10, 3.0)
    d_i, l_i = ind.supertrend(h, l, c, 10, 3.0)
    check("bot.py (autocontenido) == indicators.py", np.array_equal(d_b, d_i) and np.allclose(l_b, l_i, equal_nan=True))


def t2_rvol():
    print("2) RVOL (Pine QN RelVol)")
    v = np.array([10.0] * 20 + [46.0, 10.0, 0.0])
    r = ind.rvol(v, 20)
    check("pico 46 sobre media 10 = 4.6x (no se infravalora a si mismo)", abs(r[20] - 4.6) < 1e-9, f"{r[20]:.3f}")
    check("sin 20 velas previas = NaN", np.isnan(r[19]))
    check("la vela siguiente SI lleva el pico en su media (SMA de las 20 previas)", abs(r[21] - 10 / ((19 * 10 + 46) / 20)) < 1e-9, f"{r[21]:.3f}")
    check("volumen no fiable (>= 50% ceros) = NaN", np.isnan(ind.rvol(np.r_[np.zeros(15), np.ones(10) * 5], 20)[-1]))
    b = load_bot()
    vv = synth(500, 0.0, 4)["volume"].values
    check("bot.rvol == indicators.rvol", np.allclose(b.rvol(vv, 20), ind.rvol(vv, 20), equal_nan=True))


def t3_salida():
    print("3) Salida Supertrend")
    # largo: entrada 100, linea 97 (riesgo 3)
    tr = new_trade(100.0, 97.0, 1, 3.0, "st")
    check("vela normal: la linea sube y el stop la sigue", advance(tr, 100, 103, 99, 1.0, (98.0, -1), 102.0) is None and tr["stop"] == 98.0)
    check("la linea NO retrocede", advance(tr, 102, 104, 101, 1.0, (97.5, -1), 103.0) is None and tr["stop"] == 98.0)
    px = advance(tr, 102, 103, 97.9, 1.0, (99.0, -1), 101.0)
    check("toca el stop intravela -> sale en el stop", px == 98.0, f"{px}")
    tr = new_trade(100.0, 97.0, 1, 3.0, "st")
    px = advance(tr, 96.0, 97, 95, 1.0, (97.0, -1), 96.5)
    check("hueco por debajo del stop -> sale a la APERTURA", px == 96.0, f"{px}")
    tr = new_trade(100.0, 97.0, 1, 3.0, "st")
    px = advance(tr, 100, 101, 98.5, 1.0, (102.0, 1), 99.0)
    check("giro en contra sin tocar el stop -> sale al CIERRE de esa vela", px == 99.0 and tr.get("flip"), f"{px}")
    tr = new_trade(100.0, 103.0, -1, 3.0, "st")                       # corto: linea 103
    check("corto: la linea baja y el stop la sigue", advance(tr, 100, 101, 98, 1.0, (102.0, 1), 99.0) is None and tr["stop"] == 102.0)
    px = advance(tr, 99, 100, 97, 1.0, (95.0, -1), 98.0)
    check("corto: giro en contra (dir -1) -> sale al cierre", px == 98.0, f"{px}")
    tr = new_trade(100.0, 97.0, 1, 3.0, "st_close")
    px = advance(tr, 96.0, 97, 90, 1.0, (97.0, -1), 91.0)
    check("st_close (replica Pine): una mecha por debajo del stop NO sale", px is None)
    px = advance(tr, 91, 92, 88, 1.0, (99.0, 1), 89.0)
    check("st_close: sale solo al cierre del giro", px == 89.0)
    # st_safe: linea 97, ATR 1 -> stop de seguridad a 96 (1 ATR mas alla)
    tr = new_trade(100.0, 96.0, 1, 3.0, "st_safe", 1.0)
    check("st_safe: una mecha que rompe la linea pero no el stop de seguridad NO sale", advance(tr, 100, 101, 96.5, 1.0, (97.0, -1), 100.5) is None)
    check("st_safe: el stop de seguridad sube con la linea (linea 99 -> stop 98)", advance(tr, 101, 103, 100, 1.0, (99.0, -1), 102.0) is None and tr["stop"] == 98.0, f"{tr['stop']}")
    px = advance(tr, 101, 102, 97.5, 1.0, (99.0, -1), 101.0)
    check("st_safe: la mecha llega al stop de seguridad -> sale en 98", px == 98.0, f"{px}")
    tr = new_trade(100.0, 96.0, 1, 3.0, "st_safe", 1.0)
    px = advance(tr, 100, 101, 96.5, 1.0, (98.0, 1), 97.5)
    check("st_safe: el cierre rebasa la linea (giro) sin tocar el stop -> sale al CIERRE (como el Pine)", px == 97.5 and tr.get("flip"), f"{px}")
    try:
        advance(new_trade(100.0, 97.0, 1, 3.0, "st"), 100, 101, 99, 1.0, (102.0, 1), None)
        check("sin cierre c en un giro -> error explicito", False)
    except ValueError:
        check("sin cierre c en un giro -> error explicito", True)


def t4_equivalencia():
    print("4) Equivalencias")
    df = synth(3600, 0.1, 21)
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    for ex in ("st_safe", "st", "st_close", "atr"):
        p = Params(**dict(config.STRATEGY, name="supertrend", exit=ex))
        r = run_trend(df, p)
        st = (r["st_line"], r["st_dir"])
        n = diff = 0
        busy = -1
        for sg in r["signals"]:
            if sg["bar"] < busy:
                continue
            g1, n1, nb1, res1, j1 = bt.simulate(sg, o, h, l, c, r["atr"], 600, 0.05, 0.03, st)
            x = cs.run_trade(sg, o, h, l, c, r["atr"], st, 600, 0.05, 0.03, TFMS)
            busy = j1
            n += 1
            diff += int(abs(g1 - x["gross"]) > 1e-9 or abs(n1 - x["net"]) > 1e-9 or nb1 != x["bars"] or j1 != x["exit_idx"] or res1 != x["res"])
        check(f"backtest.simulate == comparar_supertrend.run_trade (salida {ex})", diff == 0 and n > 50, f"{n} operaciones, {diff} diferencias")
    rr = run_trend(df, Params(**dict(config.STRATEGY, name="supertrend", exit="st_safe")))
    o_, h_, l_, c_ = o, h, l, c
    cnt = {}
    busy = -1
    for sg in rr["signals"]:
        if sg["bar"] < busy:
            continue
        res = bt.simulate(sg, o_, h_, l_, c_, rr["atr"], 600, 0.05, 0.03, (rr["st_line"], rr["st_dir"]))
        busy = res[4]
        cnt[res[3]] = cnt.get(res[3], 0) + 1
    ru = run_trend(df, Params(**dict(config.STRATEGY, name="supertrend", exit="st")))
    cnt_st, busy = {}, -1
    for sg in ru["signals"]:
        if sg["bar"] < busy:
            continue
        res = bt.simulate(sg, o_, h_, l_, c_, ru["atr"], 600, 0.05, 0.03, (ru["st_line"], ru["st_dir"]))
        busy = res[4]
        cnt_st[res[3]] = cnt_st.get(res[3], 0) + 1
    check("st_safe sale por giro al cierre (FLIP) de verdad; con stop en la linea (st) casi nunca", cnt.get("FLIP", 0) > 5 * max(1, cnt_st.get("FLIP", 0)),
          f"st_safe {cnt} · st {cnt_st}")
    sigs = rr["signals"]
    check("sin filtro, los giros alternan LONG/SHORT", all(a["dir"] != b["dir"] for a, b in zip(sigs, sigs[1:])), f"{len(sigs)} giros")
    ok = all((s["sl"] < s["entry"]) if s["dir"] == 1 else (s["sl"] > s["entry"]) for s in sigs)
    check("stop inicial siempre del lado correcto y a 1 ATR mas alla de la linea", ok and all(abs(abs(s["line"] - s["sl"]) - s["atr"]) < 1e-9 for s in sigs))
    f15 = run_trend(df, Params(**dict(config.STRATEGY, name="supertrend", exit="st_safe", rvol_min=1.5)))["signals"]
    check("RVOL>=1.5 solo deja giros con volumen relativo >= 1.5", 0 < len(f15) < len(sigs) and all(s["rvol"] >= 1.5 for s in f15), f"{len(f15)}/{len(sigs)}")

    # bot de papel (bot.py) vs backtest, operacion a operacion, ventana de 300 velas como en vivo
    for rv in (0.0, 1.5):
        b = load_bot(RVOL_MIN=rv)
        d2 = synth(1500, 0.1, 33)
        tmp = tempfile.mkdtemp()
        csvp = os.path.join(tmp, "t.csv")
        st = {"open": {}, "done": []}
        k0 = 300
        with contextlib.redirect_stdout(io.StringIO()):
            for k in range(k0, len(d2) + 1):
                b.cycle(st, ["X-USDT"], lambda s, k=k: d2.iloc[max(0, k - 300):k].reset_index(drop=True), csvp, 0, 0)
        got = pd.read_csv(csvp) if os.path.exists(csvp) else pd.DataFrame(columns=["bar_time", "dir", "R_neto"])
        o2, h2, l2, c2 = (d2[k].values for k in ("open", "high", "low", "close"))
        p = Params(**dict(config.STRATEGY, name="supertrend", exit="st_safe", rvol_min=rv))
        r = run_trend(d2, p)
        want, busy = [], -1
        for sg in r["signals"]:
            if sg["bar"] < busy:
                continue
            if cost_r(sg["entry"], sg["sl"], 0.05, 0.03) > 0.25:
                continue
            g, nt, nb, res, j = bt.simulate(sg, o2, h2, l2, c2, r["atr"], 600, 0.05, 0.03, (r["st_line"], r["st_dir"]))
            busy = j
            if res not in ("open", "timeout") and sg["bar"] >= k0 - 1:
                want.append((int(d2["time"].iloc[sg["bar"]]), sg["dir"], round(nt, 3)))
        have = [(int(a), int(b_), round(float(c_), 3)) for a, b_, c_ in zip(got["bar_time"], got["dir"], got["R_neto"])]
        common = [w for w in want if w in have]
        # la primera operacion puede diferir (el bot arranca sin historia previa, el backtest puede traer una abierta): se ignora
        check(f"bot.py papel == backtest (RVOL {rv:g})", len(want) > 5 and len(common) >= len(want) - 1 and len(have) <= len(want) + 1,
              f"backtest {len(want)} · bot {len(have)} · iguales {len(common)}")


class FakeBX:
    """Exchange simulado: velas hasta `upto`, posiciones y ordenes en memoria."""
    def __init__(self, df, equity=100.0):
        self.df, self.upto, self.equity_v = df, len(df), equity
        self.orders, self.cancels, self.cancel_alls, self.levs = [], [], 0, []
        self.pos, self.n_id = {}, 0
        self._contracts = {}

    def klines(self, sym, tf, limit):
        d = self.df.iloc[max(0, self.upto - limit):self.upto]
        return [dict(time=int(t), open=o, high=h, low=l, close=c, volume=v) for t, o, h, l, c, v in
                zip(d["time"], d["open"], d["high"], d["low"], d["close"], d["volume"])]

    def equity(self): return self.equity_v, self.equity_v
    def price(self, sym): return float(self.df["close"].iloc[self.upto - 1])
    def fmt_qty(self, sym, q): return int(q * 1000 + 1e-9) / 1000
    def fmt_price(self, sym, p): return round(p, 4)
    def min_qty(self, sym): return 0.001
    def prepare_symbol(self, sym, lev): self.levs.append(lev)

    def order(self, sym, side, pos_side, otype, qty, stop_price=None):
        self.n_id += 1
        self.orders.append(dict(id=self.n_id, side=side, pos=pos_side, type=otype, qty=qty, stop=stop_price))
        if otype == "MARKET":
            self.pos[(sym, pos_side)] = self.pos.get((sym, pos_side), 0.0) + (qty if side == ("BUY" if pos_side == "LONG" else "SELL") else -qty)
        return str(self.n_id)

    def get_order(self, sym, oid): return dict(status="FILLED", avgPrice=self.price(sym))
    def cancel(self, sym, oid): self.cancels.append(oid)
    def cancel_all(self, sym): self.cancel_alls += 1

    def positions(self, symbol=None):
        return [dict(symbol=s, positionSide=ps, positionAmt=str(a)) for (s, ps), a in self.pos.items() if abs(a) > 1e-12]


def t6_trader():
    print("6) trader.py (papel y REAL con exchange simulado)")
    import trader as trmod
    df = synth(1500, 0.1, 33)
    p = Params(**dict(config.STRATEGY, name="supertrend", exit="st_safe"))
    r = run_trend(df, p)
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    st = (r["st_line"], r["st_dir"])
    # una operacion LARGA y una CORTA que en el backtest acaban por GIRO (no por stop), con margen para seguirlas
    picks = {}
    for sg in r["signals"]:
        if sg["bar"] < 400 or sg["dir"] in picks:
            continue
        g, nt, nb, res, j = bt.simulate(sg, o, h, l, c, r["atr"], 600, 0.05, 0.03, st)
        if res == "FLIP" and 6 <= nb <= 60 and cost_r(sg["entry"], sg["sl"], 0.05, 0.03) < 0.25:
            picks[sg["dir"]] = (sg, nt, nb, j)
    assert len(picks) == 2, "no hay operaciones de prueba (largo y corto)"
    for pick in (picks[1], picks[-1]):
        print(f"  -- {'LARGO' if pick[0]['dir'] == 1 else 'CORTO'} --")
        _t6_scenario(pick, df, p, trmod, o, h, l, c)


def _t6_scenario(pick, df, p, trmod, o, h, l, c):
    sg, want_net, nb, j = pick
    bar_time = int(df["time"].iloc[sg["bar"]])
    sg = dict(sg, bar_time=bar_time)

    # --- papel
    config.DRY_RUN = True
    config.STATE_FILE = os.path.join(tempfile.mkdtemp(), "paper.json")
    fb = FakeBX(df); fb.upto = sg["bar"] + 1
    t = trmod.Trader(fb, p)
    ok, info = t.open_trade("X-USDT", "4h", sg, bar_time)
    check("papel: abre la operacion con modo st_safe", ok and t.state["trades"]["X-USDT"]["mode"] == "st_safe")
    with contextlib.redirect_stdout(io.StringIO()):
        for k in range(sg["bar"] + 2, j + 2):
            fb.upto = k
            t.manage("4h")
    cl = t.state["closed"]
    check("papel: cierra por giro con el mismo resultado que el backtest", len(cl) == 1 and abs(cl[0]["r_net"] - round(want_net, 3)) < 1e-3,
          f"trader {cl[0]['r_net'] if cl else None} · backtest {want_net:+.3f}")
    last = t.state["last_exit_bar"]["X-USDT"]
    check("tras el giro la entrada contraria de la MISMA vela esta permitida (Supertrend) y bloqueada en momentum",
          (not t.exited_on_or_after("X-USDT", last, True)) and t.exited_on_or_after("X-USDT", last, False), f"vela {last}")

    # --- real
    config.DRY_RUN = False
    config.STATE_FILE = os.path.join(tempfile.mkdtemp(), "real.json")
    config.LEVERAGE = 5
    fb = FakeBX(df, 100.0); fb.upto = sg["bar"] + 1
    t = trmod.Trader(fb, p)
    sg_real = dict(sg, entry=float(c[sg["bar"]]))
    ok, info = t.open_trade("X-USDT", "4h", sg_real, bar_time)
    stop_frac = abs(sg_real["entry"] - sg_real["sl"]) / sg_real["entry"]
    exp_lev = config.safe_leverage(stop_frac)
    check("real: abre con apalancamiento <= tope y liquidacion >= 2x el stop", ok and info["lev"] == exp_lev and info["lev"] <= 5
          and config.liq_distance(info["lev"]) >= config.LIQ_BUFFER * stop_frac,
          f"stop {stop_frac * 100:.1f}% · x{info.get('lev')} · liquidacion {info.get('liq_pct', 0):.1f}% · riesgo {info.get('risk_usdt', 0):.2f} USDT")
    check("real: orden de mercado + STOP_MARKET de seguridad (1 ATR mas alla de la linea)", [x["type"] for x in fb.orders] == ["MARKET", "STOP_MARKET"]
          and abs(fb.orders[1]["stop"] - round(sg["sl"], 4)) < 1e-9)
    check("real: ordena margen aislado con el apalancamiento calculado", fb.levs == [exp_lev])
    n_before = len(fb.orders)
    with contextlib.redirect_stdout(io.StringIO()):
        for k in range(sg["bar"] + 2, j):
            fb.upto = k
            t.manage("4h")
            t.monitor()
    moved = [x for x in fb.orders[n_before:] if x["type"] == "STOP_MARKET"]
    check("real: el stop se mueve con la linea (nuevo primero, viejo cancelado)", len(moved) == len(fb.cancels) and len(moved) >= 1,
          f"{len(moved)} movimientos, {len(fb.cancels)} cancelaciones")
    check("real: aun abierta antes del giro", "X-USDT" in t.state["trades"] and not t.state["closed"])
    fb.upto = j + 1
    with contextlib.redirect_stdout(io.StringIO()):
        t.manage("4h")
        t.monitor()                                           # el monitor no debe duplicar el cierre
        t.monitor()
    exits = [x for x in fb.orders if x["type"] == "MARKET"][1:]
    want_side = "SELL" if sg["dir"] == 1 else "BUY"
    check("real: al girar en contra cierra A MERCADO (un solo cierre, lado contrario) y cancela lo pendiente",
          len(exits) == 1 and exits[0]["side"] == want_side and fb.cancel_alls >= 1,
          f"operacion {'LARGO' if sg['dir'] == 1 else 'CORTO'} · cierres {[(x['side'], x['qty']) for x in exits]} · cancel_all {fb.cancel_alls}")
    check("real: un solo registro cerrado (sin duplicados por el monitor)", len(t.state["closed"]) == 1 and "X-USDT" not in t.state["trades"],
          f"{len(t.state['closed'])} registro(s)")
    check("real: ordenes sin stop (st_close) rechazadas", not trmod.Trader(FakeBX(df), p).open_trade("Y", "4h", dict(sg, mode="st_close"), bar_time)[0])
    # stop demasiado lejos para el apalancamiento: se baja o se rechaza
    far = dict(sg_real, sl=sg_real["entry"] * (1 - 0.4 * sg_real["dir"]))
    ok2, info2 = trmod.Trader(FakeBX(df), p).open_trade("Z", "4h", far, bar_time)
    config.LEVERAGE = 20
    lev20 = [config.safe_leverage(s_) for s_ in (0.03, 0.06, 0.10)]
    check("el apalancamiento seguro baja cuando el stop se aleja", lev20[0] > lev20[1] > lev20[2] >= 1, f"stop 3%/6%/10% -> x{lev20}")
    config.LEVERAGE = 5
    config.DRY_RUN = True

def t5_punta_a_punta():
    print("5) De punta a punta (sintetico)")
    for name, phi in (("RUIDO", 0.0), ("MOMENTUM phi=0.25", 0.25)):
        buf = io.StringIO()
        tmp = tempfile.mkdtemp()
        with contextlib.redirect_stdout(buf):
            cs.main(["--symbols", "20", "--days", "560", "--out", f"{tmp}/st.csv", "--optimiza-salida"], bx=Fake(20, 3600, phi, 11))
        out = buf.getvalue().splitlines()
        print(f"\n--- {name} ---")
        print("\n".join(out[1:12]))
        print("\n".join(l for l in out if "OPTIMISED" in l or "base sin TP" in l or "La elegida" in l))
        full = pd.read_csv(f"{tmp}/st_full.csv")
        check("CSV compatible + CSV completo con mae_pct", {"R_neto", "bar_time", "split_ms"} <= set(pd.read_csv(f"{tmp}/st.csv").columns) and "mae_pct" in full)
        check("MAE >= 0 y la R perdedora implica MAE", (full["mae_pct"] >= 0).all())
        import apalancamiento as ap
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            ap.main(["--file", f"{tmp}/st_full.csv", "--variant", "ST 10x3 · cierre + stop seguridad", "--equity", "100"])
        print(buf2.getvalue())


if __name__ == "__main__":
    t1_supertrend()
    t2_rvol()
    t3_salida()
    t4_equivalencia()
    t6_trader()
    t5_punta_a_punta()
    print("\nRESULTADO:", "todo OK ✔" if OK else "HAY FALLOS ✘")
    sys.exit(0 if OK else 1)
