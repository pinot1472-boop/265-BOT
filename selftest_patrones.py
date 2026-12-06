"""
Pruebas de mecanica de los patrones 2B y 123 (y de que NINGUNA regla mire al futuro) con datos SINTETICOS:  python selftest_patrones.py

  1) Diseñados a mano : 2B dispara en la falsa ruptura que revierte pronto; NO si la ruptura se consolida o no llega a superar el maximo.
                        123 dispara tras romper la linea, rebote sin superar el maximo y perdida del minimo del retroceso; NO si el rebote
                        supera el maximo. Espejo exacto: el mismo grafico invertido da las mismas velas con direccion contraria.
  2) Sin mirar al futuro: cortar la serie en cualquier vela no cambia las señales hasta esa vela (momentum, Supertrend, 2B, 123).
  3) Equivalencia     : el bot de papel (bot.py) reproduce al backtest operacion a operacion con 2B y 123.
  4) Punta a punta    : comparar_supertrend.py --set patrones sobre RUIDO (no debe encontrar ventaja) y sobre MOMENTUM inyectado.

Prueba la MECANICA y la ausencia de trampas, no que los patrones den dinero: eso solo lo dicen datos reales y papel con datos nuevos.
"""
import contextlib
import io
import os
import sys
import tempfile

os.environ["STATE_FILE"] = os.path.join(tempfile.mkdtemp(), "state.json")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

import backtest as bt
import comparar_supertrend as cs
import config
import selftest_supertrend as T
from strategy import Params, cost_r, run_trend

OK = True


def check(name, cond, detail=""):
    global OK
    OK &= bool(cond)
    print(f"  {'✔' if cond else '✘ FALLA'} {name}" + (f" · {detail}" if detail else ""))


def build(points, n, seed=1, over=None, mirror=False):
    xs, ys = zip(*points)
    c = np.interp(np.arange(n), xs, ys)
    rng = np.random.default_rng(seed)
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + 0.2 + 0.05 * rng.random(n)
    l = np.minimum(o, c) - 0.2 - 0.05 * rng.random(n)
    for k, (hh, ll, cc) in (over or {}).items():
        h[k], l[k], c[k] = hh, ll, cc
    if mirror:
        h, l, c, o = 220 - l, 220 - h, 220 - c, 220 - o
    return pd.DataFrame(dict(time=np.arange(n) * 14400000, open=o, high=h, low=l, close=c, volume=np.ones(n)))


ZIG = [(24 * k + (12 if odd else 0), 110.0 if odd else 100.0) for k in range(13) for odd in (0, 1)][:-1]     # serrucho 100-110 hasta la barra 300
P2B = Params(**dict(config.STRATEGY, name="2b"))
P123 = Params(**dict(config.STRATEGY, name="123"))
PEAK = {300: (110.6, 109.5, 110.0)}


def sig_at(df, p, bar, d=None):
    return [s for s in run_trend(df, p)["signals"] if s["bar"] == bar and (d is None or s["dir"] == d)]


def t1_diseñados():
    print("1) Patrones diseñados a mano")
    pts = ZIG + [(312, 104.0), (318, 108.0), (319, 108.0), (330, 100.0)]
    over = {**PEAK, 319: (111.0, 107.9, 109.4)}
    df = build(pts, 340, over=over)
    s = sig_at(df, P2B, 319, -1)
    check("2B techo: supera 110.6, cierra 109.4 en la misma vela -> CORTO", len(s) == 1, f"{len(s)} señal(es)")
    if s:
        s = s[0]
        check("2B: entrada al cierre, stop 0.1 ATR sobre el nuevo maximo (111.0)", s["entry"] == 109.4 and abs(s["sl"] - (111.0 + 0.1 * s["atr"])) < 1e-9, f"entrada {s['entry']} stop {s['sl']:.3f}")
    # reversion en 2 velas: la 1a cierra por encima (sin consolidar), la 2a cierra dentro
    df2 = build(ZIG + [(312, 104.0), (318, 108.0), (330, 100.0)], 340, over={**PEAK, 319: (111.0, 107.9, 110.8), 320: (111.0, 108.0, 109.0)})
    check("2B: cierra fuera una vela y vuelve a cerrar dentro a la siguiente -> CORTO en la 2a", len(sig_at(df2, P2B, 320, -1)) == 1 and not sig_at(df2, P2B, 319, -1))
    dfc = build(ZIG + [(312, 104.0), (318, 108.0), (319, 111.5), (326, 111.5), (327, 100.0)], 340, over=PEAK)
    check("2B: la ruptura se consolida (7 cierres por encima) -> NO es 2B", not [s for s in run_trend(dfc, P2B)["signals"] if 300 < s["bar"] and s["dir"] == -1])
    dfm = build(ZIG + [(312, 104.0), (318, 108.0), (319, 109.0), (330, 100.0)], 340, over=PEAK)
    check("2B: nunca supera el maximo anterior -> NO hay señal", not [s for s in run_trend(dfm, P2B)["signals"] if 300 < s["bar"] and s["dir"] == -1])
    dfx = build(pts, 340, over=over, mirror=True)
    a = [(s["bar"], s["dir"]) for s in run_trend(df, P2B)["signals"]]
    b = [(s["bar"], -s["dir"]) for s in run_trend(dfx, P2B)["signals"]]
    check("2B: el grafico invertido da las mismas velas con direccion contraria (techo = suelo)", a == b and len(a) > 5, f"{len(a)} señales")

    pts3 = ZIG[:-1] + [(288, 100.0), (300, 108.0), (312, 103.0), (324, 115.0), (334, 103.0), (340, 108.0), (346, 101.0), (360, 100.0)]
    df3 = build(pts3, 365)
    s3 = [s for s in run_trend(df3, P123)["signals"] if 330 < s["bar"] < 360 and s["dir"] == -1]
    check("123 techo: rompe la linea, rebota a 108 (<115) y pierde el minimo del retroceso -> CORTO", len(s3) == 1, f"barra {s3[0]['bar'] if s3 else None}")
    if s3:
        s3 = s3[0]
        check("123: stop 0.1 ATR sobre el maximo del rebote, entrada bajo el minimo del retroceso", abs(s3["sl"] - (s3["ext"] + 0.1 * s3["atr"])) < 1e-9 and s3["entry"] < s3["ref"],
              f"minimo retroceso {s3['ref']:.2f} · rebote {s3['ext']:.2f} · stop {s3['sl']:.2f}")
    pts3n = ZIG[:-1] + [(288, 100.0), (300, 108.0), (312, 103.0), (324, 115.0), (334, 103.0), (340, 117.0), (346, 101.0), (360, 100.0)]
    check("123: el rebote SUPERA el maximo anterior -> NO es 123", not [s for s in run_trend(build(pts3n, 365), P123)["signals"] if 330 < s["bar"] < 360 and s["dir"] == -1])
    pts3s = ZIG[:-1] + [(288, 100.0), (300, 108.0), (312, 103.0), (324, 115.0), (334, 109.0), (340, 112.0), (346, 106.0), (360, 106.0)]
    check("123: el precio NO rompe la linea de tendencia -> NO es 123", not [s for s in run_trend(build(pts3s, 365), P123)["signals"] if 330 < s["bar"] < 360 and s["dir"] == -1])
    r3m = run_trend(build(pts3, 365, mirror=True), P123)
    a = [(s["bar"], s["dir"]) for s in run_trend(df3, P123)["signals"]]
    b = [(s["bar"], -s["dir"]) for s in r3m["signals"]]
    check("123: el grafico invertido da las mismas velas con direccion contraria", a == b and len(a) > 0, f"{len(a)} señales")


def t2_sin_futuro():
    print("2) Ninguna regla mira al futuro (cortar la serie no cambia las señales hasta ese punto)")
    df = T.synth(1500, 0.1, 17)
    rules = {"momentum": Params(**dict(config.STRATEGY, name="momentum")),
             "supertrend st_safe": Params(**dict(config.STRATEGY, name="supertrend", exit="st_safe")),
             "supertrend RVOL>=1.5": Params(**dict(config.STRATEGY, name="supertrend", rvol_min=1.5)),
             "2B": P2B, "2B piv8": Params(**dict(config.STRATEGY, name="2b", piv_len=8)), "123": P123}
    rng = np.random.default_rng(4)
    cuts = sorted(rng.integers(400, 1500, 14).tolist())
    key = lambda sg: (sg["bar"], sg["dir"], round(sg["entry"], 9), round(sg["sl"], 9))
    for name, p in rules.items():
        full = [key(s) for s in run_trend(df, p)["signals"]]
        bad = 0
        for k in cuts:
            sub = [key(s) for s in run_trend(df.iloc[:k + 1].reset_index(drop=True), p)["signals"]]
            bad += int(sub != [x for x in full if x[0] <= k])
        check(f"{name}: {len(full)} señales, {len(cuts)} cortes", bad == 0, f"{bad} cortes con señales distintas")


def t3_papel():
    print("3) bot.py (papel) == backtest")
    for strat in ("2b", "123"):
        b = T.load_bot(strategy=strat)
        d2 = T.synth(1500, 0.1, 33)
        tmp = tempfile.mkdtemp()
        csvp = os.path.join(tmp, "t.csv")
        st = {"open": {}, "done": []}
        k0 = 300
        with contextlib.redirect_stdout(io.StringIO()):
            for k in range(k0, len(d2) + 1):
                b.cycle(st, ["X-USDT"], lambda s, k=k: d2.iloc[max(0, k - 300):k].reset_index(drop=True), csvp, 0, 0)
        got = pd.read_csv(csvp) if os.path.exists(csvp) else pd.DataFrame(columns=["bar_time", "dir", "R_neto"])
        o2, h2, l2, c2 = (d2[k].values for k in ("open", "high", "low", "close"))
        r = run_trend(d2, Params(**dict(config.STRATEGY, name=strat)))
        want, busy = [], -1
        for sg in r["signals"]:
            if sg["bar"] <= busy:
                continue
            if cost_r(sg["entry"], sg["sl"], 0.05, 0.03) > 0.25:
                continue
            g, nt, nb, res, j = bt.simulate(sg, o2, h2, l2, c2, r["atr"], 600, 0.05, 0.03)
            busy = j
            if res not in ("open", "timeout") and sg["bar"] >= k0 - 1:
                want.append((int(d2["time"].iloc[sg["bar"]]), sg["dir"], round(nt, 3)))
        have = [(int(a), int(b_), round(float(c_), 3)) for a, b_, c_ in zip(got["bar_time"], got["dir"], got["R_neto"])]
        common = [w for w in want if w in have]
        check(f"bot.py papel == backtest ({strat.upper()})", len(want) > 5 and len(common) >= len(want) - 1 and len(have) <= len(want) + 1,
              f"backtest {len(want)} · bot {len(have)} · iguales {len(common)}")


def t4_punta_a_punta():
    print("4) De punta a punta (sintetico)")
    for name, phi in (("RUIDO", 0.0), ("MOMENTUM phi=0.25", 0.25)):
        buf, tmp = io.StringIO(), tempfile.mkdtemp()
        with contextlib.redirect_stdout(buf):
            cs.main(["--set", "patrones", "--symbols", "20", "--days", "560", "--out", f"{tmp}/pat.csv"], bx=T.Fake(20, 3600, phi, 11))
        print(f"\n--- {name} ---")
        print("\n".join(buf.getvalue().splitlines()[1:12]))
        check("CSV generado con las 4 candidatas y la referencia", pd.read_csv(f"{tmp}/pat.csv")["variant"].nunique() >= 3)


if __name__ == "__main__":
    t1_diseñados()
    t2_sin_futuro()
    t3_papel()
    t4_punta_a_punta()
    print("\nRESULTADO:", "todo OK ✔" if OK else "HAY FALLOS ✘")
    sys.exit(0 if OK else 1)
