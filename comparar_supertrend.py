"""
comparar_supertrend.py - el Supertrend del Pine ("Supertrend - Optimised Exit") + el filtro de volumen relativo ("QN RelVol") frente a la
regla actual del bot (momentum 48 x 3 ATR), con el MISMO protocolo que comparar_gestion.py: mismos datos, mismos costes, una operacion por
moneda, primer 60 % del periodo = TRAIN y ultimo 40 % = TEST. Lo que cuenta es el TEST (t agrupado por semana).

  python comparar_supertrend.py                                   # 4h · 60 monedas · 540 dias · 7 variantes
  python comparar_supertrend.py --symbols 100 --days 730 --out st_trades.csv
  python comparar_supertrend.py --set patrones                    # los patrones 2B y 123 con el mismo protocolo
  python comparar_supertrend.py --optimiza-salida                 # ademas: el "Optimised Exit" del Pine hecho BIEN (elige en train, mide en test)
  python apalancamiento.py --file st_trades_full.csv --variant "ST 10x3 · cierre + stop seguridad" --equity 100     # margen x apalancamiento

Las variantes estan FIJADAS aqui antes de mirar resultados (la 1a es la referencia, no cuenta como candidata). No añadir mas tras ver los
numeros: con N candidatas cabe esperar por azar alguna con t > 2 y el script lo calcula.

Cada variante cambia UNA cosa (la base operable es "cierre + stop de seguridad"):
  cierre + seguridad   : como el Pine (sale al CIERRE de la vela en que el Supertrend gira en contra; ese giro abre la contraria) mas un stop del
                         exchange a 1 ATR mas alla de la linea que protege de mechas. Operable en real. Es la salida por defecto del bot.
  stop en la linea     : stop justo en la linea (intravela). NO es el Pine: sale en cada mecha que roza la linea y espera al siguiente giro.
                         Con este stop el giro "al cierre" casi nunca ocurre (el stop de la vela anterior salta antes).
  solo al cierre       : REPLICA exacta del Pine (sin stop). No operable en real: una mecha entre cierres no tiene proteccion. Sirve para
                         comparar con la tabla "Raw Strategy Backtest" de TradingView y medir lo que cuesta/aporta el stop de seguridad.
  trailing 3 ATR      : la salida de momentum (extremo - 3 ATR) sobre las señales del Supertrend.
  RVOL >= x           : solo giros con volumen relativo >= x (el Pine marca 1.5 = elevado, 2.0 = anormal).
  10x4                : factor 4 en lugar de 3 (menos giros, menos serrucho).

ATENCION: la R se mide contra la distancia al stop REAL de cada variante (la de seguridad es mas ancha que la linea), asi que R_tr/R_te no son
comparables 1 a 1 entre variantes con stops distintos; comparad t_te y "cuenta%" (con riesgo fijo por operacion, que si es comparable).

R_neto = con comisiones y deslizamiento (igual que backtest.py). "R+fund" resta ademas el funding (--funding, % por 8 h, cobrado en las dos
direcciones: es conservador porque en cortos suele cobrarse). Si una variante no mejora a la REFERENCIA en TRAIN y TEST a la vez, no vale.
"""
import argparse
import csv
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

import config
from backtest import pick_symbols
from bingx import BingX, to_df
from strategy import Params, advance, cost_r, new_trade, result_r, run_trend

try:                                                   # tu analiza_csv.py si esta; si no, una version equivalente
    from analiza_csv import MS_DAY, stats
except ImportError:                                    # pragma: no cover
    MS_DAY = 86_400_000

    def stats(g, block_days=7):
        r, bt = g["R_neto"].to_numpy(float), g["bar_time"].to_numpy()
        n = len(r)
        if n == 0:
            return dict(n=0, avg=float("nan"), t=float("nan"), win=float("nan"), pf=float("nan"))
        m = r.mean()
        s = pd.Series(r - m).groupby(bt // (block_days * MS_DAY)).sum()
        se = math.sqrt(float((s ** 2).sum())) / n if n > 1 else float("nan")
        gp, gl = r[r > 0].sum(), -r[r < 0].sum()
        return dict(n=n, avg=float(m), t=float(m / se) if se and se > 0 else float("nan"), win=100 * float((r > 0).mean()),
                    pf=float(gp / gl) if gl > 0 else float("inf"))

CSV_COLS = ["tf", "variant", "min_score", "symbol", "dir", "score", "bar", "bar_time", "entry", "sl",
            "R_bruto", "R_neto", "velas", "resultado", "split_ms"]                       # mismo esquema que backtest.py / comparar_gestion.py
FULL_EXTRA = ["mae_pct", "rvol"]                                                           # extra para apalancamiento.py (archivo *_full.csv)


@dataclass(frozen=True)
class V:
    name: str
    kind: str = "st"            # st | mom | 2b | 123
    piv_len: int = 5
    st_len: int = 10
    st_factor: float = 3.0
    exit: str = "st_safe"       # st_safe | st | st_close | atr
    rvol_min: float = 0.0


VARIANTS = [
    V("REF momentum 48x3 (bot actual)", kind="mom"),
    V("ST 10x3 · cierre + stop seguridad"),
    V("ST 10x3 · stop en la linea", exit="st"),
    V("ST 10x3 · solo al cierre (replica Pine)", exit="st_close"),
    V("ST 10x3 · trailing 3 ATR", exit="atr"),
    V("ST 10x3 + RVOL>=1.5", rvol_min=1.5),
    V("ST 10x3 + RVOL>=2.0", rvol_min=2.0),
    V("ST 10x4 · cierre + stop seguridad", st_factor=4.0),
]
BASE_ST = VARIANTS[1]

# Patrones 2B y 123 (--set patrones): mismas reglas de comparacion. 4 candidatas fijadas de antemano: dos longitudes de pivote por patron.
VARIANTS_PAT = [
    V("REF momentum 48x3 (bot actual)", kind="mom"),
    V("2B piv5 · trailing 3 ATR", kind="2b", piv_len=5),
    V("2B piv8 · trailing 3 ATR", kind="2b", piv_len=8),
    V("123 piv5 · trailing 3 ATR", kind="123", piv_len=5),
    V("123 piv8 · trailing 3 ATR", kind="123", piv_len=8),
]


def load(bx, tf, syms, days, warm):
    tfs = config.TF_SECONDS[tf]

    def fetch(s):
        try:
            df = to_df(bx.klines_hist(s, tf, int(days * 86400 / tfs) + warm), tfs * 1000)
            return s, (df if len(df) >= warm + 50 else None)
        except Exception:  # noqa
            return s, None
    with ThreadPoolExecutor(max_workers=config.WORKERS) as ex:
        return {s: df for s, df in ex.map(fetch, syms) if df is not None}


def run_trade(sg, o, h, l, c, atr, st, max_bars, fee, slip, tf_ms, funding=0.0, tp_pct=0.0, sl_pct=0.0):
    """Una operacion con la regla compartida (strategy.advance). Opcional: TP fijo en % (orden limite: se llena al tocarse; si en la misma
    vela cae el stop, manda el stop) y SL fijo en % (solo si queda mas cerca que la linea). La R sigue midiendose contra la distancia
    original a la linea, asi todas las variantes son comparables. Devuelve gross, net, net con funding, velas, resultado, salida, mae."""
    i, n = sg["bar"], len(c)
    d, entry = sg["dir"], sg["entry"]
    tr = new_trade(entry, sg["sl"], d, sg["k_trail"], sg.get("mode", "atr"), sg.get("safe", 0.0))
    if sl_pct > 0:
        fixed = entry * (1 - d * sl_pct / 100.0)
        if (d == 1 and fixed > tr["stop"]) or (d == -1 and fixed < tr["stop"]):
            tr["stop"] = fixed
    tp_px = entry * (1 + d * tp_pct / 100.0) if tp_pct > 0 else None
    end = min(n - 1, i + max_bars)
    exit_px, j, mae = None, i, 0.0
    for j in range(i + 1, end + 1):
        mae = max(mae, (entry - l[j]) / entry if d == 1 else (h[j] - entry) / entry)
        exit_px = advance(tr, o[j], h[j], l[j], atr[j], (st[0][j], st[1][j]) if st is not None else None, c[j])
        if tp_px is not None and (exit_px is None or tr.get("flip")):
            if (d == 1 and h[j] >= tp_px) or (d == -1 and l[j] <= tp_px):
                exit_px = max(tp_px, o[j]) if d == 1 else min(tp_px, o[j])
                tr["flip"], tr["tp"] = False, True
        if exit_px is not None:
            break
    if exit_px is None:
        exit_px = c[j]
        res = "open" if j == n - 1 else "timeout"
    else:
        g = result_r(tr, exit_px)
        res = "TP" if tr.get("tp") else "FLIP" if tr.get("flip") else "SL" if not tr["moved"] else ("TRAIL+" if g > 0 else "TRAIL-")
    gross = result_r(tr, exit_px)
    net = gross - cost_r(entry, sg["sl"], fee, slip)
    fund = (j - i) * (tf_ms / 3_600_000.0 / 8.0) * funding / 100.0 * entry / tr["risk"] if tr["risk"] > 0 else 0.0
    return dict(gross=gross, net=net, net_f=net - fund, bars=j - i, res=res, exit_idx=j, mae=mae)


def signals_for(v, data, cache):
    key = (v.kind, v.st_len, v.st_factor, v.exit, v.piv_len)
    if key not in cache:
        base = Params(**dict(config.STRATEGY))
        if v.kind == "mom":
            p = base
        elif v.kind in ("2b", "123"):
            p = replace(base, name=v.kind, piv_len=v.piv_len)
        else:
            p = replace(base, name="supertrend", st_len=v.st_len, st_factor=v.st_factor, exit=v.exit, rvol_min=0.0)
        cache[key] = {s: run_trend(df, p) for s, df in data.items()}
    return cache[key]


def trades_for(v, data, cache, a, tfms, tp_pct=0.0, sl_pct=0.0):
    """Todas las operaciones de la variante (una por moneda a la vez). El giro que cierra abre la contraria en la misma vela."""
    sigs, out = signals_for(v, data, cache), []
    reentry = v.kind == "st"
    for s, df in data.items():
        r = sigs[s]
        o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
        tm = df["time"].values
        st = (r["st_line"], r["st_dir"]) if v.kind == "st" else None
        busy = -1
        for sg in r["signals"]:
            if v.rvol_min > 0 and not sg.get("rvol", float("nan")) >= v.rvol_min:
                continue
            if (sg["bar"] < busy) if reentry else (sg["bar"] <= busy):
                continue
            if cost_r(sg["entry"], sg["sl"], a.fee, a.slip) > a.max_cost_r:
                continue
            x = run_trade(sg, o, h, l, c, r["atr"], st, a.max_bars, a.fee, a.slip, tfms, a.funding, tp_pct, sl_pct)
            busy = x["exit_idx"]
            out.append(dict(symbol=s, dir=sg["dir"], bar=sg["bar"], bar_time=int(tm[sg["bar"]]), entry=sg["entry"], sl=sg["sl"],
                            R_bruto=x["gross"], R_neto=x["net"], R_fund=x["net_f"], velas=x["bars"], res=x["res"], brk=sg["brk"],
                            t_in=int(tm[sg["bar"]]) + tfms, t_out=int(tm[x["exit_idx"]]) + tfms, mae=x["mae"],
                            rvol=sg.get("rvol", float("nan"))))
    return out


def portfolio(ev, max_open, max_dir, risk_pct):
    """Cuenta con topes: maximo de abiertas, maximo por direccion (las señales llegan en oleadas), riesgo fijo por operacion, interes compuesto.
    Ante varias señales simultaneas entra la de mayor `brk` (aqui: mas volumen relativo)."""
    if not ev:
        return dict(ret=0.0, dd=0.0, taken=0)
    ev = sorted(ev, key=lambda e: (e["t_in"], -e["brk"]))
    eq, peak, mdd, taken, op = 1.0, 1.0, 0.0, 0, []
    for e in ev:
        for p in sorted(p for p in op if p[0] <= e["t_in"]):
            eq *= 1 + p[1]
            peak = max(peak, eq)
            mdd = min(mdd, eq / peak - 1)
        op = [p for p in op if p[0] > e["t_in"]]
        if len(op) >= max_open or sum(1 for p in op if p[2] == e["dir"]) >= max_dir:
            continue
        op.append((e["t_out"], risk_pct / 100.0 * e["R_neto"], e["dir"]))
        taken += 1
    for p in sorted(op):
        eq *= 1 + p[1]
        peak = max(peak, eq)
        mdd = min(mdd, eq / peak - 1)
    return dict(ret=eq - 1, dd=mdd, taken=taken)


def optimiza_salida(data, cache, a, tfms, cut):
    """El 'Optimised Exit' del Pine, hecho como toca: prueba TP% y SL% de 1 a 20 (los 2 x 20 de la tabla del Pine) sobre las MISMAS señales del
    Supertrend base, elige la mejor por TRAIN y mira que da en TEST. Si el 'optimizado' no se sostiene en TEST, la tabla del Pine es azar."""
    base = pd.DataFrame(trades_for(BASE_ST, data, cache, a, tfms))
    b_tr, b_te = stats(base[base["bar_time"] < cut], 7), stats(base[base["bar_time"] >= cut], 7)
    rows = []
    for kind in ("TP", "SL"):
        for pct in range(1, 21):
            g = pd.DataFrame(trades_for(BASE_ST, data, cache, a, tfms, tp_pct=pct if kind == "TP" else 0, sl_pct=pct if kind == "SL" else 0))
            tr, te = stats(g[g["bar_time"] < cut], 7), stats(g[g["bar_time"] >= cut], 7)
            rows.append(dict(cfg=f"{kind} {pct}%", r_tr=tr["avg"], r_te=te["avg"], t_te=te["t"], n_te=te["n"]))
    rows.sort(key=lambda r: -r["r_tr"])
    print(f"\n=== 'OPTIMISED EXIT' DEL PINE, HECHO CON TRAIN/TEST (40 salidas probadas sobre Supertrend 10x3) ===")
    print(f"base sin TP/SL fijo: R_tr {b_tr['avg']:+.3f} · R_te {b_te['avg']:+.3f} (t {b_te['t']:.2f})")
    print(f"{'salida':<10}{'R_train':>9} |{'R_test':>9}{'t_test':>8}{'n_te':>7}   <- las 8 mejores POR TRAIN (asi elige la tabla del Pine)")
    for r in rows[:8]:
        print(f"{r['cfg']:<10}{r['r_tr']:>9.3f} |{r['r_te']:>9.3f}{r['t_te']:>8.2f}{r['n_te']:>7}")
    best = rows[0]
    both = sum(1 for r in rows if r["r_tr"] > b_tr["avg"] and r["r_te"] > b_te["avg"])
    print(f"\nLa elegida por train ({best['cfg']}) da {best['r_te']:+.3f} R en test frente a {b_te['avg']:+.3f} de la base. "
          f"{both}/40 mejoran a la base en train Y test (sin ventaja real cabe esperar ~10/40 por azar si train y test fueran independientes).")
    print("Con 40 pruebas, lo normal es que la mejor del Pine parezca buena en el tramo donde se eligio. Solo cuenta lo que se sostiene en test.")


def run(a, bx=None):
    bx = bx or BingX()
    tf = a.tf
    tfms = config.TF_SECONDS[tf] * 1000
    warm = 300
    syms = pick_symbols(bx, a.symbols)
    t0 = time.time()
    data = load(bx, tf, syms, a.days, warm)
    print(f"{len(data)}/{len(syms)} monedas descargadas en {time.time() - t0:.0f}s · {tf} · {a.days} dias · "
          f"fee {a.fee}%/lado + slip {a.slip}%/lado · funding {a.funding}%/8h")
    if not data:
        sys.exit("Sin datos.")
    tmin = min(int(df["time"].iloc[warm]) for df in data.values())
    tmax = max(int(df["time"].iloc[-1]) for df in data.values())
    cut = tmin + a.split_frac * (tmax - tmin)
    cache, rows, csv_rows, full_rows = {}, [], [], []
    variants = VARIANTS_PAT if a.set == "patrones" else VARIANTS
    for v in variants:
        tr_list = trades_for(v, data, cache, a, tfms)
        if not tr_list:
            continue
        g = pd.DataFrame(tr_list)
        tr, te = g[g["bar_time"] < cut], g[g["bar_time"] >= cut]
        g2 = te.assign(R_neto=te["R_bruto"] - 2 * (te["R_bruto"] - te["R_neto"]))                 # costes x2
        gf = te.assign(R_neto=te["R_fund"])
        s_tr, s_te, s_2, s_f = stats(tr, 7), stats(te, 7), stats(g2, 7), stats(gf, 7)
        pf = portfolio([e for e in tr_list if e["bar_time"] >= cut], a.max_open, a.max_dir, a.risk)
        rows.append(dict(v=v.name, n_tr=s_tr["n"], r_tr=s_tr["avg"], n_te=s_te["n"], r_te=s_te["avg"], t_te=s_te["t"], win=s_te["win"],
                         pf=s_te["pf"], r2=s_2["avg"], rf=s_f["avg"], velas=float(te["velas"].mean()) if len(te) else np.nan,
                         acc=pf["ret"] * 100, dd=pf["dd"] * 100, taken=pf["taken"]))
        for x in tr_list:
            base = [tf, v.name, 0, x["symbol"], int(x["dir"]), 0, int(x["bar"]), int(x["bar_time"]), round(x["entry"], 8), round(x["sl"], 8),
                    round(x["R_bruto"], 3), round(x["R_neto"], 3), int(x["velas"]), x["res"], int(cut)]
            csv_rows.append(base)
            full_rows.append(base + [round(x["mae"] * 100, 3), round(x["rvol"], 3) if x["rvol"] == x["rvol"] else ""])

    print(f"\nTRAIN/TEST cortado en {pd.to_datetime(cut, unit='ms'):%Y-%m-%d} · TEST = {(tmax - cut) / MS_DAY:.0f} dias · "
          f"cuenta: riesgo {a.risk:g}%/op, max {a.max_open} abiertas, max {a.max_dir} por direccion")
    print(f"\n{'variante':<40}{'n_tr':>6}{'R_tr':>8} |{'n_te':>6}{'R_te':>8}{'t_te':>7}{'win%':>6}{'PF':>6}{'R x2cost':>9}{'R+fund':>8}{'velas':>7} |"
          f"{'cuenta%':>9}{'DD%':>7}{'tomadas':>8}")
    for r in rows:
        pf = "inf" if np.isinf(r["pf"]) else f"{r['pf']:.2f}"
        print(f"{r['v']:<40}{r['n_tr']:>6}{r['r_tr']:>8.3f} |{r['n_te']:>6}{r['r_te']:>8.3f}{r['t_te']:>7.2f}{r['win']:>6.0f}{pf:>6}"
              f"{r['r2']:>9.3f}{r['rf']:>8.3f}{r['velas']:>7.1f} |{r['acc']:>9.1f}{r['dd']:>7.1f}{r['taken']:>8}")
    ncand = len(variants) - 1
    fp = ncand * 0.0228
    print(f"\n{ncand} candidatas (la 1a fila es solo la referencia): por puro azar cabe esperar ~{fp:.2f} con t_te > 2 sin ventaja real "
          f"({100 * min(1, fp):.0f}% de que salga alguna).")
    print("Regla: una candidata solo vale si mejora a la REFERENCIA a la vez en TRAIN y TEST, mantiene R>0 con costes x2 y con funding, y t_te >= 2. "
          "Aun asi: papel con datos nuevos (bot.py con STRATEGY=supertrend) antes de tocar dinero real.")
    if a.set == "supertrend":
        print("Tu screener.py ya probo Supertrend 10x3 y 14x2 y ninguna configuracion tuvo t >= 2 en test: si aqui sale lo mismo, es coherente.")
    if a.optimiza_salida and a.set == "supertrend":
        optimiza_salida(data, cache, a, tfms, cut)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        w.writerows(csv_rows)
    full = a.out.rsplit(".", 1)[0] + "_full.csv"
    with open(full, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLS + FULL_EXTRA)
        w.writerows(full_rows)
    print(f"\nOperaciones guardadas en {a.out} (para analiza_csv.py) y {full} (con MAE y RVOL, para apalancamiento.py)")
    return rows


def main(argv=None, bx=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="4h")
    ap.add_argument("--symbols", type=int, default=60)
    ap.add_argument("--days", type=int, default=540)
    ap.add_argument("--fee", type=float, default=config.FEE_PCT)
    ap.add_argument("--slip", type=float, default=config.SLIP_PCT)
    ap.add_argument("--funding", type=float, default=0.01, help="funding en %% por 8 h, cobrado en ambas direcciones (0 = ignorar)")
    ap.add_argument("--max-cost-r", type=float, default=config.MAX_COST_R)
    ap.add_argument("--max-bars", type=int, default=600)
    ap.add_argument("--split-frac", type=float, default=0.6)
    ap.add_argument("--max-open", type=int, default=5)
    ap.add_argument("--max-dir", type=int, default=3)
    ap.add_argument("--risk", type=float, default=0.5, help="%% del equity por operacion")
    ap.add_argument("--set", default="supertrend", choices=["supertrend", "patrones"],
                    help="supertrend = 7 variantes del Pine; patrones = 2B y 123 (4 variantes)")
    ap.add_argument("--optimiza-salida", action="store_true", help="el Optimised Exit del Pine con train/test (40 simulaciones mas)")
    ap.add_argument("--out", default="st_trades.csv")
    return run(ap.parse_args(argv), bx)


if __name__ == "__main__":
    main()
