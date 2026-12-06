"""
apalancamiento.py - ¿que margen x apalancamiento encaja con las señales de TU bot? Reproduce tus opciones sobre las operaciones del backtest.

  python comparar_supertrend.py --out st_trades.csv                       # genera st_trades_full.csv (con MAE)
  python apalancamiento.py --file st_trades_full.csv --variant "ST 10x3 · cierre + stop seguridad" --equity 100
  python apalancamiento.py --file st_trades_full.csv --opts 10x10,10x5,5x14,5x20 --riesgo 1,2 --lev-max 5 --solo-test

Formato de --opts: MARGENxAPALANCAMIENTO en USDT. "10x10" = 10 USDT de margen a x10 (nocional 100); "5x14" = 5 USDT a x14 (nocional 70).

Que hace con cada operacion del CSV (entrada, stop inicial, R neto, duracion, excursion adversa maxima MAE):
  - distancia del stop = |entrada - stop| / entrada
  - liquidacion (BingX, margen aislado) = 1/apalancamiento - margen de mantenimiento - comision de cierre   [aprox. conservadora de su formula]
  - si el precio llego a la liquidacion (MAE >= distancia) antes de salir, se pierde TODO el margen en vez de 1R
  - si no, el resultado en USDT = nocional x R_neto x distancia del stop
Reproduce la cuenta en orden cronologico con tope de posiciones abiertas, tope por direccion y margen libre real.

Lo que NO modela (limites honestos): funding, comisiones de liquidacion, huecos entre velas por encima de la MAE, estado de la cuenta intravela
(el drawdown se mide sobre equity realizado) y deslizamiento de stops en velas violentas. El resultado es una cota optimista, nunca pesimista.
Y recuerda: ni el apalancamiento ni el tamaño crean ventaja; solo escalan la que haya (o la que no haya).
"""
import argparse
import sys

import numpy as np
import pandas as pd

import config


def parse_opts(txt):
    out = []
    for tok in txt.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        m, l = tok.split("x")
        out.append((float(m), int(l)))
    return out


class Cfg:
    def __init__(self, mmr, fee, buffer):
        self.mmr, self.fee, self.buffer = mmr / 100.0, fee / 100.0, buffer

    def liq(self, lev):
        return 1.0 / lev - self.mmr - self.fee

    def safe_lev(self, stop_frac, cap):
        if self.buffer <= 0:
            return cap
        for lev in range(int(cap), 0, -1):
            if self.liq(lev) >= self.buffer * stop_frac:
                return lev
        return 0


def prepare(df, tf_ms):
    df = df.copy()
    df["stop_frac"] = (df["entry"] - df["sl"]).abs() / df["entry"]
    df["t_in"] = df["bar_time"] + tf_ms
    df["t_out"] = df["t_in"] + df["velas"] * tf_ms
    df["mae_frac"] = df["mae_pct"] / 100.0 if "mae_pct" in df else np.nan
    return df.sort_values(["t_in"]).reset_index(drop=True)


def fixed_sizer(margin, lev, cfg):
    liq = cfg.liq(lev)

    def f(e, eq, free):
        if free < margin:
            return None
        hit = (e.mae_frac >= liq) if e.mae_frac == e.mae_frac else (e.stop_frac >= liq and e.R_neto < 0)
        pnl = -margin if hit else max(-margin, margin * lev * e.R_neto * e.stop_frac)
        return margin, pnl, bool(hit)
    return f


def risk_sizer(risk_pct, lev_cap, cfg):
    def f(e, eq, free):
        lev = cfg.safe_lev(e.stop_frac, lev_cap)
        if lev < 1:
            return None
        notional = eq * risk_pct / 100.0 / e.stop_frac
        margin = notional / lev
        if margin > free * 0.9:                                   # sin margen suficiente: la posicion se encoge (el riesgo baja)
            margin = free * 0.9
            notional = margin * lev
        if margin <= 0:
            return None
        liq = cfg.liq(lev)
        hit = (e.mae_frac >= liq) if e.mae_frac == e.mae_frac else (e.stop_frac >= liq and e.R_neto < 0)
        pnl = -margin if hit else max(-margin, notional * e.R_neto * e.stop_frac)
        return margin, pnl, bool(hit)
    return f


def replay(df, sizer, equity0, max_open, max_dir):
    eq, peak, mdd = equity0, equity0, 0.0
    open_, taken, skipped, liqs, no_margin, ruined = [], 0, 0, 0, 0, False
    losses_usdt = []

    def settle(upto):
        nonlocal eq, peak, mdd, open_
        for p in sorted((p for p in open_ if p[0] <= upto), key=lambda p: p[0]):
            eq += p[2]
            peak = max(peak, eq)
            mdd = min(mdd, eq / peak - 1)
        open_ = [p for p in open_ if p[0] > upto]

    for e in df.itertuples():
        settle(e.t_in)
        if eq <= 0:
            ruined = True
            break
        if len(open_) >= max_open or sum(1 for p in open_ if p[3] == e.dir) >= max_dir:
            skipped += 1
            continue
        r = sizer(e, eq, eq - sum(p[1] for p in open_))
        if r is None:
            no_margin += 1
            continue
        margin, pnl, hit = r
        open_.append((e.t_out, margin, pnl, e.dir))
        taken += 1
        liqs += int(hit)
        if pnl < 0:
            losses_usdt.append(-pnl)
    settle(float("inf"))
    return dict(final=eq, ret=(eq / equity0 - 1) * 100, dd=mdd * 100, taken=taken, skipped=skipped, no_margin=no_margin, liqs=liqs,
                ruined=ruined or eq <= 0, med_loss=float(np.median(losses_usdt)) if losses_usdt else 0.0,
                max_loss=float(np.max(losses_usdt)) if losses_usdt else 0.0)


def run(a):
    df = pd.read_csv(a.file)
    if "mae_pct" not in df:
        print("AVISO: el CSV no tiene mae_pct (usa st_trades_full.csv de comparar_supertrend.py). Sin MAE solo se detectan como liquidadas las "
              "operaciones perdedoras cuyo stop queda mas alla de la liquidacion: resultado OPTIMISTA.\n")
    if a.variant:
        df = df[df["variant"] == a.variant]
    elif df["variant"].nunique() > 1:
        sys.exit("El CSV tiene varias variantes; elige una con --variant. Disponibles:\n  " + "\n  ".join(sorted(df["variant"].unique())))
    if a.solo_test and "split_ms" in df and df["split_ms"].iloc[0] > 0:
        df = df[df["bar_time"] >= df["split_ms"].iloc[0]]
    if df.empty:
        sys.exit("Sin operaciones con esos filtros.")
    tf_ms = config.TF_SECONDS[str(df["tf"].iloc[0])] * 1000
    df = prepare(df, tf_ms)
    cfg = Cfg(a.mmr, a.fee, a.buffer)

    sf = df["stop_frac"] * 100
    print(f"{len(df)} operaciones · {df['variant'].iloc[0]} · {'solo TEST' if a.solo_test else 'todo el periodo'} · "
          f"R neto medio {df['R_neto'].mean():+.3f} · win {100 * (df['R_neto'] > 0).mean():.0f}%")
    print(f"Distancia del stop: p10 {np.percentile(sf, 10):.1f}% · mediana {sf.median():.1f}% · p90 {np.percentile(sf, 90):.1f}% del precio "
          f"(1R = esa distancia)")
    if "mae_pct" in df:
        print(f"Excursion adversa maxima (MAE) de todas las operaciones: mediana {df['mae_pct'].median():.1f}% · p90 {df['mae_pct'].quantile(.9):.1f}% · "
              f"max {df['mae_pct'].max():.1f}%")
    print(f"Liquidacion BingX aislado (mantenimiento {a.mmr}% + comision {a.fee}%): " +
          " · ".join(f"x{L} -> {cfg.liq(L) * 100:.1f}%" for L in sorted({l for _, l in parse_opts(a.opts)} | {5, 3})))
    print(f"Cuenta inicial {a.equity:g} USDT · max {a.max_open} abiertas · max {a.max_dir} por direccion\n")

    hdr = (f"{'opcion':<22}{'nocional':>9}{'liq%':>6}{'stop>=liq':>10}{'perd@med':>9}{'perd max':>9}{'liquid.':>8}{'tomadas':>8}{'s/margen':>9} |"
           f"{'final':>8}{'ret%':>8}{'DD%':>7}")
    print(hdr)
    med_stop = float(df["stop_frac"].median())
    for m, L in parse_opts(a.opts):
        res = replay(df, fixed_sizer(m, L, cfg), a.equity, a.max_open, a.max_dir)
        sge = 100 * float((df["stop_frac"] >= cfg.liq(L)).mean())
        N = m * L
        tag = f"{m:g} USDT x{L}" + (" ✗RUINA" if res["ruined"] else "")
        print(f"{tag:<22}{N:>9.0f}{cfg.liq(L) * 100:>6.1f}{sge:>9.0f}%{N * med_stop:>9.2f}{res['max_loss']:>9.2f}{res['liqs']:>8}{res['taken']:>8}"
              f"{res['no_margin']:>9} |{res['final']:>8.1f}{res['ret']:>8.1f}{res['dd']:>7.1f}")
    for rp in [float(x) for x in a.riesgo.split(",") if x.strip()]:
        res = replay(df, risk_sizer(rp, a.lev_max, cfg), a.equity, a.max_open, a.max_dir)
        tag = f"riesgo {rp:g}% (<=x{a.lev_max})" + (" ✗RUINA" if res["ruined"] else "")
        print(f"{tag:<22}{'var.':>9}{'var.':>6}{'0':>9}%{res['med_loss']:>9.2f}{res['max_loss']:>9.2f}{res['liqs']:>8}{res['taken']:>8}"
              f"{res['no_margin']:>9} |{res['final']:>8.1f}{res['ret']:>8.1f}{res['dd']:>7.1f}")
    print("\nstop>=liq : % de operaciones cuyo stop esta MAS ALLA de la liquidacion -> ahi manda la liquidacion, no tu stop (pierdes todo el margen).")
    print("perd@med  : lo que pierdes en USDT si salta el stop de una operacion con la distancia mediana (con nocional fijo, 1R cambia de una moneda a otra).")
    print("liquid.   : operaciones en las que el precio llego a la liquidacion (con MAE). s/margen: señales que no se pudieron abrir por falta de margen libre.")
    print("\nLectura: compara RET% y DD% entre filas, no en solitario. Si el R neto medio es ~0 o negativo, ninguna fila gana dinero de forma fiable: "
          "el apalancamiento solo cambia lo rapido que se pierde. Con R neto medio ~0 y comisiones, mas operaciones = mas comisiones.")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True, help="st_trades_full.csv (de comparar_supertrend.py)")
    ap.add_argument("--variant", default="", help="nombre exacto de la variante (columna variant)")
    ap.add_argument("--equity", type=float, default=100.0, help="cuenta inicial en USDT")
    ap.add_argument("--opts", default="10x10,10x5,5x14,5x20", help="MARGENxAPALANCAMIENTO separados por coma")
    ap.add_argument("--riesgo", default="0.5,1,2", help="comparar con dimensionado por riesgo (%% del equity por operacion), separados por coma")
    ap.add_argument("--lev-max", type=int, default=5, help="techo de apalancamiento para el dimensionado por riesgo")
    ap.add_argument("--mmr", type=float, default=config.MMR_PCT, help="margen de mantenimiento %% (BingX ejemplo: 0.4; altcoins pequeñas, mas)")
    ap.add_argument("--fee", type=float, default=config.FEE_PCT, help="comision taker %% de cierre incluida en la liquidacion")
    ap.add_argument("--buffer", type=float, default=config.LIQ_BUFFER, help="liquidacion >= buffer x distancia del stop (solo dimensionado por riesgo)")
    ap.add_argument("--max-open", type=int, default=5)
    ap.add_argument("--max-dir", type=int, default=3)
    ap.add_argument("--solo-test", action="store_true", help="solo el tramo TEST (split_ms del CSV)")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
