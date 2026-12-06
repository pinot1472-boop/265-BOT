"""
Seguimiento de tendencia: ruptura Donchian + filtro EMA + stop inicial y trailing por ATR.

  Entrada (al cierre de la vela):
    LARGO : cierre > maximo de las N velas anteriores  y  cierre > EMA(ema_len)
    CORTO : cierre < minimo de las N velas anteriores  y  cierre < EMA(ema_len)
  Stop inicial: K_STOP x ATR contra la entrada.
  Salida: SOLO por stop. Cada cierre de vela el stop sube (largo) / baja (corto) hasta
          extremo_desde_entrada -/+ K_TRAIL x ATR; nunca retrocede. No hay objetivo fijo.

  Supertrend (STRATEGY=supertrend, el del Pine "Supertrend - Optimised Exit"): entrada al cierre de la vela en que el Supertrend
          (ATR st_len, factor st_factor) gira de direccion. El Pine SOLO sale al CIERRE de la vela en que el cierre rebasa la linea
          (no intravela). Salidas disponibles (exit):
            st_safe  : logica del Pine (salir al cierre si el Supertrend gira en contra) + stop de SEGURIDAD en el exchange a st_safe ATR
                       mas alla de la linea, que sube con ella. Es la salida fiel al Pine y operable en real. POR DEFECTO.
            st       : stop justo en la linea (intravela). OJO: no es la estrategia del Pine: sale en cada mecha que roza la linea, aunque
                       la vela cierre dentro, y se queda fuera hasta el siguiente giro. Con este stop el giro "al cierre" nunca llega a ocurrir.
            st_close : replica exacta del Pine (sin stop). Solo para backtest/papel: una mecha entre cierres no tiene proteccion.
            atr      : trailing k_trail ATR como momentum.
          Filtro opcional de volumen relativo (el del Pine "QN RelVol"): solo gira con RVOL >= rvol_min.

  2B y 123 (STRATEGY=2b | 123): patrones de cambio de tendencia por estructura de pivotes (maximos/minimos locales de piv_len velas a cada lado,
          confirmados solo piv_len velas despues: sin mirar al futuro). Simetricos: lo que vale en techo (corto) vale en suelo (largo).
            2B  : el precio SUPERA el ultimo maximo (pivote) y vuelve a CERRAR por debajo de el en <= b2_bars velas sin haber cerrado por encima
                  (falsa ruptura) -> corto al cierre; stop = nuevo maximo + sl_buf ATR. (Espejo: pierde el ultimo minimo y recupera -> largo.)
            123 : tendencia alcista (dos ultimos minimos crecientes = linea de tendencia) -> 1) un cierre rompe la linea, 2) el rebote NO supera el
                  maximo anterior y sube al menos bounce_atr ATR sobre el minimo del retroceso, 3) un cierre pierde ese minimo -> corto al cierre;
                  stop = maximo del rebote + sl_buf ATR. (Espejo en tendencia bajista -> largo.) El patron caduca a las max_age velas.
          Salida de ambos: stop estructural + trailing k_trail ATR (la de momentum).

Pocos parametros a proposito (cada parametro extra es una ocasion de sobreajustar).
advance()/stop_hit()/ratchet() las comparten el backtest, el modo papel y el bot real, asi que
las tres cosas siguen exactamente la misma regla.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

import indicators as ind


@dataclass
class Params:
    name: str = "momentum"      # momentum | donchian | supertrend | 2b | 123
    lookback: int = 48          # momentum
    thr: float = 3.0            # momentum
    n_break: int = 20
    ema_len: int = 100
    atr_len: int = 14
    k_stop: float = 3.0
    k_trail: float = 3.0
    st_len: int = 10            # supertrend: periodo del ATR
    st_factor: float = 3.0      # supertrend: multiplo del ATR de las bandas
    exit: str = "st_safe"       # supertrend: st_safe = cierre del Pine + stop de seguridad | st = stop en la linea | st_close = replica Pine sin stop
                                #             (solo backtest/papel) | atr = trailing k_trail ATR como momentum
    st_safe: float = 1.0        # supertrend, exit st_safe: el stop de seguridad queda a esta cantidad de ATR(14) mas alla de la linea
    rvol_len: int = 20          # supertrend: media del volumen relativo (velas anteriores)
    rvol_min: float = 0.0       # supertrend: 0 = filtro apagado; 1.5 / 2.0 = "elevado" / "anormal" en el Pine
    piv_len: int = 5            # 2b / 123: un pivote es el maximo (minimo) de piv_len velas a cada lado; se confirma piv_len velas despues
    b2_bars: int = 3            # 2b: la falsa ruptura debe revertir en <= b2_bars velas ("pronto"); 0 = en la misma vela
    bounce_atr: float = 1.0     # 123: el rebote (punto 2) debe subir al menos esto en ATR sobre el minimo del retroceso
    sl_buf: float = 0.1         # 2b / 123: el stop queda sl_buf ATR mas alla del extremo (evita stops justo en el maximo)
    max_age: int = 40           # 123: velas maximas entre el ultimo maximo (punto 1) y la señal

    @property
    def reentry(self):
        """Supertrend es stop-and-reverse: la señal que cierra una operacion (giro) es la entrada contraria en la MISMA vela."""
        return self.name == "supertrend"

    @property
    def warmup(self):
        if self.name == "supertrend":
            return max(250, self.st_len * 5, self.rvol_len + 2)
        if self.name in ("2b", "123"):
            return max(150, self.piv_len * 4 + self.max_age, self.atr_len * 3)
        if self.name == "momentum":
            return max(self.lookback + self.atr_len * 3, 250)
        return max(self.n_break + 1, self.ema_len * 2, self.atr_len * 3)


def cost_r(entry, sl, fee_pct, slip_pct):
    """Coste ida y vuelta (comision + deslizamiento, ambos lados) en R."""
    risk = abs(entry - sl)
    if risk <= 0:
        return float("inf")
    return 2.0 * (fee_pct + slip_pct) / 100.0 * entry / risk


def atr_values(df, n):
    return ind.atr(pd.Series(df["high"].values), pd.Series(df["low"].values), pd.Series(df["close"].values), n).values


def run_momentum(df, p):
    """Momentum: primer cierre con |cambio en `lookback` velas| > thr x ATR. LONG si sube, SHORT si baja.
    Misma salida (stop inicial k_stop x ATR + trailing) que la tendencia. `brk` = fuerza en ATR."""
    c = df["close"].values
    n = len(df)
    atr = atr_values(df, p.atr_len)
    ret = (pd.Series(c) - pd.Series(c).shift(p.lookback)).values / np.where(atr > 0, atr, np.nan)
    signals = []
    for i in range(max(p.warmup, p.lookback + 1), n):
        a, r1, r0 = atr[i], ret[i], ret[i - 1]
        if np.isnan(a) or a <= 0 or np.isnan(r1):
            continue
        if r1 > p.thr and not r0 > p.thr:
            d = 1
        elif r1 < -p.thr and not r0 < -p.thr:
            d = -1
        else:
            continue
        sl = c[i] - d * p.k_stop * a
        signals.append(dict(dir=d, entry=float(c[i]), sl=float(sl), atr=float(a), brk=float(abs(r1)),
                            bar=i, k_trail=p.k_trail, ema=float("nan")))
    return dict(signals=signals, n=n, close=float(c[-1]), atr=atr, atr_last=float(atr[-1]) if n else float("nan"))


def run_supertrend(df, p):
    """Supertrend como en el Pine: señal = vela en que cambia la direccion (dir<0 alcista -> LONG, dir>0 bajista -> SHORT).
    Stop inicial = linea del Supertrend en esa vela (st_safe: `st_safe` ATR mas alla). `brk` = volumen relativo (para ordenar señales simultaneas: la de mas volumen primero).
    Con rvol_min > 0 solo se aceptan giros con volumen relativo >= rvol_min (volumen no fiable o sin historial = descartado)."""
    h, l, c = (df[k].values for k in ("high", "low", "close"))
    n = len(df)
    atr = atr_values(df, p.atr_len)                     # ATR del bot (14): fuerza, mensajes y trailing en modo "atr"
    d, line = ind.supertrend(h, l, c, p.st_len, p.st_factor)
    rv = ind.rvol(df["volume"].values, p.rvol_len) if "volume" in df else np.full(n, np.nan)
    mode = p.exit if p.exit in ("st", "st_close", "st_safe", "atr") else "st_safe"
    safe = p.st_safe if mode == "st_safe" else 0.0
    signals = []
    for i in range(max(p.warmup, 1), n):
        if d[i] == d[i - 1] or np.isnan(line[i]) or np.isnan(line[i - 1]):
            continue
        dirn = 1 if d[i] < 0 else -1
        entry, ln, a = float(c[i]), float(line[i]), atr[i]
        if np.isnan(a) or a <= 0 or (dirn == 1 and ln >= entry) or (dirn == -1 and ln <= entry):
            continue
        sl = ln - dirn * safe * float(a)                  # st_safe: el stop del exchange queda `safe` ATR mas alla de la linea
        r = rv[i]
        if p.rvol_min > 0 and not r >= p.rvol_min:       # NaN tambien descarta
            continue
        signals.append(dict(dir=dirn, entry=entry, sl=sl, atr=float(a), brk=float(r) if r == r else 0.0,
                            bar=i, k_trail=p.k_trail, ema=float("nan"), rvol=float(r) if r == r else float("nan"), mode=mode,
                            safe=safe, line=ln))
    return dict(signals=signals, n=n, close=float(c[-1]), atr=atr, atr_last=float(atr[-1]) if n else float("nan"),
                st_line=line, st_dir=d)


def _short_2b(h, l, c, atr, p):
    """2B de techo (corto). Devuelve [dict(bar, sl, ref, ext)]. Solo usa pivotes ya confirmados en la vela de la señal."""
    n, L = len(c), p.piv_len
    ph, _ = ind.pivots(h, l, L)
    phs, out, used = [], [], set()
    for i in range(n):
        if ph[i] == ph[i]:
            phs.append((i, i - L, float(ph[i])))             # (vela de confirmacion, vela del pivote, valor)
        if i < p.warmup or not atr[i] > 0:
            continue
        for k in range(p.b2_bars + 1):                        # k = velas desde la ruptura hasta la señal
            j = i - k
            ref = next(((ci, v) for cb, ci, v in reversed(phs) if cb < j), None)     # ultimo maximo ya confirmado ANTES de la ruptura
            if ref is None:
                continue
            ci, val = ref
            if ci in used or h[j] <= val or c[i] >= val:
                continue
            if j - 1 > ci and h[ci + 1:j].max() > val:        # el maximo ya habia sido superado antes: no es "el maximo anterior"
                continue
            if k > 0 and (c[j:i] < val).any():                # si ya cerro dentro antes, la señal fue antes
                continue
            ext = float(h[j:i + 1].max())
            sl = ext + p.sl_buf * float(atr[i])
            if sl <= c[i]:
                continue
            out.append(dict(bar=i, sl=sl, ref=val, ext=ext, brk=(ext - val) / float(atr[i])))
            used.add(ci)
            break
    return out


def _short_123(h, l, c, atr, p):
    """123 de techo (corto): tendencia alcista -> 1) rompe la linea, 2) rebote sin superar el maximo, 3) pierde el minimo del retroceso."""
    n, L = len(c), p.piv_len
    ph, pl = ind.pivots(h, l, L)
    phs, pls, out, used = [], [], [], set()
    for i in range(n):
        if ph[i] == ph[i]:
            phs.append((i - L, float(ph[i])))
        if pl[i] == pl[i]:
            pls.append((i - L, float(pl[i])))
        if i < p.warmup or not atr[i] > 0 or not phs:
            continue
        h1, hv = phs[-1]                                      # punto 1: ultimo maximo confirmado
        if h1 in used or i - h1 > p.max_age or i - h1 < 3:
            continue
        lows = [x for x in pls if x[0] < h1][-2:]             # linea de tendencia: los dos ultimos minimos anteriores, el 2o mas alto
        if len(lows) < 2 or lows[1][1] <= lows[0][1]:
            continue
        (a, la), (b, lb) = lows
        slope = (lb - la) / (b - a)
        seg = np.arange(h1 + 1, i)
        if len(seg) < 2:
            continue
        broke = c[h1 + 1:i] < la + slope * (seg - a)          # cierres por debajo de la linea
        if not broke.any():
            continue
        r_bar = h1 + 1 + int(np.argmin(l[h1 + 1:i]))
        R = float(l[r_bar])                                   # minimo del retroceso
        if r_bar >= i - 1:
            continue
        T = float(h[r_bar + 1:i].max())                       # maximo del rebote (punto 2)
        if T >= hv or T - R < p.bounce_atr * float(atr[i]) or c[i] >= R:
            continue
        sl = T + p.sl_buf * float(atr[i])
        if sl <= c[i]:
            continue
        out.append(dict(bar=i, sl=sl, ref=R, ext=T, brk=(T - R) / float(atr[i])))
        used.add(h1)
    return out


def run_pattern(df, p):
    """2B o 123, en corto (techo) y en largo (suelo, el mismo detector sobre el grafico espejo). Entrada al cierre de la vela de la señal."""
    h, l, c = (df[k].values for k in ("high", "low", "close"))
    n = len(df)
    atr = atr_values(df, p.atr_len)
    fn = _short_2b if p.name == "2b" else _short_123
    signals = []
    for dirn, found in ((-1, fn(h, l, c, atr, p)), (1, fn(-l, -h, -c, atr, p))):
        for x in found:
            i = x["bar"]
            sl, ref, ext = (x["sl"], x["ref"], x["ext"]) if dirn == -1 else (-x["sl"], -x["ref"], -x["ext"])
            signals.append(dict(dir=dirn, entry=float(c[i]), sl=float(sl), atr=float(atr[i]), brk=float(x["brk"]), bar=i,
                                k_trail=p.k_trail, ema=float("nan"), mode="atr", safe=0.0, pat=p.name, ref=float(ref), ext=float(ext)))
    signals.sort(key=lambda z: z["bar"])
    return dict(signals=signals, n=n, close=float(c[-1]), atr=atr, atr_last=float(atr[-1]) if n else float("nan"))


def run_trend(df, p):
    """Devuelve dict(signals=[...], n=..., close=...). Solo velas cerradas; no mira al futuro."""
    if p.name in ("2b", "123"):
        return run_pattern(df, p)
    if p.name == "supertrend":
        return run_supertrend(df, p)
    if p.name == "momentum":
        return run_momentum(df, p)
    h, l, c = df["high"].values, df["low"].values, df["close"].values
    n = len(df)
    sc = pd.Series(c)
    atr = atr_values(df, p.atr_len)
    ema = sc.ewm(span=p.ema_len, adjust=False).mean().values
    hh = pd.Series(h).rolling(p.n_break).max().shift(1).values
    ll = pd.Series(l).rolling(p.n_break).min().shift(1).values
    signals = []
    for i in range(p.warmup, n):
        a = atr[i]
        if np.isnan(a) or a <= 0 or np.isnan(hh[i]) or np.isnan(ll[i]):
            continue
        if c[i] > hh[i] and c[i] > ema[i]:
            d, brk = 1, (c[i] - hh[i]) / a
        elif c[i] < ll[i] and c[i] < ema[i]:
            d, brk = -1, (ll[i] - c[i]) / a
        else:
            continue
        sl = c[i] - d * p.k_stop * a
        signals.append(dict(dir=d, entry=float(c[i]), sl=float(sl), atr=float(a), brk=float(brk),
                            bar=i, k_trail=p.k_trail, ema=float(ema[i])))
    return dict(signals=signals, n=n, close=float(c[-1]), atr=atr, atr_last=float(atr[-1]) if n else float("nan"))


# ---------------------------------------------------------------- gestion de la operacion (una sola regla para todo)
ST_MODES = ("st", "st_close", "st_safe")


def new_trade(entry, sl, d, k_trail, mode="atr", safe=0.0):
    """mode: atr = trailing k_trail ATR desde el extremo (momentum/donchian) | st = stop sobre la linea del Supertrend |
    st_safe = stop a `safe` ATR de la linea + salida al cierre si el Supertrend gira | st_close = sin stop (replica Pine)."""
    return dict(dir=d, entry=entry, risk=abs(entry - sl), stop=sl, stop0=sl, ext=entry,
                k=k_trail, bars=0, moved=False, mode=mode, safe=safe)


def stop_hit(tr, o, h, l):
    """Precio de salida si esta vela toca el stop vigente (el fijado al cierre de la vela anterior), si no None.
    Con hueco (apertura mas alla del stop) se sale a la apertura."""
    if tr.get("mode") == "st_close":
        return None                                   # replica del Pine: solo se sale al cierre de la vela de giro
    if tr["dir"] == 1:
        return min(tr["stop"], o) if l <= tr["stop"] else None
    return max(tr["stop"], o) if h >= tr["stop"] else None


def ratchet(tr, h, l, a):
    """Actualiza el extremo y sube/baja el stop con los datos de una vela CERRADA. Solo a favor."""
    old = tr["stop"]
    if tr["dir"] == 1:
        tr["ext"] = max(tr["ext"], h)
        tr["stop"] = max(tr["stop"], tr["ext"] - tr["k"] * a)
    else:
        tr["ext"] = min(tr["ext"], l)
        tr["stop"] = min(tr["stop"], tr["ext"] + tr["k"] * a)
    if tr["stop"] != old:
        tr["moved"] = True


def st_follow(tr, h, l, st, a=None):
    """Modo Supertrend con los datos de una vela CERRADA. st = (linea, direccion) del Supertrend en esa vela.
    Devuelve True si el Supertrend se ha girado EN CONTRA de la operacion (largo con dir>0 / corto con dir<0): salida al cierre.
    Si no, el stop avanza hasta la linea (st_safe: `safe` ATR mas alla; solo a favor; la linea de esta vela rige la siguiente)."""
    line, sdir = st
    old = tr["stop"]
    tr["ext"] = max(tr["ext"], h) if tr["dir"] == 1 else min(tr["ext"], l)
    if sdir == tr["dir"]:
        return True
    off = tr.get("safe", 0.0) * a if (tr.get("safe") and a is not None and a == a) else 0.0
    if line == line:
        cand = line - tr["dir"] * off
        tr["stop"] = max(old, cand) if tr["dir"] == 1 else min(old, cand)
        if tr["stop"] != old:
            tr["moved"] = True
    return False


def advance(tr, o, h, l, a, st=None, c=None):
    """Procesa UNA vela cerrada posterior a la entrada. Devuelve el precio de salida o None.
    Modo Supertrend: hay que pasar st=(linea, dir) y el cierre c de esa vela (la salida por giro es al cierre).
    OJO: con stop justo en la linea (mode "st") el giro al cierre casi nunca llega a ocurrir: el stop de la vela anterior salta antes."""
    px = stop_hit(tr, o, h, l)
    tr["bars"] += 1
    if px is not None:
        return px
    if tr.get("mode") in ST_MODES:
        if st is not None and st_follow(tr, h, l, st, a):
            if c is None:
                raise ValueError("advance(): en modo Supertrend hay que pasar el cierre c")
            tr["flip"] = True
            return c
        return None
    ratchet(tr, h, l, a)
    return None


def result_r(tr, exit_px):
    return tr["dir"] * (exit_px - tr["entry"]) / tr["risk"] if tr["risk"] > 0 else 0.0
