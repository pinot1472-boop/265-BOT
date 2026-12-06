import os

TF_SECONDS = {"1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600,
              "2h": 7200, "4h": 14400, "6h": 21600, "8h": 28800, "12h": 43200, "1d": 86400}


def _s(n, d=""):
    return os.getenv(n, d).strip()


def _f(n, d):
    return float(_s(n, str(d)) or d)


def _i(n, d):
    return int(float(_s(n, str(d)) or d))


def _b(n, d):
    return _s(n, str(d)).lower() in ("1", "true", "yes", "si", "sí", "on")


def _l(n, d=""):
    return [x.strip().upper() for x in _s(n, d).split(",") if x.strip()]


def _tfs(raw):
    out = []
    for x in raw.split(","):
        x = x.strip().lower()
        if x in TF_SECONDS and x not in out:
            out.append(x)
    return out or ["4h"]


# ---- BingX / Telegram
BINGX_API_KEY = _s("BINGX_API_KEY")
BINGX_API_SECRET = _s("BINGX_API_SECRET")
BINGX_BASE_URL = _s("BINGX_BASE_URL", "https://open-api.bingx.com").rstrip("/")
HEDGE_MODE = _b("HEDGE_MODE", True)
TG_TOKEN = _s("TELEGRAM_BOT_TOKEN")
TG_CHAT = _s("TELEGRAM_CHAT_ID")

# true = papel: registra y sigue las operaciones en el bot, NO envia ordenes a BingX
DRY_RUN = _b("DRY_RUN", True)

# ---- escaneo
TIMEFRAMES = _tfs(_s("TIMEFRAMES") or _s("TIMEFRAME", "4h"))
CANDLES = _i("CANDLES", 300)
MIN_QUOTE_VOLUME = _f("MIN_QUOTE_VOLUME", 5_000_000)
EXCLUDE_PREFIX = _l("EXCLUDE_PREFIX", "NCCO,NCSK,NCFX,NCSI")
WHITELIST = _l("WHITELIST")
BLACKLIST = _l("BLACKLIST")
WORKERS = _i("WORKERS", 8)
RATE_PER_SEC = _f("RATE_PER_SEC", 8)
CLOSE_DELAY_SECS = _i("CLOSE_DELAY_SECS", 6)
SIDE_FILTER = _s("SIDE_FILTER", "BOTH").upper()
UNIVERSE_TTL = _i("UNIVERSE_TTL", 600)
SCAN_ON_START = _b("SCAN_ON_START", True)
SIGNAL_LOOKBACK = _i("SIGNAL_LOOKBACK", 1)          # velas hacia atras que se revisan (1 = solo la ultima cerrada)
MAX_SIGNALS_PER_CYCLE = _i("MAX_SIGNALS_PER_CYCLE", 5)
STATUS_EVERY_MIN = _i("STATUS_EVERY_MIN", 720)      # resumen de posiciones y estadisticas; 0 = apagado

# ---- costes
FEE_PCT = _f("FEE_PCT", 0.05)        # comision taker por lado, %
SLIP_PCT = _f("SLIP_PCT", 0.03)      # deslizamiento por lado, %
MAX_COST_R = _f("MAX_COST_R", 0.25)  # descarta señales con coste ida y vuelta > este valor en R

# ---- riesgo / ejecucion
RISK_PCT = _f("RISK_PCT", 0.5)       # % del equity arriesgado por operacion (las señales de tendencia estan correlacionadas)
LEVERAGE = _i("LEVERAGE", 3)         # TECHO de apalancamiento. El tamaño sale del riesgo (RISK_PCT / distancia al stop), no del apalancamiento
MMR_PCT = _f("MMR_PCT", 0.5)         # margen de mantenimiento %, para calcular la liquidacion (BingX: 0.4 % en su ejemplo; altcoins pequeñas, mas)
LIQ_BUFFER = _f("LIQ_BUFFER", 2.0)   # la liquidacion debe quedar al menos LIQ_BUFFER veces mas lejos que el stop; si no, se baja el apalancamiento
                                     # de esa operacion y, si ni con 1x basta, no se opera (0 = sin control)
MAX_OPEN = _i("MAX_OPEN", 5)                 # solo REAL
PAPER_MAX_OPEN = _i("PAPER_MAX_OPEN", 0)     # papel: 0 = sin tope (se registran todas las señales; MAX_OPEN se simula luego con analiza_csv)
MAX_SAME_DIR = _i("MAX_SAME_DIR", 3)         # REAL: maximo de posiciones abiertas del mismo lado (las señales llegan en oleadas: 10 largos a la vez = 1 apuesta)
PAPER_MAX_SAME_DIR = _i("PAPER_MAX_SAME_DIR", 0)   # papel: 0 = sin tope (para juntar datos); el tope se simula despues con comparar_gestion.py
SIGNAL_MAX_AGE_SECS = _i("SIGNAL_MAX_AGE_SECS", 900)  # ignora señales de velas cerradas hace mas de esto (evita entrar con precio viejo al arrancar)
MONITOR_SECS = _i("MONITOR_SECS", 30)
MAX_SLIPPAGE_R = _f("MAX_SLIPPAGE_R", 0.15)
WEEKLY_LOSS_R = _f("WEEKLY_LOSS_R", 6)   # real: si las cerradas de 7 dias suman <= -N R, no se abren mas (0 = apagado)

STATE_FILE = _s("STATE_FILE", "state.json")

# ---- estrategia: momentum (por defecto) | donchian | supertrend (Pine "Supertrend - Optimised Exit" + filtro "QN RelVol") | 2b | 123
STRATEGY = dict(
    name=_s("STRATEGY", "momentum").lower(),   # momentum | donchian | supertrend | 2b | 123
    lookback=_i("MOM_LOOKBACK", 48),           # momentum: cambio de precio en N velas...
    thr=_f("MOM_THR", 3.0),                    # ...superior a THR x ATR (primer cierre que lo cumple)
    n_break=_i("BREAK_LEN", 20),     # ruptura del maximo/minimo de las ultimas N velas
    ema_len=_i("EMA_LEN", 100),      # solo largos sobre la EMA, solo cortos bajo ella
    atr_len=_i("ATR_LEN", 14),
    k_stop=_f("K_STOP", 3.0),        # stop inicial = K_STOP x ATR
    k_trail=_f("K_TRAIL", 3.0),      # trailing = extremo desde la entrada -/+ K_TRAIL x ATR
    st_len=_i("ST_LEN", 10),         # supertrend: periodo del ATR (Pine: 10)
    st_factor=_f("ST_FACTOR", 3.0),  # supertrend: factor (Pine: 3.0)
    exit=_s("ST_EXIT", "st_safe").lower(),   # supertrend: st_safe (cierre del Pine + stop de seguridad) | st (stop en la linea) | atr | st_close (solo backtest/papel)
    st_safe=_f("ST_SAFE", 1.0),      # st_safe: ATR(14) de margen entre la linea del Supertrend y el stop del exchange
    rvol_len=_i("RVOL_LEN", 20),     # volumen relativo = volumen / media de las RVOL_LEN velas anteriores (Pine: 20)
    piv_len=_i("PIV_LEN", 5),        # 2b / 123: velas a cada lado de un pivote (maximo/minimo local)
    b2_bars=_i("B2_BARS", 3),        # 2b: velas maximas para que la falsa ruptura revierta
    bounce_atr=_f("BOUNCE_ATR", 1.0),   # 123: rebote minimo (ATR) sobre el minimo del retroceso
    sl_buf=_f("SL_BUF", 0.1),        # 2b / 123: ATR de margen del stop sobre/bajo el extremo
    max_age=_i("PAT_MAX_AGE", 40),   # 123: velas maximas desde el maximo (punto 1) hasta la señal
    rvol_min=_f("RVOL_MIN", 0.0),    # 0 = sin filtro. El Pine marca "elevado" >= 1.5 y "anormal" >= 2.0. NO validado: pruebalo con comparar_supertrend.py
)


def liq_distance(leverage):
    """Distancia (fraccion del precio de entrada) a la que BingX liquida una posicion AISLADA: 1/apalancamiento - margen de mantenimiento
    - comision taker de cierre. Aproximacion conservadora de la formula de BingX (soporte: 'What Is Forced Liquidation?')."""
    return 1.0 / max(leverage, 1e-9) - MMR_PCT / 100.0 - FEE_PCT / 100.0


def safe_leverage(stop_frac, cap=None):
    """Mayor apalancamiento entero (<= cap) con el que la liquidacion queda a >= LIQ_BUFFER x la distancia del stop. 0 = ni con 1x."""
    cap = LEVERAGE if cap is None else cap
    if LIQ_BUFFER <= 0:
        return cap
    for lev in range(int(cap), 0, -1):
        if liq_distance(lev) >= LIQ_BUFFER * stop_frac:
            return lev
    return 0
