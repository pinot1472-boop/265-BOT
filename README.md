# EXPERIMENTO2 · versión mejorada

Bot de momentum 4h para BingX (futuros USDT). **Por defecto solo registra operaciones en papel; no envía órdenes.**

## Estado honesto (con tus propios datos)
- Screener (240 configuraciones): ninguna con t >= 2 en test; correlación train→test del R medio = −0.04.
- La regla del bot (momentum 48 velas > 3 ATR, stop y trailing 3 ATR): train +0.099 R, test +0.022 R (t 0.56) en 2 años; en tu última
  corrida de `comparar_gestion.py` (540 días): test +0.098 R, t 1.29. **No es una ventaja demostrada.**
- Ninguna variante de gestión (break-even, parcial, trailing apretado, salida por tiempo, pullback) mejora la base en train y test a la vez.
- Las horas 12-20 UTC salen algo mejores, pero sin significación (3 de 20 combinaciones lo igualan por azar).
- Por eso las reglas de señal y salida **no se han tocado**: cambiarlas sin evidencia solo añade sobreajuste.
  Lo que se ha mejorado es la robustez, el control de riesgo y la medición.

## Supertrend + volumen relativo (los dos Pine) · NUEVO, sin validar
`STRATEGY=supertrend` añade la regla del Pine "Supertrend - Optimised Exit" y, opcionalmente, el filtro "QN RelVol". **Por defecto no cambia nada**
(`STRATEGY=momentum`). Sirve en `bot.py` (papel), `main.py` (papel/real), `backtest.py` y `comparar_supertrend.py`.

**Honestidad primero.** Tu propio `screener.py` ya probó Supertrend 10x3 y 14x2 y ninguna configuración tuvo t >= 2 en test. La evidencia académica de
tendencia en cripto (Zarattini, Pagani y Barbon, 2025: ensamble Donchian, solo largos, **velas diarias**, sizing por volatilidad) no se traslada
automáticamente a 4h con 60 altcoins y costes de 0,16 % ida y vuelta. Y la tabla "Optimised Exit" del Pine elige entre 40 salidas mirando el mismo
histórico donde las mide: es sobreajuste por construcción (`--optimiza-salida` lo repite bien: elige en train, mide en test).

**Cómo se traduce el Pine** (y un detalle que importa):
- Entrada: al cierre de la vela en que el Supertrend gira. Stop-and-reverse: el giro que cierra una operación abre la contraria en la misma vela.
- El Pine **solo sale al cierre** de la vela en que el cierre rebasa la línea. Si pones el stop justo en la línea (`ST_EXIT=st`), sales en cada mecha que la
  roza: medido con datos sintéticos, 0 % de las salidas son "giro al cierre" frente a ~70 % con `st_safe`. **No es la misma estrategia.**
- `ST_EXIT=st_safe` (por defecto): salida al cierre como el Pine + stop de seguridad en el exchange a `ST_SAFE` ATR (1) más allá de la línea, que sube con ella.
  En real hace falta un stop: el Pine no tiene ninguno.
- `RVOL_MIN`: solo giros con volumen / media de las 20 velas anteriores >= RVOL_MIN (la vela actual no entra en su media, igual que el Pine; volumen no fiable = descartado).

```
python comparar_supertrend.py --symbols 60 --days 540                     # 7 candidatas + referencia momentum, train/test, costes x2, funding
python comparar_supertrend.py --optimiza-salida                           # el "Optimised Exit" del Pine con train/test
python backtest.py --tfs 4h --strategy supertrend --rvol-min 1.5          # una variante suelta
STRATEGY=supertrend DATA_DIR=/data/st python bot.py                       # papel, en carpeta aparte para no mezclar con momentum
python selftest_supertrend.py                                             # mecánica: réplica exacta de ta.supertrend, backtest = papel = trader
```
Las variantes de `comparar_supertrend.py` están fijadas antes de mirar resultados; con 7 candidatas cabe esperar por azar alguna con t > 2 (~16 %).
Solo vale una que mejore a la referencia en TRAIN y TEST, aguante costes x2 y funding, y luego se sostenga en papel con datos nuevos.

## Patrones 2B y 123 · NUEVO, sin validar
`STRATEGY=2b` o `STRATEGY=123` (en `bot.py`, `main.py`, `backtest.py`; comparación con `python comparar_supertrend.py --set patrones`). Funcionan en techo (corto) **y en suelo (largo)**:
el detector del suelo es el mismo sobre el gráfico invertido (probado: el gráfico espejo da las mismas velas con dirección contraria).
Un pivote = máximo/mínimo de `PIV_LEN` velas a cada lado, confirmado `PIV_LEN` velas después, así que **nunca se mira al futuro** (probado cortando la serie en 14 puntos distintos).

Cómo se concretan tus definiciones (las decisiones que tuve que tomar; cambian los resultados, así que están en variables):
- **2B**: una vela supera el último máximo confirmado (que no hubiera sido superado antes) y el precio vuelve a **cerrar** por debajo de él en `B2_BARS` (3) velas o menos
  sin haber cerrado por encima entre medias ("sin consolidarse"). Entrada al cierre de esa vela; stop = nuevo máximo + `SL_BUF` (0,1) ATR. Una señal por máximo.
- **123**: tendencia alcista = dos últimos mínimos confirmados crecientes (esa es la línea de tendencia). (1) un cierre rompe la línea; (2) el rebote desde el mínimo del
  retroceso **no supera el máximo anterior** y sube al menos `BOUNCE_ATR` (1) ATR; (3) un cierre pierde el mínimo del retroceso. Entrada al cierre; stop = máximo del rebote + `SL_BUF` ATR.
  Caduca a las `PAT_MAX_AGE` (40) velas del máximo.
- Salida de ambos: stop estructural + trailing `K_TRAIL` (3) ATR, la misma de momentum. Con stops tan cortos el filtro de coste (`MAX_COST_R`) descarta las señales con
  desbordamiento mínimo, que es lo que quieres: una mecha de 0,2 % no es una falsa ruptura operable tras comisiones.
- Son patrones discrecionales: la forma exacta de fijar "máximo anterior" y "línea de tendencia" mueve los resultados. Por eso `comparar_supertrend.py --set patrones` prueba solo 4
  candidatas fijadas de antemano (2B y 123 con pivote 5 y 8; ~9 % de que alguna dé t > 2 por azar) y las compara con la referencia con train/test y costes ×2.

## Apalancamiento: no es lo que decide el riesgo
El tamaño de la posición sale del riesgo (`RISK_PCT` / distancia al stop); el apalancamiento solo decide cuánto margen inmovilizas **y a qué distancia te liquidan**.
Liquidación BingX en margen aislado ≈ 1/apalancamiento − mantenimiento (0,4–0,5 %) − comisión: x5 → 19 %, x10 → 9,4 %, x14 → 6,6 %, x20 → 4,5 %.
Si la liquidación queda más cerca que tu stop, manda la liquidación (pierdes todo el margen), no tu stop.

| Opción (margen × apal.) | Nocional | Liquida a | Stop 3 % | Stop 5 % | Stop 8 % | Stop 12 % |
|---|---|---|---|---|---|---|
| 10 USDT x10 | 100 | 9,4 % | −3 (30 %) | −5 (50 %) | −8 (80 %) | **liquida** (−10) |
| 10 USDT x5 | 50 | 19,4 % | −1,5 (15 %) | −2,5 (25 %) | −4 (40 %) | −6 (60 %) |
| 5 USDT x14 | 70 | 6,6 % | −2,1 (42 %) | −3,5 (70 %) | **liquida** (−5) | **liquida** (−5) |
| 5 USDT x20 | 100 | 4,5 % | −3 (60 %) | **liquida** (−5) | **liquida** (−5) | **liquida** (−5) |

Con stops de 3 ATR en 4h (típicamente 5-12 % del precio en altcoins) x14 y x20 se liquidan antes que el stop casi siempre, y x10 en los stops anchos.
Además estas señales aciertan 35-45 %: en 100 operaciones, una racha de 8 pérdidas seguidas tiene ~49 % de probabilidad con win 40 % (~69 % con 35 %).
Si cada stop te cuesta 5 % de la cuenta, esa racha es −34 %.

Lo que hace el bot ahora (`trader.py`): riesgo fijo por operación, `LEVERAGE` como techo (3 por defecto; 5 es razonable), y por operación baja el apalancamiento hasta que la
liquidación quede a `LIQ_BUFFER` (2) veces la distancia del stop; si ni con x1 llega, no opera. `python apalancamiento.py --file st_trades_full.csv --variant "ST 10x3 · cierre + stop seguridad" --equity 100`
reproduce tus cuatro opciones y el dimensionado por riesgo sobre las operaciones reales del backtest (con la excursión adversa máxima de cada una).
Ni el apalancamiento ni el tamaño crean ventaja: solo escalan la que haya.

## Arranque rápido
```
pip install -r requirements.txt
python bot.py                 # bucle: despierta en cada cierre de vela 4h (papel)
python bot.py --once          # un solo ciclo (prueba)
python bot.py --report        # estadísticas: cerradas, abiertas a mercado y cuánto falta para poder juzgar
```
Variables opcionales: `DATA_DIR` (carpeta del estado y del CSV; en Railway, un Volume como `/data`), `TELEGRAM_BOT_TOKEN`,
`TELEGRAM_CHAT_ID`, `BINGX_BASE_URL`, `PAPER_MAX_SAME_DIR`. El `Procfile` ahora arranca `bot.py` (el modo papel sencillo);
`main.py` es el bot completo con modo real y sigue disponible (`python main.py`, con `DRY_RUN=true` por defecto).

## Flujo de trabajo recomendado
1. Deja `bot.py` en papel y **con todas las señales** (sin topes) para juntar datos nuevos lo antes posible.
2. `python bot.py --report` cuando quieras: ahora incluye las operaciones **abiertas valoradas a mercado**. Con trailing, las
   ganadoras siguen abiertas; mirar solo las cerradas sesga el resultado en contra.
3. Con 300+ cerradas: `python analiza_csv.py --file paper_trades.csv` (train/test, costes ×2, sin mejores monedas, LONG/SHORT, cuenta simulada).
4. `python analiza_horas.py --file paper_trades.csv` para ver si alguna franja horaria se sostiene con datos nuevos.
5. `python comparar_gestion.py --symbols 60 --days 540` para probar variantes de entrada/gestión (con tope por dirección).
6. Solo si todo pasa y tras semanas en papel: `DRY_RUN=false` en `main.py`, con `RISK_PCT` bajo (0.25-0.5) y `MAX_SAME_DIR=3`.

## Qué se ha añadido o corregido
| Cambio | Archivo |
|---|---|
| `STRATEGY=supertrend` (Pine Supertrend + RVOL), salida `st_safe`, stop-and-reverse, modo papel y real | `strategy.py`, `indicators.py`, `config.py`, `bot.py`, `main.py`, `trader.py`, `backtest.py` |
| Patrones 2B y 123 (techo y suelo, causales, stop estructural) en bot, backtest y comparador | `strategy.py`, `config.py`, `bot.py`, `main.py`, `backtest.py`, `comparar_supertrend.py` |
| Comparador de 7 variantes con train/test + "Optimised Exit" honesto | `comparar_supertrend.py` |
| Apalancamiento por operación según la liquidación de BingX + análisis de tus opciones | `config.py`, `trader.py`, `apalancamiento.py` |
| Cierre idempotente (el monitor y el ciclo ya no pueden duplicar un cierre) | `trader.py` |
| Informe con abiertas a mercado y R latente en los avisos de Telegram | `bot.py` |
| Tope de posiciones del mismo lado (las señales llegan en oleadas del mismo signo: 8-12 largos a la vez son una sola apuesta). Real: `MAX_SAME_DIR=3`; papel: 0 por defecto para juntar datos | `config.py`, `main.py`, `trader.py`, `bot.py --max-dir` |
| Simulador de entrada/gestión sobre las mismas señales, validado contra `backtest.simulate` (657 operaciones, 0 diferencias) | `gestion.py`, `comparar_gestion.py`, `selftest_gestion.py` |
| Análisis por hora con prueba honesta (elegir con train, medir en test, comparar con todas las combinaciones) | `analiza_horas.py` |
| Faltaba `requirements.txt`; los dos `.env.example` eran idénticos (ahora uno solo, `.env.example`) | raíz |
| `experimentos.py` importaba funciones que ya no existen (`load_data`, `run_qm`): movido a `obsoleto/` | `obsoleto/` |

## Qué NO cambia (y por qué)
Señal (momentum 48 × 3 ATR), stop inicial 3 ATR, trailing 3 ATR, costes (0.05 % + 0.03 % por lado) y una operación por moneda:
son la regla que el backtest, el papel y el real comparten. Si algún día cambias algo, cámbialo en `strategy.py` y vuelve a pasar
`backtest.py`, `analiza_csv.py` y papel con datos nuevos.

## Pruebas incluidas
- `python selftest.py`: el buscador no debe encontrar ventaja en ruido y sí en momentum inyectado.
- `python selftest_gestion.py`: el simulador de gestión reproduce exactamente al del bot.
- `python selftest_patrones.py`: 2B y 123 disparan en lo diseñado y no en lo contrario, espejo exacto techo/suelo, **ninguna regla mira al futuro**, y papel = backtest.
- `python selftest_supertrend.py`: réplica exacta de `ta.supertrend`, RVOL como el Pine, salidas, backtest = comparador = bot de papel = trader, y la ruta REAL con un exchange simulado.

*Esto es investigación, no asesoramiento financiero. Operar futuros con apalancamiento puede perder todo el capital.*
