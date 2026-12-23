# Robust Markowitz: Wasserstein CVaR

*[English version](README.md)*

Optimización de carteras robusta frente a la incertidumbre en la distribución de los retornos. El proyecto minimiza el **CVaR en el peor caso** dentro de una bola de Wasserstein centrada en la distribución empírica. Lo compara con tres carteras de referencia (equiponderada, mínima varianza y por capitalización) mediante un backtest *walk-forward* con costes de transacción.

Hay dos variantes del modelo robusto:

- **WassersteinCVaR**: usa los excesos de retorno históricos tal cual.
- **WassersteinCVaR_BL**: antes de optimizar, recentra los escenarios en los retornos de equilibrio de Black-Litterman, de modo que la media histórica (muy ruidosa) no influye en los pesos.

El radio de la bola, ε, no se fija a mano: se calibra con validación temporal usando solo datos anteriores al periodo de test.

---

## Modelo

### CVaR robusto (Wasserstein)

Dados $T$ escenarios de excesos de retorno $r_t \in \mathbb{R}^N$, la pérdida de la cartera en cada escenario es $L_t = -r_t^\top w$. El problema que resuelve `WassersteinCVaR` es:

$$
\min_{w,\ \tau,\ u}\quad \tau + \frac{1}{(1-\beta)\,T}\sum_{t=1}^{T} u_t \;+\; \frac{\varepsilon}{1-\beta}\,\lVert w\rVert_2
$$

$$
\text{s.a.}\quad u_t \ge -r_t^\top w - \tau,\quad u_t \ge 0,\quad w \ge 0,\quad \mathbf{1}^\top w = 1
$$

- Los dos primeros términos forman la formulación de Rockafellar-Uryasev del CVaR empírico al nivel $\beta$.
- El tercero es la penalización que aparece al tomar el peor caso sobre todas las distribuciones a distancia de Wasserstein $\le \varepsilon$ de la empírica (Mohajerin Esfahani & Kuhn, 2018). Con $\varepsilon = 0$ se recupera el CVaR clásico. Al aumentar $\varepsilon$, la cartera se diversifica más (la norma $\lVert w\rVert_2$ se reduce).
- Solo posiciones largas, totalmente invertido. Se resuelve con `cvxpy` y el solver `CLARABEL`.

### Recentrado Black-Litterman

`WassersteinCVaRBL` sustituye la media muestral de cada activo por el retorno implícito de equilibrio:

$$
\pi = \lambda\,\Sigma\,w_{mkt},\qquad \tilde r_t = r_t - \bar r + \pi
$$

- $\Sigma$ es la covarianza estimada con **Ledoit-Wolf**.
- $w_{mkt}$ son los pesos por capitalización en la fecha de rebalanceo.
- $\lambda$ es la aversión al riesgo, fijada en 2,5.

Se conserva la forma de la distribución (volatilidades, colas, correlaciones) y solo cambia su centro. No se incorporan *views*: es el prior de equilibrio puro.

### Carteras de referencia

| Modelo | Pesos |
|---|---|
| `EqualWeight` | $1/N$ en cada activo |
| `MinVariance` | $\min\ w^\top \Sigma w$ con $\Sigma$ de Ledoit-Wolf, solo largos |
| `MarketCap` | Proporcional a la capitalización bursátil |

---

## Metodología

### Backtest (`backtest.py`)

- **Ventana expansiva:** en cada fecha de rebalanceo $t$ el optimizador ve todas las filas hasta $t$ inclusive y nada posterior.
- **Fechas de rebalanceo:** el último día hábil de cada semana (`'W'`) o mes (`'M'`) presente en los datos. Requiere al menos `MIN_WINDOW = 252` observaciones antes de la primera.
- **Deriva de pesos:** entre rebalanceos los pesos evolucionan con los retornos. El *turnover* se mide contra los pesos realmente mantenidos, no contra los objetivo anteriores.
- **Costes:** `COST_BPS = 10` pb por unidad de *turnover*, cobrados el primer día tras el rebalanceo. La cartera parte de liquidez, así que la primera compra también paga costes.
- Se guardan los retornos brutos, los netos totales, los netos en exceso, la riqueza, los pesos, el *turnover* y los costes.

### Calibración de ε (`calibration.py`)

1. Se recortan los datos hasta `CALIBRATION_END = 2024-10-31`.
2. Para cada ε de la rejilla (`0` y 10 valores log-espaciados entre `1e-5` y `1e-2`) se ejecuta el backtest completo. Todos sus retornos son ya fuera de muestra.
3. Los retornos netos se dividen en `N_FOLDS = 4` bloques contiguos y se calcula el CVaR 95 % de cada bloque.
4. Se elige ε con la **regla de 1 error estándar**: el mayor ε (el más robusto) cuyo CVaR medio no supera al del mejor en más de un error estándar. Ese error estándar se calcula sobre las diferencias pareadas bloque a bloque frente al mejor ε. Con `RULE = 'min'` se elige directamente el mínimo.

Si el ε elegido queda en el borde de la rejilla, se emite un aviso para ampliarla.

### Evaluación

Se ejecuta el backtest con los ε elegidos sobre toda la muestra, pero las métricas solo se reportan desde `TEST_START = 2024-11-01`. La riqueza se reinicia a 1 en esa fecha.

| Métrica | Definición |
|---|---|
| CAGR | Crecimiento anual compuesto de la riqueza neta |
| Vol anual | Desviación típica diaria × √252 |
| Sharpe | Media / desviación de los excesos netos × √252 |
| CVaR 95 % diario | Pérdida media en el 5 % de peores días |
| Max drawdown | Máxima caída desde un pico previo |
| Turnover medio | Media por rebalanceo, sin contar la compra inicial |
| Costes totales | Suma de costes del periodo |

---

## Estructura

```
Robust Markowitz/
├── main.py              # Configuración y flujo completo: calibración → backtest → Excel → gráficos
├── data.py              # Carga y alineación de datos, cálculo de excesos de retorno (sin look-ahead)
├── estimators.py        # CVaR (Rockafellar-Uryasev), covarianza Ledoit-Wolf, pesos de mercado, recentrado BL
├── optimizers.py        # Clase base Optimizer y los cinco modelos
├── backtest.py          # Backtest walk-forward, métricas resumen y recorte del periodo de test
├── calibration.py       # Selección de ε por validación temporal y regla 1-SE
├── graphs.py            # Gráficos a partir de los Excel de resultados
├── returns_aligned.csv          # Retornos diarios simples de los activos
├── market_caps_historical.csv   # Capitalizaciones bursátiles históricas
├── tbill_4w_rf.csv              # Letra del Tesoro EE. UU. a 4 semanas (tipo libre de riesgo diario en la columna RF)
├── resultados_portfolio_weekly.xlsx    # Resultados con rebalanceo semanal
├── resultados_portfolio_monthly.xlsx   # Resultados con rebalanceo mensual
└── graficos/            # Figuras generadas (weekly/, monthly/ y comparación de frecuencias)
```

### Datos

- **Universo:** 14 activos: PDLB, ERII, HASI, EQUINIX, WMB, ATMOS, DOCEBO, ECOLAB, UNFI, ETSY, TESLA, CLEANENERGY, VANGUARD, SNPE.
- **Periodo:** retornos diarios del 2020-01-03 al 2026-10-23 (1.711 sesiones).
- **Tipo libre de riesgo:** la columna `RF` de `tbill_4w_rf.csv` ya está en tasa diaria decimal. Por eso `main.py` llama a `excess_return_calc` con `rf_in_percent=False, annualized=False`.
- **Alineación:** el tipo libre de riesgo y las capitalizaciones se alinean a las fechas de los retornos con *forward fill*, de modo que nunca se usa un dato futuro. Si falta algún dato previo, el código lanza un error.

Para usar otro universo, basta con sustituir los tres CSV manteniendo la columna `Date` y los mismos tickers en retornos y capitalizaciones.

---

## Instalación

Probado con Python 3.14.

```bash
pip install numpy pandas scikit-learn cvxpy clarabel matplotlib openpyxl
```

## Uso

```bash
python main.py
```

Ejecuta, en este orden:

1. La calibración de ε para los dos modelos Wasserstein, imprimiendo la tabla de CVaR por fold.
2. El backtest de los cinco modelos.
3. La tabla de métricas del test.
4. Los pesos actuales con todos los datos disponibles.

Después guarda todo en `resultados_portfolio_<frecuencia>.xlsx` y genera los gráficos en `graficos/`.

Para comparar frecuencias, ejecuta `main.py` una vez con `FREQ = 'W'` y otra con `FREQ = 'M'`. Cada ejecución escribe su propio Excel. La figura `comparacion_frecuencias.png` se genera cuando existen los dos.

Para regenerar solo los gráficos a partir de los Excel ya guardados, sin repetir el backtest:

```bash
python graphs.py
```

### Parámetros (`main.py`)

| Parámetro | Valor | Descripción |
|---|---|---|
| `BETA` | `0.95` | Nivel de confianza del CVaR |
| `LAMBDA_BL` | `2.5` | Aversión al riesgo para los retornos de equilibrio |
| `FREQ` | `'M'` | Frecuencia de rebalanceo (`'W'` o `'M'`) |
| `MIN_WINDOW` | `252` | Observaciones mínimas antes del primer rebalanceo |
| `COST_BPS` | `10` | Coste por unidad de *turnover*, en puntos básicos |
| `EPSILON_GRID` | `[0] + logspace(-5, -2, 10)` | Rejilla de radios de Wasserstein |
| `N_FOLDS` | `4` | Bloques temporales para la calibración |
| `RULE` | `'1se'` | Regla de selección de ε (`'1se'` o `'min'`) |
| `CALIBRATION_END` | `'2024-10-31'` | Último dato usado para calibrar |
| `TEST_START` | `'2024-11-01'` | Inicio del periodo de evaluación |

### Excel de resultados

| Hoja | Contenido |
|---|---|
| `Pesos actuales` | Pesos de cada modelo con datos hasta la última fecha |
| `Resumen test` | Métricas del periodo de test |
| `Calibracion W` / `Calibracion W_BL` | CVaR medio, diferencia con el mejor, error estándar y CVaR por fold para cada ε |
| `Exceso de retornos` | Excesos de retorno diarios por activo |
| `Riqueza` / `Returns netos` | Series diarias de cada modelo |
| `Pesos <modelo>` | Pesos objetivo en cada fecha de rebalanceo |

---

## Resultados

Periodo de test: 2024-11-01 a 2026-10-23. Con la regla 1-SE, la calibración elige **ε ≈ 0,0046** para los dos modelos Wasserstein en ambas frecuencias.

**Rebalanceo semanal**

| | EqualWeight | MinVariance | MarketCap | WassersteinCVaR | WassersteinCVaR_BL |
|---|---:|---:|---:|---:|---:|
| CAGR | 13,3 % | 13,0 % | 18,5 % | 14,0 % | 14,1 % |
| Vol anual | 17,0 % | 12,2 % | 35,4 % | 14,3 % | 14,3 % |
| Sharpe | 0,58 | **0,73** | 0,54 | 0,70 | 0,71 |
| CVaR 95 % diario | 2,46 % | 1,76 % | 4,76 % | 2,14 % | 2,13 % |
| Max drawdown | −22,1 % | −16,7 % | −39,9 % | −17,4 % | −17,4 % |
| Turnover medio | 3,2 % | 1,8 % | 0,2 % | 2,7 % | 2,7 % |
| Costes totales | 0,33 % | 0,19 % | 0,02 % | 0,28 % | 0,28 % |

**Rebalanceo mensual**

| | EqualWeight | MinVariance | MarketCap | WassersteinCVaR | WassersteinCVaR_BL |
|---|---:|---:|---:|---:|---:|
| CAGR | 12,5 % | 12,7 % | 18,6 % | 13,1 % | 13,2 % |
| Vol anual | 17,0 % | 12,2 % | 35,5 % | 14,4 % | 14,3 % |
| Sharpe | 0,54 | **0,71** | 0,54 | 0,65 | 0,66 |
| CVaR 95 % diario | 2,46 % | 1,76 % | 4,76 % | 2,14 % | 2,14 % |
| Max drawdown | −21,8 % | −16,7 % | −39,9 % | −17,5 % | −17,4 % |
| Turnover medio | 6,5 % | 3,6 % | 1,0 % | 5,2 % | 5,4 % |
| Costes totales | 0,15 % | 0,08 % | 0,02 % | 0,12 % | 0,12 % |

Lectura:

- **Frente a la equiponderada,** los modelos Wasserstein reducen el CVaR (≈ 2,1 % frente a 2,5 %) y el drawdown, y obtienen un CAGR algo mayor. Su riesgo queda entre el de `EqualWeight` y el de `MinVariance`.
- **Frente a `MinVariance`,** esta conserva el mejor Sharpe y el menor riesgo en este periodo. Su contrapartida es una cartera muy concentrada: ATMOS, SNPE y VANGUARD suman ≈ 75 % del peso actual. Los modelos Wasserstein reparten el peso entre los 14 activos, con un máximo ≈ 11 %.
- **`MarketCap`** tiene el CAGR más alto, pero con el doble de volatilidad y de CVaR. Está dominada por TESLA (≈ 52 %) y VANGUARD (≈ 37 %).
- **El recentrado BL** apenas cambia los resultados frente a `WassersteinCVaR`. Con ε calibrado, la penalización de robustez pesa más que el centro de la distribución.
- **El rebalanceo semanal** mejora ligeramente el CAGR y el Sharpe de todos los modelos frente al mensual. Paga más costes totales aunque el *turnover* por rebalanceo sea menor.

### Gráficos

![Rendimiento en test (semanal)](graficos/weekly/rendimiento_test.png)
![Riesgo-retorno (semanal)](graficos/weekly/riesgo_retorno.png)
![Comparación de frecuencias](graficos/comparacion_frecuencias.png)

Para cada frecuencia, `graficos/<frecuencia>/` contiene también `rendimiento_completo.png` (backtest completo con la línea de inicio del test) y `metricas_test.png`.

---

## Limitaciones

- **Universo pequeño:** 14 activos. El periodo de test dura unos dos años, por lo que las diferencias de Sharpe entre modelos no son estadísticamente concluyentes.
- **Costes:** el mismo coste (10 pb) se aplica a todos los activos. Es razonable para grandes capitalizaciones y probablemente bajo para las pequeñas.
- **Aversión al riesgo fija:** $\lambda$ se fija en 2,5 en lugar de estimarse.
- **Calibración ruidosa:** con 4 folds, el error estándar de la regla 1-SE es poco preciso.
- **Ventana expansiva:** da el mismo peso a toda la historia. Una ventana móvil reaccionaría antes a cambios de régimen.

## Referencias

- Rockafellar, R. T. & Uryasev, S. (2000). *Optimization of Conditional Value-at-Risk*. Journal of Risk.
- Mohajerin Esfahani, P. & Kuhn, D. (2018). *Data-driven distributionally robust optimization using the Wasserstein metric*. Mathematical Programming.
- Black, F. & Litterman, R. (1992). *Global Portfolio Optimization*. Financial Analysts Journal.
- Ledoit, O. & Wolf, M. (2004). *A well-conditioned estimator for large-dimensional covariance matrices*. Journal of Multivariate Analysis.
- DeMiguel, V., Garlappi, L. & Uppal, R. (2009). *Optimal Versus Naive Diversification: How Inefficient is the 1/N Portfolio Strategy?* The Review of Financial Studies, 22(5), 1915–1953. Muestra que, fuera de muestra, ningún modelo optimizado supera de forma consistente a la cartera equiponderada, motivo por el que `EqualWeight` se usa como referencia.
