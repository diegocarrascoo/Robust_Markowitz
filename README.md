# Robust Markowitz: Wasserstein CVaR

Portfolio optimization that is robust to uncertainty in the return distribution. The project minimizes **worst-case CVaR** over a Wasserstein ball centred on the empirical distribution. It compares the result with three benchmark portfolios (equal weight, minimum variance and market cap) in a *walk-forward* backtest with transaction costs.

There are two variants of the robust model:

- **WassersteinCVaR**: uses the historical excess returns as they are.
- **WassersteinCVaR_BL**: before optimizing, it recentres the scenarios on the Black-Litterman equilibrium returns, so the (very noisy) historical mean does not drive the weights.

The radius of the ball, ε, is not set by hand. It is calibrated with time-series validation, using only data from before the test period.

---

## Model

### Robust CVaR (Wasserstein)

Given $T$ excess-return scenarios $r_t \in \mathbb{R}^N$, the portfolio loss in each scenario is $L_t = -r_t^\top w$. `WassersteinCVaR` solves:

$$
\min_{w,\ \tau,\ u}\quad \tau + \frac{1}{(1-\beta)\,T}\sum_{t=1}^{T} u_t \;+\; \frac{\varepsilon}{1-\beta}\,\lVert w\rVert_2
$$

$$
\text{s.t.}\quad u_t \ge -r_t^\top w - \tau,\quad u_t \ge 0,\quad w \ge 0,\quad \mathbf{1}^\top w = 1
$$

- The first two terms are the Rockafellar-Uryasev formulation of the empirical CVaR at level $\beta$.
- The third term is the penalty that appears when taking the worst case over all distributions within Wasserstein distance $\le \varepsilon$ of the empirical one (Mohajerin Esfahani & Kuhn, 2018). With $\varepsilon = 0$ you get the classic CVaR back. As $\varepsilon$ grows, the portfolio becomes more diversified (the norm $\lVert w\rVert_2$ shrinks).
- Long-only and fully invested. Solved with `cvxpy` and the `CLARABEL` solver.

### Black-Litterman recentring

`WassersteinCVaRBL` replaces each asset's sample mean with the implied equilibrium return:

$$
\pi = \lambda\,\Sigma\,w_{mkt},\qquad \tilde r_t = r_t - \bar r + \pi
$$

- $\Sigma$ is the covariance matrix estimated with **Ledoit-Wolf**.
- $w_{mkt}$ are the market-cap weights on the rebalancing date.
- $\lambda$ is the risk aversion, fixed at 2.5.

The shape of the distribution (volatilities, tails, correlations) is kept and only its centre changes. No *views* are added: it is the pure equilibrium prior.

### Benchmark portfolios

| Model | Weights |
|---|---|
| `EqualWeight` | $1/N$ in each asset |
| `MinVariance` | $\min\ w^\top \Sigma w$ with Ledoit-Wolf $\Sigma$, long-only |
| `MarketCap` | Proportional to market capitalization |

---

## Methodology

### Backtest (`backtest.py`)

- **Expanding window:** at each rebalancing date $t$ the optimizer sees every row up to and including $t$, and nothing after it.
- **Rebalancing dates:** the last trading day of each week (`'W'`) or month (`'M'`) present in the data. At least `MIN_WINDOW = 252` observations are required before the first one.
- **Weight drift:** between rebalances, weights move with returns. *Turnover* is measured against the weights actually held, not the previous target weights.
- **Costs:** `COST_BPS = 10` bp per unit of *turnover*, charged on the first day after the rebalance. The portfolio starts in cash, so the initial purchase also pays costs.
- Gross returns, net total returns, net excess returns, wealth, weights, *turnover* and costs are all stored.

### Calibrating ε (`calibration.py`)

1. The data are cut at `CALIBRATION_END = 2024-10-31`.
2. For each ε in the grid (`0` plus 10 log-spaced values between `1e-5` and `1e-2`) the full backtest is run. All of its returns are already out-of-sample.
3. Net returns are split into `N_FOLDS = 4` contiguous blocks, and the 95 % CVaR of each block is computed.
4. ε is chosen with the **one-standard-error rule**: the largest (most robust) ε whose mean CVaR is no more than one standard error above the best one. That standard error is computed on the paired, block-by-block differences against the best ε. With `RULE = 'min'` the minimum is taken directly.

If the chosen ε lands on the edge of the grid, a warning suggests widening the grid.

### Evaluation

The backtest is run over the full sample with the chosen ε values, but metrics are only reported from `TEST_START = 2024-11-01`. Wealth is reset to 1 on that date.

| Metric | Excel label | Definition |
|---|---|---|
| CAGR | `CAGR` | Compound annual growth of net wealth |
| Annual volatility | `Vol anual` | Daily standard deviation × √252 |
| Sharpe ratio | `Sharpe` | Mean / std of net excess returns × √252 |
| Daily CVaR 95 % | `CVaR 95% diario` | Mean loss on the worst 5 % of days |
| Max drawdown | `Max drawdown` | Largest drop from a previous peak |
| Average turnover | `Turnover medio` | Mean per rebalance, excluding the initial purchase |
| Total costs | `Costes totales` | Sum of costs over the period |

---

## Structure

```
Robust Markowitz/
├── main.py              # Configuration and full pipeline: calibration → backtest → Excel → charts
├── data.py              # Loading and aligning data, computing excess returns (no look-ahead)
├── estimators.py        # CVaR (Rockafellar-Uryasev), Ledoit-Wolf covariance, market weights, BL recentring
├── optimizers.py        # Optimizer base class and the five models
├── backtest.py          # Walk-forward backtest, summary metrics and test-period slicing
├── calibration.py       # ε selection by time-series validation and the 1-SE rule
├── graphs.py            # Charts built from the results Excel files
├── returns_aligned.csv          # Daily simple returns of the assets
├── market_caps_historical.csv   # Historical market capitalizations
├── tbill_4w_rf.csv              # 4-week US Treasury bill (daily risk-free rate in the RF column)
├── resultados_portfolio_weekly.xlsx    # Results with weekly rebalancing
├── resultados_portfolio_monthly.xlsx   # Results with monthly rebalancing
└── graficos/            # Generated charts (weekly/, monthly/ and frequency comparison)
```

### Data

- **Universe:** 14 assets: PDLB, ERII, HASI, EQUINIX, WMB, ATMOS, DOCEBO, ECOLAB, UNFI, ETSY, TESLA, CLEANENERGY, VANGUARD, SNPE.
- **Period:** daily returns from 2020-01-03 to 2026-10-23 (1,711 trading days).
- **Risk-free rate:** the `RF` column of `tbill_4w_rf.csv` is already a daily decimal rate. That is why `main.py` calls `excess_return_calc` with `rf_in_percent=False, annualized=False`.
- **Alignment:** the risk-free rate and market caps are aligned to the return dates with *forward fill*, so no future data is ever used. If a prior value is missing, the code raises an error.

To use a different universe, replace the three CSV files, keeping the `Date` column and the same tickers in returns and market caps.

---

## Installation

Tested with Python 3.14.

```bash
pip install numpy pandas scikit-learn cvxpy clarabel matplotlib openpyxl
```

## Usage

```bash
python main.py
```

It runs, in this order:

1. The ε calibration for both Wasserstein models, printing the CVaR table by fold.
2. The backtest of the five models.
3. The test-period metrics table.
4. The current weights using all available data.

It then saves everything to `resultados_portfolio_<frequency>.xlsx` and writes the charts to `graficos/`.

To compare frequencies, run `main.py` once with `FREQ = 'W'` and once with `FREQ = 'M'`. Each run writes its own Excel file. The `comparacion_frecuencias.png` chart is created once both exist.

To regenerate only the charts from the saved Excel files, without rerunning the backtest:

```bash
python graphs.py
```

### Parameters (`main.py`)

| Parameter | Value | Description |
|---|---|---|
| `BETA` | `0.95` | CVaR confidence level |
| `LAMBDA_BL` | `2.5` | Risk aversion for the equilibrium returns |
| `FREQ` | `'M'` | Rebalancing frequency (`'W'` or `'M'`) |
| `MIN_WINDOW` | `252` | Minimum observations before the first rebalance |
| `COST_BPS` | `10` | Cost per unit of *turnover*, in basis points |
| `EPSILON_GRID` | `[0] + logspace(-5, -2, 10)` | Grid of Wasserstein radii |
| `N_FOLDS` | `4` | Time blocks used for calibration |
| `RULE` | `'1se'` | ε selection rule (`'1se'` or `'min'`) |
| `CALIBRATION_END` | `'2024-10-31'` | Last date used for calibration |
| `TEST_START` | `'2024-11-01'` | Start of the evaluation period |

### Results Excel file

Sheet names are in Spanish, as written by `main.py`.

| Sheet | Contents |
|---|---|
| `Pesos actuales` | Each model's weights using data up to the last date |
| `Resumen test` | Test-period metrics |
| `Calibracion W` / `Calibracion W_BL` | Mean CVaR, difference from the best, standard error and CVaR by fold for each ε |
| `Exceso de retornos` | Daily excess returns by asset |
| `Riqueza` / `Returns netos` | Daily wealth / net return series for each model |
| `Pesos <model>` | Target weights on each rebalancing date |

### Charts

![Test performance (weekly)](graficos/weekly/rendimiento_test.png)
![Risk-return (weekly)](graficos/weekly/riesgo_retorno.png)
![Frequency comparison](graficos/comparacion_frecuencias.png)

For each frequency, `graficos/<frequency>/` also contains `rendimiento_completo.png` (full backtest, with a line marking the start of the test) and `metricas_test.png`.

---

## Limitations

- **Small universe:** 14 assets. The test period lasts about two years, so Sharpe differences between models are not statistically conclusive.
- **Costs:** the same cost (10 bp) applies to every asset. That is reasonable for large caps and probably too low for small caps.
- **Fixed risk aversion:** $\lambda$ is fixed at 2.5 instead of being estimated.
- **Noisy calibration:** with 4 folds, the standard error behind the 1-SE rule is imprecise.
- **Expanding window:** it gives equal weight to all of history. A rolling window would react faster to regime changes.

## References

- Rockafellar, R. T. & Uryasev, S. (2000). *Optimization of Conditional Value-at-Risk*. Journal of Risk.
- Mohajerin Esfahani, P. & Kuhn, D. (2018). *Data-driven distributionally robust optimization using the Wasserstein metric*. Mathematical Programming.
- Black, F. & Litterman, R. (1992). *Global Portfolio Optimization*. Financial Analysts Journal.
- Ledoit, O. & Wolf, M. (2004). *A well-conditioned estimator for large-dimensional covariance matrices*. Journal of Multivariate Analysis.
- DeMiguel, V., Garlappi, L. & Uppal, R. (2009). *Optimal Versus Naive Diversification: How Inefficient is the 1/N Portfolio Strategy?* The Review of Financial Studies, 22(5), 1915–1953. Shows that, out of sample, no optimized model consistently beats the equally weighted portfolio, which is why `EqualWeight` is used as the benchmark.