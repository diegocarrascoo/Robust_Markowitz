import numpy as np
import pandas as pd
from optimizers import Optimizer
from estimators import CVaR_exp

#This decides when the portfolio is rebalanced
def get_rebalance_dates(dates: pd.DatetimeIndex, freq: str, min_window: int) -> pd.DatetimeIndex:
    #Last trading day of each period that exists in the data
    last_days = dates.to_series().groupby(dates.to_period(freq)).max()
    rebalance = pd.DatetimeIndex(last_days.values)
    rebalance = rebalance[rebalance >= dates[min_window - 1]] #Enough history for the first window
    return rebalance[rebalance < dates[-1]] #Rebalancing on the last row is useless

#this accounts for the not trading, as the weights get redistributed by the differece in the returns
def drift_weights(weights: np.ndarray, returns: np.ndarray) -> np.ndarray:
    grown = weights * (1 + returns)
    return grown / grown.sum()

def run_backtest(optimizer: Optimizer, total_returns: pd.DataFrame, excess_returns: pd.DataFrame,
                 market_caps: pd.DataFrame, freq: str = 'M', min_window: int = 252, cost_bps: float = 10) -> dict:
    if not (total_returns.index.equals(excess_returns.index) and total_returns.index.equals(market_caps.index)):
        raise ValueError("Los returns totales, en exceso y las capitalizaciones han de tener las mismas fechas")
    if not (total_returns.columns.equals(excess_returns.columns) and total_returns.columns.equals(market_caps.columns)):
        raise ValueError("Los returns totales, en exceso y las capitalizaciones han de tener los mismos tickers")

    dates = total_returns.index
    R_total = total_returns.to_numpy()
    R_excess = excess_returns.to_numpy()
    caps = market_caps.to_numpy()
    rebalance_dates = get_rebalance_dates(dates, freq, min_window)
    rebalance_pos = dates.get_indexer(rebalance_dates)

    n_assets = R_total.shape[1]
    w_current = np.zeros(n_assets) #Start in cash: the first rebalance pays for buying everything
    weights_log, turnover_log, cost_log = [], [], []
    gross_total, net_total, net_excess, holding_dates = [], [], [], []

    #This is the main loop
    for i, t in enumerate(rebalance_pos):
        #Expanding window: every row up to t (included), nothing after t
        w_target = optimizer.obtain_weights(R_excess[: t + 1], caps[t])
        turnover = np.abs(w_target - w_current).sum()
        cost = turnover * cost_bps / 10_000
        weights_log.append(w_target)
        turnover_log.append(turnover)
        cost_log.append(cost)

        #Hold from t+1 to the next rebalance date (included), or to the end of the data
        end = rebalance_pos[i + 1] if i + 1 < len(rebalance_pos) else len(dates) - 1
        w = w_target
        for s in range(t + 1, end + 1):
            r_gross = w @ R_total[s]
            r_excess = w @ R_excess[s]
            #The rebalancing cost at t is paid out of the first holding day
            paid = cost if s == t + 1 else 0.0
            gross_total.append(r_gross)
            net_total.append((1 + r_gross) * (1 - paid) - 1)
            net_excess.append(r_excess - paid * (1 + r_gross))
            holding_dates.append(dates[s])
            w = drift_weights(w, R_total[s])
        w_current = w #Drifted weights: what we really hold before the next rebalance

    holding_index = pd.DatetimeIndex(holding_dates)
    returns_net = pd.Series(net_total, index= holding_index, name= 'net_total')
    return {
        'returns_gross': pd.Series(gross_total, index= holding_index, name= 'gross_total'),
        'returns_net': returns_net,
        'excess_net': pd.Series(net_excess, index= holding_index, name= 'net_excess'),
        'wealth': (1 + returns_net).cumprod().rename('wealth'),
        'weights': pd.DataFrame(weights_log, index= rebalance_dates, columns= total_returns.columns),
        'turnover': pd.Series(turnover_log, index= rebalance_dates, name= 'turnover'),
        'costs': pd.Series(cost_log, index= rebalance_dates, name= 'costs'),
    }

def summary_stats(results: dict, beta: float = 0.95, periods_per_year: int = 252) -> pd.Series:
    r = results['returns_net']
    ex = results['excess_net']
    wealth = results['wealth']
    years = len(r) / periods_per_year
    return pd.Series({
        'CAGR': wealth.iloc[-1] ** (1 / years) - 1,
        'Vol anual': r.std() * np.sqrt(periods_per_year),
        'Sharpe': ex.mean() / ex.std() * np.sqrt(periods_per_year),
        f'CVaR {beta:.0%} diario': CVaR_exp(-r.to_numpy(), beta),
        'Max drawdown': (wealth / wealth.cummax() - 1).min(),
        'Turnover medio': results['turnover'].iloc[1:].mean(), #Without the initial purchase
        'Costes totales': results['costs'].sum(),
    })
def slice_results(results: dict, start: str, end: str = None) -> dict:
    sliced = {key: value.loc[start:end] for key, value in results.items() if key != 'wealth'}
    sliced['wealth'] = (1 + sliced['returns_net']).cumprod().rename('wealth') #Starts again from 1
    return sliced