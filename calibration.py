import warnings #This is for non-fatal warnings
import numpy as np
import pandas as pd
from typing import Callable
from optimizers import Optimizer
from estimators import CVaR_exp
from backtest import run_backtest

#We get the CVaR at every fold, for that we divide the returns by the number of folds
#We use different folds so we can check that the best epsilon for the whole period applies to smaller sample periods of time 
#We only get one epsilon but n_folds CVaR values to check
def fold_scores(returns: pd.Series, n_folds: int, beta: float) -> np.ndarray:
    #Contiguous blocks in time order: each one is an out-of-sample validation period
    blocks = np.array_split(returns.to_numpy(), n_folds)
    return np.array([CVaR_exp(-block, beta) for block in blocks])

def calibrate_epsilon(make_optimizer: Callable[[float], Optimizer], epsilon_grid: list,
                      total_returns: pd.DataFrame, excess_returns: pd.DataFrame, market_caps: pd.DataFrame,
                      calibration_end: str, n_folds: int, beta: float, rule: str = '1se',
                      freq: str = 'M', min_window: int = 252, cost_bps: float = 10) -> tuple:
    #Only data up to calibration_end: the test period is never seen while choosing epsilon
    R_total = total_returns.loc[:calibration_end]
    R_excess = excess_returns.loc[:calibration_end]
    caps = market_caps.loc[:calibration_end]

    #We want to get a value for each epsilon of the grid
    scores = {}
    for eps in sorted(epsilon_grid):
        #Walk-forward backtest: every return in returns_net is already out-of-sample
        print(f"  Calibrando epsilon = {eps:.6f}...", flush= True)
        res = run_backtest(make_optimizer(eps), R_total, R_excess, caps, freq, min_window, cost_bps)
        scores[eps] = fold_scores(res['returns_net'], n_folds, beta)
    folds = pd.DataFrame(scores).T
    folds.columns = [f'fold {k + 1}' for k in range(n_folds)]
    folds.index.name = 'epsilon'

    mean = folds.mean(axis= 1)
    best = mean.idxmin()
    #Paired with the best epsilon: all of them face the same market in each fold, so we compare fold by fold
    diff = folds.sub(folds.loc[best], axis= 1)
    se_diff = diff.std(axis= 1, ddof= 1) / np.sqrt(n_folds)
    table = pd.concat([mean.rename('CVaR medio'), (mean - mean[best]).rename('Dif vs mejor'),
                       se_diff.rename('SE dif'), folds], axis= 1)

    if rule == 'min':
        chosen = best
    elif rule == '1se':
        #Conservative: the largest (most robust) epsilon not clearly worse than the best
        candidates = table.index[table['Dif vs mejor'] <= se_diff]
        chosen = candidates[candidates >= best].max()
    else:
        raise ValueError(f"Regla desconocida: {rule}. Usa 'min' o '1se'")
    if chosen == max(epsilon_grid):
        warnings.warn(f"Epsilon elegido ({chosen}) en el borde del grid: amplia el grid")
    return float(chosen), table