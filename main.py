import numpy as np
import pandas as pd
from data import excess_return_calc, load_market_caps, align_market_caps
from optimizers import EqualWeight, MinVariance, MarketCap, WassersteinCVaR, WassersteinCVaRBL
from backtest import run_backtest, summary_stats, slice_results
from calibration import calibrate_epsilon
import matplotlib.pyplot as plt
from graphs import make_report

#Configuration
BETA = 0.95 #The interval of confidence, normally 95%
LAMBDA_BL = 2.5 #Instead of calculating we set it because with the amount of data we have we could get strange numbers and as this relates to the aversion of risk most results doesn't make sense so is normally used a number between 2.5 and 3
FREQ = 'M' #I have choosed monthly but could use weekly, just the frequency of rebalancing, the more rebalancing the more costs
MIN_WINDOW = 252 #Amount of history before first optimization, we need enough rows for the covariance matrix, as we only have 14 stocks for this project 252 is enough, but maybe a little low
COST_BPS = 10 #I should change this because this is the cost of rebalancing per unit of turnover, and for big caps is reasonable, but for small caps is probably too low and this program uses the same costs for every stock
#Calibration
EPSILON_GRID = [0.0] + list(np.logspace(-5, -2, 10)) #This way the grid covers from 0 to the value of epsilon for the equal weights
N_FOLDS = 4 #This depends on the amount of data, as we said 252 is reasonable window we use 4 folds to check for the out of sample days
RULE = '1se'
CALIBRATION_END = '2024-10-31' #Epsilon is chosen with data up to here
TEST_START = '2024-11-01' #Results are only reported from here on
#Output
FREQ_NAMES = {'W': 'weekly', 'M': 'monthly'}
RESULTS_FILE = f"resultados_portfolio_{FREQ_NAMES.get(FREQ, FREQ)}.xlsx" #One file per frequency, so one run does not overwrite the other

df_returns = pd.read_csv('returns_aligned.csv', index_col= 'Date', parse_dates= True)
df_marketcaps = align_market_caps(load_market_caps('market_caps_historical.csv', df_returns.columns), df_returns.index)
df_RF = pd.read_csv('tbill_4w_rf.csv', index_col= 'Date', parse_dates= True)['RF']
df_excess = excess_return_calc(df_returns, df_RF, rf_in_percent= False, annualized= False)

#Calibrate epsilon for each Wasserstein model
eps_W, table_W = calibrate_epsilon(lambda eps: WassersteinCVaR(epsilon= eps, beta= BETA), EPSILON_GRID,
                                   df_returns, df_excess, df_marketcaps, CALIBRATION_END, N_FOLDS, BETA, RULE,
                                   FREQ, MIN_WINDOW, COST_BPS)
eps_BL, table_BL = calibrate_epsilon(lambda eps: WassersteinCVaRBL(lambda_BL= LAMBDA_BL, epsilon= eps, beta= BETA), EPSILON_GRID,
                                     df_returns, df_excess, df_marketcaps, CALIBRATION_END, N_FOLDS, BETA, RULE,
                                     FREQ, MIN_WINDOW, COST_BPS)
print(f"Epsilon WassersteinCVaR: {eps_W:.6f}")
print(table_W.round(5).to_string())
print(f"\nEpsilon WassersteinCVaR_BL: {eps_BL:.6f}")
print(table_BL.round(5).to_string())

#Backtest over all the data with the chosen epsilons
optimizers = {
    'EqualWeight': EqualWeight(),
    'MinVariance': MinVariance(),
    'MarketCap': MarketCap(),
    'WassersteinCVaR': WassersteinCVaR(epsilon= eps_W, beta= BETA),
    'WassersteinCVaR_BL': WassersteinCVaRBL(lambda_BL= LAMBDA_BL, epsilon= eps_BL, beta= BETA),
}
results = {name: run_backtest(opt, df_returns, df_excess, df_marketcaps, FREQ, MIN_WINDOW, COST_BPS)
           for name, opt in optimizers.items()}

#Report only the test period
summary = pd.DataFrame({name: summary_stats(slice_results(res, TEST_START), beta= BETA) for name, res in results.items()})
print(f"\nTest ({TEST_START} en adelante):")
print(summary.round(4).to_string())
#Current weights
last_date = df_returns.index[-1]
current_weights = pd.DataFrame({name: opt.obtain_weights(df_excess.to_numpy(), df_marketcaps.loc[last_date].to_numpy())
                                for name, opt in optimizers.items()}, index= df_returns.columns)
print(f"\nPesos actuales (con datos hasta {last_date.date()}):")
print((current_weights * 100).round(2).to_string())

#Export everything to Excel
with pd.ExcelWriter(RESULTS_FILE) as writer:
    current_weights.to_excel(writer, sheet_name= 'Pesos actuales')
    summary.to_excel(writer, sheet_name= 'Resumen test')
    table_W.to_excel(writer, sheet_name= 'Calibracion W')
    table_BL.to_excel(writer, sheet_name= 'Calibracion W_BL')
    df_excess.to_excel(writer, sheet_name= 'Exceso de retornos')
    pd.DataFrame({name: res['wealth'] for name, res in results.items()}).to_excel(writer, sheet_name= 'Riqueza')
    pd.DataFrame({name: res['returns_net'] for name, res in results.items()}).to_excel(writer, sheet_name= 'Returns netos')
    for name, res in results.items():
        res['weights'].to_excel(writer, sheet_name= f'Pesos {name}'[:31]) #Excel allows 31 characters at most
print(f"\nResultados guardados en {RESULTS_FILE}")

#Graphs
make_report({'Weekly': 'resultados_portfolio_weekly.xlsx', 'Monthly': 'resultados_portfolio_monthly.xlsx'},
            TEST_START, out_dir= 'graficos')
plt.show()