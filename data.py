import numpy as np
import pandas as pd

#In our case as we will only work with US stocks we will use the 30 day treasury bill as the RF
#Change the code based on what are we going to use to calculate the excess return
#The lenght of RF has to be equal to the amount of returns
def excess_return_calc(returns: pd.DataFrame, rf: pd.Series, rf_in_percent: bool = True, annualized: bool = True, days_per_year: int = 252) -> pd.DataFrame:
    #This is to check the order of the df just in case
    rf = rf.sort_index()
    #Forward fill: never uses future data
    rf_adj = rf.reindex(returns.index, method= 'ffill') 
    if rf_adj.isna().any():
        raise ValueError(f"No hay r_f para {rf_adj.isna().sum()} fechas (la primera es {rf_adj[rf_adj.isna()].index[0].date()})")
    if rf_in_percent:
        rf_adj = rf_adj / 100
    if annualized:
        rf_adj = rf_adj / days_per_year
    return returns.sub(rf_adj, axis= 0) #axis=0 aligns by rows (dates) instead of by columns

#Just to get the market caps and check the data is in the correct format
def load_market_caps(path: str, tickers: pd.Index) -> pd.DataFrame:
    caps = pd.read_csv(path, index_col= 'Date', parse_dates= True).sort_index()
    if caps.index.duplicated().any():
        raise ValueError("Hay fechas repetidas en las capitalizaciones")
    missing = [t for t in tickers if t not in caps.columns]
    if missing:
        raise ValueError(f"Faltan capitalizaciones para: {missing}")
    return caps[tickers] #Same order as the return columns

#And this one just checks that the data just have positive market caps
def align_market_caps(caps: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    caps_adj = caps.reindex(dates, method= 'ffill') #Last known value: no look-ahead
    if caps_adj.isna().any().any():
        first_nan = caps_adj[caps_adj.isna().any(axis= 1)].index[0].date()
        raise ValueError(f"Hay fechas sin capitalizacion previa (la primera es {first_nan})")
    if (caps_adj <= 0).any().any():
        raise ValueError("Todas las capitalizaciones han de ser positivas")
    return caps_adj
