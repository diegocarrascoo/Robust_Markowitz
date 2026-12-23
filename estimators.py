import numpy as np
from sklearn.covariance import LedoitWolf

#tau is the variable we will use to get the exp CVaR 
def find_tau(losses: np.ndarray, beta: float) -> float:
    losses = np.asarray(losses, dtype= float)
    k = round(len(losses) * (1 - beta), 10)
    if k < 1:
        raise ValueError(f"Con T = {len(losses)} y beta = {beta} no hay ningun escenario en la cola.")
    sorted_losses = np.sort(losses)[::-1] #De mayor a menor
    return float(sorted_losses[int(np.ceil(k)) - 1]) 

#This calculates the exp CVaR using RU
def CVaR_exp(losses: np.ndarray, beta: float) -> float:
    losses = np.asarray(losses, dtype= float)
    tau = find_tau(losses, beta)
    k = len(losses) * (1 - beta)
    return float(tau + np.maximum(losses - tau, 0).sum() / k) #Rockafellar-Uryasev evaluated the optimum tau

#Getting the market weights, based on the market caps
def get_market_weights(market_cap:np.ndarray) -> np.array:
    market_cap = np.asarray(market_cap, dtype= float)
    if not np.all(np.isfinite(market_cap)):
        raise ValueError("Hay capitalizaciones vacias")
    if np.any(market_cap <= 0):
        raise ValueError(f'Todas las capitalizaciones han de ser positivas')
    return market_cap/np.sum(market_cap)

# Sigma is the covariance matrix
def get_sigma(returns: np.ndarray):
    return LedoitWolf().fit(np.asarray(returns, dtype= float)).covariance_

#pi is what we use in BL to recenter the excess returns
def get_pi_BL(lambda_BL: float, sigma:np.ndarray, market_cap: np.ndarray) -> np.ndarray:
    return lambda_BL * sigma @ get_market_weights(market_cap)

def recentering_BL(returns: np.ndarray, lambda_BL: float, market_cap: np.ndarray) -> np.ndarray:
    pi_BL = get_pi_BL(lambda_BL=lambda_BL, sigma = get_sigma(returns=returns), market_cap=market_cap)
    return returns - np.mean(returns, axis= 0) + pi_BL