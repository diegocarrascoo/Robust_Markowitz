from abc import ABC, abstractmethod
import cvxpy as cp
import numpy as np
from typing import Optional
from estimators import get_sigma, get_market_weights, get_pi_BL, recentering_BL

class Optimizer(ABC):
    @abstractmethod
    def obtain_weights(self, excess_returns: np.ndarray, market_cap: Optional[np.ndarray] = None) -> np.ndarray:
        pass
    def _base_constraints(self, w: cp.Variable) -> list:
        return [w >= 0, cp.sum(w) == 1, w <= 0.13]
    def _solve(self, problem: cp.Problem, w: cp.Variable) -> np.ndarray:
        problem.solve(solver= cp.CLARABEL)
        if problem.status != cp.OPTIMAL:
            raise RuntimeError(f"El optimizador no ha encontrado una solucion optima: {problem.status}")
        weights_clean = np.clip(w.value, a_min= 0, a_max= None)
        return weights_clean / np.sum(weights_clean)

class MinVariance(Optimizer):
    def obtain_weights(self, excess_returns: np.ndarray, market_cap: Optional[np.ndarray] = None) -> np.ndarray:
        sigma = get_sigma(excess_returns)
        w = cp.Variable(excess_returns.shape[1])
        constraints = self._base_constraints(w)
        prob = cp.Problem(cp.Minimize(w.T @ sigma @ w), constraints)
        return self._solve(problem= prob, w= w)

class EqualWeight(Optimizer):
    def obtain_weights(self, excess_returns: np.ndarray, market_cap: Optional[np.ndarray] = None) -> np.ndarray:
        w = np.full(excess_returns.shape[1], 1 / excess_returns.shape[1])
        return w

class MarketCap(Optimizer): 
    def obtain_weights(self, excess_returns: np.ndarray, market_cap: Optional[np.ndarray] = None) -> np.ndarray:
        if market_cap is None:
            raise ValueError('No se han pasado las capitalizaciones correctamente')
        if len(market_cap) != excess_returns.shape[1]:
            raise ValueError(f'Hay un numero diferente de inputs para los retornos ({excess_returns.shape[1]}) y las capitalizaciones ({market_cap.size})')
        return get_market_weights(market_cap)

class WassersteinCVaR(Optimizer):
    def __init__(self, epsilon: float, beta: float):
        self.epsilon = epsilon
        self.beta = beta
        if self.epsilon < 0:
            raise ValueError('Epsilon no puede ser negativo')
        if self.beta <= 0 or self.beta >= 1:
            raise ValueError('El valor de beta ha de estar entre 0 y 1')
    def obtain_weights(self, excess_returns: np.ndarray, market_cap: Optional[np.ndarray] = None) -> np.ndarray:
        w = cp.Variable(excess_returns.shape[1])
        tau = cp.Variable()
        L_t = -excess_returns @ w
        k = (1-self.beta)*excess_returns.shape[0]
        if k < 1: 
            raise ValueError(f"Con T = {excess_returns.shape[0]} y beta = {self.beta} no hay ningun escenario en la cola.")
        u_t = cp.Variable(excess_returns.shape[0])
        const_ut = [u_t >= L_t - tau, u_t >= 0]
        constraints = self._base_constraints(w) + const_ut
        prob = cp.Problem(cp.Minimize(tau + cp.sum(u_t)/k + (self.epsilon* cp.norm(w, 2))/(1-self.beta)), constraints)
        optm_weights = self._solve(problem= prob, w= w)
        self.optm_value_CVaR_WorstCase = prob.value
        return optm_weights
    
class WassersteinCVaRBL(WassersteinCVaR):
    def __init__(self, lambda_BL: float, epsilon: float, beta: float):
        self.lambda_BL = lambda_BL
        super().__init__(epsilon, beta)
    def obtain_weights(self, excess_returns: np.ndarray, market_cap:Optional[np.ndarray] = None) -> np.ndarray:
        if market_cap is None:
            raise ValueError('Las capitalizaciones de mercado no se han pasado')
        recentered_returns = recentering_BL(excess_returns, self.lambda_BL, market_cap= market_cap)
        return super().obtain_weights(recentered_returns, market_cap)