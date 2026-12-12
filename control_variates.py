# User-supplied assignment code; created with assistance from an AI tool.
# Original author stated that they reviewed, tested and understood the code.
# Organized into an importable script with a main guard.

import numpy as np

r, sigma, T, m, K = 0.03, 0.2, 1, 12, 0.18
dt = T/m
N_MC, N_c = 100_000, 1_000
nu = sigma**2 + (r-sigma**2/2)**2*T/m


def simulate():
    log_returns = (r-sigma**2/2)*dt + sigma*np.sqrt(dt)*np.random.normal(0,1,m)
    RV = np.sum(log_returns**2)/T
    X = np.exp(-r*T)*max(np.sqrt(RV)-K, 0)
    return X, RV


def compare_estimators():
    np.random.seed(42)
    option_payoff, realized_variance = np.zeros(N_c), np.zeros(N_c)
    for i in range(N_c):
        option_payoff[i], realized_variance[i] = simulate()
    mat_cov = np.cov([option_payoff, realized_variance])
    c_optimal = -mat_cov[0][1]/mat_cov[1][1]
    payoff_MC, payoff_CV = np.zeros(N_MC), np.zeros(N_MC)
    for i in range(N_MC):
        X, Y = simulate()
        payoff_MC[i] = X
        payoff_CV[i] = X + c_optimal*(Y-nu)
    MC_price, CV_price = np.mean(payoff_MC), np.mean(payoff_CV)
    err_MC = np.std(payoff_MC, ddof=1)/np.sqrt(N_MC)
    err_CV = np.std(payoff_CV, ddof=1)/np.sqrt(N_MC)
    return {'E[RV]': nu, 'Optimal control coefficient': c_optimal,
            'Ordinary Monte Carlo price': MC_price, 'Ordinary Monte Carlo standard error': err_MC,
            'Control variate price': CV_price, 'Control variate standard error': err_CV,
            'Standard error reduction (%)': 100*(1-err_CV/err_MC),
            'Variance reduction (%)': 100*(1-(err_CV/err_MC)**2)}


if __name__ == '__main__':
    for key, value in compare_estimators().items():
        print(f'{key} = {value}')
