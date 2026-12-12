# AI adaptation of course reference assignment3_solutions.zip/Q1.py.
import numpy as np


def price_barrier_asian(n=500_000, seed=42, sigma=0.25):
    S0, r, T, steps = 100., .05, 1., 6
    dt = T/steps
    t = np.arange(1, steps+1)*dt
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, steps))
    S = S0*np.exp((r-sigma**2/2)*t + sigma*np.sqrt(dt)*np.cumsum(Z, axis=1))
    payoff = np.exp(-r*T)*np.maximum(S.mean(axis=1)-100,0)*(S[:,:5].max(axis=1)<120)
    price = payoff.mean()
    se = payoff.std(ddof=1)/np.sqrt(n)
    return price, se, (price-3*se, price+3*se)


if __name__ == '__main__':
    print('Price, standard error, 99.73% CI:', price_barrier_asian())
