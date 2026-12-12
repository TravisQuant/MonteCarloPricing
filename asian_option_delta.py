# User-supplied assignment code; created with assistance from an AI tool.
# Original author stated that they reviewed, tested and understood the code.
# Organized into an importable script with a main guard.

import numpy as np

S0, r, T, K = 100, 0.04, 1, 105
m, N_MC, steps_per_week = 52, 100_000, 1
Nt = m * steps_per_week
dt = T / Nt


def sigma(s):
    return 0.15 + 0.15 * np.tanh((s - 105) / 10)**2


def estimate_delta(h):
    np.random.seed(42)
    S1 = np.full(N_MC, S0 + h, dtype=float)
    S2 = np.full(N_MC, S0 - h, dtype=float)
    A1, A2 = np.zeros(N_MC), np.zeros(N_MC)
    for j in range(Nt):
        dW = np.sqrt(dt) * np.random.normal(0, 1, N_MC)
        S1 = S1 + r*S1*dt + S1*sigma(S1)*dW
        S2 = S2 + r*S2*dt + S2*sigma(S2)*dW
        if (j+1) % steps_per_week == 0:
            A1 += S1
            A2 += S2
    payoff1 = np.exp(-r*T) * np.maximum(A1/m - K, 0)
    payoff2 = np.exp(-r*T) * np.maximum(A2/m - K, 0)
    sample_delta = (payoff1 - payoff2)/(2*h)
    return np.mean(payoff1), np.mean(payoff2), np.mean(sample_delta), np.std(sample_delta, ddof=1)/np.sqrt(N_MC)


if __name__ == '__main__':
    for h in [0.5, 0.1, 0.01]:
        p1, p2, delta, se = estimate_delta(h)
        print(f'h={h}: C_A(S0+h)={p1}, C_A(S0-h)={p2}, delta={delta}, standard error={se}')
