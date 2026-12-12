# User-supplied assignment code; created with assistance from an AI tool.
# Original author stated that they reviewed, tested and understood the code.
# Organized into an importable script with a main guard.

import numpy as np

r, T = 0.04, 1.0
S01, S02 = 90.0, 100.0
sigma1, sigma2 = 0.30, 0.20
K = 110.0
TARGET_CI_WIDTH = 0.10
BATCH = 100_000


def rainbow_mc(rho, seed):
    rng = np.random.default_rng(seed)
    n = 0
    total = total_squares = 0.0
    while True:
        Z1 = rng.standard_normal(BATCH)
        Z2 = rng.standard_normal(BATCH)
        W1 = np.sqrt(T) * Z1
        W2 = np.sqrt(T) * (rho * Z1 + np.sqrt(1 - rho**2) * Z2)
        ST1 = S01 * np.exp((r - sigma1**2 / 2) * T + sigma1 * W1)
        ST2 = S02 * np.exp((r - sigma2**2 / 2) * T + sigma2 * W2)
        payoff = np.exp(-r * T) * np.maximum(np.maximum(ST1, ST2) - K, 0)
        n += BATCH
        total += payoff.sum()
        total_squares += np.square(payoff).sum()
        price = total / n
        s = np.sqrt(max((total_squares - n * price**2) / (n - 1), 0.0))
        se = s / np.sqrt(n)
        lo, hi = price - 3 * se, price + 3 * se
        if hi - lo < TARGET_CI_WIDTH:
            return n, price, se, lo, hi, hi - lo


if __name__ == '__main__':
    # Corrected original rho=0.04 to rho=0.0 for independent Brownian motions.
    for rho, seed in [(0.0, 12345), (0.4, 67890)]:
        n, price, se, lo, hi, width = rainbow_mc(rho, seed)
        print(f'rho={rho:.1f}, simulations={n:,}')
        print(f'  MC option price = ${price:.4f}')
        print(f'  Standard error = ${se:.5f}')
        print(f'  0.9973 CI = [${lo:.4f}, ${hi:.4f}]')
        print(f'  Total CI width = ${width:.5f} (< $0.10)')
