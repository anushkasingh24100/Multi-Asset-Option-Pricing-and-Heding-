"""Monte Carlo pricing of European options under geometric Brownian motion (GBM)."""
import numpy as np


def simulate_payoffs(S, K, T, r, sigma, q=0.0, option="call", n_paths=200_000, seed=42):
    """Discounted payoff on each simulated path.

    A European payoff depends only on the final price, and GBM has an exact formula
    for it. So one jump to expiry is enough, with no time-stepping error.
    """
    z = np.random.default_rng(seed).standard_normal(n_paths)

    # -0.5*sigma^2 corrects for convexity: without it, the average of exp(noise)
    # would be above 1 and the asset would grow faster than r - q.
    S_T = S * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)

    sign = 1 if option == "call" else -1
    return np.exp(-r * T) * np.maximum(sign * (S_T - K), 0)


def mc_price(S, K, T, r, sigma, q=0.0, option="call", n_paths=200_000, seed=42):
    """Return (price, standard error).

    The standard error is how far the estimate typically is from the true value.
    It shrinks with 1/sqrt(n): four times the paths only halves the error.
    """
    payoffs = simulate_payoffs(S, K, T, r, sigma, q, option, n_paths, seed)
    return payoffs.mean(), payoffs.std(ddof=1) / np.sqrt(n_paths)
