"""Implied volatility: the sigma that makes the model price equal the market price."""
import numpy as np

from src.binomial import binomial_price
from src.bsm import bsm_price


def implied_vol(market_price, S, K, T, r, q=0.0, option="call", american=False, steps=200):
    """Solve for volatility by bisection.

    Option prices always rise with volatility, so there is at most one answer.
    Bisection keeps halving the range that contains it. Newton's method (using vega)
    is faster, but can fail when vega is near zero, far from the money.

    Returns nan if no volatility between 1% and 300% can explain the price,
    e.g. a stale quote below the option's minimum value.
    """
    def model_price(sigma):
        if american:
            return binomial_price(S, K, T, r, sigma, q, option, american=True, steps=steps)
        return bsm_price(S, K, T, r, sigma, q, option)

    low, high = 0.01, 3.0
    if not model_price(low) < market_price < model_price(high):
        return np.nan

    while high - low > 1e-5:
        middle = (low + high) / 2
        if model_price(middle) < market_price:
            low = middle     # model too cheap: volatility must be higher
        else:
            high = middle
    return (low + high) / 2
