"""Closed-form European prices: Black-Scholes-Merton and Garman-Kohlhagen."""
import numpy as np
from scipy.stats import norm


def d1_d2(S, K, T, r, sigma, q=0.0):
    """The two numbers that drive the formula.

    N(d2) = risk-neutral probability that a call finishes in the money.
    d1 is d2 shifted up by sigma*sqrt(T); exp(-qT)*N(d1) is the call's delta.
    """
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def bsm_price(S, K, T, r, sigma, q=0.0, option="call"):
    """European option on an asset that pays a continuous yield q.

    Why exp(-qT): the option holder does not receive the dividends, so they
    should only pay for the stock *without* the dividends paid before expiry.

    Why r and not the stock's expected return: the option can be hedged with the
    stock, so its price cannot depend on anyone's view of where the stock is going.
    """
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    asset_pv = S * np.exp(-q * T)     # today's value of receiving the asset at T
    strike_pv = K * np.exp(-r * T)    # today's value of paying the strike at T

    if option == "call":
        return asset_pv * norm.cdf(d1) - strike_pv * norm.cdf(d2)
    if option == "put":
        return strike_pv * norm.cdf(-d2) - asset_pv * norm.cdf(-d1)
    raise ValueError("option must be 'call' or 'put'")


def garman_kohlhagen(S, K, T, r_dom, r_for, sigma, option="call"):
    """European FX option. S and K are in domestic currency per 1 foreign unit.

    For USD/INR: domestic = INR, foreign = USD, and the price is in rupees per $1.

    Same formula as BSM: a dollar held in a US T-bill earns the USD rate, exactly
    as a stock earns its dividend. So the foreign rate takes the place of q.
    """
    return bsm_price(S, K, T, r_dom, sigma, q=r_for, option=option)
