"""Greeks: how an option's price reacts to each input.

Raw units: vega is per 1.00 of volatility (100 points), rho per 1.00 of interest
rate, theta per year. The notebooks rescale them to everyday units.
"""
import numpy as np
from scipy.stats import norm

from src.black76 import black76_price
from src.bsm import d1_d2


def bsm_greeks(S, K, T, r, sigma, q=0.0, option="call"):
    """Analytic Greeks for European options on stocks and currencies."""
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    sign = 1 if option == "call" else -1
    asset_discount = np.exp(-q * T)
    strike_pv = K * np.exp(-r * T)

    # Delta: units of the asset that hedge one option
    delta = sign * asset_discount * norm.cdf(sign * d1)

    # Gamma: how fast delta changes. Same for calls and puts (put-call parity:
    # C - P is a straight line in S, so it has no curvature)
    gamma = asset_discount * norm.pdf(d1) / (S * sigma * np.sqrt(T))

    # Vega: also the same for calls and puts, and always positive for the buyer
    vega = S * asset_discount * norm.pdf(d1) * np.sqrt(T)

    # Theta = cost of time passing. Three parts:
    theta = (
        -S * asset_discount * norm.pdf(d1) * sigma / (2 * np.sqrt(T))  # lost time value
        - sign * r * strike_pv * norm.cdf(sign * d2)                   # interest on the strike
        + sign * q * S * asset_discount * norm.cdf(sign * d1)          # yield on the asset
    )

    # Rho: a higher rate makes the strike, which is paid later, cheaper today.
    # That helps calls (they pay it) and hurts puts (they receive it).
    rho = sign * T * strike_pv * norm.cdf(sign * d2)

    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def black76_greeks(F, K, T, r, sigma, option="call"):
    """Analytic Greeks for European options on futures. Delta is in futures contracts."""
    greeks = bsm_greeks(F, K, T, r, sigma, q=r, option=option)

    # Only rho differs. With F fixed, r only discounts the payoff, so a higher
    # rate makes BOTH calls and puts worth less.
    greeks["rho"] = -T * black76_price(F, K, T, r, sigma, option)
    return greeks


def finite_difference_greeks(price, S, T, r, sigma, bump=0.001):
    """Greeks for ANY pricing function price(S, T, r, sigma): nudge an input, reprice.

    Central differences (one nudge up, one down) cancel the first-order error.
    For a binomial tree use a larger bump, e.g. 0.01, because tree prices are bumpy.
    """
    dS, dT, dr, dsigma = S * bump, T * bump, bump, sigma * bump
    up, mid, down = price(S + dS, T, r, sigma), price(S, T, r, sigma), price(S - dS, T, r, sigma)
    return {
        "delta": (up - down) / (2 * dS),
        "gamma": (up - 2 * mid + down) / dS**2,
        "vega": (price(S, T, r, sigma + dsigma) - price(S, T, r, sigma - dsigma)) / (2 * dsigma),
        # Minus sign: as calendar time passes, time to expiry T gets SHORTER
        "theta": -(price(S, T + dT, r, sigma) - price(S, T - dT, r, sigma)) / (2 * dT),
        "rho": (price(S, T, r + dr, sigma) - price(S, T, r - dr, sigma)) / (2 * dr),
    }
