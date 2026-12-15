"""Implied volatility: the sigma that makes the model price equal the market price."""
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src import config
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


def smile_from_chain(chain, r, dividend):
    """Return (spot, smile) from a chain of American option quotes, as in notebook 3.

    spot:  the share price at which the at-the-money call and put agree (put-call parity)
    smile: implied volatility of out-of-the-money options, indexed by strike / spot
    """
    chain = chain.assign(mid=(chain["bid"] + chain["ask"]) / 2)
    spread = (chain["ask"] - chain["bid"]) / chain["mid"]
    chain = chain[(chain["bid"] > 0) & (spread <= config.CHAIN_MAX_SPREAD)]
    quoted_spot = chain["spot"].iloc[0]
    expiry, quote_day = np.datetime64(chain["expiry"].iloc[0]), np.datetime64(chain["quote_time"].iloc[0][:10])
    T = (expiry - quote_day) / np.timedelta64(365, "D")

    def iv(quote, S):
        return implied_vol(quote.mid, S, quote.strike, T, r, dividend / S, quote.option, american=True)

    calls = chain[chain["option"] == "call"].set_index("strike", drop=False)
    puts = chain[chain["option"] == "put"].set_index("strike", drop=False)
    atm = min(set(calls.index) & set(puts.index), key=lambda K: abs(K - quoted_spot))
    spot = brentq(lambda S: iv(calls.loc[atm], S) - iv(puts.loc[atm], S),
                  quoted_spot * 0.98, quoted_spot * 1.02, xtol=0.001)

    is_otm = np.where(chain["option"] == "put", chain["strike"] < spot, chain["strike"] >= spot)
    near = (chain["strike"] / spot - 1).abs() < 0.30
    otm = chain[is_otm & near].sort_values("strike")
    vols = [iv(quote, spot) for quote in otm.itertuples()]
    return spot, pd.Series(vols, index=otm["strike"] / spot).dropna()
