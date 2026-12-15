"""Hedging results and Value at Risk, measured in rupees."""
import numpy as np

from src import config
from src.bsm import bsm_price
from src.greeks import black76_greeks, bsm_greeks


# ---- Hedging -------------------------------------------------------------

def value_at_expiry(stock_move, fx_move, spots, fx, stock_puts=False, fx_put=False):
    """Rupee value of the share portfolio plus any hedges when the options expire.

    stock_move and fx_move are fractions, e.g. -0.20. Premiums are NOT deducted here.
    """
    fx_end = fx * (1 + fx_move)
    dollars = 0
    for name, shares in config.SHARES.items():
        price = spots[name] * (1 + stock_move)
        strike = spots[name] * config.STOCK_PUT_STRIKE
        dollars = dollars + shares * price
        if stock_puts:
            dollars = dollars + shares * np.maximum(strike - price, 0)

    rupees = dollars * fx_end      # everything in dollars is exposed to the exchange rate
    if fx_put:
        # Sized on TODAY's dollar value, because the final value is not known in advance
        notional = sum(shares * spots[name] for name, shares in config.SHARES.items())
        rupees = rupees + notional * np.maximum(fx * config.FX_PUT_STRIKE - fx_end, 0)
    return rupees


# ---- Value at Risk -------------------------------------------------------

def value_at_risk(pnl, level=config.VAR_LEVEL):
    """The loss exceeded on only (1 - level) of days, as a positive number."""
    return -np.quantile(pnl, 1 - level)


def book_pnl(returns, inputs, T, book=config.BOOK):
    """1-day profit or loss in rupees, for each row of asset returns, by two methods.

    Both use the same scenarios and the same currency conversion, so any difference
    comes only from the delta-gamma approximation. Volatility, interest rates and time
    are held constant, and all options are treated as European.
    Returns (full revaluation, delta-gamma).
    """
    fx = inputs.loc["USDINR", "S"]
    fx_new = fx * (1 + returns["USDINR"])
    full, delta_gamma = 0, 0

    for name, option, quantity in book:
        x = inputs.loc[name]
        K = x.S                                  # at the money
        dS = x.S * returns[name]

        # bsm_price with q = r is Black-76, so one formula covers the crude future too
        start = bsm_price(x.S, K, T, x.r, x.sigma, x.q, option)
        repriced = bsm_price(x.S + dS, K, T, x.r, x.sigma, x.q, option)
        if name == "CRUDE":
            g = black76_greeks(x.S, K, T, x.r, x.sigma, option)
        else:
            g = bsm_greeks(x.S, K, T, x.r, x.sigma, x.q, option)
        approximate = start + g["delta"] * dS + 0.5 * g["gamma"] * dS**2

        # USD/INR options are already in rupees; the others are in dollars
        rate, rate_new = (1, 1) if x.currency == "INR" else (fx, fx_new)
        full = full + quantity * (repriced * rate_new - start * rate)
        delta_gamma = delta_gamma + quantity * (approximate * rate_new - start * rate)
    return full, delta_gamma
