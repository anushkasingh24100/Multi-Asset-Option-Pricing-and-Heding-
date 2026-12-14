"""Black-76: European options on futures / forwards, and interest rate caps."""
import numpy as np
from scipy.stats import norm


def black76_price(F, K, T, r, sigma, option="call"):
    """European option on a futures price F.

    A futures contract costs nothing to enter, so under risk-neutral pricing it
    has no drift. That is why r does not appear in d1: it only discounts the payoff.
    (Equivalent to BSM with q = r.)
    """
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    discount = np.exp(-r * T)

    if option == "call":
        return discount * (F * norm.cdf(d1) - K * norm.cdf(d2))
    if option == "put":
        return discount * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
    raise ValueError("option must be 'call' or 'put'")


def caplet_price(notional, F, K, T_fix, tau, discount_to_payment, sigma):
    """One caplet = a call option on a forward interest rate.

    The rate is fixed at T_fix, but the cash is paid one period later, at
    T_fix + tau. So we take the undiscounted Black-76 value (r=0) and discount it
    from the PAYMENT date. tau turns an annual rate into one period's interest.
    """
    undiscounted = black76_price(F, K, T_fix, r=0.0, sigma=sigma, option="call")
    return notional * tau * discount_to_payment * undiscounted


def cap_schedule(discount_factors, tau):
    """List the caplets in a cap as (fixing time, forward rate, discount factor).

    discount_factors = [P(tau), P(2*tau), ...], today's price of $1 paid at each date.

    The forward rate is the one that makes "invest for the long period" equal to
    "invest for the short period, then roll over":  F = (P_start / P_end - 1) / tau

    The first period's rate is already known today, so it has no optionality.
    By market convention it is left out, and the first caplet fixes at time tau.
    """
    schedule = []
    for i in range(1, len(discount_factors)):
        forward = (discount_factors[i - 1] / discount_factors[i] - 1) / tau
        schedule.append((i * tau, forward, discount_factors[i]))
    return schedule


def cap_price(notional, K, sigma, discount_factors, tau):
    """Cap = the sum of its caplets. Each one protects a single interest period."""
    return sum(
        caplet_price(notional, F, K, T_fix, tau, P, sigma)
        for T_fix, F, P in cap_schedule(discount_factors, tau)
    )
