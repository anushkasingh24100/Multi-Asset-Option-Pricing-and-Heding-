"""Cox-Ross-Rubinstein (CRR) binomial tree, European and American."""
import numpy as np


def binomial_price(S, K, T, r, sigma, q=0.0, option="call", american=False, steps=500):
    """Price an option by working backwards through a tree of asset prices.

    The same tree covers every asset; only q changes:
      stock: q = dividend yield | FX: q = foreign rate | futures: q = r
    """
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))   # up move, sized to match the volatility
    d = 1 / u                         # down move; u*d = 1 makes the tree recombine

    # Risk-neutral up-probability: makes the asset grow at r - q on average.
    # It is not a forecast of how often the asset really goes up.
    p = (np.exp((r - q) * dt) - d) / (u - d)
    if not 0 < p < 1:
        raise ValueError("Up-probability is outside (0, 1): use more steps")
    discount = np.exp(-r * dt)

    sign = 1 if option == "call" else -1

    # Asset prices at expiry, for j = 0, 1, ..., steps up moves
    j = np.arange(steps + 1)
    prices = S * u**j * d**(steps - j)
    values = np.maximum(sign * (prices - K), 0)

    # Step back one date at a time until we reach today
    for step in range(steps - 1, -1, -1):
        # Value of keeping the option alive = discounted expected value next step
        values = discount * (p * values[1:] + (1 - p) * values[:-1])

        if american:
            # At EVERY node the holder compares exercising now with waiting
            j = np.arange(step + 1)
            prices = S * u**j * d**(step - j)
            exercise = sign * (prices - K)
            values = np.maximum(values, exercise)

    return float(values[0])


def early_exercise_premium(S, K, T, r, sigma, q=0.0, option="call", steps=500):
    """American minus European: what the right to exercise early is worth.

    Both prices come from the SAME tree, so most of the tree's own error cancels.
    Using the closed form for the European price would mix that error into a small number.
    """
    american = binomial_price(S, K, T, r, sigma, q, option, american=True, steps=steps)
    european = binomial_price(S, K, T, r, sigma, q, option, american=False, steps=steps)
    return american - european
