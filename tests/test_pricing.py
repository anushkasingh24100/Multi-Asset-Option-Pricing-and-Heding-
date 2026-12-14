"""Checks on the pricing models. Run from the project folder: python -m pytest"""
import numpy as np
import pytest

from src.binomial import binomial_price, early_exercise_premium
from src.black76 import black76_price, cap_price, caplet_price
from src.bsm import bsm_price, garman_kohlhagen
from src.data import usd_short_rate
from src.monte_carlo import mc_price

# (S, K, T, r, sigma, q): stock, dividend stock, USD/INR-like, futures-like (q = r)
CASES = [
    (100, 100, 0.50, 0.05, 0.25, 0.00),
    (100, 110, 1.00, 0.04, 0.30, 0.03),
    (92, 92, 0.25, 0.06, 0.05, 0.043),
    (78, 75, 0.25, 0.043, 0.35, 0.043),
]


# ---- Known textbook values (Hull, Options, Futures and Other Derivatives) ----

def test_hull_bsm():
    assert bsm_price(42, 40, 0.5, 0.10, 0.20, option="call") == pytest.approx(4.76, abs=0.005)
    assert bsm_price(42, 40, 0.5, 0.10, 0.20, option="put") == pytest.approx(0.81, abs=0.005)


def test_hull_fx_call():
    price = garman_kohlhagen(1.60, 1.60, 4 / 12, r_dom=0.08, r_for=0.11, sigma=0.141)
    assert price == pytest.approx(0.043, abs=0.0005)


def test_hull_futures_put():
    assert black76_price(20, 20, 4 / 12, 0.09, 0.25, "put") == pytest.approx(1.12, abs=0.005)


def test_hull_caplet():
    discount = np.exp(-0.069394 * 1.25)
    price = caplet_price(10_000, 0.07, 0.08, 1.0, 0.25, discount, 0.20)
    assert price == pytest.approx(5.162, abs=0.005)


def test_hull_american_put_five_steps():
    price = binomial_price(50, 50, 5 / 12, 0.10, 0.40, option="put", american=True, steps=5)
    assert price == pytest.approx(4.49, abs=0.005)


# ---- Relationships that must always hold -------------------------------------

@pytest.mark.parametrize("S, K, T, r, sigma, q", CASES)
def test_put_call_parity(S, K, T, r, sigma, q):
    call = bsm_price(S, K, T, r, sigma, q, "call")
    put = bsm_price(S, K, T, r, sigma, q, "put")
    assert call - put == pytest.approx(S * np.exp(-q * T) - K * np.exp(-r * T))


@pytest.mark.parametrize("option", ["call", "put"])
@pytest.mark.parametrize("S, K, T, r, sigma, q", CASES)
def test_three_methods_agree(S, K, T, r, sigma, q, option):
    exact = bsm_price(S, K, T, r, sigma, q, option)
    tree = binomial_price(S, K, T, r, sigma, q, option, steps=1000)
    mc, se = mc_price(S, K, T, r, sigma, q, option)
    assert tree == pytest.approx(exact, rel=0.002)
    assert abs(mc - exact) < 4 * se


@pytest.mark.parametrize("option", ["call", "put"])
@pytest.mark.parametrize("S, K, T, r, sigma, q", CASES)
def test_american_at_least_european(S, K, T, r, sigma, q, option):
    european = binomial_price(S, K, T, r, sigma, q, option)
    american = binomial_price(S, K, T, r, sigma, q, option, american=True)
    assert american >= european - 1e-10


def test_black76_is_bsm_with_q_equal_r():
    assert black76_price(78, 75, 0.25, 0.043, 0.35) == pytest.approx(
        bsm_price(78, 75, 0.25, 0.043, 0.35, q=0.043))


def test_cap_is_worth_more_with_a_lower_strike():
    discounts = np.exp(-0.045 * np.arange(1, 9) * 0.25)
    assert cap_price(1e6, 0.04, 0.25, discounts, 0.25) > cap_price(1e6, 0.05, 0.25, discounts, 0.25)


def test_true_tbill_return_is_above_its_discount_rate():
    assert usd_short_rate(4.245) > 0.04245


# ---- Early exercise ----------------------------------------------------------

def test_no_premium_for_call_without_dividends():
    for K in [60, 100, 140]:
        assert early_exercise_premium(100, K, 1, 0.05, 0.25, q=0.0, option="call") == pytest.approx(0, abs=1e-9)


def test_put_has_a_premium_only_if_interest_rates_are_positive():
    assert early_exercise_premium(100, 100, 1, 0.05, 0.25, option="put") > 0.1
    assert early_exercise_premium(100, 100, 1, 0.00, 0.25, option="put") == pytest.approx(0, abs=1e-9)


def test_futures_call_and_put_both_have_a_premium():
    call = early_exercise_premium(80, 80, 1, 0.05, 0.40, q=0.05, option="call")
    put = early_exercise_premium(80, 80, 1, 0.05, 0.40, q=0.05, option="put")
    assert call > 0.01
    assert call == pytest.approx(put, rel=0.01)   # at the money, they are mirror images


def test_american_put_is_never_below_its_exercise_value():
    for S in [50, 70, 90, 110]:
        assert binomial_price(S, 100, 1, 0.05, 0.25, option="put", american=True) >= max(100 - S, 0)
