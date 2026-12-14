"""Checks on the Greeks and the implied volatility solver."""
import numpy as np
import pytest

from src.binomial import binomial_price
from src.black76 import black76_price
from src.bsm import bsm_price
from src.greeks import black76_greeks, bsm_greeks, finite_difference_greeks
from src.implied_vol import implied_vol


def test_hull_greeks():
    """Hull's running example: S=49, K=50, r=5%, sigma=20%, 20 weeks."""
    g = bsm_greeks(49, 50, 0.3846, 0.05, 0.20)
    assert g["delta"] == pytest.approx(0.522, abs=0.001)
    assert g["gamma"] == pytest.approx(0.066, abs=0.001)
    assert g["vega"] == pytest.approx(12.1, abs=0.05)
    assert g["theta"] == pytest.approx(-4.31, abs=0.01)
    assert g["rho"] == pytest.approx(8.91, abs=0.01)


@pytest.mark.parametrize("option", ["call", "put"])
@pytest.mark.parametrize("K", [85, 100, 115])
def test_bsm_greeks_match_finite_differences(K, option):
    exact = bsm_greeks(100, K, 0.5, 0.05, 0.25, 0.03, option)
    bumped = finite_difference_greeks(
        lambda S, T, r, sigma: bsm_price(S, K, T, r, sigma, 0.03, option), 100, 0.5, 0.05, 0.25)
    for name in exact:
        assert bumped[name] == pytest.approx(exact[name], rel=1e-3, abs=1e-4)


@pytest.mark.parametrize("option", ["call", "put"])
def test_black76_greeks_match_finite_differences(option):
    exact = black76_greeks(78, 75, 0.5, 0.05, 0.40, option)
    bumped = finite_difference_greeks(
        lambda F, T, r, sigma: black76_price(F, 75, T, r, sigma, option), 78, 0.5, 0.05, 0.40)
    for name in exact:
        assert bumped[name] == pytest.approx(exact[name], rel=1e-3, abs=1e-4)


@pytest.mark.parametrize("option", ["call", "put"])
@pytest.mark.parametrize("sigma", [0.10, 0.30, 0.80])
def test_implied_vol_recovers_the_volatility_we_started_with(sigma, option):
    price = bsm_price(100, 105, 0.5, 0.04, sigma, 0.01, option)
    assert implied_vol(price, 100, 105, 0.5, 0.04, 0.01, option) == pytest.approx(sigma, abs=1e-4)


def test_implied_vol_american_put():
    price = binomial_price(100, 110, 0.5, 0.04, 0.30, option="put", american=True, steps=200)
    assert implied_vol(price, 100, 110, 0.5, 0.04, option="put", american=True) == pytest.approx(0.30, abs=1e-4)


def test_implied_vol_is_nan_for_an_impossible_price():
    assert np.isnan(implied_vol(0.01, 100, 50, 0.5, 0.04, option="call"))   # must be worth at least ~50
