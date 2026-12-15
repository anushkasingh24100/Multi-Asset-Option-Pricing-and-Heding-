"""Checks on the hedging and Value at Risk code."""
import numpy as np
import pandas as pd
import pytest

from src import config, data
from src.implied_vol import smile_from_chain
from src.risk import book_pnl, value_at_expiry, value_at_risk

SPOTS, FX = {"AAPL": 300.0, "SPY": 700.0}, 90.0
START = 100 * (300 + 700) * FX
INPUTS = pd.DataFrame({
    "S": [300.0, 700.0, 90.0, 75.0], "sigma": [0.3, 0.2, 0.06, 0.4],
    "r": [0.04, 0.04, 0.06, 0.04], "q": [0.003, 0.01, 0.04, 0.04],
    "currency": ["USD", "USD", "INR", "USD"]}, index=["AAPL", "SPY", "USDINR", "CRUDE"])


def test_unhedged_portfolio_multiplies_both_moves():
    assert value_at_expiry(-0.20, -0.05, SPOTS, FX) == pytest.approx(START * 0.80 * 0.95)


def test_puts_set_a_floor_in_dollars():
    for fall in [-0.05, -0.20, -0.60]:
        assert value_at_expiry(fall, 0, SPOTS, FX, stock_puts=True) == pytest.approx(START * 0.95)


def test_both_hedges_set_a_floor_in_rupees():
    stock, fx = np.meshgrid(np.linspace(-0.9, 0.9, 37), np.linspace(-0.5, 0.5, 21))
    values = value_at_expiry(stock, fx, SPOTS, FX, stock_puts=True, fx_put=True)
    assert values.min() == pytest.approx(START * config.STOCK_PUT_STRIKE)


def test_value_at_risk_is_a_positive_loss():
    assert value_at_risk(np.arange(-100, 101), 0.99) == pytest.approx(98)


def test_delta_gamma_is_accurate_for_tiny_moves_but_not_large_ones():
    small = pd.DataFrame({name: [0.001, -0.001] for name in INPUTS.index})
    full, approx = book_pnl(small, INPUTS, 0.25)
    assert np.allclose(full, approx, rtol=1e-3)
    full, approx = book_pnl(small * 150, INPUTS, 7 / 365)
    assert not np.allclose(full, approx, rtol=0.05)


def test_spike_fix_removes_reversals_and_keeps_real_moves():
    reversal = pd.Series([95.7, 95.7, 93.5, 95.4, 95.5])
    assert data.fix_one_day_spikes(reversal)[2] == pytest.approx((95.7 + 95.4) / 2)
    lasting_move = pd.Series([95.7, 95.7, 93.5, 93.4, 93.5])
    assert data.fix_one_day_spikes(lasting_move).equals(lasting_move)


def test_smile_from_chain_recovers_the_smile_we_built_in():
    spot, smile = smile_from_chain(data.sample_chain(), 0.042, 0.0033 * 300)
    assert spot == pytest.approx(300, abs=0.1)
    k = np.log(smile.index.to_numpy())
    assert np.allclose(smile, 0.27 - 0.35 * k + 0.6 * k**2, atol=0.002)
