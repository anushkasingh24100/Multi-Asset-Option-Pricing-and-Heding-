"""Market data: download once, save to data/, then work offline."""
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PRICES_FILE = DATA_DIR / "prices.csv"
DIVIDENDS_FILE = DATA_DIR / "dividends.csv"


def download_data():
    """Two years of daily closes, plus the last 12 months of dividends per share."""
    import yfinance as yf

    prices = {}
    for name, ticker in config.TICKERS.items():
        close = yf.Ticker(ticker).history(period="2y")["Close"]
        if close.empty:
            raise ValueError(f"Yahoo returned no data for {ticker}")
        close.index = close.index.tz_localize(None).normalize()
        prices[name] = close
    prices = pd.DataFrame(prices).sort_index()

    # Today's bar may still be moving, so drop it. Then stop at the last day on
    # which every market has a price, so all inputs are from the same date.
    prices = prices[prices.index < pd.Timestamp.today().normalize()]
    prices = prices.loc[: prices.dropna().index[-1]]
    prices.index.name = "Date"

    # Dividends over the 12 months up to that same date
    year_ago = prices.index[-1] - pd.DateOffset(years=1)
    dividends = {}
    for name in config.SHARES:
        paid = yf.Ticker(config.TICKERS[name]).dividends
        paid.index = paid.index.tz_localize(None).normalize()
        dividends[name] = paid[(paid.index > year_ago) & (paid.index <= prices.index[-1])].sum()
    return prices, pd.Series(dividends, name="dividends_12m")


def sample_data():
    """SYNTHETIC data, used only if the download fails. Not real market prices."""
    rng = np.random.default_rng(config.SEED)
    dates = pd.bdate_range("2025-01-01", periods=500, name="Date")
    end_and_vol = {"AAPL": (300, 0.28), "SPY": (650, 0.17),
                   "USDINR": (90, 0.05), "CRUDE": (75, 0.35)}
    prices = pd.DataFrame(index=dates)
    for name, (end, vol) in end_and_vol.items():
        daily = rng.normal(0, vol / np.sqrt(config.TRADING_DAYS), len(dates))
        path = np.exp(np.cumsum(daily))
        prices[name] = end * path / path[-1]   # scaled to finish at a realistic price
    prices["USD_3M"] = 4.2
    prices["USD_10Y"] = 4.8
    return prices, pd.Series({"AAPL": 1.0, "SPY": 7.5}, name="dividends_12m")


def load_data(refresh=False):
    """Return (prices, dividends, source).

    Uses the saved copy if there is one. Pass refresh=True to download again;
    every number in the notebooks will then change.
    """
    if PRICES_FILE.exists() and DIVIDENDS_FILE.exists() and not refresh:
        prices = pd.read_csv(PRICES_FILE, index_col="Date", parse_dates=True)
        dividends = pd.read_csv(DIVIDENDS_FILE, index_col=0)["dividends_12m"]
        return prices, dividends, "Yahoo Finance (saved copy)"

    try:
        prices, dividends = download_data()
    except Exception as error:
        print(f"WARNING: download failed ({error}). Using SYNTHETIC sample data.")
        return *sample_data(), "SYNTHETIC SAMPLE DATA"

    prices.to_csv(PRICES_FILE)
    dividends.to_csv(DIVIDENDS_FILE)
    return prices, dividends, "Yahoo Finance (fresh download)"


# ---- Turning raw data into model inputs ----------------------------------

def historical_vol(prices, return_days=1, window=config.TRADING_DAYS):
    """Annualised volatility of log returns over the last `window` trading days.

    Multiply by a square root of time because variance, not volatility, adds up.
    return_days=5 uses overlapping weekly returns, which are less distorted by
    one-day pricing errors.
    """
    returns = np.log(prices.dropna()).diff(return_days).dropna()
    return returns.tail(window).std() * np.sqrt(config.TRADING_DAYS / return_days)


def tbill_price_to_rate(price, days):
    """Continuously compounded rate implied by a T-bill price per 100 face value."""
    return -np.log(price / 100) * 365 / days


def usd_short_rate(discount_rate_pct):
    """Convert ^IRX to a continuously compounded rate.

    ^IRX is a bank discount rate: interest as a % of FACE value on a 360-day year.
    That understates the true return, so convert it to a price first.
    """
    price = 100 - discount_rate_pct * 91 / 360
    return tbill_price_to_rate(price, 91)


def usd_discount_factors(short_rate, ten_year_pct, years, tau):
    """Today's value of $1 paid at tau, 2*tau, ..., years.

    SIMPLIFICATION: draws a straight line between the 3-month and 10-year rates and
    treats them as zero rates. A trading desk would bootstrap a full SOFR curve.
    """
    ten_year = 2 * np.log(1 + ten_year_pct / 100 / 2)  # semi-annual -> continuous
    times = np.arange(1, round(years / tau) + 1) * tau
    zero_rates = np.interp(times, [0.25, 10], [short_rate, ten_year])
    return np.exp(-zero_rates * times)


def market_inputs(prices, dividends):
    """One row of model inputs per asset: S, sigma, r and q.

    q is whatever you earn by holding the asset itself:
      stock   -> dividend yield
      USD     -> US interest rate
      futures -> r, because a futures position costs nothing to hold
    """
    last = prices.iloc[-1]
    r_usd = usd_short_rate(last["USD_3M"])
    r_inr = tbill_price_to_rate(config.INR_TBILL_PRICE, config.INR_TBILL_DAYS)

    rows = {
        "AAPL": {"r": r_usd, "q": dividends["AAPL"] / last["AAPL"], "currency": "USD"},
        "SPY": {"r": r_usd, "q": dividends["SPY"] / last["SPY"], "currency": "USD"},
        "USDINR": {"r": r_inr, "q": r_usd, "currency": "INR"},
        "CRUDE": {"r": r_usd, "q": r_usd, "currency": "USD"},
    }
    for name, row in rows.items():
        row["S"] = last[name]
        row["sigma"] = historical_vol(prices[name], config.VOL_RETURN_DAYS[name])
    return pd.DataFrame(rows).T[["S", "sigma", "r", "q", "currency"]]
