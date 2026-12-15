"""All assumptions in one place, so every number in the project can be traced."""

# ---- Investor's position -------------------------------------------------
# One US equity option contract covers 100 shares, so 100 shares of each stock
# needs exactly one put contract per stock to hedge.
SHARES = {"AAPL": 100, "SPY": 100}

# ---- Yahoo Finance tickers -----------------------------------------------
TICKERS = {
    "AAPL": "AAPL",
    "SPY": "SPY",
    "USDINR": "USDINR=X",  # rupees per 1 US dollar
    "CRUDE": "CL=F",       # front-month WTI crude oil futures
    "USD_3M": "^IRX",      # 13-week US T-bill, quoted as a bank DISCOUNT rate (%)
    "USD_10Y": "^TNX",     # 10-year US Treasury yield (%)
}

# ---- Indian interest rate (ASSUMPTION, typed in by hand) -----------------
# 91-day Government of India T-bill, auction of 2 Dec 2026:
# cut-off price Rs 98.50 per Rs 100 face value = 6.11% simple yield.
# Taken from news reports of the RBI release, not from rbi.org.in directly.
# Update from: rbi.org.in > Press Releases > "Treasury Bills: Full Auction Result"
INR_TBILL_PRICE = 98.50
INR_TBILL_DAYS = 91

# ---- Option settings -----------------------------------------------------
# 3 months, because both interest rates above are 3-month rates.
T = 0.25
TRADING_DAYS = 252     # used to annualise daily volatility (and as the 1-year window)

# Volatility uses daily returns, except for USD/INR. Yahoo's daily USD/INR closes
# contain bad prices that reverse the next day (26 Aug 2026: 95.72 -> 93.55 -> 95.43).
# Each one adds two large fake returns. Over 5 days they mostly cancel out.
VOL_RETURN_DAYS = {"AAPL": 1, "SPY": 1, "USDINR": 5, "CRUDE": 1}

# ---- Option chains (AAPL and SPY) ----------------------------------------
CHAIN_TARGET_DAYS = 91     # pick the listed expiry closest to 3 months
CHAIN_MAX_SPREAD = 0.25    # ignore quotes where (ask - bid) / mid is above 25%

# ---- Hedging -------------------------------------------------------------
# Strikes as a fraction of today's price.
STOCK_PUT_STRIKE = 0.95    # the investor bears the first 5% fall, like an insurance excess
FX_PUT_STRIKE = 1.00       # protects against any fall in the dollar

# ---- Options book for Value at Risk --------------------------------------
# (asset, option, quantity). Positive = bought, negative = sold. All at the money.
BOOK = [
    ("AAPL", "put", -100),         # 1 contract sold
    ("SPY", "call", -100),         # 1 contract sold
    ("USDINR", "put", 50_000),     # USD 50,000 bought
    ("CRUDE", "call", 100),        # 100 barrels bought (the size of 1 micro contract)
]
VAR_LEVEL = 0.99

# ---- Numerical settings --------------------------------------------------
TREE_STEPS = 500
MC_PATHS = 200_000
SEED = 42              # fixed seed, so Monte Carlo results are reproducible

# ---- Interest rate cap (ASSUMPTIONS) -------------------------------------
CAP_NOTIONAL = 1_000_000   # USD
CAP_STRIKE = 0.045         # the borrower never pays more than 4.5%
CAP_VOL = 0.25             # no free market source for cap volatility
CAP_YEARS = 2
CAP_TAU = 0.25             # quarterly resets
