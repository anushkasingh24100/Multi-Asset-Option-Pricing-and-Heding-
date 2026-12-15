# Multi-Asset Option Pricing & Hedging: an Indian Investor in US Stocks

![Multi-Asset Option Pricing & Hedging](charts/social_preview.png)

An Indian investor holds **100 AAPL and 100 SPY shares** (about $104,400, or ₹96.8 lakh). Two things can hurt them:

1. **US shares fall.**
2. **The dollar falls against the rupee**, so the same dollars buy fewer rupees.

This project prices the options that could protect them, checks those prices three different ways, measures their risk, and compares hedging strategies **in rupees, after paying for them**.

It uses real market data from Yahoo Finance, including live AAPL and SPY option quotes taken on 14 December 2026.

## What is covered

| Asset | Model | Why this model |
|---|---|---|
| AAPL, SPY | Black-Scholes-Merton with a dividend yield | A dividend is income that the option holder does not receive |
| USD/INR | Garman-Kohlhagen | Holding dollars earns the US interest rate, like a dividend |
| WTI crude futures | Black-76 | A futures contract costs nothing to hold |
| Interest rate cap | Black-76, one caplet at a time | A cap is a set of options on future interest rates |

**The key idea:** all four are the same formula. Only *q*, what you earn by holding the asset itself, changes: the dividend yield, the foreign interest rate, or the domestic rate for futures.

**Pricing methods:** closed-form formula, binomial tree (European and American) and Monte Carlo simulation.

## Key findings

### 1. Three methods agree, so the code can be trusted
For every asset, the binomial tree is within 0.07% of the formula. Monte Carlo is within 1 standard error. The 2-year cap is worth $6,699 by formula and $6,696 ± $11 by simulation.

![Monte Carlo convergence](charts/01_monte_carlo_convergence.png)

### 2. Early exercise: the premium on puts, not on dividend-paying calls
1-year, at-the-money options:

| | Early-exercise premium, call | Early-exercise premium, put |
|---|---|---|
| AAPL | 0 | 5.2% of the option's value |
| SPY | 0 | 7.5% |
| USD/INR | 0 | 12.6% |

- **Calls:** AAPL and SPY dividend yields are far below US interest rates, so exercising a call early is never worth it.
- **Puts:** exercising early delivers the strike now, which can then earn interest.
- **USD/INR has the largest premium:** exercising a USD put swaps dollars, earning 4.3%, for rupees, earning 6.1%.

**Why this matters in India:** options on Indian exchanges (NSE stock, index and USD/INR options) are **European**, while US single-stock options are **American**. An Indian investor moving to US options gains a right with a real value for puts.

![Early exercise](charts/02_call_vs_put_exercise.png)

### 3. The market does not believe in one volatility
AAPL implied volatility falls from about 41% for low-strike puts to about 22% for high-strike calls. Historical volatility is 25%.

![AAPL volatility smile](charts/03_aapl_smile.png)

- **Historical volatility underprices protection.** The $300 AAPL put trades at about $6.10. With historical volatility the model gives $3.25.
- **The volatility you choose matters more than the pricing method.** The three methods agree to within cents, but the wrong volatility costs dollars.
- **Data check:** calls and puts at the same strike disagreed by about 1.5 volatility points. This was traced to Yahoo's option quotes being 15 minutes delayed against a live share price. It was fixed by inferring the share price from put-call parity.

### 4. Hedging: each hedge covers only its own risk
3-month hedges. Profit or loss in rupees, after premiums, as a % of the portfolio:

| Scenario | No hedge | Share puts | USD put | Both |
|---|---|---|---|---|
| Nothing moves | 0.0% | −2.4% | −1.0% | −3.4% |
| Shares −20% | −20.0% | −7.4% | −21.0% | −8.4% |
| Dollar −5% | −5.0% | −7.4% | −1.0% | −3.4% |
| Shares −20%, dollar −5% | **−24.0%** | −12.2% | −20.0% | **−8.2%** |

![Hedging scenarios](charts/04_hedge_scenarios.png)

- **With both hedges the loss at expiry can never exceed 8.4%:** the first 5% of any fall, which the investor bears, plus a 3.4% premium.
- **Protection is expensive.** Renewing both hedges all year at these prices would cost roughly 14%.
- **Using market volatility doubles the cost of the SPY puts:** they cost ₹136,204, against ₹62,669 with historical volatility.
- **The hedge sizes don't match.** The USD put covers today's dollar value. After a 20% fall in shares the investor is over-hedged. With an option this is harmless; with a currency forward it could cause a loss.

### 5. Delta-gamma VaR: excellent for long-dated options, poor near expiry
1-day 99% VaR of a small book of bought and sold options, by historical simulation over 497 days:

| Time to expiry | Full revaluation | Delta-gamma | Error |
|---|---|---|---|
| 3 months | ₹93,230 | ₹93,314 | +0.1% |
| 1 month | ₹107,787 | ₹112,742 | +4.6% |
| 1 week | ₹117,459 | ₹151,390 | +28.9% |

Delta-gamma assumes gamma stays constant, and near expiry it does not. On the worst day in the sample (9 April 2025, SPY +10.5%), delta-gamma overstated the loss by 84% at 1 week to expiry.

![Delta-gamma vs full revaluation](charts/04_var_delta_gamma_vs_full.png)

## Project structure

```
src/
  config.py       every assumption in one place (positions, rates, strikes, book)
  data.py         download from Yahoo, save to data/, fall back to sample data
  bsm.py          Black-Scholes-Merton and Garman-Kohlhagen
  black76.py      Black-76, caplets and caps
  binomial.py     CRR binomial tree, European and American
  monte_carlo.py  Monte Carlo with standard errors
  greeks.py       analytic Greeks and a finite-difference check
  implied_vol.py  implied volatility by bisection; smile from an option chain
  risk.py         hedging at expiry and Value at Risk
  plotting.py     one chart style
notebooks/
  01_pricing_methods.ipynb
  02_european_vs_american.ipynb
  03_greeks_and_smile.ipynb
  04_hedging_and_var.ipynb
tests/            56 pytest checks
charts/           every chart in this README
reports/carousel/ LinkedIn carousel and preview image, rebuilt from the data by build_carousel.py
```

The tests check, among other things:
- put-call parity
- convergence of the tree and of Monte Carlo
- American ≥ European
- implied volatility recovers the volatility it was priced with
- the hedged portfolio never falls below its floor
- textbook values from Hull: Black-Scholes, currency and futures options, caplets, American puts and the Greeks

## How to run

```
pip install -r requirements.txt
python -m pytest
jupyter lab notebooks/
```

**Data.** Yahoo Finance data is not included in the repository. On the first run it is downloaded and saved to `data/`, and after that the notebooks run offline.

- **To get new prices:** call `data.load_data(refresh=True)`. Every number will then change.
- **To get new option quotes:** call `data.load_chain("AAPL", refresh=True)` and the same for `"SPY"`. Do this while the US market is open (8:00 pm to 2:30 am IST in winter), because outside those hours Yahoo shows zero bids.
- **If a download fails,** clearly labelled **synthetic** sample data is used, so the code still runs.

## Assumptions and limitations

**Inputs**
- **The Indian interest rate is typed in by hand:** the 91-day T-bill, 2 December 2026 auction (6.11%). It came from news reports of the RBI result, not from rbi.org.in. See `src/config.py`.
- **Historical volatility uses one year of data.** Crude's figure includes the March–April 2026 spike. USD/INR uses weekly returns, because Yahoo's daily rupee prices contain bad ticks.
- **There are no free USD/INR option quotes,** so the currency hedge uses historical volatility and may be underpriced.
- **3-month rates are also used for 1-year options.** The cap uses a straight line between the 3-month and 10-year rates instead of a full SOFR curve, and its volatility (25%) is assumed.
- **Crude's front-month future (CL=F) stands in for the future underlying a 3-month option.**

**Models**
- **Constant volatility, no jumps.** The AAPL smile shows the market disagrees.
- **Dividends are a continuous yield.** Real dividends are discrete payments, which matters for early exercise of calls just before an ex-dividend date.
- **Black-76 assumes prices stay positive.** It could not handle crude's negative price in April 2020.
- **Part B VaR treats the share options as European** and holds volatility constant. In a crash implied volatility usually jumps, so true risk is probably higher.
- **99% VaR on 497 days rests on about 5 observations.** Two years of history includes neither 2008 nor March 2020.
- **The hedging results are at expiry.** Before then, the hedges also gain or lose value with volatility and time.

**Rules for Indian residents.** This is an analysis exercise, not advice, and the rules change.

- **Buying US options:** under the RBI's [Liberalised Remittance Scheme](https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=10192), residents may invest abroad up to USD 250,000 a year, but remittances for **margins or margin calls** to overseas exchanges are not allowed. Buying an option with the premium paid upfront involves no margin, but many brokers for Indian residents do not offer US options at all. Check with the broker and the current RBI directions.
- **USD/INR options:** on Indian exchanges these are meant for hedging a genuine currency exposure. This investor's US shares are such an exposure, but documentation may be required. News reports describe RBI tightening the rules in October 2026, including lower limits for positions without documents. Check the current RBI circulars before relying on this.

## About

Built as a portfolio project after passing FRM Part 1. Every model is written as plain functions, with comments on the finance intuition, so each line can be explained.
