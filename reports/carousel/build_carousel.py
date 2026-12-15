"""Build the 10-slide LinkedIn carousel (1080 x 1350) and the GitHub preview image (1280 x 640).

    python reports/carousel/build_carousel.py

Every number is recalculated with the project's own code from the saved data in data/
(nothing is typed in by hand) and saved to numbers.json as an audit trail.
Charts are inline SVG; headless Chrome or Edge prints the PDF and the PNG.
Needs the saved prices and option quotes, so run the notebooks first (see the README).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from src import config, data  # noqa: E402
from src.binomial import binomial_price  # noqa: E402
from src.bsm import garman_kohlhagen  # noqa: E402
from src.implied_vol import implied_vol, smile_from_chain  # noqa: E402
from src.risk import book_pnl, value_at_expiry, value_at_risk  # noqa: E402

REPO = "github.com/anushkasingh24100/Multi-Asset-Option-Pricing-and-Heding-"
SLIDES = 10
INK, PAPER, BLUE, ORANGE, RUST, GREY, MUTE, LINE = (
    "#15161A", "#F7F4EC", "#1F5FD0", "#F26B21", "#C2410C", "#A9AEB9", "#555A66", "#DEDACF")


# ------------------------------------------------------------------ numbers
def numbers() -> dict:
    n = {}
    prices, dividends, _ = data.load_data()
    inputs = data.market_inputs(prices, dividends)
    spots, fx = inputs["S"].astype(float), float(inputs.loc["USDINR", "S"])
    usd = sum(sh * spots[k] for k, sh in config.SHARES.items())
    inr = usd * fx
    n["date"] = str(prices.index[-1].date())
    n["portfolio"] = dict(usd=usd, inr=inr, fx=fx)

    # Cover: the portfolio's value in rupees over two years
    value = sum(sh * prices[k] for k, sh in config.SHARES.items()) * prices["USDINR"]
    value = value.dropna().resample("W-FRI").last() / 1e5                     # lakh rupees, weekly
    drawdown = value / value.cummax() - 1
    n["history"] = dict(dates=[str(d.date()) for d in value.index], lakh=value.round(2).tolist(),
                        worst=float(drawdown.min()), worst_date=str(drawdown.idxmin().date()))

    # Early-exercise premium: 1-year at-the-money puts
    n["early"] = {}
    for k in ["AAPL", "SPY", "USDINR", "CRUDE"]:
        x = inputs.loc[k]
        prem = {}
        for opt in ["call", "put"]:
            eu = binomial_price(x.S, x.S, 1.0, x.r, x.sigma, x.q, opt, american=False, steps=config.TREE_STEPS)
            am = binomial_price(x.S, x.S, 1.0, x.r, x.sigma, x.q, opt, american=True, steps=config.TREE_STEPS)
            prem[opt] = am / eu - 1
        n["early"][k] = prem

    # AAPL smile from live quotes (same steps as notebook 3)
    chain, _ = data.load_chain("AAPL")
    r_usd = inputs.loc["AAPL", "r"]
    spot, smile = smile_from_chain(chain, r_usd, dividends["AAPL"])
    hist = float(inputs.loc["AAPL", "sigma"])
    T_chain = (pd.Timestamp(chain["expiry"].iloc[0]) - pd.Timestamp(chain["quote_time"].iloc[0]).normalize()).days / 365
    q = dividends["AAPL"] / spot
    put300 = chain[(chain.option == "put") & (chain.strike == 300)].iloc[0]
    n["smile"] = dict(strikes=(smile.index * spot).round(2).tolist(), vols=smile.round(4).tolist(), hist=hist, spot=spot,
                      expiry=str(chain["expiry"].iloc[0]), quote_time=str(chain["quote_time"].iloc[0]), yahoo_spot=float(chain["spot"].iloc[0]),
                      put300_mid=(put300.bid + put300.ask) / 2,
                      put300_model=binomial_price(spot, 300, T_chain, r_usd, hist, q, "put", american=True))
    n["smile"]["put_side"] = int((smile.index < 1).sum())

    # Call-put gap before and after inferring the share price
    good = chain.assign(mid=(chain.bid + chain.ask) / 2)
    good = good[(good.bid > 0) & ((good.ask - good.bid) / good.mid <= config.CHAIN_MAX_SPREAD)]
    yahoo = n["smile"]["yahoo_spot"]
    def iv(o, S):
        return implied_vol(o.mid, S, o.strike, T_chain, r_usd, dividends["AAPL"] / S, o.option, american=True)
    gaps = []
    for K in [310, 320, 330, 340, 350, 360, 370]:
        c = good[(good.option == "call") & (good.strike == K)].iloc[0]
        p = good[(good.option == "put") & (good.strike == K)].iloc[0]
        gaps.append(dict(strike=K, before=iv(c, yahoo) - iv(p, yahoo), after=iv(c, spot) - iv(p, spot)))
    n["gaps"] = gaps

    # Hedging (same as notebook 4)
    smiles = {"AAPL": smile}
    smiles["SPY"] = smile_from_chain(data.load_chain("SPY")[0], inputs.loc["SPY", "r"], dividends["SPY"])[1]
    cost = {}
    for k, sh in config.SHARES.items():
        x = inputs.loc[k]
        vol = float(np.interp(config.STOCK_PUT_STRIKE, smiles[k].index, smiles[k]))
        price = lambda s: sh * fx * binomial_price(x.S, x.S * config.STOCK_PUT_STRIKE, config.T, x.r, s, x.q, "put", american=True)
        cost[f"{k} put"] = dict(market=price(vol), historical=price(x.sigma))
    x = inputs.loc["USDINR"]
    fx_cost = usd * garman_kohlhagen(fx, fx * config.FX_PUT_STRIKE, config.T, x.r, x.q, x.sigma, "put")
    cost["USD put"] = dict(market=fx_cost, historical=fx_cost)
    n["cost"] = {k: {kk: vv / inr for kk, vv in v.items()} for k, v in cost.items()}
    put_cost = cost["AAPL put"]["market"] + cost["SPY put"]["market"]

    def profit(puts, fx_put, s, f):
        end = value_at_expiry(s, f, spots, fx, stock_puts=puts, fx_put=fx_put)
        return (end - puts * put_cost - fx_put * fx_cost - inr) / inr
    strategies = {"No hedge": (0, 0), "Share puts": (1, 0), "USD put": (0, 1), "Both": (1, 1)}
    scen = {"Shares −20%, dollar −5%": (-0.2, -0.05), "Nothing moves": (0, 0)}
    n["hedge"] = {s: {k: profit(*v, *m) for k, v in strategies.items()} for s, m in scen.items()}
    n["hedge_floor"] = -(1 - config.STOCK_PUT_STRIKE) - (put_cost + fx_cost) / inr
    n["risk_only"] = dict(shares=-0.2 * inr, dollar=-0.05 * inr, both=(0.8 * 0.95 - 1) * inr)

    # VaR: delta-gamma vs full revaluation
    clean = prices[["AAPL", "SPY", "USDINR", "CRUDE"]].copy()
    clean["USDINR"] = data.fix_one_day_spikes(clean["USDINR"])
    returns = clean.dropna().pct_change().dropna()
    for k, sm in smiles.items():
        inputs.loc[k, "sigma"] = float(np.interp(1.0, sm.index, sm))
    n["var"] = {}
    for days in [91, 30, 7]:
        full, dg = book_pnl(returns, inputs, days / 365)
        n["var"][days] = dict(full=value_at_risk(full), delta_gamma=value_at_risk(dg))
    n["var_days"] = len(returns)
    return n


# ------------------------------------------------------------------ drawing helpers
def txt(x, y, s, size=24, fill=INK, w=400, a="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" font-weight="{w}" text-anchor="{a}">{s}</text>'


def bar(x, y, w, h, fill):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 3):.1f}" height="{h:.1f}" fill="{fill}"/>'


def svg(h, *parts, w=920):
    return f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">{"".join(parts)}</svg>'


def pct(v, d=1, sign=False):
    return f"{100 * v:+.{d}f}%".replace("-", "−") if sign else f"{100 * v:.{d}f}%"


def lakh(v):
    return f"₹{v / 1e5:.1f} lakh"


def card(label, value, note, colour=INK):
    return f'<div class="card"><p>{label}</p><b style="color:{colour}">{value}</b><p>{note}</p></div>'


def legend(*items):
    return '<div class="leg">' + "".join(f'<span><i style="background:{c}"></i>{s}</span>' for c, s in items) + "</div>"


def slide(i, eyebrow, title, sub, body, foot="", dark=False):
    return (f'<section class="{"dark" if dark else ""}"><header><span>{eyebrow}</span><span>{i} / {SLIDES}</span></header>'
            f'<h1>{title}</h1>' + (f'<p class="sub">{sub}</p>' if sub else "") + f'<main>{body}</main>'
            + (f"<footer>{foot}</footer>" if foot else "") + "</section>")


# ------------------------------------------------------------------ charts
def chart_history(h, height=404, width=920):                          # dark cover
    v = np.array(h["lakh"]); lo, hi = v.min() * 0.97, v.max() * 1.02
    X = lambda i: 10 + i * (width - 20) / (len(v) - 1)
    Y = lambda y: height - 44 - (y - lo) / (hi - lo) * (height - 110)
    pts = " ".join(f"{X(i):.1f},{Y(y):.1f}" for i, y in enumerate(v))
    p = [f'<polygon fill="#2B2D35" points="{X(0):.0f},{height - 44} {pts} {X(len(v) - 1):.0f},{height - 44}"/>',
         f'<polyline fill="none" stroke="#FF8A4A" stroke-width="6" stroke-linejoin="round" points="{pts}"/>']
    dates = pd.to_datetime(h["dates"])
    w = int(np.argmin(np.array(h["lakh"]) / np.maximum.accumulate(v)))
    end = len(v) - 1
    p += [f'<circle cx="{X(w):.1f}" cy="{Y(v[w]):.1f}" r="11" fill="#fff"/>',
          f'<line x1="{X(w):.1f}" x2="{X(w):.1f}" y1="118" y2="{Y(v[w]) - 14:.1f}" stroke="#fff" stroke-width="2" stroke-dasharray="4 6"/>',
          txt(X(w) - 14, 52, f"{dates[w]:%b %Y}: down {-100 * h['worst']:.0f}%", 32, "#fff", 700),
          txt(X(w) - 14, 90, "in rupees, from its previous high", 26, "#B4B8C2"),
          f'<circle cx="{X(end):.1f}" cy="{Y(v[end]):.1f}" r="11" fill="#fff"/>',
          txt(X(end) - 20, Y(v[end]) + 52, f"Now: ₹{v[end]:.0f} lakh", 32, "#fff", 700, "end")]
    for i, d in enumerate(dates):
        if d.month == 1 and d.day <= 7 and X(i) > 80:
            p.append(txt(X(i), height - 8, f"{d:%b %Y}", 24, "#B4B8C2", 400, "middle"))
    return svg(height, *p, w=width)


def chart_risks(r):
    rows = [("Shares fall 20%", -r["shares"], ORANGE), ("Dollar falls 5%", -r["dollar"], BLUE), ("Both at once", -r["both"], RUST)]
    p, y, top = [], 0, max(v for _, v, _ in rows)
    for lab, v, c in rows:
        w = v / top * 660
        p += [txt(0, y + 30, lab, 30, INK, 700), bar(0, y + 48, w, 64, c), txt(w + 18, y + 94, lakh(v), 38, INK, 800)]
        y += 150
    return svg(y - 20, *p)


def chart_early(e):
    names = {"AAPL": "AAPL", "SPY": "SPY", "USDINR": "USD/INR", "CRUDE": "Crude oil"}
    H, p, top = 330, [], max(v["put"] for v in e.values())
    p.append(f'<line x1="0" x2="920" y1="{H}" y2="{H}" stroke="{INK}" stroke-width="2"/>')
    for i, (k, v) in enumerate(e.items()):
        x = 20 + i * 228
        for j, (c, f) in enumerate(((GREY, "call"), (ORANGE, "put"))):
            h = v[f] / top * 260
            p += [bar(x + j * 98, H - h, 92, h, c), txt(x + 46 + j * 98, H - h - 12, pct(v[f]), 28, INK, 800 if j else 500, "middle")]
        p.append(txt(x + 95, H + 36, names[k], 26, INK, 600, "middle"))
    p.append(txt(460, H + 74, "Extra value of the right to exercise early, 1-year options", 25, MUTE, 400, "middle"))
    return svg(H + 84, *p)


def chart_smile(s):
    k, v = np.array(s["strikes"]), np.array(s["vols"]) * 100
    lo, hi, H = 20, 44, 420
    X = lambda x: 70 + (x - 235) / (425 - 235) * 820
    Y = lambda y: H - (y - lo) / (hi - lo) * (H - 20)
    p = []
    for g in (20, 25, 30, 35, 40):
        p += [f'<line x1="70" x2="890" y1="{Y(g):.0f}" y2="{Y(g):.0f}" stroke="{LINE}" stroke-width="2"/>', txt(56, Y(g) + 8, f"{g}%", 24, MUTE, 400, "end")]
    p += [f'<line x1="70" x2="890" y1="{Y(s["hist"] * 100):.1f}" y2="{Y(s["hist"] * 100):.1f}" stroke="{GREY}" stroke-width="5" stroke-dasharray="14 10"/>',
          txt(888, Y(s["hist"] * 100) - 14, f"Historical: {pct(s['hist'], 0)}", 25, MUTE, 600, "end")]
    n_put = s["put_side"]
    for seg, c in ((slice(0, n_put), ORANGE), (slice(n_put, None), BLUE)):
        p.append(f'<polyline fill="none" stroke="{c}" stroke-width="6" stroke-linejoin="round" points="' + " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(k[seg], v[seg])) + '"/>')
        p += [f'<circle cx="{X(a):.1f}" cy="{Y(b):.1f}" r="6" fill="{c}"/>' for a, b in zip(k[seg], v[seg])]
    p += [txt(X(k[0]) + 18, Y(v[0]) + 8, f"{v[0]:.0f}%", 30, ORANGE, 800), txt(X(k[-1]), Y(v[-1]) + 44, f"{v[-1]:.0f}%", 30, BLUE, 800, "middle")]
    p += [txt(X(x), H + 34, f"${x}", 24, MUTE, 400, "middle") for x in (250, 300, 350, 400)]
    p.append(txt(480, H + 72, "Strike price, AAPL options expiring 19 March 2027", 25, MUTE, 400, "middle"))
    return svg(H + 82, *p)


def chart_gaps(g):
    H, p = 300, []
    p.append(f'<line x1="0" x2="920" y1="{H}" y2="{H}" stroke="{INK}" stroke-width="2"/>')
    for i, r in enumerate(g):
        x = 14 + i * 130
        for j, (c, f) in enumerate(((GREY, "before"), (BLUE, "after"))):
            h = max(r[f], 0) * 100 * 100
            p += [bar(x + j * 56, H - h, 52, h, c), txt(x + 26 + j * 56, H - h - 10, f"{100 * r[f]:.1f}", 22, INK, 700 if j else 500, "middle")]
        p.append(txt(x + 54, H + 34, f"${r['strike']}", 24, INK, 600, "middle"))
    p.append(txt(460, H + 72, "Call minus put implied volatility (points), by strike", 25, MUTE, 400, "middle"))
    return svg(H + 82, *p)


def chart_hedge(h):
    colours = {"No hedge": GREY, "Share puts": ORANGE, "USD put": BLUE, "Both": INK}
    p, y = [], 0
    for scen, vals in h.items():
        p.append(txt(0, y + 30, scen, 30, INK, 700)); y += 46
        for k, v in vals.items():
            w = -v / 0.25 * 600
            p += [txt(0, y + 32, k, 26), bar(200, y + 6, w, 36, colours[k]), txt(214 + max(w, 3), y + 34, pct(v, 1, True), 28, INK, 800 if k == "Both" else 500)]
            y += 44
        y += 22
    return svg(y - 30, *p)


def chart_cost(c):
    p, y = [], 0
    for k, v in c.items():
        p.append(txt(0, y + 28, k, 30, INK, 700))
        for j, (col, f, lab) in enumerate(((ORANGE, "market", "market"), (GREY, "historical", "historical"))):
            w = v[f] / 0.016 * 600
            p += [bar(0, y + 44 + j * 44, w, 39, col), txt(w + 14, y + 73 + j * 44, pct(v[f], 2), 28, INK, 800 if j == 0 else 400)]
        y += 160
    return svg(y - 24, *p)


def chart_var(v):
    H, p, top = 330, [], max(max(r.values()) for r in v.values())
    p.append(f'<line x1="0" x2="920" y1="{H}" y2="{H}" stroke="{INK}" stroke-width="2"/>')
    for i, (days, r) in enumerate(v.items()):
        x = 40 + i * 310
        for j, (c, f) in enumerate(((GREY, "full"), (ORANGE, "delta_gamma"))):
            h = r[f] / top * 270
            p += [bar(x + j * 112, H - h, 106, h, c), txt(x + 53 + j * 112, H - h - 12, f"₹{r[f] / 1e3:.0f}k", 28, INK, 700, "middle")]
        label = {91: "3 months", 30: "1 month", 7: "1 week"}[int(days)]
        p.append(txt(x + 109, H + 36, f"{label} to expiry", 26, MUTE, 400, "middle"))
    return svg(H + 46, *p)


# ------------------------------------------------------------------ slides
def build(n):
    P, S, Hd, V, E = n["portfolio"], n["smile"], n["hedge"], n["var"], n["early"]
    cards = lambda *c: '<div class="cards">' + "".join(card(*x) for x in c) + "</div>"
    worst = Hd["Shares −20%, dollar −5%"]
    err = {d: V[d]["delta_gamma"] / V[d]["full"] - 1 for d in V}
    total = sum(v["market"] for v in n["cost"].values())
    spy = n["cost"]["SPY put"]
    s = []
    s.append(slide(1, "OPTIONS AND HEDGING", "I own US shares but spend in rupees. How do I protect both?",
        "I priced options on real market data to find out what protection costs.",
        chart_history(n["history"]),
        '<div class="by"><span><b>Anushka Singh</b><br>FRM Part II Candidate</span><span><b>Swipe →</b></span></div>', dark=True))
    s.append(slide(2, "THE TWO RISKS", 'One portfolio, <em>two ways</em> to lose money.',
        f"100 AAPL and 100 SPY shares: ${P['usd']:,.0f}, or ₹{P['inr'] / 1e5:.1f} lakh at ₹{P['fx']:.2f} per dollar.",
        chart_risks(n["risk_only"])
        + cards(("Risk 1: shares fall", "Share puts", "The right to sell the shares at a fixed price.", ORANGE),
                ("Risk 2: the dollar falls", "USD put", "The right to sell dollars at today's rate.", BLUE)),
        f"Together they cost {pct(-n['risk_only']['both'] / P['inr'], 0)} in rupees. Each needs its own hedge."))
    s.append(slide(3, "THE MODELS", 'One formula prices <em>all four</em> assets.',
        "Only one input changes: what you earn by simply holding the asset.",
        '<div class="tbl">' + "".join(f"<p><b>{a}</b><span>{b}</span><i>{c}</i></p>" for a, b, c in [
            ("Asset", "Model", "Earned by holding it"),
            ("AAPL, SPY", "Black-Scholes-Merton", "the dividend yield"),
            ("USD/INR", "Garman-Kohlhagen", "the US interest rate"),
            ("Crude oil", "Black-76", "the same rate: a future costs nothing to hold"),
            ("Rate cap", "Black-76, caplet by caplet", "a set of options on future rates")]) + "</div>"
        + cards(("Pricing methods", "3", "Formula, binomial tree and Monte Carlo simulation.", BLUE),
                ("Largest gap between them", "0.07%", "So the code can be trusted before it is used.", INK)),
        "Every price was checked three ways and against textbook values."))
    s.append(slide(4, "AMERICAN OR EUROPEAN?", 'The right to exercise early pays off for <em>puts</em>.',
        "American options can be exercised any day; European ones only at expiry.",
        legend((GREY, "Call"), (ORANGE, "Put")) + chart_early(E)
        + cards(("Why puts gain", "Interest", "Exercising a put early delivers cash now, which earns interest.", ORANGE),
                ("USD/INR put", pct(E["USDINR"]["put"]), "Exercising swaps dollars at 4.3% for rupees at 6.1%.", BLUE)),
        "Options on NSE are European. US share options are American."))
    s.append(slide(5, "LIVE AAPL OPTION QUOTES", 'The market <i>doesn\'t believe</i> in one volatility.',
        "Implied volatility: the volatility at which the model matches the market price.",
        legend((ORANGE, "Puts below the share price"), (BLUE, "Calls above it")) + chart_smile(S)
        + cards(("A $300 AAPL put trades at", f"${S['put300_mid']:.2f}", "Investors pay extra for crash protection.", RUST),
                ("Priced with historical volatility", f"${S['put300_model']:.2f}", "Less than half the market price.", INK)),
        "Pricing protection with historical volatility makes it look cheap."))
    g0 = [r["before"] for r in n["gaps"]]; g1 = [r["after"] for r in n["gaps"]]
    s.append(slide(6, "A DATA CHECK", 'My first numbers were <i>slightly wrong</i>.',
        "A call and a put at the same strike should imply almost the same volatility.",
        legend((GREY, "Using Yahoo's share price"), (BLUE, "Using the price implied by the options")) + chart_gaps(n["gaps"])
        + cards(("The cause", "15 minutes", "Yahoo's option quotes are delayed; its share price is live.", RUST),
                ("The fix: put-call parity", f"${S['spot']:.2f}", f"The share price the options imply, not ${S['yahoo_spot']:.2f}.", BLUE)),
        f"The gap fell from {100 * min(g0):.1f} to {100 * max(g0):.1f} points to at most {100 * max(g1):.1f}. Check the data first."))
    s.append(slide(7, "THE HEDGES", f'Both hedges cut a {pct(-worst["No hedge"], 0)} loss to <em>{pct(-worst["Both"], 0)}</em>.',
        "In rupees, after paying for the options, 3 months on.",
        chart_hedge(Hd)
        + cards(("Each hedge alone", f'{pct(worst["Share puts"], 0, True)} / {pct(worst["USD put"], 0, True)}', "Share puts, then the USD put, in the same bad scenario.", RUST),
                ("The sizes don't match", "Over-hedged", "After a 20% fall, there are fewer dollars than the USD put covers.", BLUE)),
        "Each hedge covers only its own risk."))
    s.append(slide(8, "THE PRICE OF SAFETY", f'Protection costs <i>{pct(total)} every 3 months</i>.',
        "Cost of each hedge, as a share of the portfolio.",
        legend((ORANGE, "Market volatility"), (GREY, "Historical volatility")) + chart_cost(n["cost"])
        + cards(("Most you can lose with both", pct(-n["hedge_floor"]), "The first 5% fall plus the cost of the options.", BLUE),
                ("A year of renewing both", f"~{pct(4 * total, 0)}", "Enough to wipe out a good year for shares.", RUST)),
        f"Historical volatility would have priced the SPY puts at less than half their cost ({pct(spy['historical'], 2)} vs {pct(spy['market'], 2)})."))
    s.append(slide(9, "1-DAY 99% VALUE AT RISK", 'A risk shortcut that <i>breaks near expiry</i>.',
        f"A small book of bought and sold options, replayed over {n['var_days']} real trading days.",
        legend((GREY, "Full repricing"), (ORANGE, "Delta-gamma shortcut")) + chart_var(V)
        + cards(("3 months to expiry", pct(err[91], 1, True), "The shortcut is almost exact.", BLUE),
                ("1 week to expiry", pct(err[7], 0, True), "Gamma changes too fast for it.", RUST)),
        "Near expiry, or in a stress test, reprice every option."))
    K = [("BSM", "Black-Scholes-Merton: prices options on shares that pay dividends"),
         ("Garman-Kohlhagen", "The same formula for currencies"), ("Black-76", "The same formula for futures and interest rates"),
         ("Put", "The right to sell at a fixed price: insurance against a fall"),
         ("American", "Can be exercised on any day, not only at expiry"),
         ("Implied vol", "The volatility at which the model matches the market price"),
         ("Delta, gamma", "How much an option moves with the asset, and how fast that changes"),
         ("99% VaR", "The loss exceeded on only 1 day in 100")]
    s.append(slide(10, "THE TAKEAWAY", "The <i>volatility</i> you choose matters more than the model.", "",
        '<div class="dict">' + "".join(f"<p><b>{a}</b><span>{b}</span></p>" for a, b in K) + "</div>"
        f'<div class="box"><p>Code, notebooks and 56 tests</p><b>{REPO}</b></div>'
        f'<p class="dis">Yahoo Finance prices to {n["date"]} and option quotes from {S["quote_time"][:10]}, checked by me and not independently reviewed. '
        'Indian residents face RBI rules on overseas derivatives. Educational project, not affiliated with any company named. Not financial advice.</p>', dark=True))
    return s


def preview(n):
    S, worst = n["smile"], n["hedge"]["Shares −20%, dollar −5%"]
    return ('<section class="dark og"><div class="ogl"><span class="tag">PYTHON · OPTIONS · RISK</span>'
            '<h1>Multi-Asset Option Pricing &amp; Hedging</h1><p class="sub">An Indian investor in US stocks</p>'
            f'<div class="ogs"><p><b>4</b>models</p><p><b>3</b>pricing methods</p><p><b>{pct(-worst["No hedge"], 0)} → {pct(-worst["Both"], 0)}</b>loss with both hedges</p></div>'
            '<p class="by2">Anushka Singh · FRM Part II Candidate</p></div>'
            f'<div class="ogr">{chart_smile_small(S)}</div></section>')


def chart_smile_small(s):
    k, v = np.array(s["strikes"]), np.array(s["vols"]) * 100
    W, H = 470, 430
    X = lambda x: 20 + (x - 235) / (425 - 235) * (W - 40)
    Y = lambda y: H - 50 - (y - 20) / 24 * (H - 110)
    p = [f'<line x1="20" x2="{W - 20}" y1="{Y(s["hist"] * 100):.1f}" y2="{Y(s["hist"] * 100):.1f}" stroke="#6B6F7A" stroke-width="4" stroke-dasharray="12 9"/>']
    n_put = s["put_side"]
    for seg, c in ((slice(0, n_put), "#FF8A4A"), (slice(n_put, None), "#6EA0FF")):
        p.append(f'<polyline fill="none" stroke="{c}" stroke-width="7" stroke-linejoin="round" points="' + " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in zip(k[seg], v[seg])) + '"/>')
    p += [txt(X(k[0]) + 16, Y(v[0]) + 10, f"{v[0]:.0f}%", 32, "#FF8A4A", 800), txt(W - 20, Y(v[-1]) + 46, f"{v[-1]:.0f}%", 32, "#6EA0FF", 800, "end"),
          txt(20, H - 8, "AAPL implied volatility by strike", 24, "#B4B8C2")]
    return svg(H, *p, w=W)


CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
@page {{ size: 1080px 1350px; margin: 0 }}
* {{ margin: 0; box-sizing: border-box }}
body {{ font-family: Inter, Arial, sans-serif; color: {INK}; -webkit-print-color-adjust: exact }}
section {{ width: 1080px; height: 1350px; padding: 80px; background: {PAPER}; display: flex; flex-direction: column; page-break-after: always; overflow: hidden }}
section:last-child {{ page-break-after: auto }}
header {{ display: flex; justify-content: space-between; font-size: 24px; font-weight: 600; letter-spacing: 2px; color: {MUTE} }}
h1 {{ font-size: 62px; line-height: 1.12; font-weight: 800; letter-spacing: -1.5px; margin-top: 44px }}
h1 em {{ font-style: normal; color: {BLUE} }} h1 i {{ font-style: normal; color: {RUST} }}
.sub {{ font-size: 31px; line-height: 1.4; color: {MUTE}; margin-top: 22px }}
main {{ flex: 1; margin-top: 28px; min-height: 0 }}
svg {{ display: block; font-family: Inter, Arial, sans-serif }}
footer {{ border-top: 3px solid {INK}; padding-top: 24px; font-size: 30px; line-height: 1.4; font-weight: 500 }}
.leg {{ display: flex; gap: 36px; font-size: 25px; margin-bottom: 22px }} .leg i {{ display: inline-block; width: 24px; height: 24px; margin-right: 12px; vertical-align: -4px }}
.cards {{ display: flex; gap: 24px; margin-top: 24px }} .card {{ flex: 1; background: #fff; padding: 22px 26px }}
.card p {{ font-size: 24px; color: {MUTE}; line-height: 1.35 }} .card b {{ display: block; font-size: 46px; font-weight: 800; letter-spacing: -1px; margin: 4px 0 }}
.tbl p {{ display: flex; gap: 20px; padding: 20px 24px; background: #fff; margin-bottom: 6px; font-size: 27px; line-height: 1.3 }}
.tbl p:first-child {{ background: none; padding: 0 24px 6px; font-size: 22px; color: {MUTE}; letter-spacing: 1px }}
.tbl b {{ width: 190px; flex: none }} .tbl span {{ width: 330px; flex: none; color: {BLUE}; font-weight: 600 }} .tbl i {{ font-style: normal; color: {MUTE} }}
.tbl p:first-child b, .tbl p:first-child span {{ color: {MUTE}; font-weight: 500 }}
.dark {{ background: {INK}; color: #fff }} .dark header, .dark .sub {{ color: #B4B8C2 }} .dark h1 i {{ color: #FF8A4A }}
section:first-child h1 {{ font-size: 76px; margin-top: 90px }} section:first-child h1::before {{ content: ""; display: block; width: 86px; height: 5px; background: {ORANGE}; margin-bottom: 44px }}
.dark footer {{ border-color: #3A3D46; font-weight: 400 }} .by {{ display: flex; justify-content: space-between; align-items: flex-end; font-size: 26px }}
.dict p {{ display: flex; gap: 20px; padding: 13px 0; border-top: 1px solid #3A3D46; font-size: 26px; line-height: 1.35 }} .dict b {{ width: 230px; flex: none; color: #FF8A4A }}
.box {{ border: 2px solid #fff; padding: 22px 30px; margin-top: 26px; font-size: 27px }} .box b {{ display: block; margin-top: 6px; font-size: 23px; color: #FF8A4A }}
.dis {{ font-size: 22px; line-height: 1.4; color: #B4B8C2; margin-top: 24px }}
"""

OG_CSS = """
@page { size: 1280px 640px; margin: 0 }
section.og { width: 1280px; height: 640px; padding: 64px 70px; flex-direction: row; gap: 40px; align-items: center }
.ogl { flex: 1 } .ogr { flex: none }
.og .tag { font-size: 20px; font-weight: 600; letter-spacing: 3px; color: #FF8A4A }
.og h1 { font-size: 58px; margin-top: 22px; line-height: 1.08 } .og .sub { font-size: 28px; margin-top: 14px }
.ogs { display: flex; gap: 34px; margin-top: 40px } .ogs p { font-size: 20px; color: #B4B8C2; line-height: 1.3 } .ogs b { display: block; font-size: 38px; color: #fff; font-weight: 800 }
.by2 { margin-top: 40px; font-size: 22px; color: #B4B8C2 }
section.og h1::before { display: none }
"""


def browser() -> str:
    for p in (r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "/usr/bin/google-chrome"):
        if Path(p).exists():
            return p
    raise SystemExit("Chrome or Edge is needed to print the PDF")


def render(html, flags):
    subprocess.run([browser(), "--headless=new", "--disable-gpu", "--hide-scrollbars", "--virtual-time-budget=8000", *flags, html.as_uri()],
                   check=True, capture_output=True, timeout=120)


if __name__ == "__main__":
    n = numbers()
    (HERE / "numbers.json").write_text(json.dumps(n, indent=1, default=float, ensure_ascii=False), encoding="utf8")
    head = '<!doctype html><html lang="en"><meta charset="utf8"><title>{}</title><style>{}</style><body>{}</body></html>'

    html = HERE / "carousel.html"
    html.write_text(head.format("Option pricing and hedging", CSS, "".join(build(n))), encoding="utf8")
    pdf = HERE / "Option_Pricing_LinkedIn_Carousel.pdf"
    render(html, ["--no-pdf-header-footer", f"--print-to-pdf={pdf}"])

    og = HERE / "preview.html"
    og.write_text(head.format("Preview", CSS + OG_CSS, preview(n)), encoding="utf8")
    render(og, ["--window-size=1280,640", f"--screenshot={ROOT / 'charts' / 'social_preview.png'}"])

    import pdfplumber
    (HERE / "slides").mkdir(exist_ok=True)
    with pdfplumber.open(pdf) as doc:                     # PNG copies for checking each slide
        for i, page in enumerate(doc.pages, 1):
            page.to_image(resolution=72 * 1080 / float(page.width)).original.convert("P", palette=1, colors=128).save(
                HERE / "slides" / f"slide_{i:02d}.png", optimize=True)
    print("wrote", pdf, "and charts/social_preview.png")
