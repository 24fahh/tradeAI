# Can candlestick patterns, Ichimoku, or a forward-guessing transformer beat random crypto trades?

Results of a research / learning project, written 2026-12-09, with the final 2026 check added
the same day. Not a trading system, and not financial advice.

## Short answer

- **Book candlestick patterns:** no edge. After fees they are about as bad as random entries.
- **Models that pick among pattern trades** (logistic, boosting, small and 3M transformers):
  no reliable skill. Their ranking ability (AUC) is 0.50–0.52, and every 95% range includes 0.
- **One simple rule:** 4h Ichimoku Kumo twist with full confirmation. It made +0.18R per trade
  in 2025, its first fair test, then **failed in 2026 (−0.29R)**. No edge.
- **The forward-guessing model (the user's design):** the most promising result.
  - The 3M version, trading at every 4h candle, was positive in all three unseen years:
    **+0.079R (2024, rising), +0.106R (2025, falling), +0.050R (2026, falling)**.
  - It beat a coin-flip direction every year.
  - In 2026 it did worse than simply "always sell", and every weekly 95% range includes 0.
  - So it shows a small ability to pick the side, but not one to trade on.
- **The "learn where to trade" gate** never learned anything that held up from one year to the
  next (AUC ≈ 0.50).
- **$1,000 accounts:** in 2025 they ended between $545 and $1,602; in 2026 the forward 3M
  account ended at $1,439. They're a single, noisy path (see below), so the average R per trade
  is the better measure.

R = result in units of the risk taken. A full stop is about −1R and a full target about +2R,
both after fees.

## Setup

**Data**
- 1h candles from Binance public data for ETH, BNB, LTC, ADA, XRP, SOL and DOT (all against
  USDT), from 2017 (SOL/DOT from 2020).
- 4h and daily candles are built from the 1h candles.
- Missing hours are not filled; any setup touching one is skipped.

**Time split** (the same dates for every coin):

| Period | Use |
|---|---|
| 2017–2022 | fit models |
| 2023 | choose cut-offs, horizons, training length |
| 2024 | validation (looked at several times) |
| 2025 | **test, used once** (Step 6) |
| 2026 (1 Jan – 9 Dec) | locked holdout, opened once for the final check (see the end) |

**Trade rules** (the same everywhere):
- Stop at least 0.5 ATR from the entry; target 2× the risk.
- Fee 0.1% per side.
- Exits checked on 1h candles. If stop and target are hit in the same hour, it counts as a loss.
- Buys and sells. Sells are short trades, which need futures or margin.
- Training rows whose trade ends after their period are dropped, so no later price reaches a
  training label.

## What was tried

| Step | Model | Trades it chooses from |
|---|---|---|
| 2–3 | Book patterns (pin bar, engulfing, harami, inside bar, stars, tweezers, doji) and Ichimoku signals, raw and with trend/level context | 1h / 4h / daily setups |
| 5a | Logistic regression, gradient boosting (22 numbers + 6 categories) | the 4h + daily pattern / Ichimoku trades |
| 5b | Transformer: trade token + the last 64 candles, 0.2M and 3.3M parameters, with all inputs ("full") or categories only ("cat") | same |
| 5c | **Forward model (user's design):** a causal transformer guesses, at every 4h candle, how far price goes up and down in the next 8/16/32/64 candles. It trades the bigger side, targets its guess, and puts the stop at half that distance. A second model (the "gate") learns which candles to trade. 0.2M and 3.2M parameters. | every 4h candle of every coin |

Fixed choices for the forward model, all made on 2023 before any test:
- horizon: 64 candles (about 11 days)
- gate cut-offs: top 10%, 20% or 30% of 2023

## Results

### Steps 2–3: patterns and rules (2017–2024)
- **1h:** everything loses, because fees are about a third of a typical stop.
- **4h book patterns:** roughly random (5 of 54 rows slightly positive).
- **4h Kumo twist, confirmed:** the best rule, +0.19R (buy) and +0.23R (sell), positive on 6 of
  7 coins.
- About 350 cells were tested, so some "good" ones are luck. That's why this rule's fair test is
  2025.

### Test year 2025 (frozen models, applied once)

All coins, average R per trade after fees. Weekly 95% range: resamples whole weeks. That's more
honest here, because trades overlap and the coins move together.

| Model | Trades | Win rate | Avg R | Weekly 95% range | ETH avg R |
|---|---|---|---|---|---|
| Random entries (4h + daily) | 35,567 | 33.5% | −0.145 | [−0.17, −0.12] | −0.155 |
| Every pattern trade, no model | 28,943 | 34.5% | −0.098 | [−0.14, −0.06] | −0.111 |
| Plain rule: 4h Kumo twist | 184 | 41.3% | **+0.184** | [−0.12, +0.52] | −0.123 |
| Logistic | 2,790 | 36.7% | +0.013 | [−0.15, +0.18] | −0.010 |
| Boosting | 2,399 | 37.9% | +0.028 | [−0.12, +0.18] | +0.086 |
| Transformer full 0.2M | 2,327 | 38.4% | +0.058 | [−0.12, +0.23] | +0.099 |
| Transformer cat 0.2M | 1,616 | 37.3% | −0.036 | [−0.19, +0.12] | −0.293 |
| Transformer full 3M | 2,182 | 38.4% | +0.036 | [−0.14, +0.20] | −0.024 |
| Transformer cat 3M | 2,038 | 37.7% | −0.032 | [−0.19, +0.14] | −0.227 |
| Forward 0.2M, every candle | 14,882 | 33.5% | +0.051 | [−0.05, +0.16] | +0.025 |
| **Forward 3M, every candle** | 14,882 | 34.9% | **+0.106** | [−0.00, +0.22] | +0.049 |
| Forward 3M, coin-flip side | 14,882 | 31.7% | −0.026 | [−0.08, +0.03] | −0.013 |
| Forward 3M, always buy | 14,882 | 29.8% | −0.082 | [−0.27, +0.11] | −0.012 |
| Forward 3M, always sell | 14,882 | 34.5% | +0.059 | [−0.15, +0.26] | −0.028 |
| Forward 0.2M + gate | 1,078 | 35.0% | +0.117 | [−0.23, +0.49] | 1 trade |
| Forward 0.2M + slow gate | 2,184 | 35.5% | +0.078 | [−0.21, +0.39] | +0.063 |
| Forward 3M + slow gate | 5,997 | 34.6% | +0.101 | [−0.03, +0.24] | −0.248 |

Win rate = share of trades that hit the 2:1 target. A pattern trade needs about 35% to break even
after fees. Forward-model trades can also close at their time limit, often in profit, so they
can break even with fewer target hits.

### The forward model in both test years

| Forward 3M, every candle | 2023 (choose) | 2024 (rising) | 2025 (falling) |
|---|---|---|---|
| guessed side | −0.003R | **+0.079R** | **+0.106R** |
| coin-flip side | −0.052R | −0.053R | −0.026R |
| always buy | — | −0.044R | −0.082R |
| always sell | — | −0.058R | +0.059R |
| its buys / its sells | — | +0.113 / +0.053R | +0.053 / +0.143R |

- **It isn't just following the trend.** In 2025 its buys made money while "always buy" lost,
  and its sells made more than "always sell". In 2024 it beat both one-sided versions too.
- **The 0.2M version is weaker.** In 2025 (+0.051R) it did no better than "always sell"
  (+0.053R).
- **2023 was flat for both** (about 0R), so the edge has shown up in 2 of 3 years.
- **Direction accuracy is only 51–53%.** With 2:1 targets that is enough to beat fees, but it's
  a thin edge.

### $1,000 per model, 2025

How the account works:
- each trade risks 1% of the current balance
- open positions may not exceed the balance (no leverage), so too-big trades are made smaller
- sells are shorts, after fees

| Model | Final balance | Profit | Worst drop | Worst losing streak | Trades taken |
|---|---|---|---|---|---|
| Forward 0.2M + slow gate | $1,602 | +60% | 36.5% | 15 | 370 / 2,184 |
| Forward 0.2M + gate | $1,469 | +47% | 45.4% | 27 | 275 / 1,078 |
| Plain rule: Kumo twist | $1,391 | +39% | 13.7% | 11 | 170 / 184 |
| Forward 0.2M, every candle | $1,371 | +37% | 29.6% | 17 | 591 / 14,882 |
| Forward 3M, every candle | $1,177 | +18% | 26.5% | 11 | 579 / 14,882 |
| Forward 3M + slow gate | $1,064 | +6% | 39.1% | 18 | 588 / 5,997 |
| Transformer cat 0.2M | $1,010 | +1% | 31.5% | 16 | 447 / 1,616 |
| Transformer full 3M | $881 | −12% | 27.5% | 14 | 487 / 2,182 |
| Transformer full 0.2M | $850 | −15% | 37.3% | 17 | 490 / 2,327 |
| Transformer cat 3M | $820 | −18% | 51.7% | 22 | 496 / 2,038 |
| Logistic | $748 | −25% | 36.7% | 16 | 520 / 2,790 |
| Every pattern trade | $571 | −43% | 56.3% | 23 | 827 / 28,943 |
| Boosting | $545 | −46% | 52.0% | 21 | 518 / 2,399 |

![Balance of every account in 2025](results/equity_2025.png)

**Read the accounts with care:**
- **A small, uneven sample.** The no-leverage cap lets an account take only about 4% of the
  forward model's signals, and same-time signals are filled alphabetically by coin. Each
  account is one path through a small sample, so the ranking mostly reflects luck. The forward
  3M model has the best average per trade but only +18%. The gates top the table, yet show no
  skill (AUC ≈ 0.50).
- **Big drops along the way.** Every account fell 14–56% from a high point at some time during
  the year.
- **Real trading would differ.** Entries are taken at the signal close (limit and breakout
  fills come a little later), and real shorting has funding costs, which aren't included.

## Honest conclusion

1. **The candlestick patterns from the book don't beat random entries** on these 7 coins after
   fees, on any timeframe. Models that rank those trades don't find reliable skill either. Making
   them bigger (0.2M → 3M) didn't help.
2. **The forward-guessing idea is the one worth continuing.** Guess the future range, trade the
   bigger side, stop at half the guess. The 3M version was positive in both test years, in
   opposite markets, and beat every simple yardstick. But:
   - it was flat in 2023
   - its honest 95% range in 2025 only just reaches zero
   - its direction accuracy is 51–53%

   This is a small, unconfirmed edge, not a proven one.
3. **Teaching the model where to trade (the gate) didn't work.** In every version, what it learned
   from 2017–2022 made it worse on 2023.
4. **The Kumo-twist rule held up in 2025** (+0.18R), but on too few trades to rely on, and it
   failed in 2026 (see the final check below).

(Written before the 2026 check; the final check below updates points 2 and 4.)

## Final check: the locked 2026 data (1 Jan – 9 Dec 2026)

The same frozen models and the same rules, run once. Trades still open on 9 Dec are left out.
**2026 fell hard**: "always buy" lost −0.21R per trade and "always sell" made +0.14R.

| Model (all coins) | Trades | Avg R | Weekly 95% range | ETH avg R | $1,000 becomes |
|---|---|---|---|---|---|
| Random entries | 33,319 | −0.176 | [−0.21, −0.14] | −0.182 | — |
| Every pattern trade | 27,653 | −0.163 | [−0.20, −0.12] | −0.159 | $848 |
| Plain rule: Kumo twist | 143 | **−0.286** | [−0.57, +0.02] | +0.099 | $734 |
| Logistic | 2,894 | −0.020 | [−0.19, +0.16] | −0.012 | $941 |
| Boosting | 2,710 | −0.091 | [−0.24, +0.06] | +0.012 | $1,156 |
| Transformer full 0.2M | 2,710 | +0.004 | [−0.17, +0.19] | +0.012 | $827 |
| Transformer cat 0.2M | 2,579 | −0.165 | [−0.35, +0.02] | −0.216 | $1,058 |
| Transformer full 3M | 2,456 | −0.149 | [−0.30, +0.02] | −0.049 | $688 |
| Transformer cat 3M | 2,626 | −0.183 | [−0.31, −0.04] | −0.440 | $1,105 |
| Forward 0.2M, every candle | 13,936 | +0.004 | [−0.09, +0.09] | −0.124 | $893 |
| **Forward 3M, every candle** | 13,936 | **+0.050** | [−0.05, +0.16] | −0.026 | **$1,439** |
| Forward 3M, coin-flip side | 13,936 | −0.016 | [−0.07, +0.03] | +0.013 | $816 |
| Forward 3M, always buy | 13,936 | −0.208 | [−0.40, −0.02] | −0.084 | $303 |
| Forward 3M, always sell | 13,936 | +0.142 | [−0.08, +0.37] | +0.045 | $1,326 |
| Forward 0.2M + gate | 1,569 | +0.239 | [−0.07, +0.56] | 0 trades | $1,206 |
| Forward 0.2M + slow gate | 2,741 | +0.119 | [−0.11, +0.37] | −0.219 | $1,386 |
| Forward 3M + slow gate | 2,969 | +0.010 | [−0.14, +0.17] | +0.195 (58 trades) | $1,438 |

![Balance of every account in 2026](results/equity_2026.png)

**What 2026 says:**
- **The Kumo-twist rule failed** (−0.29R, $1,000 → $734). Its 2025 result was luck.
- **None of the pattern-trade models has skill.** The 3M transformers were clearly negative.
- **The forward 3M model was positive for the third year running**, and turned $1,000 into
  $1,439. Its edge over the coin-flip direction held in all three test years:
  +0.13R (2024), +0.13R (2025), +0.07R (2026).
- **But in 2026 it lost to plain "always sell"** (+0.050 vs +0.142R). On each side it did better
  than the one-sided version: its sells made +0.257R against +0.142R, its buys −0.140R against
  −0.208R. Still, it bought about half the time in a falling year.
- **On ETH alone it was slightly negative** (−0.026R), and the 0.2M version had no edge at all
  (+0.004R).
- **The gates' good-looking numbers** (+0.24R, +0.12R) come from them picking mostly sells in a
  falling year. Their skill at choosing trades is still about zero.

**Updated conclusion:**
- Over three unseen years (2024 rising, 2025 and 2026 falling), the forward 3M model was
  positive every year: +0.079, +0.106 and +0.050R per trade.
- It beat a coin-flip direction every year, which shows a small but real ability to pick the
  side.
- It is not good enough to trade on:
  - the edge is about 0.05–0.10R per trade
  - every weekly 95% range includes 0
  - it didn't beat simply holding the market's direction in 2026
  - it loses on some coins
  - a $1,000 account still fell 26–42% from a high point along the way
- 2026 is now used too, so any further change to the model would need new, unseen data
  (2027 onwards) to be tested honestly.

## What's left
- **No unseen data remains.** Any new idea needs data from 2027 onwards for an honest test.
- **Ideas not tried, best tested on fresh data:**
  - several seeds for the forward model (it used one)
  - a block-bootstrap-based choice of horizon
  - a proper position-sizing rule for overlapping trades

## Reproduce

```
python download.py --symbols ETHUSDT BNBUSDT LTCUSDT ADAUSDT XRPUSDT SOLUSDT DOTUSDT
python pattern.py --symbol <coin> [--end 2026-01-01]       # each coin
python ichimoku.py --symbol <coin> [--end 2026-01-01]      # each coin
python dataset.py [--last-year 2025]
python train_baseline.py
python train.py [--inputs cat] [--width 256 --layers 4 --heads 8 --tag 3M]
python train_forward.py [--width 256 --layers 4 --heads 8 --tag 3M]
python evaluate.py --year 2025
```

Results: `results/test_2025.csv`, `results/accounts_2025.csv`,
`results/comparison_7coins_2024.csv`; full logs in `results/logs/`.
