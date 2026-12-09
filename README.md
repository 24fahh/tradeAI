# Crypto candle models: do chart patterns, Ichimoku or a transformer beat random trades?

A research / learning project that tests trading ideas honestly on 7 crypto coins, after fees,
on years the models never saw. **Not a trading system and not financial advice.**

The question: do the candlestick patterns from *The Candlestick Trading Bible* and Ichimoku
signals give better-than-random trades on crypto? If they do, can a supervised model (logistic
regression, gradient boosting, transformers) pick the best ones? And does a transformer that
**watches the past candles and guesses the future price range** do better?

Full write-up with every table: **[RESULTS.md](RESULTS.md)**.

## Results in short

Average result per trade, after 0.1% fees per side, on unseen years. R = units of the risk
taken: a full stop is about −1R, a full target about +2R.

| | 2024 (rising) | 2025 (falling) | 2026 (falling, final check) |
|---|---|---|---|
| Random entries | −0.143R | −0.145R | −0.176R |
| Every book-pattern / Ichimoku trade | −0.133R | −0.098R | −0.163R |
| Ichimoku Kumo-twist rule (best rule from the tables) | +0.124R | +0.184R | **−0.286R** |
| Best pattern-picking model (transformer, 0.2M) | +0.034R | +0.058R | +0.004R |
| **Forward model, 3M, every 4h candle** | **+0.079R** | **+0.106R** | **+0.050R** |
| Same trades, coin-flip direction | −0.053R | −0.026R | −0.016R |

- **The book's candlestick patterns have no edge after fees.** Neither do the models that pick
  among them.
- **The Kumo-twist rule** looked good up to 2025, then failed in 2026.
- **The forward model** was positive in all three unseen years and always beat a coin-flip
  direction. It shows a small, real ability to pick the side. But:
  - the edge is small (0.05–0.10R per trade)
  - every weekly 95% range includes 0
  - in 2026 it did worse than simply "always sell"

  So it is **not good enough to trade on**.
- **With $1,000** (1% risk per trade, no leverage), the forward 3M model ended 2025 at $1,177
  and 2026 at $1,439. Along the way it fell up to 42% from a high point. Single account runs are
  noisy; see [RESULTS.md](RESULTS.md).

## How the test stays honest
- **Fixed time split, the same for every coin:**

  | Period | Use |
  |---|---|
  | 2017–2022 | fit |
  | 2023 | choose settings |
  | 2024 | validation |
  | 2025 | test, used once |
  | 2026 | locked holdout, opened once at the very end |

- **No look-ahead:** training labels never use prices from a later period, and the forward
  model uses a causal mask, so it only sees past candles.
- **Same trade rules everywhere:** stop at least 0.5 ATR away, target 2× the risk, fee 0.1% per
  side, exits checked on 1h candles, and stop and target in the same hour count as a loss.
- **Yardsticks for every model:** random entries, every trade, always-buy, always-sell, and a
  coin-flip direction.
- **Two 95% ranges:** one by time point, and a more honest one that resamples whole weeks.

## The forward model (`train_forward.py`)
1. **Guess the range.** A causal transformer reads 4h candles. At **every** candle it guesses
   how far price will go up and down in the next 8, 16, 32 and 64 candles (the median, in ATRs).
2. **Trade every candle.** It trades the bigger guessed side, with the target at the guess and
   the stop at half that distance on the other side. A trade not finished by the end of the
   horizon is closed there.
3. **Learn where to trade.** A second model, the "gate", learns which candles to trade from
   out-of-fold guesses. *(It never learned anything that held up from one year to the next.)*
4. **Choose on 2023, test later.** The horizon (64 candles, about 11 days) and the cut-off were
   chosen on 2023 and kept fixed for the test years.

## Files
| File | Step | What it does |
|---|---|---|
| `download.py` | 1 | 1h candles from Binance public data (no API key); 2026 goes to a separate holdout file |
| `pattern.py` | 2–3 | book candlestick patterns on 1h / 4h / daily, trades and random baseline |
| `ichimoku.py` | 2–3 | Ichimoku signals (TK cross, Kumo breakout, Kijun bounce, Kumo twist) |
| `dataset.py` | 4 | tabular inputs + 64-candle sequences for every 4h / daily trade |
| `train_baseline.py` | 5a | logistic regression and gradient boosting |
| `model.py`, `train.py` | 5b | `TradeTransformer`: picks among pattern trades |
| `model.py`, `train_forward.py` | 5c | `ForwardGPT`: guesser + gate (the forward model) |
| `evaluate.py` | 6 | frozen models on a test year, statistics and $1,000 accounts |
| `RESULTS.md` | 7 | the write-up |
| `results/` | | result tables, charts and full run logs |
| `models/` | | fitted baseline models (`.pt` checkpoints are not in the repo) |

## Setup
Needs Python 3.11+, PyTorch, numpy, pandas, scikit-learn, matplotlib and joblib.

AMD Radeon RX 9060 XT (gfx1200) on Windows, with ROCm:
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1200]==2.15.0+rocm10.2.0"
.venv\Scripts\python.exe -m pip install numpy pandas scikit-learn matplotlib joblib
```
For other GPUs or CPU, install PyTorch with the command from
[pytorch.org](https://pytorch.org/get-started/locally/). On Windows, Smart App Control can block
the ROCm libraries (`WinError 4551`).

## Reproduce
```powershell
python download.py --symbols ETHUSDT BNBUSDT LTCUSDT ADAUSDT XRPUSDT SOLUSDT DOTUSDT
python pattern.py --symbol ETHUSDT --end 2026-01-01      # repeat for each coin
python ichimoku.py --symbol ETHUSDT --end 2026-01-01     # repeat for each coin
python dataset.py --last-year 2025
python train_baseline.py
python train.py                                           # also: --inputs cat, and --width 256 --layers 4 --heads 8 --tag 3M
python train_forward.py --width 256 --layers 4 --heads 8 --tag 3M
python evaluate.py --year 2025
```

**Data files:**
- Training reads `data/dataset_*_2024.*`. Build those first with `--end 2025-01-01` (the default)
  and `dataset.py --last-year 2024`.
- The 2026 holdout is only read with `--unlock-2026`.

## Disclaimer
This is a learning project. Past results, even on unseen years, don't promise future ones.
Crypto trading can lose money quickly, and short selling needs futures or margin with its own
costs and risks.
