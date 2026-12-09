"""Steps 2-3: find the Candlestick Trading Bible patterns, label every trade, compare with random.

Timeframes: 1h, 4h and daily (4h and daily are built from the 1h candles).
Directions: buy and sell (every pattern has a mirrored sell version).

Patterns (buy version / sell version), all decided at the close of the last pattern candle:
  pin_bar                    hammer: lower wick >= 2x body and >= 2/3 of range  /  shooting star
  dragonfly_gravestone       body <= 10% of range, lower wick >= 70% of range  /  gravestone
  engulfing                  red then green, green body covers the red body  /  mirrored
  harami                     big red (body >= 1 ATR), next body inside it and <= 30% of it  /  mirrored
  inside_bar_breakout        candle inside the previous ("mother"); buy-stop at the mother high
                             within the next 3 candles, stop at the mother low  /  sell-stop at mother low
  inside_bar_false_breakout  after an inside bar, price breaks below it and closes back inside the
                             mother range  /  breaks above and closes back inside
  morning_evening_star       big red, small (<= 30%) candle, green closing above the middle of the
                             first body (no gap required: crypto trades 24/7)  /  evening star
  tweezer                    red then green with lows within 5% of ATR  /  green then red, highs
  doji                       body <= 10% of range (no direction of its own: tested as buy and sell)

Entries (the book's two options):
  close     enter at the close of the pattern candle ("aggressive")
  limit50   limit order at 50% of the last pattern candle's range, valid for 3 candles ("conservative")
  (inside_bar_breakout uses its own breakout entry instead)

Exit (the book's money management):
  stop just past the pattern (lowest low of the pattern candles for buys, highest high for sells),
  widened to at least 0.5 ATR from the entry if it is closer than that, target = 2x the risk, no time limit. Exits are checked on 1h candles for every timeframe, so the
  order of stop and target is known much more often. If both are hit in the same hour, it is a loss.
  Fees: 0.1% per side.

Context, the book's "confluence" (recorded for every trade, used as filters in the report):
  trend      buy: close above the 200 MA and the 21 MA rising over 5 candles / sell: mirrored
  level      the pattern low (buy) / high (sell) is within 0.5 ATR of the 21 MA, or within 0.5 ATR
             of the lowest low / highest high of the 20 candles before the pattern, or inside the
             50-61.8% Fibonacci pullback zone (+-0.25 ATR) of the last swing in the 50 candles before

Random baseline: an entry at the close of every clean candle, stop at that candle's low (buy) or
high (sell), widened to at least 0.5 ATR like every trade, same 2:1 target, same fees.

Label for the model: 1 = the trade hit its target first, 0 = it hit its stop first.

Data: only data/<symbol>_1h.csv (default ETHUSDT), cut at --end (default 2025-01-01, so up to 2024).
Nothing from 2025 or the 2026 holdout file is loaded.

Outputs:
  (<sym> is the symbol in lower case, <years> the coin's first and last year, e.g. ethusdt, 2017_2024)
  data/<sym>_book_setups_<years>.csv          every trade (time, timeframe, pattern, context, outcome, label)
  results/<sym>_book_summary_<years>.csv      win rate / average result per group, all filter views
  results/<sym>_book_by_year_<years>.csv      the same per year (no filters)
  results/<sym>_book_patterns_<years>.png     chart: pattern win rate minus random, per timeframe

Usage:
    python pattern.py                      # ETHUSDT
    python pattern.py --symbol SOLUSDT
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_SYMBOL = "ETHUSDT"


def data_file(symbol):
    return ROOT / "data" / f"{symbol.lower()}_1h.csv"   # 2017-2025


def holdout_file(symbol):
    return ROOT / "data" / f"{symbol.lower()}_1h_2026_holdout.csv"   # read only when end > 2026-01-01
RESULTS_DIR = ROOT / "results"

TIMEFRAMES = {"1h": 1, "4h": 4, "1d": 24}
FEE = 0.001             # per side
RR = 2.0                # target = RR x risk
MIN_STOP_ATR = 0.5      # a stop closer than 0.5 ATR to the entry is widened to 0.5 ATR
FILL_WINDOW = 3         # candles of the pattern's timeframe for limit / breakout orders

# pattern sizes
ATR_N = 14
BIG_BODY_ATR = 1.0      # "big" candle: body >= 1 ATR
SMALL_BODY = 0.3        # "small" candle: body <= 30% of the big one
DOJI_BODY = 0.1         # doji: body <= 10% of range
PIN_WICK_BODY = 2.0     # pin bar: wick >= 2x body
PIN_WICK_RANGE = 2 / 3  # pin bar: wick >= 2/3 of range
DRAGONFLY_WICK = 0.7    # dragonfly / gravestone: wick >= 70% of range
TWEEZER_ATR = 0.05      # tweezer: lows (highs) within 5% of ATR

# context
MA_TREND, MA_FAST, MA_SLOPE = 200, 21, 5
SWING_N, FIB_N, CONTEXT_GAP = 20, 50, 3   # windows end 3 candles before the pattern candle
LEVEL_ATR, FIB_PAD_ATR = 0.5, 0.25


# ---------------------------------------------------------------- data

def load_1h(end, symbol=DEFAULT_SYMBOL):
    """1h candles before `end` on a full hourly grid. Missing hours become NaN rows."""
    df = pd.read_csv(data_file(symbol), parse_dates=["open_time"])
    if pd.Timestamp(end, tz="UTC") > pd.Timestamp("2026-01-01", tz="UTC"):   # the locked holdout, on purpose
        df = pd.concat([df, pd.read_csv(holdout_file(symbol), parse_dates=["open_time"])], ignore_index=True)
    df = df[df["open_time"] < pd.Timestamp(end, tz="UTC")].set_index("open_time")
    df = df.reindex(pd.date_range(df.index[0], df.index[-1], freq="1h"))
    df["bad"] = df[["open", "high", "low", "close", "volume"]].isna().any(axis=1) | (df["volume"] == 0)
    return df


def to_timeframe(h1, hours):
    """Build `hours`-hour candles (aligned to 00:00 UTC). A candle is bad if any hour in it is bad."""
    if hours == 1:
        tf = h1[["open", "high", "low", "close", "volume", "bad"]].copy()
    else:
        g = h1.resample(f"{hours}h", origin="epoch")
        tf = pd.DataFrame({
            "open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
            "close": g["close"].last(), "volume": g["volume"].sum(min_count=1),
            "bad": (g["bad"].sum() > 0) | (g["close"].count() < hours),
        })
    # index of the first 1h candle after this candle has closed: where a trade starts
    tf["next_h1"] = h1.index.searchsorted(tf.index + pd.Timedelta(hours=hours))
    return tf


def shift(a, k):
    out = np.full(len(a), np.nan)
    out[k:] = a[:-k]
    return out


# ---------------------------------------------------------------- step 2: context and patterns

def add_context(tf):
    c, h, l = tf["close"], tf["high"], tf["low"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1, skipna=False)
    tf["atr"] = tr.shift(1).rolling(ATR_N, min_periods=ATR_N - 2).mean()      # ATR before the candle
    tf["ma200"] = c.rolling(MA_TREND, min_periods=int(MA_TREND * 0.9)).mean()
    tf["ma21"] = c.rolling(MA_FAST, min_periods=MA_FAST - 2).mean()
    tf["trend_up"] = (c > tf["ma200"]) & (tf["ma21"] > tf["ma21"].shift(MA_SLOPE))
    tf["trend_down"] = (c < tf["ma200"]) & (tf["ma21"] < tf["ma21"].shift(MA_SLOPE))
    tf["swing_low"] = l.shift(CONTEXT_GAP).rolling(SWING_N, min_periods=SWING_N - 2).min()
    tf["swing_high"] = h.shift(CONTEXT_GAP).rolling(SWING_N, min_periods=SWING_N - 2).max()
    return tf


def detect(tf):
    """Return {pattern: (buy_mask, sell_mask, n_candles)} and the inside-bar mask."""
    o, h, l, c = (tf[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    atr = tf["atr"].to_numpy(float)
    bad = tf["bad"].to_numpy(float)
    po, ph, pl, pc = (shift(a, 1) for a in (o, h, l, c))
    ppo, pph, ppl, ppc = (shift(a, 2) for a in (o, h, l, c))

    body, rng = np.abs(c - o), h - l
    upper, lower = h - np.maximum(o, c), np.minimum(o, c) - l
    pbody, ppbody = np.abs(pc - po), np.abs(ppc - ppo)

    ok1 = (bad == 0) & ~np.isnan(atr)
    ok2 = ok1 & (shift(bad, 1) == 0)
    ok3 = ok2 & (shift(bad, 2) == 0)

    with np.errstate(invalid="ignore"):
        inside = (h < ph) & (l > pl)              # candle t inside t-1
        p_inside = (ph < pph) & (pl > ppl)        # candle t-1 inside t-2
        doji = ok1 & (rng > 0) & (body <= DOJI_BODY * rng)
        pats = {
            "pin_bar": (
                ok1 & (rng > 0) & (lower >= PIN_WICK_BODY * body) & (lower >= PIN_WICK_RANGE * rng),
                ok1 & (rng > 0) & (upper >= PIN_WICK_BODY * body) & (upper >= PIN_WICK_RANGE * rng), 1),
            "dragonfly_gravestone": (
                doji & (lower >= DRAGONFLY_WICK * rng),
                doji & (upper >= DRAGONFLY_WICK * rng), 1),
            "engulfing": (
                ok2 & (pc < po) & (c > o) & (o <= pc) & (c >= po) & (body > pbody),
                ok2 & (pc > po) & (c < o) & (o >= pc) & (c <= po) & (body > pbody), 2),
            "harami": (
                ok2 & (pc < po) & (pbody >= BIG_BODY_ATR * atr)
                & (np.maximum(o, c) <= po) & (np.minimum(o, c) >= pc) & (body <= SMALL_BODY * pbody),
                ok2 & (pc > po) & (pbody >= BIG_BODY_ATR * atr)
                & (np.maximum(o, c) <= pc) & (np.minimum(o, c) >= po) & (body <= SMALL_BODY * pbody), 2),
            "inside_bar_false_breakout": (
                ok3 & p_inside & (l < pl) & (c > ppl) & (c < pph),
                ok3 & p_inside & (h > ph) & (c < pph) & (c > ppl), 3),
            "morning_evening_star": (
                ok3 & (ppc < ppo) & (ppbody >= BIG_BODY_ATR * atr) & (pbody <= SMALL_BODY * ppbody)
                & (c > o) & (c > (ppo + ppc) / 2),
                ok3 & (ppc > ppo) & (ppbody >= BIG_BODY_ATR * atr) & (pbody <= SMALL_BODY * ppbody)
                & (c < o) & (c < (ppo + ppc) / 2), 3),
            "tweezer": (
                ok2 & (pc < po) & (c > o) & (np.abs(l - pl) <= TWEEZER_ATR * atr),
                ok2 & (pc > po) & (c < o) & (np.abs(h - ph) <= TWEEZER_ATR * atr), 2),
            "doji": (doji, doji, 1),
        }
        inside_bar = ok2 & inside
    return pats, inside_bar


def fib_ok(h, l, t, d, ref, atr):
    """Is `ref` inside the 50-61.8% pullback zone of the last swing before the pattern?"""
    end = t - CONTEXT_GAP + 1
    start = end - FIB_N
    if start < 0 or np.isnan(atr):
        return False
    wh, wl = h[start:end], l[start:end]
    if np.isnan(wh).all():
        return False
    pad = FIB_PAD_ATR * atr
    if d > 0:                                   # up-swing: low, then high; pullback down into the zone
        i_hi = int(np.nanargmax(wh))
        if i_hi == 0 or np.isnan(wl[:i_hi]).all():
            return False
        top, bottom = wh[i_hi], np.nanmin(wl[:i_hi])
        r = top - bottom
        return r > 0 and top - 0.618 * r - pad <= ref <= top - 0.5 * r + pad
    i_lo = int(np.nanargmin(wl))                # down-swing: high, then low; pullback up into the zone
    if i_lo == 0 or np.isnan(wh[:i_lo]).all():
        return False
    bottom, top = wl[i_lo], np.nanmax(wh[:i_lo])
    r = top - bottom
    return r > 0 and bottom + 0.5 * r - pad <= ref <= bottom + 0.618 * r + pad


# ---------------------------------------------------------------- trades (checked on 1h candles)

class Path1h:
    def __init__(self, h1):
        self.O, self.H, self.L = (h1[k].to_numpy(float) for k in ("open", "high", "low"))
        self.n = len(self.O)

    def resolve(self, start, d, stop, target):
        """First of stop / target from 1h candle `start` on. None if the data ends first.
        Missing hours compare as False, so they are simply skipped."""
        pos, chunk = start, 64
        while pos < self.n:
            end = min(self.n, pos + chunk)
            lo, hi = self.L[pos:end], self.H[pos:end]
            with np.errstate(invalid="ignore"):
                hit_s = (lo <= stop) if d > 0 else (hi >= stop)
                hit_t = (hi >= target) if d > 0 else (lo <= target)
            i_s = int(np.argmax(hit_s)) if hit_s.any() else 1 << 30
            i_t = int(np.argmax(hit_t)) if hit_t.any() else 1 << 30
            if i_s < (1 << 30) or i_t < (1 << 30):
                if i_s <= i_t:                         # stop first, or both in one hour -> loss
                    m = pos + i_s
                    exit_price = min(stop, self.O[m]) if d > 0 else max(stop, self.O[m])
                    return "loss", exit_price, m
                return "win", target, pos + i_t
            pos, chunk = end, chunk * 2
        return None

    @staticmethod
    def widen(entry, stop, d, atr):
        """Keep the stop at least MIN_STOP_ATR x ATR away from the entry.
        Returns None if the stop is on the wrong side of the entry (no valid trade)."""
        if (entry - stop) * d <= 0:
            return None
        gap = MIN_STOP_ATR * atr
        return min(stop, entry - gap) if d > 0 else max(stop, entry + gap)

    def at_close(self, k0, d, entry, stop, atr):
        """Enter at `entry` (a candle close). Returns (entry, stop, target, result) or None."""
        stop = self.widen(entry, stop, d, atr)
        if stop is None:
            return None
        target = entry + d * RR * (entry - stop) * d
        res = self.resolve(k0, d, stop, target)
        return entry, stop, target, res

    def pending(self, k0, window, d, price, stop, kind, atr):
        """A limit order (kind='limit') or a stop order (kind='stop') at `price` for `window` hours."""
        for f in range(k0, min(k0 + window, self.n)):
            o = self.O[f]
            if np.isnan(o):
                continue
            if kind == "limit":
                filled = self.L[f] <= price if d > 0 else self.H[f] >= price
                entry = min(price, o) if d > 0 else max(price, o)
            else:
                filled = self.H[f] >= price if d > 0 else self.L[f] <= price
                entry = max(price, o) if d > 0 else min(price, o)
            if filled:
                break
        else:
            return "no_fill"
        stop = self.widen(entry, stop, d, atr)
        if stop is None:
            return None
        target = entry + d * RR * (entry - stop) * d
        if (d > 0 and self.L[f] <= stop) or (d < 0 and self.H[f] >= stop):   # fill hour: stop only
            return entry, stop, target, ("loss", stop, f)
        return entry, stop, target, self.resolve(f + 1, d, stop, target)


def build_trades(tf_name, hours, tf, path, h1_index):
    o, h, l, c = (tf[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    atr, ma21 = tf["atr"].to_numpy(float), tf["ma21"].to_numpy(float)
    trend_up, trend_down = tf["trend_up"].to_numpy(bool), tf["trend_down"].to_numpy(bool)
    swing_low, swing_high = tf["swing_low"].to_numpy(float), tf["swing_high"].to_numpy(float)
    next_h1 = tf["next_h1"].to_numpy()
    window = FILL_WINDOW * hours
    rows, counts = [], {"no_fill": 0, "unresolved": 0, "zero_risk": 0}

    def context(t, d, lo, hi):
        ref = lo if d > 0 else hi
        swing = swing_low[t] if d > 0 else swing_high[t]
        near_ma21 = bool(abs(ref - ma21[t]) <= LEVEL_ATR * atr[t])
        near_swing = bool(abs(ref - swing) <= LEVEL_ATR * atr[t])
        fib = bool(fib_ok(h, l, t, d, ref, atr[t]))
        return {"trend_ok": bool(trend_up[t] if d > 0 else trend_down[t]),
                "near_ma21": near_ma21, "near_swing": near_swing, "fib": fib,
                "level_ok": near_ma21 or near_swing or fib}

    def record(t, pattern, d, entry_type, stop, ctx, result):
        if result is None:
            counts["zero_risk"] += 1
            return
        if result == "no_fill":
            counts["no_fill"] += 1
            return
        entry, final_stop, target, res = result
        if res is None:
            counts["unresolved"] += 1
            return
        outcome, exit_price, end = res
        net = d * (exit_price / entry - 1) - 2 * FEE
        risk_pct = abs(entry - final_stop) / entry
        rows.append({"tf": tf_name, "time": tf.index[t], "pattern": pattern,
                     "direction": "buy" if d > 0 else "sell", "entry_type": entry_type, **ctx,
                     "atr_pct": atr[t] / c[t], "entry": entry, "pattern_stop": stop, "stop": final_stop,
                     "stop_widened": bool(final_stop != stop), "target": target,
                     "risk_pct": risk_pct, "outcome": outcome, "exit": exit_price,
                     "end_time": h1_index[end], "net_ret": net, "net_R": net / risk_pct,
                     "label": int(outcome == "win")})

    pats, inside_bar = detect(tf)
    for name, (buy_mask, sell_mask, n) in pats.items():
        for d, mask in ((1, buy_mask), (-1, sell_mask)):
            for t in np.flatnonzero(mask):
                lo, hi = l[t - n + 1:t + 1].min(), h[t - n + 1:t + 1].max()
                stop = lo if d > 0 else hi
                ctx = context(t, d, lo, hi)
                k0 = next_h1[t]
                record(t, name, d, "close", stop, ctx, path.at_close(k0, d, c[t], stop, atr[t]))
                mid = (h[t] + l[t]) / 2
                if (mid - stop) * d > 0 and (c[t] - mid) * d > 0:
                    record(t, name, d, "limit50", stop, ctx, path.pending(k0, window, d, mid, stop, "limit", atr[t]))

    for t in np.flatnonzero(inside_bar):
        mh, ml = h[t - 1], l[t - 1]
        for d in (1, -1):
            trigger, stop = (mh, ml) if d > 0 else (ml, mh)
            ctx = context(t, d, ml, mh)
            record(t, "inside_bar_breakout", d, "breakout", stop, ctx,
                   path.pending(next_h1[t], window, d, trigger, stop, "stop", atr[t]))

    return rows, counts


def build_baseline(tf_name, tf, path):
    """Random entries: every clean candle, entry at close, stop at its low (buy) / high (sell)."""
    l, h, c = (tf[k].to_numpy(float) for k in ("low", "high", "close"))
    atr = tf["atr"].to_numpy(float)
    ok = (~tf["bad"].to_numpy(bool)) & ~np.isnan(atr)
    next_h1 = tf["next_h1"].to_numpy()
    rows = []
    for t in np.flatnonzero(ok):
        for d in (1, -1):
            stop = l[t] if d > 0 else h[t]
            r = path.at_close(next_h1[t], d, c[t], stop, atr[t])
            if r is None or r[3] is None:
                continue
            entry, final_stop, _, (outcome, exit_price, _) = r
            net = d * (exit_price / entry - 1) - 2 * FEE
            rows.append({"tf": tf_name, "time": tf.index[t], "direction": "buy" if d > 0 else "sell",
                         "outcome": outcome, "net_ret": net, "net_R": net / (abs(entry - final_stop) / entry)})
    return rows


# ---------------------------------------------------------------- step 3: report

def stats(g):
    n = len(g)
    if n == 0:
        return {"n": 0, "win_rate": np.nan, "avg_R": np.nan, "avg_ret": np.nan}
    return {"n": n, "win_rate": g["label"].mean(), "avg_R": g["net_R"].mean(), "avg_ret": g["net_ret"].mean()}


def cell(s, p0):
    if s["n"] == 0:
        return f"{'-':>22}"
    z = (s["win_rate"] - p0) / math.sqrt(p0 * (1 - p0) / s["n"])
    mark = "*" if abs(z) > 2 else " "
    return f"{s['n']:6d} {s['win_rate']:6.1%} {s['avg_R']:+6.2f}R{mark}"


def report(trades, base):
    views = {"raw": lambda g: g,
             "trend": lambda g: g[g["trend_ok"]],
             "trend+level": lambda g: g[g["trend_ok"] & g["level_ok"]]}
    summary = []
    for tf_name in TIMEFRAMES:
        for direction in ("buy", "sell"):
            b = base[(base["tf"] == tf_name) & (base["direction"] == direction)]
            p0 = (b["outcome"] == "win").mean()
            print(f"\n=== {tf_name} {direction} | random: {len(b)} trades, win rate {p0:.1%}, "
                  f"avg {b['net_R'].mean():+.2f}R after fees | break-even before fees: {1 / (1 + RR):.1%} ===")
            print(f"  {'pattern':27s} {'entry':9s}" + "".join(f"{v:>23s}" for v in views))
            sub = trades[(trades["tf"] == tf_name) & (trades["direction"] == direction)]
            for (pattern, entry_type), g in sub.groupby(["pattern", "entry_type"], sort=True):
                line = f"  {pattern:27s} {entry_type:9s}"
                for vname, f in views.items():
                    s = stats(f(g))
                    line += cell(s, p0)
                    summary.append({"tf": tf_name, "direction": direction, "pattern": pattern,
                                    "entry_type": entry_type, "view": vname, **s, "random_win_rate": p0})
                print(line)
    print("\n  cells: trades, win rate, average result in R after fees "
          "(+1R = gained what was risked).  * = win rate differs from random with |z| > 2")
    return pd.DataFrame(summary)


def chart(summary, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw = summary[(summary["view"] == "raw") & (summary["entry_type"] != "limit50")]
    fig, axes = plt.subplots(2, 3, figsize=(18, 9), sharex=True)
    for i, direction in enumerate(("buy", "sell")):
        for j, tf_name in enumerate(TIMEFRAMES):
            ax = axes[i, j]
            s = raw[(raw["tf"] == tf_name) & (raw["direction"] == direction)].sort_values("pattern")
            diff = (s["win_rate"] - s["random_win_rate"]) * 100
            ax.barh([f"{p} ({n})" for p, n in zip(s["pattern"], s["n"])], diff,
                    color=["#1a9850" if v > 0 else "#d73027" for v in diff])
            ax.axvline(0, color="#444", lw=0.8)
            ax.set_title(f"{tf_name} {direction}")
            ax.tick_params(axis="y", labelsize=8)
    for ax in axes[1]:
        ax.set_xlabel("win rate minus random (percentage points)")
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    print(f"Chart saved -> {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--symbol", default=DEFAULT_SYMBOL, help="Binance symbol, e.g. ETHUSDT")
    p.add_argument("--end", default="2025-01-01", help="first date NOT loaded (default keeps 2025 unseen)")
    p.add_argument("--unlock-2026", action="store_true", help="allow the locked 2026 holdout (final check only)")
    a = p.parse_args()
    if pd.Timestamp(a.end) > pd.Timestamp("2026-01-01") and not a.unlock_2026:
        raise SystemExit("--end beyond 2026-01-01 is not allowed: 2026 is the locked holdout (--unlock-2026).")
    if pd.Timestamp(a.end) > pd.Timestamp("2027-01-01"):
        raise SystemExit("--end beyond 2027-01-01: no data.")

    symbol = a.symbol.upper()
    sym = symbol.lower()
    h1 = load_1h(a.end, symbol)
    years = f"{h1.index[0].year}_{h1.index[-1].year}"
    print(f"{symbol}: loaded 1h candles {h1.index[0]} -> {h1.index[-1]}")
    path = Path1h(h1)

    all_trades, all_base = [], []
    for tf_name, hours in TIMEFRAMES.items():
        tf = add_context(to_timeframe(h1, hours))
        rows, counts = build_trades(tf_name, hours, tf, path, h1.index)
        base = build_baseline(tf_name, tf, path)
        print(f"{tf_name}: {len(tf)} candles | {len(rows)} trades | no fill {counts['no_fill']} | "
              f"still open at data end {counts['unresolved']} | zero risk {counts['zero_risk']} | "
              f"random baseline {len(base)}")
        all_trades += rows
        all_base += base

    trades, base = pd.DataFrame(all_trades), pd.DataFrame(all_base)
    summary = report(trades, base)

    trades.to_csv(ROOT / "data" / f"{sym}_book_setups_{years}.csv", index=False)
    RESULTS_DIR.mkdir(exist_ok=True)
    summary.to_csv(RESULTS_DIR / f"{sym}_book_summary_{years}.csv", index=False)
    by_year = (trades.assign(year=trades["time"].dt.year)
               .groupby(["tf", "direction", "pattern", "entry_type", "year"])
               .agg(n=("label", "size"), win_rate=("label", "mean"), avg_R=("net_R", "mean"))
               .reset_index())
    by_year.to_csv(RESULTS_DIR / f"{sym}_book_by_year_{years}.csv", index=False)
    print(f"\nSaved data/{sym}_book_setups_{years}.csv, results/{sym}_book_summary_{years}.csv, "
          f"results/{sym}_book_by_year_{years}.csv")
    chart(summary, RESULTS_DIR / f"{sym}_book_patterns_{years}.png",
          f"Candlestick Trading Bible patterns vs random entries, {symbol} {years.replace('_', '-')} (no filters)")


if __name__ == "__main__":
    main()
