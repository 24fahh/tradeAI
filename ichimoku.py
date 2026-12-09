"""Ichimoku signals, tested exactly like the candlestick patterns in pattern.py.

Same data (2017-2024 only), timeframes (1h, 4h, daily), directions (buy and sell), 2:1 target,
no time limit, 0.1% fee per side, exits checked on 1h candles, and the same random baseline.

Settings: classic 9 / 26 / 52.
  tenkan   = middle of the highest high and lowest low of the last 9 candles
  kijun    = the same over 26 candles
  span_a   = (tenkan + kijun) / 2           computed now, drawn 26 candles ahead
  span_b   = middle of the last 52 candles  computed now, drawn 26 candles ahead
  cloud at candle t = span_a / span_b computed at t-26   (what the chart shows at t)
  future cloud      = span_a / span_b computed at t      (drawn ahead, already known at t)
  chikou check      = close at t vs close at t-26        (never the plotted chikou value)

Signals (buy; sell is the mirror):
  tk_cross        tenkan crosses above kijun
  kumo_breakout   close goes from at/below the cloud top to above it
  kijun_bounce    close above the cloud, the candle's low touches the kijun, close stays above it
  kumo_twist      the future cloud turns green (span_a crosses above span_b)

Confirmation filter (buy): close above the cloud, tenkan > kijun, close > close 26 candles ago,
future cloud green. Each signal is reported raw and with this filter.

Entry at the close of the signal candle. Stop at the kijun, widened to at least 0.5 ATR from the
entry if it is closer (a trade is skipped if the kijun is on the wrong side of the entry). Label: 1 = target first, 0 = stop first.

Outputs:
  (<sym> is the symbol in lower case, <years> the coin's first and last year)
  data/<sym>_ichimoku_setups_<years>.csv
  results/<sym>_ichimoku_summary_<years>.csv, results/<sym>_ichimoku_by_year_<years>.csv
  results/<sym>_ichimoku_<years>.png

Usage:
    python ichimoku.py                     # ETHUSDT
    python ichimoku.py --symbol SOLUSDT
"""

import argparse

import numpy as np
import pandas as pd

from pattern import (DEFAULT_SYMBOL, FEE, RESULTS_DIR, ROOT, RR, TIMEFRAMES, Path1h, add_context, build_baseline,
                     cell, load_1h, stats, to_timeframe)

TENKAN, KIJUN, SPAN_B, SHIFT = 9, 26, 52, 26


def mid(h, l, n):
    return (h.rolling(n).max() + l.rolling(n).min()) / 2      # NaN if a missing candle is in the window


def add_ichimoku(tf):
    h, l, c = tf["high"], tf["low"], tf["close"]
    tf["tenkan"] = mid(h, l, TENKAN)
    tf["kijun"] = mid(h, l, KIJUN)
    tf["span_a_now"] = (tf["tenkan"] + tf["kijun"]) / 2       # the future cloud, known at t
    tf["span_b_now"] = mid(h, l, SPAN_B)
    span_a, span_b = tf["span_a_now"].shift(SHIFT), tf["span_b_now"].shift(SHIFT)
    tf["cloud_top"] = np.maximum(span_a, span_b)              # the cloud drawn at t (from t-26)
    tf["cloud_bottom"] = np.minimum(span_a, span_b)
    tf["close_26"] = c.shift(SHIFT)                           # for the chikou check
    return tf


def signals(tf):
    c, l, h = tf["close"], tf["low"], tf["high"]
    tk, kj = tf["tenkan"], tf["kijun"]
    sa, sb = tf["span_a_now"], tf["span_b_now"]
    top, bot = tf["cloud_top"], tf["cloud_bottom"]
    clean = ~tf["bad"] & ~tf["bad"].shift(1, fill_value=True)

    buy = {
        "tk_cross": (tk > kj) & (tk.shift(1) <= kj.shift(1)),
        "kumo_breakout": (c > top) & (c.shift(1) <= top.shift(1)),
        "kijun_bounce": (c > top) & (l <= kj) & (c > kj),
        "kumo_twist": (sa > sb) & (sa.shift(1) <= sb.shift(1)),
    }
    sell = {
        "tk_cross": (tk < kj) & (tk.shift(1) >= kj.shift(1)),
        "kumo_breakout": (c < bot) & (c.shift(1) >= bot.shift(1)),
        "kijun_bounce": (c < bot) & (h >= kj) & (c < kj),
        "kumo_twist": (sa < sb) & (sa.shift(1) >= sb.shift(1)),
    }
    confirmed_buy = (c > top) & (tk > kj) & (c > tf["close_26"]) & (sa > sb)
    confirmed_sell = (c < bot) & (tk < kj) & (c < tf["close_26"]) & (sa < sb)
    buy = {k: (v & clean).to_numpy(bool) for k, v in buy.items()}
    sell = {k: (v & clean).to_numpy(bool) for k, v in sell.items()}
    return buy, sell, confirmed_buy.to_numpy(bool), confirmed_sell.to_numpy(bool)


def build_trades(tf_name, tf, path, h1_index):
    c = tf["close"].to_numpy(float)
    kijun, atr = tf["kijun"].to_numpy(float), tf["atr"].to_numpy(float)
    tenkan = tf["tenkan"].to_numpy(float)
    top, bot = tf["cloud_top"].to_numpy(float), tf["cloud_bottom"].to_numpy(float)
    next_h1 = tf["next_h1"].to_numpy()
    buy, sell, conf_buy, conf_sell = signals(tf)
    rows, counts = [], {"wrong_side_kijun": 0, "unresolved": 0}

    for d, sigs, conf in ((1, buy, conf_buy), (-1, sell, conf_sell)):
        for name, mask in sigs.items():
            for t in np.flatnonzero(mask):
                stop = kijun[t]
                r = path.at_close(next_h1[t], d, c[t], stop, atr[t])
                if r is None:
                    counts["wrong_side_kijun"] += 1
                    continue
                entry, stop, target, res = r
                if res is None:
                    counts["unresolved"] += 1
                    continue
                outcome, exit_price, end = res
                net = d * (exit_price / entry - 1) - 2 * FEE
                risk_pct = abs(entry - stop) / entry
                rows.append({
                    "tf": tf_name, "time": tf.index[t], "signal": name, "stop_widened": bool(stop != kijun[t]),
                    "direction": "buy" if d > 0 else "sell", "confirmed": bool(conf[t]),
                    # model inputs for later, all in ATR units and known at t
                    "atr_pct": atr[t] / c[t],
                    "tk_gap_atr": d * (tenkan[t] - kijun[t]) / atr[t],
                    "dist_cloud_atr": d * (c[t] - (top[t] if d > 0 else bot[t])) / atr[t],
                    "cloud_thick_atr": (top[t] - bot[t]) / atr[t],
                    "entry": entry, "stop": stop, "target": target, "risk_pct": risk_pct,
                    "outcome": outcome, "exit": exit_price, "end_time": h1_index[end],
                    "net_ret": net, "net_R": net / risk_pct, "label": int(outcome == "win"),
                })
    return rows, counts


def report(trades, base):
    views = {"raw": lambda g: g, "confirmed": lambda g: g[g["confirmed"]]}
    summary = []
    for tf_name in TIMEFRAMES:
        for direction in ("buy", "sell"):
            b = base[(base["tf"] == tf_name) & (base["direction"] == direction)]
            p0 = (b["outcome"] == "win").mean()
            print(f"\n=== {tf_name} {direction} | random: {len(b)} trades, win rate {p0:.1%}, "
                  f"avg {b['net_R'].mean():+.2f}R after fees ===")
            print(f"  {'signal':15s}" + "".join(f"{v:>23s}" for v in views) + f"{'median stop':>13s}")
            sub = trades[(trades["tf"] == tf_name) & (trades["direction"] == direction)]
            for name, g in sub.groupby("signal", sort=True):
                line = f"  {name:15s}"
                for vname, f in views.items():
                    s = stats(f(g))
                    line += cell(s, p0)
                    summary.append({"tf": tf_name, "direction": direction, "signal": name,
                                    "view": vname, **s, "random_win_rate": p0})
                print(line + f"{g['risk_pct'].median():12.2%}")
    print("\n  cells: trades, win rate, average result in R after fees.  * = |z| > 2 vs random win rate")
    return pd.DataFrame(summary)


def chart(summary, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(16, 7), sharex=True)
    for i, direction in enumerate(("buy", "sell")):
        for j, tf_name in enumerate(TIMEFRAMES):
            ax = axes[i, j]
            s = summary[(summary["tf"] == tf_name) & (summary["direction"] == direction)]
            labels = [f"{a} {v} ({n})" for a, v, n in zip(s["signal"], s["view"], s["n"])]
            vals = s["avg_R"].fillna(0)
            ax.barh(labels, vals, color=["#1a9850" if v > 0 else "#d73027" for v in vals])
            ax.axvline(0, color="#444", lw=0.8)
            ax.set_title(f"{tf_name} {direction}")
            ax.tick_params(axis="y", labelsize=8)
    for ax in axes[1]:
        ax.set_xlabel("average result per trade after fees (R)")
    fig.suptitle(title)
    fig.tight_layout()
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
    print(f"{symbol}: loaded 1h candles {h1.index[0]} -> {h1.index[-1]}  |  Ichimoku {TENKAN}/{KIJUN}/{SPAN_B}")
    path = Path1h(h1)

    all_trades, all_base = [], []
    for tf_name, hours in TIMEFRAMES.items():
        tf = add_ichimoku(add_context(to_timeframe(h1, hours)))
        rows, counts = build_trades(tf_name, tf, path, h1.index)
        all_trades += rows
        all_base += build_baseline(tf_name, tf, path)
        print(f"{tf_name}: {len(rows)} trades | kijun on wrong side {counts['wrong_side_kijun']} | "
              f"still open at data end {counts['unresolved']}")

    trades, base = pd.DataFrame(all_trades), pd.DataFrame(all_base)
    summary = report(trades, base)

    RESULTS_DIR.mkdir(exist_ok=True)
    trades.to_csv(ROOT / "data" / f"{sym}_ichimoku_setups_{years}.csv", index=False)
    summary.to_csv(RESULTS_DIR / f"{sym}_ichimoku_summary_{years}.csv", index=False)
    (trades.assign(year=trades["time"].dt.year)
     .groupby(["tf", "direction", "signal", "year"])
     .agg(n=("label", "size"), win_rate=("label", "mean"), avg_R=("net_R", "mean"))
     .reset_index()
     .to_csv(RESULTS_DIR / f"{sym}_ichimoku_by_year_{years}.csv", index=False))
    print(f"\nSaved data/{sym}_ichimoku_setups_{years}.csv, results/{sym}_ichimoku_summary_{years}.csv, "
          f"results/{sym}_ichimoku_by_year_{years}.csv")
    chart(summary, RESULTS_DIR / f"{sym}_ichimoku_{years}.png", f"Ichimoku signals, {symbol} {years.replace('_', '-')}")


if __name__ == "__main__":
    main()
