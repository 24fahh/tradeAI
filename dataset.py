"""Step 4: turn the labelled trades into a dataset for the models.

Rows: every 4h and daily trade from pattern.py (candlestick patterns) and ichimoku.py, for every
coin (default: ETH, BNB, LTC, ADA, XRP, SOL, DOT against USDT), with a "coin" column.
1h trades are left out (fees make them a losing game whatever a model picks).
Label: 1 = the trade hit its 2:1 target first, 0 = it hit its stop first.

Every input is known at the close of the signal candle t. Inputs are "mirrored" for sell trades,
so that a positive number always means "in the trade's favour" (e.g. a sell's upper wick is
treated like a buy's lower wick, and price changes have their sign flipped). The direction
itself is also an input.

Two kinds of input:

1. Tabular (one row per trade), for train_baseline.py:
   what       coin, source (book / ichimoku), signal, timeframe, direction, entry type
   trade      risk in ATR, stop widened?, ATR as % of price
   book       trend_ok, level_ok, near_ma21, near_swing, fib
              (computed from the signal candle for Ichimoku trades)
   trend      distance to the 200 MA and the 21 MA, 21 MA slope (ATR units)
   ichimoku   tenkan-kijun gap, distance to the cloud, cloud thickness, chikou (close vs 26
              candles ago), future cloud colour, full confirmation (yes / no)
   candle t   body, rejection wick, other wick, range (ATR units), volume vs previous 24
   momentum   price change over the last 6 and 24 candles
   Some inputs are empty (NaN) early in the history (e.g. the 200 MA needs 200 candles).
   The training scripts fill them using training data only.

2. Sequence (the last 64 candles up to and including t), for train_transformer.py.
   11 numbers per candle:
     open, high, low, close as log change vs the previous close (mirrored for sells),
     body, upper wick, lower wick, range (in units of the ATR at t),
     log(volume / average of the previous 24), distance of the close to the 24-candle
     high (low for sells) in ATR, and a "missing" flag (1 where the candle had a missing hour;
     its numbers are set to 0).
   Trades with fewer than 64 candles of history are dropped.

Split (by time, never shuffled, the same dates for every coin):
   train   signal in 2017-2023 AND trade closed before 2024
   val     signal in 2024
   purged  signal in 2023 but the trade closed in 2024 or later: dropped, so no 2024 price
           ever reaches a training label
   2025 is not here at all (the setup files only cover 2017-2024); 2026 is never touched.

Note: one candle can produce several trades (e.g. a doji that is also a pin bar, entered at
the close and with a limit order). These rows are strongly related, so the scripts that train
on them must never split rows of the same time between train and validation (the time split
above already guarantees that).

Outputs:
   data/dataset_tab_<name>_<last year>.csv   one row per trade: ids, inputs, label, split
   data/dataset_seq_<name>_<last year>.npz   X: (trades, 64, 11) float32, row-aligned with the CSV
   e.g. data/dataset_tab_7coins_2024.csv

Usage:
    python dataset.py                                   # all 7 coins
    python dataset.py --symbols ETHUSDT --name eth      # one coin
"""

import argparse

import numpy as np
import pandas as pd

import ichimoku
from pattern import (LEVEL_ATR, ROOT, TIMEFRAMES, add_context, fib_ok, load_1h, to_timeframe)

SEQ_LEN = 64
VOL_N = 24
TFS = ("4h", "1d")
VAL_START = pd.Timestamp("2024-01-01", tz="UTC")
VAL_END = pd.Timestamp("2025-01-01", tz="UTC")

SYMBOLS = ["ETHUSDT", "BNBUSDT", "LTCUSDT", "ADAUSDT", "XRPUSDT", "SOLUSDT", "DOTUSDT"]
FLAG_COLS = ["trend_ok", "level_ok", "near_ma21", "near_swing", "fib"]
FEATURES = FLAG_COLS + ["risk_atr", "ma200_dist_atr", "ma21_dist_atr", "ma21_slope_atr", "tk_gap_atr",
                        "dist_cloud_atr", "cloud_thick_atr", "chikou_atr", "future_cloud_atr", "ichi_confirmed",
                        "body_atr", "reject_wick_atr", "other_wick_atr", "range_atr", "log_vol_ratio",
                        "ret_6", "ret_24"]

SEQ_FEATURES = ["open_rel", "high_rel", "low_rel", "close_rel", "body_atr", "upper_atr", "lower_atr",
                "range_atr", "log_vol_ratio", "dist_extreme_atr", "missing"]


# ---------------------------------------------------------------- candles and indicators

def build_frame(h1, tf_name):
    tf = ichimoku.add_ichimoku(add_context(to_timeframe(h1, TIMEFRAMES[tf_name])))
    c, v = tf["close"], tf["volume"]
    tf["prev_close"] = c.shift(1)
    tf["vol_ratio"] = v / v.shift(1).rolling(VOL_N, min_periods=VOL_N - 4).mean()
    tf["high24"] = tf["high"].rolling(24, min_periods=20).max()
    tf["low24"] = tf["low"].rolling(24, min_periods=20).min()
    tf["ma21_prev"] = tf["ma21"].shift(5)
    tf["close_6"] = c.shift(6)
    tf["close_24"] = c.shift(24)
    _, _, conf_buy, conf_sell = ichimoku.signals(tf)
    tf["ichi_conf_buy"], tf["ichi_conf_sell"] = conf_buy, conf_sell
    return tf


def setup_file(symbol, kind, last_year):
    """The one data/<sym>_<kind>_setups_<first>_<last>.csv file for a coin."""
    files = sorted((ROOT / "data").glob(f"{symbol.lower()}_{kind}_setups_*_{last_year}.csv"))
    if len(files) != 1:
        raise SystemExit(f"expected one {kind} setup file for {symbol} ending {last_year}, found {len(files)}")
    return files[0]


def load_trades(symbol, last_year):
    book = pd.read_csv(setup_file(symbol, "book", last_year), parse_dates=["time", "end_time"])
    book = book.rename(columns={"pattern": "signal"}).assign(source="book")
    ichi = pd.read_csv(setup_file(symbol, "ichimoku", last_year), parse_dates=["time", "end_time"])
    ichi = ichi.assign(source="ichimoku", entry_type="close")
    keep = ["source", "signal", "tf", "direction", "entry_type", "time", "end_time", "entry", "stop",
            "target", "risk_pct", "atr_pct", "stop_widened", "outcome", "net_ret", "net_R", "label"] + FLAG_COLS
    for col in FLAG_COLS:
        ichi[col] = np.nan                   # filled in below from the signal candle
    trades = pd.concat([book[keep], ichi[keep]], ignore_index=True)
    trades = trades[trades["tf"].isin(TFS)].sort_values(["time", "source", "signal"]).reset_index(drop=True)
    return trades


# ---------------------------------------------------------------- inputs

def tabular(trades, frames):
    out = []
    for tf_name in TFS:
        sub = trades[trades["tf"] == tf_name]
        f = frames[tf_name]
        t_idx = f.index.get_indexer(sub["time"])
        assert (t_idx >= 0).all(), "a trade time is missing from the candle frame"
        d = np.where(sub["direction"].to_numpy() == "buy", 1.0, -1.0)
        g = {k: f[k].to_numpy(float)[t_idx] for k in
             ["open", "high", "low", "close", "atr", "ma200", "ma21", "ma21_prev", "tenkan", "kijun",
              "cloud_top", "cloud_bottom", "span_a_now", "span_b_now", "close_26", "vol_ratio",
              "close_6", "close_24"]}
        atr, c, o, h, l = g["atr"], g["close"], g["open"], g["high"], g["low"]
        buy = d > 0
        upper, lower = h - np.maximum(o, c), np.minimum(o, c) - l
        x = pd.DataFrame(index=sub.index)
        x["risk_atr"] = sub["risk_pct"].to_numpy() / sub["atr_pct"].to_numpy()
        x["ma200_dist_atr"] = d * (c - g["ma200"]) / atr
        x["ma21_dist_atr"] = d * (c - g["ma21"]) / atr
        x["ma21_slope_atr"] = d * (g["ma21"] - g["ma21_prev"]) / atr
        x["tk_gap_atr"] = d * (g["tenkan"] - g["kijun"]) / atr
        x["dist_cloud_atr"] = np.where(buy, c - g["cloud_top"], g["cloud_bottom"] - c) / atr
        x["cloud_thick_atr"] = (g["cloud_top"] - g["cloud_bottom"]) / atr
        x["chikou_atr"] = d * (c - g["close_26"]) / atr
        x["future_cloud_atr"] = d * (g["span_a_now"] - g["span_b_now"]) / atr
        x["ichi_confirmed"] = np.where(buy, f["ichi_conf_buy"].to_numpy()[t_idx],
                                       f["ichi_conf_sell"].to_numpy()[t_idx]).astype(float)
        x["body_atr"] = d * (c - o) / atr
        x["reject_wick_atr"] = np.where(buy, lower, upper) / atr
        x["other_wick_atr"] = np.where(buy, upper, lower) / atr
        x["range_atr"] = (h - l) / atr
        x["log_vol_ratio"] = np.log(g["vol_ratio"])
        x["ret_6"] = d * np.log(c / g["close_6"])
        x["ret_24"] = d * np.log(c / g["close_24"])

        # the book's context flags for Ichimoku trades, from the signal candle (n = 1)
        hh, ll = f["high"].to_numpy(float), f["low"].to_numpy(float)
        ma21 = f["ma21"].to_numpy(float)
        sw_lo, sw_hi = f["swing_low"].to_numpy(float), f["swing_high"].to_numpy(float)
        up, down = f["trend_up"].to_numpy(bool), f["trend_down"].to_numpy(bool)
        flags = sub[FLAG_COLS].copy()
        for row, (i, t, dd) in enumerate(zip(sub.index, t_idx, d)):
            if sub.at[i, "source"] != "ichimoku":
                continue
            ref = ll[t] if dd > 0 else hh[t]
            a = f["atr"].iat[t]
            near_ma = bool(abs(ref - ma21[t]) <= LEVEL_ATR * a)
            near_sw = bool(abs(ref - (sw_lo[t] if dd > 0 else sw_hi[t])) <= LEVEL_ATR * a)
            fb = bool(fib_ok(hh, ll, t, int(dd), ref, a))
            flags.loc[i] = [bool(up[t] if dd > 0 else down[t]), near_ma or near_sw or fb, near_ma, near_sw, fb]
        x = pd.concat([flags.astype(float), x], axis=1)
        x["t_idx"] = t_idx
        out.append(x)
    return pd.concat(out).loc[trades.index]


def sequence_views(f):
    """Per-candle numbers for the buy view and the mirrored sell view (price units, not yet / ATR)."""
    o, h, l, c = (f[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    pc = f["prev_close"].to_numpy(float)
    missing = f["bad"].to_numpy(bool) | np.isnan(c) | np.isnan(pc)
    with np.errstate(invalid="ignore", divide="ignore"):
        lo_, hi_, lc_, ll_ = np.log(o / pc), np.log(h / pc), np.log(c / pc), np.log(l / pc)
        logvol = np.log(f["vol_ratio"].to_numpy(float))
    upper, lower = h - np.maximum(o, c), np.minimum(o, c) - l
    rng = h - l
    buy = np.stack([lo_, hi_, ll_, lc_, c - o, upper, lower, rng, logvol,
                    c - f["high24"].to_numpy(float)], axis=1)
    sell = np.stack([-lo_, -ll_, -hi_, -lc_, o - c, lower, upper, rng, logvol,
                     f["low24"].to_numpy(float) - c], axis=1)
    return buy, sell, missing


def sequences(trades, tab, frames):
    X = np.zeros((len(trades), SEQ_LEN, len(SEQ_FEATURES)), dtype=np.float32)
    atr_cols = [4, 5, 6, 7, 9]                     # columns divided by the ATR at t
    for tf_name in TFS:
        f = frames[tf_name]
        buy_v, sell_v, missing = sequence_views(f)
        atr = f["atr"].to_numpy(float)
        pos = np.flatnonzero((trades["tf"] == tf_name).to_numpy())
        for row in pos:
            t = int(tab["t_idx"].iat[row])
            w = slice(t - SEQ_LEN + 1, t + 1)
            v = (buy_v if trades["direction"].iat[row] == "buy" else sell_v)[w].copy()
            v[:, atr_cols] /= atr[t]
            m = missing[w] | np.isnan(v).any(axis=1)
            v[m] = 0.0
            X[row, :, :-1] = v
            X[row, :, -1] = m
    return X


# ---------------------------------------------------------------- main

def build_coin(symbol, last_year):
    """All rows and sequences for one coin. Returns (table, X)."""
    trades = load_trades(symbol, last_year)
    h1 = load_1h(f"{last_year + 1}-01-01", symbol)
    frames = {tf: build_frame(h1, tf) for tf in TFS}
    tab = tabular(trades, frames)

    enough = (tab["t_idx"] >= SEQ_LEN - 1).to_numpy()
    trades, tab = trades[enough].reset_index(drop=True), tab[enough].reset_index(drop=True)

    split = np.where(trades["time"] >= VAL_START, "val", "train")
    split = np.where((split == "train") & (trades["end_time"] >= VAL_START), "purged", split)
    split = np.where(trades["time"] >= VAL_END, "outside", split)
    trades["split"] = split

    X = sequences(trades, tab, frames)
    out = pd.concat([trades.drop(columns=FLAG_COLS), tab.drop(columns=["t_idx"])], axis=1)
    assert not out.columns.duplicated().any()
    out.insert(0, "coin", symbol)
    out["missing_candles"] = X[:, :, -1].sum(axis=1).astype(int)
    print(f"  {symbol}: {len(out)} trades ({(~enough).sum()} dropped for < {SEQ_LEN} candles of history)")
    return out, X


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--symbols", nargs="+", default=SYMBOLS, help="Binance symbols to combine")
    p.add_argument("--last-year", type=int, default=2024, help="last year in the setup files")
    p.add_argument("--name", default="7coins", help="name used in the output file names")
    p.add_argument("--unlock-2026", action="store_true", help="allow the locked 2026 holdout (final check only)")
    a = p.parse_args()
    if a.last_year > 2025 and not a.unlock_2026:
        raise SystemExit("2026 is the locked holdout (--unlock-2026).")
    if a.last_year > 2026:
        raise SystemExit("no data after 2026.")

    parts = [build_coin(s.upper(), a.last_year) for s in a.symbols]
    out = pd.concat([t for t, _ in parts], ignore_index=True)
    X = np.concatenate([x for _, x in parts])
    assert len(out) == len(X)

    feature_cols = [c for c in out.columns if c in FEATURES]
    print("\n=== split ===")
    print(out.groupby("split").agg(trades=("label", "size"), win_rate=("label", "mean"),
                                   first=("time", "min"), last=("time", "max")).to_string())
    tv = out[out["split"].isin(["train", "val"])]
    print("\n=== trades and win rate by coin (train / val) ===")
    print(tv.pivot_table(index="coin", columns="split", values="label", aggfunc=["size", "mean"])
          .round(3).to_string())
    print("\n=== trades and win rate by source / timeframe (train + val) ===")
    print(tv.groupby(["split", "source", "tf"]).agg(trades=("label", "size"),
                                                   win_rate=("label", "mean")).round(3).to_string())
    print(f"\n=== inputs ===\n  tabular: {len(feature_cols)} numbers + coin, source, signal, tf, direction, entry_type")
    nan = tv[feature_cols].isna().mean()
    nan = nan[nan > 0]
    if len(nan):
        print("  empty (NaN) share, filled later from training data only:")
        for k, v in nan.items():
            print(f"    {k:18s} {v:.1%}")
    print(f"  sequence: {X.shape}  ({SEQ_LEN} candles x {len(SEQ_FEATURES)} numbers)")
    print(f"  trades with any missing candle in their 64-candle window: {(out['missing_candles'] > 0).mean():.1%}")

    tab_path = ROOT / "data" / f"dataset_tab_{a.name}_{a.last_year}.csv"
    seq_path = ROOT / "data" / f"dataset_seq_{a.name}_{a.last_year}.npz"
    out.to_csv(tab_path, index=False)
    np.savez_compressed(seq_path, X=X, features=np.array(SEQ_FEATURES))
    print(f"\nSaved {tab_path.name} ({len(out)} rows) and {seq_path.name}")


if __name__ == "__main__":
    main()
