"""Step 1: download 1h candles from Binance public market data, for one or more coins.

No account or API key is needed. For each symbol, candles are fetched from the start of the
pair's history up to the last fully closed hour, then split into two files:

    data/<symbol>_1h.csv                  up to 2025-12-31  (used for all research)
    data/<symbol>_1h_2026_holdout.csv     2026              (locked final check)

e.g. data/ethusdt_1h.csv and data/ethusdt_1h_2026_holdout.csv.
No other script should open a holdout file until the very end of the project.

After saving, the script checks each file for duplicate rows, missing hours, impossible prices
and zero-volume candles, and prints what it finds. It does not fill gaps or drop anything.

Usage:
    python download.py                                   # ETHUSDT
    python download.py --symbols BNBUSDT LTCUSDT ADAUSDT XRPUSDT SOLUSDT DOTUSDT
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

INTERVAL = "1h"
HOUR_MS = 60 * 60 * 1000
LIMIT = 1000  # Binance returns at most 1000 candles per request

# Public market-data mirror first; the main API as a fallback.
BASE_URLS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
]

HOLDOUT_START = pd.Timestamp("2026-01-01", tz="UTC")

DATA_DIR = Path(__file__).resolve().parent / "data"
COLUMNS = ["open_time", "open", "high", "low", "close", "volume"]


def data_files(symbol):
    """(research file, holdout file) for a symbol such as 'ETHUSDT'."""
    s = symbol.lower()
    return DATA_DIR / f"{s}_1h.csv", DATA_DIR / f"{s}_1h_2026_holdout.csv"


def fetch_batch(symbol, start_ms):
    """Fetch up to LIMIT candles starting at start_ms. Tries each base URL."""
    params = {"symbol": symbol, "interval": INTERVAL, "startTime": start_ms, "limit": LIMIT}
    last_error = None
    for url in BASE_URLS:
        for attempt in range(3):
            try:
                r = requests.get(url, params=params, timeout=20)
                if r.status_code == 200:
                    return r.json()
                last_error = f"{url} -> HTTP {r.status_code}: {r.text[:200]}"
            except requests.RequestException as e:
                last_error = f"{url} -> {e}"
            time.sleep(1 + attempt)
    raise RuntimeError(f"All download attempts failed. Last error: {last_error}")


def download_all(symbol):
    """Download every closed 1h candle from the start of history to now."""
    now_ms = int(time.time() * 1000)
    start_ms = 0  # Binance starts from the first available candle
    rows = []
    while True:
        batch = fetch_batch(symbol, start_ms)
        if not batch:
            break
        for k in batch:
            open_time, o, h, l, c, v, close_time = k[:7]
            if close_time >= now_ms:  # candle still forming: skip it
                continue
            rows.append([open_time, o, h, l, c, v])
        print(f"  fetched up to {pd.to_datetime(batch[-1][0], unit='ms', utc=True)}  ({len(rows)} candles)")
        next_start = batch[-1][0] + HOUR_MS
        if len(batch) < LIMIT or next_start >= now_ms:
            break
        start_ms = next_start
        time.sleep(0.2)  # stay well under the rate limit

    df = pd.DataFrame(rows, columns=COLUMNS)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    return df


def check(df, name):
    """Report duplicates and missing hours. Changes nothing. Returns a one-line summary."""
    print(f"\n=== checks: {name} ===")
    if df.empty:
        print("  (empty)")
        return {}
    print(f"  candles: {len(df)}")
    print(f"  from {df['open_time'].iloc[0]}  to {df['open_time'].iloc[-1]}")

    dupes = int(df["open_time"].duplicated().sum())
    print(f"  duplicate open_time rows: {dupes}")

    times = df["open_time"].drop_duplicates().sort_values()
    expected = pd.date_range(times.iloc[0], times.iloc[-1], freq="1h")
    missing = expected.difference(times)
    print(f"  missing hours: {len(missing)}")
    n_gaps, largest = 0, 0
    if len(missing):
        # group consecutive missing hours into gaps
        s = pd.Series(missing)
        gap_id = (s.diff() != pd.Timedelta(hours=1)).cumsum()
        gaps = s.groupby(gap_id).agg(["first", "last", "count"])
        n_gaps, largest = len(gaps), int(gaps["count"].max())
        print(f"  gaps: {n_gaps} (largest first)")
        for _, g in gaps.sort_values("count", ascending=False).head(15).iterrows():
            print(f"    {g['first']} -> {g['last']}  ({g['count']} h)")

    bad = df[(df["high"] < df[["open", "close"]].max(axis=1)) |
             (df["low"] > df[["open", "close"]].min(axis=1)) |
             (df[["open", "high", "low", "close"]] <= 0).any(axis=1)]
    zero_vol = int((df["volume"] == 0).sum())
    print(f"  rows with impossible prices (high<body, low>body, or <=0): {len(bad)}")
    print(f"  rows with zero volume: {zero_vol}")
    return {"candles": len(df), "first": df["open_time"].iloc[0], "duplicates": dupes,
            "missing_hours": len(missing), "gaps": n_gaps, "largest_gap_h": largest,
            "impossible": len(bad), "zero_volume": zero_vol}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--symbols", nargs="+", default=["ETHUSDT"], help="Binance symbols, e.g. ETHUSDT BNBUSDT")
    a = p.parse_args()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    overview = {}
    for symbol in [s.upper() for s in a.symbols]:
        print(f"\n######## {symbol} ########")
        print(f"Downloading {symbol} {INTERVAL} candles...")
        df = download_all(symbol)
        main_file, holdout_file = data_files(symbol)

        research = df[df["open_time"] < HOLDOUT_START]
        holdout = df[df["open_time"] >= HOLDOUT_START]
        research.to_csv(main_file, index=False)
        holdout.to_csv(holdout_file, index=False)
        print(f"\nSaved {len(research)} candles -> {main_file}")
        print(f"Saved {len(holdout)} candles -> {holdout_file}  (LOCKED: do not use until the end)")

        overview[symbol] = check(research, f"{symbol} research data (before 2026)")
        check(holdout, f"{symbol} 2026 holdout")

    if len(overview) > 1:
        print("\n######## overview (research files) ########")
        print(pd.DataFrame(overview).T.to_string())


if __name__ == "__main__":
    main()
