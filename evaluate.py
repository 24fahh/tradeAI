"""Step 6: apply every frozen model ONCE to a test year, and simulate a $1,000 account per model.

Nothing is refitted or re-tuned: every model, scaling and cut-off is loaded exactly as saved
(fitted on 2017-2022, cut-offs and horizons chosen on 2023).

  --year 2024   dry run on the validation year (already seen): must reproduce the earlier numbers
  --year 2025   the honest test. Needs the 2025 setup files and dataset first:
                  python pattern.py  --symbol <coin> --end 2026-01-01     (each of the 7 coins)
                  python ichimoku.py --symbol <coin> --end 2026-01-01     (each of the 7 coins)
                  python dataset.py --last-year 2025
  --year 2026 --unlock-2026   the one-time final check on the locked holdout (1 Jan - 9 Dec 2026);
                needs the same three steps with --end 2027-01-01 / --last-year 2026 and --unlock-2026.
                Trades still open when the data ends are left out.

Models and yardsticks (all coins together, and ETH alone):
  random entries (4h + daily)   pattern.py's baseline
  every trade, no model         all pattern / Ichimoku trades of the year
  plain rule                    4h Ichimoku Kumo twist, confirmed
  logistic, boosting            Step 5a
  transformer full / cat        Step 5b, 0.2M and 3M
  forward (0.2M, slow gate, 3M) Step 5c: every candle at the chosen horizon, the gate's picks,
                                and the same trades with a coin-flip / always-buy / always-sell side

Per model: trades, win rate (target hit), average R after fees with two 95% ranges:
  [time points]  resamples single moments (as in every earlier table)
  [weeks]        resamples whole weeks (more honest: trades overlap and coins move together)

$1,000 account per model (all coins, in time order):
  - each trade risks 1% of the current balance (stop hit = -1%, target = about +2%)
  - the total size of open positions may not exceed the balance (no leverage); a trade that
    doesn't fit is made smaller to fit, and skipped if less than 10% of the balance is free
  - sells are short trades (futures / margin), same 0.1% fee per side
  - entry at the signal candle's close (limit / breakout fills a little later: ignored here)
  Also shown: "every signal" = sum of R x $10 (1% of $1,000, no cap, no compounding).

Outputs:
  results/test_<year>.csv          one row per model / group
  results/accounts_<year>.csv      the $1,000 accounts
  results/equity_<year>.png        balance over the year, per model
"""
import argparse
import heapq

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from model import ForwardGPT, TradeTransformer
from pattern import Path1h, add_context, build_baseline, load_1h, to_timeframe
from train import to_tensors, predict as tt_predict
from train_baseline import CATEGORICAL, NUMERIC, FOCUS, RESULTS_DIR, ROOT, fmt, plain_rule, summary
import train_forward as fw

START = 1000.0
RISK = 0.01
MAX_EXPOSURE = 1.0
MIN_FREE = 0.10
TF_HOURS = {"4h": 4, "1d": 24}
FLAG_COLS = ["trend_ok", "level_ok", "near_ma21", "near_swing", "fib", "stop_widened", "ichi_confirmed"]


# ---------------------------------------------------------------- statistics

def week_range(g, n_boot=2000, seed=0):
    """95% range of the average R, resampling whole weeks."""
    if len(g) < 10:
        return np.nan, np.nan
    sums = g.groupby(g["time"].dt.to_period("W"))["net_R"].agg(["sum", "size"])
    s, c = sums["sum"].to_numpy(), sums["size"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(s), size=(n_boot, len(s)))
    means = s[idx].sum(1) / c[idx].sum(1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def stats(g, what, group):
    r = summary(g, what, group)
    if r["trades"]:
        r["W_low"], r["W_high"] = week_range(g)
    return r


def show(r):
    w = f"  weeks [{r['W_low']:+.2f}, {r['W_high']:+.2f}]" if r["trades"] and not np.isnan(r.get("W_low", np.nan)) else ""
    return fmt(r) + w


def account(trades, label):
    """$1,000, 1% risk per trade, open positions <= balance. Returns (summary row, balance curve)."""
    t = trades.sort_values(["entry_time", "coin"]).reset_index(drop=True)
    bal, peak, max_dd, open_size = START, START, 0.0, 0.0
    heap, curve, taken, skipped, shrunk = [], [(t["entry_time"].min(), START)] if len(t) else [], 0, 0, 0
    streak, worst, n = 0, 0, 0

    def close_until(when):
        nonlocal bal, peak, max_dd, open_size, streak, worst
        while heap and heap[0][0] <= when:
            end, _, pnl, size = heapq.heappop(heap)
            bal += pnl
            open_size -= size
            peak = max(peak, bal)
            max_dd = max(max_dd, 1 - bal / peak)
            streak = streak + 1 if pnl < 0 else 0
            worst = max(worst, streak)
            curve.append((end, bal))

    for row in t.itertuples(index=False):
        close_until(row.entry_time)
        risk_usd = RISK * bal
        size = risk_usd / row.risk_pct
        free = MAX_EXPOSURE * bal - open_size
        if free < MIN_FREE * bal:
            skipped += 1
            continue
        if size > free:
            risk_usd *= free / size
            size = free
            shrunk += 1
        heapq.heappush(heap, (row.end_time, n, risk_usd * row.net_R, size))
        open_size += size
        n += 1
        taken += 1
    close_until(pd.Timestamp.max.tz_localize("UTC"))
    return ({"model": label, "signals": len(t), "taken": taken, "made_smaller": shrunk, "skipped": skipped,
             "final_balance": bal, "profit_usd": bal - START, "profit_pct": bal / START - 1,
             "max_drawdown_pct": max_dd, "worst_losing_streak": worst,
             "every_signal_usd": t["net_R"].sum() * RISK * START}, curve)


# ---------------------------------------------------------------- loading

def load_dataset(year):
    ds = pd.read_csv(ROOT / "data" / f"dataset_tab_7coins_{year}.csv", parse_dates=["time", "end_time"])
    seq = np.load(ROOT / "data" / f"dataset_seq_7coins_{year}.npz")["X"]
    assert len(seq) == len(ds)
    for col in FLAG_COLS:
        ds[col] = ds[col].astype(float)
    lo, hi = pd.Timestamp(f"{year}-01-01", tz="UTC"), pd.Timestamp(f"{year + 1}-01-01", tz="UTC")
    keep = ((ds["time"] >= lo) & (ds["time"] < hi)).to_numpy()
    ds = ds[keep].reset_index(drop=True)
    ds["entry_time"] = ds["time"] + pd.to_timedelta(ds["tf"].map(TF_HOURS), unit="h")
    return ds, seq[keep]


def random_entries(coins, year):
    rows = []
    for coin in coins:
        h1 = load_1h(f"{year + 1}-01-01", coin)
        path = Path1h(h1)
        for tf_name in ("4h", "1d"):
            tf = add_context(to_timeframe(h1, TF_HOURS[tf_name]))
            rows += [r | {"coin": coin} for r in build_baseline(tf_name, tf, path)]
    b = pd.DataFrame(rows)
    b = b[b["time"].dt.year == year]
    return b.assign(label=(b["outcome"] == "win").astype(int))


def transformer_probs(ckpt_path, ds, seq, device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    st = ck["settings"]
    data = to_tensors(ds, seq, ck["scaling"], st["inputs"], device)
    idx = torch.arange(len(ds), device=device)
    probs = []
    for state in ck["states"]:
        m = TradeTransformer(data[0].shape[2], data[1].shape[1], ck["cat_sizes"], seq_len=data[0].shape[1],
                             width=st["width"], n_head=st["heads"], n_layer=st["layers"], dropout=st["dropout"]).to(device)
        m.load_state_dict(state)
        probs.append(tt_predict(m, data, idx))
    return np.mean(probs, axis=0), ck["cutoff"]


def forward_trades(ckpt_path, cds, year, device):
    """The frozen guesser + gate on every candle of `year`. Returns trades at the chosen horizon
    (with gate probability) and the same trades with coin-flip / always-buy / always-sell sides."""
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    st, hz, H = ck["settings"], ck["horizon"], len(ck["horizons"])
    assert [cd["symbol"] for cd in cds] == ck["coins"]
    Xs_np = [np.clip((cd["X"] - ck["x_mean"]) / ck["x_std"], -fw.CLIP, fw.CLIP).astype(np.float32) for cd in cds]
    Xs = [torch.tensor(x, device=device) for x in Xs_np]
    mk = lambda n_in, n_out: ForwardGPT(n_in, n_out, len(cds), block_size=st["block"], width=st["width"],
                                        n_head=st["heads"], n_layer=st["layers"], dropout=st["dropout"]).to(device)
    guesser = mk(Xs_np[0].shape[1], 2 * H)
    guesser.load_state_dict(ck["guesser"])
    P = fw.predict_all(guesser, Xs, st["block"], device)
    Gs = [torch.tensor(np.concatenate([x, np.clip(np.nan_to_num((p - ck["p_mean"]) / ck["p_std"]), -fw.CLIP, fw.CLIP)],
                                      1).astype(np.float32), device=device) for x, p in zip(Xs_np, P)]
    gate = mk(Gs[0].shape[1], H)
    gate.load_state_dict(ck["gate"])
    probs = [1 / (1 + np.exp(-o)) for o in fw.predict_all(gate, Gs, st["block"], device)]

    j = ck["horizons"].index(hz)
    out = {"model": [], "flip": [], "buy": [], "sell": []}
    rng = np.random.default_rng(0)
    for cd, p, pr in zip(cds, P, probs):
        t = np.flatnonzero(cd["tradable"] & (cd["times"].year == year))
        up, dn = np.expm1(p[t, j]), np.expm1(p[t, H + j])
        d = np.where(up >= dn, 1, -1)
        tr = fw.simulate(cd, t, d, np.where(d > 0, up, dn), hz)
        tr["p"] = pr[tr["t"].to_numpy(), j]
        out["model"].append(tr)
        for key, dd in (("flip", rng.choice([1, -1], size=len(t))), ("buy", np.ones(len(t), int)),
                        ("sell", -np.ones(len(t), int))):
            out[key].append(fw.simulate(cd, t, dd, np.where(dd > 0, up, dn), hz))
    res = {k: pd.concat(v, ignore_index=True) for k, v in out.items()}
    for v in res.values():
        v["entry_time"] = v["time"] + pd.Timedelta(hours=fw.TF_HOURS)
    return res, hz, ck["cutoff"]


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--year", type=int, default=2025, choices=[2024, 2025, 2026],
                   help="2024 = dry run on the validation year; 2025 = the honest test; 2026 = final check")
    p.add_argument("--unlock-2026", action="store_true", help="needed for --year 2026 (the locked holdout)")
    a = p.parse_args()
    if a.year == 2026 and not a.unlock_2026:
        raise SystemExit("2026 is the locked holdout: add --unlock-2026 for the one-time final check.")
    year = a.year
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== test year {year} | device {device} ===")

    ds, seq = load_dataset(year)
    coins = sorted(ds["coin"].unique())
    print(f"pattern / Ichimoku trades in {year}: {len(ds)} ({', '.join(coins)})")

    sets = {}                                           # name -> trades taken (DataFrame with net_R etc.)
    rand = random_entries(coins, year)
    sets["random entries (4h + daily)"] = rand
    sets["every trade, no model"] = ds
    sets["plain rule: 4h Kumo twist confirmed"] = ds[plain_rule(ds)]

    base = pd.read_csv(RESULTS_DIR / "baseline_7coins_2024.csv")
    for name in ("logistic", "boosting"):
        model = joblib.load(ROOT / "models" / f"baseline_7coins_{name}.joblib")
        cut = base[(base["group"] == "all coins") & base["what"].str.startswith(name)]["cutoff"].iat[0]
        pr = model.predict_proba(ds[NUMERIC + CATEGORICAL])[:, 1]
        sets[f"{name}"] = ds[pr >= cut]

    for tag in ("full", "cat", "full_3M", "cat_3M"):
        path = ROOT / "models" / f"transformer_7coins_{tag}.pt"
        if path.exists():
            pr, cut = transformer_probs(path, ds, seq, device)
            sets[f"transformer ({tag.replace('_', ', ')})"] = ds[pr >= cut]

    print("building 4h candles for the forward models ...")
    cds = [fw.build_coin(s, f"{year + 1}-01-01") for s in sorted(fw.SYMBOLS)]
    for tag, label in (("", "forward 0.2M"), ("_slowgate", "forward 0.2M slow gate"), ("_3M", "forward 3M")):
        path = ROOT / "models" / f"forward_7coins{tag}.pt"
        if not path.exists():
            continue
        res, hz, cut = forward_trades(path, cds, year, device)
        if tag != "_slowgate":                          # same guesser as the 0.2M run: no need to repeat
            sets[f"{label}: every candle (h={hz})"] = res["model"]
            sets[f"{label}: coin-flip side"] = res["flip"]
            sets[f"{label}: always buy"] = res["buy"]
            sets[f"{label}: always sell"] = res["sell"]
        sets[f"{label}: gate p >= {cut:.3f}"] = res["model"][res["model"]["p"] >= cut]

    # ---- statistics
    groups = {"all coins": lambda d: d, "ETH only": lambda d: d[d["coin"] == FOCUS]}
    rows = []
    for gname, sel in groups.items():
        print(f"\n=== {year}, {gname}: average result per trade after fees, 95% ranges ===")
        for name, g in sets.items():
            r = stats(sel(g), name, gname)
            rows.append(r)
            print(show(r))

    print(f"\n=== {year}: buys vs sells of each model (all coins) ===")
    for name, g in sets.items():
        if "direction" in g and len(g):
            parts = []
            for d in ("buy", "sell"):
                q = g[g["direction"] == d]
                parts.append(f"{d} {len(q):5d} trades avg {q['net_R'].mean():+.3f}R" if len(q) else f"{d}     0")
            print(f"  {name:44s} " + " | ".join(parts))

    # ---- $1,000 accounts
    print(f"\n=== {year}: $1,000 per model, 1% risk per trade, no leverage ===")
    acc, curves = [], {}
    for name, g in sets.items():
        if not len(g) or not {"risk_pct", "end_time", "entry_time"} <= set(g.columns):
            continue                                    # random entries keep no exit times: no account
        r, curve = account(g, name)
        acc.append(r)
        curves[name] = curve
    accounts = pd.DataFrame(acc)
    for r in acc:
        print(f"  {r['model']:44s} ${r['final_balance']:8.2f}  ({r['profit_usd']:+8.2f}, {r['profit_pct']:+6.1%}) | "
              f"taken {r['taken']:5d} of {r['signals']:5d} | max drawdown {r['max_drawdown_pct']:5.1%} | "
              f"worst streak {r['worst_losing_streak']:2d} | every signal {r['every_signal_usd']:+9.2f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / f"test_{year}.csv", index=False)
    accounts.to_csv(RESULTS_DIR / f"accounts_{year}.csv", index=False)
    fig, ax = plt.subplots(figsize=(12, 7))
    for name, curve in curves.items():
        if curve:
            x, y = zip(*curve)
            ax.plot(x, y, label=name, lw=1.2 if name.startswith(("forward", "transformer", "logistic", "boosting")) else 0.8)
    ax.axhline(START, color="grey", lw=0.8, ls="--")
    ax.set_title(f"$1,000 per model, {year} (1% risk per trade, no leverage, after fees)")
    ax.set_ylabel("balance ($)")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"equity_{year}.png", dpi=120)
    print(f"\nSaved results/test_{year}.csv, results/accounts_{year}.csv, results/equity_{year}.png")


if __name__ == "__main__":
    main()
