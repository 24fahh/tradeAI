"""Step 5a: simple baseline models on the tabular dataset (one or many coins).

Two models, fixed settings (no tuning, so nothing is fitted to the validation year):
  logistic   logistic regression (empty values filled with the training median, inputs scaled)
  boosting   scikit-learn HistGradientBoosting (handles empty values itself), small and regularised
Inputs: the 22 tabular numbers + coin, source, signal, timeframe, direction, entry type.

Time discipline (the same dates for every coin):
  fit        trades from 2017-2022 that also closed before 2023
  choose     2023: the cut-off ("take a trade if the model's probability >= X") is chosen here,
             from 5 candidates (the model's top 10 / 20 / 30 / 40 / 50% of 2023 trades), by the
             best average result after fees, with at least 100 trades taken
  check      2024 (validation): the model and cut-off are applied once, unchanged
  2025 and 2026 are not loaded.

On 2024, for all coins together and for ETH alone, every model is compared with:
  1. random entries   pattern.py's baseline, every 4h / daily candle of every coin
  2. every trade      all 2024 trades in the dataset, no model
  3. plain rule       4h Ichimoku Kumo twist with full confirmation, no model
                      (spotted in 2017-2024 tables, so its 2024 number is somewhat flattering;
                      its fair test is 2025)
A model only counts if it beats all three.

Also printed: AUC (0.5 = no skill), the average result of the model's top 10 / 20 / 30 / 50%
of trades, and a 95% range for each average result. The range resamples whole points in time
(all coins, timeframes and directions at the same moment together), because the coins move
together and trades at the same time are related.

Outputs:
  results/baseline_<dataset>_2024.csv        one row per model / comparison / coin group
  models/baseline_<dataset>_<model>.joblib   the fitted models (fitted on 2017-2022)

Usage:
    python train_baseline.py                   # data/dataset_tab_7coins_2024.csv
    python train_baseline.py --dataset eth     # data/dataset_tab_eth_2024.csv
"""

import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pattern import RESULTS_DIR, ROOT, Path1h, add_context, build_baseline, load_1h, to_timeframe

CATEGORICAL = ["coin", "source", "signal", "tf", "direction", "entry_type"]
NUMERIC = ["trend_ok", "level_ok", "near_ma21", "near_swing", "fib", "risk_atr", "atr_pct", "stop_widened",
           "ma200_dist_atr", "ma21_dist_atr", "ma21_slope_atr", "tk_gap_atr", "dist_cloud_atr",
           "cloud_thick_atr", "chikou_atr", "future_cloud_atr", "ichi_confirmed", "body_atr",
           "reject_wick_atr", "other_wick_atr", "range_atr", "log_vol_ratio", "ret_6", "ret_24"]

FIT_END = pd.Timestamp("2023-01-01", tz="UTC")
CHOOSE_END = pd.Timestamp("2024-01-01", tz="UTC")
VAL_END = pd.Timestamp("2025-01-01", tz="UTC")
TOP_FRACTIONS = [0.10, 0.20, 0.30, 0.40, 0.50]
MIN_TRADES = 100
SEED = 0
FOCUS = "ETHUSDT"


def make_models():
    logistic = Pipeline([
        ("prep", ColumnTransformer([
            ("num", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])),
        ("model", LogisticRegression(C=0.1, max_iter=5000)),
    ])
    boosting = Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)])),
        ("model", HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200,
            l2_regularization=1.0, early_stopping=False, random_state=SEED)),
    ])
    return {"logistic": logistic, "boosting": boosting}


def plain_rule(df):
    return (df["source"] == "ichimoku") & (df["signal"] == "kumo_twist") & (df["tf"] == "4h") \
        & (df["ichi_confirmed"] == 1)


def summary(g, name, group):
    n = len(g)
    r = {"group": group, "what": name, "trades": n}
    if n == 0:
        return r
    lo, hi = bootstrap_range(g)
    return r | {"time_points": g["time"].nunique(), "win_rate": g["label"].mean(),
                "avg_R": g["net_R"].mean(), "avg_ret": g["net_ret"].mean(), "R_low": lo, "R_high": hi}


def bootstrap_range(g, n_boot=2000, seed=SEED):
    """95% range of the average R, resampling whole points in time (all related trades together)."""
    if len(g) < 10:
        return np.nan, np.nan
    sums = g.groupby("time")["net_R"].agg(["sum", "size"])
    s, c = sums["sum"].to_numpy(), sums["size"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    means = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def fmt(r):
    if r["trades"] == 0:
        return f"  {r['what']:36s}      0 trades"
    rng = f"  [{r['R_low']:+.2f}, {r['R_high']:+.2f}]" if not np.isnan(r.get("R_low", np.nan)) else ""
    return (f"  {r['what']:36s} {r['trades']:6d} trades ({r['time_points']:5d} times) | "
            f"win {r['win_rate']:6.1%} | avg {r['avg_R']:+.3f}R{rng}")


def random_2024(coins):
    """pattern.py's random baseline on 4h and daily candles of each coin, signals in 2024 only."""
    rows = []
    for coin in coins:
        h1 = load_1h("2025-01-01", coin)
        path = Path1h(h1)
        for tf_name, hours in (("4h", 4), ("1d", 24)):
            tf = add_context(to_timeframe(h1, hours))
            rows += [r | {"coin": coin} for r in build_baseline(tf_name, tf, path)]
    b = pd.DataFrame(rows)
    b = b[(b["time"] >= CHOOSE_END) & (b["time"] < VAL_END)]
    return b.assign(label=(b["outcome"] == "win").astype(int))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="7coins", help="reads data/dataset_tab_<dataset>_2024.csv")
    a = p.parse_args()

    ds = pd.read_csv(ROOT / "data" / f"dataset_tab_{a.dataset}_2024.csv", parse_dates=["time", "end_time"])
    ds = ds[ds["split"].isin(["train", "val"])]
    for col in ["trend_ok", "level_ok", "near_ma21", "near_swing", "fib", "stop_widened", "ichi_confirmed"]:
        ds[col] = ds[col].astype(float)
    coins = sorted(ds["coin"].unique())

    fit = ds[(ds["time"] < FIT_END) & (ds["end_time"] < FIT_END)]
    choose = ds[(ds["time"] >= FIT_END) & (ds["time"] < CHOOSE_END)]
    val = ds[(ds["time"] >= CHOOSE_END) & (ds["time"] < VAL_END)]
    print(f"dataset {a.dataset}: {len(coins)} coins ({', '.join(coins)})")
    print(f"fit 2017-2022: {len(fit)} trades | choose 2023: {len(choose)} | check 2024: {len(val)}")
    print(f"(2017-2022 trades still open on 1 Jan 2023 left out of fitting: "
          f"{((ds['time'] < FIT_END) & (ds['end_time'] >= FIT_END)).sum()})")

    groups = {"all coins": lambda d: d}
    if FOCUS in coins and len(coins) > 1:
        groups["ETH only"] = lambda d: d[d["coin"] == FOCUS]

    rand = random_2024(coins)
    results = []
    for gname, sel in groups.items():
        results.append(summary(sel(rand), "random entries (4h + daily)", gname))
        results.append(summary(sel(val), "every trade, no model", gname))
        results.append(summary(sel(val[plain_rule(val)]), "plain rule: 4h Kumo twist confirmed", gname))

    (ROOT / "models").mkdir(exist_ok=True)
    details = {}
    for name, model in make_models().items():
        model.fit(fit[NUMERIC + CATEGORICAL], fit["label"])
        joblib.dump(model, ROOT / "models" / f"baseline_{a.dataset}_{name}.joblib")

        # --- choose the cut-off on 2023 (all coins)
        p_choose = model.predict_proba(choose[NUMERIC + CATEGORICAL])[:, 1]
        print(f"\n[{name}] choosing the cut-off on 2023 (AUC {roc_auc_score(choose['label'], p_choose):.3f}):")
        best = None
        for q in TOP_FRACTIONS:
            cut = np.quantile(p_choose, 1 - q)
            g = choose[p_choose >= cut]
            s = summary(g, f"top {q:.0%} (p >= {cut:.3f})", "2023")
            print(fmt(s))
            if len(g) >= MIN_TRADES and (best is None or s["avg_R"] > best[1]):
                best = (cut, s["avg_R"], q)
        cut, _, q = best
        print(f"  -> cut-off p >= {cut:.3f} (top {q:.0%} of 2023)")

        # --- apply once to 2024
        p_val = pd.Series(model.predict_proba(val[NUMERIC + CATEGORICAL])[:, 1], index=val.index)
        for gname, sel in groups.items():
            v = sel(val)
            r = summary(v[p_val[v.index] >= cut], f"{name}: p >= {cut:.3f}", gname)
            r["auc_2024"] = roc_auc_score(v["label"], p_val[v.index])
            r["cutoff"] = cut
            results.append(r)
        details[name] = (p_val, val[p_val >= cut], model)

    for gname in groups:
        print(f"\n=== 2024 (validation), {gname}: average result per trade after fees, 95% range ===")
        for r in results:
            if r["group"] == gname:
                print(fmt(r) + (f"  AUC {r['auc_2024']:.3f}" if "auc_2024" in r else ""))

    if "ETH only" in groups:
        old = RESULTS_DIR / "baseline_2024.csv"
        if old.exists():
            o = pd.read_csv(old)
            o = o[o["what"].str.startswith(("logistic", "boosting"))]
            print("\n  reference, models trained on ETH only (earlier run):")
            for _, r in o.iterrows():
                print(f"    {r['what']:34s} {int(r['trades']):6d} trades | win {r['win_rate']:6.1%} | "
                      f"avg {r['avg_R']:+.3f}R | AUC {r['auc_2024']:.3f}")

    print("\n=== 2024: model's top-ranked trades (no cut-off) ===")
    for gname, sel in groups.items():
        v = sel(val)
        for name, (p_val, _, _) in details.items():
            order = v.index[np.argsort(-p_val[v.index].to_numpy())]
            for q in (0.10, 0.20, 0.30, 0.50):
                print(fmt(summary(v.loc[order[: int(len(v) * q)]], f"{gname}: {name} top {q:.0%}", gname)))

    print("\n=== 2024, all coins: what each model took, by source / timeframe / direction ===")
    for name, (_, taken, _) in details.items():
        print(f"  [{name}]")
        t = taken.groupby(["source", "tf", "direction"]).agg(trades=("label", "size"), win_rate=("label", "mean"),
                                                            avg_R=("net_R", "mean"))
        print("    " + t.round(3).to_string().replace("\n", "\n    "))
        t = taken.groupby("coin").agg(trades=("label", "size"), win_rate=("label", "mean"), avg_R=("net_R", "mean"))
        print("    " + t.round(3).to_string().replace("\n", "\n    "))

    print("\n=== what the models rely on (measured on 2023, not 2024) ===")
    lr = details["logistic"][2]
    names = lr.named_steps["prep"].get_feature_names_out()
    coef = pd.Series(lr.named_steps["model"].coef_[0], index=names).sort_values(key=np.abs, ascending=False)
    print("  logistic, largest weights (inputs are scaled, + = more likely to win):")
    for k, v in coef.head(10).items():
        print(f"    {k:40s} {v:+.3f}")
    gb = details["boosting"][2]
    sample = choose.sample(min(len(choose), 20000), random_state=SEED)
    imp = permutation_importance(gb, sample[NUMERIC + CATEGORICAL], sample["label"], scoring="roc_auc",
                                 n_repeats=5, random_state=SEED)
    imp = pd.Series(imp.importances_mean, index=NUMERIC + CATEGORICAL).sort_values(ascending=False)
    print("  boosting, AUC lost on 2023 when an input is shuffled:")
    for k, v in imp.head(10).items():
        print(f"    {k:40s} {v:+.4f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"baseline_{a.dataset}_2024.csv"
    pd.DataFrame(results).to_csv(out, index=False)
    print(f"\nSaved {out.relative_to(ROOT)} and models/baseline_{a.dataset}_*.joblib")


if __name__ == "__main__":
    main()
