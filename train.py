"""Step 5b: train the small trade transformer (model.py) and compare it on 2024.

Same time discipline as train_baseline.py (the same dates for every coin):
  fit      trades from 2017-2022 that also closed before 2023
  choose   2023: early stopping (best epoch by 2023 AUC) and the cut-off (top 10..50% of 2023)
  check    2024: the averaged model and the cut-off are applied once, unchanged
  2025 and 2026 are not loaded.

Inputs (--inputs):
  full   64 candles + trade token from the categories AND the tabular numbers
  cat    64 candles + trade token from the categories only (does the chart add anything?)

Scaling uses 2017-2022 (fit) only: each input is standardised, clipped at +-5, and empty
tabular values become 0 with an extra "was empty" flag. The candle "missing" flag is left as 0/1.

Several seeds (--seeds) are trained and their probabilities averaged, because with this little
signal one seed's result is mostly luck.

Outputs:
  results/transformer_<dataset>_<inputs>_2024.csv
  models/transformer_<dataset>_<inputs>.pt     (all seeds + scaling + category ids + settings)

Usage:
    python train.py                       # 7 coins, full inputs, 3 seeds
    python train.py --inputs cat
    python train.py --seeds 1 --epochs 2  # quick check that everything runs
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from model import TradeTransformer
from train_baseline import (CATEGORICAL, CHOOSE_END, FIT_END, FOCUS, MIN_TRADES, NUMERIC, RESULTS_DIR, ROOT,
                            TOP_FRACTIONS, VAL_END, fmt, plain_rule, random_2024, summary)

FLAG_COLS = ["trend_ok", "level_ok", "near_ma21", "near_swing", "fib", "stop_widened", "ichi_confirmed"]
CLIP = 5.0


def load(dataset):
    ds = pd.read_csv(ROOT / "data" / f"dataset_tab_{dataset}_2024.csv", parse_dates=["time", "end_time"])
    X = np.load(ROOT / "data" / f"dataset_seq_{dataset}_2024.npz")
    seq, seq_names = X["X"], list(X["features"])
    assert len(seq) == len(ds), "table and sequence file are not row-aligned"
    for col in FLAG_COLS:
        ds[col] = ds[col].astype(float)
    keep = ds["split"].isin(["train", "val"]).to_numpy()
    return ds[keep].reset_index(drop=True), seq[keep], seq_names


def make_scaling(ds, seq, seq_names, fit_idx):
    """All numbers taken from the 2017-2022 fit rows only."""
    s = seq[fit_idx]
    seq_mean, seq_std = s.mean(axis=(0, 1)), s.std(axis=(0, 1)) + 1e-8
    m = seq_names.index("missing")
    seq_mean[m], seq_std[m] = 0.0, 1.0                     # keep the 0/1 flag as it is
    num = ds.loc[fit_idx, NUMERIC]
    cats = {c: {v: i + 1 for i, v in enumerate(sorted(ds.loc[fit_idx, c].unique()))} for c in CATEGORICAL}
    return {"seq_mean": seq_mean, "seq_std": seq_std,
            "num_mean": num.mean().to_numpy(), "num_std": num.std().to_numpy() + 1e-8,
            "cats": cats}                                  # id 0 = not seen in 2017-2022


def to_tensors(ds, seq, sc, inputs, device):
    x_seq = np.clip((seq - sc["seq_mean"]) / sc["seq_std"], -CLIP, CLIP)
    if inputs == "full":
        raw = ds[NUMERIC].to_numpy(dtype=float)
        empty = np.isnan(raw)
        num = np.clip((raw - sc["num_mean"]) / sc["num_std"], -CLIP, CLIP)
        num = np.concatenate([np.where(empty, 0.0, num), empty.astype(float)], axis=1)
    else:
        num = np.zeros((len(ds), 0))
    cat = np.stack([ds[c].map(sc["cats"][c]).fillna(0).astype(int).to_numpy() for c in CATEGORICAL], axis=1)
    t = lambda a, dt: torch.tensor(a, dtype=dt, device=device)
    return (t(x_seq, torch.float32), t(num, torch.float32), t(cat, torch.long),
            t(ds["label"].to_numpy(), torch.float32))


@torch.no_grad()
def predict(model, data, idx, batch=4096):
    model.eval()
    out = []
    for i in range(0, len(idx), batch):
        b = idx[i:i + batch]
        out.append(torch.sigmoid(model(data[0][b], data[1][b], data[2][b])))
    model.train()
    return torch.cat(out).cpu().numpy()


def train_one(seed, a, data, cat_sizes, fit_idx, choose_idx, choose_y, device):
    torch.manual_seed(seed)
    model = TradeTransformer(data[0].shape[2], data[1].shape[1], cat_sizes, seq_len=data[0].shape[1],
                             width=a.width, n_head=a.heads, n_layer=a.layers, dropout=a.dropout).to(device)
    if seed == 0:
        print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.3f}M parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    fit_t = torch.tensor(fit_idx, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    best_auc, best_state, best_epoch, waited = -1.0, None, 0, 0
    t0 = time.time()
    for epoch in range(1, a.epochs + 1):
        order = fit_t[torch.randperm(len(fit_t), device=device, generator=gen)]
        total = 0.0
        for i in range(0, len(order), a.batch):
            b = order[i:i + a.batch]
            loss = F.binary_cross_entropy_with_logits(model(data[0][b], data[1][b], data[2][b]), data[3][b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        auc = roc_auc_score(choose_y, predict(model, data, torch.tensor(choose_idx, device=device)))
        mark = ""
        if auc > best_auc:
            best_auc, best_epoch, waited, mark = auc, epoch, 0, " *"
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
        print(f"  seed {seed} epoch {epoch:2d} | fit loss {total / len(order):.4f} | "
              f"2023 AUC {auc:.4f}{mark} | {time.time() - t0:.0f}s")
        if waited >= a.patience:
            break
    model.load_state_dict(best_state)
    print(f"  seed {seed}: best epoch {best_epoch}, 2023 AUC {best_auc:.4f}")
    return model, best_state


def choose_cutoff(p_choose, choose):
    print(f"\n[transformer] choosing the cut-off on 2023 (AUC {roc_auc_score(choose['label'], p_choose):.3f}, "
          f"seeds averaged; 2023 also picked the epoch, so this is a little flattering):")
    best = None
    for q in TOP_FRACTIONS:
        cut = np.quantile(p_choose, 1 - q)
        g = choose[p_choose >= cut]
        s = summary(g, f"top {q:.0%} (p >= {cut:.3f})", "2023")
        print(fmt(s))
        if len(g) >= MIN_TRADES and (best is None or s["avg_R"] > best[1]):
            best = (cut, s["avg_R"], q)
    print(f"  -> cut-off p >= {best[0]:.3f} (top {best[2]:.0%} of 2023)")
    return best[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="7coins")
    p.add_argument("--inputs", default="full", choices=["full", "cat"])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=3, help="stop after this many epochs without a better 2023 AUC")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--tag", default="", help="added to the output names, e.g. 4M (keeps earlier runs)")
    a = p.parse_args()
    suffix = f"_{a.tag}" if a.tag else ""

    # ROCm builds of PyTorch expose the AMD GPU through the usual torch.cuda API.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch {torch.__version__} | device: {device}", end="")
    print(f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else " (no GPU found!)")

    ds, seq, seq_names = load(a.dataset)
    fit_m = ((ds["time"] < FIT_END) & (ds["end_time"] < FIT_END)).to_numpy()
    choose_m = ((ds["time"] >= FIT_END) & (ds["time"] < CHOOSE_END)).to_numpy()
    val_m = ((ds["time"] >= CHOOSE_END) & (ds["time"] < VAL_END)).to_numpy()
    fit_idx, choose_idx, val_idx = (np.flatnonzero(m) for m in (fit_m, choose_m, val_m))
    choose, val = ds.iloc[choose_idx], ds.iloc[val_idx]
    coins = sorted(ds["coin"].unique())
    print(f"dataset {a.dataset}, inputs {a.inputs}: fit 2017-2022 {len(fit_idx)} | choose 2023 {len(choose_idx)} "
          f"| check 2024 {len(val_idx)}")

    sc = make_scaling(ds, seq, seq_names, fit_idx)
    data = to_tensors(ds, seq, sc, a.inputs, device)
    cat_sizes = [len(sc["cats"][c]) + 1 for c in CATEGORICAL]

    states, p_choose, p_val = [], [], []
    for seed in range(a.seeds):
        model, state = train_one(seed, a, data, cat_sizes, fit_idx, choose_idx, choose["label"].to_numpy(), device)
        states.append(state)
        p_choose.append(predict(model, data, torch.tensor(choose_idx, device=device)))
        p_val.append(predict(model, data, torch.tensor(val_idx, device=device)))
    p_choose, p_val = np.mean(p_choose, axis=0), pd.Series(np.mean(p_val, axis=0), index=val.index)

    cut = choose_cutoff(p_choose, choose)
    name = f"transformer ({a.inputs}{', ' + a.tag if a.tag else ''})"

    # --- 2024, applied once
    groups = {"all coins": lambda d: d}
    if FOCUS in coins and len(coins) > 1:
        groups["ETH only"] = lambda d: d[d["coin"] == FOCUS]
    rand = random_2024(coins)
    base_path = RESULTS_DIR / f"baseline_{a.dataset}_2024.csv"
    base = pd.read_csv(base_path) if base_path.exists() else None
    results = []
    for gname, sel in groups.items():
        v = sel(val)
        results.append(summary(sel(rand), "random entries (4h + daily)", gname))
        results.append(summary(v, "every trade, no model", gname))
        results.append(summary(v[plain_rule(v)], "plain rule: 4h Kumo twist confirmed", gname))
        r = summary(v[p_val[v.index] >= cut], f"{name}: p >= {cut:.3f}", gname)
        r["auc_2024"], r["cutoff"] = roc_auc_score(v["label"], p_val[v.index]), cut
        results.append(r)

    for gname in groups:
        print(f"\n=== 2024 (validation), {gname}: average result per trade after fees, 95% range ===")
        for r in results:
            if r["group"] == gname:
                print(fmt(r) + (f"  AUC {r['auc_2024']:.3f}" if "auc_2024" in r else ""))
        if base is not None:
            for _, r in base[(base["group"] == gname) & base["what"].str.startswith(("logistic", "boosting"))].iterrows():
                print(f"  {r['what']:36s} {int(r['trades']):6d} trades (baseline run)    | win {r['win_rate']:6.1%} | "
                      f"avg {r['avg_R']:+.3f}R  [{r['R_low']:+.2f}, {r['R_high']:+.2f}]  AUC {r['auc_2024']:.3f}")

    print("\n=== 2024: transformer's top-ranked trades (no cut-off) ===")
    for gname, sel in groups.items():
        v = sel(val)
        order = v.index[np.argsort(-p_val[v.index].to_numpy())]
        for q in (0.10, 0.20, 0.30, 0.50):
            print(fmt(summary(v.loc[order[: int(len(v) * q)]], f"{gname}: top {q:.0%}", gname)))

    taken = val[p_val >= cut]
    print("\n=== 2024, all coins: what the transformer took ===")
    t = taken.groupby(["source", "tf", "direction"]).agg(trades=("label", "size"), win_rate=("label", "mean"),
                                                        avg_R=("net_R", "mean"))
    print("    " + t.round(3).to_string().replace("\n", "\n    "))
    t = taken.groupby("coin").agg(trades=("label", "size"), win_rate=("label", "mean"), avg_R=("net_R", "mean"))
    print("    " + t.round(3).to_string().replace("\n", "\n    "))

    RESULTS_DIR.mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    out = RESULTS_DIR / f"transformer_{a.dataset}_{a.inputs}{suffix}_2024.csv"
    pd.DataFrame(results).to_csv(out, index=False)
    ckpt = ROOT / "models" / f"transformer_{a.dataset}_{a.inputs}{suffix}.pt"
    torch.save({"states": states, "scaling": sc, "seq_features": seq_names, "settings": vars(a),
                "cat_sizes": cat_sizes, "cutoff": cut}, ckpt)
    print(f"\nSaved {out.relative_to(ROOT)} and {ckpt.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
