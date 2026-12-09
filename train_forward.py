"""Step 5c (the user's design): a model that watches the past candles and guesses the future,
trades at every candle, then learns where to trade.

1. Guesser (ForwardGPT, causal): at EVERY 4h candle t it guesses how far price goes
     up    = (highest high of the next h candles - close_t) / ATR_t
     down  = (close_t - lowest low of the next h candles) / ATR_t
   for h = 8, 16, 32, 64 candles. It is trained on the median (L1 loss on log(1 + ATRs)),
   because the exact extreme is touched only once and is too optimistic as a target.
2. The trade at every candle, for each horizon h:
     direction  buy if guessed up >= guessed down, else sell
     target     the guessed extreme on that side (at least 1 ATR)
     stop       half the target distance on the other side (so at least 0.5 ATR): 2:1, like the rest
     time limit h candles; if neither is hit, the trade is closed at the last 1h close
     fees 0.1% per side; exits checked on 1h candles; stop and target in the same hour = loss
3. Gate (a second ForwardGPT, causal): reads the candles + the guesser's 8 guesses and gives,
   for each horizon, the probability that this candle's trade makes money after fees.
   It learns from "out-of-fold" guesses: 2017-2022 is cut into 3 blocks (2017-18, 2019-20,
   2021-22); each block is guessed by a model trained on the other two, so the gate sees
   guesses as good as they will really be. Then the guesser is refit on all of 2017-2022.
4. 2023 chooses the horizon and the cut-off (gate's top 10..50% of 2023 trades), and picks the
   best training step of every model (early stopping). 2024 is checked once. 2025+ is not loaded.

No look-ahead: position t only sees candles <= t (causal mask). A training target is used only
if its whole future window lies inside the same time block, so no target reaches into a
held-out block or into 2023.

Outputs:
  results/forward_7coins[_<tag>]_2024.csv
  models/forward_7coins[_<tag>].pt   (final guesser, gate, scaling, settings, chosen horizon / cut-off)

The gate learns slowly on purpose (--gate-lr, 10x below the guesser) with more patience, so its
2023 early stopping doesn't end its training after a few steps.

Usage:
    python train_forward.py
    python train_forward.py --max-steps 30 --eval-every 10   # quick check that everything runs
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from dataset import SYMBOLS, build_frame, sequence_views
from model import ForwardGPT
from pattern import FEE, MIN_STOP_ATR, RR, load_1h
from train_baseline import (CHOOSE_END, FIT_END, FOCUS, MIN_TRADES, RESULTS_DIR, ROOT, TOP_FRACTIONS, VAL_END,
                            fmt, random_2024, summary)

HORIZONS = [8, 16, 32, 64]                 # in 4h candles: 32 h, 64 h, ~5 days, ~11 days
TF_HOURS = 4
ATR_COLS = [4, 5, 6, 7, 9]                 # candle numbers in price units -> divided by the candle's ATR
FOLD_EDGES = (pd.Timestamp("2019-01-01", tz="UTC"), pd.Timestamp("2021-01-01", tz="UTC"))
FIT_REGIONS = (0, 1, 2)                    # 2017-18, 2019-20, 2021-22
REG_2023, REG_2024, REG_2025, REG_2026 = 3, 4, 5, 6   # 2025 / 2026 only exist when evaluate.py loads them
CLIP = 5.0


# ---------------------------------------------------------------- data

def build_coin(symbol, end="2025-01-01"):
    h1 = load_1h(end, symbol)
    f = build_frame(h1, "4h")
    buy, _, missing = sequence_views(f)              # not mirrored: the model decides the direction
    atr = f["atr"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = buy.copy()
        v[:, ATR_COLS] /= atr[:, None]
        m = missing | ~np.isfinite(v).all(axis=1) | ~(atr > 0)
    v[m] = 0.0
    X = np.concatenate([v, m[:, None]], axis=1).astype(np.float32)

    t = f.index
    region = np.select([t < FOLD_EDGES[0], t < FOLD_EDGES[1], t < FIT_END, t < CHOOSE_END, t < VAL_END,
                        t < pd.Timestamp("2026-01-01", tz="UTC"), t < pd.Timestamp("2027-01-01", tz="UTC")],
                       [0, 1, 2, REG_2023, REG_2024, REG_2025, REG_2026], -1)
    c, hi, lo = (f[k].to_numpy(float) for k in ("close", "high", "low"))
    bad = f["bad"].to_numpy(bool) | np.isnan(c)
    N, H = len(f), len(HORIZONS)
    Y = np.zeros((N, 2 * H), np.float32)             # [up8, up16, up32, up64, down8, ..., down64]
    valid = np.zeros((N, H), bool)                   # target exists (no missing / bad future candle)
    same = np.zeros((N, H), bool)                    # target window ends in the same time block
    for j, hz in enumerate(HORIZONS):
        fut_hi = pd.Series(hi).rolling(hz).max().shift(-hz).to_numpy()
        fut_lo = pd.Series(lo).rolling(hz).min().shift(-hz).to_numpy()
        fut_bad = pd.Series(bad.astype(float)).rolling(hz).max().shift(-hz).to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            up, dn = (fut_hi - c) / atr, (c - fut_lo) / atr
        valid[:, j] = ~m & (fut_bad == 0) & np.isfinite(up) & np.isfinite(dn)
        Y[:, j] = np.log1p(np.clip(np.nan_to_num(up), 0, None))
        Y[:, H + j] = np.log1p(np.clip(np.nan_to_num(dn), 0, None))
        reg_end = np.full(N, -2)
        reg_end[:N - hz] = region[hz:]
        same[:, j] = (reg_end == region) & (region >= 0)

    return {"symbol": symbol, "X": X, "Y": Y, "valid": valid, "same": same, "region": region,
            "tradable": ~m & (region >= 0), "times": t, "c": c, "atr": atr,
            "next_h1": f["next_h1"].to_numpy(),
            "O": h1["open"].to_numpy(float), "H": h1["high"].to_numpy(float),
            "L": h1["low"].to_numpy(float), "C": h1["close"].to_numpy(float), "h1_times": h1.index}


def window_starts(allowed, block):
    """Window starts s where all of allowed[s:s+block] is True."""
    cs = np.concatenate([[0], np.cumsum(allowed)])
    s = np.arange(max(0, len(allowed) - block + 1))
    return s[cs[s + block] - cs[s] == block]


# ---------------------------------------------------------------- trades

def simulate(cd, t, d, dist_atr, hz):
    """One trade per candle t: entry at its close, target = dist_atr ATRs (at least 1 ATR),
    stop at half that distance, closed after hz candles if neither is hit."""
    entry, atr = cd["c"][t], cd["atr"][t]
    tgt = np.maximum(dist_atr, RR * MIN_STOP_ATR) * atr
    stop_d = tgt / RR
    target, stop = entry + d * tgt, entry - d * stop_d
    s, L = cd["next_h1"][t], TF_HOURS * hz
    keep = s + L <= len(cd["O"])                     # the data must cover the whole trade
    t, d, dist_atr, entry, stop_d, target, stop, s = (a[keep] for a in (t, d, dist_atr, entry, stop_d, target, stop, s))
    idx = s[:, None] + np.arange(L)
    O, Hh, Lo, C = (cd[k][idx] for k in ("O", "H", "L", "C"))
    buy = (d > 0)[:, None]
    with np.errstate(invalid="ignore"):              # missing hours compare as False: skipped
        hit_s = np.where(buy, Lo <= stop[:, None], Hh >= stop[:, None])
        hit_t = np.where(buy, Hh >= target[:, None], Lo <= target[:, None])
    big = L + 1
    i_s = np.where(hit_s.any(1), hit_s.argmax(1), big)
    i_t = np.where(hit_t.any(1), hit_t.argmax(1), big)
    loss = (i_s < big) & (i_s <= i_t)                # stop first, or both in the same hour
    win = (i_t < big) & (i_t < i_s)
    has_close = ~np.isnan(C)
    last = L - 1 - has_close[:, ::-1].argmax(1)      # last 1h candle with a close (time exit)
    r = np.arange(len(t))
    o_at = O[r, np.minimum(i_s, L - 1)]
    exit_price = np.where(loss, np.where(d > 0, np.fmin(stop, o_at), np.fmax(stop, o_at)),
                          np.where(win, target, C[r, last]))
    exit_i = np.where(loss, i_s, np.where(win, i_t, last))
    ok = loss | win | has_close.any(1)
    net = d * (exit_price / entry - 1) - 2 * FEE
    out = pd.DataFrame({
        "coin": cd["symbol"], "t": t, "time": cd["times"][t], "end_time": cd["h1_times"][s + exit_i],
        "region": cd["region"][t], "hz": hz, "direction": np.where(d > 0, "buy", "sell"),
        "target_atr": np.maximum(dist_atr, RR * MIN_STOP_ATR),
        "outcome": np.where(loss, "loss", np.where(win, "win", "time")),
        "label": win.astype(int), "net_ret": net, "net_R": net / (stop_d / entry), "risk_pct": stop_d / entry})
    return out[ok]


def guessed_trades(cd, P, rng=None):
    """Every tradable candle, every horizon, using the guesses P (N, 8) in log(1 + ATRs).
    rng given: same target sizes, but a coin-flip direction (a fair yardstick for the direction guess)."""
    t = np.flatnonzero(cd["tradable"] & ~np.isnan(P).any(axis=1))
    H = len(HORIZONS)
    rows = []
    for j, hz in enumerate(HORIZONS):
        up, dn = np.expm1(P[t, j]), np.expm1(P[t, H + j])
        d = np.where(up >= dn, 1, -1)
        if rng is not None:
            d = rng.choice([1, -1], size=len(t))
        rows.append(simulate(cd, t, d, np.where(d > 0, up, dn), hz))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- model helpers

@torch.no_grad()
def predict_all(model, Xs, block, device):
    """Output at every candle of every coin, each from a window ending at that candle
    (windows of `block` candles, every candle gets at least block/2 candles of history after the start)."""
    model.eval()
    outs = []
    for ci, X in enumerate(Xs):
        N = len(X)
        if N <= block:
            ends = [N]
        else:
            ends = list(range(block, N, block // 2)) + [N]
        out = np.full((N, model.head.out_features), np.nan, np.float32)
        prev = 0
        wins, spans = [], []
        for e in ends:
            s = max(0, e - block)
            wins.append(X[s:e])
            spans.append((s, prev, e))
            prev = e
        for i in range(0, len(wins), 128):
            xb = torch.stack(wins[i:i + 128])
            yb = model(xb, torch.full((len(xb),), ci, device=device)).float().cpu().numpy()
            for k, (s, a, e) in enumerate(spans[i:i + 128]):
                out[a:e] = yb[k, a - s:e - s]
        outs.append(out)
    model.train()
    return outs


def fit_model(tag, model, X, Y, M, coin, starts, eval_fn, loss_fn, a, device, seed,
              lr=None, patience=None, max_steps=None):
    """X, Y, M, coin: all coins concatenated (on the device). starts: global window starts.
    lr / patience / max_steps default to the guesser's settings in `a`."""
    lr, patience, max_steps = lr or a.lr, patience or a.patience, max_steps or a.max_steps
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=a.wd)
    ar = torch.arange(a.block, device=device)
    best, best_state, best_step, waited, t0 = np.inf, None, 0, 0, time.time()
    for step in range(1, max_steps + 1):
        idx = starts[torch.randint(len(starts), (a.batch,), device=device, generator=gen)][:, None] + ar
        loss = loss_fn(model(X[idx], coin[idx[:, 0]]), Y[idx], M[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % a.eval_every == 0:
            score = eval_fn(model)
            mark = ""
            if score < best:
                best, best_step, waited, mark = score, step, 0, " *"
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                waited += 1
            print(f"  [{tag}] step {step:5d} | fit loss {loss.item():.4f} | 2023 loss {score:.4f}{mark} "
                  f"| {time.time() - t0:.0f}s")
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    print(f"  [{tag}] best step {best_step}, 2023 loss {best:.4f}")
    return model


def l1_loss(out, y, m):
    return ((out - y).abs() * m).sum() / m.sum().clamp(min=1)


def bce_loss(out, y, m):
    return (F.binary_cross_entropy_with_logits(out, y, reduction="none") * m).sum() / m.sum().clamp(min=1)


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--block", type=int, default=256, help="candles per training window (context)")
    p.add_argument("--batch", type=int, default=32, help="windows per step")
    p.add_argument("--max-steps", type=int, default=4000)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--patience", type=int, default=6, help="evaluations without a better 2023 loss")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gate-lr", type=float, default=3e-5, help="the gate learns slowly (10x below --lr)")
    p.add_argument("--gate-patience", type=int, default=15)
    p.add_argument("--gate-max-steps", type=int, default=12000)
    p.add_argument("--tag", default="", help="added to the output names, e.g. 4M (keeps earlier runs)")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch {torch.__version__} | device: {device}", end="")
    print(f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else " (no GPU found!)")

    coins = sorted(SYMBOLS)
    cds = [build_coin(s) for s in coins]
    H = len(HORIZONS)
    for cd in cds:
        print(f"  {cd['symbol']}: {len(cd['X'])} 4h candles, fit {np.isin(cd['region'], FIT_REGIONS).sum()}, "
              f"2023 {(cd['region'] == REG_2023).sum()}, 2024 {(cd['region'] == REG_2024).sum()}")

    # scaling from 2017-2022 clean candles only; the "missing" flag (last column) stays 0/1
    fitX = np.concatenate([cd["X"][np.isin(cd["region"], FIT_REGIONS) & cd["tradable"]] for cd in cds])
    mu, sd = fitX.mean(0), fitX.std(0) + 1e-8
    mu[-1], sd[-1] = 0.0, 1.0
    Xs_np = [np.clip((cd["X"] - mu) / sd, -CLIP, CLIP).astype(np.float32) for cd in cds]
    offsets = np.cumsum([0] + [len(x) for x in Xs_np])[:-1]
    T = lambda arr, dt=torch.float32: torch.tensor(np.concatenate(arr), dtype=dt, device=device)
    X_all, Y_all = T(Xs_np), T([cd["Y"] for cd in cds])
    coin_all = T([np.full(len(cd["X"]), i) for i, cd in enumerate(cds)], torch.long)
    Xs = [torch.tensor(x, device=device) for x in Xs_np]

    def new_model(n_in, n_out):
        return ForwardGPT(n_in, n_out, len(coins), block_size=a.block, width=a.width, n_head=a.heads,
                          n_layer=a.layers, dropout=a.dropout).to(device)

    # 2023 guesser loss (lower = better), the early-stopping score
    m23 = [np.tile(cd["valid"] & cd["same"] & (cd["region"] == REG_2023)[:, None], 2) for cd in cds]

    def guess_eval(model):
        P = predict_all(model, Xs, a.block, device)
        err = sum((np.abs(P[i] - cds[i]["Y"]) * m23[i]).sum() for i in range(len(cds)))
        return err / sum(m.sum() for m in m23)

    def train_guesser(train_regions, tag):
        allowed = [np.isin(cd["region"], train_regions) for cd in cds]
        M = T([np.tile(cd["valid"] & cd["same"] & al[:, None], 2).astype(np.float32) for cd, al in zip(cds, allowed)])
        starts = torch.tensor(np.concatenate([o + window_starts(al, a.block) for o, al in zip(offsets, allowed)]),
                              device=device)
        model = new_model(X_all.shape[1], 2 * H)
        print(f"\n[{tag}] trains on regions {train_regions}: {int(M[:, 0].sum())} targets (h=8), "
              f"{len(starts)} window starts, {sum(q.numel() for q in model.parameters()) / 1e6:.3f}M parameters")
        return fit_model(tag, model, X_all, Y_all, M, coin_all, starts, guess_eval, l1_loss, a, device, a.seed)

    # ---- 1. out-of-fold guesses for 2017-2022, then the final guesser on all of 2017-2022
    P = [np.full((len(cd["X"]), 2 * H), np.nan, np.float32) for cd in cds]
    for k in FIT_REGIONS:
        model = train_guesser(tuple(r for r in FIT_REGIONS if r != k), f"guesser, block {k} held out")
        for i, out in enumerate(predict_all(model, Xs, a.block, device)):
            P[i][cds[i]["region"] == k] = out[cds[i]["region"] == k]
    guesser = train_guesser(FIT_REGIONS, "guesser, final")
    for i, out in enumerate(predict_all(guesser, Xs, a.block, device)):
        later = cds[i]["region"] >= REG_2023
        P[i][later] = out[later]

    # ---- calibration on 2023: is the guess a median? does the bigger side come true?
    print("\n=== guesser on 2023 (0.50 = a good median; direction: bigger guessed side was the bigger real side) ===")
    for j, hz in enumerate(HORIZONS):
        rows = [(cd["valid"][:, j] & (cd["region"] == REG_2023)) for cd in cds]
        yu = np.concatenate([cd["Y"][r, j] for cd, r in zip(cds, rows)])
        yd = np.concatenate([cd["Y"][r, H + j] for cd, r in zip(cds, rows)])
        pu = np.concatenate([Pi[r, j] for Pi, r in zip(P, rows)])
        pd_ = np.concatenate([Pi[r, H + j] for Pi, r in zip(P, rows)])
        print(f"  h={hz:2d}: real up >= guess {np.mean(yu >= pu):.3f} | real down >= guess {np.mean(yd >= pd_):.3f} "
              f"| direction right {np.mean((pu >= pd_) == (yu >= yd)):.3f} | typical guess up "
              f"{np.median(np.expm1(pu)):.2f} / down {np.median(np.expm1(pd_)):.2f} ATR")

    # ---- 2. trades at every candle, from the guesses
    trades = pd.concat([guessed_trades(cd, Pi) for cd, Pi in zip(cds, P)], ignore_index=True)
    rng = np.random.default_rng(a.seed)
    flips = pd.concat([guessed_trades(cd, Pi, rng) for cd, Pi in zip(cds, P)], ignore_index=True)

    # ---- 3. the gate: learns which candles' trades make money (net R > 0), from out-of-fold trades
    g_lab = [np.zeros((len(cd["X"]), H), np.float32) for cd in cds]
    g_fit = [np.zeros((len(cd["X"]), H), np.float32) for cd in cds]
    g_23 = [np.zeros((len(cd["X"]), H), bool) for cd in cds]
    for i, cd in enumerate(cds):
        tr = trades[trades["coin"] == cd["symbol"]]
        for j, hz in enumerate(HORIZONS):
            q = tr[tr["hz"] == hz]
            t_ = q["t"].to_numpy()
            g_lab[i][t_, j] = (q["net_R"] > 0).to_numpy(np.float32)
            in_fit = (q["region"].isin(FIT_REGIONS) & (q["end_time"] < FIT_END)).to_numpy()
            g_fit[i][t_[in_fit], j] = 1.0
            g_23[i][t_[q["region"].to_numpy() == REG_2023], j] = True
    p_mu = np.nanmean(np.concatenate([Pi[np.isin(cd["region"], FIT_REGIONS)] for cd, Pi in zip(cds, P)]), 0)
    p_sd = np.nanstd(np.concatenate([Pi[np.isin(cd["region"], FIT_REGIONS)] for cd, Pi in zip(cds, P)]), 0) + 1e-8
    Gs_np = [np.concatenate([x, np.clip(np.nan_to_num((Pi - p_mu) / p_sd), -CLIP, CLIP)], 1).astype(np.float32)
             for x, Pi in zip(Xs_np, P)]
    G_all, Gs = T(Gs_np), [torch.tensor(g, device=device) for g in Gs_np]

    def gate_eval(model):
        out = predict_all(model, Gs, a.block, device)
        lab = np.concatenate([l[m] for l, m in zip(g_lab, g_23)])
        logit = np.concatenate([o[m] for o, m in zip(out, g_23)])
        return float(F.binary_cross_entropy_with_logits(torch.tensor(logit), torch.tensor(lab)))

    allowed = [np.isin(cd["region"], FIT_REGIONS) & ~np.isnan(Pi).any(1) for cd, Pi in zip(cds, P)]
    starts = torch.tensor(np.concatenate([o + window_starts(al, a.block) for o, al in zip(offsets, allowed)]),
                          device=device)
    gate = new_model(G_all.shape[1], H)
    print(f"\n[gate] {int(sum(g.sum() for g in g_fit))} out-of-fold trades to learn from "
          f"({np.mean(np.concatenate([l[f > 0] for l, f in zip(g_lab, g_fit)])):.1%} made money), "
          f"{len(starts)} window starts")
    gate = fit_model("gate", gate, G_all, T(g_lab), T(g_fit), coin_all, starts, gate_eval, bce_loss, a, device,
                     a.seed, lr=a.gate_lr, patience=a.gate_patience, max_steps=a.gate_max_steps)
    probs = [1 / (1 + np.exp(-o)) for o in predict_all(gate, Gs, a.block, device)]
    trades["p"] = [probs[coins.index(c)][t, HORIZONS.index(h)] for c, t, h in
                   zip(trades["coin"], trades["t"], trades["hz"])]

    # ---- 4. choose horizon + cut-off on 2023
    t23 = trades[trades["region"] == REG_2023]
    print("\n=== 2023: every candle (no gate), coin-flip direction, and the gate's top trades ===")
    best = None
    for hz in HORIZONS:
        g = t23[t23["hz"] == hz]
        f23 = flips[(flips["region"] == REG_2023) & (flips["hz"] == hz)]
        print(f"  -- h = {hz} candles (gate AUC on 2023: {roc_auc_score(g['net_R'] > 0, g['p']):.3f})")
        print(fmt(summary(g, f"h={hz} every candle, guessed side", "2023")))
        print(fmt(summary(f23, f"h={hz} every candle, coin-flip side", "2023")))
        for q in TOP_FRACTIONS:
            cut = np.quantile(g["p"], 1 - q)
            s = summary(g[g["p"] >= cut], f"h={hz} gate top {q:.0%} (p >= {cut:.3f})", "2023")
            print(fmt(s))
            if s["trades"] >= MIN_TRADES and (best is None or s["avg_R"] > best[2]):
                best = (hz, cut, s["avg_R"], q)
    hz, cut, _, q = best
    print(f"  -> horizon {hz} candles, cut-off p >= {cut:.3f} (top {q:.0%} of 2023)")

    # ---- 5. 2024, applied once
    t24 = trades[(trades["region"] == REG_2024) & (trades["hz"] == hz)]
    f24 = flips[(flips["region"] == REG_2024) & (flips["hz"] == hz)]
    rand = random_2024(coins)
    rand = rand[rand["tf"] == "4h"]
    groups = {"all coins": lambda d: d, "ETH only": lambda d: d[d["coin"] == FOCUS]}
    others = []
    for f in [RESULTS_DIR / "baseline_7coins_2024.csv"] + sorted(RESULTS_DIR.glob("transformer_7coins_*_2024.csv")):
        if f.exists():
            o = pd.read_csv(f)
            others.append(o[o["what"].str.startswith(("logistic", "boosting", "transformer"))])
    others = pd.concat(others) if others else None

    results = []
    for gname, sel in groups.items():
        g = sel(t24)
        results.append(summary(sel(rand), "random entries (4h, pattern.py)", gname))
        results.append(summary(g, f"forward h={hz}: every candle", gname))
        results.append(summary(sel(f24), f"forward h={hz}: coin-flip side", gname))
        r = summary(g[g["p"] >= cut], f"forward h={hz}: gate p >= {cut:.3f}", gname)
        r["auc_2024"] = roc_auc_score(g["net_R"] > 0, g["p"])
        r["cutoff"], r["horizon"] = cut, hz
        results.append(r)
    for gname in groups:
        print(f"\n=== 2024 (validation), {gname}: average result per trade after fees, 95% range ===")
        for r in results:
            if r["group"] == gname:
                print(fmt(r) + (f"  gate AUC {r['auc_2024']:.3f}" if "auc_2024" in r else ""))
        if others is not None:
            print("  other models (pattern trades, from their own runs):")
            for _, r in others[others["group"] == gname].iterrows():
                print(f"  {r['what']:36s} {int(r['trades']):6d} trades | win {r['win_rate']:6.1%} | "
                      f"avg {r['avg_R']:+.3f}R  [{r['R_low']:+.2f}, {r['R_high']:+.2f}]")

    print("\n=== 2024, for information only (not used to choose): every candle, each horizon ===")
    for h_ in HORIZONS:
        print(fmt(summary(trades[(trades["region"] == REG_2024) & (trades["hz"] == h_)],
                          f"h={h_} every candle, guessed side", "2024")))

    print("\n=== 2024: gate's top-ranked trades (no cut-off) ===")
    for gname, sel in groups.items():
        g = sel(t24).sort_values("p", ascending=False)
        for q_ in (0.10, 0.20, 0.30, 0.50):
            print(fmt(summary(g.head(int(len(g) * q_)), f"{gname}: top {q_:.0%}", gname)))

    taken = t24[t24["p"] >= cut]
    print("\n=== 2024, all coins: what the gate took ===")
    for col in ("direction", "coin", "outcome"):
        t_ = taken.groupby(col).agg(trades=("label", "size"), win_rate=("label", "mean"), avg_R=("net_R", "mean"))
        print("    " + t_.round(3).to_string().replace("\n", "\n    "))

    RESULTS_DIR.mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    suffix = f"_{a.tag}" if a.tag else ""
    out = RESULTS_DIR / f"forward_7coins{suffix}_2024.csv"
    pd.DataFrame(results).to_csv(out, index=False)
    ckpt = ROOT / "models" / f"forward_7coins{suffix}.pt"
    torch.save({"guesser": guesser.state_dict(), "gate": gate.state_dict(), "x_mean": mu, "x_std": sd,
                "p_mean": p_mu, "p_std": p_sd, "coins": coins, "horizons": HORIZONS, "settings": vars(a),
                "horizon": hz, "cutoff": cut}, ckpt)
    print(f"\nSaved {out.relative_to(ROOT)} and {ckpt.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
