"""Step 5b: a small transformer that scores one trade (probability that the target is hit first).

Input for one trade:
  seq   (64, 11)  the last 64 candles before the signal (already mirrored for sells)
  num   (N,)      the tabular numbers (scaled) + "was empty" flags; N = 0 for the "cat" variant
  cat   (6,)      coin, source, signal, timeframe, direction, entry type, as integer ids

How it works:
  1. each candle -> a vector of `width` numbers (one linear layer)
  2. the trade's own details -> one extra "trade token", put in front of the candles
  3. learned position embeddings are added (position 0 = trade token, 1..64 = candles, oldest first)
  4. transformer blocks, NO causal mask: all 64 candles are already in the past, so every
     position may look at every other one
  5. the trade token's final vector -> one number (a logit; sigmoid gives the win probability)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    """Multi-head self-attention. causal=False: every position sees every position.
    causal=True: each position sees only itself and earlier positions (used by ForwardGPT)."""

    def __init__(self, n_embd, n_head, dropout, causal=False):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.causal = causal
        self.qkv = nn.Linear(n_embd, 3 * n_embd)   # query, key, value in one matmul
        self.proj = nn.Linear(n_embd, n_embd)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, heads, T, head_dim)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
        if self.causal:
            future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
            att = att.masked_fill(future, float("-inf"))
        att = self.drop(F.softmax(att, dim=-1))
        y = att @ v                                            # (B, heads, T, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, C)       # re-join heads
        return self.drop(self.proj(y))


class Block(nn.Module):
    """Transformer block: attention + feed-forward, each with a residual connection."""

    def __init__(self, n_embd, n_head, dropout, causal=False):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = SelfAttention(n_embd, n_head, dropout, causal)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TradeTransformer(nn.Module):
    def __init__(self, n_seq_features, n_numeric, cat_sizes, seq_len=64,
                 width=64, n_head=4, n_layer=4, dropout=0.2, cat_dim=8):
        super().__init__()
        self.candle_in = nn.Linear(n_seq_features, width)                  # candle -> vector
        self.cat_emb = nn.ModuleList(nn.Embedding(n, cat_dim) for n in cat_sizes)  # one table per category
        self.trade_in = nn.Sequential(                                     # trade details -> trade token
            nn.Linear(cat_dim * len(cat_sizes) + n_numeric, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.pos_emb = nn.Embedding(seq_len + 1, width)                    # +1 for the trade token
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.Sequential(*[Block(width, n_head, dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(width)
        self.head = nn.Linear(width, 1)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, seq, num, cat):
        B, T, _ = seq.shape
        trade = torch.cat([emb(cat[:, i]) for i, emb in enumerate(self.cat_emb)] + [num], dim=1)
        tok = self.trade_in(trade).unsqueeze(1)                            # (B, 1, width)
        x = torch.cat([tok, self.candle_in(seq)], dim=1)                   # (B, 1 + T, width)
        x = self.drop(x + self.pos_emb(torch.arange(T + 1, device=seq.device)))
        x = self.ln_f(self.blocks(x))
        return self.head(x[:, 0]).squeeze(-1)                              # logit per trade


class ForwardGPT(nn.Module):
    """Step 5c (the user's design): reads candles left to right and, at EVERY candle, outputs
    `n_out` numbers about the future. Causal mask: position t only sees candles 0..t.

    Used twice, with separate weights:
      guesser  inputs: candle numbers            outputs: how far up / down price goes in the next
                                                          8 / 16 / 32 / 64 candles (log(1 + ATRs))
      gate     inputs: candle numbers + the      outputs: one logit per horizon: "is this candle's
               guesser's 8 outputs                        trade worth taking?"
    """

    def __init__(self, n_in, n_out, n_coins, block_size=256, width=64, n_head=4, n_layer=4, dropout=0.2):
        super().__init__()
        self.block_size = block_size
        self.candle_in = nn.Linear(n_in, width)
        self.coin_emb = nn.Embedding(n_coins, width)        # added to every candle of that coin
        self.pos_emb = nn.Embedding(block_size, width)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.Sequential(*[Block(width, n_head, dropout, causal=True) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(width)
        self.head = nn.Linear(width, n_out)
        self.apply(TradeTransformer._init_weights)

    def forward(self, x, coin):
        B, T, _ = x.shape
        h = self.candle_in(x) + self.coin_emb(coin).unsqueeze(1) + self.pos_emb(torch.arange(T, device=x.device))
        return self.head(self.ln_f(self.blocks(self.drop(h))))   # (B, T, n_out)
