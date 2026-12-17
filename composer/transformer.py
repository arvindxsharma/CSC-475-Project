"""Composer-conditioned decoder-only Transformer over the same (pitch step, gap, duration, velocity) tokens.

Each token is embedded as the sum of four field embeddings; a composer embedding is added at every position.
The model predicts the four fields of the next token with four softmax heads, so it defines a (factorised)
distribution over the same 213,248-value token space the n-gram model uses, and perplexities are comparable.
"""
from __future__ import annotations

import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from .midi_data import MAX_DUR, MAX_IOI, MAX_LEAP, Note
from .model import HIGH, LOW

SIZES = (2 * MAX_LEAP + 1, MAX_IOI + 1, MAX_DUR, 8)   # 49, 17, 32, 8


def encode(tokens):
    """list of (dp, ioi, dur, vel) -> LongTensor [n, 4] of field indices."""
    return torch.tensor([[dp + MAX_LEAP, ioi, dur - 1, vb] for dp, ioi, dur, vb in tokens], dtype=torch.long)


class ComposerTransformer(nn.Module):
    def __init__(self, composers, d=256, layers=4, heads=4, ctx=256, dropout=0.1):
        super().__init__()
        self.composers, self.ctx = list(composers), ctx
        self.field_emb = nn.ModuleList(nn.Embedding(n, d) for n in SIZES)
        self.bos = nn.Parameter(torch.zeros(d))
        self.comp_emb = nn.Embedding(len(self.composers), d)
        self.pos_emb = nn.Embedding(ctx, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.heads = nn.ModuleList(nn.Linear(d, n) for n in SIZES)
        self.cfg = dict(composers=self.composers, d=d, layers=layers, heads=heads, ctx=ctx, dropout=dropout)

    def forward(self, prev, comp):
        """prev: [B, T, 4] previous tokens (position t holds token t-1; position 0 is ignored -> BOS); comp: [B]."""
        x = sum(e(prev[..., i]) for i, e in enumerate(self.field_emb))
        x = torch.cat([self.bos.expand(x.size(0), 1, -1), x[:, 1:]], dim=1)
        T = x.size(1)
        x = x + self.comp_emb(comp)[:, None] + self.pos_emb(torch.arange(T, device=x.device))
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        h = self.norm(self.blocks(x, mask=mask))
        return [head(h) for head in self.heads]

    def loss(self, window, comp):
        """window: [B, T, 4] consecutive tokens. Returns mean nats per token (sum over the 4 fields)."""
        prev = torch.cat([window[:, :1], window[:, :-1]], dim=1)
        logits = self.forward(prev, comp)
        return sum(F.cross_entropy(l.reshape(-1, l.size(-1)), window[..., i].reshape(-1)) for i, l in enumerate(logits))

    @torch.no_grad()
    def piece_nll(self, tokens, composer, stride=128, device="cpu", window=None):
        """Total nats and token count for a token list, scoring each token once with up to ctx-1 tokens of context."""
        self.eval()
        t = encode(tokens).to(device)
        n, W = len(t), min(window or self.ctx, self.ctx)
        ci = torch.tensor([self.composers.index(composer)], device=device)
        total, counted, start = 0.0, 0, 0
        while counted < n:
            end = min(n, start + W)
            win = t[start:end][None]
            prev = torch.cat([win[:, :1], win[:, :-1]], dim=1)
            logits = self.forward(prev, ci)
            skip = 0 if start == 0 else max(0, counted - start)     # tokens already scored by an earlier window
            for i, l in enumerate(logits):
                lp = F.log_softmax(l[0], -1).gather(1, win[0, :, i:i + 1])[:, 0]
                total -= lp[skip:].sum().item()
            counted = end
            if end == n:
                break
            start += stride
        return total, n

    @torch.no_grad()
    def generate(self, composer, seconds=30, creativity=0.5, tempo_bpm=100, seed=None, device="cpu", prompt=None):
        """Generate a piece; with `prompt` (>= 2 notes) continue it for `seconds` of new music."""
        self.eval()
        g = torch.Generator(device="cpu")
        if seed is not None:
            g.manual_seed(seed)
        rng = random.Random(seed)
        temp = 0.4 + 1.4 * creativity
        ci = torch.tensor([self.composers.index(composer)], device=device)
        limit = seconds * tempo_bpm / 60 * 4
        hist = torch.zeros(1, 1, 4, dtype=torch.long, device=device)      # placeholder for BOS position
        pitch, onset, notes = 60, 0, []
        if prompt:
            if len(prompt) < 2:
                raise ValueError("The prompt needs at least two notes.")
            from .midi_data import tokenize
            ordered = sorted(prompt, key=lambda n: (n.onset, n.pitch))
            ptoks, _ = tokenize(ordered)
            notes = list(ordered)
            pitch, onset = ordered[-1].pitch, ordered[-1].onset
            limit += onset
            hist = torch.cat([hist, encode(ptoks)[None].to(device)], dim=1)
        while onset < limit:
            ctx = hist[:, -self.ctx:]
            logits = self.forward(ctx, ci)
            tok = [torch.multinomial(F.softmax(l[0, -1] / temp, -1).cpu(), 1, generator=g).item() for l in logits]
            dp, ioi, dur, vb = tok[0] - MAX_LEAP, tok[1], tok[2] + 1, tok[3]
            if len(notes) > 0:
                pitch += dp
                onset += ioi
            while pitch > HIGH:
                pitch -= 12
            while pitch < LOW:
                pitch += 12
            notes.append(Note(onset, dur, pitch, min(127, vb * 16 + 8)))
            hist = torch.cat([hist, torch.tensor([[tok]], device=device)], dim=1)
        last = notes[-1]
        notes[-1] = Note(last.onset, max(last.dur, 8), last.pitch, last.vel)
        return notes

    def save(self, path):
        torch.save({"cfg": self.cfg, "state": self.state_dict()}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        ck = torch.load(path, map_location=device)
        m = cls(**ck["cfg"])
        m.load_state_dict(ck["state"])
        return m.to(device).eval()
