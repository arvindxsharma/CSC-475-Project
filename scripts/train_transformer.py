"""Train the composer-conditioned Transformer on the PianoCoRe training split (same data as the n-gram)."""
import argparse
import random
import sys
import time
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from composer.midi_data import read_midi_notes, tokenize
from composer.transformer import ComposerTransformer, encode

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=str(ROOT / "models" / "transformer.pt"))
a = ap.parse_args()
torch.manual_seed(a.seed); random.seed(a.seed)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
data = ROOT / "data" / "pianocore"
man = pd.read_csv(data / "manifest.csv")
train = man[man.split == "train"]
comps = sorted(train.composer.unique())
pieces = []
for r in train.itertuples():
    toks, _ = tokenize(read_midi_notes(data / "midi" / r.path))
    if len(toks) >= 64:
        pieces.append((encode(toks), comps.index(r.composer)))
print("train pieces", len(pieces), "tokens", sum(len(p) for p, _ in pieces), "device", dev, flush=True)
model = ComposerTransformer(comps).to(dev)
print("params", sum(p.numel() for p in model.parameters()), flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.1)
W = model.ctx
t0 = time.time()
for step in range(1, a.steps + 1):
    model.train()
    wins, cs = [], []
    for _ in range(a.batch):
        p, c = random.choice(pieces)
        s = random.randint(0, max(0, len(p) - W))
        w = p[s:s + W]
        if len(w) < W:
            w = torch.cat([w, w[-1:].repeat(W - len(w), 1)])
        wins.append(w); cs.append(c)
    loss = model.loss(torch.stack(wins).to(dev), torch.tensor(cs, device=dev))
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
    if step % 50 == 0 or step == 1:
        print(f"step {step} loss {loss.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
model.cpu().save(a.out)
print("saved", a.out)
