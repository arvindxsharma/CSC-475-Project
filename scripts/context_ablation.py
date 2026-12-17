"""Inference-time context-length ablation of the Transformer (seeds 0-2, 62 test pieces).

The models are trained with 256-token windows. Here each test piece is scored with a smaller window W
(stride W/2, so every token after the first window has at least W/2 tokens of context). Output:
results/real/context_ablation.csv (median perplexity per seed and window).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from composer.midi_data import read_midi_notes, tokenize
from composer.transformer import ComposerTransformer

dev = "mps" if torch.backends.mps.is_available() else "cpu"
data = ROOT / "data" / "pianocore"
test = pd.read_csv(data / "manifest.csv").query("split == 'test'")
pieces = []
for r in test.itertuples():
    toks, _ = tokenize(read_midi_notes(data / "midi" / r.path))
    toks = toks[:1500]
    if len(toks) >= 50:
        pieces.append((r.composer, toks))
rows = []
for seed in range(3):
    path = ROOT / "models" / ("transformer.pt" if seed == 0 else f"transformer_seed{seed}.pt")
    m = ComposerTransformer.load(path, dev)
    for W in (16, 32, 64, 128, 256):
        ppl = [float(np.exp(m.piece_nll(t, c, stride=max(1, W // 2), device=dev, window=W)[0] / len(t))) for c, t in pieces]
        rows.append({"seed": seed, "window": W, "median_ppl": float(np.median(ppl))})
        print(rows[-1], flush=True)
df = pd.DataFrame(rows)
df.to_csv(ROOT / "results/real/context_ablation.csv", index=False)
print(df.groupby("window").median_ppl.agg(["mean", "std"]).round(1))
