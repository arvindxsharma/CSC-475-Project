"""Objective style statistics of Transformer-generated pieces (same measures as scripts/creativity_study.py)."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from composer.midi_data import tokenize
from composer.transformer import ComposerTransformer

dev = "mps" if torch.backends.mps.is_available() else "cpu"
m = ComposerTransformer.load(ROOT / "models" / "transformer.pt", dev)
N, C = 10, 0.5
rows = []
for comp in m.composers:
    for i in range(N):
        notes = m.generate(comp, 30, C, 100, seed=1000 * i + 5, device=dev)
        toks, _ = tokenize(notes)
        tri = list(zip(toks, toks[1:], toks[2:]))
        rows.append((len(notes) / 30, np.mean([abs(t[0]) for t in toks]), len(set(tri)) / len(tri)))
a = np.array(rows).mean(0)
print(f"Transformer c={C}: N={len(rows)} notes/s={a[0]:.2f} |dp|={a[1]:.2f} distinct3={a[2]:.3f}")
