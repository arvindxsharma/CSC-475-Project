"""Train the Transformer with extra seeds and evaluate every seed on the same 62 test pieces.

Seed 0 is the existing models/transformer.pt. Writes results/real/transformer_seeds.csv and a summary
(mean +- std over seeds) used for the error bars in the final report.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from composer.midi_data import read_midi_notes, tokenize
from composer.transformer import ComposerTransformer

SEEDS = [0, 1, 2, 3, 4]
MAXTOK = 1500
dev = "mps" if torch.backends.mps.is_available() else "cpu"
data = ROOT / "data" / "pianocore"
test = pd.read_csv(data / "manifest.csv").query("split == 'test'")
ng = pd.read_csv(ROOT / "results/real/heldout_per_piece.csv")
pieces = []
for r in test.itertuples():
    toks, _ = tokenize(read_midi_notes(data / "midi" / r.path))
    toks = toks[:MAXTOK]
    if len(toks) >= 50:
        pieces.append((r.composer, toks))

rows = []
for seed in SEEDS:
    path = ROOT / "models" / ("transformer.pt" if seed == 0 else f"transformer_seed{seed}.pt")
    if not path.exists():
        print("training seed", seed, flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts/train_transformer.py"), "--seed", str(seed),
                        "--out", str(path)], check=True)
    m = ComposerTransformer.load(path, dev)
    ppl, ok = [], []
    for comp, toks in pieces:
        nll = {c: m.piece_nll(toks, c, device=dev)[0] / len(toks) for c in m.composers}
        ppl.append(float(np.exp(nll[comp])))
        ok.append(min(nll, key=nll.get) == comp)
    better = int((np.array(ppl) < ng.ppl_own_order1.values).sum())
    rows.append({"seed": seed, "median_ppl": float(np.median(ppl)), "recognition": float(np.mean(ok)),
                 "better_than_ngram_pieces": better})
    print(rows[-1], flush=True)
df = pd.DataFrame(rows)
df.to_csv(ROOT / "results/real/transformer_seeds.csv", index=False)
summ = {"n_seeds": len(df), "median_ppl_mean": df.median_ppl.mean(), "median_ppl_std": df.median_ppl.std(ddof=1),
        "recognition_mean": df.recognition.mean(), "recognition_std": df.recognition.std(ddof=1),
        "ngram_order1_median_ppl": float(ng.ppl_own_order1.median()),
        "better_pieces_min": int(df.better_than_ngram_pieces.min()), "n_test_pieces": len(pieces)}
(ROOT / "results/real/transformer_seeds_summary.json").write_text(json.dumps(summ, indent=2, default=float))
print(json.dumps(summ, indent=2, default=float))
