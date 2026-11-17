"""Held-out evaluation of the composer n-gram models on real PianoCoRe pieces (split by piece).

For every test piece: per-token perplexity under each composer's model. Reports
 - perplexity of the piece under its own composer's model, for context orders 0..3
 - composer recognition accuracy (argmin NLL across composers) as a sanity check of "style".
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from composer.midi_data import read_midi_notes, tokenize
from composer.model import ComposerModel

MAXTOK = 1500
data = ROOT / "data" / "pianocore"
man = pd.read_csv(data / "manifest.csv")
test = man[man.split == "test"]
model = ComposerModel.load(ROOT / "models" / "pianocore_model.pkl")
comps = model.composers
rows = []
for r in test.itertuples():
    toks, _ = tokenize(read_midi_notes(data / "midi" / r.path))
    toks = toks[:MAXTOK]
    if len(toks) < 50:
        continue
    row = {"composer": r.composer, "n_tokens": len(toks)}
    for c in comps:
        row[f"nll_{c}"] = model.nll(c, toks) / len(toks)
    for k in range(4):
        row[f"ppl_own_order{k}"] = float(np.exp(model.nll(r.composer, toks, max_order=k) / len(toks)))
    rows.append(row)
df = pd.DataFrame(rows)
df["pred"] = df[[f"nll_{c}" for c in comps]].values.argmin(1)
df["pred"] = [comps[i] for i in df["pred"]]
summary = {
    "n_test_pieces": int(len(df)),
    "per_composer_test_pieces": df.composer.value_counts().to_dict(),
    "perplexity_by_order": {f"order{k}": float(df[f"ppl_own_order{k}"].median()) for k in range(4)},
    "composer_recognition_accuracy": float((df.pred == df.composer).mean()),
    "chance": 1 / len(comps),
    "confusion": pd.crosstab(df.composer, df.pred).to_dict(),
}
out = ROOT / "results" / "real"
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "heldout_per_piece.csv", index=False)
(out / "heldout_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
