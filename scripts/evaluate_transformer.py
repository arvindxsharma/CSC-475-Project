"""Held-out comparison of the Transformer and the n-gram baseline on the same 62 PianoCoRe test pieces."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from composer.midi_data import read_midi_notes, tokenize, write_midi
from composer.transformer import ComposerTransformer

MAXTOK = 1500            # same truncation as scripts/evaluate_composer.py
dev = "mps" if torch.backends.mps.is_available() else "cpu"
data = ROOT / "data" / "pianocore"
test = pd.read_csv(data / "manifest.csv").query("split == 'test'")
model = ComposerTransformer.load(ROOT / "models" / "transformer.pt", dev)
comps = model.composers
ng = pd.read_csv(ROOT / "results/real/heldout_per_piece.csv")      # n-gram results, same pieces/order

rows = []
for r in test.itertuples():
    toks, _ = tokenize(read_midi_notes(data / "midi" / r.path))
    toks = toks[:MAXTOK]
    if len(toks) < 50:
        continue
    nll = {c: model.piece_nll(toks, c, device=dev)[0] / len(toks) for c in comps}
    rows.append({"composer": r.composer, "n_tokens": len(toks), "ppl_own": float(np.exp(nll[r.composer])),
                 "pred": min(nll, key=nll.get)})
df = pd.DataFrame(rows)
assert len(df) == len(ng) and (df.composer.values == ng.composer.values).all()
df["ngram_ppl_order1"] = ng["ppl_own_order1"].values
df["ngram_pred"] = ng["pred"].values
summary = {
    "n_test_pieces": int(len(df)),
    "transformer_median_ppl": float(df.ppl_own.median()),
    "ngram_order1_median_ppl": float(df.ngram_ppl_order1.median()),
    "transformer_recognition": float((df.pred == df.composer).mean()),
    "ngram_recognition": float((df.ngram_pred == df.composer).mean()),
    "per_composer_ppl": df.groupby("composer")[["ppl_own", "ngram_ppl_order1"]].median().round(1).to_dict("index"),
    "per_composer_correct": (df.pred == df.composer).groupby(df.composer).sum().astype(int).to_dict(),
    "transformer_better_pieces": int((df.ppl_own < df.ngram_ppl_order1).sum()),
}
# generation speed and example outputs
out = ROOT / "results/real/generated"
out.mkdir(parents=True, exist_ok=True)
times = {}
for c in comps:
    t0 = time.perf_counter()
    notes = model.generate(c, 30, 0.5, 100, seed=1, device=dev)
    times[c] = round(time.perf_counter() - t0, 2)
    write_midi(notes, out / f"transformer_{c.lower()}_c05.mid", 100)
summary["generation_seconds_30s_piece"] = times
(ROOT / "results/real/transformer_summary.json").write_text(json.dumps(summary, indent=2))
df.to_csv(ROOT / "results/real/transformer_per_piece.csv", index=False)
print(json.dumps(summary, indent=2))
