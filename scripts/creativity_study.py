"""How the creativity setting changes generated pieces (real PianoCoRe model).

For each creativity c, generate N 30 s pieces per composer and measure:
 - note density (notes/s), mean |pitch step|, distinct-trigram ratio (low = repetitive),
 - composer recognition by likelihood (the same classifier used on real test pieces). Note: generated pieces
   come from the same models, so this measures how identifiable the output is, not independent style quality.
The same measures are computed on the 62 real test pieces for reference.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from composer.midi_data import GRID, read_midi_notes, tokenize
from composer.model import ComposerModel

N, SECONDS, TEMPO = 10, 30, 100
m = ComposerModel.load(ROOT / "models" / "pianocore_model.pkl")
comps = m.composers


def stats(notes, tokens, seconds):
    steps = [abs(t[0]) for t in tokens]
    tri = list(zip(tokens, tokens[1:], tokens[2:]))
    return {"notes_per_s": len(notes) / seconds, "mean_abs_step": float(np.mean(steps)),
            "distinct_trigram": len(set(tri)) / max(1, len(tri))}


def recognise(tokens):
    return comps[int(np.argmin([m.nll(c, tokens) / len(tokens) for c in comps]))]


rows = []
for c in [0.1, 0.5, 0.9]:
    for comp in comps:
        for i in range(N):
            notes = m.generate(comp, SECONDS, c, TEMPO, seed=1000 * i + int(c * 10))
            toks, _ = tokenize(notes)
            rows.append({"source": f"c={c}", "composer": comp, **stats(notes, toks, SECONDS),
                         "correct": recognise(toks) == comp})
man = pd.read_csv(ROOT / "data/pianocore/manifest.csv")
for r in man[man.split == "test"].itertuples():
    notes = read_midi_notes(ROOT / "data/pianocore/midi" / r.path)
    toks, _ = tokenize(notes)
    toks = toks[:1500]
    if len(toks) < 50:
        continue
    dur = max(n.onset + n.dur for n in notes[:len(toks) + 1]) * 60 / TEMPO / GRID   # at the same nominal tempo
    rows.append({"source": "real test", "composer": r.composer, **stats(notes[:len(toks) + 1], toks, dur),
                 "correct": recognise(toks) == r.composer})
df = pd.DataFrame(rows)
out = df.groupby("source").agg(pieces=("correct", "size"), notes_per_s=("notes_per_s", "mean"),
                               mean_abs_step=("mean_abs_step", "mean"),
                               distinct_trigram=("distinct_trigram", "mean"), recognition=("correct", "mean")).round(3)
print(out)
df.to_csv(ROOT / "results/real/creativity_study_pieces.csv", index=False)
out.to_csv(ROOT / "results/real/creativity_study.csv")
