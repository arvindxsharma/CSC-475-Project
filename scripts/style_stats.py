"""Style statistics and novelty of generated pieces versus real PianoCoRe pieces (no classifier, no likelihood).

Feature histograms (all key-invariant): pitch interval (clipped +-12), note duration, onset gap, and a tonic-aligned
pitch-class histogram (rotated so the most frequent pitch class is bin 0). For each test/generated piece we measure
the Jensen-Shannon distance to each composer's pooled TRAIN histogram. Reports (a) distance to the requested composer
versus the mean distance to the other four, and (b) nearest-composer accuracy.
Novelty: share of a piece's token n-grams (n=4, 8, 16) that also occur in the same composer's training pieces.
Output: results/real/style_stats.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from composer.midi_data import read_midi_notes, tokenize
from composer.model import ComposerModel
from composer.transformer import ComposerTransformer

N_GEN, SEC, TEMPO, C = 10, 30, 100, 0.5
data = ROOT / "data" / "pianocore"
man = pd.read_csv(data / "manifest.csv")
comps = sorted(man.composer.unique())


def hists(notes):
    notes = sorted(notes, key=lambda n: (n.onset, n.pitch))
    p = np.array([n.pitch for n in notes]); on = np.array([n.onset for n in notes]); du = np.array([n.dur for n in notes])
    iv = np.clip(np.diff(p), -12, 12) + 12
    h_iv = np.bincount(iv, minlength=25)
    h_du = np.bincount(np.clip(du, 1, 32) - 1, minlength=32)
    h_gap = np.bincount(np.clip(np.diff(on), 0, 16), minlength=17)
    pc = np.bincount(p % 12, minlength=12)
    h_pc = np.roll(pc, -int(pc.argmax()))
    return {"interval": h_iv, "duration": h_du, "gap": h_gap, "pitch_class": h_pc}


def norm(h):
    h = h.astype(float) + 1e-3
    return h / h.sum()


FEATS = ["interval", "duration", "gap", "pitch_class"]
train_hist = {c: {f: 0 for f in FEATS} for c in comps}
train_ngrams = {c: {n: set() for n in (4, 8, 16)} for c in comps}
for r in man[man.split == "train"].itertuples():
    notes = read_midi_notes(data / "midi" / r.path)
    if len(notes) < 20:
        continue
    for f, h in hists(notes).items():
        train_hist[r.composer][f] = train_hist[r.composer][f] + h
    toks, _ = tokenize(notes)
    for n in (4, 8, 16):
        train_ngrams[r.composer][n].update(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))
print("train stats built", flush=True)


def evaluate(pieces):
    """pieces: list of (composer, notes). Returns summary dict."""
    own, other, correct, copy = [], [], [], {4: [], 8: [], 16: []}
    for comp, notes in pieces:
        if len(notes) < 20:
            continue
        h = hists(notes)
        d = {c: np.mean([jensenshannon(norm(h[f]), norm(train_hist[c][f])) for f in FEATS]) for c in comps}
        own.append(d[comp]); other.append(np.mean([d[c] for c in comps if c != comp]))
        correct.append(min(d, key=d.get) == comp)
        toks, _ = tokenize(notes)
        for n in (4, 8, 16):
            grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
            if grams:
                copy[n].append(np.mean([g in train_ngrams[comp][n] for g in grams]))
    return {"n": len(own), "js_own": float(np.mean(own)), "js_other": float(np.mean(other)),
            "nearest_composer_accuracy": float(np.mean(correct)),
            **{f"copy_rate_{n}": float(np.mean(v)) for n, v in copy.items()}}


res = {}
test = [(r.composer, read_midi_notes(data / "midi" / r.path)) for r in man[man.split == "test"].itertuples()]
res["real test"] = evaluate(test)
for name, m in {"n-gram": ComposerModel.load(ROOT / "models" / "pianocore_model.pkl"),
                "Transformer": ComposerTransformer.load(ROOT / "models" / "transformer.pt")}.items():
    gen = [(c, m.generate(c, SEC, C, TEMPO, seed=7000 + i)) for c in comps for i in range(N_GEN)]
    res[name] = evaluate(gen)
    print(name, res[name], flush=True)
print("real", res["real test"])
(ROOT / "results" / "real" / "style_stats.json").write_text(json.dumps(res, indent=2))
