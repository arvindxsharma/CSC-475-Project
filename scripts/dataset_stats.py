"""PianoCoRe subset statistics and preprocessing timing (data-preparation PI4).

Per composer: pieces, notes, duration, pitch range, tempo; plus the time to parse and tokenise
10/25/50/100% of the subset. Writes results/real/dataset_stats.csv and dataset_timing.csv.
"""
import sys
import time
from pathlib import Path

import mido
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from composer.midi_data import read_midi_notes, tokenize

BASE = ROOT / "data" / "pianocore"
OUT = ROOT / "results" / "real"
OUT.mkdir(parents=True, exist_ok=True)
man = pd.read_csv(BASE / "manifest.csv")


def piece_stats(path):
    mid = mido.MidiFile(str(path))
    tempos = [m.tempo for t in mid.tracks for m in t if m.type == "set_tempo"]
    notes = read_midi_notes(path)
    p = [n.pitch for n in notes]
    return {"seconds": mid.length, "notes": len(notes), "pmin": min(p), "pmax": max(p),
            "bpm": 60e6 / np.median(tempos) if tempos else 120.0}


rows = []
for r in man.itertuples():
    rows.append({"composer": r.composer, "split": r.split, **piece_stats(BASE / "midi" / r.path)})
d = pd.DataFrame(rows)
g = d.groupby("composer").agg(pieces=("notes", "size"), notes=("notes", "sum"),
                              mean_seconds=("seconds", "mean"), pitch_min=("pmin", "min"),
                              pitch_max=("pmax", "max"), median_bpm=("bpm", "median")).round(1)
g.loc["ALL"] = [len(d), d.notes.sum(), round(d.seconds.mean(), 1), d.pmin.min(), d.pmax.max(), round(d.bpm.median(), 1)]
g.to_csv(OUT / "dataset_stats.csv")
print(g.to_string())

rng = np.random.default_rng(0)
order = rng.permutation(len(man))
trows = []
for frac in (0.1, 0.25, 0.5, 1.0):
    idx = order[: int(len(order) * frac)]
    t0 = time.perf_counter()
    for i in idx:
        tokenize(read_midi_notes(BASE / "midi" / man.path.iloc[i]))
    trows.append({"fraction": frac, "pieces": len(idx), "seconds": round(time.perf_counter() - t0, 2)})
pd.DataFrame(trows).to_csv(OUT / "dataset_timing.csv", index=False)
print(pd.DataFrame(trows).to_string(index=False))
