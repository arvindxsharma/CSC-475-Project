"""Run the genre lab's own classifiers (genre/experiments.py, unchanged) on the bundled 60-track sample.

Repeats the stratified 75/25 split with 10 seeds and reports mean +- std accuracy / macro-F1 per classifier,
plus the scaling experiment (10/25/50/100 % of training data). Output: results/real/genre_sample_*.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from genre.experiments import compare_classifiers, run_scaling_experiment, split_ids

z = np.load(ROOT / "genre" / "music4all_features.npz", allow_pickle=True)
X, y = z["X"], z["y"].astype(str)
classes = np.array(sorted(set(y)))
rows = []
for seed in range(10):
    tr, te = split_ids(y, 0.25, seed)
    table, _, _ = compare_classifiers(X[tr], y[tr], X[te], y[te], classes, seed)
    rows.append(table.assign(seed=seed))
allr = pd.concat(rows)
out = ROOT / "results" / "real"
out.mkdir(parents=True, exist_ok=True)
allr.to_csv(out / "genre_sample_seeds.csv", index=False)
summ = allr.groupby("classifier", sort=False)[["accuracy", "macro_f1"]].agg(["mean", "std"]).round(3)
print(summ)
summ.to_csv(out / "genre_sample_summary.csv")
tr, te = split_ids(y, 0.25, 0)
sc = run_scaling_experiment(X[tr], y[tr], X[te], y[te], classes)
sc.to_csv(out / "genre_sample_scaling.csv", index=False)
print(sc.to_string())
print(len(y), dict(zip(*np.unique(y, return_counts=True))), len(tr), len(te))
