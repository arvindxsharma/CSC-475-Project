"""Genre-lab scaling experiment (PI4) on the real-piano composer audio features (results/real/composer_scaling.csv)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from genre.experiments import run_scaling_experiment

z = np.load(ROOT / "results/real/audio_features_cache.npz", allow_pickle=True)
X, meta = z["X"], pd.DataFrame(z["meta"], columns=["piece", "composer", "split"])
tr, te = (meta.split == "train").values, (meta.split == "test").values
y = meta.composer.to_numpy(object)
classes = np.array(sorted(set(y[tr])))
df = run_scaling_experiment(X[tr], y[tr], X[te], y[te], classes, repeats=3)
df.to_csv(ROOT / "results/real/composer_scaling.csv", index=False)
print(df.pivot(index="classifier", columns="fraction", values="accuracy").round(3).to_string())
print(df.pivot(index="classifier", columns="fraction", values="train_s").round(3).to_string())
