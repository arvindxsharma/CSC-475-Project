"""Genre-lab augmentation experiment (PI5) applied to the real-piano composer audio.

Uses genre.features.augment_audio and genre.experiments.get_classifiers unchanged. Training windows (first 3 per
training piece) are augmented by pitch shift (+-2 semitones) and time stretch (0.9, 1.1); the 480 test windows
(62 test pieces) are never augmented. Output: results/real/composer_augmentation.csv
"""
import io
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMBA_CPU_NAME", "generic")
import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import audio_composer_classifier as acc
from genre.experiments import get_classifiers
from genre.features import augment_audio, features_from_signal
from composer.synth import render_wav

PER_PIECE = 3
man = pd.read_csv(ROOT / "data/pianocore/manifest.csv")
z = np.load(acc.CACHE, allow_pickle=True)
X, meta = z["X"], pd.DataFrame(z["meta"], columns=["piece", "composer", "split"])
meta2, wins = acc.real_windows(man)
assert (meta2.piece.values == meta.piece.values).all(), "cache/window order mismatch"
rank = meta.groupby("piece").cumcount().values
tr = ((meta.split == "train").values) & (rank < PER_PIECE)
te = (meta.split == "test").values
idx_tr = np.flatnonzero(tr)
print("train windows", len(idx_tr), "test windows", te.sum(), flush=True)


def feat_aug(w, kind, val):
    y, sr = sf.read(io.BytesIO(render_wav(w, acc.TEMPO)), dtype="float32")
    y = y[: int(acc.WIN_SEC * sr)]
    y = augment_audio(y, sr, n_steps=val) if kind == "pitch" else augment_audio(y, sr, rate=val)
    return features_from_signal(y, sr)


variants = {"pitch": [("pitch", -2), ("pitch", 2)], "time": [("time", 0.9), ("time", 1.1)]}
aug = {}
timing = {}
for name, specs in variants.items():
    t0 = time.time()
    Xa, ya = [], []
    for kind, val in specs:
        f = Parallel(n_jobs=-1)(delayed(feat_aug)(wins[i], kind, val) for i in idx_tr)
        Xa.append(np.array(f)); ya.append(meta.composer.values[idx_tr])
    aug[name] = (np.vstack(Xa), np.concatenate(ya))
    timing[name] = time.time() - t0
    print(name, "done", round(timing[name]), "s", flush=True)

ytr = meta.composer.values[idx_tr].astype(object)
yte = meta.composer.values[te].astype(object)
conds = {"none": (X[idx_tr], ytr), "pitch": None, "time": None, "pitch+time": None}
for k in ("pitch", "time"):
    conds[k] = (np.vstack([X[idx_tr], aug[k][0]]), np.concatenate([ytr, aug[k][1].astype(object)]))
conds["pitch+time"] = (np.vstack([X[idx_tr], aug["pitch"][0], aug["time"][0]]),
                       np.concatenate([ytr, aug["pitch"][1].astype(object), aug["time"][1].astype(object)]))
rows = []
for cname, (Xc, yc) in conds.items():
    for mname, clf in get_classifiers(0).items():
        t0 = time.perf_counter(); clf.fit(Xc, yc); tt = time.perf_counter() - t0
        pred = clf.predict(X[te])
        rows.append({"augmentation": cname, "classifier": mname, "n_train": len(yc),
                     "window_accuracy": float((pred == yte).mean()), "train_s": tt})
df = pd.DataFrame(rows)
df.to_csv(ROOT / "results/real/composer_augmentation.csv", index=False)
print(df.pivot(index="classifier", columns="augmentation", values="window_accuracy").round(3).to_string())
