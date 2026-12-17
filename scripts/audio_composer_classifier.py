"""Independent audio check of the composer (links the composer lab to the genre lab).

Idea: the likelihood-based "composer recognition" is judged by the same models that generate the music.
Here the judge is different: Sunghun's genre-lab code (68 librosa features + his five classifiers, imported
unchanged from genre/) is trained on real PianoCoRe pieces rendered to audio, then applied to generated pieces.

Steps
 1. Cut every real piece into 10 s windows (nominal 100 BPM), render each with composer.synth, extract 68 features.
 2. Pick the best of his five classifiers by 5-fold GroupKFold (grouped by piece) on the TRAIN pieces only.
 3. Test on the 62 held-out pieces (window predictions -> piece-level majority vote).
 4. Generate pieces with the n-gram and the Transformer at creativity 0.5 and ask the classifier
    whether the requested composer wins.
 5. Confound check: random-forest feature importances, and accuracy after removing tempo/loudness features.

Usage: python scripts/audio_composer_classifier.py [--limit N] [--n-gen 10]
"""
import argparse
import io
import json
import os
import sys
# librosa's beat tracker segfaults with numba's native CPU target on this Mac; the generic target is safe.
os.environ.setdefault("NUMBA_CPU_NAME", "generic")

from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from composer.midi_data import GRID, read_midi_notes
from composer.model import ComposerModel
from composer.synth import SR as SYNTH_SR, render_wav
from composer.transformer import ComposerTransformer
from genre.experiments import evaluate_predictions, get_classifiers
from genre.features import feature_names, features_from_signal

TEMPO = 100
WIN_SEC = 10
WIN_UNITS = int(WIN_SEC * TEMPO / 60 * GRID)      # 66 grid units
MAX_WIN = 8
MIN_NOTES = 10
OUT = ROOT / "results" / "real"
CACHE = OUT / "audio_features_cache.npz"


def windows(notes, max_win=MAX_WIN, start_limit=None):
    """Up to max_win evenly spread, non-overlapping windows of WIN_UNITS, each shifted to start at 0."""
    notes = sorted(notes, key=lambda n: n.onset)
    end = max(n.onset for n in notes)
    starts = list(range(0, max(1, end - WIN_UNITS), WIN_UNITS))
    if len(starts) > max_win:
        starts = [starts[i] for i in np.linspace(0, len(starts) - 1, max_win).astype(int)]
    out = []
    for s in starts:
        w = [replace(n, onset=n.onset - s) for n in notes if s <= n.onset < s + WIN_UNITS]
        if len(w) >= MIN_NOTES:
            out.append(w)
    return out


def feat(window_notes):
    wav = render_wav(window_notes, TEMPO)
    y, sr = sf.read(io.BytesIO(wav), dtype="float32")
    y = y[: int(WIN_SEC * sr)]
    return features_from_signal(y, sr)


def featurise(window_list):
    return np.array(Parallel(n_jobs=-1)(delayed(feat)(w) for w in window_list))


def real_windows(man):
    meta, wins = [], []
    for r in man.itertuples():
        notes = read_midi_notes(ROOT / "data" / "pianocore" / "midi" / r.path)
        if not notes:
            continue
        for w in windows(notes):
            wins.append(w)
            meta.append({"piece": r.path, "composer": r.composer, "split": r.split})
    return pd.DataFrame(meta), wins


def generated_windows(models, comps, n_gen, creativity=0.5):
    meta, wins = [], []
    for name, m in models.items():
        for comp in comps:
            for i in range(n_gen):
                notes = m.generate(comp, 30, creativity, TEMPO, seed=7000 + i)
                for w in windows(notes, max_win=3):
                    wins.append(w)
                    meta.append({"model": name, "composer": comp, "piece": f"{name}-{comp}-{i}"})
    return pd.DataFrame(meta), wins


def vote(preds):
    return Counter(preds).most_common(1)[0][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="use only N pieces per composer (smoke test)")
    ap.add_argument("--n-gen", type=int, default=10)
    args = ap.parse_args()

    man = pd.read_csv(ROOT / "data" / "pianocore" / "manifest.csv")
    if args.limit:
        man = man.groupby(["composer", "split"]).head(args.limit)
    comps = sorted(man.composer.unique())

    # 1. real windows -> features (cached)
    key = f"{len(man)}-{WIN_UNITS}-{MAX_WIN}"
    if CACHE.exists() and str(np.load(CACHE, allow_pickle=True)["key"]) == key:
        z = np.load(CACHE, allow_pickle=True)
        X, meta = z["X"], pd.DataFrame(z["meta"], columns=["piece", "composer", "split"])
        print("loaded cached features", X.shape)
    else:
        meta, wins = real_windows(man)
        print(f"{len(wins)} real windows from {meta.piece.nunique()} pieces; extracting features ...")
        X = featurise(wins)
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(CACHE, X=X, meta=meta.values.astype(object), key=key)
    tr, te = (meta.split == "train").values, (meta.split == "test").values
    ytr, yte = meta.composer[tr].to_numpy(object), meta.composer[te].to_numpy(object)
    names = feature_names()

    # 2. choose classifier by grouped CV on train only
    cv = GroupKFold(n_splits=5)
    groups = meta.piece[tr].to_numpy(object)
    cv_acc = {}
    for name, clf in get_classifiers(0).items():
        pred = cross_val_predict(clf, X[tr], ytr, groups=groups, cv=cv)
        cv_acc[name] = float((pred == ytr).mean())
        print(f"  CV {name:20s} {cv_acc[name]:.3f}")
    best = max(cv_acc, key=cv_acc.get)
    clf = get_classifiers(0)[best].fit(X[tr], ytr)

    # 3. held-out test pieces
    wpred = clf.predict(X[te])
    res = evaluate_predictions(yte, wpred, comps)
    tm = meta[te].assign(pred=wpred)
    piece = tm.groupby("piece").agg(composer=("composer", "first"), pred=("pred", vote)).reset_index()
    piece_acc = float((piece.composer == piece.pred).mean())
    print(f"best={best}  window acc={res['accuracy']:.3f}  piece acc={piece_acc:.3f}  ({len(piece)} pieces)")

    # 5. confound check
    rf = get_classifiers(0)["Random Forest"].fit(X[tr], ytr)
    imp = rf.steps[-1][1].feature_importances_
    top = [(names[i], float(imp[i])) for i in np.argsort(imp)[::-1][:10]]
    drop = [i for i, n in enumerate(names) if n in ("tempo", "rms_mean", "rms_std")]
    keep = [i for i in range(len(names)) if i not in drop]
    clf2 = get_classifiers(0)[best].fit(X[tr][:, keep], ytr)
    acc_no_conf = float((clf2.predict(X[te][:, keep]) == yte).mean())

    # 4. generated pieces
    models = {"n-gram": ComposerModel.load(ROOT / "models" / "pianocore_model.pkl")}
    tpath = ROOT / "models" / "transformer.pt"
    if tpath.exists():
        models["Transformer"] = ComposerTransformer.load(tpath)
    gmeta, gwins = generated_windows(models, comps, args.n_gen)
    gX = featurise(gwins)
    gmeta["pred"] = clf.predict(gX)
    gp = gmeta.groupby(["model", "composer", "piece"]).agg(pred=("pred", vote)).reset_index()
    gen = {}
    for name in models:
        sub = gp[gp.model == name]
        gen[name] = {
            "piece_accuracy": float((sub.pred == sub.composer).mean()),
            "per_composer": sub.assign(ok=sub.pred == sub.composer).groupby("composer").ok.mean().to_dict(),
            "confusion": pd.crosstab(sub.composer, sub.pred).to_dict(),
            "n_pieces": int(len(sub)),
        }
        print(name, gen[name]["piece_accuracy"], gen[name]["per_composer"])

    summary = {
        "composers": comps, "chance": 1 / len(comps), "window_seconds": WIN_SEC,
        "n_train_windows": int(tr.sum()), "n_test_windows": int(te.sum()),
        "cv_accuracy_by_classifier": cv_acc, "best_classifier": best,
        "test_window_accuracy": res["accuracy"], "test_window_macro_f1": res["macro_f1"],
        "test_piece_accuracy": piece_acc, "n_test_pieces": int(len(piece)),
        "test_confusion": pd.crosstab(piece.composer, piece.pred).to_dict(),
        "rf_top_features": top, "test_window_accuracy_without_tempo_loudness": acc_no_conf,
        "generated": gen,
    }
    (OUT / "audio_classifier_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    piece.to_csv(OUT / "audio_classifier_test_pieces.csv", index=False)
    gp.to_csv(OUT / "audio_classifier_generated.csv", index=False)
    print("saved to", OUT)


if __name__ == "__main__":
    main()
