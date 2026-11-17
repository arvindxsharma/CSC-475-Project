"""Train the composer model.

Real data:   python scripts/train_composer.py --midi-dir /path/to/PianoCoRe [--metadata meta.csv --path-col path --composer-col composer]
Demo data:   python scripts/train_composer.py --demo
Without --metadata the folder layout <midi-dir>/<composer>/**/*.mid is assumed.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from composer.demo_corpus import build_demo_corpus
from composer.model import ComposerModel

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--midi-dir")
    ap.add_argument("--metadata")
    ap.add_argument("--path-col", default="path")
    ap.add_argument("--composer-col", default="composer")
    ap.add_argument("--max-per-composer", type=int)
    ap.add_argument("--order", type=int, default=3)
    ap.add_argument("--demo", action="store_true", help="use the procedurally generated placeholder corpus")
    ap.add_argument("--out", default=str(ROOT / "models" / "composer_model.pkl"))
    a = ap.parse_args()
    midi_dir = a.midi_dir
    if a.demo or not midi_dir:
        midi_dir = build_demo_corpus(ROOT / "data" / "demo_midi")
    m = ComposerModel(a.order)
    m.fit_directory(midi_dir, a.metadata, a.path_col, a.composer_col, a.max_per_composer)
    m.save(a.out)
    (Path(a.out).with_suffix(".source")).write_text("demo" if (a.demo or not a.midi_dir) else "real")
    print("saved", a.out, "composers:", m.composers)


if __name__ == "__main__":
    main()
