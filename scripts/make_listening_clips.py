"""Prepare the blind listening test: 5 composers x {n-gram, Transformer, real excerpt} = 15 clips.

Writes listening_test/clips/<id>.wav (ids are shuffled and reveal nothing) and
listening_test/answer_key.csv (id, composer, source). Do NOT show the key to participants.
"""
import random
import sys
import wave
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from composer.midi_data import GRID, Note, read_midi_notes
from composer.model import ComposerModel
from composer.synth import render_wav

SECONDS, TEMPO, CREATIVITY, SEED = 20, 100, 0.3, 7
OUTDIR = ROOT / "listening_test"
(OUTDIR / "clips").mkdir(parents=True, exist_ok=True)

ngram = ComposerModel.load(ROOT / "models" / "pianocore_model.pkl")
tf = None
if (ROOT / "models" / "transformer.pt").exists():
    from composer.transformer import ComposerTransformer
    tf = ComposerTransformer.load(ROOT / "models" / "transformer.pt")
man = pd.read_csv(ROOT / "data" / "pianocore" / "manifest.csv")
test = man[man.split == "test"]


def real_excerpt(composer):
    """First SECONDS of a held-out piece, at the same nominal tempo as the generated clips."""
    for r in test[test.composer == composer].sample(frac=1, random_state=SEED).itertuples():
        notes = read_midi_notes(ROOT / "data" / "pianocore" / "midi" / r.path)
        limit = SECONDS * TEMPO / 60 * GRID
        ex = [Note(n.onset - notes[0].onset, n.dur, n.pitch, n.vel) for n in notes
              if n.onset - notes[0].onset < limit]
        if len(ex) > 30:
            return ex
    raise RuntimeError(f"no usable real piece for {composer}")


clips = []
for c in ngram.composers:
    clips.append((c, "ngram", ngram.generate(c, SECONDS, CREATIVITY, TEMPO, SEED)))
    if tf:
        clips.append((c, "transformer", tf.generate(c, SECONDS, CREATIVITY, TEMPO, SEED)))
    clips.append((c, "real", real_excerpt(c)))
random.Random(SEED).shuffle(clips)
key = []
for i, (c, src, notes) in enumerate(clips, 1):
    cid = f"clip{i:02d}"
    (OUTDIR / "clips" / f"{cid}.wav").write_bytes(render_wav(notes, TEMPO))
    key.append({"id": cid, "composer": c, "source": src})
pd.DataFrame(key).to_csv(OUTDIR / "answer_key.csv", index=False)
print(f"wrote {len(key)} clips to {OUTDIR/'clips'}")
