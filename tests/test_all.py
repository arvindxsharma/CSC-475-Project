import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from composer.demo_corpus import build_demo_corpus
from composer.midi_data import read_midi_notes, tokenize, write_midi
from composer.model import HIGH, LOW, ComposerModel
from composer.synth import render_wav
from genre import features


def test_composer_roundtrip_and_generation(tmp_path):
    root = build_demo_corpus(tmp_path / "midi", pieces_per_composer=4)
    m = ComposerModel(3)
    m.fit_directory(root, log=lambda *_: None)
    assert m.composers == ["Bach", "Beethoven", "Chopin", "Debussy", "Mozart"]
    a = m.generate("Bach", 10, 0.5, 100, seed=1)
    assert a == m.generate("Bach", 10, 0.5, 100, seed=1)          # deterministic
    assert a != m.generate("Bach", 10, 0.5, 100, seed=2)
    assert all(LOW <= n.pitch <= HIGH for n in a)
    write_midi(a, tmp_path / "x.mid", 100)
    assert len(read_midi_notes(tmp_path / "x.mid")) == len(a)
    toks, _ = tokenize(a)
    assert len(toks) == len(a) - 1
    m.save(tmp_path / "m.pkl")
    assert ComposerModel.load(tmp_path / "m.pkl").generate("Chopin", 5, 0.1, seed=3)
    assert render_wav(a, 100)[:4] == b"RIFF"


def test_genre_modules_import():
    import genre.dataset, genre.experiments, genre.plots, genre.results  # noqa: F401
    assert len(features.feature_names()) == 68


def test_prompt_continuation(tmp_path):
    import pytest
    root = build_demo_corpus(tmp_path / "midi", pieces_per_composer=4)
    m = ComposerModel(3)
    m.fit_directory(root, log=lambda *_: None)
    prompt = m.generate("Bach", 5, 0.3, 100, seed=5)[:12]
    out = m.generate("Chopin", 8, 0.5, 100, seed=1, prompt=prompt)
    assert out[:12] == sorted(prompt, key=lambda n: (n.onset, n.pitch))      # prompt kept first
    assert len(out) > 12 and out[-1].onset > prompt[-1].onset               # new music follows
    assert out == m.generate("Chopin", 8, 0.5, 100, seed=1, prompt=prompt)   # deterministic
    assert all(LOW <= n.pitch <= HIGH for n in out[12:])
    with pytest.raises(ValueError):
        m.generate("Bach", 5, 0.5, 100, prompt=prompt[:1])
