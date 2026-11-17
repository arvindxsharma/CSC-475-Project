"""Procedurally generated *placeholder* corpus so the app runs without downloading PianoCoRe.

These pieces are NOT real compositions. They only mimic broad stylistic traits
(texture, rhythm, register, dynamics) of five composers. Train on real
composer-labelled MIDI (e.g. PianoCoRe) for genuinely composer-specific output.
"""
from __future__ import annotations

import random
from pathlib import Path

from .midi_data import Note, write_midi

MAJOR = [0, 2, 4, 5, 7, 9, 11]
MINOR = [0, 2, 3, 5, 7, 8, 10]
WHOLE = [0, 2, 4, 6, 8, 10]


def sp(root: int, scale: list[int], degree: int) -> int:
    octave, idx = divmod(degree, len(scale))
    return root + 12 * octave + scale[idx]


def walk(rng: random.Random, deg: int, lo: int, hi: int, leap: float = 0.1) -> int:
    step = rng.choice([-2, 2, -3, 3]) if rng.random() < leap else rng.choice([-1, -1, 1, 1, 0])
    return max(lo, min(hi, deg + step))


def bach(rng, bars=16):
    root, notes, deg = 50 + rng.randint(-2, 4), [], 7
    for bar in range(bars):
        shape = [0, 1, 2, 1] if rng.random() < .5 else [0, -1, -2, -1]
        for u in range(16):
            d = deg + shape[u % 4] + (u // 4)
            notes.append(Note(bar * 16 + u, 1, sp(root + 12, MINOR, d), rng.randint(62, 74)))
        deg = walk(rng, deg - 1, 4, 12)
        for u in range(0, 16, 2):
            notes.append(Note(bar * 16 + u, 2, sp(root - 12, MINOR, [0, 4, 2, 4][u // 2 % 4] + (bar % 3)), 66))
    return notes


def mozart(rng, bars=16):
    root, notes, deg = 55 + rng.randint(-3, 4), [], 7
    prog = [0, 3, 4, 0]
    for bar in range(bars):
        c = prog[bar % 4]
        for u, off in enumerate([0, 4, 2, 4] * 4):
            notes.append(Note(bar * 16 + u, 1, sp(root - 12, MAJOR, c + off), 56))
        u = 0
        while u < 16:
            d = rng.choice([2, 2, 4, 4, 8])
            deg = walk(rng, deg, 5, 14, 0.15)
            notes.append(Note(bar * 16 + u, min(d, 16 - u), sp(root + 12, MAJOR, deg), rng.randint(64, 80)))
            u += d
    return notes


def beethoven(rng, bars=16):
    root, notes, deg = 48 + rng.randint(-2, 4), [], 7
    prog = [0, 0, 3, 4]
    for bar in range(bars):
        c = prog[bar % 4]
        for u in range(0, 16, 4):
            p = sp(root - 12, MINOR, c)
            notes += [Note(bar * 16 + u, 3, p, 100), Note(bar * 16 + u, 3, p + 12, 100)]
        for u in (0, 6, 8, 14):
            d = 6 if u in (0, 8) else 2
            deg = walk(rng, deg, 3, 14, 0.35)
            for off in (0, 2, 4):
                notes.append(Note(bar * 16 + u, d, sp(root + 12, MINOR, deg + off), rng.randint(95, 122)))
    return notes


def chopin(rng, bars=18):
    root, notes, deg = 53 + rng.randint(-3, 3), [], 9
    prog = [0, 5, 3, 4]
    for bar in range(bars):
        c = prog[bar % 4]
        base = bar * 12
        notes.append(Note(base, 4, sp(root - 24, MAJOR, c), 60))
        for u in (4, 8):
            for off in (0, 2, 4):
                notes.append(Note(base + u, 4, sp(root - 12, MAJOR, c + off), 45))
        u = 0
        while u < 12:
            d = rng.choice([1, 1, 2, 2, 3, 4])
            deg = walk(rng, deg, 6, 17, 0.2)
            p = sp(root + 12, MAJOR, deg)
            if rng.random() < 0.15:
                p += 1  # chromatic colour
            notes.append(Note(base + u, min(d, 12 - u), p, rng.randint(45, 85)))
            u += d
    return notes


def debussy(rng, bars=12):
    root, notes, deg = 48 + rng.randint(-2, 4), [], 6
    for bar in range(bars):
        deg = max(3, min(11, deg + rng.choice([-2, -1, 1, 2])))
        for off in (0, 2, 4):
            notes.append(Note(bar * 16, 12, sp(root, WHOLE, deg + off), 40))
        u = 0
        while u < 16:
            d = rng.choice([2, 4, 4, 6])
            p = sp(root + 12, WHOLE, deg + rng.choice([0, 1, 2, 3, 4, 5]))
            notes.append(Note(bar * 16 + u, min(d + 2, 24), p, rng.randint(32, 55)))
            u += d
    return notes


STYLES = {"Bach": bach, "Mozart": mozart, "Beethoven": beethoven, "Chopin": chopin, "Debussy": debussy}
TEMPOS = {"Bach": 80, "Mozart": 110, "Beethoven": 120, "Chopin": 95, "Debussy": 60}


def build_demo_corpus(out_dir, pieces_per_composer: int = 25, seed: int = 0) -> Path:
    out = Path(out_dir)
    rng = random.Random(seed)
    for name, fn in STYLES.items():
        (out / name).mkdir(parents=True, exist_ok=True)
        for i in range(pieces_per_composer):
            write_midi(fn(rng), out / name / f"{name.lower()}_{i:03d}.mid", TEMPOS[name])
    return out
