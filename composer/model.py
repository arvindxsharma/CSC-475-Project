"""Composer-conditioned variable-order Markov (n-gram) model for piano music.

One set of n-gram tables is kept per composer, so "conditioning on a composer"
means sampling from that composer's own statistics. Sampling uses back-off from
the longest matching context; `creativity` controls both the softmax temperature
and how often the model deliberately drops to a shorter context.
"""
from __future__ import annotations

import math
import pickle
import random
from collections import Counter, defaultdict
from pathlib import Path

from .midi_data import (GRID, MAX_DUR, Note, Token, discover_pieces, read_midi_notes, tokenize,
                        tokenize)

VOCAB = 49 * 17 * 32 * 8   # size of the token space (pitch delta x gap x duration x velocity bucket)
LOW, HIGH = 36, 96   # keep generated pitches in a comfortable piano range


class ComposerModel:
    def __init__(self, order: int = 3):
        self.order = order
        # composer -> context length -> context tuple -> Counter(next token)
        self.tables: dict[str, list[dict[tuple, Counter]]] = {}
        self.starts: dict[str, Counter] = {}
        self.piece_counts: dict[str, int] = {}

    @property
    def composers(self) -> list[str]:
        return sorted(self.tables)

    # ---- training ----
    def fit_piece(self, composer: str, tokens: list[Token], start: tuple[int, int]) -> None:
        tabs = self.tables.setdefault(composer, [defaultdict(Counter) for _ in range(self.order + 1)])
        self.starts.setdefault(composer, Counter())[start] += 1
        self.piece_counts[composer] = self.piece_counts.get(composer, 0) + 1
        for i, tok in enumerate(tokens):
            for k in range(self.order + 1):
                if i - k < 0:
                    break
                tabs[k][tuple(tokens[i - k:i])][tok] += 1

    def fit_directory(self, midi_dir, metadata_csv=None, path_col="path", composer_col="composer",
                      max_per_composer: int | None = None, log=print) -> None:
        seen: Counter = Counter()
        for path, composer in discover_pieces(midi_dir, metadata_csv, path_col, composer_col):
            if max_per_composer and seen[composer] >= max_per_composer:
                continue
            try:
                tokens, start = tokenize(read_midi_notes(path))
            except Exception as e:  # corrupt MIDI files are common in scraped corpora
                log(f"skip {path}: {e}")
                continue
            if len(tokens) < 20:
                continue
            self.fit_piece(composer, tokens, start)
            seen[composer] += 1
        log(f"trained on {dict(seen)}")

    # ---- generation ----
    def generate(self, composer: str, seconds: float = 30, creativity: float = 0.5,
                 tempo_bpm: float = 100, seed: int | None = None,
                 prompt: list[Note] | None = None) -> list[Note]:
        """Generate a piece. With `prompt` (>= 2 notes) the piece continues it: the prompt notes are returned first
        and `seconds` of new music follow, conditioned on the prompt's last tokens."""
        if composer not in self.tables:
            raise KeyError(f"unknown composer {composer!r}; have {self.composers}")
        rng = random.Random(seed)
        tabs = self.tables[composer]
        temp = 0.4 + 1.4 * creativity
        beats_per_unit = 1 / GRID
        span_units = seconds * tempo_bpm / 60 / beats_per_unit
        if prompt:
            if len(prompt) < 2:
                raise ValueError("The prompt needs at least two notes.")
            ordered = sorted(prompt, key=lambda n: (n.onset, n.pitch))
            ptoks, _ = tokenize(ordered)
            notes = list(ordered)
            pitch, onset = ordered[-1].pitch, ordered[-1].onset
            history = list(ptoks[-self.order:])
            limit_units = onset + span_units
        else:
            start_opts, start_ws = zip(*self.starts[composer].items())
            pitch, vb = rng.choices(start_opts, start_ws)[0]
            pitch = max(LOW + 12, min(HIGH - 12, pitch))
            limit_units = span_units
            notes = [Note(0, 4, pitch, vb * 16 + 8)]
            onset, history = 0, []
        while onset < limit_units:
            k = min(self.order, len(history))
            if k > 1 and rng.random() < creativity * 0.4:
                k -= 1
            while k > 0 and tuple(history[len(history) - k:]) not in tabs[k]:
                k -= 1
            counts = tabs[k].get(tuple(history[len(history) - k:]) if k else ())
            toks, ws = zip(*counts.items())
            ws = [w ** (1 / temp) for w in ws]
            dp, ioi, dur, vb = rng.choices(toks, ws)[0]
            history.append((dp, ioi, dur, vb))
            pitch += dp
            while pitch > HIGH:
                pitch -= 12
            while pitch < LOW:
                pitch += 12
            onset += ioi
            notes.append(Note(onset, dur, pitch, min(127, vb * 16 + 8)))
        last = notes[-1]
        notes[-1] = Note(last.onset, max(last.dur, 8), last.pitch, last.vel)
        return notes

    # ---- evaluation ----
    def nll(self, composer: str, tokens: list[Token], max_order: int | None = None) -> float:
        """Total negative log-likelihood (nats) of a token sequence under one composer's model.

        Interpolated (Witten-Bell) back-off from a uniform base distribution, so unseen tokens never get zero
        probability. `max_order` limits the context length (0 = unigram baseline).
        """
        tabs = self.tables[composer]
        top = self.order if max_order is None else min(max_order, self.order)
        if not hasattr(self, "_tot"):
            self._tot: dict = {}
        total = 0.0
        for i, tok in enumerate(tokens):
            p = 1.0 / VOCAB
            for k in range(top + 1):
                if i - k < 0:
                    break
                ctx = tuple(tokens[i - k:i])
                c = tabs[k].get(ctx)
                if not c:
                    break
                key = (composer, k, ctx)
                n = self._tot.get(key)
                if n is None:
                    n = self._tot[key] = sum(c.values())
                lam = n / (n + len(c))
                p = lam * c.get(tok, 0) / n + (1 - lam) * p
            total -= math.log(p)
        return total

    # ---- persistence ----
    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"order": self.order, "tables": {c: [dict(t) for t in ts] for c, ts in self.tables.items()},
                         "starts": self.starts, "piece_counts": self.piece_counts}, f)

    @classmethod
    def load(cls, path) -> "ComposerModel":
        with open(path, "rb") as f:
            d = pickle.load(f)
        m = cls(d["order"])
        m.tables = {c: [defaultdict(Counter, t) for t in ts] for c, ts in d["tables"].items()}
        m.starts, m.piece_counts = d["starts"], d["piece_counts"]
        return m
