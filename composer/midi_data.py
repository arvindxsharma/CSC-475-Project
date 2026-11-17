"""MIDI <-> note events <-> model tokens.

Time is quantised to a grid of GRID units per beat (16th notes), which keeps the
token vocabulary small enough for an n-gram model to learn from limited data.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import mido

GRID = 4            # grid units per quarter note
MAX_IOI = 16        # longest gap between onsets we model (one 4/4 bar)
MAX_DUR = 32
MAX_LEAP = 24       # largest pitch step between consecutive notes we model
TPB = 480           # ticks per beat when writing MIDI


@dataclass(frozen=True)
class Note:
    onset: int      # grid units from start
    dur: int        # grid units
    pitch: int      # MIDI note number
    vel: int


# A token is (pitch delta from previous note, gap since previous onset, duration, velocity bucket)
Token = tuple[int, int, int, int]


def read_midi_notes(path: str | Path) -> list[Note]:
    mid = mido.MidiFile(str(path))
    scale = GRID / mid.ticks_per_beat
    t = 0
    active: dict[tuple[int, int], list[tuple[int, int]]] = {}
    notes: list[Note] = []
    for msg in mido.merge_tracks(mid.tracks):
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            active.setdefault((msg.channel, msg.note), []).append((t, msg.velocity))
        elif msg.type in ("note_off", "note_on"):
            stack = active.get((msg.channel, msg.note))
            if stack:
                start, vel = stack.pop(0)
                on, off = round(start * scale), round(t * scale)
                notes.append(Note(on, max(1, off - on), msg.note, vel))
    notes.sort(key=lambda n: (n.onset, n.pitch))
    return notes


def tokenize(notes: list[Note]) -> tuple[list[Token], tuple[int, int]]:
    """Return (tokens, (start_pitch, start_vel_bucket))."""
    if not notes:
        return [], (60, 4)
    notes = sorted(notes, key=lambda n: (n.onset, n.pitch))
    tokens: list[Token] = []
    prev = notes[0]
    for n in notes[1:]:
        tokens.append((
            max(-MAX_LEAP, min(MAX_LEAP, n.pitch - prev.pitch)),
            min(MAX_IOI, n.onset - prev.onset),
            min(MAX_DUR, n.dur),
            n.vel // 16,
        ))
        prev = n
    first = notes[0]
    return tokens, (first.pitch, first.vel // 16)


def write_midi(notes: list[Note], path: str | Path, tempo_bpm: float = 100) -> None:
    mid = mido.MidiFile(ticks_per_beat=TPB)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tempo_bpm), time=0))
    track.append(mido.Message("program_change", program=0, time=0))
    k = TPB // GRID
    events = []
    for n in notes:
        events.append((n.onset * k, 1, mido.Message("note_on", note=n.pitch, velocity=n.vel)))
        events.append(((n.onset + n.dur) * k, 0, mido.Message("note_off", note=n.pitch, velocity=0)))
    events.sort(key=lambda e: (e[0], e[1]))  # note_off before note_on at equal time
    last = 0
    for tick, _, msg in events:
        msg.time = tick - last
        last = tick
        track.append(msg)
    mid.save(str(path))


def discover_pieces(midi_dir: str | Path, metadata_csv: str | None = None,
                    path_col: str = "path", composer_col: str = "composer") -> list[tuple[Path, str]]:
    """Find (midi_path, composer) pairs.

    Either a metadata CSV (relative paths under midi_dir) or a folder layout
    ``midi_dir/<composer>/**/*.mid``.
    """
    root = Path(midi_dir)
    pairs: list[tuple[Path, str]] = []
    if metadata_csv:
        with open(metadata_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                p = root / row[path_col]
                if p.exists():
                    pairs.append((p, row[composer_col].strip()))
    else:
        for p in sorted(root.rglob("*")):
            if p.suffix.lower() in (".mid", ".midi"):
                pairs.append((p, p.relative_to(root).parts[0]))
    return pairs
