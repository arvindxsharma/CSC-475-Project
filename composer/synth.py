"""Tiny additive piano-ish synthesiser so generated MIDI can be auditioned in the browser."""
from __future__ import annotations

import io

import numpy as np
import soundfile as sf

from .midi_data import GRID, Note

SR = 22050


def render_wav(notes: list[Note], tempo_bpm: float = 100) -> bytes:
    sec_per_unit = 60 / tempo_bpm / GRID
    end = max(n.onset + n.dur for n in notes) * sec_per_unit + 2.0
    out = np.zeros(int(end * SR) + 1, dtype=np.float32)
    for n in notes:
        freq = 440.0 * 2 ** ((n.pitch - 69) / 12)
        hold = n.dur * sec_per_unit
        length = int((hold + 1.2) * SR)
        t = np.arange(length) / SR
        decay = 1.8 + (n.pitch - 21) / 25            # high notes die faster
        tone = sum(a * np.sin(2 * np.pi * freq * h * t) for h, a in ((1, 1.0), (2, 0.45), (3, 0.2), (4, 0.1)))
        env = np.exp(-decay * t) * np.minimum(1, t / 0.005)
        env *= np.where(t > hold, np.exp(-12 * (t - hold)), 1.0)   # release
        start = int(n.onset * sec_per_unit * SR)
        seg = (tone * env * (n.vel / 127) * 0.15).astype(np.float32)
        out[start:start + length] += seg[:len(out) - start]
    peak = np.abs(out).max()
    if peak > 0:
        out *= 0.9 / peak
    buf = io.BytesIO()
    sf.write(buf, out, SR, format="WAV", subtype="PCM_16")
    return buf.getvalue()
