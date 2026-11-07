"""Load audio signals for music genre classification."""

from math import isfinite
from numbers import Real
from pathlib import Path

import librosa
from librosa.util.exceptions import ParameterError
import numpy as np
import soundfile as sf


SR = 22050


def load_audio(path: str | Path, duration: float | None = 10.0) -> np.ndarray:
    """Read mono float32 audio at 22,050 Hz, up to duration seconds.

    None reads the full recording. Short tracks are not padded. Invalid
    durations, empty selections, nonfinite samples, and decoding failures raise
    ValueError; a missing file raises FileNotFoundError.
    """
    if duration is not None and (
        isinstance(duration, bool) or not isinstance(duration, Real)
        or not isfinite(duration) or duration <= 0
    ):
        raise ValueError("duration must be a positive finite number or None.")
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        with sf.SoundFile(path) as audio_file:
            signal, _ = librosa.load(
                audio_file, sr=SR, mono=True, duration=duration, dtype=np.float32
            )
    except (OSError, RuntimeError, ValueError, ParameterError) as error:
        raise ValueError(f"Could not load audio file {path}: {error}") from error

    if duration is not None:
        signal = signal[:int(duration * SR)]
    if signal.size == 0:
        raise ValueError(f"No audio samples were loaded from: {path}")
    if not np.isfinite(signal).all():
        raise ValueError(f"Audio contains nonfinite samples: {path}")
    return signal
