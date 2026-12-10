"""Load audio signals for music genre classification."""

from collections.abc import Iterable
from math import isfinite
from numbers import Real
from pathlib import Path

import librosa
from librosa.util.exceptions import ParameterError
import numpy as np
import soundfile as sf


SR = 22050
N_MFCC = 20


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


def augment_audio(
    y: np.ndarray,
    sr: float = SR,
    *,
    n_steps: float | None = None,
    rate: float | None = None,
) -> np.ndarray:
    """Return a mono float32 copy with one pitch or tempo transformation.

    Give either n_steps in semitones (preserves length) or a positive playback
    rate (preserves pitch). The input samples and sample rate are preserved.
    """
    if (n_steps is None) == (rate is None):
        raise ValueError("Specify exactly one of n_steps or rate.")
    if isinstance(sr, bool) or not isinstance(sr, Real) or not isfinite(sr) or sr <= 0:
        raise ValueError("sr must be a positive finite sample rate.")
    if n_steps is not None and (
        isinstance(n_steps, bool) or not isinstance(n_steps, Real) or not isfinite(n_steps)
    ):
        raise ValueError("n_steps must be a finite number of semitones.")
    if rate is not None and (
        isinstance(rate, bool) or not isinstance(rate, Real) or not isfinite(rate) or rate <= 0
    ):
        raise ValueError("rate must be a positive finite playback rate.")

    signal = np.asarray(y)
    if signal.ndim != 1 or not signal.size:
        raise ValueError("y must be a nonempty mono signal.")
    if not np.issubdtype(signal.dtype, np.number) or np.iscomplexobj(signal):
        raise ValueError("y must contain real numeric samples.")
    signal = signal.astype(np.float32)
    if not np.isfinite(signal).all():
        raise ValueError("y must contain only finite float32 samples.")

    try:
        if n_steps is not None:
            # ADD : change pitch(freq)
            augmented = librosa.effects.pitch_shift(signal, sr=float(sr), n_steps=float(n_steps))
        else:
            # ADD : change playing speed
            augmented = librosa.effects.time_stretch(signal, rate=float(rate))
    except (ParameterError, OverflowError, ZeroDivisionError) as error:
        raise ValueError(f"Could not augment audio: {error}") from error
    if not augmented.size or not np.isfinite(augmented).all():
        raise ValueError("Audio augmentation must produce nonempty, finite samples.")
    return augmented


def feature_names() -> list[str]:
    """Return the ordered column names for the 68 audio features.

    MFCC means precede MFCC standard deviations, then chroma means, spectral
    contrast means, and the final spectral/energy statistics and tempo.
    Component indices are zero-based. This function does not extract features.
    """
    names = [f"mfcc{i}_{stat}" for stat in ("mean", "std") for i in range(N_MFCC)]
    names += [f"chroma{i}" for i in range(12)]
    names += [f"contrast{i}" for i in range(7)]
    names += [
        "centroid_mean", "centroid_std", "bandwidth_mean", "rolloff_mean",
        "zcr_mean", "zcr_std", "rms_mean", "rms_std", "tempo",
    ]
    return names


def features_from_signal(y: np.ndarray, sr: float = SR) -> np.ndarray:
    """Return 68 float32 features in feature_names() order.

    Accept a nonempty, finite, real mono signal. Resample to SR for consistent
    frequency bands; zero-pad signals shorter than 2048 samples locally.
    Chroma uses fixed equal-tempered tuning. Silence has zero estimated tempo.
    The caller's signal is never modified.
    """
    if isinstance(sr, bool) or not isinstance(sr, Real) or not isfinite(sr) or sr <= 0:
        raise ValueError("sr must be a positive finite sample rate.")
    signal = np.asarray(y)
    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("y must be a nonempty mono signal.")
    if not np.issubdtype(signal.dtype, np.number) or np.iscomplexobj(signal):
        raise ValueError("y must contain real numeric samples.")
    signal = signal.astype(np.float64, copy=True)
    if not np.isfinite(signal).all():
        raise ValueError("y must contain only finite samples.")
    if sr != SR:
        signal = librosa.resample(signal, orig_sr=float(sr), target_sr=SR)
    if signal.size < 2048:
        signal = np.pad(signal, (0, 2048 - signal.size))

    mfcc = librosa.feature.mfcc(y=signal, sr=SR, n_mfcc=N_MFCC)
    chroma = librosa.feature.chroma_stft(y=signal, sr=SR, tuning=0.0).mean(axis=1)
    contrast = librosa.feature.spectral_contrast(y=signal, sr=SR).mean(axis=1)
    centroid = librosa.feature.spectral_centroid(y=signal, sr=SR)
    bandwidth = librosa.feature.spectral_bandwidth(y=signal, sr=SR)
    rolloff = librosa.feature.spectral_rolloff(y=signal, sr=SR)
    zcr = librosa.feature.zero_crossing_rate(signal)
    rms = librosa.feature.rms(y=signal)
    onsets = librosa.onset.onset_strength(y=signal, sr=SR, aggregate=np.mean)
    tempo, _ = librosa.beat.beat_track(onset_envelope=onsets, sr=SR)
    tempo = float(np.asarray(tempo).reshape(-1)[0])

    result = np.concatenate([
        mfcc.mean(axis=1), mfcc.std(axis=1), chroma, contrast,
        [centroid.mean(), centroid.std(), bandwidth.mean(), rolloff.mean(),
         zcr.mean(), zcr.std(), rms.mean(), rms.std(), tempo],
    ]).astype(np.float32)
    if result.shape != (len(feature_names()),) or not np.isfinite(result).all():
        raise ValueError("Feature extraction produced an invalid feature vector.")
    return result


def extract_features(
    paths: Iterable[str | Path], duration: float | None = 10.0
) -> np.ndarray:
    """Return one float32 feature row per file, preserving order and duplicates.

    Empty input returns shape (0, 68). A file loading or extraction failure
    raises ValueError with its path and original cause; no rows are silently
    skipped. Iterator errors propagate unchanged. No files are processed after
    a failure. Duration follows load_audio(), including None for full audio.
    """
    if duration is not None and (
        isinstance(duration, bool) or not isinstance(duration, Real)
        or not isfinite(duration) or duration <= 0
    ):
        raise ValueError("duration must be a positive finite number or None.")
    if isinstance(paths, (str, bytes, Path)):
        raise TypeError("paths must be an iterable of audio paths, not a single path.")
    try:
        iterator = iter(paths)
    except TypeError as error:
        raise TypeError("paths must be an iterable of audio paths.") from error

    rows = []
    for path in iterator:
        try:
            signal = load_audio(path, duration=duration)
            rows.append(features_from_signal(signal, sr=SR))
        except (OSError, ValueError, ParameterError) as error:
            raise ValueError(f"Could not extract features from {path}: {error}") from error
    if not rows:
        return np.empty((0, len(feature_names())), dtype=np.float32)
    return np.vstack(rows).astype(np.float32, copy=False)
