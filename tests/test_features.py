"""Test audio loading using real WAV files, without external datasets."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from genre import features
from genre.features import load_audio


class AudioLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)

    def test_default_loads_only_first_ten_seconds(self):
        signal = np.linspace(-0.5, 0.5, 225000, dtype=np.float32)
        path = self.root / "long.wav"
        sf.write(path, signal, 22050, subtype="FLOAT")
        result = load_audio(path)
        self.assertEqual(result.shape, (220500,))
        self.assertEqual(result.dtype, np.dtype("float32"))
        np.testing.assert_allclose(result, signal[:220500], atol=1e-6)

    def test_stereo_channels_are_averaged_into_mono(self):
        stereo = np.column_stack((np.full(2000, 0.25), np.full(2000, 0.75)))
        path = self.root / "stereo.wav"
        sf.write(path, stereo, 22050, subtype="FLOAT")
        result = load_audio(str(path), duration=None)
        self.assertEqual(result.shape, (2000,))
        np.testing.assert_allclose(result, 0.5, atol=1e-6)

    def test_resampling_preserves_duration_and_tone_frequency(self):
        time = np.arange(44100) / 44100
        signal = (0.5 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
        path = self.root / "high_rate.wav"
        sf.write(path, signal, 44100, subtype="FLOAT")
        result = load_audio(path, duration=None)
        self.assertEqual(result.shape, (22050,))
        frequencies = np.fft.rfftfreq(len(result), d=1 / 22050)
        peak = frequencies[np.argmax(np.abs(np.fft.rfft(result)))]
        self.assertAlmostEqual(peak, 440, delta=1)

    def test_fractional_duration_never_exceeds_requested_length(self):
        path = self.root / "fractional.wav"
        sf.write(path, np.ones(44100, dtype=np.float32) * 0.25, 44100, subtype="FLOAT")
        result = load_audio(path, duration=0.20003)
        self.assertEqual(len(result), 4410)

    def test_short_silent_audio_is_not_padded_and_none_reads_full_file(self):
        path = self.root / "short.wav"
        sf.write(path, np.zeros(2205, dtype=np.float32), 22050, subtype="FLOAT")
        for duration in (None, 1.0):
            with self.subTest(duration=duration):
                result = load_audio(path, duration=duration)
                self.assertEqual(result.shape, (2205,))
                np.testing.assert_array_equal(result, np.zeros(2205, dtype=np.float32))

    def test_missing_audio_reports_filename(self):
        with self.assertRaises(FileNotFoundError) as context:
            load_audio(self.root / "missing.wav")
        self.assertIn("missing.wav", str(context.exception))

    def test_empty_and_corrupt_files_report_clear_errors(self):
        empty = self.root / "empty.wav"
        sf.write(empty, np.array([], dtype=np.float32), 22050, subtype="FLOAT")
        zero_bytes = self.root / "zero.wav"
        zero_bytes.touch()
        corrupt = self.root / "corrupt.wav"
        corrupt.write_bytes(b"not an audio file")
        for path in (empty, zero_bytes, corrupt):
            with self.subTest(path=path.name):
                with self.assertRaises(ValueError) as context:
                    load_audio(path)
                self.assertIn(path.name, str(context.exception))

    def test_invalid_duration_is_rejected_before_loading(self):
        for duration in (0, -1, float("nan"), float("inf"), -float("inf"), True, False, "1"):
            with self.subTest(duration=duration):
                with self.assertRaisesRegex(ValueError, "duration"):
                    load_audio(self.root / "missing.wav", duration=duration)

    def test_nonfinite_audio_samples_are_rejected(self):
        path = self.root / "nonfinite.wav"
        sf.write(path, np.array([0, np.nan, 1], dtype=np.float32), 22050, subtype="FLOAT")
        with self.assertRaisesRegex(ValueError, "nonfinite.wav"):
            load_audio(path)


class SignalFeatureTests(unittest.TestCase):
    def setUp(self):
        self.sr = 22050
        self.time = np.arange(2 * self.sr) / self.sr
        self.tone = (0.5 * np.sin(2 * np.pi * 440 * self.time)).astype(np.float32)

    def test_feature_vector_matches_schema_and_does_not_mutate_input(self):
        original = self.tone.copy()
        first = features.features_from_signal(self.tone)
        again = features.features_from_signal(self.tone)
        self.assertEqual(first.shape, (68,))
        self.assertEqual(len(first), len(features.feature_names()))
        self.assertEqual(first.dtype, np.dtype("float32"))
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_array_equal(first, again)
        np.testing.assert_array_equal(self.tone, original)

    def test_tone_has_expected_frequency_energy_and_pitch_class(self):
        result = features.features_from_signal(self.tone)
        values = dict(zip(features.feature_names(), result))
        self.assertAlmostEqual(values["centroid_mean"], 440, delta=25)
        self.assertAlmostEqual(values["rms_mean"], 0.5 / np.sqrt(2), delta=0.02)
        chroma = [values[f"chroma{i}"] for i in range(12)]
        self.assertEqual(int(np.argmax(chroma)), 9)  # A in C-based chroma order

    def test_mfcc_standard_deviation_tracks_amplitude_changes(self):
        changing = self.tone.copy()
        changing[:self.sr] *= 0.1
        steady = features.features_from_signal(self.tone)
        varied = features.features_from_signal(changing)
        index = features.feature_names().index("mfcc0_std")
        self.assertGreater(varied[index], steady[index] + 5)

    def test_silence_has_finite_features_and_zero_energy_and_tempo(self):
        result = features.features_from_signal(np.zeros(2 * self.sr, dtype=np.float32))
        self.assertEqual(result.shape, (68,))
        self.assertTrue(np.isfinite(result).all())
        values = dict(zip(features.feature_names(), result))
        for name in ("centroid_mean", "zcr_mean", "rms_mean", "tempo"):
            with self.subTest(feature=name):
                self.assertEqual(values[name], 0)

    def test_short_signals_produce_finite_features_without_input_changes(self):
        for signal in (np.array([0.1], dtype=np.float32), np.zeros(128, dtype=np.float32)):
            with self.subTest(length=len(signal)):
                original = signal.copy()
                result = features.features_from_signal(signal)
                self.assertEqual(result.shape, (68,))
                self.assertTrue(np.isfinite(result).all())
                np.testing.assert_array_equal(signal, original)

    def test_low_rate_audio_keeps_frequency_and_energy_calibration(self):
        sr = 8000
        time = np.arange(2 * sr) / sr
        signal = (0.5 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
        values = dict(zip(features.feature_names(), features.features_from_signal(signal, sr=sr)))
        self.assertAlmostEqual(values["centroid_mean"], 440, delta=25)
        self.assertAlmostEqual(values["rms_mean"], 0.5 / np.sqrt(2), delta=0.02)

    def test_regular_clicks_have_tempo_near_120_bpm(self):
        signal = np.zeros(12 * self.sr, dtype=np.float32)
        time = np.arange(441) / self.sr
        click = (np.sin(2 * np.pi * 1000 * time) * np.hanning(441)).astype(np.float32)
        for start in range(0, len(signal) - len(click), self.sr // 2):
            signal[start:start + len(click)] = click
        values = dict(zip(features.feature_names(), features.features_from_signal(signal)))
        self.assertAlmostEqual(values["tempo"], 120, delta=5)

    def test_invalid_signals_are_rejected(self):
        signals = (
            np.array([]), np.zeros((2, 4)), np.array([np.nan]), np.array([np.inf]),
            np.array([1 + 1j]), np.array(["bad"]), np.array([True]), 0.5,
        )
        for signal in signals:
            with self.subTest(signal=repr(signal)):
                with self.assertRaises(ValueError):
                    features.features_from_signal(signal)

    def test_invalid_sample_rates_are_rejected(self):
        for sr in (0, -1, True, False, float("nan"), float("inf"), "22050"):
            with self.subTest(sr=sr):
                with self.assertRaisesRegex(ValueError, "sr"):
                    features.features_from_signal(self.tone, sr=sr)
