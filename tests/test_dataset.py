"""Test feature/ID/label alignment with real audio files and failed tracks."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import soundfile as sf

from genre.dataset import build_feature_dataset
from genre.features import feature_names


class FeatureDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        time = np.arange(22050) / 22050
        self.first = self.root / "first.wav"
        self.second = self.root / "second.wav"
        sf.write(self.first, 0.25 * np.sin(2 * np.pi * 220 * time), 22050, subtype="FLOAT")
        sf.write(self.second, 0.5 * np.sin(2 * np.pi * 880 * time), 22050, subtype="FLOAT")

    def test_successful_rows_keep_order_and_preserve_input_dataframe(self):
        frame = pd.DataFrame([
            {"id": "0002", "path": self.second, "genre": "rock"},
            {"id": "0001", "path": str(self.first), "genre": "jazz"},
        ], index=[20, 3])
        original = frame.copy(deep=True)
        result = build_feature_dataset(frame)
        self.assertEqual(result["X"].shape, (2, 68))
        self.assertEqual(result["X"].dtype, np.dtype("float32"))
        self.assertTrue(np.isfinite(result["X"]).all())
        self.assertEqual(result["ids"].tolist(), ["0002", "0001"])
        self.assertEqual(result["y"].tolist(), ["rock", "jazz"])
        self.assertEqual(result["ids"].dtype.kind, "U")
        self.assertEqual(result["y"].dtype.kind, "U")
        self.assertEqual(result["feature_names"], feature_names())
        self.assertEqual(result["failures"], [])
        centroid = feature_names().index("centroid_mean")
        np.testing.assert_allclose(result["X"][:, centroid], [880, 220], atol=50)
        assert_frame_equal(frame, original)

    def test_failed_files_are_recorded_without_misaligning_later_rows(self):
        missing = self.root / "missing.wav"
        corrupt = self.root / "corrupt.wav"
        corrupt.write_bytes(b"not an audio file")
        frame = pd.DataFrame([
            {"id": "0001", "path": self.first, "genre": "jazz"},
            {"id": "missing", "path": missing, "genre": "folk"},
            {"id": "corrupt", "path": corrupt, "genre": "pop"},
            {"id": "0002", "path": self.second, "genre": "rock"},
        ], index=[5, 5, 2, 1])
        result = build_feature_dataset(frame)
        self.assertEqual(result["ids"].tolist(), ["0001", "0002"])
        self.assertEqual(result["y"].tolist(), ["jazz", "rock"])
        self.assertEqual(result["X"].shape, (2, 68))
        centroid = feature_names().index("centroid_mean")
        np.testing.assert_allclose(result["X"][:, centroid], [220, 880], atol=50)
        self.assertEqual([item["id"] for item in result["failures"]], ["missing", "corrupt"])
        self.assertEqual([item["path"] for item in result["failures"]], [str(missing), str(corrupt)])
        for item in result["failures"]:
            self.assertIn(Path(item["path"]).name, item["error"])
        json.dumps(result["failures"])

    def test_all_failed_files_return_aligned_empty_arrays(self):
        frame = pd.DataFrame([
            {"id": "bad1", "path": self.root / "missing1.wav", "genre": "rock"},
            {"id": "bad2", "path": self.root / "missing2.wav", "genre": "jazz"},
        ])
        result = build_feature_dataset(frame)
        self.assertEqual(result["X"].shape, (0, 68))
        self.assertEqual(result["X"].dtype, np.dtype("float32"))
        self.assertEqual(result["ids"].shape, (0,))
        self.assertEqual(result["y"].shape, (0,))
        self.assertEqual(result["ids"].dtype.kind, "U")
        self.assertEqual(result["y"].dtype.kind, "U")
        self.assertEqual(len(result["failures"]), 2)
        self.assertEqual(result["feature_names"], feature_names())

    def test_empty_valid_metadata_returns_empty_dataset_without_failures(self):
        frame = pd.DataFrame(columns=["id", "path", "genre"])
        result = build_feature_dataset(frame)
        self.assertEqual(result["X"].shape, (0, 68))
        self.assertEqual(result["X"].dtype, np.dtype("float32"))
        self.assertEqual(result["ids"].tolist(), [])
        self.assertEqual(result["y"].tolist(), [])
        self.assertEqual(result["failures"], [])
        self.assertEqual(result["feature_names"], feature_names())

    def test_invalid_metadata_is_rejected(self):
        for value in (None, [], {"id": "song"}):
            with self.subTest(value=repr(value)):
                with self.assertRaises(TypeError):
                    build_feature_dataset(value)
        with self.assertRaisesRegex(ValueError, "columns"):
            build_feature_dataset(pd.DataFrame(columns=["id", "genre"]))
        duplicate_columns = pd.DataFrame([["x", self.first, "rock", "jazz"]], columns=["id", "path", "genre", "genre"])
        with self.assertRaises(ValueError):
            build_feature_dataset(duplicate_columns)
        duplicate_ids = pd.DataFrame([
            {"id": "same", "path": self.first, "genre": "rock"},
            {"id": "same", "path": self.second, "genre": "jazz"},
        ])
        with self.assertRaisesRegex(ValueError, "[Dd]uplicate"):
            build_feature_dataset(duplicate_ids)
        for column, values in (
            ("id", (None, " ", 123)),
            ("genre", (np.nan, "", True)),
            ("path", (None, " ", 123)),
        ):
            for value in values:
                with self.subTest(column=column, value=value):
                    frame = pd.DataFrame([{"id": "0001", "path": self.first, "genre": "rock"}], dtype=object)
                    frame.loc[0, column] = value
                    with self.assertRaisesRegex(ValueError, column):
                        build_feature_dataset(frame)

    def test_invalid_duration_is_not_recorded_as_a_file_failure(self):
        frame = pd.DataFrame([{"id": "0001", "path": self.first, "genre": "rock"}])
        for duration in (0, -1, True, False, float("nan"), float("inf"), "10"):
            with self.subTest(duration=duration):
                with self.assertRaisesRegex(ValueError, "duration"):
                    build_feature_dataset(frame, duration=duration)
                with self.assertRaisesRegex(ValueError, "duration"):
                    build_feature_dataset(frame.iloc[:0], duration=duration)

    def test_duration_is_forwarded_to_audio_extraction(self):
        time = np.arange(2 * 22050) / 22050
        signal = np.sin(2 * np.pi * 440 * time)
        signal[:22050] *= 0.1
        signal[22050:] *= 0.8
        path = self.root / "changing.wav"
        sf.write(path, signal, 22050, subtype="FLOAT")
        frame = pd.DataFrame([{"id": "changing", "path": path, "genre": "rock"}])
        short = build_feature_dataset(frame, duration=0.5)
        full = build_feature_dataset(frame, duration=None)
        rms = feature_names().index("rms_mean")
        self.assertGreater(full["X"][0, rms], short["X"][0, rms] + 0.15)
