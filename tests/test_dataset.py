"""Test feature/ID/label alignment with real audio files and failed tracks."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
import soundfile as sf

from genre import dataset as dataset_module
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


class FeatureDatasetSaveTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.path = self.root / "features.npz"
        self.path.write_bytes(b"existing-cache")
        self.dataset = {
            "X": np.arange(136, dtype=np.float32).reshape(2, 68) / 100,
            "ids": np.array(["0002", "0001"]),
            "y": np.array(["재즈", "rock"]),
            "feature_names": feature_names(),
            "failures": [{"id": "bad", "path": "missing.wav", "error": "파일 없음"}],
        }

    def test_saves_complete_archive_without_pickle_and_supports_overwrite(self):
        path = self.root / "nested" / "cache.NPZ"
        original = copy.deepcopy(self.dataset)
        result = dataset_module.save_feature_dataset(self.dataset, str(path))
        self.assertEqual(result, path.resolve())
        with np.load(path, allow_pickle=False) as stored:
            np.testing.assert_array_equal(stored["X"], original["X"])
            self.assertEqual(stored["X"].dtype, np.dtype("float32"))
            np.testing.assert_array_equal(stored["ids"], ["0002", "0001"])
            np.testing.assert_array_equal(stored["y"], ["재즈", "rock"])
            self.assertEqual(stored["feature_names"].tolist(), feature_names())
            self.assertEqual(stored["failures"].shape, ())
            self.assertEqual(json.loads(stored["failures"].item()), original["failures"])
        np.testing.assert_array_equal(self.dataset["X"], original["X"])
        np.testing.assert_array_equal(self.dataset["ids"], original["ids"])
        self.assertEqual(self.dataset["failures"], original["failures"])
        changed = copy.deepcopy(self.dataset)
        changed["X"][0, 0] = 99
        dataset_module.save_feature_dataset(changed, path)
        with np.load(path, allow_pickle=False) as stored:
            self.assertEqual(stored["X"][0, 0], 99)
        self.assertEqual(set(path.parent.iterdir()), {path})

    def test_saves_empty_success_arrays_with_failure_records(self):
        data = copy.deepcopy(self.dataset)
        data["X"] = np.empty((0, 68), dtype=np.float32)
        data["ids"] = np.array([], dtype=str)
        data["y"] = np.array([], dtype=str)
        dataset_module.save_feature_dataset(data, self.path)
        with np.load(self.path, allow_pickle=False) as stored:
            self.assertEqual(stored["X"].shape, (0, 68))
            self.assertEqual(stored["X"].dtype, np.dtype("float32"))
            self.assertEqual(stored["ids"].shape, (0,))
            self.assertEqual(stored["ids"].dtype.kind, "U")
            self.assertEqual(stored["y"].dtype.kind, "U")
            self.assertEqual(len(stored["feature_names"]), 68)
            self.assertEqual(json.loads(stored["failures"].item()), data["failures"])

    def test_missing_fields_do_not_modify_existing_file(self):
        for key in self.dataset:
            with self.subTest(key=key):
                data = copy.deepcopy(self.dataset)
                del data[key]
                with self.assertRaises(ValueError):
                    dataset_module.save_feature_dataset(data, self.path)
                self.assertEqual(self.path.read_bytes(), b"existing-cache")
        with self.assertRaises(TypeError):
            dataset_module.save_feature_dataset(None, self.path)

    def test_invalid_array_shapes_dtypes_and_values_are_rejected(self):
        invalid = [
            ("X", np.zeros(68, dtype=np.float32)),
            ("X", np.zeros((2, 67), dtype=np.float32)),
            ("X", np.zeros((1, 68), dtype=np.float32)),
            ("X", np.zeros((2, 68), dtype=np.float64)),
            ("X", np.full((2, 68), np.nan, dtype=np.float32)),
            ("X", np.full((2, 68), np.inf, dtype=np.float32)),
            ("ids", np.array([1, 2])),
            ("ids", np.array(["a", "b"], dtype=object)),
            ("ids", np.array([["a", "b"]])),
            ("y", np.array(["rock"])),
            ("y", np.array(["rock", "jazz"], dtype=object)),
        ]
        for key, value in invalid:
            with self.subTest(key=key, shape=value.shape, dtype=value.dtype):
                data = copy.deepcopy(self.dataset)
                data[key] = value
                with self.assertRaises(ValueError):
                    dataset_module.save_feature_dataset(data, self.path)
                self.assertEqual(self.path.read_bytes(), b"existing-cache")

    def test_invalid_identifiers_and_feature_names_are_rejected(self):
        invalid = [
            ("ids", np.array(["same", "same"])),
            ("ids", np.array([" ", "valid"])),
            ("y", np.array(["rock", ""])),
            ("feature_names", ["same"] * 68),
            ("feature_names", list(range(68))),
            ("feature_names", feature_names()[:-1]),
            ("ids", ["0002", 1]),
            ("y", ["rock", 1]),
            ("feature_names", [123] + feature_names()[1:]),
        ]
        for key, value in invalid:
            with self.subTest(key=key):
                data = copy.deepcopy(self.dataset)
                data[key] = value
                with self.assertRaises(ValueError):
                    dataset_module.save_feature_dataset(data, self.path)
                self.assertEqual(self.path.read_bytes(), b"existing-cache")

    def test_invalid_failure_records_are_rejected_before_writing(self):
        invalid = (
            {}, ["bad"], [{"id": "x", "path": "x.wav"}],
            [{"id": 1, "path": "x.wav", "error": "bad"}],
            [{"id": "x", "path": Path("x.wav"), "error": "bad"}],
            [{"id": "x", "path": "x.wav", "error": None}],
            [{"id": "x", "path": "x.wav", "error": "bad", "detail": object()}],
        )
        for failures in invalid:
            with self.subTest(failures=repr(failures)):
                data = copy.deepcopy(self.dataset)
                data["failures"] = failures
                with self.assertRaises(ValueError):
                    dataset_module.save_feature_dataset(data, self.path)
                self.assertEqual(self.path.read_bytes(), b"existing-cache")

    def test_invalid_suffix_is_rejected_without_creating_directories(self):
        for filename in ("features", "features.csv"):
            with self.subTest(filename=filename):
                path = self.root / "uncreated" / filename
                with self.assertRaisesRegex(ValueError, "npz"):
                    dataset_module.save_feature_dataset(self.dataset, path)
                self.assertFalse(path.parent.exists())

    def test_write_and_replace_failures_preserve_existing_file_and_cleanup(self):
        def partial_write(file, **arrays):
            file.write(b"partial-data")
            raise OSError("disk full")

        for target, effect in (
            ("genre.dataset.np.savez_compressed", partial_write),
            ("genre.dataset.os.replace", PermissionError("replace denied")),
        ):
            with self.subTest(target=target):
                with patch(target, side_effect=effect):
                    with self.assertRaises(OSError):
                        dataset_module.save_feature_dataset(self.dataset, self.path)
                self.assertEqual(self.path.read_bytes(), b"existing-cache")
                self.assertEqual(set(self.root.iterdir()), {self.path})
