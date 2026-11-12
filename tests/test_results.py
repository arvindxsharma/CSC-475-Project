"""Tests for exporting reproducible genre experiment results."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from genre.results import save_experiment_results


class SaveExperimentResultsTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name) / "nested" / "experiment"
        self.inputs = {
            "metrics": pd.DataFrame({
                "classifier": ["Second", "First"],
                "accuracy": [2 / 3, 2 / 3],
                "macro_f1": [2 / 3, 0.4],
            }),
            "cms": {
                "First": np.array([[0, 1], [0, 2]]),
                "Second": np.array([[1, 0], [1, 1]]),
            },
            "predictions": {
                "First": np.array(["jazz", "jazz", "jazz"], dtype=object),
                "Second": np.array(["rock", "rock", "jazz"]),
            },
            "classes": ["rock", "jazz"],
            "train_ids": ["001", "NA"],
            "test_ids": ["007", "caf\u00e9", "000"],
            "config": {"seed": 7, "data": {"name": "Music4All", "duration": 10.0}},
        }

    def test_writes_four_aligned_files_in_metrics_order(self):
        result = save_experiment_results(self.output, **self.inputs)

        self.assertEqual(result, self.output.resolve())
        self.assertEqual(
            {path.name for path in result.iterdir()},
            {"classifier_comparison.csv", "confusion_matrices.npz",
             "confusion_matrices.png", "summary.json"},
        )
        csv = pd.read_csv(result / "classifier_comparison.csv")
        pd.testing.assert_frame_equal(csv, self.inputs["metrics"])
        with np.load(result / "confusion_matrices.npz", allow_pickle=False) as archive:
            self.assertEqual(
                set(archive.files),
                {"classifiers", "classes", "confusion_matrices", "predictions"},
            )
            np.testing.assert_array_equal(archive["classifiers"], ["Second", "First"])
            np.testing.assert_array_equal(archive["classes"], ["rock", "jazz"])
            np.testing.assert_array_equal(
                archive["confusion_matrices"], [[[1, 0], [1, 1]], [[0, 1], [0, 2]]]
            )
            np.testing.assert_array_equal(
                archive["predictions"], [["rock", "rock", "jazz"], ["jazz"] * 3]
            )
            self.assertEqual(archive["predictions"].dtype.kind, "U")

        manifest = json.loads((result / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["classifiers"], ["Second", "First"])
        for key in ("classes", "train_ids", "test_ids", "config"):
            self.assertEqual(manifest[key], self.inputs[key])
        files = ("classifier_comparison.csv", "confusion_matrices.npz", "confusion_matrices.png")
        self.assertEqual(
            manifest["sha256"],
            {name: hashlib.sha256((result / name).read_bytes()).hexdigest() for name in files},
        )
        self.assertTrue((result / "confusion_matrices.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_rejects_invalid_inputs_before_creating_output(self):
        for changes, message in (
            ({"train_ids": ["007"]}, "disjoint"),
            ({"predictions": {"First": ["jazz"] * 3}}, "classifiers"),
            ({"predictions": {"First": ["jazz"] * 3, "Second": ["rock"]}}, "predictions"),
            ({"cms": {"First": [[0, 1], [0, 2]], "Second": [[2, 0], [1, 0]]}}, "predictions"),
            ({"config": {"seed": float("nan")}}, "config"),
        ):
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(ValueError, message):
                    save_experiment_results(self.output, **(self.inputs | changes))
                self.assertFalse(self.output.exists())

    def test_failed_render_preserves_prior_results_and_allows_retry(self):
        save_experiment_results(self.output, **self.inputs)
        unrelated = self.output / "notes.txt"
        unrelated.write_text("keep me", encoding="utf-8")
        original = {path.name: path.read_bytes() for path in self.output.iterdir()}
        updated = self.inputs | {"config": {"seed": 19}}

        with patch("genre.results.confusion_grid", side_effect=RuntimeError("render failed")):
            with self.assertRaisesRegex(RuntimeError, "render failed"):
                save_experiment_results(self.output, **updated)
        self.assertEqual(
            {path.name: path.read_bytes() for path in self.output.iterdir()}, original
        )

        save_experiment_results(self.output, **updated)
        manifest = json.loads((self.output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["config"], {"seed": 19})
        self.assertEqual(unrelated.read_text(encoding="utf-8"), "keep me")
        self.assertEqual(list(self.output.parent.iterdir()), [self.output])
