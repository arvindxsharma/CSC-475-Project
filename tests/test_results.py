"""Tests for saving and loading genre experiment results."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from genre.results import load_experiment_results, save_experiment_results


class ExperimentResultsTests(unittest.TestCase):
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

    def test_load_restores_order_strings_and_exact_scores(self):
        metrics = self.inputs["metrics"].assign(classifier=["NA", "001"])
        matrices = dict(zip(["001", "NA"], self.inputs["cms"].values()))
        predictions = dict(zip(["001", "NA"], self.inputs["predictions"].values()))
        output = save_experiment_results(
            self.output, **(self.inputs | {
                "metrics": metrics, "cms": matrices, "predictions": predictions,
            })
        )

        result = load_experiment_results(output)

        pd.testing.assert_frame_equal(result["metrics"], metrics, check_exact=True)
        self.assertEqual(list(result["cms"]), ["NA", "001"])
        self.assertEqual(list(result["predictions"]), ["NA", "001"])
        for name in matrices:
            np.testing.assert_array_equal(result["cms"][name], matrices[name])
            np.testing.assert_array_equal(result["predictions"][name], predictions[name])
        for key in ("classes", "train_ids", "test_ids", "config"):
            self.assertEqual(result[key], self.inputs[key])
        self.assertEqual(result["png_bytes"], (output / "confusion_matrices.png").read_bytes())

    def test_load_names_a_missing_artifact(self):
        output = save_experiment_results(self.output, **self.inputs)
        (output / "confusion_matrices.npz").unlink()

        with self.assertRaises(FileNotFoundError) as caught:
            load_experiment_results(output)
        self.assertEqual(Path(caught.exception.filename).name, "confusion_matrices.npz")

    def test_load_rejects_tampered_artifacts(self):
        output = save_experiment_results(self.output, **self.inputs)
        for filename in ("classifier_comparison.csv", "confusion_matrices.npz", "confusion_matrices.png"):
            with self.subTest(filename=filename):
                artifact = output / filename
                original = artifact.read_bytes()
                artifact.write_bytes(original + b"modified")
                with self.assertRaisesRegex(ValueError, filename + ".*checksum"):
                    load_experiment_results(output)
                artifact.write_bytes(original)

    def test_load_rejects_invalid_summary(self):
        output = save_experiment_results(self.output, **self.inputs)
        summary_path = output / "summary.json"
        original = json.loads(summary_path.read_text(encoding="utf-8"))
        for changes in (
            {"schema_version": True},
            {"classes": ["rock", "rock"]},
            {"train_ids": ["007"]},
            {"config": {"seed": float("inf")}},
            {"sha256": {}},
        ):
            with self.subTest(changes=changes):
                summary_path.write_text(json.dumps(original | changes), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "summary.json"):
                    load_experiment_results(output)

    def test_load_rejects_invalid_archive_even_when_checksum_matches(self):
        output = save_experiment_results(self.output, **self.inputs)
        archive_path = output / "confusion_matrices.npz"
        summary_path = output / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        with np.load(archive_path, allow_pickle=False) as archive:
            fields = {name: archive[name] for name in archive.files}

        for replacement in (
            {"classes": fields["classes"][::-1]},
            {"predictions": fields["predictions"][:, :1]},
            {"predictions": fields["predictions"].astype(object)},
        ):
            with self.subTest(replacement=replacement):
                np.savez_compressed(archive_path, **(fields | replacement))
                summary["sha256"][archive_path.name] = hashlib.sha256(
                    archive_path.read_bytes()
                ).hexdigest()
                summary_path.write_text(json.dumps(summary), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "confusion_matrices.npz"):
                    load_experiment_results(output)
