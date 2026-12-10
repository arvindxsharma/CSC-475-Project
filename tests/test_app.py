"""Streamlit checks for the genre workflow panels."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from genre.experiments import compare_classifiers, run_scaling_experiment, split_ids


APP = Path(__file__).resolve().parents[1] / "app.py"


class GenrePanelTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        audio = self.root / "audios"
        audio.mkdir()
        (self.root / "id_genres.csv").write_text(
            "id\tgenres\n001\tRock,Pop\n002\tJazz\n003\tRock\n004\tJazz\n005\tJazz\n",
            encoding="utf-8",
        )
        for track_id in ("001", "002", "003", "005"):
            (audio / f"{track_id}.mp3").touch()
        self.app = AppTest.from_file(str(APP), default_timeout=20).run()
        if self.app.checkbox(key="genre_use_precomputed").value:
            self.app.checkbox(key="genre_use_precomputed").uncheck().run()

    def load_fixture(self):
        self.app.text_input(key="genre_root").set_value(str(self.root))
        self.app.button(key="genre_load_dataset").click().run()

    def test_initial_view_has_no_loaded_dataset(self):
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.button(key="genre_load_dataset").label, "Load dataset")
        self.assertEqual(
            self.app.checkbox(key="genre_use_precomputed").label, "Use sample Music4All features"
        )
        self.assertEqual(self.app.number_input(key="genre_top_k").label, "Genres to sample")
        self.assertFalse(self.app.dataframe)
        self.assertNotIn("genre_dataset", self.app.session_state)

    def test_loads_local_metadata_and_keeps_summary_until_refresh(self):
        self.load_fixture()
        self.assertFalse(self.app.exception)
        dataset = self.app.session_state["genre_dataset"]
        self.assertEqual(dataset["id"].tolist(), ["001", "002", "003", "005"])
        self.assertEqual(self.app.session_state["genre_dataset_config"]["root"], str(self.root))
        self.assertEqual(
            self.app.dataframe[0].value.set_index("genre")["tracks"].to_dict(),
            {"jazz": 2, "rock": 2},
        )

        with patch("genre.data.load_music4all", side_effect=AssertionError("Unexpected reload")):
            self.app.run()
        self.assertFalse(self.app.exception)
        self.assertEqual(
            self.app.dataframe[0].value.set_index("genre")["tracks"].to_dict(),
            {"jazz": 2, "rock": 2},
        )
        self.assertIs(self.app.session_state["genre_dataset"], dataset)

        refreshed = AppTest.from_file(str(APP), default_timeout=20).run()
        self.assertFalse(refreshed.exception)
        self.assertFalse(refreshed.dataframe)

    def test_changing_settings_clears_results_until_reload(self):
        self.load_fixture()
        for key in ("genre_features", "genre_baseline", "genre_comparison"):
            self.app.session_state[key] = "old result"

        track_limit = self.app.number_input(key="genre_per_genre_limit")
        self.assertEqual(track_limit.min, 2)
        track_limit.set_value(2).run()

        self.assertFalse(self.app.exception)
        self.assertEqual(
            self.app.dataframe[0].value.set_index("genre")["tracks"].to_dict(),
            {"jazz": 2, "rock": 2},
        )
        self.assertTrue(self.app.button(key="genre_extract_features").disabled)
        for key in (
            "genre_dataset", "genre_dataset_config", "genre_features",
            "genre_baseline", "genre_comparison",
        ):
            self.assertNotIn(key, self.app.session_state)

        self.app.button(key="genre_load_dataset").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(
            self.app.session_state["genre_dataset"]["genre"].value_counts().to_dict(),
            {"jazz": 2, "rock": 2},
        )

    def test_failed_reload_discards_previous_dataset(self):
        self.load_fixture()
        (self.root / "id_genres.csv").unlink()

        self.app.button(key="genre_load_dataset").click().run()

        self.assertFalse(self.app.exception)
        self.assertIn("id_genres.csv", self.app.error[0].value)
        self.assertNotIn("genre_dataset", self.app.session_state)
        self.assertFalse(self.app.dataframe)

    def test_reports_when_no_audio_matches(self):
        (self.root / "id_genres.csv").write_text("id\tgenres\nmissing\tRock\n", encoding="utf-8")

        self.load_fixture()

        self.assertFalse(self.app.exception)
        self.assertIn("matching audio", self.app.warning[0].value)
        self.assertNotIn("genre_dataset", self.app.session_state)

    def test_reports_when_all_available_genres_have_one_track(self):
        (self.root / "id_genres.csv").write_text(
            "id\tgenres\n001\tRock\n002\tJazz\n004\tJazz\n", encoding="utf-8"
        )

        self.load_fixture()

        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        self.assertIn("at least two tracks", self.app.warning[0].value)
        self.assertNotIn("genre_dataset", self.app.session_state)
        self.assertTrue(self.app.button(key="genre_extract_features").disabled)

    def test_extract_button_requires_loaded_dataset(self):
        self.assertTrue(self.app.button(key="genre_extract_features").disabled)
        self.load_fixture()
        self.assertFalse(self.app.button(key="genre_extract_features").disabled)

    def test_extracts_aligned_features_and_clears_stale_results_on_duration_change(self):
        self.load_fixture()
        dataset = self.app.session_state["genre_dataset"]
        features = {
            "X": np.ones((4, 68), dtype=np.float32),
            "ids": dataset["id"].to_numpy(dtype=str),
            "y": dataset["genre"].to_numpy(dtype=str),
            "feature_names": [f"feature_{i}" for i in range(68)],
            "failures": [],
        }
        self.app.number_input(key="genre_feature_duration").set_value(3.0)
        with patch("genre.dataset.build_feature_dataset", return_value=features) as extract:
            self.app.button(key="genre_extract_features").click().run()
            extract.assert_called_once()
            self.assertIs(extract.call_args.args[0], dataset)
            self.assertEqual(extract.call_args.kwargs, {"duration": 3.0})
            self.app.run()
            extract.assert_called_once()

        self.assertFalse(self.app.exception)
        self.assertIs(self.app.session_state["genre_features"]["data"], features)
        self.assertIn("4 tracks", self.app.success[0].value)
        self.assertIn("68 features", self.app.success[0].value)
        self.assertEqual(
            self.app.dataframe[0].value.set_index("genre")["tracks"].to_dict(),
            {"jazz": 2, "rock": 2},
        )
        self.app.session_state["genre_baseline"] = "old baseline"
        self.app.session_state["genre_comparison"] = "old comparison"

        self.app.number_input(key="genre_feature_duration").set_value(5.0).run()

        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.success)
        self.assertIs(self.app.session_state["genre_dataset"], dataset)
        for key in ("genre_features", "genre_baseline", "genre_comparison"):
            self.assertNotIn(key, self.app.session_state)

    def test_reports_failed_tracks_and_preserves_successful_rows(self):
        self.load_fixture()
        dataset = self.app.session_state["genre_dataset"]
        features = {
            "X": np.ones((1, 68), dtype=np.float32),
            "ids": np.array(["001"]),
            "y": np.array(["rock"]),
            "feature_names": [f"feature_{i}" for i in range(68)],
            "failures": [
                {"id": row.id, "path": row.path, "error": "Invalid audio"}
                for row in dataset.iloc[1:].itertuples(index=False)
            ],
        }
        with patch("genre.dataset.build_feature_dataset", return_value=features):
            self.app.button(key="genre_extract_features").click().run()

        self.assertFalse(self.app.exception)
        self.assertIn("3 tracks", self.app.warning[0].value)
        self.assertEqual(self.app.dataframe[1].value["id"].tolist(), ["002", "003", "005"])
        self.assertEqual(self.app.session_state["genre_features"]["data"]["ids"].tolist(), ["001"])

    def test_failed_rebuild_removes_previous_features_and_model_results(self):
        self.load_fixture()
        dataset = self.app.session_state["genre_dataset"]
        self.app.session_state["genre_features"] = {"duration": 10.0}
        self.app.session_state["genre_baseline"] = "old baseline"
        self.app.session_state["genre_comparison"] = "old comparison"
        features = {
            "X": np.empty((0, 68), dtype=np.float32),
            "ids": np.array([], dtype=str),
            "y": np.array([], dtype=str),
            "feature_names": [f"feature_{i}" for i in range(68)],
            "failures": [
                {"id": row.id, "path": row.path, "error": "Invalid audio"}
                for row in dataset.itertuples(index=False)
            ],
        }
        with patch("genre.dataset.build_feature_dataset", return_value=features):
            self.app.button(key="genre_extract_features").click().run()

        self.assertFalse(self.app.exception)
        self.assertIn("No tracks produced usable features", self.app.error[0].value)
        self.assertEqual(len(self.app.dataframe[1].value), 4)
        for key in ("genre_features", "genre_baseline", "genre_comparison"):
            self.assertNotIn(key, self.app.session_state)

    def test_baseline_requires_extracted_features(self):
        self.assertTrue(self.app.button(key="genre_run_baseline").disabled)
        self.load_fixture()
        self.assertTrue(self.app.button(key="genre_run_baseline").disabled)
        self.assertFalse(self.app.metric)

    def test_baseline_uses_stratified_split_and_keeps_it_on_rerun(self):
        self.load_fixture()
        seed = 23
        self.app.number_input(key="genre_seed").set_value(seed)
        self.app.button(key="genre_load_dataset").click().run()
        labels = np.array(["rock"] * 4 + ["jazz"] * 4)
        features = {
            "X": np.array([[7], [8], [9], [10], [-10], [-9], [-8], [-7]], dtype=np.float32),
            "ids": np.array([f"track-{i}" for i in range(8)]),
            "y": labels,
            "feature_names": ["feature"],
            "failures": [],
        }
        with patch("genre.dataset.build_feature_dataset", return_value=features):
            self.app.button(key="genre_extract_features").click().run()

        self.app.button(key="genre_run_baseline").click().run()

        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        baseline = self.app.session_state["genre_baseline"]
        self.assertEqual(baseline["seed"], seed)
        self.assertEqual(baseline["classes"], ["jazz", "rock"])
        train, test = baseline["train_indices"], baseline["test_indices"]
        expected_train, expected_test = split_ids(labels, test_size=0.25, seed=seed)
        np.testing.assert_array_equal(train, expected_train)
        np.testing.assert_array_equal(test, expected_test)
        np.testing.assert_array_equal(baseline["result"]["predictions"], labels[test])
        self.assertEqual(
            {metric.label: metric.value for metric in self.app.metric},
            {"Accuracy": "100.0%", "Macro F1": "1.000"},
        )

        with patch("genre.experiments.run_naive_bayes", side_effect=AssertionError("Unexpected rerun")):
            self.app.run()
        self.assertFalse(self.app.exception)
        self.assertIs(self.app.session_state["genre_baseline"], baseline)

        self.app.number_input(key="genre_feature_duration").set_value(5.0).run()
        self.assertFalse(self.app.metric)
        self.assertNotIn("genre_baseline", self.app.session_state)
        self.assertTrue(self.app.button(key="genre_run_baseline").disabled)

    def test_invalid_split_clears_baseline_and_comparison(self):
        self.load_fixture()
        self.app.session_state["genre_features"] = {
            "duration": 10.0,
            "data": {
                "X": np.ones((4, 1), dtype=np.float32),
                "y": np.array(["jazz", "rock", "rock", "rock"]),
                "failures": [],
            },
        }
        self.app.run()
        self.app.session_state["genre_baseline"] = {"result": "old baseline"}
        self.app.session_state["genre_comparison"] = "old comparison"

        self.app.button(key="genre_run_baseline").click().run()

        self.assertFalse(self.app.exception)
        self.assertIn("Cannot stratify", self.app.error[0].value)
        self.assertFalse(self.app.metric)
        self.assertNotIn("genre_baseline", self.app.session_state)
        self.assertNotIn("genre_comparison", self.app.session_state)

    def test_comparison_waits_for_baseline_and_uses_its_exact_split(self):
        self.assertTrue(self.app.button(key="genre_run_comparison").disabled)
        self.load_fixture()
        self.app.number_input(key="genre_seed").set_value(23)
        self.app.button(key="genre_load_dataset").click().run()
        features = {
            "X": np.array([[-10], [-9], [-8], [-7], [7], [8], [9], [10]], dtype=np.float32),
            "y": np.array(["jazz"] * 4 + ["rock"] * 4),
            "failures": [],
        }
        with patch("genre.dataset.build_feature_dataset", return_value=features):
            self.app.button(key="genre_extract_features").click().run()
        self.assertTrue(self.app.button(key="genre_run_comparison").disabled)
        self.app.button(key="genre_run_baseline").click().run()
        self.assertFalse(self.app.button(key="genre_run_comparison").disabled)

        baseline = self.app.session_state["genre_baseline"]
        train, test = baseline["train_indices"], baseline["test_indices"]
        X, y = features["X"], features["y"]
        with (
            patch("genre.experiments.compare_classifiers", wraps=compare_classifiers) as compare,
            patch("genre.experiments.split_ids", side_effect=AssertionError("Unexpected split")),
        ):
            self.app.button(key="genre_run_comparison").click().run()
            compare.assert_called_once()
            expected_arrays = (X[train], y[train], X[test], y[test])
            for supplied, expected in zip(compare.call_args.args[:4], expected_arrays):
                np.testing.assert_array_equal(supplied, expected)
            self.assertEqual(compare.call_args.args[4], baseline["classes"])
            self.assertEqual(compare.call_args.kwargs, {"seed": 23})
            self.app.run()
            compare.assert_called_once()

        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        metrics = self.app.dataframe[1].value
        self.assertEqual(list(metrics.columns), ["classifier", "accuracy", "macro_f1"])
        self.assertEqual(len(metrics), 5)
        np.testing.assert_array_equal(metrics["accuracy"], np.ones(5))
        comparison = self.app.session_state["genre_comparison"]
        self.assertEqual(list(comparison["cms"]), metrics["classifier"].tolist())
        for name, matrix in comparison["cms"].items():
            np.testing.assert_array_equal(matrix, np.eye(2, dtype=int))
            np.testing.assert_array_equal(comparison["predictions"][name], y[test])
        images = self.app.get("image") or self.app.get("imgs")
        self.assertEqual(len(images), 1)

        self.app.button(key="genre_run_baseline").click().run()
        self.assertNotIn("genre_comparison", self.app.session_state)
        self.assertEqual(len(self.app.dataframe), 1)
        self.assertFalse(self.app.get("image") or self.app.get("imgs"))

    def test_failed_comparison_clears_previous_results(self):
        self.load_fixture()
        features = {
            "X": np.array([[-3], [-2], [-1], [1], [2], [3]], dtype=np.float32),
            "y": np.array(["jazz"] * 3 + ["rock"] * 3),
            "failures": [],
        }
        with patch("genre.dataset.build_feature_dataset", return_value=features):
            self.app.button(key="genre_extract_features").click().run()
        self.app.button(key="genre_run_baseline").click().run()
        self.assertIn("genre_baseline", self.app.session_state)
        self.app.session_state["genre_comparison"] = "old comparison"

        self.app.button(key="genre_run_comparison").click().run()

        self.assertFalse(self.app.exception)
        self.assertIn("k-NN", self.app.error[0].value)
        self.assertIn("Increase tracks per genre", self.app.error[0].value)
        self.assertIn("genre_baseline", self.app.session_state)
        self.assertNotIn("genre_comparison", self.app.session_state)
        self.assertEqual(len(self.app.dataframe), 1)
        self.assertFalse(self.app.get("image") or self.app.get("imgs"))


    def test_precomputed_music4all_runs_all_models_without_local_audio(self):
        missing = self.root / "not-installed"
        self.app.text_input(key="genre_root").set_value(str(missing)).run()
        self.app.checkbox(key="genre_use_precomputed").check().run()
        self.assertTrue(self.app.text_input(key="genre_root").disabled)
        self.assertFalse(self.app.button(key="genre_load_dataset").disabled)
        self.assertTrue(self.app.button(key="genre_run_baseline").disabled)

        with (
            patch("genre.data.load_music4all", side_effect=AssertionError("Read raw dataset")),
            patch("genre.dataset.build_feature_dataset", side_effect=AssertionError("Read audio")),
        ):
            self.app.button(key="genre_load_dataset").click().run()
            self.assertFalse(self.app.exception)
            self.assertFalse(self.app.error)
            self.assertFalse(self.app.button(key="genre_run_baseline").disabled)
            self.assertEqual(
                self.app.dataframe[0].value.set_index("genre")["tracks"].to_dict(),
                {"electronic": 20, "pop": 20, "rock": 20},
            )
            features = self.app.session_state["genre_features"]
            self.assertEqual(features["data"]["X"].shape, (60, 68))
            self.assertEqual(features["duration"], 10.0)
            self.assertNotIn("genre_dataset", self.app.session_state)

            self.app.button(key="genre_run_baseline").click().run()
            self.app.button(key="genre_run_comparison").click().run()
            self.assertFalse(self.app.exception)
            self.assertFalse(self.app.error)
            baseline = self.app.session_state["genre_baseline"]
            self.assertEqual(len(baseline["train_indices"]), 45)
            self.assertEqual(len(baseline["test_indices"]), 15)
            self.assertEqual(len(self.app.dataframe[1].value), 5)

        self.app.checkbox(key="genre_use_precomputed").uncheck().run()
        self.assertEqual(
            self.app.dataframe[0].value.set_index("genre")["tracks"].to_dict(),
            {"electronic": 20, "pop": 20, "rock": 20},
        )
        self.assertTrue(self.app.button(key="genre_run_baseline").disabled)
        for key in ("genre_features", "genre_baseline", "genre_comparison"):
            self.assertNotIn(key, self.app.session_state)

    def test_precomputed_load_failure_clears_previous_results(self):
        self.app.checkbox(key="genre_use_precomputed").check().run()
        self.app.button(key="genre_load_dataset").click().run()
        self.assertIn("genre_features", self.app.session_state)

        with patch("genre.dataset.load_feature_dataset", side_effect=ValueError("Invalid archive")):
            self.app.button(key="genre_load_dataset").click().run()

        self.assertFalse(self.app.exception)
        self.assertIn("Invalid archive", self.app.error[0].value)
        self.assertTrue(self.app.button(key="genre_run_baseline").disabled)
        self.assertNotIn("genre_features", self.app.session_state)


    def test_local_sampling_excludes_single_track_genres_before_sampling(self):
        root = self.root
        rows = ["id\tgenres"]
        for label, count in (("blues", 1), ("jazz", 2), ("rock", 8)):
            for index in range(count):
                track_id = f"{label}-{index}"
                rows.append(f"{track_id}\t{label}")
                (root / "audios" / f"{track_id}.mp3").touch()
        rows.append("no-audio\tblues")
        (root / "id_genres.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        self.app.number_input(key="genre_top_k").set_value(1)
        self.app.number_input(key="genre_per_genre_limit").set_value(3)
        for seed, genre, tracks in ((1, "jazz", 2), (0, "rock", 3), (1, "jazz", 2)):
            self.app.number_input(key="genre_seed").set_value(seed)
            self.load_fixture()
            self.assertFalse(self.app.exception)
            self.assertFalse(self.app.error)
            frame = self.app.session_state["genre_dataset"]
            self.assertEqual(frame["genre"].tolist(), [genre] * tracks)
            self.assertEqual(
                self.app.dataframe[0].value.set_index("genre")["tracks"].to_dict(), {genre: tracks}
            )

        self.app.number_input(key="genre_seed").set_value(2).run()
        self.assertEqual(
            self.app.dataframe[0].value.set_index("genre")["tracks"].to_dict(), {"jazz": 2}
        )
        self.assertNotIn("genre_dataset", self.app.session_state)

    def test_scaling_uses_baseline_split_and_keeps_results_on_rerun(self):
        self.assertTrue(self.app.button(key="genre_run_scaling").disabled)
        self.app.checkbox(key="genre_use_precomputed").check().run()
        self.app.button(key="genre_load_dataset").click().run()
        self.assertTrue(self.app.button(key="genre_run_scaling").disabled)
        self.app.button(key="genre_run_baseline").click().run()
        self.assertFalse(self.app.button(key="genre_run_scaling").disabled)
        baseline = self.app.session_state["genre_baseline"]
        data = self.app.session_state["genre_features"]["data"]
        train, test = baseline["train_indices"], baseline["test_indices"]

        with (
            patch("genre.experiments.run_scaling_experiment", wraps=run_scaling_experiment) as scale,
            patch("genre.experiments.split_ids", side_effect=AssertionError("Unexpected split")),
        ):
            self.app.button(key="genre_run_scaling").click().run(timeout=60)
            scale.assert_called_once()
            expected = (data["X"][train], data["y"][train], data["X"][test], data["y"][test])
            for supplied, expected_array in zip(scale.call_args.args[:4], expected):
                np.testing.assert_array_equal(supplied, expected_array)
            self.assertEqual(scale.call_args.args[4], baseline["classes"])
            self.assertEqual(scale.call_args.kwargs, {"seed": baseline["seed"]})
            self.app.run()
            scale.assert_called_once()

        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        html = self.app.get("html")[0].proto.body
        self.assertLess(html.index('scope="col">Training fraction'), html.index('scope="col">Classifier'))
        self.assertEqual(html.count('scope="rowgroup" rowspan="5"'), 4)
        for percent in ("10%", "25%", "50%", "100%"):
            self.assertEqual(html.count(f'>{percent}</th>'), 1)
        self.assertEqual(html.count('scope="row">'), 20)
        self.assertIn("Need at least 5 training tracks", html)

        table = self.app.session_state["genre_scaling"]["metrics"]
        self.assertEqual(len(table), 20)
        self.assertEqual(table["fraction"].unique().tolist(), [0.1, 0.25, 0.5, 1.0])
        self.assertEqual(table["n_test"].unique().tolist(), [15])
        skipped = table[table["error"].notna()]
        self.assertEqual(skipped["classifier"].tolist(), ["k-NN (k=5)"])
        self.assertIn("5 training tracks", skipped["error"].iloc[0])

        self.app.button(key="genre_run_baseline").click().run()
        self.assertEqual(len(self.app.dataframe), 1)
        self.assertFalse(self.app.get("html"))
        self.assertNotIn("genre_scaling", self.app.session_state)

    def test_failed_scaling_retry_clears_previous_results(self):
        self.app.checkbox(key="genre_use_precomputed").check().run()
        self.app.button(key="genre_load_dataset").click().run()
        self.app.button(key="genre_run_baseline").click().run()

        metrics = pd.DataFrame([{
            "classifier": "Naive Bayes", "fraction": 1.0, "n_train": 45, "n_test": 15,
            "accuracy": 0.8, "macro_f1": 0.8, "train_s": 0.02, "predict_s": 0.003,
            "predict_ms_per_track": 0.2, "error": None,
        }])
        with patch("genre.experiments.run_scaling_experiment", return_value=metrics):
            self.app.button(key="genre_run_scaling").click().run()
        self.assertFalse(self.app.exception)
        self.assertIn("genre_scaling", self.app.session_state)

        with patch("genre.experiments.run_scaling_experiment", side_effect=ValueError("Invalid run")):
            self.app.button(key="genre_run_scaling").click().run()

        self.assertFalse(self.app.exception)
        self.assertIn("Invalid run", self.app.error[0].value)
        self.assertEqual(len(self.app.dataframe), 1)
        self.assertIn("genre_baseline", self.app.session_state)
        self.assertNotIn("genre_scaling", self.app.session_state)

    def test_augmentation_requires_local_audio_and_reuses_the_baseline_split(self):
        self.assertTrue(self.app.button(key="genre_run_augmentation").disabled)
        self.app.checkbox(key="genre_use_precomputed").check().run()
        self.app.button(key="genre_load_dataset").click().run()
        self.app.button(key="genre_run_baseline").click().run()
        self.assertTrue(self.app.button(key="genre_run_augmentation").disabled)
        self.assertTrue(any("local Music4All audio" in item.value for item in self.app.caption))

        ids = ["001", "002", "003", "005", "006", "007", "008", "009"]
        labels = ["rock", "jazz", "rock", "jazz"] * 2
        (self.root / "id_genres.csv").write_text(
            "id\tgenres\n" + "".join(f"{track_id}\t{label}\n" for track_id, label in zip(ids, labels)),
            encoding="utf-8",
        )
        for track_id in ids[4:]:
            (self.root / "audios" / f"{track_id}.mp3").touch()
        self.app.checkbox(key="genre_use_precomputed").uncheck().run()
        self.load_fixture()
        data = {
            "X": np.arange(8, dtype=np.float32).reshape(-1, 1),
            "y": np.array(labels),
            "ids": np.array(ids),
            "failures": [],
        }
        self.app.number_input(key="genre_feature_duration").set_value(2.5).run()
        with patch("genre.dataset.build_feature_dataset", return_value=data):
            self.app.button(key="genre_extract_features").click().run()
        self.assertTrue(self.app.button(key="genre_run_augmentation").disabled)
        self.app.button(key="genre_run_baseline").click().run()
        self.assertFalse(self.app.button(key="genre_run_augmentation").disabled)
        baseline = self.app.session_state["genre_baseline"]
        train, test = baseline["train_indices"], baseline["test_indices"]
        variants = {"failures": [{
            "id": ids[train[0]], "path": "audio.mp3", "transform": "time_0.9", "error": "Failed",
        }]}
        metrics = pd.DataFrame({
            "augmentation": ["none", "pitch", "time", "pitch+time"],
            "classifier": ["Naive Bayes"] * 4,
            "n_test": [len(test)] * 4,
        })

        with (
            patch("genre.dataset.build_augmented_features", return_value=variants) as build,
            patch("genre.experiments.run_augmentation_experiment", return_value=metrics) as compare,
            patch("genre.experiments.split_ids", side_effect=AssertionError("Unexpected split")),
        ):
            self.app.button(key="genre_run_augmentation").click().run()
            build.assert_called_once()
            self.assertIs(build.call_args.args[0], self.app.session_state["genre_dataset"])
            np.testing.assert_array_equal(build.call_args.args[1], data["ids"][train])
            self.assertEqual(build.call_args.kwargs, {"duration": 2.5})
            compare.assert_called_once()
            for actual, expected in zip(compare.call_args.args[:4], (
                data["X"][train], data["y"][train], data["X"][test], data["y"][test],
            )):
                np.testing.assert_array_equal(actual, expected)
            self.assertEqual(compare.call_args.args[4], baseline["classes"])
            self.assertIs(compare.call_args.args[5], variants)
            np.testing.assert_array_equal(compare.call_args.kwargs["train_ids"], data["ids"][train])
            np.testing.assert_array_equal(compare.call_args.kwargs["test_ids"], data["ids"][test])
            self.assertEqual(compare.call_args.kwargs["seed"], baseline["seed"])
            self.app.run()
            build.assert_called_once()
            compare.assert_called_once()

        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        self.assertEqual(
            self.app.dataframe[1].value["augmentation"].tolist(),
            ["Original only", "Pitch shift", "Time stretch", "Pitch shift + time stretch"],
        )
        self.assertEqual(self.app.dataframe[2].value["transform"].tolist(), ["time_0.9"])
        self.assertIn("Failed audio loads or transformations: 1", self.app.warning[0].value)

        with patch("genre.dataset.build_augmented_features", side_effect=ValueError("Invalid tracks")):
            self.app.button(key="genre_run_augmentation").click().run()
        self.assertFalse(self.app.exception)
        self.assertIn("Invalid tracks", self.app.error[0].value)
        self.assertNotIn("genre_augmentation", self.app.session_state)
        self.assertEqual(len(self.app.dataframe), 1)

        with (
            patch("genre.dataset.build_augmented_features", return_value=variants),
            patch("genre.experiments.run_augmentation_experiment", return_value=metrics),
        ):
            self.app.button(key="genre_run_augmentation").click().run()
        self.assertIn("genre_augmentation", self.app.session_state)
        self.app.number_input(key="genre_feature_duration").set_value(5.0).run()
        self.assertTrue(self.app.button(key="genre_run_augmentation").disabled)
        self.assertNotIn("genre_augmentation", self.app.session_state)
        self.assertEqual(len(self.app.dataframe), 1)
