"""Tests for the genre classification experiment setup."""

import unittest
from unittest.mock import Mock, call, patch

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from genre import experiments
from genre.experiments import (
    build_naive_bayes,
    compare_classifiers,
    evaluate_predictions,
    get_classifiers,
    run_naive_bayes,
    split_ids,
)


class SplitIdsTests(unittest.TestCase):
    def test_default_split_partitions_indices_and_preserves_genre_proportions(self):
        labels = np.repeat(["jazz", "pop", "rock"], [8, 12, 20])

        train, test = split_ids(labels)

        self.assertEqual(train.size, 30)
        self.assertEqual(test.size, 10)
        self.assertEqual(np.intersect1d(train, test).size, 0)
        np.testing.assert_array_equal(
            np.sort(np.concatenate((train, test))), np.arange(labels.size)
        )
        np.testing.assert_array_equal(np.unique(labels[train], return_counts=True)[1], [6, 9, 15])
        np.testing.assert_array_equal(np.unique(labels[test], return_counts=True)[1], [2, 3, 5])

    def test_same_seed_reproduces_split(self):
        labels = ["rock"] * 12 + ["jazz"] * 12

        train, test = split_ids(labels, test_size=0.5, seed=42)
        repeated_train, repeated_test = split_ids(labels, test_size=0.5, seed=42)
        different_train, different_test = split_ids(labels, test_size=0.5, seed=7)

        self.assertEqual(len(train), 12)
        self.assertEqual(len(test), 12)
        np.testing.assert_array_equal(train, repeated_train)
        np.testing.assert_array_equal(test, repeated_test)
        self.assertNotEqual(set(train), set(different_train))
        self.assertNotEqual(set(test), set(different_test))

    def test_default_test_count_rounds_up(self):
        labels = ["rock"] * 5 + ["jazz"] * 4

        train, test = split_ids(labels)

        self.assertEqual(len(train), 6)
        self.assertEqual(len(test), 3)

    def test_requires_one_label_per_track(self):
        labels = np.repeat([["rock"], ["jazz"]], 8, axis=0)

        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            split_ids(labels)

    def test_rejects_a_genre_with_one_track(self):
        labels = ["rock"] * 7 + ["jazz"]

        with self.assertRaisesRegex(ValueError, "at least 2|minimum.*2|too few"):
            split_ids(labels)

    def test_rejects_split_with_fewer_test_slots_than_genres(self):
        labels = ["rock"] * 4 + ["jazz"] * 4 + ["pop"] * 4

        with self.assertRaisesRegex(ValueError, "test_size"):
            split_ids(labels, test_size=2)

    def test_rejects_split_when_rounding_leaves_rare_genre_out_of_test(self):
        labels = ["rock"] * 38 + ["jazz"] * 2

        with self.assertRaisesRegex(ValueError, "test: .*jazz"):
            split_ids(labels, test_size=0.2)



class BuildNaiveBayesTests(unittest.TestCase):
    def test_creates_fresh_unfitted_pipeline(self):
        first = build_naive_bayes()
        second = build_naive_bayes()

        self.assertIsInstance(first, Pipeline)
        self.assertIsInstance(second, Pipeline)
        first_scaler, first_classifier = [step for _, step in first.steps]
        second_scaler, second_classifier = [step for _, step in second.steps]
        self.assertIsInstance(first_scaler, StandardScaler)
        self.assertIsInstance(first_classifier, GaussianNB)
        self.assertIsNot(first_scaler, second_scaler)
        self.assertIsNot(first_classifier, second_classifier)
        self.assertFalse(hasattr(second_scaler, "mean_"))
        self.assertFalse(hasattr(second_classifier, "classes_"))

    def test_predict_preserves_training_only_scaler_statistics(self):
        model = build_naive_bayes()
        train = np.array([[0.0, 100.0], [2.0, 102.0], [8.0, 108.0], [10.0, 110.0]])
        labels = ["jazz", "jazz", "rock", "rock"]
        test = np.array([[-5.0, 95.0], [30.0, 130.0]])

        model.fit(train, labels)
        predictions = model.predict(test)

        np.testing.assert_array_equal(predictions, ["jazz", "rock"])
        scaler = model.steps[0][1]
        np.testing.assert_allclose(scaler.mean_, train.mean(axis=0))
        self.assertEqual(scaler.n_samples_seen_, len(train))


class EvaluatePredictionsTests(unittest.TestCase):
    def test_returns_metrics_in_declared_class_order(self):
        actual = ["jazz", "rock", "rock", "jazz"]
        predicted = ["jazz", "rock", "jazz", "jazz"]
        classes = ["rock", "jazz", "pop"]

        result = evaluate_predictions(actual, predicted, classes)

        self.assertEqual(
            set(result), {"accuracy", "macro_f1", "confusion_matrix", "predictions"}
        )
        self.assertAlmostEqual(result["accuracy"], 0.75)
        self.assertAlmostEqual(result["macro_f1"], 22 / 45)
        np.testing.assert_array_equal(
            result["confusion_matrix"], [[1, 1, 0], [0, 2, 0], [0, 0, 0]]
        )
        self.assertEqual(result["confusion_matrix"].sum(), len(actual))
        np.testing.assert_array_equal(result["predictions"], predicted)

    def test_rejects_unknown_genres_in_actual_or_predicted_labels(self):
        for actual, predicted in [(["pop"], ["rock"]), (["rock"], ["pop"])]:
            with self.subTest(actual=actual, predicted=predicted):
                with self.assertRaisesRegex(ValueError, "classes.*pop"):
                    evaluate_predictions(actual, predicted, ["jazz", "rock"])

    def test_requires_nonempty_unique_class_sequence(self):
        for classes in ([], ["rock", "rock"], "rock"):
            with self.subTest(classes=classes):
                with self.assertRaisesRegex(ValueError, "classes"):
                    evaluate_predictions(["rock"], ["rock"], classes)

    def test_requires_nonempty_aligned_one_dimensional_labels(self):
        for actual, predicted in [([], []), (["rock"], []), ([["rock"]], ["rock"])]:
            with self.subTest(actual=actual, predicted=predicted):
                with self.assertRaisesRegex(ValueError, "y_true and y_pred"):
                    evaluate_predictions(actual, predicted, ["rock"])


class RunNaiveBayesTests(unittest.TestCase):
    def test_fits_training_data_and_scores_held_out_tracks(self):
        train = np.array([[0.0, 100.0], [2.0, 102.0], [8.0, 108.0], [10.0, 110.0]])
        train_labels = ["jazz", "jazz", "rock", "rock"]
        test = np.array([[1.0, 101.0], [9.0, 109.0], [1.5, 101.5]])
        test_labels = ["jazz", "rock", "rock"]
        classes = ["rock", "jazz"]

        result = run_naive_bayes(train, train_labels, test, test_labels, classes)

        self.assertEqual(
            set(result), {"accuracy", "macro_f1", "confusion_matrix", "predictions"}
        )
        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        self.assertAlmostEqual(result["macro_f1"], 2 / 3)
        np.testing.assert_array_equal(result["predictions"], ["jazz", "rock", "jazz"])
        np.testing.assert_array_equal(result["confusion_matrix"], [[1, 1], [0, 1]])


class GetClassifiersTests(unittest.TestCase):
    def test_returns_five_configured_pipelines_in_comparison_order(self):
        expected = {
            "Naive Bayes": (GaussianNB, {}),
            "Logistic Regression": (LogisticRegression, {"max_iter": 2000}),
            "k-NN (k=5)": (KNeighborsClassifier, {"n_neighbors": 5}),
            "SVM (RBF)": (SVC, {"kernel": "rbf"}),
            "Random Forest": (
                RandomForestClassifier, {"n_estimators": 200, "random_state": 23}
            ),
        }

        models = get_classifiers(seed=23)

        self.assertEqual(list(models), list(expected))
        for name, (estimator_type, parameters) in expected.items():
            with self.subTest(model=name):
                model = models[name]
                self.assertIsInstance(model, Pipeline)
                (_, scaler), (_, estimator) = model.steps
                self.assertIsInstance(scaler, StandardScaler)
                self.assertIsInstance(estimator, estimator_type)
                for parameter, value in parameters.items():
                    self.assertEqual(estimator.get_params()[parameter], value)

    def test_models_fit_and_predict_without_sharing_fitted_state(self):
        models = get_classifiers()
        fresh_models = get_classifiers()
        train = np.array([[-10.0], [-9.0], [-8.0], [-7.0], [7.0], [8.0], [9.0], [10.0]])
        labels = ["jazz"] * 4 + ["rock"] * 4
        test = np.array([[-8.5], [8.5]])

        for name, model in models.items():
            with self.subTest(model=name):
                self.assertFalse(hasattr(model.steps[0][1], "mean_"))
                model.fit(train, labels)
                np.testing.assert_array_equal(model.predict(test), ["jazz", "rock"])
                self.assertFalse(hasattr(fresh_models[name].steps[0][1], "mean_"))
                self.assertFalse(hasattr(fresh_models[name].steps[1][1], "classes_"))


class CompareClassifiersTests(unittest.TestCase):
    def test_compares_models_on_the_same_test_order_and_classes(self):
        train = np.array([[-10.0], [-9.0], [-8.0], [-7.0], [7.0], [8.0], [9.0], [10.0]])
        train_labels = ["jazz"] * 4 + ["rock"] * 4
        test = np.array([[8.5], [-8.5], [-9.5], [9.5]])
        test_labels = ["rock", "rock", "jazz", "rock"]
        classes = ["rock", "jazz"]

        metrics, matrices, predictions = compare_classifiers(
            train, train_labels, test, test_labels, classes, seed=23
        )

        names = list(get_classifiers(seed=23))
        expected = pd.DataFrame({
            "classifier": names,
            "accuracy": [0.75] * len(names),
            "macro_f1": [11 / 15] * len(names),
        })
        pd.testing.assert_frame_equal(metrics, expected)
        self.assertEqual(list(matrices), names)
        self.assertEqual(list(predictions), names)
        for name in names:
            with self.subTest(model=name):
                np.testing.assert_array_equal(matrices[name], [[2, 1], [0, 1]])
                np.testing.assert_array_equal(
                    predictions[name], ["rock", "jazz", "jazz", "rock"]
                )

    def test_reports_classifier_when_split_has_too_few_knn_training_tracks(self):
        train = np.array([[-3.0], [-2.0], [2.0], [3.0]])
        train_labels = ["jazz", "jazz", "rock", "rock"]
        test = np.array([[-2.5], [2.5]])

        with self.assertRaisesRegex(ValueError, r"k-NN.*n_neighbors"):
            compare_classifiers(
                train, train_labels, test, ["jazz", "rock"], ["rock", "jazz"]
            )


class FitAndTimeClassifierTests(unittest.TestCase):
    def test_times_fit_and_predict_separately_and_scores_held_out_tracks(self):
        train = [[0.0], [1.0], [5.0], [6.0]]
        train_labels = ["jazz", "jazz", "rock", "rock"]
        test = [[1.5], [5.5]]
        test_labels = ["jazz", "rock"]
        model = Mock(spec=Pipeline)
        model.predict.return_value = ["jazz", "jazz"]
        clock = Mock(side_effect=[1.0, 1.25, 2.0, 2.125])
        steps = Mock()
        steps.attach_mock(clock, "clock")
        steps.attach_mock(model, "model")

        with patch.object(experiments, "perf_counter", clock, create=True):
            result = experiments.fit_and_time_classifier(
                model, train, train_labels, test, test_labels, ["rock", "jazz"]
            )

        self.assertEqual(
            steps.mock_calls,
            [call.clock(), call.model.fit(train, train_labels), call.clock(),
             call.clock(), call.model.predict(test), call.clock()],
        )
        self.assertEqual(result["train_s"], 0.25)
        self.assertEqual(result["predict_s"], 0.125)
        self.assertEqual(result["predict_ms_per_track"], 62.5)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertAlmostEqual(result["macro_f1"], 1 / 3)
        np.testing.assert_array_equal(result["confusion_matrix"], [[0, 1], [0, 1]])
        np.testing.assert_array_equal(result["predictions"], ["jazz", "jazz"])

class RunScalingExperimentTests(unittest.TestCase):
    def test_reuses_test_set_and_grows_seeded_training_subsets(self):
        train = np.arange(40).reshape(-1, 1)
        train_labels = np.repeat(["jazz", "pop", "rock"], [1, 15, 24])
        test = np.array([[56], [52], [54]])
        test_labels = np.array(["rock", "jazz", "pop"])
        classes = ["jazz", "pop", "rock"]
        models = []
        subsets = []

        def time_model(model, Xtr, ytr, Xte, yte, labels):
            models.append(model)
            subsets.append(Xtr[:, 0].tolist())
            self.assertEqual(set(ytr), set(classes))
            np.testing.assert_array_equal(train_labels[Xtr[:, 0]], ytr)
            np.testing.assert_array_equal(Xte, test)
            np.testing.assert_array_equal(yte, test_labels)
            self.assertEqual(list(labels), classes)
            elapsed = [0.2, 1.0, 0.3][(len(models) - 1) % 3]
            return {
                "accuracy": 0.75, "macro_f1": 0.6, "train_s": elapsed,
                "predict_s": elapsed / 2, "predict_ms_per_track": elapsed * 500 / len(test),
            }

        with patch.object(experiments, "fit_and_time_classifier", side_effect=time_model):
            results = experiments.run_scaling_experiment(
                train, train_labels, test, test_labels, classes, seed=7
            )

        self.assertEqual(len({id(model) for model in models}), 57)
        previous = set()
        for fraction, size in [(0.1, 4), (0.25, 10), (0.5, 20), (1.0, 40)]:
            rows = results[results["fraction"] == fraction]
            self.assertEqual(rows["classifier"].tolist(), list(get_classifiers()))
            self.assertTrue(rows["n_train"].eq(size).all())
            self.assertTrue(rows["n_test"].eq(3).all())
            matching = [subset for subset in subsets if len(subset) == size]
            self.assertTrue(all(subset == matching[0] for subset in matching))
            self.assertLess(previous, set(matching[0]))
            previous = set(matching[0])

        self.assertEqual(subsets[-1], list(range(40)))
        successful = results[results["error"].isna()]
        np.testing.assert_allclose(successful["accuracy"], 0.75)
        np.testing.assert_allclose(successful["macro_f1"], 0.6)
        np.testing.assert_allclose(successful["train_s"], 0.3)
        np.testing.assert_allclose(successful["predict_s"], 0.15)
        np.testing.assert_allclose(successful["predict_ms_per_track"], 50.0)
        skipped = results[results["error"].notna()]
        self.assertEqual(skipped["classifier"].tolist(), ["k-NN (k=5)"])
        self.assertIn("5 training tracks", skipped["error"].iloc[0])
        self.assertTrue(skipped[["accuracy", "macro_f1", "train_s", "predict_s"]].isna().all().all())

    def test_rejects_class_lists_that_omit_training_genres(self):
        Xtr = np.arange(6).reshape(-1, 1)
        with self.assertRaisesRegex(ValueError, "classes.*training genres"):
            experiments.run_scaling_experiment(
                Xtr, ["jazz"] * 3 + ["rock"] * 3, [[8]], ["jazz"], ["jazz", "pop"]
            )


class RunAugmentationExperimentTests(unittest.TestCase):
    def setUp(self):
        self.Xtr = np.arange(6).reshape(-1, 1)
        self.ytr = np.array(["jazz"] * 3 + ["rock"] * 3)
        self.Xte = np.array([[91], [90]])
        self.yte = np.array(["rock", "jazz"])
        self.classes = ["jazz", "rock"]
        self.train_ids = ["a", "b", "c", "d", "e", "f"]
        self.test_ids = ["held-rock", "held-jazz"]
        self.augmented = {
            "pitch": {"X": [[10], [11]], "ids": ["f", "f"], "y": ["rock", "rock"]},
            "time": {"X": [[20]], "ids": ["a"], "y": ["jazz"]},
        }

    def test_compares_four_conditions_on_the_original_test_tracks(self):
        models = []
        expected_added = [[], [10, 11], [20], [10, 11, 20]]
        expected_labels = [[], ["rock", "rock"], ["jazz"], ["rock", "rock", "jazz"]]

        def time_model(model, Xtr, ytr, Xte, yte, classes):
            condition = len(models) // 5
            models.append(model)
            np.testing.assert_array_equal(Xtr[:, 0], list(range(6)) + expected_added[condition])
            np.testing.assert_array_equal(ytr, self.ytr.tolist() + expected_labels[condition])
            np.testing.assert_array_equal(Xte, self.Xte)
            np.testing.assert_array_equal(yte, self.yte)
            self.assertEqual(list(classes), self.classes)
            return {
                "accuracy": 0.75, "macro_f1": 0.6, "train_s": 0.02,
                "predict_s": 0.004, "predict_ms_per_track": 2.0,
            }

        with patch.object(experiments, "fit_and_time_classifier", side_effect=time_model):
            results = experiments.run_augmentation_experiment(
                self.Xtr, self.ytr, self.Xte, self.yte, self.classes, self.augmented,
                train_ids=self.train_ids, test_ids=self.test_ids, seed=7,
            )

        self.assertEqual(len({id(model) for model in models}), 20)
        self.assertEqual(
            results["augmentation"].unique().tolist(),
            ["none", "pitch", "time", "pitch+time"],
        )
        self.assertEqual(results["classifier"].tolist(), list(get_classifiers()) * 4)
        self.assertEqual(results["n_train"].tolist(), [6] * 5 + [8] * 5 + [7] * 5 + [9] * 5)
        self.assertEqual(results["n_augmented"].tolist(), [0] * 5 + [2] * 5 + [1] * 5 + [3] * 5)
        self.assertTrue(results["n_test"].eq(2).all())
        self.assertTrue(results["accuracy"].eq(0.75).all())
        self.assertTrue(results["predict_ms_per_track"].eq(2.0).all())
        self.assertTrue(results["error"].isna().all())

    def test_rejects_held_out_sources_and_changed_labels_before_training(self):
        for source, label, message in (
            ("held-rock", "rock", "training track"),
            ("a", "rock", "label"),
        ):
            with self.subTest(source=source, label=label):
                augmented = {**self.augmented, "time": {"X": [[20]], "ids": [source], "y": [label]}}
                with (
                    patch.object(experiments, "fit_and_time_classifier") as fit,
                    self.assertRaisesRegex(ValueError, message),
                ):
                    experiments.run_augmentation_experiment(
                        self.Xtr, self.ytr, self.Xte, self.yte, self.classes, augmented,
                        train_ids=self.train_ids, test_ids=self.test_ids,
                    )
                fit.assert_not_called()

    def test_marks_conditions_missing_variants_without_skipping_other_results(self):
        self.augmented["time"] = {"X": np.empty((0, 1)), "ids": [], "y": []}
        with patch.object(experiments, "fit_and_time_classifier", return_value={
            "accuracy": 0.5, "macro_f1": 0.5, "train_s": 1.0,
            "predict_s": 0.01, "predict_ms_per_track": 5.0,
        }) as fit:
            results = experiments.run_augmentation_experiment(
                self.Xtr, self.ytr, self.Xte, self.yte, self.classes, self.augmented,
                train_ids=self.train_ids, test_ids=self.test_ids,
            )
        self.assertEqual(fit.call_count, 10)
        skipped = results[results["error"].notna()]
        self.assertEqual(skipped["augmentation"].unique().tolist(), ["time", "pitch+time"])
        self.assertTrue(skipped["error"].str.contains("time").all())
        self.assertTrue(skipped["accuracy"].isna().all())
