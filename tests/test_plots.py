"""Tests for plotting genre classification results."""

from io import BytesIO
import unittest

from matplotlib.figure import Figure
import numpy as np

from genre.plots import confusion_grid


class ConfusionGridTests(unittest.TestCase):
    def test_row_percentages_preserve_label_order_and_keep_empty_rows_zero(self):
        classes = ["rock", "jazz"]
        names = ["Naive Bayes", "Logistic Regression", "k-NN", "SVM", "Random Forest"]
        counts = np.array([[1, 3], [0, 0]])
        figure = confusion_grid({name: counts for name in names}, classes)

        self.assertIsInstance(figure, Figure)
        plots = [axis for axis in figure.axes if axis.images]
        self.assertEqual([axis.get_title() for axis in plots], names)
        self.assertEqual(sum(not axis.get_visible() for axis in figure.axes), 1)
        self.assertIn("row percentages", figure.get_suptitle())

        for axis in plots:
            with self.subTest(model=axis.get_title()):
                self.assertEqual(axis.get_xlabel(), "Predicted genre")
                self.assertEqual(axis.get_ylabel(), "Actual genre")
                self.assertEqual([label.get_text() for label in axis.get_xticklabels()], classes)
                self.assertEqual([label.get_text() for label in axis.get_yticklabels()], classes)
                np.testing.assert_array_equal(axis.images[0].get_array(), [[0.25, 0.75], [0, 0]])
                self.assertEqual(axis.images[0].get_clim(), (0, 1))
                self.assertEqual([text.get_text() for text in axis.texts], ["25%", "75%", "0%", "0%"])
        np.testing.assert_array_equal(counts, [[1, 3], [0, 0]])

    def test_raw_counts_use_a_shared_color_scale_and_export_to_png(self):
        figure = confusion_grid(
            {"First": [[1, 2], [2, 0]], "Second": [[3, 2], [2, 1]]},
            ["rock", "jazz"],
            normalize=False,
        )

        plots = [axis for axis in figure.axes if axis.images]
        self.assertIn("track counts", figure.get_suptitle())
        self.assertEqual([axis.images[0].get_clim() for axis in plots], [(0, 3), (0, 3)])
        np.testing.assert_array_equal(plots[0].images[0].get_array(), [[1, 2], [2, 0]])
        self.assertEqual([text.get_text() for text in plots[0].texts], ["1", "2", "2", "0"])
        color_ticks = figure.axes[-1].get_yticks()
        np.testing.assert_array_equal(color_ticks, np.floor(color_ticks))
        with BytesIO() as stream:
            figure.savefig(stream, format="png")
            self.assertTrue(stream.getvalue().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_rejects_missing_labels_or_invalid_matrix(self):
        for matrices, classes, message in (
            ({}, ["rock"], "matrix"),
            ({"Model": [[0]]}, [], "classes"),
            ({"Model": [[0]]}, ["rock", "rock"], "unique"),
            ({"Model": [[0]]}, ["rock", "jazz"], "Model.*shape"),
            ({"Model": [[-1]]}, ["rock"], "Model.*nonnegative"),
            ({"Model": [[np.nan]]}, ["rock"], "Model.*finite"),
        ):
            with self.subTest(matrices=matrices, classes=classes):
                with self.assertRaisesRegex(ValueError, message):
                    confusion_grid(matrices, classes)
