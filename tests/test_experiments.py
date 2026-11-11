"""Tests for the genre classification experiment setup."""

import unittest

import numpy as np

from genre.experiments import split_ids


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
