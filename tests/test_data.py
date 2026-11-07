"""Tests for reading and validating Music4All genre metadata."""

import csv
from pathlib import Path
import tempfile
import unittest

from genre.data import load_metadata


class MetadataLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)

    def write_metadata(self, rows, header=("id", "genres")):
        with (self.root / "id_genres.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, delimiter="\t")
            writer.writerow(header)
            writer.writerows(rows)

    def test_metadata_preserves_ids_and_normalizes_first_tag(self):
        self.write_metadata([
            ("000001", " Hard Rock ,rock,classic rock"),
            ("NA", " Jazz,soul"),
            ("missing_genre", "  "),
            ("empty_primary", ",rock"),
            ("", "pop"),
        ])
        result = load_metadata(self.root)
        self.assertEqual(result.to_dict("records"), [
            {"id": "000001", "genre": "hard rock"},
            {"id": "NA", "genre": "jazz"},
        ])

    def test_metadata_requires_named_columns(self):
        self.write_metadata([("song1", "rock")], header=("track", "label"))
        with self.assertRaisesRegex(ValueError, "id.*genres"):
            load_metadata(self.root)

    def test_duplicate_song_ids_are_rejected(self):
        self.write_metadata([("same", "rock"), ("same", "jazz")])
        with self.assertRaisesRegex(ValueError, "[Dd]uplicate"):
            load_metadata(self.root)

    def test_missing_metadata_reports_filename(self):
        with self.assertRaisesRegex(FileNotFoundError, "id_genres.csv"):
            load_metadata(self.root)

    def test_header_only_metadata_returns_empty_dataframe(self):
        self.write_metadata([])
        result = load_metadata(self.root)
        self.assertTrue(result.empty)
        self.assertEqual(list(result.columns), ["id", "genre"])


if __name__ == "__main__":
    unittest.main()
