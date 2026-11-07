"""Tests for reading and validating Music4All genre metadata."""

import csv
from pathlib import Path
import tempfile
import unittest

from genre import data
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


    def test_audio_directory_prefers_audios_over_fallback_folders(self):
        for name in ("audios", "audio", "clips"):
            (self.root / name).mkdir()
        result = data.find_audio_dir(str(self.root))
        self.assertEqual(result, (self.root / "audios").resolve())

    def test_audio_directory_falls_back_to_audio_then_clips(self):
        (self.root / "audios").touch()
        (self.root / "audio").mkdir()
        (self.root / "clips").mkdir()
        self.assertEqual(data.find_audio_dir(self.root), (self.root / "audio").resolve())
        (self.root / "audio").rmdir()
        self.assertEqual(data.find_audio_dir(self.root), (self.root / "clips").resolve())

    def test_missing_audio_directory_explains_archive_extraction(self):
        (self.root / "audios.zip").touch()
        with self.assertRaisesRegex(FileNotFoundError, "Extract.*audios"):
            data.find_audio_dir(self.root)

    def test_nonexistent_dataset_root_reports_missing_audio_directory(self):
        with self.assertRaises(FileNotFoundError):
            data.find_audio_dir(self.root / "missing")


    def test_resolve_audio_path_supports_all_audio_formats_and_string_paths(self):
        for extension in (".mp3", ".wav", ".flac", ".ogg"):
            with self.subTest(extension=extension):
                track_id = "000123" + extension[1:]
                expected = self.root / (track_id + extension)
                expected.touch()
                self.assertEqual(data.resolve_audio_path(str(self.root), track_id), expected.resolve())

    def test_resolve_audio_path_prefers_mp3_when_multiple_formats_exist(self):
        for extension in (".ogg", ".flac", ".wav", ".mp3"):
            (self.root / ("song" + extension)).touch()
        self.assertEqual(data.resolve_audio_path(self.root, "song"), (self.root / "song.mp3").resolve())

    def test_resolve_audio_path_skips_directories_named_as_audio_files(self):
        (self.root / "song.mp3").mkdir()
        (self.root / "song.wav").touch()
        self.assertEqual(data.resolve_audio_path(self.root, "song"), (self.root / "song.wav").resolve())

    def test_resolve_audio_path_returns_none_without_a_matching_file(self):
        for name in ("song.zip", "song.mp3.crdownload", "another.mp3"):
            (self.root / name).touch()
        self.assertIsNone(data.resolve_audio_path(self.root, "song"))
        self.assertIsNone(data.resolve_audio_path(self.root / "missing", "song"))

    def test_resolve_audio_path_rejects_ids_that_point_outside_audio_directory(self):
        audio_dir = self.root / "audios"
        audio_dir.mkdir()
        (self.root / "escape.mp3").touch()
        for track_id in ("", ".", "..", "../escape", "..\\escape", str(self.root / "escape")):
            with self.subTest(track_id=track_id):
                self.assertIsNone(data.resolve_audio_path(audio_dir, track_id))



    def test_load_music4all_matches_audio_and_preserves_label_alignment(self):
        self.write_metadata([("002", " Jazz,soul"), ("001", "Rock,pop"), ("missing", "folk")])
        audio_dir = self.root / "audios"
        audio_dir.mkdir()
        (audio_dir / "001.mp3").touch()
        (audio_dir / "002.wav").touch()
        result = data.load_music4all(self.root)
        self.assertEqual(result.to_dict("records"), [
            {"id": "001", "path": str((audio_dir / "001.mp3").resolve()), "genre": "rock"},
            {"id": "002", "path": str((audio_dir / "002.wav").resolve()), "genre": "jazz"},
        ])
        self.assertEqual(list(result.index), [0, 1])

    def test_load_music4all_ranks_available_genres_with_alphabetical_ties(self):
        self.write_metadata([
            ("p1", "pop"), ("p2", "pop"), ("p3", "pop"),
            ("r1", "rock"), ("r2", "rock"),
            ("j1", "jazz"), ("j2", "jazz"),
        ])
        audio_dir = self.root / "audios"
        audio_dir.mkdir()
        for track_id in ("r1", "r2", "j1", "j2"):
            (audio_dir / f"{track_id}.mp3").touch()
        result = data.load_music4all(self.root, top_k=1)
        self.assertEqual(list(result.id), ["j1", "j2"])
        self.assertEqual(list(result.genre), ["jazz", "jazz"])

    def test_load_music4all_samples_per_genre_reproducibly(self):
        rows = [(f"{genre}{i}", genre) for genre in ("jazz", "rock") for i in range(8)]
        self.write_metadata(rows)
        audio_dir = self.root / "audios"
        audio_dir.mkdir()
        for track_id, _ in rows:
            (audio_dir / f"{track_id}.mp3").touch()
        first = data.load_music4all(self.root, per_genre_limit=2, seed=42)
        again = data.load_music4all(self.root, per_genre_limit=2, seed=42)
        self.assertTrue(first.equals(again))
        self.assertEqual(first.genre.value_counts().to_dict(), {"jazz": 2, "rock": 2})
        self.assertTrue(first.id.is_unique)
        self.assertEqual(list(first.index), [0, 1, 2, 3])

    def test_load_music4all_applies_global_limit_after_per_genre_limit(self):
        rows = [(f"{genre}{i}", genre) for genre in ("jazz", "rock") for i in range(8)]
        self.write_metadata(rows)
        audio_dir = self.root / "audios"
        audio_dir.mkdir()
        for track_id, _ in rows:
            (audio_dir / f"{track_id}.mp3").touch()
        first = data.load_music4all(self.root, per_genre_limit=2, max_tracks=3, seed=7)
        again = data.load_music4all(self.root, per_genre_limit=2, max_tracks=3, seed=7)
        self.assertTrue(first.equals(again))
        self.assertEqual(len(first), 3)
        self.assertLessEqual(first.genre.value_counts().max(), 2)
        self.assertTrue(first.id.is_unique)

    def test_load_music4all_allows_unlimited_genres_and_defaults_to_ten(self):
        rows = [(f"track{i:02d}", f"genre{i:02d}") for i in range(11)]
        self.write_metadata(rows)
        audio_dir = self.root / "audios"
        audio_dir.mkdir()
        for track_id, _ in rows:
            (audio_dir / f"{track_id}.mp3").touch()
        self.assertEqual(len(data.load_music4all(self.root)), 10)
        result = data.load_music4all(self.root, top_k=None)
        self.assertEqual(len(result), 11)
        self.assertEqual(result.genre.nunique(), 11)

    def test_load_music4all_empty_results_keep_expected_columns(self):
        (self.root / "audios").mkdir()
        for rows in ([], [("missing", "rock")]):
            with self.subTest(rows=rows):
                self.write_metadata(rows)
                result = data.load_music4all(self.root)
                self.assertTrue(result.empty)
                self.assertEqual(list(result.columns), ["id", "path", "genre"])

    def test_load_music4all_reports_unextracted_audio(self):
        self.write_metadata([("song", "rock")])
        (self.root / "audios.zip").touch()
        with self.assertRaisesRegex(FileNotFoundError, "Extract"):
            data.load_music4all(self.root)

    def test_load_music4all_rejects_invalid_limits(self):
        self.write_metadata([("song", "rock")])
        (self.root / "audios").mkdir()
        for name in ("top_k", "per_genre_limit", "max_tracks"):
            for value in (0, -1, True, 1.5, "2"):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        data.load_music4all(self.root, **{name: value})


if __name__ == "__main__":
    unittest.main()
