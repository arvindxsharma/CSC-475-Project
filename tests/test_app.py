"""Streamlit checks for the genre dataset panel."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "app.py"


class DatasetPanelTests(unittest.TestCase):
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

    def load_fixture(self):
        self.app.text_input(key="genre_root").set_value(str(self.root))
        self.app.button(key="genre_load_dataset").click().run()

    def test_initial_view_has_no_loaded_dataset(self):
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.button(key="genre_load_dataset").label, "Load dataset")
        self.assertFalse(self.app.dataframe)
        self.assertNotIn("genre_dataset", self.app.session_state)

    def test_loads_local_metadata_and_keeps_summary_on_rerun(self):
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
        self.assertEqual(len(self.app.dataframe), 1)

    def test_changing_settings_clears_results_until_reload(self):
        self.load_fixture()
        for key in ("genre_features", "genre_baseline", "genre_comparison"):
            self.app.session_state[key] = "old result"

        self.app.number_input(key="genre_per_genre_limit").set_value(1).run()

        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.dataframe)
        for key in (
            "genre_dataset", "genre_dataset_config", "genre_features",
            "genre_baseline", "genre_comparison",
        ):
            self.assertNotIn(key, self.app.session_state)

        self.app.button(key="genre_load_dataset").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(
            self.app.session_state["genre_dataset"]["genre"].value_counts().to_dict(),
            {"jazz": 1, "rock": 1},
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
