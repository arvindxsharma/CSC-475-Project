"""Read and validate the Music4All genre metadata TSV file."""

import logging
from pathlib import Path

import pandas as pd


logger = logging.getLogger(__name__)


def load_metadata(root: str | Path) -> pd.DataFrame:
    """Return id/genre columns without requiring downloaded audio.

    The first tag is the project's primary-label policy, not a claim that the
    source dataset ranks its tags. Blank IDs or primary tags are excluded.
    Duplicate IDs are rejected to avoid counting a song more than once.
    """
    metadata_path = Path(root).expanduser() / "id_genres.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Genre metadata not found: {metadata_path}")
    frame = pd.read_csv(
        metadata_path, sep="\t", dtype=str, keep_default_na=False, encoding="utf-8-sig"
    )
    if not {"id", "genres"}.issubset(frame.columns):
        raise ValueError("id_genres.csv must contain columns named 'id' and 'genres'.")

    result = pd.DataFrame({
        "id": frame["id"].str.strip(),
        "genre": frame["genres"].str.split(",", n=1).str[0].str.strip().str.lower(),
    })
    valid = result["id"].ne("") & result["genre"].ne("")
    logger.info("Excluded %d metadata rows with blank IDs or primary genres.", int((~valid).sum()))
    result = result.loc[valid].copy()
    if result["id"].duplicated().any():
        raise ValueError("Duplicate song IDs found in id_genres.csv.")
    return result.sort_values("id").reset_index(drop=True)
