"""Read Music4All metadata and locate its extracted audio directory."""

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


def find_audio_dir(root: str | Path) -> Path:
    """Return the first extracted audios/, audio/, or clips/ directory.

    Return an absolute Path. Files with these names do not count as folders;
    compressed archives are never extracted automatically.
    """
    root = Path(root).expanduser().resolve()
    for name in ("audios", "audio", "clips"):
        directory = root / name
        if directory.is_dir():
            return directory
    raise FileNotFoundError(
        f"No extracted audio directory found under {root}. "
        "Expected audios/, audio/, or clips/. "
        "Extract the complete multipart audios archive first."
    )


def resolve_audio_path(audio_dir: str | Path, track_id: str) -> Path | None:
    """Return the absolute audio file path for a song ID, or None.

    Search direct children in .mp3, .wav, .flac, .ogg order. Ignore directories,
    unfinished downloads, and IDs containing path components. No audio is read.
    """
    if (
        not track_id or track_id in {".", ".."}
        or "/" in track_id or "\\" in track_id or ":" in track_id
    ):
        return None
    audio_dir = Path(audio_dir).expanduser()
    for extension in (".mp3", ".wav", ".flac", ".ogg"):
        path = audio_dir / f"{track_id}{extension}"
        if path.is_file():
            return path.resolve()
    return None


def load_music4all(
    root: str | Path,
    top_k: int | None = 10,
    per_genre_limit: int | None = None,
    max_tracks: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Return id/path/genre rows for available audio, without reading signals.

    Rank genres after excluding missing audio; equal counts use alphabetical
    order. Sample per genre before applying the overall limit, using seed for
    reproducibility. The overall sample is not stratified and can omit genres.
    Limits must be positive integers, or None for no limit. Paths are absolute.
    """
    for name, value in (
        ("top_k", top_k), ("per_genre_limit", per_genre_limit), ("max_tracks", max_tracks)
    ):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise ValueError(f"{name} must be a positive integer or None.")

    frame = load_metadata(root)
    audio_dir = find_audio_dir(root)
    frame["path"] = [resolve_audio_path(audio_dir, track_id) for track_id in frame["id"]]
    missing = frame["path"].isna()
    logger.info("Excluded %d tracks without matching audio files.", int(missing.sum()))
    frame = frame.loc[~missing, ["id", "path", "genre"]].copy()
    frame["path"] = frame["path"].map(str)

    if top_k is not None:
        counts = frame.groupby("genre", sort=True).size()
        keep = counts.sort_values(ascending=False, kind="stable").head(top_k).index
        frame = frame.loc[frame["genre"].isin(keep)].copy()
    if per_genre_limit is not None and not frame.empty:
        frame = pd.concat([
            group.sample(n=min(len(group), per_genre_limit), random_state=seed)
            for _, group in frame.groupby("genre", sort=True)
        ])
    if max_tracks is not None and len(frame) > max_tracks:
        frame = frame.sample(n=max_tracks, random_state=seed)
    return frame.sort_values("id").reset_index(drop=True)
