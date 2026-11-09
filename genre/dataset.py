"""Build aligned feature datasets from labelled audio metadata."""

from math import isfinite
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd

from .features import extract_features, feature_names


def build_feature_dataset(df: pd.DataFrame, duration: float | None = 10.0) -> dict:
    """Return X, ids, y, feature_names, and failures without modifying df.

    Input requires unique string IDs, nonblank string genres, and str/Path
    audio paths. Metadata and duration errors raise before audio processing.
    File failures are recorded as id/path/error dictionaries; successful rows
    remain in input order. X is float32 and ids/y are Unicode arrays, including
    when there are no successful rows. This function does not save any files.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if not df.columns.is_unique or not {"id", "path", "genre"}.issubset(df.columns):
        raise ValueError("df must contain unique columns named id, path, and genre.")
    if duration is not None and (
        isinstance(duration, bool) or not isinstance(duration, Real)
        or not isfinite(duration) or duration <= 0
    ):
        raise ValueError("duration must be a positive finite number or None.")
    for column in ("id", "genre"):
        if any(not isinstance(value, str) or not value.strip() for value in df[column]):
            raise ValueError(f"{column} must contain nonblank strings.")
    if df["id"].duplicated().any():
        raise ValueError("Duplicate song IDs found in df.")
    for path in df["path"]:
        if not isinstance(path, (str, Path)) or (isinstance(path, str) and not path.strip()):
            raise ValueError("path must contain nonblank strings or Path objects.")

    names = feature_names()
    rows, ids, labels, failures = [], [], [], []
    for track_id, path, genre in df.loc[:, ["id", "path", "genre"]].itertuples(index=False, name=None):
        try:
            row = extract_features([path], duration=duration)[0]
        except ValueError as error:
            failures.append({"id": track_id, "path": str(path), "error": str(error)})
            continue
        rows.append(row)
        ids.append(track_id)
        labels.append(genre)

    matrix = np.vstack(rows) if rows else np.empty((0, len(names)), dtype=np.float32)
    return {
        "X": matrix,
        "ids": np.asarray(ids, dtype=str),
        "y": np.asarray(labels, dtype=str),
        "feature_names": names,
        "failures": failures,
    }
