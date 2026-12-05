"""Build aligned feature datasets from labelled audio metadata."""

import json
import os
import tempfile
from collections.abc import Iterable
from math import isfinite
from numbers import Real
from pathlib import Path
from zipfile import BadZipFile
from zlib import error as ZlibError

from librosa.util.exceptions import ParameterError
import numpy as np
from numpy.lib.npyio import NpzFile
import pandas as pd

from .features import augment_audio, extract_features, feature_names, features_from_signal, load_audio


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


def build_augmented_features(
    df: pd.DataFrame, train_ids: Iterable[str], duration: float | None = 10.0,
) -> dict:
    """Extract PI5 variants for the original IDs in the training split.

    Return pitch and time groups with aligned X, ids, y, and transforms.
    IDs identify the source tracks and repeat across variants. Decode each
    training track once, and record failed loads or variants in failures.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if not df.columns.is_unique or not {"id", "path", "genre"}.issubset(df.columns):
        raise ValueError("df must contain unique columns named id, path, and genre.")
    if df["id"].duplicated().any():
        raise ValueError("Duplicate song IDs found in df.")
    if duration is not None and (
        isinstance(duration, bool) or not isinstance(duration, Real)
        or not isfinite(duration) or duration <= 0
    ):
        raise ValueError("duration must be a positive finite number or None.")

    if isinstance(train_ids, (str, bytes)):
        raise TypeError("train_ids must be an iterable of track IDs.")
    train_ids = list(train_ids)
    if any(not isinstance(track_id, str) or not track_id.strip() for track_id in train_ids):
        raise ValueError("train_ids must contain nonblank strings.")
    if len(set(train_ids)) != len(train_ids):
        raise ValueError("train_ids must contain unique track IDs.")

    metadata = df.set_index("id")
    unknown = set(train_ids).difference(metadata.index)
    if unknown:
        raise ValueError(f"train_ids contains unknown track IDs: {sorted(unknown)}")
    selected = metadata.loc[train_ids, ["path", "genre"]]
    if any(
        not isinstance(path, (str, Path)) or not str(path).strip()
        for path in selected["path"]
    ):
        raise ValueError("Training paths must be nonblank strings or Path objects.")
    if any(not isinstance(genre, str) or not genre.strip() for genre in selected["genre"]):
        raise ValueError("Training genre labels must be nonblank strings.")

    variants = {
        "pitch": [("pitch_-2", {"n_steps": -2}), ("pitch_+2", {"n_steps": 2})],
        "time": [("time_0.9", {"rate": 0.9}), ("time_1.1", {"rate": 1.1})],
    }
    groups = {kind: {"X": [], "ids": [], "y": [], "transforms": []} for kind in variants}
    failures = []
    for track_id, path, genre in selected.itertuples(name=None):
        source = {"id": track_id, "path": str(path)}
        try:
            signal = load_audio(path, duration=duration)
        except (OSError, ValueError) as error:
            failures.append({**source, "transform": "load", "error": str(error)})
            continue

        for kind, transformations in variants.items():
            group = groups[kind]
            for transform, settings in transformations:
                try:
                    features = features_from_signal(augment_audio(signal, **settings))
                except (ValueError, ParameterError) as error:
                    failures.append({**source, "transform": transform, "error": str(error)})
                    continue
                group["X"].append(features)
                group["ids"].append(track_id)
                group["y"].append(genre)
                group["transforms"].append(transform)

    names = feature_names()
    for group in groups.values():
        group["X"] = np.asarray(group["X"], dtype=np.float32).reshape(-1, len(names))
        for key in ("ids", "y", "transforms"):
            group[key] = np.asarray(group[key], dtype=str)
    return {**groups, "feature_names": names, "failures": failures}


def save_feature_dataset(dataset: dict, path: str | Path) -> Path:
    """Save a validated dataset to one compressed .npz file and return its path.

    Store Unicode metadata and scalar JSON failures without object arrays.
    Validate before touching the destination, create missing parents, and
    replace an existing file only after the temporary archive is complete.
    The .npz suffix is case-insensitive. Input data is not modified.
    """
    if not isinstance(dataset, dict):
        raise TypeError("dataset must be a dictionary.")
    required = {"X", "ids", "y", "feature_names", "failures"}
    if not required.issubset(dataset):
        raise ValueError("dataset must include X, ids, y, feature_names, and failures.")
    matrix = np.asarray(dataset["X"])
    ids = np.asarray(dataset["ids"])
    labels = np.asarray(dataset["y"])
    names = np.asarray(dataset["feature_names"])
    if matrix.ndim != 2 or matrix.dtype != np.float32 or not np.isfinite(matrix).all():
        raise ValueError("X must be a finite float32 matrix.")
    for key, values in (("ids", ids), ("y", labels), ("feature_names", names)):
        if (
            values.ndim != 1 or values.dtype.kind != "U"
            or any(not isinstance(value, str) for value in dataset[key])
        ):
            raise ValueError(f"{key} must be a one-dimensional Unicode string array.")
        if any(not value.strip() for value in values):
            raise ValueError(f"{key} must not contain blank strings.")
    if names.size == 0 or matrix.shape != (ids.size, names.size) or labels.size != ids.size:
        raise ValueError("Feature width and ID/label row counts must match the metadata.")
    if np.unique(ids).size != ids.size or np.unique(names).size != names.size:
        raise ValueError("ids and feature_names must contain unique values.")
    failures = dataset["failures"]
    if not isinstance(failures, list):
        raise ValueError("failures must be a list of id/path/error dictionaries.")
    for item in failures:
        if not isinstance(item, dict) or not {"id", "path", "error"}.issubset(item):
            raise ValueError("Each failure must contain id, path, and error.")
        if any(not isinstance(item[key], str) for key in ("id", "path", "error")):
            raise ValueError("Failure id, path, and error values must be strings.")
    try:
        failures_json = json.dumps(failures, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("failures must be JSON serializable.") from error

    destination = Path(path).expanduser().resolve()
    if destination.suffix.lower() != ".npz":
        raise ValueError("path must have a .npz suffix.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b", dir=destination.parent, prefix=".feature-dataset-",
            suffix=".tmp", delete=False,
        ) as file:
            temporary_path = Path(file.name)
            np.savez_compressed(
                file, X=matrix, ids=ids, y=labels, feature_names=names,
                failures=np.asarray(failures_json),
            )
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return destination


def load_feature_dataset(path: str | Path) -> dict:
    """Restore a saved dataset without pickle, writes, or value normalization.

    Return independent arrays plus feature-name and failure lists. Validate
    the exact archive fields, finite float32 matrix, aligned Unicode metadata,
    unique IDs/names, and JSON failure records. Archives are closed on every
    path. Missing files raise FileNotFoundError; invalid contents raise
    ValueError with the filename. Other filesystem errors propagate.
    """
    path = Path(path).expanduser()
    if path.suffix.lower() != ".npz":
        raise ValueError("path must have a .npz suffix.")
    try:
        with path.open("rb") as file:
            archive = np.load(file, allow_pickle=False)
            if not isinstance(archive, NpzFile):
                raise ValueError("Expected an NPZ archive.")
            with archive:
                required = {"X", "ids", "y", "feature_names", "failures"}
                if set(archive.files) != required or len(archive.files) != len(required):
                    raise ValueError("Archive must contain exactly X, ids, y, feature_names, and failures.")
                arrays = {key: archive[key] for key in required}

        matrix, ids, labels = arrays["X"], arrays["ids"], arrays["y"]
        names, saved_failures = arrays["feature_names"], arrays["failures"]
        if (
            not isinstance(matrix, np.ndarray) or matrix.ndim != 2
            or matrix.dtype != np.float32 or not np.isfinite(matrix).all()
        ):
            raise ValueError("X must be a finite float32 matrix.")
        for key, values in (("ids", ids), ("y", labels), ("feature_names", names)):
            if not isinstance(values, np.ndarray) or values.ndim != 1 or values.dtype.kind != "U":
                raise ValueError(f"{key} must be a one-dimensional Unicode string array.")
            if any(not value.strip() for value in values):
                raise ValueError(f"{key} must not contain blank strings.")
        if names.size == 0 or matrix.shape != (ids.size, names.size) or labels.size != ids.size:
            raise ValueError("Feature width and ID/label row counts must match the metadata.")
        if np.unique(ids).size != ids.size or np.unique(names).size != names.size:
            raise ValueError("ids and feature_names must contain unique values.")
        if (
            not isinstance(saved_failures, np.ndarray)
            or saved_failures.shape != () or saved_failures.dtype.kind != "U"
        ):
            raise ValueError("failures must be a scalar Unicode JSON string.")
        failures = json.loads(saved_failures.item())
        if not isinstance(failures, list):
            raise ValueError("failures must decode to a list.")
        for item in failures:
            if not isinstance(item, dict) or not {"id", "path", "error"}.issubset(item):
                raise ValueError("Each failure must contain id, path, and error.")
            if any(not isinstance(item[key], str) for key in ("id", "path", "error")):
                raise ValueError("Failure id, path, and error values must be strings.")
        json.dumps(failures, allow_nan=False)  # Reject nonfinite numbers, including nested extras.
        return {
            "X": matrix, "ids": ids, "y": labels,
            "feature_names": names.tolist(), "failures": failures,
        }
    except (ValueError, EOFError, BadZipFile, ZlibError) as error:
        raise ValueError(f"Invalid feature dataset {path}: {error}") from error
