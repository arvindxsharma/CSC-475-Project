"""Save and load reproducible genre classification results."""

from collections import Counter
import csv
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile
from zlib import error as ZlibError

import numpy as np
from numpy.lib.npyio import NpzFile
import pandas as pd

from .plots import confusion_grid


def save_experiment_results(
    out_dir: str | Path, metrics: pd.DataFrame, cms, predictions,
    classes, train_ids, test_ids, config: dict,
) -> Path:
    """Save the comparison and its split metadata, and return the output directory.

    The CSV determines model order. The NPZ stores matrices and predictions
    in that order, with prediction columns aligned to the JSON test IDs.
    All files are staged before publication. Updates to an existing directory
    replace files individually and publish the checksum manifest last.
    """
    columns = ["classifier", "accuracy", "macro_f1"]
    if (
        not isinstance(metrics, pd.DataFrame)
        or not metrics.columns.is_unique
        or set(metrics.columns) != set(columns)
    ):
        raise ValueError("metrics must have classifier, accuracy, and macro_f1 columns.")
    scores = metrics[columns[1:]].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Accuracy and macro F1 must be finite numbers from 0 to 1.")

    metadata = {}
    for key, source in (
        ("classifiers", metrics["classifier"]), ("classes", classes),
        ("train_ids", train_ids), ("test_ids", test_ids),
    ):
        values = np.asarray(source, dtype=object)
        if values.ndim != 1 or values.size == 0 or any(
            not isinstance(value, str) or not value.strip() for value in values
        ):
            raise ValueError(f"{key} must be a nonempty sequence of nonblank strings.")
        strings = values.tolist()
        if len(set(strings)) != len(strings):
            raise ValueError(f"{key} must contain unique values.")
        metadata[key] = strings

    if set(metadata["train_ids"]).intersection(metadata["test_ids"]):
        raise ValueError("train_ids and test_ids must be disjoint.")
    classifiers = metadata["classifiers"]
    if set(classifiers) != set(cms) or set(classifiers) != set(predictions):
        raise ValueError("Confusion matrices and predictions must match the metrics classifiers.")

    class_names = metadata["classes"]
    known_classes = set(class_names)
    shape = (len(class_names), len(class_names))
    test_count = len(metadata["test_ids"])
    matrices = []
    ordered_predictions = []
    for name in classifiers:
        matrix = np.asarray(cms[name])
        if (
            matrix.shape != shape or matrix.dtype.kind not in "iu"
            or (matrix < 0).any() or (matrix > test_count).any()
        ):
            raise ValueError(f"{name!r} confusion matrix must have shape {shape} and valid counts.")

        predicted = np.asarray(predictions[name], dtype=object)
        if predicted.shape != (test_count,) or any(
            not isinstance(label, str) or label not in known_classes for label in predicted
        ):
            raise ValueError(f"{name!r} predictions must give one known class per test ID.")
        predicted_counts = Counter(predicted)
        if not np.array_equal(matrix.sum(axis=0), [predicted_counts[label] for label in class_names]):
            raise ValueError(f"{name!r} confusion matrix counts do not match its predictions.")
        if matrices and not np.array_equal(matrix.sum(axis=1), matrices[0].sum(axis=1)):
            raise ValueError("All confusion matrices must use the same actual genre counts.")
        matrices.append(matrix.astype(np.int64, copy=False))
        ordered_predictions.append(predicted.astype(str))

    if not isinstance(config, dict):
        raise ValueError("config must be a JSON-serializable dictionary.")
    try:
        json.dumps(config, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("config must be JSON serializable with finite numbers.") from exc

    destination = Path(out_dir).expanduser().resolve()
    csv_name = "classifier_comparison.csv"
    archive_name = "confusion_matrices.npz"
    image_name = "confusion_matrices.png"
    summary_name = "summary.json"
    artifacts = (csv_name, archive_name, image_name)
    filenames = (*artifacts, summary_name)

    if destination.exists() and not destination.is_dir():
        raise NotADirectoryError(destination)
    for filename in filenames:
        if (destination / filename).is_dir():
            raise IsADirectoryError(destination / filename)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".genre-results-") as temporary:
        stage = Path(temporary)
        metrics[columns].to_csv(stage / csv_name, index=False, encoding="utf-8")
        np.savez_compressed(
            stage / archive_name,
            classifiers=np.asarray(classifiers),
            classes=np.asarray(class_names),
            confusion_matrices=np.stack(matrices),
            predictions=np.stack(ordered_predictions),
        )
        figure = confusion_grid(dict(zip(classifiers, matrices)), class_names)
        figure.savefig(stage / image_name, dpi=110)

        checksums = {}
        for filename in artifacts:
            with (stage / filename).open("rb") as file:
                checksums[filename] = hashlib.file_digest(file, "sha256").hexdigest()
        summary = {"schema_version": 1, **metadata, "config": config, "sha256": checksums}
        (stage / summary_name).write_text(
            json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
            encoding="utf-8",
        )

        if not destination.exists():
            stage.replace(destination)
        else:
            for filename in filenames:
                (stage / filename).replace(destination / filename)
    return destination


def load_experiment_results(out_dir: str | Path) -> dict:
    """Restore metrics, model-keyed arrays, split metadata, and verified PNG bytes."""
    directory = Path(out_dir).expanduser().resolve()
    summary_path = directory / "summary.json"
    csv_name = "classifier_comparison.csv"
    archive_name = "confusion_matrices.npz"
    image_name = "confusion_matrices.png"
    artifact_names = (csv_name, archive_name, image_name)
    metadata_keys = ("classifiers", "classes", "train_ids", "test_ids")

    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if (
            not isinstance(summary, dict)
            or type(summary.get("schema_version")) is not int
            or summary["schema_version"] != 1
        ):
            raise ValueError("Unsupported experiment schema version.")
        for key in metadata_keys:
            values = summary.get(key)
            if (
                not isinstance(values, list) or not values
                or any(not isinstance(value, str) or not value.strip() for value in values)
                or len(set(values)) != len(values)
            ):
                raise ValueError(f"{key} must contain unique nonblank strings.")
        if set(summary["train_ids"]).intersection(summary["test_ids"]):
            raise ValueError("train_ids and test_ids must be disjoint.")
        config = summary.get("config")
        if not isinstance(config, dict):
            raise ValueError("config must be a JSON object.")
        json.dumps(config, allow_nan=False)

        checksums = summary.get("sha256")
        if (
            not isinstance(checksums, dict) or set(checksums) != set(artifact_names)
            or any(not isinstance(value, str) or len(value) != 64 for value in checksums.values())
        ):
            raise ValueError("Expected a SHA-256 checksum for each result file.")
    except ValueError as exc:
        raise ValueError(f"{summary_path}: {exc}") from exc

    artifacts = {}
    for name in artifact_names:
        path = directory / name
        contents = path.read_bytes()
        if hashlib.sha256(contents).hexdigest() != checksums[name]:
            raise ValueError(f"{path}: checksum mismatch. The export may have changed or be incomplete.")
        artifacts[name] = contents

    classifiers = summary["classifiers"]
    classes = summary["classes"]
    test_count = len(summary["test_ids"])

    columns = ["classifier", "accuracy", "macro_f1"]
    try:
        with StringIO(artifacts[csv_name].decode("utf-8"), newline="") as stream:
            reader = csv.reader(stream, strict=True)
            if next(reader, None) != columns:
                raise ValueError("Unexpected metrics columns.")
            rows = [(name, float(accuracy), float(f1)) for name, accuracy, f1 in reader]
        metrics = pd.DataFrame(rows, columns=columns)
        if metrics["classifier"].tolist() != classifiers:
            raise ValueError("Classifier order does not match summary.json.")
        scores = metrics[columns[1:]].to_numpy(dtype=float)
        if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError("Expected finite metric scores from 0 to 1.")
    except (ValueError, csv.Error) as exc:
        raise ValueError(f"{directory / csv_name}: {exc}") from exc

    try:
        with BytesIO(artifacts[archive_name]) as stream:
            archive = np.load(stream, allow_pickle=False)
            if not isinstance(archive, NpzFile):
                raise ValueError("Expected an NPZ archive.")
            with archive:
                fields = {"classifiers", "classes", "confusion_matrices", "predictions"}
                if len(archive.files) != len(fields) or set(archive.files) != fields:
                    raise ValueError("Unexpected archive fields.")
                for key in ("classifiers", "classes"):
                    values = archive[key]
                    if (
                        not isinstance(values, np.ndarray) or values.dtype.kind != "U"
                        or values.ndim != 1 or values.tolist() != summary[key]
                    ):
                        raise ValueError(f"{key} do not match summary.json.")
                matrices = archive["confusion_matrices"]
                predictions = archive["predictions"]

        model_count = len(classifiers)
        class_count = len(classes)
        if (
            not isinstance(matrices, np.ndarray)
            or matrices.shape != (model_count, class_count, class_count)
            or matrices.dtype.kind not in "iu"
            or (matrices < 0).any() or (matrices > test_count).any()
        ):
            raise ValueError("Unexpected confusion matrix shape or counts.")
        if (
            not isinstance(predictions, np.ndarray)
            or predictions.shape != (model_count, test_count)
            or predictions.dtype.kind != "U" or not np.isin(predictions, classes).all()
        ):
            raise ValueError("Predictions must align with classifiers, classes, and test IDs.")
        actual_counts = matrices.sum(axis=2)
        if not (actual_counts == actual_counts[0]).all():
            raise ValueError("Confusion matrices must agree on actual genre counts.")
        for matrix, predicted in zip(matrices, predictions):
            counts = Counter(predicted)
            if not np.array_equal(matrix.sum(axis=0), [counts[label] for label in classes]):
                raise ValueError("Confusion matrix counts do not match predictions.")
    except (ValueError, BadZipFile, EOFError, ZlibError) as exc:
        raise ValueError(f"{directory / archive_name}: {exc}") from exc

    png = artifacts[image_name]
    if not png.startswith(bytes.fromhex("89504e470d0a1a0a")):
        raise ValueError(f"{directory / image_name}: expected a PNG image.")

    return {
        "metrics": metrics,
        "cms": dict(zip(classifiers, matrices)),
        "predictions": dict(zip(classifiers, predictions)),
        "classes": classes,
        "train_ids": summary["train_ids"],
        "test_ids": summary["test_ids"],
        "config": config,
        "png_bytes": png,
    }
