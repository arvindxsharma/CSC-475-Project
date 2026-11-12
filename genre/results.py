"""Save reproducible genre classification results."""

from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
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
