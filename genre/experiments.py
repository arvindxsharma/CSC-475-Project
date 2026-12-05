"""Train/test splitting and evaluation for genre classification."""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def split_ids(
    labels, test_size: float | int = 0.25, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Return stratified train and test indices with every genre in both sets."""
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError("labels must be a one-dimensional sequence of genres")

    try:
        train_indices, test_indices = train_test_split(
            np.arange(labels.size),
            test_size=test_size,
            stratify=labels,
            random_state=seed,
        )
    except ValueError as exc:
        raise ValueError(f"Cannot stratify the train/test split: {exc}") from exc

    genres = set(labels.tolist())
    missing_train = genres.difference(labels[train_indices])
    missing_test = genres.difference(labels[test_indices])
    if missing_train or missing_test:
        raise ValueError(
            "Stratified split is missing genres "
            f"(train: {sorted(missing_train)}, test: {sorted(missing_test)}). "
            "Adjust test_size or add more tracks to the missing genres."
        )

    return train_indices, test_indices



def build_naive_bayes() -> Pipeline:
    """Return a fresh pipeline that scales features before Gaussian Naive Bayes."""
    return make_pipeline(StandardScaler(), GaussianNB())


def evaluate_predictions(y_true, y_pred, classes) -> dict:
    """Score aligned labels using the given class order for both matrix axes.

    Classes absent from both inputs contribute zero to the macro F1 average.
    """
    actual = np.asarray(y_true)
    predictions = np.asarray(y_pred)
    classes = np.asarray(classes)

    if actual.ndim != 1 or predictions.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional label sequences")
    if actual.size == 0 or actual.size != predictions.size:
        raise ValueError("y_true and y_pred must have the same nonzero length")
    if classes.ndim != 1 or classes.size == 0:
        raise ValueError("classes must be a nonempty one-dimensional sequence")

    class_set = set(classes.tolist())
    if len(class_set) != classes.size:
        raise ValueError("classes must contain unique labels")

    observed = set(actual.tolist()) | set(predictions.tolist())
    unknown = observed - class_set
    if unknown:
        raise ValueError(f"Labels absent from classes: {sorted(unknown, key=repr)}")

    return {
        "accuracy": float(accuracy_score(actual, predictions)),
        "macro_f1": float(
            f1_score(actual, predictions, labels=classes, average="macro", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(actual, predictions, labels=classes),
        "predictions": predictions.copy(),
    }


def run_naive_bayes(Xtr, ytr, Xte, yte, classes) -> dict:
    """Fit the genre baseline on training tracks and score held-out tracks."""
    model = build_naive_bayes()
    model.fit(Xtr, ytr)
    return evaluate_predictions(yte, model.predict(Xte), classes)


def get_classifiers(seed: int = 0) -> dict[str, Pipeline]:
    """Return fresh classifier pipelines in their comparison order."""
    return {
        "Naive Bayes": build_naive_bayes(),
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000)
        ),
        "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=seed)),
        "Random Forest": make_pipeline(
            StandardScaler(),
            RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1),
        ),
    }


def compare_classifiers(
    Xtr, ytr, Xte, yte, classes, seed: int = 0
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Fit each model on the shared split and return metrics, matrices, and predictions."""
    rows = []
    confusion_matrices = {}
    predictions = {}

    for name, model in get_classifiers(seed).items():
        try:
            model.fit(Xtr, ytr)
            predicted = model.predict(Xte)
        except ValueError as exc:
            raise ValueError(f"{name} failed on the shared split: {exc}") from exc

        result = evaluate_predictions(yte, predicted, classes)
        rows.append({
            "classifier": name,
            "accuracy": result["accuracy"],
            "macro_f1": result["macro_f1"],
        })
        confusion_matrices[name] = result["confusion_matrix"]
        predictions[name] = result["predictions"]

    return pd.DataFrame(rows), confusion_matrices, predictions


def fit_and_time_classifier(model: Pipeline, Xtr, ytr, Xte, yte, classes) -> dict:
    """Measure one pipeline's fit and prediction times and score its predictions.

    Pass an unfitted estimator. Timings include pipeline preprocessing and
    cover only the fit and predict calls. Prediction time per track is the
    batch prediction time divided by the number of test tracks.
    """
    start = perf_counter()
    model.fit(Xtr, ytr)
    train_s = perf_counter() - start

    start = perf_counter()
    predicted = model.predict(Xte)
    predict_s = perf_counter() - start

    result = evaluate_predictions(yte, predicted, classes)
    return {
        **result,
        "train_s": train_s,
        "predict_s": predict_s,
        "predict_ms_per_track": 1000 * predict_s / len(result["predictions"]),
    }


def run_scaling_experiment(
    Xtr, ytr, Xte, yte, classes,
    fractions=(0.1, 0.25, 0.5, 1.0), repeats: int = 3, seed: int = 0,
) -> pd.DataFrame:
    """Benchmark fresh models on nested training subsets and a fixed test set.

    Each fraction uses the whole-track count rounded down. Smaller subsets
    preserve every training genre when the requested count permits it.
    Repeats keep the model seed fixed and report median wall-clock timings.
    Skipped runs retain their requested count and a reason in the error column.
    """
    Xtr, ytr, Xte, yte, classes = map(np.asarray, (Xtr, ytr, Xte, yte, classes))
    if (
        Xtr.ndim != 2 or Xte.ndim != 2 or ytr.ndim != 1 or yte.ndim != 1
        or len(Xtr) != len(ytr) or len(Xte) != len(yte)
        or not len(ytr) or not len(yte) or Xtr.shape[1] != Xte.shape[1]
    ):
        raise ValueError("Provide aligned, nonempty train and test arrays with the same features.")
    if (
        classes.ndim != 1 or len(classes) < 2
        or len(set(classes)) != len(classes) or set(classes) != set(ytr)
    ):
        raise ValueError("classes must match the distinct training genres (at least two).")
    if not set(yte).issubset(classes):
        raise ValueError("Test genres must appear in classes.")

    fractions = tuple(fractions)
    if not fractions or any(not 0 < fraction <= 1 for fraction in fractions):
        raise ValueError("Training fractions must be greater than 0 and at most 1.")
    if isinstance(repeats, bool) or not isinstance(repeats, (int, np.integer)) or repeats < 1:
        raise ValueError("repeats must be a positive integer.")

    rng = np.random.default_rng(seed)
    shuffled_genres = []
    priorities = []
    for genre in classes:
        indices = rng.permutation(np.flatnonzero(ytr == genre))
        shuffled_genres.append(indices)
        # Include one track per genre first, then interleave the remaining
        # tracks in proportion to how many each genre has left.
        genre_priority = np.zeros(len(indices))
        if len(indices) > 1:
            genre_priority[1:] = (np.arange(len(indices) - 1) + 0.5) / (len(indices) - 1)
        priorities.append(genre_priority)
    order = np.concatenate(shuffled_genres)[np.argsort(np.concatenate(priorities), kind="stable")]

    metrics = ("accuracy", "macro_f1", "train_s", "predict_s", "predict_ms_per_track")
    rows = []
    for fraction in fractions:
        n_train = int(len(ytr) * fraction)
        indices = np.sort(order[:n_train])
        subset_X, subset_y = Xtr[indices], ytr[indices]
        model_sets = [get_classifiers(seed) for _ in range(repeats)]
        for name, model in model_sets[0].items():
            row = {
                "classifier": name, "fraction": fraction, "n_train": n_train,
                "n_test": len(yte), **dict.fromkeys(metrics, np.nan), "error": None,
            }
            estimator = model.steps[-1][1]
            if n_train < len(classes):
                row["error"] = f"Need at least {len(classes)} training tracks to include every genre."
            elif isinstance(estimator, KNeighborsClassifier) and n_train < estimator.n_neighbors:
                row["error"] = f"Need at least {estimator.n_neighbors} training tracks for {name}."
            else:
                try:
                    runs = [
                        fit_and_time_classifier(models[name], subset_X, subset_y, Xte, yte, classes)
                        for models in model_sets
                    ]
                except ValueError as exc:
                    raise ValueError(f"{name} failed at {fraction:g} training fraction: {exc}") from exc
                row.update({
                    key: float(np.mean([run[key] for run in runs]))
                    for key in metrics[:2]
                })
                row.update({
                    key: float(np.median([run[key] for run in runs]))
                    for key in metrics[2:]
                })
            rows.append(row)

    return pd.DataFrame(rows)


def run_augmentation_experiment(
    Xtr, ytr, Xte, yte, classes, augmented: dict, *, train_ids, test_ids, seed: int = 0,
) -> pd.DataFrame:
    """Compare the original training set with pitch, time, and both variants.

    Pass the output of build_augmented_features and the IDs for both splits.
    Every variant must come from a training track and retain its genre label.
    Each condition fits fresh classifiers with the same seed and scores the
    original test set. Timings cover one fit and one prediction per model.
    """
    Xtr, ytr, Xte, yte, classes, train_ids, test_ids = map(
        np.asarray, (Xtr, ytr, Xte, yte, classes, train_ids, test_ids)
    )
    if (
        Xtr.ndim != 2 or Xte.ndim != 2 or ytr.ndim != 1 or yte.ndim != 1
        or len(Xtr) != len(ytr) or len(Xte) != len(yte)
        or not len(ytr) or not len(yte) or Xtr.shape[1] != Xte.shape[1]
    ):
        raise ValueError("Provide aligned, nonempty train and test arrays with the same features.")
    if (
        classes.ndim != 1 or len(classes) < 2 or len(set(classes)) != len(classes)
        or set(classes) != set(ytr) or not set(yte).issubset(classes)
    ):
        raise ValueError("classes must match the training genres and cover every test genre.")
    for name, ids, labels in (("train_ids", train_ids, ytr), ("test_ids", test_ids, yte)):
        if (
            ids.shape != labels.shape or ids.dtype.kind != "U"
            or any(not track_id.strip() for track_id in ids) or len(set(ids)) != len(ids)
        ):
            raise ValueError(f"{name} must provide one unique, nonblank track ID per row.")
    if set(train_ids).intersection(test_ids):
        raise ValueError("Training and test track IDs must be disjoint.")

    label_by_id = dict(zip(train_ids, ytr))
    groups = {}
    for kind in ("pitch", "time"):
        group = augmented.get(kind)
        if not isinstance(group, dict) or not {"X", "ids", "y"}.issubset(group):
            raise ValueError(f"Augmented {kind} features must provide X, ids, and y.")
        features, ids, labels = (np.asarray(group[key]) for key in ("X", "ids", "y"))
        if (
            features.ndim != 2 or features.shape[1] != Xtr.shape[1]
            or ids.shape != (len(features),) or labels.shape != (len(features),)
        ):
            raise ValueError(f"Augmented {kind} features, IDs, and labels must align.")
        for track_id, label in zip(ids, labels):
            if track_id not in label_by_id:
                raise ValueError(f"Augmented {kind} source {track_id!r} is not a training track.")
            if label != label_by_id[track_id]:
                raise ValueError(f"Augmented {kind} label differs from its source {track_id!r}.")
        groups[kind] = (features, labels)

    conditions = {"none": (), "pitch": ("pitch",), "time": ("time",), "pitch+time": ("pitch", "time")}
    metrics = ("accuracy", "macro_f1", "train_s", "predict_s", "predict_ms_per_track")
    rows = []
    for condition, kinds in conditions.items():
        condition_X = np.concatenate([Xtr, *(groups[kind][0] for kind in kinds)])
        condition_y = np.concatenate([ytr, *(groups[kind][1] for kind in kinds)])
        n_train = len(condition_y)
        missing = [kind for kind in kinds if not len(groups[kind][0])]
        for name, model in get_classifiers(seed).items():
            row = {
                "augmentation": condition, "classifier": name, "n_train": n_train,
                "n_augmented": n_train - len(ytr), "n_test": len(yte),
                **dict.fromkeys(metrics, np.nan), "error": None,
            }
            estimator = model.steps[-1][1]
            if missing:
                row["error"] = f"No usable {' or '.join(missing)} variants."
            elif isinstance(estimator, KNeighborsClassifier) and n_train < estimator.n_neighbors:
                row["error"] = f"Need at least {estimator.n_neighbors} training rows for {name}."
            else:
                try:
                    result = fit_and_time_classifier(model, condition_X, condition_y, Xte, yte, classes)
                except ValueError as error:
                    raise ValueError(f"{name} failed for the {condition} condition: {error}") from error
                row.update({key: result[key] for key in metrics})
            rows.append(row)

    return pd.DataFrame(rows)
