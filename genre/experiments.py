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
