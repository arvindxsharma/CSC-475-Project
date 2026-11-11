"""Train/test splitting and evaluation for genre classification."""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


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
