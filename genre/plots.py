"""Visualizations for genre classification results."""

from collections.abc import Mapping

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter
from numpy.typing import ArrayLike


def confusion_grid(
    cms: Mapping[str, ArrayLike], classes: ArrayLike, normalize: bool = True
) -> Figure:
    """Plot each model's confusion matrix using row percentages or track counts."""
    if not cms:
        raise ValueError("Provide at least one confusion matrix.")

    labels = np.asarray(classes)
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("classes must be a nonempty one-dimensional sequence.")
    class_labels = labels.tolist()
    if len(set(class_labels)) != len(class_labels):
        raise ValueError("classes must contain unique labels.")

    expected_shape = (len(class_labels), len(class_labels))
    matrices = {}
    for name, matrix in cms.items():
        counts = np.asarray(matrix)
        if counts.shape != expected_shape:
            raise ValueError(
                f"{name!r} confusion matrix must have shape {expected_shape}, "
                f"got {counts.shape}."
            )
        if (
            counts.dtype.kind not in "iuf"
            or not np.isfinite(counts).all()
            or (counts < 0).any()
        ):
            raise ValueError(f"{name!r} confusion matrix must have finite, nonnegative counts.")
        matrices[name] = counts

    columns = min(3, len(matrices))
    rows = (len(matrices) + columns - 1) // columns
    figure = Figure(figsize=(4.6 * columns, 4.2 * rows), layout="constrained")
    figure.get_layout_engine().set(h_pad=0.1, hspace=0.08)
    axes = figure.subplots(rows, columns, squeeze=False).ravel()
    active_axes = axes[:len(matrices)]
    for axis in axes[len(matrices):]:
        axis.set_visible(False)

    mode = "row percentages" if normalize else "track counts"
    figure.suptitle(f"Confusion matrices ({mode})", fontsize=15)
    ticks = range(len(class_labels))
    value_format = ".0%" if normalize else "g"
    maximum = 1.0 if normalize else max(1.0, max(counts.max() for counts in matrices.values()))

    for axis, (name, counts) in zip(active_axes, matrices.items()):
        shown = counts
        if normalize:
            totals = counts.sum(axis=1, keepdims=True, dtype=float)
            shown = np.divide(
                counts, totals, out=np.zeros_like(counts, dtype=float), where=totals != 0
            )
        image = axis.imshow(
            shown, cmap="Blues", vmin=0, vmax=maximum, interpolation="nearest"
        )
        axis.set_title(name)
        axis.set_xlabel("Predicted genre")
        axis.set_ylabel("Actual genre")
        axis.set_xticks(ticks, class_labels, rotation=45, ha="right")
        axis.set_yticks(ticks, class_labels)
        for (row, column), value in np.ndenumerate(shown):
            axis.text(
                column, row, format(value, value_format),
                ha="center", va="center", fontsize=8,
                color="white" if value > 0.55 * maximum else "#162238",
            )

    figure.colorbar(
        image,
        ax=active_axes.tolist(),
        shrink=0.8,
        label="Share of actual genre" if normalize else "Tracks",
        ticks=None if normalize else MaxNLocator(nbins=6, integer=True),
        format=PercentFormatter(1.0) if normalize else None,
    )
    return figure
