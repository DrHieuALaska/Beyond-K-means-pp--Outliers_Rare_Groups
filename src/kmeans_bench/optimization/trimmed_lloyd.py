from dataclasses import dataclass

import numpy as np

from .lloyd import Fit, assign


@dataclass(frozen=True)
class TrimmedFit(Fit):
    retained: np.ndarray


def _retained(residuals, trim_count):
    mask = np.ones(len(residuals), dtype=bool)
    if trim_count:
        mask[np.argsort(residuals, kind="stable")[-trim_count:]] = False
    return mask


def trimmed_lloyd(points, initial_centers, max_iter, trim_count):
    """Update on the rows with smallest residuals, with final labels for every row."""
    centers = initial_centers.copy()
    k = len(centers)
    if not 0 <= trim_count <= len(points) - k:
        raise ValueError("Trimming must leave at least k rows")
    labels, residuals = assign(points, centers)
    retained = _retained(residuals, trim_count)
    converged = False
    for iteration in range(1, max_iter + 1):
        active_labels = labels[retained]
        counts = np.bincount(active_labels, minlength=k)
        sums = np.zeros_like(centers)
        np.add.at(sums, active_labels, points[retained])
        np.divide(sums, counts[:, None], out=centers, where=counts[:, None] > 0)
        previous = retained
        labels, residuals = assign(points, centers)
        retained = _retained(residuals, trim_count)
        if np.array_equal(previous, retained) and np.array_equal(active_labels, labels[retained]):
            converged = True
            break
    return TrimmedFit(centers, labels, residuals, iteration, (iteration + 1) * len(points) * k, converged, retained)
