import numpy as np
import numba
from scipy.spatial.distance import cdist

from ._distance_bounds import initial_bounds, update_bounds, weighted_centers
from .lloyd import Fit, assign


class CompressedLloyd:
    """Lloyd updates on unique rows, weighted by their input multiplicities."""

    def __init__(self, points):
        self.points, inverse, self.weights = np.unique(
            points, axis=0, return_inverse=True, return_counts=True,
        )
        self.inverse = inverse.reshape(-1)
        self.weighted_points = self.points * self.weights[:, None]
        self.roundoff = 8 * self.points.shape[1] * np.finfo(float).eps
        self.threads = min(4, numba.get_num_threads())

    def initial_distances(self, centers):
        return assign(self.points, centers)[1][self.inverse]

    def fit(self, initial_centers, max_iter):
        previous_threads = numba.get_num_threads()
        numba.set_num_threads(self.threads)
        try:
            return self._fit(initial_centers, max_iter)
        finally:
            numba.set_num_threads(previous_threads)

    def _fit(self, initial_centers, max_iter):
        centers = initial_centers.copy()
        k = len(centers)
        labels, upper, lower = initial_bounds(self.points, centers, self.roundoff)
        evaluations = len(self.points) * k
        converged = False

        for iteration in range(1, max_iter + 1):
            new_centers = weighted_centers(self.weighted_points, self.weights, labels, centers)
            movement = np.linalg.norm(new_centers - centers, axis=1) * (1 + self.roundoff)
            centers = new_centers
            most_moved = movement.argmax()
            competitor_move = np.full(k, movement[most_moved])
            competitor_move[most_moved] = np.delete(movement, most_moved).max(initial=0)
            between = cdist(centers, centers)
            np.fill_diagonal(between, np.inf)
            half_separation = between.min(axis=1) * (0.5 * (1 - self.roundoff))
            changed, computed = update_bounds(
                self.points, centers, labels, upper, lower, movement, competitor_move, half_separation, self.roundoff,
            )
            evaluations += computed
            converged = changed == 0
            if converged:
                break

        delta = self.points - centers[labels]
        residuals = np.einsum("ij,ij->i", delta, delta)
        evaluations += len(self.points)
        return Fit(centers, labels[self.inverse], residuals[self.inverse], iteration, evaluations, converged)
