from dataclasses import dataclass, replace
from itertools import cycle
from math import isfinite

import numpy as np
from scipy.spatial.distance import cdist, pdist, squareform

from ..optimization.lloyd import lloyd
from .base import Initializer, PreparedInitializer, Seeding
from .capped_greedy_pp import CappedGreedyPlusPlusInitializer
from .capped_pp import capped_weights


@dataclass(frozen=True)
class CandidatePool:
    indices: np.ndarray
    squared_distances: np.ndarray
    distance_evaluations: int

    def prune(self, k, cutoff):
        """Remove the candidate whose deletion has the smallest cost increase."""
        distances = self.squared_distances if cutoff is None else np.minimum(self.squared_distances, cutoff)
        active = np.arange(len(self.indices))
        rows = np.arange(len(distances))
        while len(active) > k:
            current = distances[:, active]
            owners = current.argmin(axis=1)
            next_cost = np.partition(current, 1, axis=1)[:, 1]
            increase = np.bincount(owners, weights=next_cost - current[rows, owners], minlength=len(active))
            active = np.delete(active, increase.argmin())
        return tuple(self.indices[active].tolist())


class MixedPoolSampler:
    """Draw a capped/uniform prefix and optional local-support replacements."""

    def draw(self, points, size, replacements, scale_squared, rng):
        indices = np.empty(size, dtype=int)
        distances = np.empty((size, len(points)))
        available = np.ones(len(points), dtype=bool)
        nearest = np.full(len(points), np.inf)
        proposals = cycle((None, 1, 2, 8))
        work = size * len(points)
        for step in range(size):
            if step < size - replacements:
                cap = next(proposals)
                weights = None if cap is None else capped_weights(nearest, cap)
                if weights is None or (total := weights.sum()) == 0:
                    index = rng.choice(np.flatnonzero(available))
                else:
                    index = rng.choice(len(points), p=weights / total)
            else:
                index, comparisons = self._supported_tail(points, available, nearest, scale_squared)
                work += comparisons
            indices[step] = index
            available[index] = False
            distances[step] = cdist(points, points[[index]], metric="sqeuclidean")[:, 0]
            np.minimum(nearest, distances[step], out=nearest)
        return CandidatePool(indices, distances.T, work)

    @staticmethod
    def _supported_tail(points, available, nearest, scale_squared):
        remaining = np.flatnonzero(available)
        size = min(256, len(remaining))
        tail = remaining[np.argpartition(nearest[remaining], -size)[-size:]]
        if size == 1:
            return int(tail[0]), 0
        distances = pdist(points[tail], metric="sqeuclidean")
        neighbor = min(12, size - 1)
        local = np.partition(squareform(distances), neighbor, axis=1)[:, neighbor]
        scores = nearest[tail] / np.maximum(local, scale_squared)
        return int(tail[scores.argmax()]), int(distances.size)


@dataclass(frozen=True)
class PoolSeeding(Seeding):
    pool_indices: tuple[int, ...]
    replacement_draws: int
    pruning_cutoff: float | None


class PoolInitializer(Initializer):
    """Build a mixed candidate pool and prune it by SSE or capped SSE."""

    def __init__(self, replacement_draws=1, *, cutoff_multiplier=None):
        if replacement_draws != "known_rare_count" and (type(replacement_draws) is not int or replacement_draws < 0):
            raise ValueError("replacement_draws must be nonnegative or 'known_rare_count'")
        if cutoff_multiplier is not None and (
            type(cutoff_multiplier) not in (int, float) or not isfinite(cutoff_multiplier) or cutoff_multiplier <= 0
        ):
            raise ValueError("cutoff_multiplier must be positive and finite")
        self.replacement_draws = replacement_draws
        self.cutoff_multiplier = cutoff_multiplier
        self.sampler = MixedPoolSampler()

    def prepare(self, points, k, *, known_rare_count=None):
        if not 1 <= k <= len(points):
            raise ValueError("k must be between 1 and the number of rows")
        replacements = known_rare_count if self.replacement_draws == "known_rare_count" else self.replacement_draws
        if type(replacements) is not int or not 0 <= replacements <= k:
            raise ValueError("Supply a known rare count between zero and k, or configure a fixed replacement count")
        size = min(3 * k, len(points))
        replacements = min(replacements, size - 1)
        scale, setup_work = self._scale(points, k) if replacements or self.cutoff_multiplier else (None, 0)
        cutoff = self.cutoff_multiplier * scale if self.cutoff_multiplier else None

        def seed(rng):
            pool = self.sampler.draw(points, size, replacements, scale, rng)
            return PoolSeeding(pool.prune(k, cutoff), pool.distance_evaluations, tuple(pool.indices.tolist()),
                               replacements, cutoff)

        return PreparedInitializer(seed, setup_work)

    def _seed(self, points, k, rng):
        prepared = self.prepare(points, k)
        result = prepared.seed(rng)
        return replace(result, distance_evaluations=result.distance_evaluations + prepared.distance_evaluations)

    @staticmethod
    def _scale(points, k):
        start = CappedGreedyPlusPlusInitializer(8).seed(points, k, np.random.default_rng(0))
        fit = lloyd(points, points[list(start.indices)], 5)
        scale = max(float(np.median(fit.squared_distances)), np.finfo(float).tiny)
        return scale, start.distance_evaluations + fit.distance_evaluations
