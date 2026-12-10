from dataclasses import dataclass
from itertools import cycle

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist, pdist, squareform

from .capped_pp import capped_weights


@dataclass(frozen=True)
class CandidatePool:
    indices: np.ndarray
    squared_distances: np.ndarray
    proposal_distance_evaluations: int = 0


@dataclass(frozen=True)
class PoolVariant:
    size: int
    cutoff_multiplier: float | None
    protection_strength: float
    coherent_cutoff_multiplier: float | None = None
    tail_proposals: int = 0

    @property
    def prefix(self):
        suffix = f"_tail_{self.tail_proposals}" if self.tail_proposals else ""
        return f"pool_{self.size}{suffix}"

    @property
    def name(self):
        objective = ("sse" if self.cutoff_multiplier is None
                     else f"cap_{str(self.cutoff_multiplier).removesuffix('.0')}")
        if self.coherent_cutoff_multiplier is not None:
            suffix = f"_coherent_{str(self.coherent_cutoff_multiplier).removesuffix('.0')}"
        else:
            suffix = "_protect" if self.protection_strength else ""
        return f"{self.prefix}_{objective}{suffix}"


def pool_variants(pilot):
    for size in pilot["pool_sizes"]:
        for tail in (0, *pilot.get("tail_proposals", [])):
            for cutoff in (None, *pilot["cutoff_multipliers"]):
                yield PoolVariant(size, cutoff, 0, tail_proposals=tail)
                if "protection_strength" in pilot:
                    yield PoolVariant(size, cutoff, pilot["protection_strength"], tail_proposals=tail)
                if cutoff is not None:
                    for higher in pilot.get("coherent_cutoff_multipliers", []):
                        yield PoolVariant(size, cutoff, 0, higher, tail)


def _tail_candidate(points, available, nearest, scale_squared):
    remaining = np.flatnonzero(available)
    tail_size = min(256, len(remaining))
    tail = remaining[np.argpartition(nearest[remaining], -tail_size)[-tail_size:]]
    if tail_size == 1:
        return int(tail[0]), 0
    pair_distances = pdist(points[tail], metric="sqeuclidean")
    neighbor = min(12, tail_size - 1)
    local_squared = np.partition(squareform(pair_distances), neighbor, axis=1)[:, neighbor]
    scores = nearest[tail] / np.maximum(local_squared, scale_squared)
    return int(tail[scores.argmax()]), pair_distances.size


def mixed_pool(points, size, rng, *, tail_proposals=0, scale_squared=None):
    """Cycle through mixed draws, with optional local-support proposals at the end."""
    if not 1 <= size <= len(points):
        raise ValueError("Pool size must be between 1 and the number of rows")
    if not 0 <= tail_proposals < size:
        raise ValueError("Tail proposals must leave at least one regular pool draw")
    if tail_proposals and (scale_squared is None or not np.isfinite(scale_squared) or scale_squared <= 0):
        raise ValueError("Tail proposals require a positive, finite squared scale")
    indices = np.empty(size, dtype=int)
    # Each column is contiguous, and every distance calculated here can be reused by pruning.
    distances = np.empty((size, len(points)))
    available = np.ones(len(points), dtype=bool)
    nearest = np.full(len(points), np.inf)
    proposals = cycle((None, 1, 2, 8))
    proposal_work = 0
    for i in range(size):
        if i < size - tail_proposals:
            cap = next(proposals)
            weights = None if cap is None else capped_weights(nearest, cap)
            total = 0 if weights is None else weights.sum()
            index = rng.choice(np.flatnonzero(available)) if total == 0 else rng.choice(len(points), p=weights / total)
        else:
            index, work = _tail_candidate(points, available, nearest, scale_squared)
            proposal_work += work
        indices[i] = index
        available[index] = False
        distances[i] = cdist(points, points[[index]], metric="sqeuclidean")[:, 0]
        np.minimum(nearest, distances[i], out=nearest)
    return CandidatePool(indices, distances.T, proposal_work)


def prune_candidates(pool, k, cutoff=None, *, protection=None):
    """Remove the candidate with the smallest increase in the chosen objective."""
    if not 1 <= k <= len(pool.indices):
        raise ValueError("k must be between 1 and the pool size")
    distances = pool.squared_distances
    if cutoff is not None:
        distances = np.minimum(distances, cutoff)
    if protection is not None:
        scale, strength = protection
        coherent = _coherent_cells(pool, scale)
        gaps = pool.squared_distances[pool.indices]
        np.fill_diagonal(gaps, np.inf)
        penalty = strength * scale * len(distances) / k
    active = np.arange(len(pool.indices))
    rows = np.arange(len(distances))
    while len(active) > k:
        current = distances[:, active]
        owners = current.argmin(axis=1)
        next_cost = np.partition(current, 1, axis=1)[:, 1]
        increase = np.bincount(owners, weights=next_cost - current[rows, owners], minlength=len(active))
        if protection is not None:
            separated = gaps[np.ix_(active, active)].min(axis=1) >= 16 * scale
            increase += penalty * (coherent[active] & separated)
        active = np.delete(active, increase.argmin())
    return active


def _cell_support(pool, scale_squared):
    distances = pool.squared_distances
    owners = distances.argmin(axis=1)
    residuals = distances[np.arange(len(distances)), owners]
    mass = np.bincount(owners, minlength=len(pool.indices))
    core = np.bincount(owners[residuals <= 4 * scale_squared], minlength=len(pool.indices))
    return owners, mass, (mass >= 5) & (core >= 0.9 * mass)


def _coherent_cells(pool, scale_squared):
    return _cell_support(pool, scale_squared)[2]


def coherent_cutoffs(pool, scale_squared, low, high):
    """Raise the loss cap for rows represented by a coherent pool cell."""
    owners, _, coherent = _cell_support(pool, scale_squared)
    return np.where(coherent[owners], high, low)[:, None]


def coherent_group_alert(pool, k, scale_squared):
    """Find extra plausible groups in the full pool regardless of pruning."""
    _, mass, coherent = _cell_support(pool, scale_squared)
    candidates = np.flatnonzero(coherent)
    if not len(candidates):
        return 0, ()
    gaps = pool.squared_distances[np.ix_(pool.indices[candidates], candidates)]
    count, memberships = connected_components(gaps <= 4 * scale_squared, directed=False)
    support = np.bincount(memberships, weights=mass[candidates])
    ranked = np.argsort(-support, kind="stable")
    threshold = min(0.04 * len(pool.squared_distances), 0.75 * support[ranked[k - 1]]) if count > k else np.inf
    competitors = ranked[k:][support[ranked[k:]] >= max(10, threshold)]
    if not len(competitors):
        return count, ()
    representatives = []
    for group in (ranked[k - 1], *competitors):
        cells = candidates[memberships == group]
        representatives.append(int(pool.indices[cells[mass[cells].argmax()]]))
    return count, tuple(representatives)


def ambiguous_candidates(pool, kept, scale_squared):
    """Flag coherent, separated cells represented only in the discarded pool."""
    gap = pool.squared_distances[np.ix_(pool.indices, kept)].min(axis=1)
    flagged = _coherent_cells(pool, scale_squared) & (gap >= 16 * scale_squared)
    flagged[kept] = False
    return tuple(pool.indices[flagged].tolist())
