from dataclasses import dataclass
from math import sqrt

import numpy as np

from .pool import PoolVariant


@dataclass(frozen=True)
class PickEvidence:
    sse_gaps: np.ndarray
    capped_gaps: np.ndarray
    core_count: np.ndarray
    neighborhood_count: np.ndarray
    row_count: int
    scale_squared: float

    @classmethod
    def from_pool(cls, pool, sse, capped, scale_squared):
        columns = pool.squared_distances
        gaps = columns[pool.indices]
        return cls(
            sse_gaps=gaps[np.ix_(sse, capped)].min(axis=1),
            capped_gaps=gaps[np.ix_(capped, sse)].min(axis=1),
            core_count=np.count_nonzero(columns <= scale_squared, axis=0),
            neighborhood_count=np.count_nonzero(columns <= 4 * scale_squared, axis=0),
            row_count=len(columns),
            scale_squared=scale_squared,
        )


@dataclass(frozen=True)
class PickRule:
    name: str
    separation: float
    min_core_fraction: float

    def choose(self, evidence, sse, capped):
        """Favor SSE only when its distinct centers have support and preserve capped coverage."""
        gap = self.separation * sqrt(evidence.scale_squared)
        sse_only = sse[np.sqrt(evidence.sse_gaps) >= gap]
        if not sse_only.size:
            return "capped", "no_distinct_sse_center"
        supported = ((evidence.core_count >= max(8, self.min_core_fraction * evidence.row_count))
                     & (evidence.core_count >= 0.35 * evidence.neighborhood_count))
        if not supported[sse_only].all():
            return "capped", "weak_sse_support"
        capped_only = capped[np.sqrt(evidence.capped_gaps) >= gap]
        if supported[capped_only].any():
            return "capped", "supported_capped_center"
        return "sse", "supported_sse_center"


def pick_sources(pilot):
    size, = pilot["pool_sizes"]
    cap, = pilot["cutoff_multipliers"]
    tail, = pilot["tail_proposals"]
    return {
        "sse": PoolVariant(size, None, 0, tail_proposals=tail).name,
        "capped": PoolVariant(size, cap, 0, tail_proposals=tail).name,
    }
