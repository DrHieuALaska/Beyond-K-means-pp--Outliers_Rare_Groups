from bisect import bisect_right
from math import exp

import numpy as np

from . import ARCHIVE_URL
from .model import Dataset


def _microsoft_rand(seed):
    """Yield the fractions used by the Windows C runtime in the archived code."""
    while True:
        seed = (214013 * seed + 2531011) & 0xFFFFFFFF
        yield ((seed >> 16) & 0x7FFF) / 32767


def load_norm25():
    # The archive starts at the default C runtime seed and interleaves each
    # center draw with its 400 observations. The normal sampler uses a CDF grid.
    rng = _microsoft_rand(1)
    grid = [-25 + 50 * i / 49999 for i in range(50001)]
    cdf = [0.0]
    for x in grid:
        cdf.append(cdf[-1] + exp(-x * x / 2))

    def normal():
        target = next(rng) * cdf[50000]
        i = bisect_right(cdf, target, 0, 50000) - 1
        width = cdf[i + 1] - cdf[i]
        if width == 0:
            return grid[i]
        return grid[i] + (grid[i + 1] - grid[i]) * (target - cdf[i]) / width

    means = np.empty((25, 15))
    points = np.empty((10000, 15))
    for j in range(25):
        mean = [500 * next(rng) for _ in range(15)]
        means[j] = mean
        for row in range(j * 400, (j + 1) * 400):
            points[row] = [value + normal() for value in mean]
    labels = np.repeat(np.arange(25), 400)
    return Dataset(points, labels, means, metadata={
        "source_url": ARCHIVE_URL, "generator": "archived Norm25, Microsoft C rand", "generator_seed": 1,
    })
