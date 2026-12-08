import numpy as np
from numba import njit, prange


@njit(cache=True, inline="always")
def _squared_distance(point, center, limit):
    distance = 0.0
    # Test the leading coordinates before computing the remaining terms.
    prefix = min(4, len(point))
    for dimension in range(prefix):
        delta = point[dimension] - center[dimension]
        distance += delta * delta
    if distance > limit:
        return np.inf
    for dimension in range(prefix, len(point)):
        delta = point[dimension] - center[dimension]
        distance += delta * delta
    return distance


@njit(cache=True, inline="always")
def _nearest_two(point, centers, roundoff):
    best, second, label = np.inf, np.inf, 0
    for index, center in enumerate(centers):
        distance = _squared_distance(point, center, second)
        if distance < best:
            best, second, label = distance, best, index
        elif distance < second:
            second = distance
    return label, np.sqrt(best) * (1 + roundoff), np.sqrt(second) * (1 - roundoff)


@njit(cache=True, parallel=True)
def initial_bounds(points, centers, roundoff):
    labels = np.empty(len(points), np.intp)
    upper = np.empty(len(points))
    lower = np.empty(len(points))
    for i in prange(len(points)):
        labels[i], upper[i], lower[i] = _nearest_two(points[i], centers, roundoff)
    return labels, upper, lower


@njit(cache=True, parallel=True)
def update_bounds(points, centers, labels, upper, lower, movement, competitor_move, separation, roundoff):
    changed = evaluations = 0
    for i in prange(len(points)):
        label = labels[i]
        # Pad the bounds outward so rounding near a tie triggers a full search.
        upper[i] = (upper[i] + movement[label]) * (1 + roundoff)
        lower[i] = max(0.0, lower[i] - competitor_move[label]) * (1 - roundoff)
        threshold = max(lower[i], separation[label])
        if upper[i] < threshold:
            continue
        squared = _squared_distance(points[i], centers[label], np.inf)
        evaluations += 1
        upper[i] = np.sqrt(squared) * (1 + roundoff)
        if upper[i] < threshold:
            continue

        labels[i], upper[i], lower[i] = _nearest_two(points[i], centers, roundoff)
        evaluations += len(centers)
        changed += int(labels[i] != label)
    return changed, evaluations


@njit(cache=True)
def weighted_centers(weighted_points, weights, labels, centers):
    sums = np.zeros_like(centers)
    counts = np.zeros(len(centers), np.int64)
    for i, label in enumerate(labels):
        counts[label] += weights[i]
        for dimension in range(centers.shape[1]):
            sums[label, dimension] += weighted_points[i, dimension]
    result = centers.copy()
    for label, count in enumerate(counts):
        if count:
            result[label] = sums[label] / count
    return result
