from math import sqrt

import numpy as np
from scipy.spatial.distance import cdist

from .model import Dataset


def _boundary_distance(directions, means, radius):
    # Intersect each ray with the ball around every mean and take the farthest
    # exit. At the exit, the nearest-mean distance equals radius.
    projection = directions @ means.T
    discriminant = radius**2 - np.sum(means**2, axis=1) + projection**2
    exits = projection + np.sqrt(np.maximum(discriminant, 0))
    return np.max(np.where(discriminant >= 0, exits, -np.inf), axis=1)


def _component_height(distance_rms):
    # The upper common means sit at (+/-2, 2) in RMS-radius units.
    return 2 + sqrt((distance_rms - 2) * (distance_rms + 2))


def make_mixture(scenario, seed, n_inliers):
    geometry_seed, inlier_seed, contamination_seed = np.random.SeedSequence(seed).spawn(3)
    geometry = np.random.default_rng(geometry_seed)
    inlier_rng = np.random.default_rng(inlier_seed)
    outlier_rng = np.random.default_rng(contamination_seed)
    dimension = scenario["dimension"]
    radius = sqrt(dimension)  # Unit standard deviation in each feature.
    axes, _ = np.linalg.qr(geometry.standard_normal((dimension, 2)))
    rare_fraction = scenario.get("rare_fraction")
    if rare_fraction is None:
        angles = 2 * np.pi * np.arange(5) / 5
        layout = 3 * np.column_stack((np.cos(angles), np.sin(angles)))
        counts = np.full(5, n_inliers // 5)
        counts[: n_inliers % 5] += 1
    else:
        rare_distance = scenario.get("rare_distance_rms")
        rare_height = 5 if rare_distance is None else _component_height(rare_distance)
        layout = np.array([[-2, -2], [2, -2], [-2, 2], [2, 2], [0, rare_height]])
        rare_count = round(n_inliers * rare_fraction)
        common_count, remainder = divmod(n_inliers - rare_count, 4)
        counts = np.array([common_count + (i < remainder) for i in range(4)] + [rare_count])
    means = radius * layout @ axes.T
    labels = np.repeat(np.arange(5), counts)
    inliers = means[labels] + inlier_rng.standard_normal((n_inliers, dimension))

    kind = scenario["contamination"]
    fraction = scenario.get("fraction")
    n_outliers = 0
    if kind == "matched":
        n_outliers = int(counts[-1]) if fraction is None else round(n_inliers * fraction / (1 - fraction))
        distance = scenario.get("distance_rms")
        contaminant_height = rare_height if distance is None else _component_height(distance)
        contaminant_mean = radius * np.array([0, -contaminant_height]) @ axes.T
        outliers = contaminant_mean + outlier_rng.standard_normal((n_outliers, dimension))
    elif kind != "none":
        n_outliers = 1 if kind == "single" else round(n_inliers * fraction / (1 - fraction))
        direction_count = n_outliers if kind == "diffuse" else 1
        directions = outlier_rng.standard_normal((direction_count, dimension))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        target = scenario["distance_rms"] * radius
        distances = _boundary_distance(directions, means, target)
        outliers = directions * distances[:, None]
        if kind == "diffuse":
            outliers += directions * outlier_rng.uniform(0, 0.1 * radius, (n_outliers, 1))
        if kind == "compact":
            outliers = outliers + 0.25 * outlier_rng.standard_normal((n_outliers, dimension))

    metadata = {
        "scenario": scenario, "n_inliers": n_inliers, "n_outliers": n_outliers,
        "outlier_fraction": n_outliers / (n_inliers + n_outliers),
        "inlier_counts": counts.tolist(), "rms_radius": radius,
    }
    if n_outliers:
        realized = cdist(outliers, means).min(axis=1) / radius
        metadata["outlier_distance_rms"] = {
            "min": float(realized.min()), "median": float(np.median(realized)), "max": float(realized.max()),
        }
        inliers = np.concatenate((inliers, outliers))
        labels = np.concatenate((labels, np.full(n_outliers, -1)))
    return Dataset(inliers, labels, means, 4 if rare_fraction is not None else None, metadata)
