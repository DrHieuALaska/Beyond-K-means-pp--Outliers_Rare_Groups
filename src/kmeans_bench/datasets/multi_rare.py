from math import sqrt

import numpy as np
from scipy.spatial.distance import cdist

from .model import Dataset
from .synthetic import _boundary_distance


def _directions(angles):
    radians = np.deg2rad(angles)
    return np.column_stack((np.cos(radians), np.sin(radians)))


def make_multi_rare(scenario, seed, n_inliers):
    geometry, noise, contamination = (np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(3))
    dimension = scenario["dimension"]
    axes, _ = np.linalg.qr(geometry.standard_normal((dimension, 2)))
    radius = sqrt(dimension)
    rare_sizes = [round(n_inliers * fraction) for fraction in scenario["rare_fractions"]]
    n_common = 5 - len(rare_sizes)
    common_size, remainder = divmod(n_inliers - sum(rare_sizes), n_common)
    counts = [common_size + (i < remainder) for i in range(n_common)] + rare_sizes
    common_angles = 17 + 360 * np.arange(n_common) / n_common
    common = 3 * radius * _directions(common_angles) @ axes.T
    rare_rays = _directions(scenario["rare_angles_degrees"]) @ axes.T
    rare = rare_rays * _boundary_distance(rare_rays, common, scenario["rare_distance_rms"] * radius)[:, None]
    means = np.concatenate((common, rare))
    labels = np.repeat(np.arange(5), counts)

    distribution = scenario.get("distribution", "normal")
    if distribution == "student_t":
        # Vary elongation within the placement plane while preserving expected squared row radius.
        angle = np.deg2rad(31 * labels)
        long_axis = np.cos(angle)[:, None] * axes[:, 0] + np.sin(angle)[:, None] * axes[:, 1]
        short_axis = -np.sin(angle)[:, None] * axes[:, 0] + np.cos(angle)[:, None] * axes[:, 1]
        residual = noise.standard_t(6, size=(n_inliers, dimension)) * sqrt(2 / 3)
        residual += 0.3 * np.sum(residual * long_axis, axis=1)[:, None] * long_axis
        residual += (sqrt(2 - 1.3**2) - 1) * np.sum(residual * short_axis, axis=1)[:, None] * short_axis
    else:
        residual = noise.standard_normal((n_inliers, dimension))
    points = means[labels] + residual

    fraction = scenario.get("fraction", 0)
    n_outliers = round(n_inliers * fraction / (1 - fraction))
    metadata = {
        "scenario": scenario, "n_inliers": n_inliers, "n_outliers": n_outliers, "inlier_counts": counts,
        "rare_labels": list(range(n_common, 5)), "outlier_fraction": n_outliers / (n_inliers + n_outliers),
        "rms_radius": radius, "distribution": distribution,
    }
    if n_outliers:
        compact = scenario["contamination"] == "compact"
        directions = contamination.standard_normal((1 if compact else n_outliers, dimension))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        gap = scenario["distance_rms"] * radius
        target = gap if compact else contamination.uniform(gap, 1.5 * gap, (n_outliers, 1))
        outliers = directions * _boundary_distance(directions, means, target)[:, None]
        if compact:
            outliers = outliers + contamination.normal(0, 0.25, (n_outliers, dimension))
        distances = cdist(outliers, means).min(axis=1) / radius
        metadata["outlier_distance_rms"] = {
            "min": float(distances.min()), "median": float(np.median(distances)), "max": float(distances.max()),
        }
        points = np.concatenate((points, outliers))
        labels = np.r_[labels, np.full(n_outliers, -1)]
    return Dataset(points, labels, means, metadata=metadata, rare_labels=tuple(range(n_common, 5)))
