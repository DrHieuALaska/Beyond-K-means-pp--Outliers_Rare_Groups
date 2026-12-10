from math import sqrt

import numpy as np
from scipy.spatial.distance import cdist

from ..initialization.kmeans_pp import KMeansPlusPlusInitializer
from ..optimization.lloyd import lloyd
from .model import Dataset
from .real_world import load_spam


def _allocate(n, weights):
    boundaries = np.rint((n - len(weights)) * np.cumsum(weights)).astype(int)
    return 1 + np.diff(boundaries, prepend=0)


def _outlier_summary(points, centers, radius):
    distance = cdist(points, centers).min(axis=1) / radius
    return {"min": float(distance.min()), "median": float(np.median(distance)), "max": float(distance.max())}


def make_transfer_mixture(scenario, seed, n_inliers):
    """Construct uneven, rotated Student-t components and optional remote plumes."""
    streams = np.random.SeedSequence(seed).spawn(3)
    geometry, inlier_rng, outlier_rng = (np.random.default_rng(stream) for stream in streams)
    dimension = scenario["dimension"]
    global_rotation, _ = np.linalg.qr(geometry.standard_normal((dimension, dimension)))
    means = np.zeros((5, dimension))
    means[:, :2] = [[-9, -5], [8, -7], [-8, 7], [8, 9], [-1, 19]]
    widths = np.broadcast_to(np.array([0.75, 1.05, 0.95, 1.25, 0.6])[:, None], means.shape).copy()
    widths[:, :2] = [[2.7, 0.65], [1.8, 1.0], [2.8, 0.50], [2.2, 0.9], [1.4, 0.6]]
    radius = float(np.sqrt(np.square(widths).sum(axis=1).mean()))
    rare = scenario.get("rare_fraction")
    if rare is None:
        counts = _allocate(n_inliers, [0.32, 0.24, 0.19, 0.15, 0.10])
    else:
        rare_count = round(n_inliers * rare)
        counts = np.r_[_allocate(n_inliers - rare_count, [0.37, 0.28, 0.21, 0.14]), rare_count]
        means[-1, 1] = means[:-1, 1].max() + scenario.get("rare_distance_rms", 5) * radius

    inliers = []
    for mean, width, count, angle in zip(means, widths, counts, [25, 95, -40, 60, 15]):
        radians = np.deg2rad(angle)
        c, s = np.cos(radians), np.sin(radians)
        frame = np.array([[c, s], [-s, c]])
        # Standardize the variance of the latent Student-t coordinates before scaling.
        residual = inlier_rng.standard_t(6, size=(count, dimension)) * sqrt(2 / 3) * width
        residual[:, :2] = residual[:, :2] @ frame
        inliers.append(residual + mean)
    points = np.concatenate(inliers)
    labels = np.repeat(np.arange(5), counts)
    fraction = scenario.get("fraction", 0)
    n_outliers = round(n_inliers * fraction / (1 - fraction))
    metadata = {
        "scenario": scenario, "family": "elongated_student_t", "student_t_df": 6,
        "n_inliers": n_inliers, "n_outliers": n_outliers, "inlier_counts": counts.tolist(),
        "outlier_fraction": n_outliers / (n_inliers + n_outliers), "rms_radius": radius,
        "latent_widths": widths.tolist(), "latent_angles_degrees": [25, 95, -40, 60, 15],
    }
    if n_outliers:
        side = outlier_rng.choice([-1, 1], size=n_outliers)
        reach = outlier_rng.uniform(1, 2, n_outliers) * scenario["distance_rms"] * radius
        outliers = outlier_rng.normal(size=(n_outliers, dimension))
        outliers[:, 0] = np.where(side < 0, means[:, 0].min(), means[:, 0].max()) + side * reach
        outliers[:, 1] = -side * 2 * radius + outlier_rng.uniform(-0.35, 0.35, n_outliers) * reach
        metadata["outlier_pattern"] = "two_widening_plumes"
        metadata["outlier_distance_rms"] = _outlier_summary(outliers, means, radius)
        points = np.concatenate((points, outliers))
        labels = np.r_[labels, np.full(n_outliers, -1)]
    return Dataset(points @ global_rotation, labels, means @ global_rotation, 4 if rare is not None else None, metadata)


def make_spam_reference(data_dir, k):
    """Fit a fixed clean-feature reference once for this validation experiment."""
    clean = load_spam(data_dir, include_target=False)
    raw = clean.points
    scale = raw.std(axis=0)
    points = (raw - raw.mean(axis=0)) / np.where(scale > 0, scale, 1.0)
    seeder = KMeansPlusPlusInitializer()
    rng = np.random.default_rng(94217)
    best = None
    for _ in range(16):
        start = seeder.seed(points, k, rng)
        fit = lloyd(points, points[list(start.indices)], 300)
        if best is None or fit.squared_distances.sum() < best.squared_distances.sum():
            best = fit
    metadata = {
        **clean.metadata, "scaling": "clean_column_zscore", "partition_reference": "clean_lloyd",
        "reference_tries": 16, "reference_rng_seed": 94217, "reference_converged": best.converged,
        "reference_sse_per_point": float(best.squared_distances.mean()),
        "reference_rms_radius": float(np.sqrt(best.squared_distances.mean())),
    }
    return Dataset(points, best.labels, best.centers, metadata=metadata)


def inject_spam_artifacts(reference, scenario, seed):
    """Append rows with a single extreme standardized feature and a noisy background."""
    clean = reference.points
    n_inliers, dimension = clean.shape
    fraction = scenario.get("fraction", 0)
    n_outliers = round(n_inliers * fraction / (1 - fraction))
    points, labels = clean, reference.labels
    metadata = {
        **reference.metadata, "scenario": scenario, "family": "spambase_features",
        "n_inliers": n_inliers, "n_outliers": n_outliers, "outlier_fraction": n_outliers / (n_inliers + n_outliers),
    }
    if n_outliers:
        rng = np.random.default_rng(seed)
        radius = reference.metadata["reference_rms_radius"]
        distance = scenario["distance_rms"]
        columns = rng.integers(dimension, size=n_outliers)
        outliers = np.median(clean, axis=0) + rng.normal(0, 0.25, size=(n_outliers, dimension))
        outliers[np.arange(n_outliers), columns] = (
            clean.max(axis=0)[columns] + rng.uniform(distance, distance + 4, n_outliers) * radius
        )
        points = np.concatenate((clean, outliers))
        labels = np.r_[labels, np.full(n_outliers, -1)]
        metadata["outlier_pattern"] = "extreme_single_feature"
        metadata["outlier_distance_rms"] = _outlier_summary(outliers, reference.means, radius)
    return Dataset(points, labels, reference.means, metadata=metadata)
