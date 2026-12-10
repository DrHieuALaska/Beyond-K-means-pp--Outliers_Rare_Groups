import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.cluster import contingency_matrix


def evaluate(dataset, indices, initial_distances, fit):
    metrics = {
        "initial_sse": float(initial_distances.sum()),
        "initial_sse_per_point": float(initial_distances.mean()),
        "final_sse": float(fit.squared_distances.sum()),
        "final_sse_per_point": float(fit.squared_distances.mean()),
        "occupied_clusters": int(np.unique(fit.labels).size),
    }
    if dataset.labels is None:
        return metrics

    truth = dataset.labels
    inliers = truth >= 0 # -1 for outliers, 0..k-1 for inliers
    k_true = len(dataset.means)
    rare_targets = dataset.rare_targets
    uses_reference = dataset.metadata.get("partition_reference") == "clean_lloyd"
    metrics["inlier_sse_per_point"] = float(fit.squared_distances[inliers].mean())
    if indices is not None:
        selected = truth[list(indices)]
        metrics["outlier_seed_rate"] = float(np.mean(selected < 0))
        if not uses_reference:
            metrics["inlier_seed_coverage"] = np.unique(selected[selected >= 0]).size / k_true
        if rare_targets:
            seeded = tuple(label for label in rare_targets if label in selected)
            metrics["rare_seeded"] = int(bool(seeded))
            if dataset.rare_labels:
                metrics.update(rare_seed_labels=seeded, rare_seed_count=len(seeded),
                               all_rare_seeded=int(len(seeded) == len(rare_targets)))

    if len(fit.centers) == k_true:
        distances = cdist(dataset.means, fit.centers)
        rows, cols = linear_sum_assignment(distances)
        centroid_metric = "mean_clean_reference_center_shift" if uses_reference else "mean_centroid_error"
        ari_metric = "clean_reference_ari" if uses_reference else "inlier_ari"
        metrics[centroid_metric] = float(distances[rows, cols].mean())
        metrics[ari_metric] = adjusted_rand_score(truth[inliers], fit.labels[inliers])
    if rare_targets:
        # Match the inlier partition by per-component F1. Every true component
        # has equal weight in this matching, including the rare one.
        counts = contingency_matrix(truth[inliers], fit.labels[inliers])
        denom = counts.sum(axis=1)[:, None] + counts.sum(axis=0)[None, :]
        f1 = 2 * counts / denom
        rows, cols = linear_sum_assignment(f1, maximize=True)
        labels = np.unique(truth[inliers])
        matches = dict(zip(labels[rows], f1[rows, cols]))
        rare_f1 = tuple(float(matches.get(label, 0)) for label in rare_targets)
        metrics["rare_f1"] = sum(rare_f1) / len(rare_f1)
        if dataset.rare_labels:
            metrics.update(rare_labels=dataset.rare_labels, rare_f1_by_group=rare_f1, rare_f1_min=min(rare_f1))
    return metrics
