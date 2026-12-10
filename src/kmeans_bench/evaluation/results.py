import csv
import json
from collections import defaultdict
from statistics import fmean, median, stdev

import numpy as np

METRICS = (
    "initial_sse_per_point", "final_sse_per_point", "seed_time_ns", "lloyd_time_ns", "total_time_ns",
    "seed_distance_evaluations", "lloyd_distance_evaluations", "lloyd_iterations", "occupied_clusters",
    "inlier_sse_per_point", "inlier_ari", "mean_centroid_error", "outlier_seed_rate",
    "clean_reference_ari", "mean_clean_reference_center_shift",
    "inlier_seed_coverage", "rare_seeded", "rare_f1",
    "rare_in_pool", "rare_retention", "inlier_retention", "outlier_trimmed_rate", "outlier_only_centers",
    "ambiguity_count", "ambiguity_has_outlier", "ambiguity_has_rare",
    "outlier_seeded",
    "coherent_group_count", "group_alert", "group_alert_has_outlier", "group_alert_has_rare",
    "pool_has_outlier", "tail_has_outlier", "tail_has_rare", "proposal_distance_evaluations",
    "picked_sse", "pick_time_ns",
    "rare_pool_count", "all_rare_in_pool", "rare_seed_count", "all_rare_seeded", "rare_f1_min",
    "rare_in_shared_prefix_count", "all_rare_in_shared_prefix", "rare_added_after_shared_prefix",
    "rare_added_by_replacements",
    "distance_evaluations_amortized", "time_ns_amortized", "final_capped_sse_per_point",
)
PAIRED_METRICS = (
    "final_sse_per_point", "inlier_sse_per_point", "inlier_ari", "outlier_seed_rate",
    "inlier_seed_coverage", "rare_seeded", "rare_f1",
    "rare_retention", "inlier_retention", "outlier_trimmed_rate", "outlier_only_centers",
    "outlier_seeded",
    "rare_in_pool", "pool_has_outlier",
    "rare_pool_count", "all_rare_in_pool", "rare_seed_count", "all_rare_seeded", "rare_f1_min",
    "clean_reference_ari", "mean_clean_reference_center_shift",
)


def write_csv(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (list, tuple)) else value
                             for key, value in row.items()})


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["scenario_id"], row["k"], row["method"]].append(row)
    summary = []
    for (case, k, method), group in sorted(grouped.items()):
        for metric in METRICS:
            values = [r[metric] for r in group if metric in r]
            if not values:
                continue
            summary.append({"scenario_id": case, "k": k, "method": method, "metric": metric,
                            "run_count": len(values), "mean": fmean(values), "median": median(values),
                            "std": stdev(values) if len(values) > 1 else None,
                            "min": min(values), "max": max(values)})
    return summary


def paired_deltas(rows, baseline_method="kmeans_pp", methods=None):
    def key(row):
        return row["scenario_id"], row["k"], row["data_seed"], row["trial"]

    reference = {key(r): r for r in rows if r["method"] == baseline_method}
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        case, k, seed, trial = key(row)
        baseline = reference.get((case, k, seed, trial))
        if baseline is None or row["method"] in (baseline_method, "oracle") or row.get("run_seed", True) is None:
            continue
        if methods is not None and row["method"] not in methods:
            continue
        for metric in PAIRED_METRICS:
            if metric in row and metric in baseline:
                grouped[case, k, row["method"], metric][seed].append(row[metric] - baseline[metric])

    rng = np.random.default_rng(0)
    result = []
    for (case, k, method, metric), groups in sorted(grouped.items()):
        means = np.array([fmean(values) for values in groups.values()])
        low = high = None
        if len(means) > 1:
            samples = rng.choice(means, size=(4000, len(means)), replace=True).mean(axis=1)
            low, high = np.quantile(samples, [0.025, 0.975]).tolist()
        result.append({"scenario_id": case, "k": k, "method": method, "baseline": baseline_method, "metric": metric,
                       "dataset_count": len(means), "paired_runs": sum(map(len, groups.values())),
                       "mean_delta": fmean(means), "ci95_low": low, "ci95_high": high})
    return result


def load_paper_reference(config, config_path):
    path = config_path.parent / config["paper_reference"]
    reference = json.loads(path.read_text(encoding="utf-8"))[config["dataset"]]
    for k in config["k"]:
        if str(k) not in reference:
            raise ValueError(f"No paper reference for {config['dataset']} at k={k}")
    return reference


def compare_to_paper(rows, reference):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["k"], row["method"]].append(row)
    comparison = []
    for k, paper in sorted(reference.items(), key=lambda item: int(item[0])):
        uniform = grouped[int(k), "uniform"]
        seeded = grouped[int(k), "kmeans_pp"]
        if not uniform or not seeded:
            continue
        for metric, field, agg, scale in (
            ("mean_final_sse_per_point", "final_sse_per_point", fmean, 1),
            ("min_final_sse_per_point", "final_sse_per_point", min, 1),
            ("mean_total_time_s", "total_time_ns", fmean, 1e9),
        ):
            baseline = agg(r[field] for r in uniform) / scale
            seeded_value = agg(r[field] for r in seeded) / scale
            improvement = 100 * (1 - seeded_value / baseline) if baseline else None
            paper_baseline, paper_improvement = paper[metric]
            comparison.append({
                "dataset": uniform[0]["dataset"], "k": int(k), "metric": metric,
                "paper_uniform": paper_baseline, "paper_kmeans_pp_improvement_pct": paper_improvement,
                "observed_uniform": baseline, "observed_kmeans_pp": seeded_value,
                "observed_kmeans_pp_improvement_pct": improvement,
                "improvement_gap_percentage_points": improvement - paper_improvement if improvement is not None else None,
            })
    return comparison
