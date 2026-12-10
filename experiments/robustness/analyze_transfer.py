"""Summarize the locked transfer experiments and check their fixed criteria."""

import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from select_coherent_pool import REFERENCES, write_generated


ROOT = Path("results/transfer_validation")
METRICS = ("inlier_ari", "rare_f1", "clean_reference_ari", "inlier_sse_per_point",
           "mean_clean_reference_center_shift", "outlier_seeded", "outlier_seed_rate",
           "outlier_only_centers", "picked_sse", "converged")
TIME_AND_WORK = ("time_ns_amortized", "distance_evaluations_amortized")
GATES = {"inlier_ari": 0.02, "rare_f1": 0.03, "clean_reference_ari": 0.02, "inlier_sse_per_point": 0.05}


def save_csv(name, records):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    write_generated(ROOT / name, stream.getvalue())


def read_stage(stage):
    directory = ROOT / stage
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    expected_config = Path("configs/robustness") / f"transfer_{stage}.json"
    if config != json.loads(expected_config.read_text(encoding="utf-8")):
        raise ValueError(f"Saved configuration differs from the locked {stage} configuration")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    with (directory / "runs.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != metadata["run_count"]:
        raise ValueError(f"Incomplete results for {stage}")
    pick = config["pool_pilot"]["pick_rules"][0]["name"]
    trials = defaultdict(dict)
    for row in rows:
        key = row["scenario_id"], int(row["data_seed"]), int(row["trial"])
        if row["method"] in trials[key]:
            raise ValueError(f"Duplicate {key} run for {row['method']}")
        trials[key][row["method"]] = row
    if len(trials) != len(config["scenarios"]) * len(config["data_seeds"]) * config["trials"]:
        raise ValueError(f"Missing trials for {stage}")
    return pick, trials


def metrics_for(row):
    result = {key: float(row[key]) for key in (*METRICS, *TIME_AND_WORK)
              if key != "converged" and row.get(key, "")}
    result["converged"] = float(row["converged"] == "True")
    return result


def collect(trials, pick):
    totals = defaultdict(list)
    bundles = defaultdict(list)
    for (case, seed, trial), methods in trials.items():
        for method, row in methods.items():
            totals[case, "one", method].append(metrics_for(row))
        bundles[case, seed, (trial - 1) // 3].append((trial, methods))
    for (case, _, _), bundle in bundles.items():
        if len(bundle) != 3:
            raise ValueError(f"Incomplete three-start bundle for {case}")
        first = min(bundle, key=lambda trial: trial[0])[1][pick]
        totals[case, "three", pick].append(metrics_for(first))
        for method in REFERENCES:
            candidates = [fits[method] for _, fits in bundle]
            best = min(candidates, key=lambda row: float(row["final_capped_sse_per_point"]))
            stats = metrics_for(best)
            for key, setup in zip(TIME_AND_WORK, ("setup_ns_share", "setup_eval_share")):
                stats[key] = sum(float(row[key]) for row in candidates) + 3 * float(first[setup])
            totals[case, "three", method].append(stats)
    return {key: (len(rows), {metric: fmean(r[metric] for r in rows) for metric in rows[0]})
            for key, rows in totals.items()}


def score_checks(stage, totals, pick):
    for (case, budget, method), (_, stats) in totals.items():
        if method != pick:
            continue
        fields = ("inlier_ari", "rare_f1") if stage == "elongated" else ("clean_reference_ari", "inlier_sse_per_point")
        for metric in fields:
            if metric not in stats:
                continue
            sign = -1 if metric == "inlier_sse_per_point" else 1
            references = {m: totals[case, budget, m][1][metric] for m in REFERENCES}
            best = max(references, key=lambda m: sign * references[m])
            baseline = references[best]
            difference = stats[metric] - baseline
            shortfall = difference / baseline if sign < 0 else -difference
            yield {"stage": stage, "scenario_id": case, "direct_starts": budget, "metric": metric,
                   "pick_mean": stats[metric], "best_direct": best, "best_direct_mean": baseline,
                   "difference": difference, "tolerance": GATES[metric], "within_tolerance": shortfall <= GATES[metric]}


def large_losses(trials, pick):
    scenarios = defaultdict(list)
    for (case, _, _), methods in trials.items():
        scenarios[case].append((methods[pick], methods["capped_greedy_pp_8"]))
    for case, pairs in scenarios.items():
        for metric, threshold in (("inlier_ari", 0.10), ("rare_f1", 0.20)):
            values = [float(ref[metric]) - float(row[metric]) for row, ref in pairs if row[metric]]
            if values:
                yield {"scenario_id": case, "metric": metric, "threshold": threshold, "trials": len(values),
                       "large_losses": sum(value >= threshold for value in values)}


def main():
    frozen = json.loads((ROOT / "protocol_lock.json").read_text(encoding="utf-8"))
    source_prefix = "src/kmeans_bench/"
    sources = {name.removeprefix(source_prefix): expected for name, expected in frozen["sha256"].items()
               if name.startswith(source_prefix)}
    for name, expected in frozen["sha256"].items():
        if not name.startswith(source_prefix) and hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Locked validation input differs: {name}")
    summaries, checks, losses = [], [], []
    for stage in ("elongated", "spambase"):
        metadata = json.loads((ROOT / stage / "metadata.json").read_text(encoding="utf-8"))
        recorded = metadata["environment"]["source_files_sha256"]
        if any(recorded.get(name) != expected for name, expected in sources.items()):
            raise ValueError(f"Recorded {stage} source differs from the frozen validation")
        pick, trials = read_stage(stage)
        totals = collect(trials, pick)
        checks.extend(score_checks(stage, totals, pick))
        if stage == "elongated":
            losses.extend(large_losses(trials, pick))
        for (case, budget, method), (n, stats) in totals.items():
            summaries.extend({"stage": stage, "scenario_id": case, "direct_starts": budget, "method": method,
                              "n": n, "metric": metric, "mean": value} for metric, value in stats.items())
    save_csv("transfer_summary.csv", summaries)
    save_csv("transfer_checks.csv", checks)
    save_csv("synthetic_large_losses.csv", losses)


if __name__ == "__main__":
    main()
