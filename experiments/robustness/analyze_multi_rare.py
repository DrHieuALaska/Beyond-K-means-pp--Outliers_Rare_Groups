"""Check and summarize the paired zero-, one-, and two-replacement experiment."""

import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from select_coherent_pool import REFERENCES, write_generated


ROOT = Path("results/multi_rare")
RUN = ROOT / "replacements"
SSE = ("pool_15_sse", "pool_15_tail_1_sse", "pool_15_tail_2_sse")
CAPPED = tuple(method.removesuffix("_sse") + "_cap_4" for method in SSE)
METHODS = (*REFERENCES, "kmeans_pp", *SSE, *CAPPED)


def save(name, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_generated(ROOT / name, stream.getvalue())


def load_comparison():
    config = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
    metadata = json.loads((RUN / "metadata.json").read_text(encoding="utf-8"))
    lock = json.loads((ROOT / "protocol_lock.json").read_text(encoding="utf-8"))
    source_root = "src/kmeans_bench/"
    for name, expected in lock["sha256"].items():
        if name.startswith(source_root):
            actual = metadata["environment"]["source_files_sha256"].get(name.removeprefix(source_root))
        else:
            actual = hashlib.sha256(Path(name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Locked input differs: {name}")
    expected_config = Path("configs/robustness") / f"{config['name']}.json"
    if config != json.loads(expected_config.read_text(encoding="utf-8")):
        raise ValueError("Recorded config differs from the locked config")
    trials = defaultdict(dict)
    with (RUN / "runs.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            method = row["method"]
            key = row["scenario_id"], int(row["data_seed"]), int(row["trial"])
            if method in trials[key]:
                raise ValueError(f"Duplicate method {method} on {key}")
            trials[key][method] = row
    if sum(len(arms) for arms in trials.values()) != metadata["run_count"]:
        raise ValueError("Number of runs differs from the recorded count")
    if len(trials) != len(config["scenarios"]) * len(config["data_seeds"]) * config["trials"]:
        raise ValueError("The trial grid is incomplete")
    for key, arms in trials.items():
        candidate_sets = []
        if not set(METHODS) <= arms.keys() or ("oracle" in arms) != (key[2] == 1):
            raise ValueError(f"Missing control or method on {key}")
        for sse, capped in zip(SSE, CAPPED):
            pool = json.loads(arms[sse]["pool_indices"])
            if len(set(pool)) != 15 or arms[sse]["pool_indices"] != arms[capped]["pool_indices"]:
                raise ValueError(f"Pruning arms did not use the same distinct candidates on {key}")
            candidate_sets.append(pool)
        if not (candidate_sets[0][:13] == candidate_sets[2][:13]
                and candidate_sets[0][:14] == candidate_sets[1][:14]):
            raise ValueError(f"Mixed prefixes differ on {key}")
    return config, trials


def average(rows, field):
    values = [float(row[field]) for row in rows if row.get(field, "")]
    return fmean(values) if values else None


def count(rows, field):
    return sum(int(row[field]) for row in rows)


def recovery(case, m, method, rows):
    group_f1 = [json.loads(row["rare_f1_by_group"]) for row in rows if row.get("rare_f1_by_group")]
    stats = {
        "scenario_id": case, "rare_groups": m, "method": method, "runs": len(rows),
        "mean_ari": average(rows, "inlier_ari"), "mean_rare_f1": average(rows, "rare_f1"),
        "mean_worst_rare_f1": average(rows, "rare_f1_min"),
        "mean_rare_f1_first": fmean(values[0] for values in group_f1) if m else None,
        "mean_rare_f1_second": fmean(values[1] for values in group_f1) if m == 2 else None,
        "all_rare_seeded_rate": average(rows, "all_rare_seeded"), "outlier_seeded_rate": average(rows, "outlier_seeded"),
        "mean_time_ms": average(rows, "time_ns_amortized") / 1e6,
        "mean_distance_evaluations": average(rows, "distance_evaluations_amortized"),
    }
    return stats


def coverage(case, m, arms):
    for r, method in enumerate(SSE):
        rows = [fits[method] for fits in arms]
        missed_both = [row for row in rows if m == 2 and row["rare_in_shared_prefix_count"] == "0"]
        replacements = [json.loads(row["replacement_rare_labels"]) for row in rows]
        yield {"scenario_id": case, "rare_groups": m, "replacement_draws": r, "runs": len(rows),
               "all_in_shared_prefix": count(rows, "all_rare_in_shared_prefix"),
               "all_in_pool": count(rows, "all_rare_in_pool"),
               "mean_distinct_in_pool": average(rows, "rare_pool_count"),
               "mean_added_after_shared_prefix": average(rows, "rare_added_after_shared_prefix"),
               "mean_added_by_replacements": average(rows, "rare_added_by_replacements"),
               "both_absent_in_shared_prefix": len(missed_both),
               "both_added_after_shared_prefix": count(missed_both, "all_rare_in_pool"),
               "both_added_by_replacements": sum(row["rare_added_by_replacements"] == "2" for row in missed_both),
               "replacement_hit_same_rare_twice": sum(
                   len(labels) == 2 and labels[0] == labels[1] >= 0 for labels in replacements
               )}


def restart_rows(case, m, trials):
    groups = defaultdict(list)
    for (_, seed, trial), arms in trials:
        groups[seed, (trial - 1) // 3].append((trial, arms))
    by_method = defaultdict(list)
    for members in groups.values():
        if len(members) != 3:
            raise ValueError(f"Incomplete restart bundle for {case}")
        first = min(members, key=lambda item: item[0])[1]
        setup = first[CAPPED[0]]
        for method in (*SSE, *CAPPED):
            by_method[method].append(first[method])
        for method in REFERENCES:
            choices = [arms[method] for _, arms in members]
            chosen = min(choices, key=lambda row: float(row["final_capped_sse_per_point"]))
            by_method[method].append({
                **chosen,
                "time_ns_amortized": sum(float(r["time_ns_amortized"]) for r in choices)
                                     + 3 * float(setup["setup_ns_share"]),
                "distance_evaluations_amortized": sum(float(r["distance_evaluations_amortized"]) for r in choices)
                                                  + 3 * float(setup["setup_eval_share"]),
            })
    return [recovery(case, m, method, rows) for method, rows in by_method.items()]


def main():
    config, trials = load_comparison()
    coverage_rows, final_rows, restart_summary = [], [], []
    for scenario in config["scenarios"]:
        case, m = scenario["id"], len(scenario["rare_fractions"])
        case_trials = [(key, arms) for key, arms in trials.items() if key[0] == case]
        arms = [fit for _, fit in case_trials]
        if m:
            coverage_rows.extend(coverage(case, m, arms))
        for method in (*METHODS, "oracle"):
            rows = [trial[method] for trial in arms if method in trial]
            final_rows.append(recovery(case, m, method, rows))
        restart_summary.extend(restart_rows(case, m, case_trials))
    save("coverage.csv", coverage_rows)
    save("recovery.csv", final_rows)
    save("restart_comparison.csv", restart_summary)


if __name__ == "__main__":
    main()
