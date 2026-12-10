"""Select the coherent-cell cap from recovery calibration and write held-out configs."""

import copy
import csv
import io
import json
from pathlib import Path
from statistics import fmean


CONFIGS = Path("configs/robustness")
RESULTS = Path("results/coherent_pool")
REFERENCES = ("capped_greedy_pp_1", "capped_greedy_pp_8", "capped_pp_8")
TOLERANCES = {"inlier_ari": 0.02, "rare_f1": 0.03}
TARGETS = ("rare_1pct_6r_clean", "diffuse_1pct_10r_rare_1pct_2d")


def check_recovery_cases(config):
    n = config["n_inliers"]
    for case in config["scenarios"]:
        if case["contamination"] not in ("compact", "matched"):
            continue
        rare_count = round(n * case.get("rare_fraction", 0))
        fraction = case.get("fraction")
        outlier_count = rare_count if fraction is None else round(n * fraction / (1 - fraction))
        if outlier_count >= rare_count or (fraction is not None and fraction >= 0.05):
            raise ValueError(f"{case['id']} belongs in the ambiguity audit")


def select_cap(config, means):
    check_recovery_cases(config)
    checks = [(case["id"], metric) for case in config["scenarios"] for metric in TOLERANCES
              if metric != "rare_f1" or "rare_fraction" in case]
    reference = {(case, metric): max(means[case, method, metric] for method in REFERENCES)
                 for case, metric in checks}
    rows = []
    for cap in config["pool_pilot"]["coherent_cutoff_multipliers"]:
        method = f"pool_15_cap_4_coherent_{cap}"
        shortfalls = [max(0, reference[case, metric] - means[case, method, metric] - TOLERANCES[metric])
                      for case, metric in checks]
        rows.append({"method": method, "coherent_cap": cap,
                     "outside_tolerance": sum(gap > 0 for gap in shortfalls),
                     "total_excess_shortfall": sum(shortfalls),
                     "target_mean_f1": fmean(means[case, method, "rare_f1"] for case in TARGETS)})
    selected = min(rows, key=lambda row: (row["total_excess_shortfall"], -row["target_mean_f1"], row["coherent_cap"]))
    for row in rows:
        row["selected"] = row is selected
    return selected, rows


def ambiguity_cases():
    original_configs = ("remote_outliers.json", "rare_clusters.json")
    catalog = {case["id"]: case for path in original_configs
               for case in json.loads((CONFIGS / path).read_text(encoding="utf-8"))["scenarios"]}
    return [
        catalog["compact_5pct_10r_2d"],
        {"id": "compact_10pct_10r_2d", "dimension": 2, "contamination": "compact", "fraction": 0.1, "distance_rms": 10},
        catalog["rare_5pct_matched"],
        catalog["rare_1pct_6r_matched"],
        catalog["rare_1pct_contaminant_10pct"],
    ]


def write_generated(path, content):
    try:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
    except FileExistsError:
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Existing file differs from the generated version: {path}") from None


def main():
    calibration = RESULTS / "calibration"
    config = json.loads((calibration / "config.json").read_text(encoding="utf-8"))
    with (calibration / "summary.csv").open(encoding="utf-8", newline="") as stream:
        means = {(row["scenario_id"], row["method"], row["metric"]): float(row["mean"]) for row in csv.DictReader(stream)}
    selected, rows = select_cap(config, means)
    audit = ambiguity_cases()
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_generated(RESULTS / "calibration_selection.csv", stream.getvalue())

    config["trials"] = 10
    config["data_seeds"] = list(range(8501, 8509))
    pilot = config["pool_pilot"]
    pilot["coherent_cutoff_multipliers"] = [selected["coherent_cap"]]
    pilot["pruning_methods"] = ["pool_15_sse", "pool_15_cap_4", selected["method"]]
    for stage in ("heldout", "ambiguity"):
        run = copy.deepcopy(config)
        run["name"] = f"coherent_pool_{stage}"
        if stage == "ambiguity":
            run["scenarios"] = audit
        write_generated(CONFIGS / f"{run['name']}.json", json.dumps(run, indent=2) + "\n")
    print(json.dumps(selected, indent=2))


if __name__ == "__main__":
    main()
