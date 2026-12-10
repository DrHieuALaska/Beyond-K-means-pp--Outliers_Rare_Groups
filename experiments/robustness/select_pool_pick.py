"""Freeze a Pick rule from recovery calibration before running evaluation."""

import copy
import csv
import io
import json
from pathlib import Path
from statistics import fmean

from select_coherent_pool import CONFIGS, REFERENCES, TARGETS, TOLERANCES, check_recovery_cases, write_generated


ROOT = Path("results/pool_pick")
NEW_GEOMETRIES = [
    {"id": "pick_rare_2pct_5r_clean_5d", "dimension": 5, "contamination": "none",
     "rare_fraction": 0.02, "rare_distance_rms": 5},
    {"id": "pick_rare_1p5pct_diffuse_2pct_3d", "dimension": 3, "contamination": "diffuse", "fraction": 0.02,
     "distance_rms": 8, "rare_fraction": 0.015, "rare_distance_rms": 4.5},
    {"id": "pick_rare_4pct_compact_0p5pct_5d", "dimension": 5, "contamination": "compact", "fraction": 0.005,
     "distance_rms": 8, "rare_fraction": 0.04, "rare_distance_rms": 6},
    {"id": "pick_diffuse_3pct_12r_5d", "dimension": 5, "contamination": "diffuse", "fraction": 0.03,
     "distance_rms": 12},
]


def select_rule(config, means):
    check_recovery_cases(config)
    cases = [(case["id"], metric) for case in config["scenarios"] for metric in TOLERANCES
             if metric != "rare_f1" or "rare_fraction" in case]
    reference = {(case, metric): max(means[case, method, metric] for method in REFERENCES)
                 for case, metric in cases}
    entries = []
    for rule in config["pool_pilot"]["pick_rules"]:
        method = rule["name"]
        gaps = [max(0, reference[case, metric] - means[case, method, metric] - TOLERANCES[metric])
                for case, metric in cases]
        entries.append({
            **rule, "outside_tolerance": sum(gap > 0 for gap in gaps), "total_excess_shortfall": sum(gaps),
            "worst_excess_shortfall": max(gaps),
            "target_mean_f1": fmean(means[case, method, "rare_f1"] for case in TARGETS),
            "sse_choice_rate": fmean(means[case["id"], method, "picked_sse"] for case in config["scenarios"]),
        })
    chosen = min(entries, key=lambda row: (row["total_excess_shortfall"], row["worst_excess_shortfall"],
                                           -row["target_mean_f1"], row["sse_choice_rate"]))
    return entries, chosen


def main():
    directory = ROOT / "calibration"
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    with (directory / "summary.csv").open(encoding="utf-8", newline="") as stream:
        means = {(row["scenario_id"], row["method"], row["metric"]): float(row["mean"]) for row in csv.DictReader(stream)}
    entries, chosen = select_rule(config, means)
    for row in entries:
        row["selected"] = row is chosen
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=entries[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(entries)
    write_generated(ROOT / "calibration_selection.csv", stream.getvalue())

    pilot = config["pool_pilot"]
    pilot["pick_rules"] = [rule for rule in pilot["pick_rules"] if rule["name"] == chosen["name"]]
    heldout = copy.deepcopy(config)
    heldout.update(name="pool_pick_heldout", trials=12, data_seeds=list(range(9001, 9009)),
                   scenarios=[*config["scenarios"], *NEW_GEOMETRIES])
    check_recovery_cases(heldout)
    audit_cases = json.loads((CONFIGS / "tail_pool_ambiguity.json").read_text(encoding="utf-8"))["scenarios"]
    config.update(name="pool_pick_ambiguity", trials=10, data_seeds=list(range(9101, 9109)), scenarios=audit_cases,
                  methods=["oracle"], initializers={})
    pilot["observe_coherent_groups"] = True
    for stage in (heldout, config):
        write_generated(CONFIGS / f"{stage['name']}.json", json.dumps(stage, indent=2) + "\n")
    print(json.dumps(chosen, indent=2))


if __name__ == "__main__":
    main()
