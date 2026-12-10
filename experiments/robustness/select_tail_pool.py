"""Select the tail proposal count by rare coverage and write the evaluation configs."""

import copy
import csv
import io
import json
from pathlib import Path
from statistics import fmean

from select_coherent_pool import CONFIGS, TARGETS, check_recovery_cases, write_generated


ROOT = Path("results/tail_pool")


def load_stage(directory):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    with (directory / "summary.csv").open(encoding="utf-8", newline="") as stream:
        means = {(row["scenario_id"], row["method"], row["metric"]): float(row["mean"]) for row in csv.DictReader(stream)}
    return config, means


def select_count(config, means):
    check_recovery_cases(config)
    rows = []
    for count in (0, *config["pool_pilot"]["tail_proposals"]):
        method = f"pool_15_tail_{count}_sse" if count else "pool_15_sse"
        coverages = [means[case, method, "rare_in_pool"] for case in TARGETS]
        rows.append({"tail_proposals": count, **dict(zip(TARGETS, coverages)),
                     "worst_case_coverage": min(coverages), "mean_coverage": fmean(coverages)})
    return rows, max(rows[1:], key=lambda row: (row["worst_case_coverage"], row["mean_coverage"], -row["tail_proposals"]))


def main():
    config, means = load_stage(ROOT / "calibration")
    rows, selected = select_count(config, means)
    for row in rows:
        row["selected"] = row is selected
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_generated(ROOT / "calibration_selection.csv", stream.getvalue())

    count = selected["tail_proposals"]
    config.update(name="tail_pool_heldout", trials=10, data_seeds=list(range(8701, 8709)))
    config["pool_pilot"]["tail_proposals"] = [count]
    write_generated(CONFIGS / "tail_pool_heldout.json", json.dumps(config, indent=2) + "\n")

    audit_cases = json.loads((CONFIGS / "coherent_pool_ambiguity.json").read_text(encoding="utf-8"))["scenarios"]
    clean = [case for case in config["scenarios"] if case["id"] in ("clean_2d", "clean_30d")]
    audit = copy.deepcopy(config)
    audit.update(name="tail_pool_ambiguity", data_seeds=list(range(8801, 8809)), scenarios=[*audit_cases, *clean],
                 methods=["oracle"], initializers={})
    audit["pool_pilot"].update(observe_coherent_groups=True, pruning_methods=["pool_15_sse", f"pool_15_tail_{count}_sse"])
    write_generated(CONFIGS / "tail_pool_ambiguity.json", json.dumps(audit, indent=2) + "\n")
    print(json.dumps(selected, indent=2))


if __name__ == "__main__":
    main()
