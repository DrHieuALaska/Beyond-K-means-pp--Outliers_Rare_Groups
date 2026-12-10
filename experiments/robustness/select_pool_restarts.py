"""Record the full-SSE and capped-SSE choices among the same ten held-out fits."""

import csv
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path("results/pool_protection")
RUN = ROOT / "heldout"


def main():
    metadata = json.loads((RUN / "metadata.json").read_text(encoding="utf-8"))
    setup = {(item["scenario_id"], str(item["data_seed"])): item for item in metadata["datasets"]}
    grouped = defaultdict(list)
    with (RUN / "runs.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["run_seed"]:
                grouped[row["scenario_id"], row["data_seed"], row["method"]].append(row)
    choices = []
    for (scenario, seed, method), runs in sorted(grouped.items()):
        count = len(runs)
        assert count == 10 and len({r["score_cutoff"] for r in runs}) == 1
        budget = setup[scenario, seed]
        for score, label in (("final_sse_per_point", "sse"), ("final_capped_sse_per_point", "capped_sse")):
            picked = min(runs, key=lambda r: (float(r[score]), int(r["trial"])))
            add_setup = label == "capped_sse" and not picked["setup_eval_share"]
            work = sum(float(r["distance_evaluations_amortized"]) for r in runs)
            elapsed = sum(float(r["time_ns_amortized"]) for r in runs)
            choices.append({
                "scenario_id": scenario, "data_seed": seed, "method": method, "selector": label,
                "selected_trial": picked["trial"], "starts": count, "score_cutoff": picked["score_cutoff"],
                "inlier_ari": picked["inlier_ari"], "rare_f1": picked["rare_f1"],
                "distance_evaluations": round(work + (budget["pilot_distance_evaluations"] if add_setup else 0)),
                "fitting_and_setup_time_ns": round(elapsed + (budget["pilot_time_ns"] if add_setup else 0)),
            })
    with (ROOT / "restart_choices.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=choices[0].keys())
        writer.writeheader()
        writer.writerows(choices)
    print(f"Wrote {len(choices)} selections.")


if __name__ == "__main__":
    main()
