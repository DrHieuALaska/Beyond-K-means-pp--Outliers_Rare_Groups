"""Choose the next pool-protection configuration from completed calibration runs."""

import argparse
import csv
import json
from pathlib import Path
from statistics import fmean


ROOT = Path("results/pool_protection")
CONFIGS = Path("configs/robustness")
COMPACT = "compact_5pct_10r_2d"
DIFFUSE = "diffuse_5pct_16r_2d"
CLEAN = "clean_30d"
SSE = "pool_15_sse"
ROBUST = "pool_15_cap_4"
GREEDY = "capped_greedy_pp_1"
TRIMS = [0.01, 0.02, 0.05]


def load_stage(stage):
    directory = ROOT / stage
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    with (directory / "summary.csv").open(encoding="utf-8", newline="") as stream:
        means = {(r["scenario_id"], r["method"], r["metric"]): float(r["mean"]) for r in csv.DictReader(stream)}
    return config, means


def save_selection(name, rows, selected):
    with (ROOT / f"{name}_selection.csv").open("x", encoding="utf-8", newline="") as stream:
        for row in rows:
            row["selected"] = row is selected
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(selected, indent=2))


def save_config(config, name):
    config["name"] = name
    with (CONFIGS / f"{name}.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(config, stream, indent=2)
        stream.write("\n")


def mean_rare(config, means, method):
    return fmean(means[s["id"], method, "rare_f1"] for s in config["scenarios"] if "rare_fraction" in s)


def choose_protection():
    config, means = load_stage("pruning_calibration")
    paired = []
    for baseline in (SSE, "pool_15_cap_0.5", ROBUST):
        method = f"{baseline}_protect"
        rare_gain = mean_rare(config, means, method) - mean_rare(config, means, baseline)
        clean_delta = means[CLEAN, method, "inlier_ari"] - means[CLEAN, baseline, "inlier_ari"]
        diffuse_delta = means[DIFFUSE, method, "inlier_ari"] - means[DIFFUSE, baseline, "inlier_ari"]
        outlier_delta = means[COMPACT, method, "outlier_seeded"] - means[COMPACT, baseline, "outlier_seeded"]
        shortfall = max(0, .02 - rare_gain) + max(0, -.02 - clean_delta) + max(0, -.02 - diffuse_delta)
        shortfall += max(0, outlier_delta - .05)
        paired.append({"method": method, "baseline": baseline, "mean_rare_f1_change": rare_gain,
                       "clean_ari_change": clean_delta, "diffuse_ari_change": diffuse_delta,
                       "compact_outlier_start_change": outlier_delta, "guardrail_shortfall": shortfall})
    capped = [row for row in paired if row["baseline"] != SSE]
    selected = min(capped, key=lambda r: (r["guardrail_shortfall"], -r["mean_rare_f1_change"]))
    save_selection("protection", paired, selected)
    arms = list(dict.fromkeys([SSE, ROBUST, selected["baseline"], selected["method"]]))
    pilot = config["pool_pilot"]
    pilot["pruning_methods"] = arms
    pilot["trim_schedule"] = {method: TRIMS for method in [*arms, GREEDY]}
    pilot["trim_schedule"]["oracle"] = [0.05]
    save_config(config, "pool_protection_trim_calibration")


def trim_name(method, fraction):
    return method if not fraction else f"{method}_trim_{fraction}"


def choose_trim():
    config, means = load_stage("trim_calibration")
    pilot = config["pool_pilot"]
    protected, = [method for method in pilot["pruning_methods"] if method.endswith("_protect")]
    matched = protected.removesuffix("_protect")
    rows = []
    for fraction in [0, *TRIMS]:
        method = trim_name(protected, fraction)
        robust_reference = trim_name(ROBUST, .05)
        compact = means[COMPACT, method, "inlier_ari"]
        diffuse = means[DIFFUSE, method, "inlier_ari"]
        clean = means[CLEAN, method, "inlier_ari"]
        rare = mean_rare(config, means, method)
        shortfall = (max(0, means[COMPACT, robust_reference, "inlier_ari"] - compact - .02)
                     + max(0, means[DIFFUSE, robust_reference, "inlier_ari"] - diffuse - .02)
                     + max(0, means[CLEAN, SSE, "inlier_ari"] - clean - .02))
        rows.append({"method": method, "base_method": protected, "trim_fraction": fraction, "compact_ari": compact,
                     "diffuse_ari": diffuse, "clean_ari": clean, "mean_rare_f1": rare,
                     "guardrail_shortfall": shortfall})
    selected = min(rows, key=lambda r: (r["guardrail_shortfall"], -r["mean_rare_f1"], r["trim_fraction"]))
    save_selection("trim", rows, selected)
    fraction = selected["trim_fraction"]
    schedule = {ROBUST: [0.05], GREEDY: [0.05], "oracle": [0.05]}
    if fraction:
        for method in (protected, matched):
            schedule[method] = sorted({*schedule.get(method, []), fraction})
    pilot["trim_schedule"] = schedule
    config["data_seeds"] = list(range(8301, 8309))
    config["trials"] = 10
    save_config(config, "pool_protection_heldout")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pruning", "trim"))
    if parser.parse_args().stage == "pruning":
        choose_protection()
    else:
        choose_trim()
