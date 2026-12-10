from dataclasses import replace
from time import perf_counter_ns

import numpy as np

from ..initialization.capped_greedy_pp import CappedGreedyPlusPlusInitializer
from ..initialization.pick import PickEvidence, PickRule, pick_sources
from ..initialization.pool import (ambiguous_candidates, coherent_cutoffs, coherent_group_alert,
                                    mixed_pool, pool_variants, prune_candidates)
from ..initialization.sampling import build_initializers
from ..optimization.lloyd import assign, lloyd
from ..optimization.trimmed_lloyd import trimmed_lloyd
from .benchmark import _datasets
from .metrics import evaluate
from .results import paired_deltas


def _scale(points, k):
    start = perf_counter_ns()
    initial = CappedGreedyPlusPlusInitializer(8).seed(points, k, np.random.default_rng(0))
    fit = lloyd(points, points[list(initial.indices)], 5)
    scale_squared = max(float(np.median(fit.squared_distances)), np.finfo(float).tiny)
    return scale_squared, initial.distance_evaluations + fit.distance_evaluations, perf_counter_ns() - start


def _enabled_variants(pilot):
    enabled = pilot.get("pruning_methods")
    return [variant for variant in pool_variants(pilot) if enabled is None or variant.name in enabled]


def _trim_variants(pilot, method):
    yield method, 0
    if "trim_fraction" in pilot:
        yield f"{method}_trimmed", pilot["trim_fraction"]
    for fraction in pilot.get("trim_schedule", {}).get(method, []):
        yield f"{method}_trim_{fraction}", fraction


def _rare_pool_fields(dataset, pool, tail, shared_prefix_size):
    origins = dataset.labels[pool.indices]
    targets = set(dataset.rare_labels)
    covered = targets.intersection(origins)
    shared = targets.intersection(origins[:shared_prefix_size])
    before_replacement = targets.intersection(origins[:len(origins) - tail])
    return {
        "rare_pool_labels": tuple(sorted(map(int, covered))), "rare_pool_count": len(covered),
        "all_rare_in_pool": int(len(covered) == len(targets)), "rare_in_shared_prefix_count": len(shared),
        "rare_added_after_shared_prefix": len(covered - shared),
        "all_rare_in_shared_prefix": int(len(shared) == len(targets)),
        "rare_added_by_replacements": len(covered - before_replacement),
        "replacement_rare_labels": tuple(int(label) if label in targets else -1 for label in origins[len(origins) - tail:]),
    }


def _fit_rows(dataset, indices, k, config, seed_fields, score_cutoff):
    points = dataset.points
    centers = dataset.means if indices is None else points[list(indices)]
    initial_distances = assign(points, centers)[1]
    start_method = seed_fields["method"]
    for method, fraction in _trim_variants(config["pool_pilot"], start_method):
        start = perf_counter_ns()
        if fraction:
            mode = "trimmed_lloyd"
            trim_count = round(len(points) * fraction)
            fit = trimmed_lloyd(points, centers, config["max_iter"], trim_count)
            retained = fit.retained
        else:
            mode = "lloyd"
            fit = lloyd(points, centers, config["max_iter"])
            retained = np.ones(len(points), dtype=bool)
        fit_time = perf_counter_ns() - start
        inliers = dataset.labels >= 0
        occupied_inliers = np.bincount(fit.labels[inliers], minlength=k)
        occupied_outliers = np.bincount(fit.labels[~inliers], minlength=k)
        row = {
            **seed_fields, "method": method, "start_method": start_method,
            "optimizer": mode, "seed_indices": indices, "trim_fraction": fraction,
            "trim_count": len(points) - int(retained.sum()),
            "lloyd_time_ns": fit_time, "total_time_ns": seed_fields["seed_time_ns"] + fit_time,
            "lloyd_distance_evaluations": fit.distance_evaluations,
            "lloyd_iterations": fit.iterations, "converged": fit.converged,
            "distance_evaluations_amortized": (seed_fields["seed_distance_evaluations"]
                                              + fit.distance_evaluations + seed_fields.get("setup_eval_share", 0)),
            "time_ns_amortized": seed_fields["seed_time_ns"] + fit_time + seed_fields.get("setup_ns_share", 0),
            "inlier_retention": float(retained[inliers].mean()),
            "outlier_only_centers": int(((occupied_inliers == 0) & (occupied_outliers > 0)).sum()),
            **evaluate(dataset, indices, initial_distances, fit),
        }
        if indices is not None:
            row["outlier_seeded"] = int(row["outlier_seed_rate"] > 0)
        if occupied_outliers.sum():
            row["outlier_trimmed_rate"] = float((~retained[~inliers]).mean())
        if dataset.rare_label is not None:
            row["rare_retention"] = float(retained[dataset.labels == dataset.rare_label].mean())
        if score_cutoff is not None:
            row["score_cutoff"] = score_cutoff
            row["final_capped_sse_per_point"] = float(np.minimum(fit.squared_distances, score_cutoff).mean())
        yield row


def _pick_rows(rules, branches, pool, scale_squared, draw_time):
    sse, sse_time, _ = branches["sse"]
    capped, capped_time, _ = branches["capped"]
    start = perf_counter_ns()
    evidence = PickEvidence.from_pool(pool, sse, capped, scale_squared)
    evidence_time = perf_counter_ns() - start
    for rule in rules:
        start = perf_counter_ns()
        branch, reason = rule.choose(evidence, sse, capped)
        pick_time = evidence_time + perf_counter_ns() - start
        _, _, source = branches[branch]
        # A rule inherits the selected fit and pays for both pruning decisions and one Lloyd fit.
        seed_time = draw_time + sse_time + capped_time + pick_time
        total_time = seed_time + source["lloyd_time_ns"]
        yield {
            **source, "method": rule.name, "start_method": rule.name,
            "pick_branch": branch, "picked_sse": int(branch == "sse"), "pick_reason": reason,
            "pick_time_ns": pick_time, "pick_source": source["method"],
            "seed_time_ns": seed_time, "total_time_ns": total_time,
            "time_ns_amortized": total_time + source.get("setup_ns_share", 0),
        }


def benchmark_pool(config, data_dir, progress):
    pilot = config["pool_pilot"]
    k, = config["k"]
    initializers = build_initializers(config)
    variants = _enabled_variants(pilot)
    max_tail = max(pilot.get("tail_proposals", []), default=0)
    pick_rules = [PickRule(**rule) for rule in pilot.get("pick_rules", [])]
    pick_branches = {method: branch for branch, method in pick_sources(pilot).items()} if pick_rules else {}
    multipliers = pilot["cutoff_multipliers"]
    selection_multiplier = pilot.get("selection_cutoff_multiplier", multipliers[0] if len(multipliers) == 1 else None)
    rows, manifests = [], []
    for case, data_seed, dataset in _datasets(config, data_dir):
        points = dataset.points
        n = len(points)
        progress(f"{config['name']} / {case} / data seed {data_seed} / {points.shape}")
        scale_squared, setup_evals, setup_ns = _scale(points, k)
        shared_score_cutoff = None if selection_multiplier is None else scale_squared * selection_multiplier
        manifests.append({"scenario_id": case, "data_seed": data_seed, **dataset.manifest(),
                          "pilot_scale_squared": scale_squared, "pilot_distance_evaluations": setup_evals,
                          "pilot_time_ns": setup_ns})
        for trial in range(config["trials"]):
            rng_seq, order_seq = np.random.SeedSequence([config["run_seed"], k, trial, data_seed]).spawn(2)
            seed = int(rng_seq.generate_state(1, dtype=np.uint64)[0])
            context = {
                "experiment": config["name"], "dataset": config["dataset"], "scenario_id": case,
                "n": n, "dimension": points.shape[1], "k": k, "data_seed": data_seed,
                "trial": trial + 1, "run_seed": seed, "n_outliers": dataset.metadata["n_outliers"],
            }
            order = np.random.default_rng(order_seq).permutation(config["methods"])
            for method in order:
                start = perf_counter_ns()
                indices, evaluations = None, 0
                if method == "oracle":
                    if trial != 0:
                        continue
                else:
                    seeded = initializers[method].seed(points, k, np.random.default_rng(seed))
                    indices, evaluations = seeded.indices, seeded.distance_evaluations
                fields = {**context, "method": str(method), "run_seed": None if indices is None else seed,
                          "seed_time_ns": 0 if indices is None else perf_counter_ns() - start,
                          "seed_distance_evaluations": evaluations}
                rows.extend(_fit_rows(dataset, indices, k, config, fields, shared_score_cutoff))

            pools = {}
            trial_branches = {}
            for variant in variants:
                size = variant.size
                tail = variant.tail_proposals
                pool_key = size, tail
                if pool_key not in pools:
                    start = perf_counter_ns()
                    pool = mixed_pool(points, size, np.random.default_rng(seed),
                                      tail_proposals=tail, scale_squared=scale_squared)
                    draw_time = perf_counter_ns() - start
                    alert_fields = {}
                    alert_time = 0
                    if pilot.get("observe_coherent_groups"):
                        start = perf_counter_ns()
                        group_count, competing = coherent_group_alert(pool, k, scale_squared)
                        alert_time = perf_counter_ns() - start
                        alert_fields = {"coherent_group_count": group_count, "group_alert": int(bool(competing)),
                                        "competing_candidates": competing,
                                        "group_alert_has_outlier": int(np.any(dataset.labels[list(competing)] < 0))}
                        if dataset.rare_label is not None:
                            alert_fields["group_alert_has_rare"] = int(
                                np.any(dataset.labels[list(competing)] == dataset.rare_label)
                            )
                    pools[pool_key] = pool, draw_time + alert_time, alert_fields
                pool, draw_time, alert_fields = pools[pool_key]
                multiplier = variant.cutoff_multiplier
                cutoff = None if multiplier is None else scale_squared * multiplier
                protection = (scale_squared, variant.protection_strength) if variant.protection_strength else None
                start = perf_counter_ns()
                higher = variant.coherent_cutoff_multiplier
                row_cutoff = cutoff if higher is None else coherent_cutoffs(pool, scale_squared, cutoff, higher * scale_squared)
                kept = prune_candidates(pool, k, row_cutoff, protection=protection)
                prune_time = perf_counter_ns() - start
                indices = tuple(pool.indices[kept].tolist())
                ambiguous = ambiguous_candidates(pool, kept, scale_squared)
                fields = {
                    **context, "method": variant.name, "pool_size": size, "pool_indices": tuple(pool.indices.tolist()),
                    "pruning_cutoff": cutoff, "seed_distance_evaluations": n * size + pool.proposal_distance_evaluations,
                    "coherent_pruning_cutoff": None if higher is None else higher * scale_squared,
                    "protection_strength": variant.protection_strength,
                    "seed_time_ns": draw_time + prune_time, "ambiguity_candidates": ambiguous,
                    "ambiguity_count": len(ambiguous),
                    "ambiguity_has_outlier": int(np.any(dataset.labels[list(ambiguous)] < 0)),
                    **alert_fields,
                }
                if cutoff is not None or protection is not None or alert_fields or tail:
                    fields.update(setup_eval_share=setup_evals / config["trials"],
                                  setup_ns_share=setup_ns / config["trials"])
                if dataset.rare_label is not None:
                    fields["rare_in_pool"] = int(np.any(dataset.labels[pool.indices] == dataset.rare_label))
                    fields["ambiguity_has_rare"] = int(np.any(dataset.labels[list(ambiguous)] == dataset.rare_label))
                if dataset.rare_labels:
                    fields.update(_rare_pool_fields(dataset, pool, tail, size - max_tail))
                if "tail_proposals" in pilot:
                    origins = dataset.labels[pool.indices]
                    tail_origins = origins[size - tail:]
                    fields.update(tail_proposals=tail, proposal_distance_evaluations=pool.proposal_distance_evaluations,
                                  pool_has_outlier=int(np.any(origins < 0)), tail_has_outlier=int(np.any(tail_origins < 0)))
                    if dataset.rare_label is not None:
                        fields["tail_has_rare"] = int(np.any(tail_origins == dataset.rare_label))
                score_cutoff = cutoff if shared_score_cutoff is None else shared_score_cutoff
                fitted = _fit_rows(dataset, indices, k, config, fields, score_cutoff)
                if variant.name in pick_branches:
                    row, = fitted
                    rows.append(row)
                    trial_branches[pick_branches[variant.name]] = kept, prune_time, row
                else:
                    rows.extend(fitted)
            if pick_rules:
                pool, draw_time, _ = pools[pilot["pool_sizes"][0], pilot["tail_proposals"][0]]
                rows.extend(_pick_rows(pick_rules, trial_branches, pool, scale_squared, draw_time))
    return rows, manifests


def pool_deltas(config, rows):
    pilot = config["pool_pilot"]
    variants = _enabled_variants(pilot)
    names = {variant.name for variant in variants}
    deltas = []
    for variant in variants:
        baselines = []
        if variant.cutoff_multiplier is not None:
            baselines.append(f"{variant.prefix}_sse" + ("_protect" if variant.protection_strength else ""))
        if variant.protection_strength:
            baselines.append(variant.name.removesuffix("_protect"))
        if variant.coherent_cutoff_multiplier is not None:
            baselines.append(variant.name.split("_coherent_")[0])
        if variant.tail_proposals:
            baselines.append(replace(variant, tail_proposals=0).name)
        for baseline in baselines:
            if baseline in names:
                comparison = dict((f, m) for m, f in _trim_variants(pilot, variant.name))
                for base_method, fraction in _trim_variants(pilot, baseline):
                    if fraction in comparison:
                        deltas.extend(paired_deltas(rows, base_method, {comparison[fraction]}))
    for method in [*config["methods"], *sorted(names)]:
        refined = {name for name, fraction in _trim_variants(pilot, method) if fraction}
        if refined:
            deltas.extend(paired_deltas(rows, method, refined))
    if "pick_rules" in pilot:
        selectors = {rule["name"] for rule in pilot["pick_rules"]}
        for baseline in pick_sources(pilot).values():
            deltas.extend(paired_deltas(rows, baseline, selectors))
    return deltas
