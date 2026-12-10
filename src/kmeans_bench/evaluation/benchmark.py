from time import perf_counter_ns
from importlib.metadata import version

import numpy as np

from ..datasets.norm25 import load_norm25
from ..datasets.real_world import load_cloud, load_intrusion, load_spam
from ..datasets.synthetic import make_mixture
from ..initialization.kmeans_pp import KMeansPlusPlusInitializer
from ..initialization.pool import PoolSeeding
from ..initialization.sampling import build_initializers
from ..optimization.lloyd import assign, lloyd
from .metrics import evaluate


def _datasets(config, data_dir):
    if config["dataset"] == "mixture":
        for case in config["scenarios"]:
            for seed in config["data_seeds"]:
                yield case["id"], seed, make_mixture(case, seed, config["n_inliers"])
    elif config["dataset"] == "norm25":
        yield "paper", 1, load_norm25()
    elif config["dataset"] == "spam":
        yield "paper", None, load_spam(data_dir, include_target=True)
    elif config["dataset"] == "spam_features":
        yield "features_only", None, load_spam(data_dir, include_target=False)
    elif config["dataset"] == "intrusion":
        yield "paper", None, load_intrusion(data_dir)
    else:
        yield "paper", None, load_cloud(data_dir)


def _pool_diagnostics(dataset, seeded):
    metrics = {"pool_indices": seeded.pool_indices, "replacement_draws": seeded.replacement_draws,
               "pruning_cutoff": seeded.pruning_cutoff}
    if dataset.labels is not None:
        labels = dataset.labels[list(seeded.pool_indices)]
        metrics["pool_has_outlier"] = int(np.any(labels < 0))
        if dataset.rare_targets:
            targets = set(dataset.rare_targets)
            covered = targets.intersection(labels)
            prefix = labels[:len(labels) - seeded.replacement_draws]
            metrics.update(rare_pool_labels=tuple(sorted(map(int, covered))), rare_pool_count=len(covered),
                           all_rare_in_pool=int(len(covered) == len(targets)),
                           rare_added_by_replacements=len(covered.difference(prefix)))
    return metrics


def _run(config, dataset, k, prepared, setup_ns, run_seed, compressed):
    points = dataset.points
    indices = None
    seed_evaluations = setup_evaluations = seed_time = 0
    seeded = None
    start = perf_counter_ns()
    if prepared is None:
        centers = dataset.means
    else:
        seeded = prepared.seed(np.random.default_rng(run_seed))
        indices = seeded.indices
        seed_evaluations = seeded.distance_evaluations
        setup_evaluations = prepared.distance_evaluations
        centers = points[list(indices)]
        seed_time = perf_counter_ns() - start
    start = perf_counter_ns()
    if compressed is None:
        fit = lloyd(points, centers, config["max_iter"])
    else:
        fit = compressed.fit(centers, config["max_iter"])
    lloyd_time = perf_counter_ns() - start
    initial_distances = assign(points, centers)[1] if compressed is None else compressed.initial_distances(centers)
    row = {
        "seed_indices": indices, "seed_time_ns": seed_time,
        "lloyd_time_ns": lloyd_time, "total_time_ns": lloyd_time + seed_time,
        "seed_distance_evaluations": seed_evaluations,
        "lloyd_distance_evaluations": fit.distance_evaluations,
        "lloyd_iterations": fit.iterations, "converged": fit.converged,
        **evaluate(dataset, indices, initial_distances, fit),
    }
    if config["dataset"] == "mixture":
        trials = config["trials"]
        row.update(setup_time_ns=setup_ns, setup_distance_evaluations=setup_evaluations,
                   time_ns_amortized=lloyd_time + seed_time + setup_ns / trials,
                   distance_evaluations_amortized=seed_evaluations + fit.distance_evaluations + setup_evaluations / trials)
    if isinstance(seeded, PoolSeeding):
        row.update(_pool_diagnostics(dataset, seeded))
    return row


def benchmark(config, data_dir, progress=print):
    initializers = build_initializers(config)
    rows = []
    manifests = []
    # Custom strategies only see actual experiment inputs.
    toy = np.arange(12, dtype=float).reshape(6, 2)
    KMeansPlusPlusInitializer().seed(toy, 3, np.random.default_rng(0))
    lloyd(toy, toy[[0, 3, 4]], 2)
    use_compression = config.get("optimizer") == "compressed_lloyd"
    if use_compression:
        try:
            from ..optimization.compressed_lloyd import CompressedLloyd
        except ModuleNotFoundError as error:
            if error.name != "numba":
                raise
            raise ValueError("compressed_lloyd requires Numba. Install the intrusion extra.") from error
        CompressedLloyd(toy).fit(toy[[0, 3, 4]], 2)

    for case, data_seed, dataset in _datasets(config, data_dir):
        progress(f"{config['name']} / {case} / data seed {data_seed} / {dataset.points.shape}")
        compressed = None
        manifest = {"scenario_id": case, "data_seed": data_seed, **dataset.manifest()}
        if use_compression:
            compressed = CompressedLloyd(dataset.points)
            manifest.update(
                optimizer_unique_rows=len(compressed.points), optimizer_threads=compressed.threads,
                optimizer_numba_version=version("numba"),
            )
        manifests.append(manifest)
        for k in config["k"]:
            scenario = dataset.metadata.get("scenario", {})
            known_rare_count = len(scenario.get("rare_fractions", [])) if "rare_fractions" in scenario else int(
                "rare_fraction" in scenario
            )
            prepared = {}
            setup_times = {}
            for method, initializer in initializers.items():
                start = perf_counter_ns()
                setup = initializer.prepare(dataset.points, k, known_rare_count=known_rare_count)
                prepared[method] = setup
                setup_times[method] = perf_counter_ns() - start if setup.distance_evaluations else 0
            if compressed is not None:
                progress(f"{config['name']} / k={k} / {config['trials']} trials per method")
            for trial in range(config["trials"]):
                run_rng, order_rng = np.random.SeedSequence([config["run_seed"], k, trial, data_seed or 0]).spawn(2)
                run_seed = int(run_rng.generate_state(1, dtype=np.uint64)[0])
                order = np.random.default_rng(order_rng).permutation(config["methods"])
                for method in order.tolist():
                    if method == "oracle" and trial != 0:
                        continue
                    actual_seed = None if method == "oracle" else run_seed
                    result = _run(config, dataset, k, prepared.get(method), setup_times.get(method, 0),
                                  actual_seed, compressed)
                    rows.append({
                        "experiment": config["name"], "dataset": config["dataset"], "scenario_id": case,
                        "n": len(dataset.points), "dimension": dataset.points.shape[1], "k": k, "data_seed": data_seed,
                        "trial": trial + 1, "run_seed": actual_seed, "method": method,
                        "n_outliers": dataset.metadata.get("n_outliers", 0), **result,
                    })
                if compressed is not None and (trial + 1) % 5 == 0:
                    progress(f"{config['name']} / k={k} / completed {trial + 1} trials per method")
    return rows, manifests
