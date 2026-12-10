import json
from math import isfinite

from .initialization.sampling import BUILTIN_INITIALIZERS

FIXED_DATASET_SIZES = {"cloud": 1024, "norm25": 10000, "spam": 4601, "spam_features": 4601, "intrusion": 494019}


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def load_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    base = {"name", "dataset", "k", "methods", "trials", "run_seed", "max_iter"}
    _check(isinstance(config, dict) and base <= config.keys(), f"Required config fields: {sorted(base)}")
    name, dataset, cluster_counts, methods = (config[key] for key in ("name", "dataset", "k", "methods"))
    _check(isinstance(name, str) and name and name.isascii()
           and all(c.isalnum() or c in "_-" for c in name), "name must be a simple directory name")
    available_datasets = (*FIXED_DATASET_SIZES, "mixture")
    _check(dataset in available_datasets, f"dataset must be one of {', '.join(available_datasets)}")
    _check(isinstance(cluster_counts, list) and cluster_counts
           and all(type(k) is int and k > 0 for k in cluster_counts)
           and len(set(cluster_counts)) == len(cluster_counts), "k must list distinct positive integers")
    custom = config.get("initializers", {})
    reserved = BUILTIN_INITIALIZERS.keys() | {"oracle"}
    _check(isinstance(custom, dict), "initializers must map method names to class specifications")
    for method, spec in custom.items():
        _check(method and method not in reserved, f"Invalid custom initializer name {method!r}")
        _check(isinstance(spec, dict) and spec.keys() <= {"class", "options"}
               and isinstance(spec.get("class"), str) and isinstance(spec.get("options", {}), dict),
               f"Initializer {method!r} needs a class string and optional options object")
    available = reserved | custom.keys()
    _check(isinstance(methods, list) and methods and all(isinstance(m, str) and m in available for m in methods)
           and len(set(methods)) == len(methods), f"methods must list distinct names from {sorted(available)}")
    for field in ("trials", "max_iter", "run_seed"):
        minimum = 0 if field == "run_seed" else 1
        _check(type(config[field]) is int and config[field] >= minimum, f"Invalid {field}")
    factor = config.get("cap_factor", 4.0)
    _check(type(factor) in (int, float) and isfinite(factor) and factor > 0, "cap_factor must be positive")
    local_trials = config.get("greedy_local_trials")
    _check(local_trials is None or type(local_trials) is int and local_trials > 0,
           "greedy_local_trials must be a positive integer")
    _check(config.get("optimizer", "lloyd") in ("lloyd", "compressed_lloyd"),
           "optimizer must be lloyd or compressed_lloyd")
    allowed = base | {"cap_factor", "greedy_local_trials", "initializers", "optimizer"}
    if dataset == "mixture":
        allowed |= {"scenarios", "data_seeds", "n_inliers"}
        _validate_mixture(config)
    else:
        allowed.add("paper_reference")
        _check("paper_reference" not in config or isinstance(config["paper_reference"], str),
               "paper_reference must be a JSON path relative to the config")
        _check("oracle" not in methods, "oracle is available on mixture experiments")
        n = FIXED_DATASET_SIZES[dataset]
        _check(max(cluster_counts) <= n, "k cannot exceed the dataset size")
    _check(config.keys() <= allowed, f"Unknown config fields: {sorted(config.keys() - allowed)}")
    return config


def _validate_mixture(config):
    n = config.get("n_inliers")
    _check(type(n) is int and n >= 5 and config["k"] == [5], "Mixtures require n_inliers >= 5 and k = [5]")
    seeds = config.get("data_seeds")
    _check(isinstance(seeds, list) and seeds and all(type(s) is int and s >= 0 for s in seeds)
           and len(set(seeds)) == len(seeds), "data_seeds must list distinct nonnegative integers")
    scenarios = config.get("scenarios")
    _check(isinstance(scenarios, list) and scenarios, "Specify at least one mixture scenario")
    ids = set()
    for case in scenarios:
        _check(isinstance(case, dict), "Each scenario must be an object")
        name, dimension, kind = (case.get(key) for key in ("id", "dimension", "contamination"))
        _check(isinstance(name, str) and name and name not in ids, "Scenario ids must be distinct strings")
        _check(type(dimension) is int and dimension >= 2, f"{name}: dimension must be at least 2")
        _check(kind in ("none", "single", "diffuse", "compact", "matched"), f"{name}: invalid contamination")
        allowed = {"id", "dimension", "contamination"}
        if "rare_fractions" in case:
            allowed |= _validate_multi_rare_case(case, n)
        if "rare_fraction" in case or kind == "matched":
            allowed.add("rare_fraction")
            rare = case.get("rare_fraction")
            _check(type(rare) in (float, int) and 0 < rare < 0.2
                   and 1 <= round(n * rare) <= n - 4, f"{name}: invalid rare_fraction")
            if "rare_distance_rms" in case:
                allowed.add("rare_distance_rms")
                distance = case["rare_distance_rms"]
                _check(type(distance) in (float, int) and isfinite(distance) and distance >= 2,
                       f"{name}: rare_distance_rms must be at least 2")
        if kind in ("single", "diffuse", "compact") or (kind == "matched" and "distance_rms" in case):
            allowed.add("distance_rms")
            minimum = 2 if kind == "matched" else 3
            distance = case.get("distance_rms")
            _check(type(distance) in (float, int) and isfinite(distance) and distance >= minimum,
                   f"{name}: distance_rms must be at least {minimum}")
        if kind in ("diffuse", "compact") or (kind == "matched" and "fraction" in case):
            allowed.add("fraction")
            fraction = case.get("fraction")
            _check(type(fraction) in (float, int) and 0 < fraction < 0.5
                   and round(n * fraction / (1 - fraction)) > 0, f"{name}: invalid outlier fraction")
        _check(case.keys() <= allowed, f"{name}: unknown scenario fields: {sorted(case.keys() - allowed)}")
        ids.add(name)


def _validate_multi_rare_case(case, n):
    name = case["id"]
    _check("rare_fraction" not in case and case["contamination"] in ("none", "diffuse", "compact"),
           f"{name}: rare_fractions supports clean, diffuse, or compact cases")
    fractions = case["rare_fractions"]
    _check(isinstance(fractions, list) and len(fractions) <= 4
           and all(type(f) in (int, float) and 0 < f < 0.2 and round(n * f) > 0 for f in fractions)
           and sum(round(n * f) for f in fractions) <= n - (5 - len(fractions)),
           f"{name}: specify up to four rare fractions with rows remaining for common groups")
    angles = case.get("rare_angles_degrees")
    _check(isinstance(angles, list) and len(angles) == len(fractions)
           and all(type(a) in (int, float) and isfinite(a) for a in angles)
           and len({a % 360 for a in angles}) == len(angles), f"{name}: specify distinct rare angles")
    distance = case.get("rare_distance_rms")
    _check(type(distance) in (int, float) and isfinite(distance) and distance >= 3,
           f"{name}: rare_distance_rms must be at least 3")
    _check(case.get("distribution", "normal") in ("normal", "student_t"), f"{name}: unknown inlier distribution")
    return {"rare_fractions", "rare_angles_degrees", "rare_distance_rms", "distribution"}
