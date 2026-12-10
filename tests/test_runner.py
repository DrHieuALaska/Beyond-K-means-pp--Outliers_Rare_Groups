import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from kmeans_bench.__main__ import run
from kmeans_bench.initialization import Initializer, Seeding


class LastRowsInitializer(Initializer):
    def __init__(self, skip):
        self.skip = skip

    def _seed(self, points, k, rng):
        if len(points) < 10:
            raise ValueError("This initializer requires at least 10 rows")
        end = len(points) - self.skip
        return Seeding(tuple(range(end - k, end)), 0)


class RunnerTests(unittest.TestCase):
    def test_config_loads_an_independent_initializer(self):
        config = {
            "name": "custom", "dataset": "mixture", "max_iter": 20, "k": [5],
            "methods": ["kmeans_pp", "last_rows"], "trials": 1, "run_seed": 18,
            "initializers": {
                "last_rows": {"class": f"{__name__}:LastRowsInitializer", "options": {"skip": 2}},
            },
            "data_seeds": [1], "n_inliers": 50,
            "scenarios": [{"id": "clean", "dimension": 2, "contamination": "none"}],
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "test.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            output, count = run(config_path, root, root / "output", progress=lambda _: None)
            self.assertEqual(count, 2)
            with (output / "runs.csv").open(newline="", encoding="utf-8") as file:
                rows = {row["method"]: row for row in csv.DictReader(file)}
            self.assertEqual(json.loads(rows["last_rows"]["seed_indices"]), [43, 44, 45, 46, 47])
            saved = json.loads((output / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["initializers"], config["initializers"])

    def test_raw_runs_and_replay(self):
        config = {
            "name": "small", "dataset": "mixture", "max_iter": 20, "k": [5],
            "methods": ["kmeans_pp", "capped_pp", "oracle"], "trials": 2, "run_seed": 18,
            "data_seeds": [1, 2], "n_inliers": 50,
            "scenarios": [{"id": "one", "dimension": 2, "contamination": "single", "distance_rms": 10}],
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "test.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            output, count = run(config_path, root, root / "first", progress=lambda _: None)
            second, _ = run(output / "config.json", root, root / "second", progress=lambda _: None)
            self.assertEqual(count, 10)
            with self.assertRaises(FileExistsError):
                run(config_path, root, output, progress=lambda _: None)
            self.assertTrue((output / "paired_deltas.csv").is_file())

            def objective_rows(path):
                with (path / "runs.csv").open(newline="", encoding="utf-8") as file:
                    return [{key: value for key, value in row.items()
                             if not key.endswith("_time_ns") and key != "time_ns_amortized"}
                            for row in csv.DictReader(file)]

            first_rows = objective_rows(output)
            self.assertEqual(first_rows, objective_rows(second))
            self.assertEqual(sum(row["method"] == "oracle" for row in first_rows), 2)
            for row in first_rows:
                self.assertLessEqual(float(row["final_sse"]), float(row["initial_sse"]) + 1e-9)

    def test_robustness_runner_records_pool_diagnostics_and_each_rare_group(self):
        config = {
            "name": "pool", "dataset": "mixture", "max_iter": 40, "k": [5],
            "methods": ["kmeans_pp", "enriched_sse", "enriched_cap", "oracle"], "trials": 2, "run_seed": 18,
            "data_seeds": [1], "n_inliers": 200,
            "initializers": {
                "enriched_sse": {"class": "kmeans_bench.initialization.pool:PoolInitializer",
                                 "options": {"replacement_draws": "known_rare_count"}},
                "enriched_cap": {"class": "kmeans_bench.initialization.pool:PoolInitializer",
                                 "options": {"replacement_draws": "known_rare_count", "cutoff_multiplier": 4}},
            },
            "scenarios": [{"id": "two", "dimension": 2, "contamination": "none",
                           "rare_fractions": [0.02, 0.01], "rare_angles_degrees": [75, 245], "rare_distance_rms": 5}],
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "cfg.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            output, count = run(config_path, root, root / "output", progress=lambda _: None)
            self.assertEqual(count, 7)
            with (output / "runs.csv").open(newline="", encoding="utf-8") as stream:
                first = {r["method"]: r for r in csv.DictReader(stream) if r["trial"] == "1"}
            self.assertEqual(first["enriched_sse"]["pool_indices"], first["enriched_cap"]["pool_indices"])
            for row in first.values():
                self.assertEqual(json.loads(row["rare_labels"]), [3, 4])
                self.assertEqual(float(row["rare_f1_min"]), min(json.loads(row["rare_f1_by_group"])))
            self.assertEqual(first["enriched_cap"]["replacement_draws"], "2")
            self.assertGreater(float(first["enriched_cap"]["distance_evaluations_amortized"]),
                               int(first["enriched_cap"]["seed_distance_evaluations"]))
