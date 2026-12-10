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
    def test_pool_pilot_pairs_cutoffs_and_optimizer_starts(self):
        config = {
            "name": "pool", "dataset": "mixture", "max_iter": 20, "k": [5],
            "methods": ["kmeans_pp", "oracle"], "trials": 2, "run_seed": 18,
            "data_seeds": [1, 2], "n_inliers": 50,
            "pool_pilot": {"pool_sizes": [10], "cutoff_multipliers": [1], "trim_fraction": 0.05},
            "scenarios": [{"id": "one", "dimension": 2, "contamination": "single", "distance_rms": 10}],
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "test.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            output, count = run(config_path, root, root / "output", progress=lambda _: None)
            self.assertEqual(count, 28)
            self.assertTrue((output / "pool_deltas.csv").is_file())
            with (output / "runs.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            for seed in ("1", "2"):
                for trial in ("1", "2"):
                    fits = {row["method"]: row for row in rows if row["data_seed"] == seed and row["trial"] == trial}
                    capped = fits["pool_10_cap_1"]
                    trimmed = fits["pool_10_cap_1_trimmed"]
                    self.assertEqual(capped["pool_indices"], fits["pool_10_sse"]["pool_indices"])
                    self.assertEqual(capped["seed_indices"], trimmed["seed_indices"])
                    self.assertEqual(trimmed["trim_count"], "3")
                cutoffs = {row["score_cutoff"] for row in rows if row["data_seed"] == seed}
                self.assertEqual(len(cutoffs), 1)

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

    def test_pool_pick_records_the_selected_fit_and_charges_both_prunings(self):
        branches = ["pool_10_tail_1_sse", "pool_10_tail_1_cap_4"]
        rule = "pool_pick_test"
        config = {
            "name": "pick", "dataset": "mixture", "k": [5], "methods": ["kmeans_pp"],
            "trials": 2, "run_seed": 18, "max_iter": 50, "data_seeds": [1], "n_inliers": 100,
            "pool_pilot": {
                "pool_sizes": [10], "cutoff_multipliers": [4], "tail_proposals": [1],
                "pruning_methods": branches,
                "pick_rules": [{"name": rule, "separation": 4, "min_core_fraction": 0.002}],
            },
            "scenarios": [{"id": "clean", "dimension": 2, "contamination": "none"}],
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "test.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            output, count = run(config_path, root, root / "output", progress=lambda _: None)
            self.assertEqual(count, 8)
            with (output / "runs.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            for trial in ("1", "2"):
                fits = {row["method"]: row for row in rows if row["trial"] == trial}
                chosen = fits[rule]
                self.assertIn(chosen["pick_source"], branches)
                source = fits[chosen["pick_source"]]
                for field in ("pool_indices", "seed_indices", "final_sse", "lloyd_time_ns", "seed_distance_evaluations"):
                    self.assertEqual(chosen[field], source[field])
                self.assertGreater(int(chosen["seed_time_ns"]), max(int(fits[m]["seed_time_ns"]) for m in branches))
            with (output / "pool_deltas.csv").open(newline="", encoding="utf-8") as file:
                self.assertEqual({r["baseline"] for r in csv.DictReader(file) if r["method"] == rule}, set(branches))

    def test_protection_pilot_uses_one_score_cutoff_and_pairs_trim_levels(self):
        protected = "pool_10_cap_0.5_protect"
        config = {
            "name": "protect", "dataset": "mixture", "max_iter": 20, "k": [5],
            "methods": ["kmeans_pp"], "trials": 2, "run_seed": 18,
            "data_seeds": [1], "n_inliers": 100,
            "pool_pilot": {
                "pool_sizes": [10], "cutoff_multipliers": [0.5, 4], "protection_strength": 0.1,
                "selection_cutoff_multiplier": 4, "pruning_methods": ["pool_10_cap_0.5", protected],
                "trim_schedule": {protected: [0.01, 0.02], "pool_10_cap_0.5": [0.01]},
            },
            "scenarios": [{"id": "one", "dimension": 2, "contamination": "single", "distance_rms": 10}],
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "test.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            output, count = run(config_path, root, root / "output", progress=lambda _: None)
            self.assertEqual(count, 12)
            with (output / "runs.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len({r["score_cutoff"] for r in rows}), 1)
            starts = {r["seed_indices"] for r in rows if r["start_method"] == protected and r["trial"] == "1"}
            self.assertEqual(len(starts), 1)
            with (output / "pool_deltas.csv").open(newline="", encoding="utf-8") as file:
                comparisons = {(r["method"], r["baseline"]) for r in csv.DictReader(file)}
            self.assertIn((protected + "_trim_0.01", "pool_10_cap_0.5_trim_0.01"), comparisons)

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
                    return [{key: value for key, value in row.items() if not key.endswith("_time_ns")}
                            for row in csv.DictReader(file)]

            first_rows = objective_rows(output)
            self.assertEqual(first_rows, objective_rows(second))
            self.assertEqual(sum(row["method"] == "oracle" for row in first_rows), 2)
            for row in first_rows:
                self.assertLessEqual(float(row["final_sse"]), float(row["initial_sse"]) + 1e-9)
