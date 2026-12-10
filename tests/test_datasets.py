import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist

from kmeans_bench.datasets.norm25 import _microsoft_rand, load_norm25
from kmeans_bench.datasets.real_world import load_cloud, load_spam
from kmeans_bench.datasets.synthetic import make_mixture


class DatasetTests(unittest.TestCase):
    def test_norm25_matches_archived_potentials(self):
        data = load_norm25()
        self.assertEqual(data.points.shape, (10000, 15))
        np.testing.assert_array_equal(np.bincount(data.labels), np.full(25, 400))
        truth = cdist(data.points, data.means, metric="sqeuclidean").min(axis=1).mean()
        self.assertAlmostEqual(truth, 15.56981637372661, places=10)

        rng = _microsoft_rand(1)
        for _ in range(data.points.size + data.means.size):
            next(rng)
        available = list(range(len(data.points)))
        indices = []
        for _ in range(25):
            index = int(next(rng) * len(available))
            indices.append(available[index])
            available[index] = available[-1]
            available.pop()
        sse = cdist(data.points, data.points[indices], metric="sqeuclidean").min(axis=1).mean()
        self.assertEqual(f"{sse:.6g}", "105183")  # First k=25 uniform seed-only trial.

    def test_cloud_parses_only_first_block(self):
        rows = b" ".join([b"1"] * 10) + b"\n"
        later = b" ".join([b"2"] * 10) + b"\n"
        raw = b"Header\n" + rows * 1024 + b"Another header\n" + later * 1024
        with patch("kmeans_bench.datasets.real_world._verified_bytes", return_value=raw):
            cloud = load_cloud(Path("unused"))
        np.testing.assert_array_equal(cloud.points, np.ones((1024, 10)))
        self.assertIsNone(cloud.labels)

    def test_cloud_rejects_a_modified_cache(self):
        with TemporaryDirectory() as directory:
            data_dir = Path(directory)
            (data_dir / "cloud.data").write_bytes(b"wrong input")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                load_cloud(data_dir)

    def test_spam_feature_variant_excludes_only_the_target(self):
        row = b",".join([b"2"] * 57 + [b"1"]) + b"\n"
        with patch("kmeans_bench.datasets.real_world._verified_bytes", return_value=row * 4601):
            historical = load_spam(Path("unused"), include_target=True)
            features = load_spam(Path("unused"), include_target=False)
        self.assertEqual(historical.points.shape, (4601, 58))
        self.assertEqual(features.points.shape, (4601, 57))
        np.testing.assert_array_equal(historical.points[:, :-1], features.points)
        np.testing.assert_array_equal(historical.points[:, -1], np.ones(4601))
        self.assertTrue(historical.metadata["target_column_included"])
        self.assertFalse(features.metadata["target_column_included"])

    def test_diffuse_geometry_and_rare_pairing(self):
        clean = {"id": "clean", "dimension": 15, "contamination": "none"}
        diffuse = {**clean, "contamination": "diffuse", "distance_rms": 3, "fraction": 0.05}
        baseline = make_mixture(clean, 11, 500)
        contaminated = make_mixture(diffuse, 11, 500)
        np.testing.assert_array_equal(baseline.points, contaminated.points[:500])
        bounds = contaminated.metadata["outlier_distance_rms"]
        self.assertGreaterEqual(bounds["min"], 3 - 1e-12)
        self.assertLessEqual(bounds["max"], 3.1 + 1e-12)

        rare = {**clean, "dimension": 2, "rare_fraction": 0.01}
        rare_clean = make_mixture(rare, 11, 500)
        matched = make_mixture({**rare, "contamination": "matched"}, 11, 500)
        np.testing.assert_array_equal(rare_clean.points, matched.points[:500])
        self.assertEqual(np.count_nonzero(matched.labels == 4), 5)
        self.assertEqual(np.count_nonzero(matched.labels == -1), 5)

    def test_rare_and_contaminant_geometry_can_vary_independently(self):
        scenario = {
            "id": "rare", "dimension": 15, "contamination": "matched",
            "rare_fraction": 0.05, "rare_distance_rms": 2.5, "fraction": 0.1,
        }
        baseline = make_mixture(scenario, 11, 500)
        shifted = make_mixture({**scenario, "distance_rms": 10}, 11, 500)
        self.assertEqual(np.count_nonzero(shifted.labels == 4), 25)
        self.assertEqual(np.count_nonzero(shifted.labels == -1), 56)
        np.testing.assert_array_equal(baseline.points[:500], shifted.points[:500])
        np.testing.assert_array_equal(baseline.means, shifted.means)

        radius = shifted.metadata["rms_radius"]
        common_means = shifted.means[:4]
        rare_mean = shifted.means[4]
        self.assertAlmostEqual(cdist([rare_mean], common_means).min() / radius, 2.5)
        # Replay uses the same noise draws, so the first outlier's shift is the mean's shift.
        shifted_mean = -rare_mean + (shifted.points[500] - baseline.points[500])
        self.assertAlmostEqual(cdist([shifted_mean], common_means).min() / radius, 10)

    def test_multi_rare_mixture_preserves_two_target_labels_and_paired_inliers(self):
        scenario = {"id": "two", "dimension": 4, "contamination": "none",
                    "rare_fractions": [0.02, 0.01], "rare_angles_degrees": [75, 245], "rare_distance_rms": 5}
        clean = make_mixture(scenario, 17, 500)
        diffuse = make_mixture({**scenario, "contamination": "diffuse", "fraction": 0.02, "distance_rms": 8}, 17, 500)
        self.assertEqual(clean.rare_targets, (3, 4))
        np.testing.assert_array_equal(np.bincount(clean.labels)[-2:], [10, 5])
        np.testing.assert_array_equal(clean.points, diffuse.points[:500])
        self.assertGreaterEqual(diffuse.metadata["outlier_distance_rms"]["min"], 8)
