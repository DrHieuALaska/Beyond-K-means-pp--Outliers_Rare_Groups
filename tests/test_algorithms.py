import unittest
from importlib.util import find_spec
from unittest.mock import Mock

import numpy as np

from kmeans_bench.initialization.capped_greedy_pp import CappedGreedyPlusPlusInitializer
from kmeans_bench.initialization.pool import CandidatePool, PoolInitializer
from kmeans_bench.initialization.sampling import seed_centers
from kmeans_bench.optimization.lloyd import assign, lloyd


class AlgorithmTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("numba") is not None, "Requires the intrusion extra")
    def test_compressed_lloyd_matches_full_lloyd_with_duplicates(self):
        from kmeans_bench.optimization.compressed_lloyd import CompressedLloyd

        points = np.repeat(np.array([[0.0, 0.0], [2.0, 0.0], [3.0, 0.0], [8.0, 0.0], [10.0, 0.0]]),
                           [31, 5, 13, 28, 4], axis=0)
        starting_centers = points[[0, 0, -1]]
        expected = lloyd(points, starting_centers, 20)
        optimizer = CompressedLloyd(points)
        actual = optimizer.fit(starting_centers, 20)
        np.testing.assert_array_equal(actual.labels, expected.labels)
        np.testing.assert_allclose(actual.centers, expected.centers)
        np.testing.assert_allclose(actual.squared_distances, expected.squared_distances)
        np.testing.assert_array_equal(optimizer.initial_distances(starting_centers), assign(points, starting_centers)[1])
        self.assertEqual(actual.iterations, expected.iterations)
        self.assertEqual(actual.converged, expected.converged)
        self.assertLess(actual.distance_evaluations, expected.distance_evaluations)

    def test_methods_share_first_center_and_count_work(self):
        points = np.arange(30, dtype=float).reshape(15, 2)
        seeds = [seed_centers(points, 4, np.random.default_rng(5), method, local_trials=3)
                 for method in ("uniform", "kmeans_pp", "capped_pp", "greedy_pp")]
        self.assertEqual(len({seed.indices[0] for seed in seeds}), 1)
        self.assertEqual([seed.distance_evaluations for seed in seeds], [0, 45, 45, 150])
        self.assertTrue(all(len(set(seed.indices)) == 4 for seed in seeds))

    def test_duplicate_coordinates_fall_back_to_available_rows(self):
        points = np.zeros((4, 2))
        for method in ("uniform", "kmeans_pp", "capped_pp", "greedy_pp"):
            seed = seed_centers(points, 4, np.random.default_rng(5), method)
            self.assertEqual(set(seed.indices), set(range(4)))

    def test_capped_greedy_samples_capped_weights_and_scores_full_sse(self):
        points = np.array([[0.0], [1.0], [2.0], [3.0], [40.0]])
        rng = Mock(spec=np.random.Generator)
        rng.integers.return_value = 0
        rng.choice.return_value = np.array([1, 2, 4])
        seed = CappedGreedyPlusPlusInitializer(cap_factor=1, local_trials=3).seed(points, 2, rng)

        weights = np.array([0, 1, 4, 6.5, 6.5])
        rng.choice.assert_called_once()
        np.testing.assert_allclose(rng.choice.call_args.kwargs["p"], weights / weights.sum())
        self.assertEqual(rng.choice.call_args.kwargs["size"], 3)
        self.assertEqual(seed.indices, (0, 4))
        self.assertEqual(seed.distance_evaluations, len(points) * 4)

    def test_capped_greedy_matches_capped_with_one_candidate(self):
        points = np.array([[0.0], [0.0], [2.0], [3.0], [40.0]])
        for cap in (1, 8):
            regular = seed_centers(points, 5, np.random.default_rng(5), "capped_pp", cap_factor=cap)
            hybrid = CappedGreedyPlusPlusInitializer(cap, local_trials=1).seed(
                points, 5, np.random.default_rng(5)
            )
            self.assertEqual(regular, hybrid)

    def test_pool_pruning_objectives_choose_different_seeds_on_an_outlier(self):
        points = np.repeat([0.0, 6.0, 40.0], [40, 13, 1])
        indices = np.array([0, 40, 53])
        distances = (points[:, None] - points[indices]) ** 2
        pool = CandidatePool(indices, distances, distances.size)
        self.assertEqual(pool.prune(2, None), (0, 53))
        self.assertEqual(pool.prune(2, 4.0), (0, 40))

    def test_pool_initializers_share_candidates_when_seed_and_replacements_match(self):
        points = np.random.default_rng(8).normal(size=(35, 3))
        mixed = PoolInitializer(replacement_draws=0).seed(points, 5, np.random.default_rng(9))
        sse = PoolInitializer("known_rare_count").prepare(points, 5, known_rare_count=2)
        capped = PoolInitializer("known_rare_count", cutoff_multiplier=4).prepare(points, 5, known_rare_count=2)
        a = sse.seed(np.random.default_rng(9))
        b = capped.seed(np.random.default_rng(9))
        self.assertEqual(a.pool_indices, b.pool_indices)
        self.assertEqual(a.pool_indices[:13], mixed.pool_indices[:13])
        self.assertEqual(len(set(a.pool_indices)), 15)
        self.assertEqual(len(set(a.indices)), 5)
        self.assertGreater(sse.distance_evaluations, 0)

    def test_lloyd_preserves_center_count_and_returns_nearest_assignments(self):
        points = np.array([[0.0], [1.0], [8.0], [9.0]])
        starting_centers = np.array([[0.0], [0.0], [8.0]])
        fit = lloyd(points, starting_centers, 20)
        self.assertTrue(fit.converged)
        self.assertEqual(fit.centers.shape, starting_centers.shape)
        self.assertEqual(fit.distance_evaluations, (fit.iterations + 1) * 4 * 3)
        labels, distances = assign(points, fit.centers)
        np.testing.assert_array_equal(fit.labels, labels)
        np.testing.assert_array_equal(fit.squared_distances, distances)
        self.assertLessEqual(distances.sum(), assign(points, starting_centers)[1].sum())
