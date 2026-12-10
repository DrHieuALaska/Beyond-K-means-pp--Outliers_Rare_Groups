import unittest
from importlib.util import find_spec
from unittest.mock import Mock

import numpy as np

from kmeans_bench.initialization.capped_greedy_pp import CappedGreedyPlusPlusInitializer
from kmeans_bench.initialization.pick import PickEvidence, PickRule
from kmeans_bench.initialization.pool import (CandidatePool, coherent_cutoffs, coherent_group_alert,
                                             mixed_pool, prune_candidates)
from kmeans_bench.initialization.sampling import seed_centers
from kmeans_bench.optimization.lloyd import assign, lloyd
from kmeans_bench.optimization.trimmed_lloyd import trimmed_lloyd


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

    def test_pool_is_distinct_and_shared_across_pruning_objectives(self):
        points = np.array([[0.0], [0.0], [1.0], [2.0], [6.0], [8.0], [40.0]])
        short = mixed_pool(points, 4, np.random.default_rng(6))
        pool = mixed_pool(points, 7, np.random.default_rng(6))
        np.testing.assert_array_equal(short.indices, pool.indices[:4])
        self.assertEqual(set(pool.indices), set(range(len(points))))
        for cutoff in (None, 4.0):
            active = list(range(len(pool.indices)))
            costs = pool.squared_distances if cutoff is None else np.minimum(pool.squared_distances, cutoff)
            while len(active) > 2:
                removal_cost = [costs[:, [col for col in active if col != drop]].min(axis=1).sum()
                                for drop in active]
                del active[int(np.argmin(removal_cost))]
            np.testing.assert_array_equal(prune_candidates(pool, 2, cutoff), active)

    def test_tail_proposal_prefers_neighbor_support_over_an_isolated_point(self):
        points = np.repeat([0.0, 10.0, 100.0], [200, 18, 1])[:, None]
        ordinary = mixed_pool(points, 2, np.random.default_rng(5))
        enriched = mixed_pool(points, 2, np.random.default_rng(5), tail_proposals=1, scale_squared=1.0)
        self.assertEqual(enriched.indices[0], ordinary.indices[0])
        self.assertEqual(points[enriched.indices[0], 0], 0.0)
        self.assertEqual(points[enriched.indices[1], 0], 10.0)
        self.assertEqual(enriched.proposal_distance_evaluations, 218 * 217 // 2)

    def test_tail_proposal_handles_a_single_remaining_row(self):
        points = np.zeros((2, 2))
        pool = mixed_pool(points, 2, np.random.default_rng(5), tail_proposals=1, scale_squared=1.0)
        self.assertEqual(set(pool.indices), {0, 1})
        self.assertEqual(pool.proposal_distance_evaluations, 0)

    def test_pool_pick_checks_support_and_coverage_in_both_starts(self):
        points = np.repeat([0.0, 1.0, 12.0, 30.0, 80.0], [100, 20, 100, 18, 1])
        indices = np.array([0, 100, 120, 220, 238])
        pool = CandidatePool(indices, (points[:, None] - points[indices]) ** 2)
        capped = np.array([0, 1, 2])
        rule = PickRule("pool_pick_test", 3, 0.003)
        for sse, branch, reason in (
            ([0, 2, 3], "sse", "supported_sse_center"),
            ([0, 2, 4], "capped", "weak_sse_support"),
            ([0, 1, 3], "capped", "supported_capped_center"),
            ([0, 1, 2], "capped", "no_distinct_sse_center"),
        ):
            with self.subTest(sse=sse):
                selected = np.array(sse)
                evidence = PickEvidence.from_pool(pool, selected, capped, 1)
                self.assertEqual(rule.choose(evidence, selected, capped), (branch, reason))

    def test_trimmed_lloyd_retains_assignments_and_excludes_remote_point_from_update(self):
        points = np.array([[-0.5], [0.0], [0.5], [9.5], [10.0], [10.5], [100.0]])
        centers = np.array([[0.0], [10.0]])
        fit = trimmed_lloyd(points, centers, 20, 1)
        self.assertTrue(fit.converged)
        self.assertEqual(len(fit.labels), len(points))
        np.testing.assert_array_equal(fit.retained, [True, True, True, True, True, True, False])
        np.testing.assert_array_equal(fit.centers, centers)
        ordinary = lloyd(points, centers, 20)
        zero_trim = trimmed_lloyd(points, centers, 20, 0)
        np.testing.assert_array_equal(zero_trim.centers, ordinary.centers)
        np.testing.assert_array_equal(zero_trim.labels, ordinary.labels)

    def test_soft_protection_changes_pruning_without_forcing_cluster_count(self):
        points = np.repeat([0.0, 3.0, 20.0], [6, 6, 5])
        indices = np.array([0, 6, 12])
        pool = CandidatePool(indices, (points[:, None] - points[indices]) ** 2)
        np.testing.assert_array_equal(prune_candidates(pool, 2, 1.0), [0, 1])
        np.testing.assert_array_equal(prune_candidates(pool, 2, 1.0, protection=(1.0, .2)), [1, 2])
        np.testing.assert_array_equal(prune_candidates(pool, 1, 1.0, protection=(1.0, .2)), [1])

    def test_coherent_cutoffs_keep_a_small_represented_group(self):
        points = np.repeat([0.0, 3.0, 20.0, 80.0], [12, 12, 6, 1])
        indices = np.array([0, 12, 24, 30])
        pool = CandidatePool(indices, (points[:, None] - points[indices]) ** 2)
        cutoff = coherent_cutoffs(pool, 1, 4, 32)
        np.testing.assert_array_equal(cutoff[:, 0], [32] * 30 + [4])
        np.testing.assert_array_equal(prune_candidates(pool, 2, 4), [0, 1])
        np.testing.assert_array_equal(prune_candidates(pool, 2, cutoff), [1, 2])

    def test_coherent_group_alert_merges_nearby_cells_and_flags_competitors(self):
        indices = np.array([0, 40, 100, 130, 140])
        points = np.repeat([0.0, 1.0, 10.0, 20.0, 50.0], [40, 60, 30, 10, 5])
        pool = CandidatePool(indices, (points[:, None] - points[indices]) ** 2)
        self.assertEqual(coherent_group_alert(pool, 2, 1), (4, (100, 130)))
        self.assertEqual(coherent_group_alert(pool, 3, 1), (4, ()))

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
