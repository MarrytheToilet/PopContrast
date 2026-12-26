"""Small, data-independent tests of the paired replays."""

import itertools
import unittest

import numpy as np

from .audit_replay import diversity_lists, matrices, rerank, select
from .diversity_replay import batch_rank, intra_list
from .history_policy import equal_size_random, history_gate, holm, paired


class PolicyTests(unittest.TestCase):
    def test_budget_and_tie_order(self):
        scores = dict(
            raw=dict(all=100, tail=20),
            first=dict(all=95, tail=23),
            second=dict(all=95, tail=23),
            outside=dict(all=94, tail=30),
            tied=dict(all=100, tail=20),
        )
        grid = list(scores)[1:]
        self.assertEqual(select(scores, grid), "first")
        self.assertEqual(select(scores, grid, 100), "raw")
        scores["second"]["all"] += 1
        self.assertEqual(select(scores, grid), "second")

    def test_unchanged_users_can_hide_a_budget_violation(self):
        grid = ["mild", "strong"]
        eligible = dict(
            raw=dict(all=135, tail=63),
            mild=dict(all=130, tail=80),
            strong=dict(all=127, tail=81),
        )
        full = {
            k: dict(all=v["all"] + 322, tail=v["tail"] + 37)
            for k, v in eligible.items()
        }
        self.assertEqual(select(full, grid), "strong")
        self.assertEqual(select(eligible, grid), "mild")

    def test_blocked_candidates_and_short_lists(self):
        cache = dict(
            items=np.array([3, 2, 1, 0, 4]),
            raw=np.array([10.0, 1.0, 1.0, 7.0, 2.0]),
            offsets=np.array([0, 3, 3, 4, 5]),
        )
        blocked = np.array([True, False, False, True, False])
        top = rerank(*matrices(cache, blocked))
        np.testing.assert_array_equal(
            top, [[1, 2, -1], [-1] * 3, [-1] * 3, [4, -1, -1]]
        )
        rankings = dict(
            diversity_lists(
                cache, blocked, {}, None, {"threshold": 0}, {"dpp": 0.5}, top
            )
        )
        for key in ("threshold", "dpp"):
            np.testing.assert_array_equal(rankings[key], top)

    def test_inclusive_cutoff(self):
        group = history_gate(np.array([1, 2, 4, 7]), np.array([3, 3, 6, 10]), 2, 3)
        np.testing.assert_array_equal(group, [False, True, True, True])

    def test_fixed_size_randomization(self):
        for changes in ([1, 1, 0, 0, 0, -1], [0] * 5, [1] * 5, [-1] * 5):
            n = len(changes)
            for size in range(n + 1):
                distribution = np.array(
                    [sum(s) for s in itertools.combinations(changes, size)]
                )
                for observed in np.unique(distribution):
                    stat = equal_size_random(
                        n, size, changes.count(1), changes.count(-1), observed
                    )
                    center = distribution.mean()
                    self.assertAlmostEqual(stat["mean"], center)
                    self.assertAlmostEqual(
                        stat["p_two_sided"],
                        np.mean(
                            abs(distribution - center) >= abs(observed - center) - 1e-10
                        ),
                    )

    def test_pair_and_multiplicity(self):
        a = np.array([1, 0, 1, 1, 0, 0], bool)
        b = np.array([0, 1, 0, 0, 0, 1], bool)
        m = np.array([1, 1, 1, 1, 1, 0], bool)
        stat = paired(a, b, m)
        self.assertEqual((stat["win"], stat["loss"], stat["delta_pp"]), (3, 1, 40))
        self.assertAlmostEqual(stat["p"], 0.625)
        self.assertEqual(paired(a, a, m)["p"], 1.0)
        np.testing.assert_allclose(
            holm([0.08, 0.01, 0.03, 0.025]), [0.08, 0.04, 0.075, 0.075]
        )

    def test_identical_candidates_and_ties(self):
        ids = np.arange(12)[::-1]
        features = np.eye(len(ids))
        cache = dict(items=ids, raw=np.ones(12), offsets=np.array([0, 12]))
        top = batch_rank(
            cache,
            np.arange(12)[::-1],
            features,
            {"all": 0, "none": 2},
            {"dpp": 0.75, "relevance": 1},
        )
        np.testing.assert_array_equal(top["raw"][0], np.arange(10))
        np.testing.assert_array_equal(top["none"], top["raw"])
        np.testing.assert_array_equal(top["relevance"], top["raw"])
        np.testing.assert_array_equal(top["all"][0], ids[:10])
        self.assertAlmostEqual(intra_list(top["dpp"], features), 0.5)


if __name__ == "__main__":
    unittest.main()
