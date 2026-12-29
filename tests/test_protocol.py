"""Fast protocol and regression tests. Run with unittest discovery."""

from itertools import combinations, product
import unittest

import numpy as np

from ranktwo.features import is_bias, paired_scores, shortlist, tied_is
from ranktwo.gallery import fit_bank, rerank
from ranktwo.merge import split_probability, top_two
from ranktwo.metrics import decisions, gallery_metrics, midpoint, shift_interval, survivor_mask
from ranktwo.paired import exchangeable, margin_null
from ranktwo.statistics import clustered, exact, paired


class PairTests(unittest.TestCase):
    def setUp(self):
        self.scores = np.array([[[.9, .5], [.8, .2]], [[.3, .1], [.95, .6]]])

    def test_counterexample_and_interval(self):
        sep, joint, flags = decisions(self.scores)
        self.assertTrue(sep and not joint and flags.all())
        low, high = shift_interval(self.scores)
        gap = -np.diff(midpoint(self.scores)).item()
        self.assertLess(low, gap)
        self.assertLess(gap, high)
        shifted = self.scores + [0, gap]
        self.assertTrue(decisions(shifted)[1])
        np.testing.assert_array_equal(decisions(shifted)[2], flags)
        self.assertFalse(decisions(self.scores + [0, low])[1])

    def test_ties_and_reversed_direction(self):
        self.assertFalse(decisions(np.ones((2, 2, 2)))[0])
        self.assertFalse(decisions(self.scores, -self.scores)[0])
        with self.assertRaises(ValueError):
            decisions(np.zeros((2, 4)))
        with self.assertRaises(ValueError):
            decisions(np.full((2, 2, 2), np.nan))

    def test_tied_is_preserves_decisions(self):
        rng = np.random.default_rng(7)
        x = paired_scores(rng.normal(size=(6, 2, 4)), rng.normal(size=(6, 2, 2, 4)))
        bias = is_bias(rng.normal(size=(20, 6, 2, 2)), beta=15)
        np.testing.assert_array_equal(decisions(x)[2], decisions(tied_is(x, bias))[2])
        np.testing.assert_allclose(is_bias(np.full((100, 3), .4), 10000), .4)

    def test_nulls(self):
        self.assertEqual(exchangeable(), (40320, 1120, 720, 400))
        report = margin_null(self.scores[None], draws=15)
        self.assertEqual(report["observed_pct"], report["expected_pct"])

    def test_retention(self):
        eligible, retained = survivor_mask([[.9, .5]], [[.8, .2]], [[.2, .1]])
        self.assertTrue(eligible.item())
        self.assertFalse(retained.item())


class GalleryTests(unittest.TestCase):
    def test_variable_counts(self):
        values = gallery_metrics([4, 1, 2, 3, 4], [2, 3])
        np.testing.assert_allclose(values["P2"], [.5, .5])
        np.testing.assert_allclose(values["MAP"], [.75, (.5 + 2 / 3 + .75) / 3])
        with self.assertRaises(ValueError):
            gallery_metrics([1, 1], [2])

    def test_stable_reranking(self):
        scores = [[0., 2., 3.], [0., 1., 1.]]
        actual = rerank([1, 3, 4, 2], [2, 2], scores)
        np.testing.assert_array_equal(actual, [1, 2, 4, 2])
        free = rerank([1, 3, 4, 2], [2, 2], scores, lock=False)
        np.testing.assert_array_equal(free, [3, 1, 4, 1])

    def test_folds_and_features(self):
        rng = np.random.default_rng(9)
        x, y, b = [rng.normal(size=(n, 8)) for n in (6, 30, 12)]
        x, y, b = [a / np.linalg.norm(a, axis=1, keepdims=True) for a in (x, y, b)]
        counts = np.full(6, 5)
        f, v, ranks, ids = shortlist(x, y, b, counts, chunk=2)
        self.assertEqual(f.shape, (6, 20, 8))
        np.testing.assert_allclose(f[:, 0, 0], (x @ y.T).max(axis=1))
        np.testing.assert_allclose(f[..., 1], (b @ y.T).mean(axis=0)[ids])
        np.testing.assert_allclose(v[:, :2].mean(axis=1), gallery_metrics(ranks, counts)["P2"])
        w = fit_bank({"f0": f[:3], "v0": v[:3], "f1": f[3:], "v1": v[3:]})
        self.assertTrue(np.isfinite(w).all())
        r = rerank(ranks, counts, f[..., :5] @ w)
        np.testing.assert_array_equal(ranks == 1, r == 1)


class ListTests(unittest.TestCase):
    def test_same_union_different_partition(self):
        rel = [True, False, True, False]
        self.assertEqual(top_two(rel, [1, 1, 0, 0]), (1, 2))
        self.assertEqual(top_two(rel, [1, 0, 0, 1]), (1, 1))
        with self.assertRaises(ValueError):
            top_two(rel, [1, 1, 1, 1])

    def test_balanced_null_by_enumeration(self):
        n = 4
        dist = np.zeros(2 * n)
        for positions in combinations(range(2 * n), n):
            label = np.isin(np.arange(2 * n), positions)
            dist[np.flatnonzero(label != label[0])[0]] += 1
        mass, tail = split_probability(n, 2 * n)
        np.testing.assert_allclose(dist / dist.sum(), mass)
        self.assertEqual(tail, 0)

    def test_sign_flip(self):
        delta = clustered([2, 1, -1, 4], [1, 1, 2, 3])
        expected = np.mean([abs(delta @ x) >= abs(delta.sum()) for x in product((-1, 1), repeat=3)])
        self.assertEqual(exact(delta), expected)
        self.assertAlmostEqual(paired(delta), expected, delta=.01)
        self.assertEqual(exact(np.zeros(5)), 1.)


if __name__ == "__main__":
    unittest.main()
