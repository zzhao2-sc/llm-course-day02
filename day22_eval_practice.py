"""Day 22: confidence intervals and paired comparison for an evaluation.
Plain Python with math and random, no model. Run: python3 day22_eval_practice.py
Implement the three functions; the tests intentionally fail until you do.
"""
import math
import random
import unittest


def wald_ci(k, n, z=1.96):
    """k right out of n. Return (p, lo, hi) with p = k / n and
    lo, hi = p -/+ z * sqrt(p * (1 - p) / n). Raise ValueError if n <= 0.
    """
    raise NotImplementedError("Implement wald_ci")


def paired_diff_ci(a_only, b_only, n, z=1.96):
    """Same n questions for both models. a_only = questions only A got right,
    b_only = questions only B got right. Per question d = (B right) - (A right).
    Return (diff, lo, hi): diff = mean(d), var(d) = mean(d*d) - mean(d)**2
    (both means divide by n), then SE = sqrt(var(d) / n) and the interval is
    diff -/+ z * SE.
    """
    raise NotImplementedError("Implement paired_diff_ci")


def paired_bootstrap(a, b, reps, seed):
    """a, b: lists of 0/1, a[i] and b[i] are the two models on question i.
    Using random.Random(seed), draw reps resamples of question indices (with
    replacement, same size as a), keeping each question's pair together; for
    each, compute mean(b) - mean(a). Return (lo, hi): the 2.5th and 97.5th
    percentiles of the sorted differences (index int(0.025 * reps) and
    int(0.975 * reps) - 1).
    """
    raise NotImplementedError("Implement paired_bootstrap")


def outcomes(both, a_only, b_only, neither):
    a = [1] * both + [1] * a_only + [0] * b_only + [0] * neither
    b = [1] * both + [0] * a_only + [1] * b_only + [0] * neither
    return a, b


class WaldTests(unittest.TestCase):
    def test_deep_example(self):
        p, lo, hi = wald_ci(200, 400)
        self.assertAlmostEqual(p, 0.5)
        self.assertAlmostEqual(lo, 0.451, places=3)
        self.assertAlmostEqual(hi, 0.549, places=3)

    def test_learner_a(self):
        p, lo, hi = wald_ci(90, 100)
        self.assertAlmostEqual(lo, 0.8412, places=4)
        self.assertAlmostEqual(hi, 0.9588, places=4)

    def test_bad_n(self):
        with self.assertRaises(ValueError):
            wald_ci(0, 0)


class PairedTests(unittest.TestCase):
    def test_variant(self):
        d, lo, hi = paired_diff_ci(2, 12, 100)
        self.assertAlmostEqual(d, 0.10)
        self.assertAlmostEqual(lo, 0.0293, places=3)
        self.assertAlmostEqual(hi, 0.1707, places=3)

    def test_challenge(self):
        d, lo, hi = paired_diff_ci(20, 30, 100)
        self.assertAlmostEqual(d, 0.10)
        self.assertAlmostEqual(lo, -0.0372, places=3)
        self.assertAlmostEqual(hi, 0.2372, places=3)

    def test_no_disagreement(self):
        self.assertEqual(paired_diff_ci(0, 0, 50), (0.0, 0.0, 0.0))


class BootstrapTests(unittest.TestCase):
    def test_learner_b_pairing_matters(self):
        a, b = outcomes(60, 2, 12, 26)
        lo, hi = paired_bootstrap(a, b, 4000, seed=7)
        self.assertAlmostEqual(lo, 0.029, delta=0.02)
        self.assertAlmostEqual(hi, 0.171, delta=0.02)
        self.assertGreater(lo, 0)

    def test_deterministic(self):
        a, b = outcomes(40, 20, 30, 10)
        self.assertEqual(paired_bootstrap(a, b, 500, seed=1), paired_bootstrap(a, b, 500, seed=1))


if __name__ == "__main__":
    unittest.main()
