"""Day 19: measuring how far a policy moves.
Plain Python with the math module, no model. Run: python3 day19_kl_practice.py
Implement the three functions; the tests intentionally fail until you do.

A policy over a few refund replies is a list of probabilities that sums to 1.
"""
import math
import unittest


def kl(p, q):
    """KL(p || q) = sum of p_i * ln(p_i / q_i), in nats.
    Terms with p_i == 0 contribute 0. If q_i == 0 where p_i > 0, return
    math.inf. Raise ValueError if the lists have different lengths.
    """
    raise NotImplementedError("Implement kl")


def ratio_variance(old, new):
    """Variance, under the old policy, of the importance weight new_i / old_i:
    sum of old_i * (new_i / old_i - mean)**2, where mean is the weighted mean
    of the weights (it equals 1 when new sums to 1). Every old_i must be > 0.
    """
    raise NotImplementedError("Implement ratio_variance")


def shaped_rewards(score, logp_policy, logp_ref, beta):
    """Per-token rewards for one sampled reply: token t gets
    -beta * (logp_policy[t] - logp_ref[t]); the reply's score is added to the
    LAST token only. Return a list with one reward per token.
    """
    raise NotImplementedError("Implement shaped_rewards")


class KLTests(unittest.TestCase):
    def test_challenge(self):
        self.assertAlmostEqual(kl([0.7, 0.3], [0.8, 0.2]), 0.0281672, places=6)

    def test_learner_a_direction(self):
        self.assertAlmostEqual(kl([0.8, 0.2], [0.7, 0.3]), 0.0257320, places=6)

    def test_variant(self):
        self.assertAlmostEqual(kl([0.6, 0.4], [0.5, 0.5]), 0.0201355, places=6)
        self.assertAlmostEqual(kl([0.9, 0.1], [0.5, 0.5]), 0.3680642, places=6)

    def test_zeros(self):
        self.assertAlmostEqual(kl([1.0, 0.0], [0.5, 0.5]), math.log(2))
        self.assertEqual(kl([0.5, 0.5], [1.0, 0.0]), math.inf)
        self.assertAlmostEqual(kl([0.3, 0.7], [0.3, 0.7]), 0.0)

    def test_length(self):
        with self.assertRaises(ValueError):
            kl([1.0], [0.5, 0.5])


class RatioTests(unittest.TestCase):
    def test_deep_example(self):
        self.assertAlmostEqual(ratio_variance([0.5, 0.5], [0.6, 0.4]), 0.04)
        self.assertAlmostEqual(ratio_variance([0.5, 0.5], [0.9, 0.1]), 0.64)

    def test_uneven_old(self):
        self.assertAlmostEqual(ratio_variance([0.8, 0.2], [0.5, 0.5]), 0.5625)

    def test_same(self):
        self.assertAlmostEqual(ratio_variance([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]), 0.0)


class ShapedTests(unittest.TestCase):
    def test_learner_b(self):
        r = shaped_rewards(1.0, [-0.5, -1.0], [-0.7, -0.9], 0.1)
        self.assertEqual(len(r), 2)
        self.assertAlmostEqual(r[0], -0.02)
        self.assertAlmostEqual(r[1], 1.01)

    def test_no_drift(self):
        r = shaped_rewards(0.5, [-1.0, -2.0, -3.0], [-1.0, -2.0, -3.0], 0.2)
        for a, b in zip(r, [0.0, 0.0, 0.5]):
            self.assertAlmostEqual(a, b)

    def test_sum_is_score_minus_beta_kl_estimate(self):
        lp, lr = [-0.2, -0.4, -0.1], [-0.5, -0.6, -0.3]
        r = shaped_rewards(2.0, lp, lr, 0.5)
        self.assertAlmostEqual(sum(r), 2.0 - 0.5 * (0.3 + 0.2 + 0.2))
        self.assertAlmostEqual(r[0], -0.15)


if __name__ == "__main__":
    unittest.main()
