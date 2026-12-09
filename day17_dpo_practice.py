"""Day 17: the DPO loss for one preference pair.
Plain Python with the math module, no model. Run: python3 day17_dpo_practice.py
Implement the three functions; the tests intentionally fail until you do.

h is a reply's log ratio: log pi_theta(y|x) - log pi_ref(y|x).
The margin is m = beta * (h_chosen - h_rejected).
"""
import math
import unittest


def log_ratio(policy_token_logps, ref_token_logps):
    """Sequence log ratio of one reply: the sum over its tokens of
    (policy log prob - reference log prob). Raise ValueError if the two
    lists have different lengths.
    """
    raise NotImplementedError("Implement log_ratio")


def dpo_loss(h_chosen, h_rejected, beta):
    """-log sigmoid(m). Must not overflow for large |m|: use
    log(1 + exp(-m)) for m >= 0 and -m + log(1 + exp(m)) for m < 0.
    """
    raise NotImplementedError("Implement dpo_loss")


def push_weight(h_chosen, h_rejected, beta):
    """sigmoid(-m): how hard the gradient pushes this pair (before beta)."""
    raise NotImplementedError("Implement push_weight")


class LogRatioTests(unittest.TestCase):
    def test_sum_of_differences(self):
        self.assertAlmostEqual(log_ratio([-1.0, -2.0, -0.5], [-0.8, -1.5, -0.2]), -1.0)

    def test_equal_models(self):
        self.assertAlmostEqual(log_ratio([-3.0, -1.0], [-3.0, -1.0]), 0.0)

    def test_length_mismatch(self):
        with self.assertRaises(ValueError):
            log_ratio([-1.0], [-1.0, -2.0])


class LossTests(unittest.TestCase):
    def test_deep_example(self):
        self.assertAlmostEqual(dpo_loss(-1, -3, 0.5), 0.3132617, places=6)

    def test_variant_first_step(self):
        self.assertAlmostEqual(dpo_loss(0, 0, 0.5), math.log(2))

    def test_challenge(self):
        self.assertAlmostEqual(dpo_loss(1, 2, 0.5), 0.9740770, places=6)

    def test_learner_a(self):
        self.assertAlmostEqual(dpo_loss(2, -3, 0.1), 0.4740770, places=6)

    def test_stable(self):
        self.assertAlmostEqual(dpo_loss(0, 2000, 1.0), 2000.0)
        self.assertAlmostEqual(dpo_loss(2000, 0, 1.0), 0.0)


class WeightTests(unittest.TestCase):
    def test_learner_b(self):
        self.assertAlmostEqual(push_weight(-1, -3, 0.5), 0.2689414, places=6)
        self.assertAlmostEqual(push_weight(1, 2, 0.5), 0.6224593, places=6)

    def test_first_step(self):
        self.assertAlmostEqual(push_weight(0, 0, 0.5), 0.5)


if __name__ == "__main__":
    unittest.main()
