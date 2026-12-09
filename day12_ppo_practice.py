"""Day 12: PPO arithmetic on one batch; plain Python, no model.
Run: python3 day12_ppo_practice.py
Implement the three functions; the tests intentionally fail until you do.

ratio r = pi_new(a|s) / pi_old(a|s) for a sampled action; adv is its advantage.
"""
import math
import unittest


def clipped_objective(r, adv, eps=0.2):
    """Return min(r * adv, clip(r, 1 - eps, 1 + eps) * adv)."""
    raise NotImplementedError("Implement clipped_objective")


def clip_fraction(ratios, advs, eps=0.2):
    """Share of samples where the clipped objective is flat in r, that is
    adv > 0 and r > 1 + eps, or adv < 0 and r < 1 - eps (strictly).
    Return None for an empty batch.
    """
    raise NotImplementedError("Implement clip_fraction")


def approx_kl(old_logps, new_logps):
    """Approximate KL(old || new) from samples drawn by the old policy.
    For each sample, ratio = exp(new_logp - old_logp); average
    (ratio - 1) - log(ratio). Return None for an empty batch.
    """
    raise NotImplementedError("Implement approx_kl")


class ObjectiveTests(unittest.TestCase):
    def test_four_corners(self):
        self.assertAlmostEqual(clipped_objective(0.5, 2), 1.0)
        self.assertAlmostEqual(clipped_objective(1.5, 2), 2.4)
        self.assertAlmostEqual(clipped_objective(0.5, -2), -1.6)
        self.assertAlmostEqual(clipped_objective(1.5, -2), -3.0)

    def test_inside_band_is_unclipped(self):
        self.assertAlmostEqual(clipped_objective(1.1, 3), 3.3)
        self.assertAlmostEqual(clipped_objective(0.9, -1), -0.9)

    def test_other_eps(self):
        self.assertAlmostEqual(clipped_objective(1.5, 1, eps=0.1), 1.1)


class ClipFractionTests(unittest.TestCase):
    def test_four_corners(self):
        self.assertEqual(clip_fraction([0.5, 1.5, 0.5, 1.5], [2, 2, -2, -2]), 0.5)

    def test_learner_a_and_boundary(self):
        self.assertEqual(clip_fraction([0.9, 1.3], [1, 1]), 0.5)
        self.assertEqual(clip_fraction([1.2], [1]), 0.0)

    def test_zero_advantage_is_never_flat_by_this_rule(self):
        self.assertEqual(clip_fraction([2.0, 0.1], [0, 0]), 0.0)

    def test_empty(self):
        self.assertIsNone(clip_fraction([], []))


class KLTests(unittest.TestCase):
    def test_same_policy_is_zero(self):
        self.assertAlmostEqual(approx_kl([-1.0, -2.0], [-1.0, -2.0]), 0.0)

    def test_learner_b(self):
        self.assertAlmostEqual(approx_kl([-1.0, -2.0], [-1.2, -1.6]), 0.0552777, places=6)

    def test_never_negative(self):
        self.assertGreater(approx_kl([-0.5], [-3.0]), 0.0)
        self.assertGreater(approx_kl([-3.0], [-0.5]), 0.0)

    def test_empty(self):
        self.assertIsNone(approx_kl([], []))


if __name__ == "__main__":
    unittest.main()
