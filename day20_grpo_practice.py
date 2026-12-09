"""Day 20: GRPO group-relative advantages and degenerate groups.
Plain Python with the math module, no model. Run: python3 day20_grpo_practice.py
Implement the three functions; the tests intentionally fail until you do.

A group is the list of rewards for G replies to the same prompt.
"""
import math
import unittest


def group_advantages(rewards, normalize=True, eps=1e-6):
    """Subtract the group mean from every reward. If normalize is True, also
    divide by (population standard deviation + eps); population means divide
    by G, not G - 1. An all-equal group gives all zeros. Return a list.
    """
    raise NotImplementedError("Implement group_advantages")


def p_no_signal(p, G):
    """Each of G replies is independently correct (reward 1) with probability
    p, else 0. Return the probability that all G rewards are equal.
    """
    raise NotImplementedError("Implement p_no_signal")


def signal_groups(groups):
    """groups: a list of reward lists. Return the indices of groups whose
    rewards are not all equal (those that can give a gradient).
    """
    raise NotImplementedError("Implement signal_groups")


class AdvantageTests(unittest.TestCase):
    def assertList(self, a, b, places=4):
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=places)

    def test_deep_example(self):
        self.assertList(group_advantages([1, 1, 0, 0]), [1, 1, -1, -1])

    def test_all_equal(self):
        self.assertList(group_advantages([1, 1, 1, 1]), [0, 0, 0, 0])
        self.assertList(group_advantages([0, 0, 0], normalize=False), [0, 0, 0])

    def test_challenge_centered_only(self):
        self.assertList(group_advantages([1, 0, 0], normalize=False), [2 / 3, -1 / 3, -1 / 3], places=7)

    def test_learner_a(self):
        self.assertList(group_advantages([1, 0, 0]), [1.41421, -0.70711, -0.70711])

    def test_eps_is_added_to_std(self):
        self.assertList(group_advantages([1, 0], eps=1.0), [1 / 3, -1 / 3])

    def test_variant_tiny_difference(self):
        self.assertList(group_advantages([0.51, 0.49]), [1, -1], places=3)


class SignalTests(unittest.TestCase):
    def test_lesson(self):
        self.assertAlmostEqual(p_no_signal(0.9, 4), 0.6562)
        self.assertAlmostEqual(p_no_signal(0.1, 4), 0.6562)
        self.assertAlmostEqual(p_no_signal(0.5, 4), 0.125)

    def test_learner_b(self):
        self.assertAlmostEqual(p_no_signal(0.9, 8), 0.43046722, places=7)

    def test_edges(self):
        self.assertAlmostEqual(p_no_signal(1.0, 5), 1.0)
        self.assertAlmostEqual(p_no_signal(0.5, 1), 1.0)

    def test_signal_groups(self):
        self.assertEqual(signal_groups([[1, 1, 1], [1, 0, 0], [0, 0], [0.5, 0.25]]), [1, 3])
        self.assertEqual(signal_groups([]), [])


if __name__ == "__main__":
    unittest.main()
