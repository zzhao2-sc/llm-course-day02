"""Day 11: policy-gradient arithmetic for a softmax policy; plain Python, no model.
Run: python3 day11_pg_practice.py
Implement the three functions; the tests intentionally fail until you do.

A policy over a few replies is a list of logits. softmax() is given.
"""
import math
import unittest


def softmax(logits):
    m = max(logits)
    e = [math.exp(x - m) for x in logits]
    z = sum(e)
    return [v / z for v in e]


def grad_log_prob(logits, action):
    """Return a list g with g[k] = d/d logits[k] of log softmax(logits)[action].
    For a softmax this is (1 if k == action else 0) - p[k].
    """
    raise NotImplementedError("Implement grad_log_prob")


def reinforce_estimate(logits, action, reward, baseline):
    """Return the REINFORCE estimate for one sample, a list with one entry per
    logit: (reward - baseline) * grad_log_prob(logits, action).
    """
    raise NotImplementedError("Implement reinforce_estimate")


def leave_one_out_baselines(rewards):
    """For each sample i, return the mean reward of all OTHER samples.
    Raise ValueError when there are fewer than two rewards.
    """
    raise NotImplementedError("Implement leave_one_out_baselines")


def expected_estimate(logits, rewards, baseline_of_action):
    """Exact expectation over actions of reinforce_estimate (given, for tests)."""
    p = softmax(logits)
    out = [0.0] * len(logits)
    for a, pa in enumerate(p):
        est = reinforce_estimate(logits, a, rewards[a], baseline_of_action(a))
        out = [o + pa * e for o, e in zip(out, est)]
    return out


class GradTests(unittest.TestCase):
    def assertListAlmost(self, a, b):
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=9)

    def test_two_equal_replies(self):
        self.assertListAlmost(grad_log_prob([0.0, 0.0], 0), [0.5, -0.5])
        self.assertListAlmost(grad_log_prob([0.0, 0.0], 1), [-0.5, 0.5])

    def test_three_replies_sum_to_zero(self):
        g = grad_log_prob([0.0, 0.0, math.log(2)], 2)
        self.assertListAlmost(g, [-0.25, -0.25, 0.5])
        self.assertAlmostEqual(sum(g), 0.0, places=9)


class ReinforceTests(unittest.TestCase):
    def assertListAlmost(self, a, b):
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=9)

    def test_lesson_no_baseline(self):
        self.assertAlmostEqual(reinforce_estimate([0.0, 0.0], 0, 10, 0)[0], 5.0)
        self.assertAlmostEqual(reinforce_estimate([0.0, 0.0], 1, 11, 0)[0], -5.5)

    def test_full_vector(self):
        self.assertListAlmost(reinforce_estimate([0.0, 0.0], 0, 10, 0), [5.0, -5.0])
        self.assertListAlmost(reinforce_estimate([0.0, 0.0], 1, 11, 10.5), [-0.25, 0.25])

    def test_lesson_with_baseline_has_no_spread(self):
        a = reinforce_estimate([0.0, 0.0], 0, 10, 10.5)[0]
        b = reinforce_estimate([0.0, 0.0], 1, 11, 10.5)[0]
        self.assertAlmostEqual(a, -0.25)
        self.assertAlmostEqual(b, -0.25)

    def test_constant_baseline_keeps_expectation(self):
        no_b = expected_estimate([0.0, 0.0], [10, 11], lambda a: 0.0)
        with_b = expected_estimate([0.0, 0.0], [10, 11], lambda a: 10.5)
        self.assertListAlmost(no_b, with_b)

    def test_action_dependent_baseline_is_biased(self):
        # rewards are all zero, so the true gradient is zero
        biased = expected_estimate([0.0, 0.0], [0, 0], lambda a: [1.0, 0.0][a])
        self.assertListAlmost(biased, [-0.25, 0.25])

    def test_hands_on(self):
        self.assertAlmostEqual(reinforce_estimate([0.0, 0.0], 0, 2, 1)[0], 0.5)
        self.assertAlmostEqual(reinforce_estimate([0.0, 0.0], 1, 0, 1)[0], 0.5)


class LeaveOneOutTests(unittest.TestCase):
    def test_learner_b(self):
        b = leave_one_out_baselines([3, 1, 2, 2])
        for x, y in zip(b, [5 / 3, 7 / 3, 2.0, 2.0]):
            self.assertAlmostEqual(x, y)

    def test_does_not_include_own_reward(self):
        self.assertEqual(leave_one_out_baselines([1, 0, 2]), [1.0, 1.5, 0.5])

    def test_needs_two(self):
        with self.assertRaises(ValueError):
            leave_one_out_baselines([4])


if __name__ == "__main__":
    unittest.main()
