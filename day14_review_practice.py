"""Day 14: evaluation summaries for a design review; plain Python, no model.
Run: python3 day14_review_practice.py
Implement the three functions; the tests intentionally fail until you do.

Each result is a dict: {"correct": bool, "high_risk": bool}.
A system profile is a dict: {"high": accuracy, "other": accuracy, "cost": cost}.
"""
import unittest


def accuracy(results, high_risk=None):
    """Share of results with correct True. With high_risk=None use all
    results; with True or False use only results whose high_risk matches.
    Return None when no results are selected.
    """
    raise NotImplementedError("Implement accuracy")


def zero_error_upper_bound(n, confidence=0.95):
    """After 0 errors in n independent cases, return the largest error rate p
    with (1 - p) ** n >= 1 - confidence, that is 1 - (1 - confidence) ** (1 / n).
    Raise ValueError when n < 1.
    """
    raise NotImplementedError("Implement zero_error_upper_bound")


def routed_summary(share_high, systems, high_to, other_to):
    """Route high-risk incidents (a share_high fraction) to systems[high_to]
    and the rest to systems[other_to]. Return {"accuracy": float, "cost": float}:
    the expected accuracy and the expected cost per incident.
    """
    raise NotImplementedError("Implement routed_summary")


def results(correct_high, total_high, correct_other, total_other):
    return ([{"correct": i < correct_high, "high_risk": True} for i in range(total_high)] +
            [{"correct": i < correct_other, "high_risk": False} for i in range(total_other)])


SYSTEMS = {"A": {"high": 0.75, "other": 0.97, "cost": 1.0},
           "B": {"high": 0.90, "other": 0.93, "cost": 2.0}}


class AccuracyTests(unittest.TestCase):
    def test_lesson_system_a(self):
        r = results(18, 20, 172, 180)
        self.assertEqual(accuracy(r), 0.95)
        self.assertEqual(accuracy(r, high_risk=True), 0.9)
        self.assertAlmostEqual(accuracy(r, high_risk=False), 172 / 180)

    def test_lesson_system_b(self):
        r = results(20, 20, 166, 180)
        self.assertEqual(accuracy(r), 0.93)
        self.assertEqual(accuracy(r, high_risk=True), 1.0)

    def test_empty_slice(self):
        self.assertIsNone(accuracy(results(0, 0, 3, 4), high_risk=True))
        self.assertIsNone(accuracy([]))


class BoundTests(unittest.TestCase):
    def test_twenty_cases(self):
        self.assertAlmostEqual(zero_error_upper_bound(20), 0.1391, places=4)

    def test_learner_a(self):
        self.assertAlmostEqual(zero_error_upper_bound(50), 0.0582, places=4)

    def test_more_cases_narrow_the_bound(self):
        self.assertLess(zero_error_upper_bound(200), zero_error_upper_bound(20))

    def test_needs_cases(self):
        with self.assertRaises(ValueError):
            zero_error_upper_bound(0)


class RoutingTests(unittest.TestCase):
    def test_challenge(self):
        r = routed_summary(0.1, SYSTEMS, "B", "A")
        self.assertAlmostEqual(r["accuracy"], 0.963)
        self.assertAlmostEqual(r["cost"], 1.1)

    def test_learner_b(self):
        r = routed_summary(0.2, SYSTEMS, "B", "A")
        self.assertAlmostEqual(r["accuracy"], 0.956)
        self.assertAlmostEqual(r["cost"], 1.2)

    def test_single_system(self):
        r = routed_summary(0.1, SYSTEMS, "A", "A")
        self.assertAlmostEqual(r["accuracy"], 0.948)
        self.assertAlmostEqual(r["cost"], 1.0)


if __name__ == "__main__":
    unittest.main()
