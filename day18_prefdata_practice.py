"""Day 18: checking preference data before training on it.
Plain Python, no model. Run: python3 day18_prefdata_practice.py
Implement the three functions; the tests intentionally fail until you do.
"""
import unittest


def weighted_win_rate(slice_rates, mix):
    """slice_rates and mix are dicts keyed by slice name, for example
    {"simple": 0.8, "complex": 0.2} and {"simple": 0.9, "complex": 0.1}.
    Return the sum over slices of rate * share. Raise ValueError if the keys
    differ or the shares do not sum to 1 (within 1e-9).
    """
    raise NotImplementedError("Implement weighted_win_rate")


def swap_consistency(verdicts):
    """verdicts: a list of (winner_in_order_1, winner_in_order_2) tuples, the
    reply id the judge picked when the pair was shown in each order.
    Return the share of pairs with the same winner both times; None if empty.
    """
    raise NotImplementedError("Implement swap_consistency")


def first_position_rate(records):
    """records: a list of (shown_first, picked) reply ids, one per verdict.
    Return the share of verdicts that picked the reply shown first; None if
    empty. An unbiased judge on random order gives about 0.5.
    """
    raise NotImplementedError("Implement first_position_rate")


A = {"simple": 0.8, "complex": 0.2}
B = {"simple": 0.76, "complex": 0.6}


class WeightedTests(unittest.TestCase):
    def test_deep_example(self):
        self.assertAlmostEqual(weighted_win_rate(A, {"simple": 0.9, "complex": 0.1}), 0.74)

    def test_challenge(self):
        self.assertAlmostEqual(weighted_win_rate(B, {"simple": 0.9, "complex": 0.1}), 0.744)
        self.assertAlmostEqual(weighted_win_rate(A, {"simple": 0.7, "complex": 0.3}), 0.62)
        self.assertAlmostEqual(weighted_win_rate(B, {"simple": 0.7, "complex": 0.3}), 0.712)

    def test_learner_a(self):
        self.assertAlmostEqual(weighted_win_rate(A, {"simple": 0.5, "complex": 0.5}), 0.5)
        self.assertAlmostEqual(weighted_win_rate(B, {"simple": 0.5, "complex": 0.5}), 0.68)

    def test_bad_mix(self):
        with self.assertRaises(ValueError):
            weighted_win_rate(A, {"simple": 0.9, "complex": 0.2})
        with self.assertRaises(ValueError):
            weighted_win_rate(A, {"simple": 1.0})


class SwapTests(unittest.TestCase):
    def test_variant(self):
        v = [("X", "X")] * 70 + [("X", "Y")] * 30
        self.assertAlmostEqual(swap_consistency(v), 0.7)

    def test_learner_b(self):
        self.assertAlmostEqual(swap_consistency([("X", "X"), ("X", "Y"), ("Y", "Y"), ("Y", "X")]), 0.5)

    def test_empty(self):
        self.assertIsNone(swap_consistency([]))


class PositionTests(unittest.TestCase):
    def test_always_first(self):
        self.assertAlmostEqual(first_position_rate([("X", "X"), ("Y", "Y"), ("X", "X")]), 1.0)

    def test_mixed(self):
        self.assertAlmostEqual(first_position_rate([("X", "X"), ("Y", "X"), ("X", "Y"), ("Y", "Y")]), 0.5)

    def test_empty(self):
        self.assertIsNone(first_position_rate([]))


if __name__ == "__main__":
    unittest.main()
