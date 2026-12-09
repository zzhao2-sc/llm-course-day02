"""Day 26: jagged batches and the quadratic attention term.
Plain Python, no model. Run: python3 day26_jagged_practice.py
Implement the three functions; the tests intentionally fail until you do.
"""
import unittest


def to_offsets(lengths):
    """Offsets for a jagged batch: [0, l0, l0 + l1, ..., sum(lengths)].
    Raise ValueError for a negative length.
    """
    raise NotImplementedError("Implement to_offsets")


def split_jagged(values, offsets):
    """Return the list of histories values[offsets[i]:offsets[i + 1]].
    Raise ValueError unless offsets start at 0, never decrease, and end at
    len(values).
    """
    raise NotImplementedError("Implement split_jagged")


def quad_cost(lengths, pad_to=None):
    """Quadratic score terms (no causal halving). Without padding: the sum of
    S * S over histories. With pad_to: len(lengths) * pad_to * pad_to.
    Raise ValueError if pad_to is smaller than the longest history.
    """
    raise NotImplementedError("Implement quad_cost")


class OffsetTests(unittest.TestCase):
    def test_learner_a(self):
        self.assertEqual(to_offsets([2, 4, 3]), [0, 2, 6, 9])

    def test_empty_and_zero(self):
        self.assertEqual(to_offsets([]), [0])
        self.assertEqual(to_offsets([0, 2]), [0, 0, 2])

    def test_negative(self):
        with self.assertRaises(ValueError):
            to_offsets([2, -1])


class SplitTests(unittest.TestCase):
    def test_round_trip(self):
        values = list("abcdefghi")
        self.assertEqual(split_jagged(values, [0, 2, 6, 9]), [list("ab"), list("cdef"), list("ghi")])

    def test_empty_history(self):
        self.assertEqual(split_jagged([1, 2], [0, 0, 2]), [[], [1, 2]])

    def test_bad_offsets(self):
        for bad in ([1, 2, 3], [0, 3, 2, 3], [0, 2]):
            with self.assertRaises(ValueError):
                split_jagged([1, 2, 3], bad)


class CostTests(unittest.TestCase):
    def test_deep_example(self):
        self.assertEqual(quad_cost([100, 1000]), 1010000)
        self.assertEqual(quad_cost([100, 1000], pad_to=1000), 2000000)

    def test_challenge(self):
        self.assertEqual(quad_cost([200, 400, 800]), 840000)
        self.assertEqual(quad_cost([200, 400, 800], pad_to=800), 1920000)

    def test_learner_b(self):
        self.assertEqual(quad_cost([50, 50, 400], pad_to=400), 480000)
        self.assertEqual(quad_cost([50, 50, 400]), 165000)

    def test_pad_too_small(self):
        with self.assertRaises(ValueError):
            quad_cost([10, 20], pad_to=15)


if __name__ == "__main__":
    unittest.main()
