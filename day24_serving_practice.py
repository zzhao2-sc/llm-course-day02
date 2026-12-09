"""Day 24: serving metrics from timestamps, and static batching waste.
Plain Python with math, no model. Run: python3 day24_serving_practice.py
Implement the three functions; the tests intentionally fail until you do.
"""
import math
import unittest


def timing_metrics(t_arrive, token_times):
    """token_times: the times at which each output token was sent, in order.
    Return (ttft, tpot): ttft = first token time - t_arrive;
    tpot = (last - first) / (number of tokens - 1), or None with one token.
    Raise ValueError if token_times is empty.
    """
    raise NotImplementedError("Implement timing_metrics")


def percentile(values, q):
    """Nearest-rank percentile, 0 < q <= 100: sort the values and return the
    one at rank ceil(q / 100 * n) (ranks start at 1). None for an empty list.
    """
    raise NotImplementedError("Implement percentile")


def static_utilization(lengths, batch):
    """Requests are grouped in order into batches of `batch` (the last may be
    smaller). A batch occupies batch * max(its lengths) slot-steps, even when
    it has fewer requests. Return total tokens / total occupied slot-steps.
    """
    raise NotImplementedError("Implement static_utilization")


class TimingTests(unittest.TestCase):
    def test_deep_example(self):
        times = [1.1] + [1.1 + 0.1 * (k + 1) for k in range(20)]
        ttft, tpot = timing_metrics(0.0, times)
        self.assertAlmostEqual(ttft, 1.1)
        self.assertAlmostEqual(tpot, 0.1)

    def test_learner_a(self):
        ttft, tpot = timing_metrics(0.0, [0.8, 0.9, 1.0, 1.1, 1.2])
        self.assertAlmostEqual(ttft, 0.8)
        self.assertAlmostEqual(tpot, 0.1)

    def test_offset_and_single(self):
        self.assertEqual(timing_metrics(5.0, [5.5]), (0.5, None))
        with self.assertRaises(ValueError):
            timing_metrics(0.0, [])


class PercentileTests(unittest.TestCase):
    def test_p99_of_100(self):
        values = list(range(1, 101))
        self.assertEqual(percentile(values, 99), 99)
        self.assertEqual(percentile(values, 100), 100)

    def test_unsorted_small(self):
        self.assertEqual(percentile([3.0, 1.0, 2.0, 8.0], 50), 2.0)
        self.assertEqual(percentile([3.0, 1.0, 2.0, 8.0], 99), 8.0)

    def test_empty(self):
        self.assertIsNone(percentile([], 99))


class BatchTests(unittest.TestCase):
    def test_variant(self):
        self.assertAlmostEqual(static_utilization([10, 10, 10, 50], 4), 0.4)

    def test_learner_b(self):
        self.assertAlmostEqual(static_utilization([10, 10, 10, 50, 20, 20], 2), 0.75)

    def test_partial_last_batch(self):
        self.assertAlmostEqual(static_utilization([10, 10, 30], 2), 50 / 80)


if __name__ == "__main__":
    unittest.main()
