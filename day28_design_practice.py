"""Day 28: comparing candidate training designs with numbers.
Plain Python, no model. Run: python3 day28_design_practice.py
Implement the three functions; the tests intentionally fail until you do.
"""
import unittest


def throughput(batch, step_s):
    """Samples per second. Raise ValueError if step_s <= 0."""
    raise NotImplementedError("Implement throughput")


def time_to_target(samples, batch, step_s, sample_factor=1.0):
    """Seconds to process samples * sample_factor samples at this batch and
    step time (sample_factor > 1 means the design needs more samples to
    reach the same quality).
    """
    raise NotImplementedError("Implement time_to_target")


def pick_candidate(candidates, mem_limit):
    """candidates: list of dicts with "name", "batch", "step_s", "peak_mem".
    Among those with peak_mem <= mem_limit, return the name with the highest
    throughput; on a tie, the one with lower peak_mem. None if none fits.
    """
    raise NotImplementedError("Implement pick_candidate")


A = {"name": "A", "batch": 64, "step_s": 1.0, "peak_mem": 70}
B = {"name": "B", "batch": 128, "step_s": 1.6, "peak_mem": 76}


class ThroughputTests(unittest.TestCase):
    def test_deep_example(self):
        self.assertAlmostEqual(throughput(64, 1.0), 64)
        self.assertAlmostEqual(throughput(128, 1.6), 80)

    def test_bad_step(self):
        with self.assertRaises(ValueError):
            throughput(64, 0)


class TimeTests(unittest.TestCase):
    def test_variant(self):
        self.assertAlmostEqual(time_to_target(1e6, 128, 1.6, 1.2), 15000)
        self.assertAlmostEqual(time_to_target(1e6, 128, 1.6, 1.3), 16250)

    def test_learner_a(self):
        self.assertAlmostEqual(time_to_target(1e6, 64, 1.0), 15625)


class PickTests(unittest.TestCase):
    def test_both_fit(self):
        self.assertEqual(pick_candidate([A, B], 80), "B")

    def test_learner_b(self):
        self.assertEqual(pick_candidate([A, dict(B, peak_mem=85)], 80), "A")

    def test_none_and_tie(self):
        self.assertIsNone(pick_candidate([A, B], 60))
        c = {"name": "C", "batch": 32, "step_s": 0.4, "peak_mem": 50}
        self.assertEqual(pick_candidate([B, c], 80), "C")


if __name__ == "__main__":
    unittest.main()
