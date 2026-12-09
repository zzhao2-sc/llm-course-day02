"""Day 25: roofline floors and communication overlap.
Plain Python, no profiler. Run: python3 day25_roofline_practice.py
Implement the three functions; the tests intentionally fail until you do.

Units: FLOPs, bytes, FLOP/s, bytes/s, seconds (or any one time unit).
"""
import unittest


def attainable(peak_flops, bandwidth, intensity):
    """Simplified roofline: min(peak_flops, bandwidth * intensity)."""
    raise NotImplementedError("Implement attainable")


def kernel_floor(flops, nbytes, peak_flops, bandwidth):
    """Lower bound on a kernel's time assuming memory and compute overlap
    perfectly. Return (seconds, limit) where seconds = max(flops / peak,
    nbytes / bandwidth) and limit is "memory" if the memory time is at least
    the compute time, else "compute".
    """
    raise NotImplementedError("Implement kernel_floor")


def overlap_report(measured, compute, comm):
    """One step with `compute` and `comm` measured alone. Return a dict:
      "lower": max(compute, comm)   (perfect overlap)
      "upper": compute + comm       (fully serial)
      "exposed": measured - compute (assumes compute kept its solo speed)
      "hidden_fraction": (compute + comm - measured) / comm
    Raise ValueError if measured is outside [lower, upper] (allow 1e-9).
    """
    raise NotImplementedError("Implement overlap_report")


PEAK, BW = 100e12, 1e12


class RooflineTests(unittest.TestCase):
    def test_deep_example_point(self):
        self.assertAlmostEqual(attainable(PEAK, BW, 20) / 1e12, 20.0)

    def test_ridge_and_beyond(self):
        self.assertAlmostEqual(attainable(PEAK, BW, 100) / 1e12, 100.0)
        self.assertAlmostEqual(attainable(PEAK, BW, 400) / 1e12, 100.0)


class FloorTests(unittest.TestCase):
    def test_deep_example(self):
        t, limit = kernel_floor(2e12, 100e9, PEAK, BW)
        self.assertAlmostEqual(t, 0.1)
        self.assertEqual(limit, "memory")

    def test_variant_vector_add(self):
        t, limit = kernel_floor(1e9, 12e9, PEAK, BW)
        self.assertAlmostEqual(t, 0.012)
        self.assertEqual(limit, "memory")

    def test_learner_a(self):
        t, limit = kernel_floor(4e13, 1e11, PEAK, BW)
        self.assertAlmostEqual(t, 0.4)
        self.assertEqual(limit, "compute")


class OverlapTests(unittest.TestCase):
    def test_learner_b(self):
        r = overlap_report(105, 80, 50)
        self.assertEqual((r["lower"], r["upper"]), (80, 130))
        self.assertAlmostEqual(r["exposed"], 25)
        self.assertAlmostEqual(r["hidden_fraction"], 0.5)

    def test_ends(self):
        self.assertAlmostEqual(overlap_report(80, 80, 50)["hidden_fraction"], 1.0)
        self.assertAlmostEqual(overlap_report(130, 80, 50)["hidden_fraction"], 0.0)

    def test_comm_longer_than_compute(self):
        r = overlap_report(60, 40, 60)
        self.assertEqual(r["lower"], 60)
        self.assertAlmostEqual(r["exposed"], 20)

    def test_impossible(self):
        with self.assertRaises(ValueError):
            overlap_report(70, 80, 50)
        with self.assertRaises(ValueError):
            overlap_report(140, 80, 50)


if __name__ == "__main__":
    unittest.main()
