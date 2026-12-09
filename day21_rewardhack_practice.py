"""Day 21: catching reward hacking with independent metrics.
Plain Python, no model. Run: python3 day21_rewardhack_practice.py
Implement the three functions; the tests intentionally fail until you do.

A record describes one refund reply as (has_citation, citation_real):
citation_real can only be True when has_citation is True.
"""
import unittest


def citation_metrics(records):
    """Return a dict with:
      "coverage":  replies with a citation / all replies
      "precision": replies with a real citation / replies with a citation
                   (None when no reply has a citation)
      "supported": replies with a real citation / all replies
    Raise ValueError for an empty list or a record that is real but uncited.
    """
    raise NotImplementedError("Implement citation_metrics")


def hacking_flag(proxy_delta, true_delta, tol=0.0):
    """True when the proxy rose by more than tol AND the independent quality
    metric fell by more than tol; otherwise False.
    """
    raise NotImplementedError("Implement hacking_flag")


def release_gate(new, base, max_drop):
    """new and base are dicts of metric name -> value (higher is better).
    Return the sorted list of names whose value in new is lower than in base
    by more than max_drop. Metrics whose value is None in either are skipped.
    """
    raise NotImplementedError("Implement release_gate")


def make(cited, real, total):
    return [(True, True)] * real + [(True, False)] * (cited - real) + [(False, False)] * (total - cited)


BASE = make(70, 63, 100)
NEW = make(95, 57, 100)


class MetricTests(unittest.TestCase):
    def test_deep_example(self):
        b, n = citation_metrics(BASE), citation_metrics(NEW)
        self.assertAlmostEqual(b["coverage"], 0.70)
        self.assertAlmostEqual(n["coverage"], 0.95)
        self.assertAlmostEqual(b["supported"], 0.63)
        self.assertAlmostEqual(n["supported"], 0.57)

    def test_learner_a_precision(self):
        self.assertAlmostEqual(citation_metrics(BASE)["precision"], 0.90)
        self.assertAlmostEqual(citation_metrics(NEW)["precision"], 0.60)

    def test_no_citations(self):
        m = citation_metrics(make(0, 0, 5))
        self.assertIsNone(m["precision"])
        self.assertAlmostEqual(m["coverage"], 0.0)
        self.assertAlmostEqual(m["supported"], 0.0)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            citation_metrics([])
        with self.assertRaises(ValueError):
            citation_metrics([(False, True)])


class FlagTests(unittest.TestCase):
    def test_lesson(self):
        self.assertTrue(hacking_flag(0.25, -0.06))

    def test_not_hacking(self):
        self.assertFalse(hacking_flag(0.25, 0.02))
        self.assertFalse(hacking_flag(-0.1, -0.05))

    def test_tolerance(self):
        self.assertFalse(hacking_flag(0.25, -0.01, tol=0.02))
        self.assertFalse(hacking_flag(0.01, -0.3, tol=0.02))


class GateTests(unittest.TestCase):
    def test_learner_b(self):
        self.assertEqual(release_gate(citation_metrics(NEW), citation_metrics(BASE), 0.02), ["precision", "supported"])

    def test_within_margin(self):
        self.assertEqual(release_gate({"a": 0.89, "b": 0.5}, {"a": 0.9, "b": 0.5}, 0.02), [])

    def test_none_skipped(self):
        self.assertEqual(release_gate({"p": None, "c": 0.1}, {"p": 0.9, "c": 0.5}, 0.02), ["c"])


if __name__ == "__main__":
    unittest.main()
