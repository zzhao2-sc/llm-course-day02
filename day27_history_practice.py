"""Day 27: history compression experiments without leaking through time.
Plain Python, no model. Run: python3 day27_history_practice.py
Implement the three functions; the tests intentionally fail until you do.

An event is (time, item). Times are numbers; larger is later.
"""
import unittest


def last_n(events, n):
    """Truncation: the n most recent events, returned oldest first. events
    may be in any order. n <= 0 returns []. Ties keep their input order.
    """
    raise NotImplementedError("Implement last_n")


def leaked(examples, val_start):
    """examples: training examples, each a dict with "label_time" and
    "history" (a list of event times). An example leaks if its label_time is
    at or after val_start, or any history time is at or after its own
    label_time. Return the sorted list of indices of leaking examples.
    """
    raise NotImplementedError("Implement leaked")


def relative_cost(tokens_a, sec_a, tokens_b, sec_b):
    """Same GPUs, same price: compare GPU seconds per token. Return
    (sec_b / tokens_b) / (sec_a / tokens_a) - 1, e.g. 0.25 for 25% more.
    """
    raise NotImplementedError("Implement relative_cost")


class LastNTests(unittest.TestCase):
    def test_lesson(self):
        ev = [(t, f"item{t}") for t in range(14)]
        self.assertEqual([t for t, _ in last_n(ev, 6)], [8, 9, 10, 11, 12, 13])

    def test_unordered_input(self):
        ev = [(5, "c"), (1, "a"), (9, "d"), (3, "b")]
        self.assertEqual(last_n(ev, 2), [(5, "c"), (9, "d")])

    def test_ties_keep_input_order(self):
        ev = [(3, "x"), (1, "a"), (3, "y")]
        self.assertEqual(last_n(ev, 3), [(1, "a"), (3, "x"), (3, "y")])

    def test_edges(self):
        self.assertEqual(last_n([(1, "a")], 5), [(1, "a")])
        self.assertEqual(last_n([(1, "a")], 0), [])


class LeakTests(unittest.TestCase):
    def test_learner_b(self):
        self.assertEqual(leaked([{"label_time": 50, "history": [10, 40, 55]}], 100), [0])

    def test_label_after_cutoff(self):
        ex = [{"label_time": 20, "history": [1, 5]},
              {"label_time": 100, "history": [90]},
              {"label_time": 30, "history": [30]}]
        self.assertEqual(leaked(ex, 100), [1, 2])

    def test_clean(self):
        self.assertEqual(leaked([{"label_time": 20, "history": []}], 21), [])


class CostTests(unittest.TestCase):
    def test_deep_example(self):
        self.assertAlmostEqual(relative_cost(1e6, 100, 1e6, 125), 0.25)

    def test_learner_a(self):
        self.assertAlmostEqual(relative_cost(1e6, 100, 2e6, 230), 0.15)

    def test_cheaper(self):
        self.assertAlmostEqual(relative_cost(1e6, 100, 1e6, 80), -0.2)


if __name__ == "__main__":
    unittest.main()
