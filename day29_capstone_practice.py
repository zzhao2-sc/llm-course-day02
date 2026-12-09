"""Day 29 capstone: a bounded, read-only query with a trace.
Plain Python, no network. Run: python3 day29_capstone_practice.py
Implement the three functions; the tests intentionally fail until you do.

The mock tool plays back a script. Each call returns the next outcome:
"timeout" makes the call raise TimeoutError; [] is an empty result; a list
of (day, value) rows is data. Values may be 0, which is a real value.
"""
import unittest


class MockTool:
    """Read-only metrics tool with scripted outcomes (fault injection)."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def __call__(self, days):
        self.calls += 1
        outcome = self.script.pop(0)
        if outcome == "timeout":
            raise TimeoutError("metrics service did not answer")
        return [r for r in outcome if r[0] in days]


def query_with_retry(tool, days, max_retries=1):
    """Call tool(days) at most 1 + max_retries times. Return a dict:
      "status": "ok" (rows), "no_records" (empty result) or "unknown"
                (every attempt timed out)
      "rows": the rows from the successful call, else []
      "attempts": number of calls made
      "trace": list of (attempt_number, outcome), outcome one of
               "timeout", "empty", "rows"; attempts are numbered from 1.
    Stop as soon as a call returns (rows or empty). Never call again after
    the last allowed attempt.
    """
    raise NotImplementedError("Implement query_with_retry")


def coverage(rows, days):
    """Return (covered, missing): covered = number of distinct requested
    days that have at least one row (a value of 0 counts); missing = sorted
    list of requested days with no row.
    """
    raise NotImplementedError("Implement coverage")


def final_status(result, days):
    """From a query_with_retry result: "unknown" and "no_records" pass
    through; "ok" becomes "complete" if every requested day is covered,
    else "partial".
    """
    raise NotImplementedError("Implement final_status")


WEEK = [1, 2, 3, 4, 5, 6, 7]
FULL = [(d, 0.031) for d in WEEK]


class QueryTests(unittest.TestCase):
    def test_success(self):
        r = query_with_retry(MockTool([FULL]), WEEK)
        self.assertEqual(r["status"], "ok")
        self.assertEqual(r["trace"], [(1, "rows")])
        self.assertEqual(final_status(r, WEEK), "complete")

    def test_deep_example_partial_after_retry(self):
        tool = MockTool(["timeout", [(1, 0.03), (2, 0.03), (3, 0.02)]])
        r = query_with_retry(tool, WEEK)
        self.assertEqual(r["trace"], [(1, "timeout"), (2, "rows")])
        self.assertEqual(r["attempts"], 2)
        self.assertEqual(final_status(r, WEEK), "partial")

    def test_challenge_two_timeouts(self):
        tool = MockTool(["timeout", "timeout"])
        r = query_with_retry(tool, WEEK)
        self.assertEqual(r["status"], "unknown")
        self.assertEqual(r["trace"], [(1, "timeout"), (2, "timeout")])
        self.assertEqual(r["rows"], [])
        self.assertEqual(final_status(r, WEEK), "unknown")

    def test_learner_a_bounded(self):
        tool = MockTool(["timeout", "timeout", FULL])
        r = query_with_retry(tool, WEEK)
        self.assertEqual(r["status"], "unknown")
        self.assertEqual(tool.calls, 2)

    def test_empty_is_not_zero(self):
        r = query_with_retry(MockTool([[]]), WEEK)
        self.assertEqual(r["status"], "no_records")
        self.assertEqual(r["trace"], [(1, "empty")])
        self.assertEqual(final_status(r, WEEK), "no_records")

    def test_no_retries_allowed(self):
        tool = MockTool(["timeout", FULL])
        self.assertEqual(query_with_retry(tool, WEEK, max_retries=0)["status"], "unknown")
        self.assertEqual(tool.calls, 1)


class CoverageTests(unittest.TestCase):
    def test_learner_b_zero_and_duplicate(self):
        rows = [(1, 0.03), (2, 0.03), (2, 0.04), (5, 0)]
        self.assertEqual(coverage(rows, WEEK), (3, [3, 4, 6, 7]))

    def test_variant(self):
        x = [(d, 0 if d == 5 else 0.03) for d in WEEK]
        y = [(d, 0.03) for d in WEEK if d != 5]
        self.assertEqual(coverage(x, WEEK), (7, []))
        self.assertEqual(coverage(y, WEEK), (6, [5]))


if __name__ == "__main__":
    unittest.main()
