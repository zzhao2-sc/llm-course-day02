"""Day 30: turn evidence records into an honest portfolio.
Plain Python, no network. Run: python3 day30_evidence_practice.py
Implement the three functions; the tests intentionally fail until you do.

An evidence record is a dict:
  {"skill": "kv cache", "mode": "independent" or "paired", "verified": bool}
"verified" means someone else checked the work (a passing test, a reviewed
calculation, a recorded explanation).
"""
import unittest

LEVELS = ["independent", "collaborative", "to be verified"]
REQUIRED = ["project", "baseline", "split", "metric", "milestone", "failure_condition"]


def evidence_level(records, skill):
    """Return the level for one skill:
      "independent"    if any verified record for the skill has mode "independent"
      "collaborative"  else, if any verified record has mode "paired"
      "to be verified" otherwise (no records, or none verified)
    """
    raise NotImplementedError("Implement evidence_level")


def plan_gaps(plan):
    """Return the fields of REQUIRED, in REQUIRED order, that are missing
    from the plan dict or whose value is empty or only whitespace.
    """
    raise NotImplementedError("Implement plan_gaps")


def portfolio_summary(records, skills):
    """Return a dict with every level in LEVELS as a key, counting how many
    of the given skills sit at each level. Records for skills not in
    `skills` are ignored.
    """
    raise NotImplementedError("Implement portfolio_summary")


DEEP = [
    {"skill": "kv cache", "mode": "independent", "verified": True},
    {"skill": "agent harness", "mode": "paired", "verified": True},
]


class LevelTests(unittest.TestCase):
    def test_learner_a_deep_example(self):
        self.assertEqual(evidence_level(DEEP, "kv cache"), "independent")
        self.assertEqual(evidence_level(DEEP, "agent harness"), "collaborative")

    def test_missing_is_to_be_verified(self):
        self.assertEqual(evidence_level(DEEP, "dpo"), "to be verified")

    def test_unverified_independent_does_not_count(self):
        recs = [{"skill": "dpo", "mode": "independent", "verified": False}]
        self.assertEqual(evidence_level(recs, "dpo"), "to be verified")

    def test_unverified_independent_with_verified_pair(self):
        recs = [{"skill": "grpo", "mode": "independent", "verified": False},
                {"skill": "grpo", "mode": "paired", "verified": True}]
        self.assertEqual(evidence_level(recs, "grpo"), "collaborative")

    def test_independent_beats_paired(self):
        recs = [{"skill": "roofline", "mode": "paired", "verified": True},
                {"skill": "roofline", "mode": "independent", "verified": True}]
        self.assertEqual(evidence_level(recs, "roofline"), "independent")


class PlanTests(unittest.TestCase):
    def test_learner_b(self):
        plan = {"project": "citation checks", "metric": "precision", "milestone": "50 cases"}
        self.assertEqual(plan_gaps(plan), ["baseline", "split", "failure_condition"])

    def test_blank_counts_as_missing(self):
        plan = {k: "x" for k in REQUIRED}
        plan["split"] = "   "
        self.assertEqual(plan_gaps(plan), ["split"])

    def test_complete(self):
        self.assertEqual(plan_gaps({k: "x" for k in REQUIRED}), [])


class SummaryTests(unittest.TestCase):
    def test_summary(self):
        recs = DEEP + [{"skill": "other", "mode": "independent", "verified": True}]
        s = portfolio_summary(recs, ["kv cache", "agent harness", "dpo"])
        self.assertEqual(s, {"independent": 1, "collaborative": 1, "to be verified": 1})

    def test_all_levels_present(self):
        s = portfolio_summary([], ["dpo", "grpo"])
        self.assertEqual(s, {"independent": 0, "collaborative": 0, "to be verified": 2})


if __name__ == "__main__":
    unittest.main()
