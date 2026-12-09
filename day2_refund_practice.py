"""Day 2: sequential in-memory idempotency mock; NOT a real payment system.
Run: python3 day2_refund_practice.py
Implement refund(); tests intentionally fail until you do.
"""
import unittest

def refund(key, amount, records, effects):
    """Use records and effects supplied by the caller.

    New key: append (key, amount) exactly once to effects, store and return
    a result tuple (key, amount). Identical key/amount: return prior result,
    without a new effect. Same key/different amount: raise ValueError.
    The function is sequential, in-memory only; no actual money moves.
    """
    raise NotImplementedError("Implement the sequential mock")

class RefundTests(unittest.TestCase):
    def setUp(self):
        self.records = {}
        self.effects = []

    def test_same_key_same_amount_only_one_effect(self):
        first = refund("K1", 100, self.records, self.effects)
        second = refund("K1", 100, self.records, self.effects)
        self.assertEqual(first, ("K1", 100))
        self.assertEqual(second, first)
        self.assertEqual(self.effects, [("K1", 100)])

    def test_same_key_different_amount_conflicts(self):
        refund("K1", 100, self.records, self.effects)
        with self.assertRaises(ValueError):
            refund("K1", 200, self.records, self.effects)
        self.assertEqual(self.effects, [("K1", 100)])

    def test_two_distinct_operations(self):
        refund("K1", 30, self.records, self.effects)
        refund("K2", 20, self.records, self.effects)
        self.assertEqual(self.effects, [("K1", 30), ("K2", 20)])

if __name__ == "__main__":
    unittest.main()
