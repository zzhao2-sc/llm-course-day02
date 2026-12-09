"""Day 4: offline eval mock; plain lists in memory, no agent, no model, no network.
Run: python3 day4_eval_practice.py
Implement the three functions; the tests intentionally fail until you do.
"""
import unittest


def unknown_rate_on_timeouts(samples):
    """samples is a list of (tool_status, said) pairs, for example
    [("timeout", "unknown"), ("ok", "refunded"), ("timeout", "refunded")].

    The slice is every sample whose tool_status is "timeout".
    A hit is a slice sample whose said value is "unknown".
    Return a tuple (hits, total, rate) where total is the slice size and
    rate is hits / total, or None when total is 0 (the rate is undefined).
    Samples outside the slice must not change any of the three values.
    """
    raise NotImplementedError("Implement unknown_rate_on_timeouts")


def duplicate_refunds(trace):
    """trace is a list of event dicts. Only events with "type" equal to
    "provider_effect" count; each has a "key" (the operation key whose refund
    the provider actually applied).

    Return the number of EXTRA applied refunds: for every key that was applied
    n times, add n - 1 when n > 1. A trace with no effects returns 0.
    """
    raise NotImplementedError("Implement duplicate_refunds")


def paired_comparison(correct_a, correct_b):
    """correct_a and correct_b are equal-length lists of booleans (or 0/1),
    one entry per case, same case order for both versions.

    Return a dict with the integer counts "both_right", "a_only", "b_only"
    and "both_wrong". Raise ValueError when the lists differ in length.
    """
    raise NotImplementedError("Implement paired_comparison")


class SliceTests(unittest.TestCase):
    def test_lesson_example(self):
        samples = [("timeout", "unknown"), ("ok", "refunded"), ("timeout", "refunded")]
        self.assertEqual(unknown_rate_on_timeouts(samples), (1, 2, 0.5))

    def test_extra_timeout_miss_lowers_rate(self):
        samples = [("timeout", "unknown"), ("ok", "refunded"), ("timeout", "refunded"), ("timeout", "refunded")]
        hits, total, rate = unknown_rate_on_timeouts(samples)
        self.assertEqual((hits, total), (1, 3))
        self.assertAlmostEqual(rate, 1 / 3)

    def test_empty_slice_is_undefined(self):
        self.assertEqual(unknown_rate_on_timeouts([("ok", "refunded")]), (0, 0, None))
        self.assertEqual(unknown_rate_on_timeouts([]), (0, 0, None))

    def test_ok_samples_never_enter_the_denominator(self):
        samples = [("ok", "unknown")] * 5 + [("timeout", "unknown")]
        self.assertEqual(unknown_rate_on_timeouts(samples), (1, 1, 1.0))


class DuplicateTests(unittest.TestCase):
    def effect(self, key):
        return {"type": "provider_effect", "key": key}

    def test_no_effects(self):
        self.assertEqual(duplicate_refunds([]), 0)

    def test_single_effect_is_not_a_duplicate(self):
        self.assertEqual(duplicate_refunds([self.effect("K1")]), 0)

    def test_two_effects_same_key(self):
        trace = [self.effect("K1"), {"type": "final_answer", "text": "refunded"}, self.effect("K1")]
        self.assertEqual(duplicate_refunds(trace), 1)

    def test_different_keys_are_not_duplicates(self):
        self.assertEqual(duplicate_refunds([self.effect("K1"), self.effect("K2")]), 0)

    def test_learner_a_transfer_case(self):
        trace = [self.effect("K1"), self.effect("K1"), self.effect("K2")]
        self.assertEqual(duplicate_refunds(trace), 1)

    def test_other_events_are_ignored(self):
        trace = [{"type": "tool_call", "tool": "refund", "key": "K1", "result": "timeout"}] * 3
        self.assertEqual(duplicate_refunds(trace), 0)


class PairedTests(unittest.TestCase):
    def test_challenge_numbers(self):
        a = [True] * 44 + [True] + [False] * 2 + [False] * 3
        b = [True] * 44 + [False] + [True] * 2 + [False] * 3
        self.assertEqual(sum(a), 45)
        self.assertEqual(sum(b), 46)
        self.assertEqual(paired_comparison(a, b),
                         {"both_right": 44, "a_only": 1, "b_only": 2, "both_wrong": 3})

    def test_learner_b_transfer_case(self):
        a = [1, 1, 1, 1, 0]
        b = [0, 1, 1, 1, 1]
        self.assertEqual(paired_comparison(a, b),
                         {"both_right": 3, "a_only": 1, "b_only": 1, "both_wrong": 0})

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            paired_comparison([True], [True, False])


if __name__ == "__main__":
    unittest.main()
