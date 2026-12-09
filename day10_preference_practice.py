"""Day 10: audits of preference data; plain Python, no model, no training.
Run: python3 day10_preference_practice.py
Implement the three functions; the tests intentionally fail until you do.

Each pair is a dict:
  {"prompt": str, "chosen": str, "rejected": str,
   "chosen_correct": bool, "rejected_correct": bool,
   "chosen_refusal": bool, "answerable": bool}
Length means the number of words: len(text.split()).
"""
import unittest


def chosen_longer_rate(pairs):
    """Share of pairs whose chosen reply has strictly more words than the
    rejected one. Return None for an empty list.
    """
    raise NotImplementedError("Implement chosen_longer_rate")


def stratified_win_rates(pairs):
    """Use only pairs where EXACTLY one reply is correct. For those, the
    correct reply "wins" when it is the chosen one. Split them by whether the
    correct reply is strictly longer than the other one.
    Return {"correct_longer": rate, "correct_not_longer": rate}; a group with
    no pairs gets None.
    """
    raise NotImplementedError("Implement stratified_win_rates")


def over_refusal_share(pairs):
    """Among pairs with answerable True, the share whose chosen reply is a
    refusal. Return None when there are no answerable pairs.
    """
    raise NotImplementedError("Implement over_refusal_share")


def pair(chosen_words, rejected_words, chosen_correct, rejected_correct, refusal=False, answerable=True):
    return {"prompt": "Did my refund for order 42 go through?",
            "chosen": " ".join(["w"] * chosen_words), "rejected": " ".join(["w"] * rejected_words),
            "chosen_correct": chosen_correct, "rejected_correct": rejected_correct,
            "chosen_refusal": refusal, "answerable": answerable}


class LongerTests(unittest.TestCase):
    def test_lesson_pair(self):
        self.assertEqual(chosen_longer_rate([pair(58, 3, True, False)]), 1.0)

    def test_mixed(self):
        pairs = [pair(10, 5, True, False), pair(5, 10, True, False), pair(7, 7, True, False), pair(9, 2, False, True)]
        self.assertEqual(chosen_longer_rate(pairs), 0.5)

    def test_empty(self):
        self.assertIsNone(chosen_longer_rate([]))


class StratifiedTests(unittest.TestCase):
    def test_learner_a(self):
        longer = [pair(20, 5, True, False)] * 6
        shorter_won = [pair(5, 20, True, False)]
        shorter_lost = [pair(20, 5, False, True)] * 3   # correct reply was the short rejected one
        r = stratified_win_rates(longer + shorter_won + shorter_lost)
        self.assertEqual(r["correct_longer"], 1.0)
        self.assertEqual(r["correct_not_longer"], 0.25)

    def test_ignores_pairs_without_exactly_one_correct(self):
        pairs = [pair(5, 9, True, True), pair(9, 5, False, False), pair(9, 5, True, False)]
        self.assertEqual(stratified_win_rates(pairs), {"correct_longer": 1.0, "correct_not_longer": None})

    def test_equal_length_counts_as_not_longer(self):
        r = stratified_win_rates([pair(6, 6, True, False)])
        self.assertEqual(r, {"correct_longer": None, "correct_not_longer": 1.0})


class RefusalTests(unittest.TestCase):
    def test_learner_b(self):
        pairs = [pair(3, 40, True, False, refusal=True)] * 3 + [pair(30, 4, True, False)] * 5
        self.assertEqual(over_refusal_share(pairs), 3 / 8)

    def test_unanswerable_prompts_excluded(self):
        pairs = [pair(3, 40, True, False, refusal=True, answerable=False), pair(30, 4, True, False)]
        self.assertEqual(over_refusal_share(pairs), 0.0)

    def test_none_when_no_answerable(self):
        self.assertIsNone(over_refusal_share([pair(3, 40, True, False, refusal=True, answerable=False)]))


if __name__ == "__main__":
    unittest.main()
