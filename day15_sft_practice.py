"""Day 15: SFT loss bookkeeping from token losses to the gradient weights.
Plain Python, no model. Run: python3 day15_sft_practice.py
Implement the three functions; the tests intentionally fail until you do.

Each reply is a list of per-token losses for its RESPONSE tokens only (the
loss mask has already been applied). A reply may be empty.
mode is "token" (one mean over all tokens) or "sample" (mean of reply means).
"""
import unittest


def token_weights(lengths, mode):
    """Return a list of lists: the weight of every response token in the
    batch loss. lengths[i] is the number of response tokens in reply i.
    "token": each token 1 / total; "sample": a token of reply i gets
    1 / (number of non-empty replies * lengths[i]). Empty replies get [].
    Raise ValueError for any other mode.
    """
    raise NotImplementedError("Implement token_weights")


def aggregate(examples, mode):
    """Batch loss for a list of replies under the given mode.
    Return None when there are no tokens at all.
    """
    raise NotImplementedError("Implement aggregate")


def global_token_mean(microbatches):
    """microbatches: a list of microbatches, each a list of replies.
    Return the token mean over ALL tokens of all microbatches (not the mean
    of the microbatch means). Return None when there are no tokens.
    """
    raise NotImplementedError("Implement global_token_mean")


class WeightTests(unittest.TestCase):
    def assertNested(self, a, b):
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            self.assertEqual(len(x), len(y))
            for u, v in zip(x, y):
                self.assertAlmostEqual(u, v)

    def test_lesson(self):
        self.assertNested(token_weights([2, 1], "token"), [[1 / 3, 1 / 3], [1 / 3]])
        self.assertNested(token_weights([2, 1], "sample"), [[1 / 4, 1 / 4], [1 / 2]])

    def test_learner_a_and_sums(self):
        for mode in ("token", "sample"):
            w = token_weights([3, 1], mode)
            self.assertAlmostEqual(sum(sum(r) for r in w), 1.0)
        self.assertNested(token_weights([3, 1], "sample"), [[1 / 6] * 3, [1 / 2]])

    def test_empty_reply_and_bad_mode(self):
        self.assertNested(token_weights([2, 0], "sample"), [[1 / 2, 1 / 2], []])
        with self.assertRaises(ValueError):
            token_weights([1], "median")


class AggregateTests(unittest.TestCase):
    def test_lesson(self):
        self.assertAlmostEqual(aggregate([[1, 1], [3]], "token"), 5 / 3)
        self.assertAlmostEqual(aggregate([[1, 1], [3]], "sample"), 2.0)

    def test_mcq(self):
        self.assertAlmostEqual(aggregate([[2, 2, 2], [5]], "token"), 2.75)
        self.assertAlmostEqual(aggregate([[2, 2, 2], [5]], "sample"), 3.5)

    def test_challenge(self):
        before = [[1.0] * 100, [1.0] * 10]
        after = [[1.1] * 100, [1.0] * 10]
        self.assertAlmostEqual(aggregate(after, "token") - aggregate(before, "token"), 10 / 110)
        self.assertAlmostEqual(aggregate(after, "sample") - aggregate(before, "sample"), 0.05)

    def test_empty(self):
        self.assertIsNone(aggregate([[], []], "token"))
        self.assertAlmostEqual(aggregate([[], [4]], "sample"), 4.0)


class GlobalMeanTests(unittest.TestCase):
    def test_lesson(self):
        mb = [[[1.2] * 300], [[2.4] * 60]]
        self.assertAlmostEqual(global_token_mean(mb), 1.4)

    def test_learner_b(self):
        mb = [[[2.0] * 50], [[1.0] * 150]]
        self.assertAlmostEqual(global_token_mean(mb), 1.25)

    def test_many_replies_per_microbatch(self):
        mb = [[[1, 1], [3]], [[2, 2, 2], [5]]]
        self.assertAlmostEqual(global_token_mean(mb), 16 / 7)

    def test_empty(self):
        self.assertIsNone(global_token_mean([[[]], []]))


if __name__ == "__main__":
    unittest.main()
