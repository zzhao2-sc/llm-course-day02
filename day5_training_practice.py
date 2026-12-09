"""Day 5: training mechanics mock; plain Python lists, no model, no network.
Run: python3 day5_training_practice.py
Implement the three functions; the tests intentionally fail until you do.
"""
import unittest


def build_loss_mask(prompt_len, response_len, pad_len):
    """Return one weight per token, in order: prompt tokens, response tokens,
    then padding. Prompt tokens get 0 (context only), response tokens get 1
    (counted), and padding gets 0. Here pad_len is the number of padding
    tokens at the END of the response, and it is included in response_len,
    so the list length is prompt_len + response_len.

    Raise ValueError when any length is negative or pad_len > response_len.
    """
    raise NotImplementedError("Implement build_loss_mask")


def token_weighted_loss(microbatches):
    """microbatches is a list of (counted_tokens, mean_loss) pairs.
    Return sum(tokens * mean_loss) / sum(tokens), the loss in which every
    counted token has equal weight. Raise ValueError when there are no
    counted tokens at all.
    """
    raise NotImplementedError("Implement token_weighted_loss")


def find_leaked_users(train, validation):
    """train and validation are lists of dicts with a "user_id" key.
    Return a sorted list of user_id values that appear on both sides, each
    listed once.
    """
    raise NotImplementedError("Implement find_leaked_users")


class MaskTests(unittest.TestCase):
    def test_lesson_figure(self):
        # 8 prompt tokens, 5 response slots of which the last 2 are padding.
        mask = build_loss_mask(8, 5, 2)
        self.assertEqual(mask, [0] * 8 + [1, 1, 1, 0, 0])
        self.assertEqual(sum(mask), 3)

    def test_learner_a_transfer_case(self):
        self.assertEqual(build_loss_mask(3, 4, 2), [0, 0, 0, 1, 1, 0, 0])

    def test_no_padding(self):
        self.assertEqual(build_loss_mask(2, 3, 0), [0, 0, 1, 1, 1])

    def test_all_padding_response(self):
        self.assertEqual(build_loss_mask(1, 2, 2), [0, 0, 0])

    def test_bad_lengths(self):
        with self.assertRaises(ValueError):
            build_loss_mask(2, 3, 4)
        with self.assertRaises(ValueError):
            build_loss_mask(-1, 3, 0)


class LossTests(unittest.TestCase):
    def test_lesson_example(self):
        self.assertAlmostEqual(token_weighted_loss([(100, 1.0), (10, 3.0)]), 130 / 110)

    def test_variant(self):
        self.assertAlmostEqual(token_weighted_loss([(20, 2.0), (80, 1.0)]), 1.2)

    def test_learner_b_transfer_case(self):
        self.assertAlmostEqual(token_weighted_loss([(30, 2.0), (10, 4.0)]), 2.5)

    def test_not_the_plain_mean(self):
        self.assertNotAlmostEqual(token_weighted_loss([(90, 1.0), (10, 5.0)]), 3.0)
        self.assertAlmostEqual(token_weighted_loss([(90, 1.0), (10, 5.0)]), 1.4)

    def test_no_tokens(self):
        with self.assertRaises(ValueError):
            token_weighted_loss([(0, 1.0)])
        with self.assertRaises(ValueError):
            token_weighted_loss([])


class LeakTests(unittest.TestCase):
    def test_finds_shared_users_sorted_once(self):
        train = [{"user_id": "u9"}, {"user_id": "u2"}, {"user_id": "u9"}, {"user_id": "u5"}]
        val = [{"user_id": "u2"}, {"user_id": "u9"}, {"user_id": "u9"}, {"user_id": "u7"}]
        self.assertEqual(find_leaked_users(train, val), ["u2", "u9"])

    def test_clean_split(self):
        self.assertEqual(find_leaked_users([{"user_id": "a"}], [{"user_id": "b"}]), [])

    def test_empty_sides(self):
        self.assertEqual(find_leaked_users([], [{"user_id": "b"}]), [])


if __name__ == "__main__":
    unittest.main()
